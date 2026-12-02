use gpu_coprocessing::{
    Backend, Capabilities, Device, Error, HostMemory, Limits, Memory, Placement, Result,
};
use std::sync::mpsc;

/// The reference device deliberately has no Send implementation. Its native
/// state is constructed and destroyed on the owning lane.
struct Reference(std::rc::Rc<()>);

// SAFETY: reference allocations are initialized Vecs or uniquely owned host
// allocations, and all operations are synchronous.
unsafe impl Backend for Reference {
    type Allocation = HostMemory;
    fn capabilities(&self) -> Capabilities {
        let _ = &self.0;
        Capabilities {
            backend: "reference",
            shared_host_memory: true,
            host_import: true,
            import_alignment: Some(1),
        }
    }
    unsafe fn allocate(
        &mut self,
        bytes: usize,
        _placement: Placement,
        available: Memory,
    ) -> Result<(Self::Allocation, Memory)> {
        if bytes > available.host {
            return Err(Error::Budget);
        }
        Ok((
            HostMemory::new(bytes, 1)?,
            Memory {
                host: bytes,
                device: 0,
            },
        ))
    }
    unsafe fn import(
        &mut self,
        memory: HostMemory,
        available: Memory,
    ) -> Result<(Self::Allocation, Memory)> {
        let host = memory.allocated_bytes();
        if host > available.host {
            return Err(Error::Budget);
        }
        Ok((memory, Memory { host, device: 0 }))
    }
    unsafe fn clear(&mut self, allocation: &Self::Allocation) -> Result<()> {
        // SAFETY: runtime exclusively owns the idle allocation.
        unsafe {
            std::ptr::write_bytes(allocation.as_ptr(), 0, allocation.len());
        }
        Ok(())
    }
    unsafe fn host_pointer(
        &mut self,
        allocation: &Self::Allocation,
    ) -> Result<std::ptr::NonNull<u8>> {
        std::ptr::NonNull::new(allocation.as_ptr()).ok_or(Error::Range)
    }
    unsafe fn transfer(
        &mut self,
        _regions: &[gpu_coprocessing::Transfer<'_, Self::Allocation>],
        _direction: gpu_coprocessing::TransferDirection,
    ) -> Result<()> {
        Ok(())
    }
    unsafe fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

fn device(bytes: usize, pending: usize) -> Result<Device<Reference>> {
    Device::open(
        Limits {
            memory: Memory {
                host: bytes,
                device: bytes,
            },
            pending,
        },
        || Ok(Reference(std::rc::Rc::new(()))),
    )
}

#[test]
fn leases_budget_reuse_and_import() -> Result<()> {
    let device = device(8192, 8)?;
    let a = device.allocate(4096, Placement::HostDevice)?.wait()?;
    device
        .write(&a, |bytes| {
            bytes.fill(0x55);
            Ok(())
        })?
        .wait()?;
    assert_eq!(
        device
            .read(&a, |bytes| Ok(bytes.iter().all(|&b| b == 0x55)))?
            .wait(),
        Ok(true)
    );
    let b = device.allocate(4096, Placement::HostDevice)?.wait()?;
    assert!(matches!(
        device.allocate(1, Placement::HostDevice)?.wait(),
        Err(Error::Budget)
    ));
    drop(a);
    let recycled = device.allocate(4096, Placement::HostDevice)?.wait()?;
    assert_eq!(
        device
            .read(&recycled, |bytes| Ok(bytes.iter().all(|&b| b == 0)))?
            .wait(),
        Ok(true)
    );
    assert_eq!(device.statistics()?.wait()?.active, 2);
    drop(b);
    drop(recycled);
    assert_eq!(device.statistics()?.wait()?.idle, 2);
    let mut host = HostMemory::new(123, 4096)?;
    host.bytes_mut().fill(42);
    let imported = device.import(host)?.wait()?;
    assert_eq!(device.statistics()?.wait()?.reserved.host, 4096);
    assert_eq!(
        device
            .read(&imported, |b| Ok(b.iter().all(|&v| v == 42)))?
            .wait(),
        Ok(true)
    );
    drop(imported);
    device.trim()?.wait()?;
    assert_eq!(device.statistics()?.wait()?.reserved.host, 0);
    Ok(())
}

#[test]
fn queued_work_retains_leases_and_admission_is_bounded() -> Result<()> {
    let device = device(64, 1)?;
    let buffer = device.allocate(64, Placement::HostDevice)?.wait()?;
    let (start_tx, start_rx) = mpsc::channel();
    let (end_tx, end_rx) = mpsc::channel();
    let work = device.write(&buffer, move |bytes| {
        start_tx.send(()).map_err(|_| Error::Closed)?;
        end_rx.recv().map_err(|_| Error::Closed)?;
        bytes.fill(9);
        Ok(())
    })?;
    start_rx.recv().map_err(|_| Error::Closed)?;
    drop(buffer);
    assert!(matches!(device.statistics(), Err(Error::Busy)));
    drop(work);
    end_tx.send(()).map_err(|_| Error::Closed)?;
    // Dropping the observer cannot cancel the job or reclaim its lease.
    // Retry admission only in this test, after the explicit handoff.
    let stats = loop {
        match device.statistics() {
            Ok(stats) => break stats.wait()?,
            Err(Error::Busy) => std::thread::yield_now(),
            Err(error) => return Err(error),
        }
    };
    assert_eq!(stats.active, 0);
    assert_eq!(stats.idle, 1);
    Ok(())
}

#[test]
fn foreign_buffers_rejected_and_native_chain() -> Result<()> {
    let first = device(1024, 8)?;
    let second = device(1024, 8)?;
    let buffer = first.allocate(128, Placement::HostDevice)?.wait()?;
    assert!(matches!(
        second.read(&buffer, |_| Ok(())),
        Err(Error::ForeignBuffer)
    ));
    first
        .write(&buffer, |bytes| {
            bytes.fill(0xaa);
            Ok(())
        })?
        .wait()?;
    // SAFETY: reference backend work is synchronous, within the leased range.
    unsafe {
        first.submit(std::slice::from_ref(&buffer), |_device, allocations| {
            let allocation = allocations.first().ok_or(Error::Range)?;
            std::ptr::write_bytes(allocation.as_ptr(), 0xa5, allocation.len());
            Ok(())
        })
    }?
    .wait()?;
    assert_eq!(
        first
            .read(&buffer, |bytes| Ok(bytes.iter().all(|&b| b == 0xa5)))?
            .wait(),
        Ok(true)
    );
    Ok(())
}

#[test]
fn off_lane_host_batches_exclude_native_access_and_preserve_order() -> Result<()> {
    use gpu_coprocessing::{HostAccess, Region};
    let device = device(1024, 8)?;
    let first = device.allocate(64, Placement::HostDevice)?.wait()?;
    let second = device.allocate(64, Placement::HostDevice)?.wait()?;
    let other = device.allocate(64, Placement::HostDevice)?.wait()?;
    let regions = [
        Region::new(&first, 3, 5)?,
        Region::new(&second, 7, 9)?,
        Region::new(&first, 20, 6)?,
    ];
    let mut mapped = device.map(&regions, HostAccess::Overwrite)?.wait()?;
    assert_eq!(mapped.len(), 3);
    assert_eq!(device.read(&first, |_| Ok(()))?.wait(), Err(Error::Busy));
    // SAFETY: the command would access only this buffer, but it must be
    // rejected before the callback executes because a host lease is active.
    let conflict = unsafe { device.submit(std::slice::from_ref(&first), |_, _| Ok(())) }?;
    assert_eq!(conflict.wait(), Err(Error::Busy));
    device
        .write(&other, |b| {
            b.fill(31);
            Ok(())
        })?
        .wait()?;
    let work = std::thread::spawn(move || {
        mapped.bytes_mut(0)?.fill(11);
        mapped.bytes_mut(1)?.fill(22);
        mapped.bytes_mut(2)?.fill(33);
        mapped.release()?.wait()
    });
    work.join().map_err(|_| Error::Closed)??;
    let read = device.map(&regions, HostAccess::Read)?.wait()?;
    assert_eq!(read.bytes(0)?, &[11; 5]);
    assert_eq!(read.bytes(1)?, &[22; 9]);
    assert_eq!(read.bytes(2)?, &[33; 6]);
    read.release()?.wait()?;
    let whole = device
        .map(&[Region::whole(&first)], HostAccess::Read)?
        .wait()?;
    assert!(whole.bytes(0)?.iter().enumerate().all(|(i, &v)| {
        v == if (3..8).contains(&i) {
            11
        } else if (20..26).contains(&i) {
            33
        } else {
            0
        }
    }));
    drop(whole);
    assert_eq!(device.read(&first, |b| Ok(b.len()))?.wait(), Ok(64));
    let overlap = [Region::new(&first, 1, 5)?, Region::new(&first, 4, 6)?];
    assert!(matches!(
        device.map(&overlap, HostAccess::Read),
        Err(Error::Range)
    ));
    assert!(matches!(
        Region::new(&first, usize::MAX, 4),
        Err(Error::Range)
    ));
    assert!(matches!(Region::new(&first, 0, 0), Err(Error::Range)));
    Ok(())
}

#[test]
fn dropped_host_mapping_commits_and_bypasses_admission() -> Result<()> {
    use gpu_coprocessing::{HostAccess, Region};
    let device = device(1024, 1)?;
    let buffer = device.allocate(32, Placement::HostDevice)?.wait()?;
    let other = device.allocate(32, Placement::HostDevice)?.wait()?;
    let mut mapped = device
        .map(&[Region::whole(&buffer)], HostAccess::Overwrite)?
        .wait()?;
    mapped.bytes_mut(0)?.fill(8);
    let (start_tx, start_rx) = mpsc::channel();
    let (end_tx, end_rx) = mpsc::channel();
    let pending = device.write(&other, move |_| {
        start_tx.send(()).map_err(|_| Error::Closed)?;
        end_rx.recv().map_err(|_| Error::Closed)
    })?;
    start_rx.recv().map_err(|_| Error::Closed)?;
    assert!(matches!(device.statistics(), Err(Error::Busy)));
    let release = mapped.release()?;
    end_tx.send(()).map_err(|_| Error::Closed)?;
    pending.wait()?;
    release.wait()?;
    let mut read = device
        .map(&[Region::whole(&buffer)], HostAccess::Read)?
        .wait()?;
    assert_eq!(read.bytes(0)?, &[8; 32]);
    assert!(matches!(read.bytes_mut(0), Err(Error::Unsupported)));
    drop(read);
    assert_eq!(device.read(&buffer, |b| Ok(b.len()))?.wait(), Ok(32));
    Ok(())
}

#[test]
fn dropped_completion_does_not_leave_buffer_mapped() -> Result<()> {
    use gpu_coprocessing::{HostAccess, Region};
    let device = device(1024, 8)?;
    let buffer = device.allocate(32, Placement::HostDevice)?.wait()?;
    let completion = device.map(&[Region::whole(&buffer)], HostAccess::Read)?;
    drop(completion);
    // The map's detached result drops on the lane, enqueuing a release.
    device.statistics()?.wait()?;
    assert_eq!(device.read(&buffer, |b| Ok(b.len()))?.wait(), Ok(32));
    Ok(())
}

#[test]
fn shutdown_requires_released_leases_and_closes_clones() -> Result<()> {
    let device = device(1024, 8)?;
    let clone = device.clone();
    let buffer = device.allocate(32, Placement::HostDevice)?.wait()?;
    assert_eq!(device.shutdown(), Err(Error::Busy));
    drop(buffer);
    device.shutdown()?;
    assert!(matches!(clone.statistics(), Err(Error::Closed)));
    Ok(())
}
