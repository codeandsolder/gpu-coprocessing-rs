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
    unsafe fn host_write<'a>(
        &mut self,
        allocation: &'a mut Self::Allocation,
    ) -> Result<&'a mut [u8]> {
        Ok(allocation.bytes_mut())
    }
    unsafe fn upload(&mut self, _allocation: &Self::Allocation) -> Result<()> {
        Ok(())
    }
    unsafe fn download(&mut self, _allocation: &Self::Allocation) -> Result<()> {
        Ok(())
    }
    unsafe fn host_read<'a>(&mut self, allocation: &'a Self::Allocation) -> Result<&'a [u8]> {
        Ok(allocation.bytes())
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
