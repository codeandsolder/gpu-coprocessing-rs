use gpu_coprocessing::{
    Backend, Capabilities, Device, Error, HostMemory, Limits, Memory, Placement, Result,
};
use std::sync::mpsc;

/// The reference device deliberately has no Send implementation. Its native
/// state is constructed and destroyed on the owning lane.
struct Reference {
    marker: std::rc::Rc<()>,
    fence: Option<mpsc::Receiver<Result<()>>>,
    slot: usize,
    drain_failure: bool,
    uploads: usize,
    downloads: usize,
    drop_signal: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl Reference {
    fn new() -> Self {
        Self {
            marker: std::rc::Rc::new(()),
            fence: None,
            slot: 0,
            drain_failure: false,
            uploads: 0,
            downloads: 0,
            drop_signal: None,
        }
    }
}

impl Drop for Reference {
    fn drop(&mut self) {
        if let Some(signal) = &self.drop_signal {
            signal.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

// SAFETY: reference allocations are initialized Vecs or uniquely owned host
// allocations, and all operations are synchronous.
unsafe impl Backend for Reference {
    type Allocation = HostMemory;
    fn capabilities(&self) -> Capabilities {
        let _ = &self.marker;
        Capabilities {
            backend: "reference",
            native_queues: 1,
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
        direction: gpu_coprocessing::TransferDirection,
    ) -> Result<()> {
        match direction {
            gpu_coprocessing::TransferDirection::Upload => self.uploads += 1,
            gpu_coprocessing::TransferDirection::Download => self.downloads += 1,
        }
        Ok(())
    }
    fn configure_slots(&mut self, requested: usize) -> Result<usize> {
        Ok(requested)
    }
    unsafe fn select_slot(&mut self, slot: usize) {
        self.slot = slot;
    }
    unsafe fn seal(&mut self) -> Result<Option<gpu_coprocessing::FenceWait>> {
        Ok(self.fence.take().map(|receiver| {
            let wait: gpu_coprocessing::FenceWait =
                Box::new(move || receiver.recv().map_err(|_| Error::Closed)?);
            wait
        }))
    }
    unsafe fn drain(&mut self) -> Result<()> {
        if self.drain_failure {
            Err(Error::Driver("quiescence unconfirmed".into()))
        } else {
            Ok(())
        }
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
            streams: 3,
        },
        |_| Ok(Reference::new()),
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

#[test]
fn independent_work_overtakes_conflicts_and_preserves_order() -> Result<()> {
    use std::time::Duration;
    let device = device(128, 16)?;
    let first = device.allocate(64, Placement::HostDevice)?.wait()?;
    let second = device.allocate(64, Placement::HostDevice)?.wait()?;
    let (release, gate) = mpsc::channel();
    let (seen, issued) = mpsc::channel();
    // SAFETY: reference backend writes only leased storage and installs a
    // mock fence. It must not be retired until the test releases that fence.
    let pending = unsafe {
        device.submit(std::slice::from_ref(&first), move |backend, buffers| {
            let buffer = buffers.first().ok_or(Error::Range)?;
            std::ptr::write_bytes(buffer.as_ptr(), 3, buffer.len());
            backend.fence = Some(gate);
            seen.send(backend.slot).map_err(|_| Error::Closed)
        })
    }?;
    let first_slot = issued
        .recv_timeout(Duration::from_secs(5))
        .map_err(|_| Error::Closed)?;
    let (dependent_tx, dependent_rx) = mpsc::channel();
    // SAFETY: exclusively leased reference buffer, disjoint from second.
    let dependent = unsafe {
        device.submit(std::slice::from_ref(&first), move |_, buffers| {
            let buffer = buffers.first().ok_or(Error::Range)?;
            std::ptr::write_bytes(buffer.as_ptr(), 9, buffer.len());
            dependent_tx.send(()).map_err(|_| Error::Closed)
        })
    }?;
    let (independent_tx, independent_rx) = mpsc::channel();
    let (release_second, gate_second) = mpsc::channel();
    // SAFETY: another independently leased reference allocation.
    let independent = unsafe {
        device.submit(std::slice::from_ref(&second), move |backend, buffers| {
            let buffer = buffers.first().ok_or(Error::Range)?;
            std::ptr::write_bytes(buffer.as_ptr(), 7, buffer.len());
            backend.fence = Some(gate_second);
            independent_tx.send(backend.slot).map_err(|_| Error::Closed)
        })
    }?;
    let second_slot = independent_rx
        .recv_timeout(Duration::from_secs(5))
        .map_err(|_| Error::Closed)?;
    assert_ne!(first_slot, second_slot);
    release_second.send(Ok(())).map_err(|_| Error::Closed)?;
    independent.wait()?;
    assert_eq!(dependent_rx.try_recv(), Err(mpsc::TryRecvError::Empty));
    // A read queued after the dependent write must observe its result,
    // while host IO on the independent allocation can finish immediately.
    let read = device.read(&first, |b| Ok(b.iter().all(|&x| x == 9)))?;
    assert_eq!(
        device
            .read(&second, |b| Ok(b.iter().all(|&x| x == 7)))?
            .wait(),
        Ok(true)
    );
    drop(first);
    drop(pending);
    release.send(Ok(())).map_err(|_| Error::Closed)?;
    dependent.wait()?;
    assert!(read.wait()?);
    dependent_rx
        .recv_timeout(Duration::from_secs(5))
        .map_err(|_| Error::Closed)?;
    let statistics = device.statistics()?.wait()?;
    assert_eq!(statistics.streams, 3);
    assert!(statistics.peak_in_flight >= 2);
    drop(second);
    device.shutdown()
}

#[test]
fn failed_fence_poisoning_preserves_dependency_order() -> Result<()> {
    use std::{
        future::Future,
        pin::Pin,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
        task::{Context, Poll, Wake, Waker},
    };
    struct DropWitness(Arc<AtomicBool>);
    impl Drop for DropWitness {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    struct CheckWake {
        dropped: Arc<AtomicBool>,
        seen: mpsc::Sender<bool>,
    }
    impl Wake for CheckWake {
        fn wake(self: Arc<Self>) {
            let _ = self.seen.send(self.dropped.load(Ordering::Acquire));
        }
    }
    let device = device(64, 8)?;
    let buffer = device.allocate(64, Placement::HostDevice)?.wait()?;
    let (release, gate) = mpsc::channel();
    let (issued, seen) = mpsc::channel();
    // SAFETY: reference operation only sets a controllable fence.
    let failed = unsafe {
        device.submit(std::slice::from_ref(&buffer), move |backend, _| {
            backend.fence = Some(gate);
            issued.send(()).map_err(|_| Error::Closed)
        })
    }?;
    seen.recv_timeout(std::time::Duration::from_secs(5))
        .map_err(|_| Error::Closed)?;
    let (executed, observed) = mpsc::channel();
    let dropped = Arc::new(AtomicBool::new(false));
    let witness = DropWitness(Arc::clone(&dropped));
    // SAFETY: the mock touches no native resources, and the dependent
    // command cannot start before the earlier fence.
    let mut later = unsafe {
        device.submit(std::slice::from_ref(&buffer), move |_, _| {
            drop(witness);
            executed.send(()).map_err(|_| Error::Closed)
        })
    }?;
    let (wake_seen, wake_observed) = mpsc::channel();
    let waker = Waker::from(Arc::new(CheckWake {
        dropped,
        seen: wake_seen,
    }));
    assert!(matches!(
        Pin::new(&mut later).poll(&mut Context::from_waker(&waker)),
        Poll::Pending
    ));
    release
        .send(Err(Error::Driver("mock completion failure".into())))
        .map_err(|_| Error::Closed)?;
    assert_eq!(
        failed.wait(),
        Err(Error::Driver("mock completion failure".into()))
    );
    // The wake itself observes callback destruction, rather than relying
    // on scheduling a racing waiter to expose early completion publication.
    assert_eq!(
        wake_observed.recv_timeout(std::time::Duration::from_secs(5)),
        Ok(true)
    );
    assert_eq!(later.wait(), Err(Error::Closed));
    assert_ne!(observed.try_recv(), Ok(()));
    drop(buffer);
    device.shutdown()
}

#[test]
fn shutdown_quarantines_an_owner_when_driver_cannot_confirm_quiescence() -> Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let destroyed = Arc::new(AtomicBool::new(false));
    let witness = Arc::clone(&destroyed);
    let device = Device::open(
        Limits {
            memory: Memory {
                host: 64,
                device: 64,
            },
            pending: 4,
            streams: 2,
        },
        move |_| {
            let mut reference = Reference::new();
            reference.drop_signal = Some(witness);
            Ok(reference)
        },
    )?;
    let buffer = device.allocate(64, Placement::HostDevice)?.wait()?;
    let (release, gate) = mpsc::channel();
    // SAFETY: the mock has no real pending native memory access. It returns
    // the same failures as a driver that cannot prove quiescence.
    let failed = unsafe {
        device.submit(std::slice::from_ref(&buffer), move |backend, _| {
            backend.drain_failure = true;
            backend.fence = Some(gate);
            Ok(())
        })
    }?;
    release
        .send(Err(Error::Driver("fence failed".into())))
        .map_err(|_| Error::Closed)?;
    assert_eq!(failed.wait(), Err(Error::Driver("fence failed".into())));
    drop(buffer);
    assert_eq!(
        device.shutdown(),
        Err(Error::Driver("quiescence unconfirmed".into()))
    );
    assert!(!destroyed.load(Ordering::Acquire));
    Ok(())
}

#[test]
fn fused_mapping_native_readback_is_one_owned_chain() -> Result<()> {
    use gpu_coprocessing::HostAccess;
    for (access, downloads) in [(HostAccess::Read, 1), (HostAccess::ReadHost, 0)] {
        fused_mapping_case(access, downloads)?;
    }
    Ok(())
}

fn fused_mapping_case(access: gpu_coprocessing::HostAccess, downloads: usize) -> Result<()> {
    use gpu_coprocessing::{HostAccess, Region};
    use std::time::Duration;
    let device = device(128, 8)?;
    let source = device.allocate(32, Placement::HostDevice)?.wait()?;
    let target = device.allocate(32, Placement::HostDevice)?.wait()?;
    let mut input = device
        .map(&[Region::new(&source, 3, 5)?], HostAccess::Overwrite)?
        .wait()?;
    input.bytes_mut(0)?.fill(17);
    let (release, gate) = mpsc::channel();
    let (issued, seen) = mpsc::channel();
    // SAFETY: both distinct reference allocations are leased, the copy
    // uses exactly five bytes in bounds, and the fence is test-controlled.
    let pending = unsafe {
        device.submit_mapped_readback(
            input,
            &[source.clone(), target.clone()],
            &[Region::new(&target, 7, 5)?],
            access,
            move |backend, buffers| {
                let [source, target] = buffers else {
                    return Err(Error::Range);
                };
                std::ptr::copy_nonoverlapping(source.as_ptr().add(3), target.as_ptr().add(7), 5);
                backend.fence = Some(gate);
                issued.send(()).map_err(|_| Error::Closed)
            },
        )
    }?;
    seen.recv_timeout(Duration::from_secs(5))
        .map_err(|_| Error::Closed)?;
    // A dependent read cannot complete before the native chain. After
    // readback is exposed its mapping owns target until explicitly released.
    let dependent = device.read(&target, |_| Ok(()))?;
    release.send(Ok(())).map_err(|_| Error::Closed)?;
    let ((), mut result) = pending.wait()?;
    assert_eq!(result.bytes(0)?, &[17; 5]);
    assert_eq!(result.bytes_mut(0), Err(Error::Unsupported));
    assert_eq!(dependent.wait(), Err(Error::Busy));
    result.release()?.wait()?;
    // SAFETY: this operation inspects only the reference backend counters.
    let counts =
        unsafe { device.submit(&[], |backend, _| Ok((backend.uploads, backend.downloads))) }?
            .wait()?;
    assert_eq!(counts, (1, downloads));
    assert_eq!(
        device.read(&target, |bytes| Ok(bytes.to_vec()))?.wait()?,
        [vec![0; 7], vec![17; 5], vec![0; 20]].concat()
    );
    drop(source);
    drop(target);
    device.shutdown()
}

#[test]
fn rejected_fused_submission_returns_input_ownership() -> Result<()> {
    use gpu_coprocessing::{HostAccess, Region};
    let device = device(128, 8)?;
    let source = device.allocate(32, Placement::HostDevice)?.wait()?;
    let target = device.allocate(32, Placement::HostDevice)?.wait()?;
    let mut input = device
        .map(&[Region::whole(&source)], HostAccess::Overwrite)?
        .wait()?;
    input.bytes_mut(0)?.fill(42);
    let target_map = device
        .map(&[Region::whole(&target)], HostAccess::Read)?
        .wait()?;
    // SAFETY: command never executes because the target is host-mapped.
    let result = unsafe {
        device.submit_mapped_readback(
            input,
            &[source.clone(), target.clone()],
            &[Region::whole(&target)],
            HostAccess::Read,
            |_, _| Ok(()),
        )
    }?
    .wait();
    assert!(matches!(result, Err(Error::Busy)));
    target_map.release()?.wait()?;
    assert_eq!(
        device
            .read(&source, |bytes| Ok(bytes.iter().all(|&b| b == 42)))?
            .wait(),
        Ok(true)
    );
    drop(source);
    drop(target);
    device.shutdown()
}
