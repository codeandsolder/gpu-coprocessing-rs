use crate::{Completion, Error, HostMemory, Result, completion::pair};
use std::{
    collections::HashMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
};

/// Requested access pattern, independent of GPU topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    /// Host IO and device work; shared memory or a persistent DMA mirror.
    HostDevice,
    /// Device-only work; no mandatory host mirror.
    Device,
}

/// Actual allocation cost, including persistent staging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Memory {
    /// Bytes charged against the host allocation budget.
    pub host: usize,
    /// Bytes charged against the device allocation budget.
    pub device: usize,
}

impl Memory {
    fn fits(self, limit: Self) -> bool {
        self.host <= limit.host && self.device <= limit.device
    }
    fn add(self, other: Self) -> Self {
        Self {
            host: self.host + other.host,
            device: self.device + other.device,
        }
    }
    fn sub(self, other: Self) -> Self {
        Self {
            host: self.host - other.host,
            device: self.device - other.device,
        }
    }
}

/// Hard limits on persistent allocations and outstanding work.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Host and device budgets.
    pub memory: Memory,
    /// Maximum queued plus running operations; release commands are exempt.
    pub pending: usize,
}

/// Live allocation statistics, including idle pooled allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Statistics {
    /// Reserved memory, including idle buffers.
    pub reserved: Memory,
    /// Number of active allocations.
    pub active: usize,
    /// Number of reusable idle allocations.
    pub idle: usize,
}

/// Capabilities of the selected native device, independent of CPU architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// Backend identifier.
    pub backend: &'static str,
    /// Host-device allocations can share one physical allocation.
    pub shared_host_memory: bool,
    /// The backend can attempt to import caller-owned aligned memory.
    pub host_import: bool,
    /// Required alignment if known; the driver can impose additional constraints.
    pub import_alignment: Option<usize>,
}

/// Native device implementation. Created, used and destroyed exclusively on
/// its owning execution thread; no Send requirement on native state.
///
/// # Safety
/// Implementations must keep all allocations initialized, respect requested
/// budgets, retain resources until completion, and ensure that dropping a
/// failed backend/its allocations cannot race outstanding device access.
/// Host slices must be valid, initialized and exclusively accessible to the
/// host for their borrow duration. A successful finish establishes device
/// completion and visibility. Allocations must own their native resources.
pub unsafe trait Backend: 'static {
    /// Backend-owned allocation.
    type Allocation: 'static;
    /// Device and memory capabilities.
    fn capabilities(&self) -> Capabilities;
    /// Allocate an initialized buffer, charging actual persistent memory.
    ///
    /// # Errors
    /// Returns allocation/placement/budget errors.
    ///
    /// # Safety
    /// Caller owns the native lane and ensures all prior device accesses
    /// to the allocation have completed, except for ordered queue operations.
    unsafe fn allocate(
        &mut self,
        bytes: usize,
        placement: Placement,
        available: Memory,
    ) -> Result<(Self::Allocation, Memory)>;
    /// Import an existing aligned allocation, preserving its contents.
    ///
    /// # Errors
    /// Returns Unsupported when native import is unavailable, or allocation errors.
    ///
    /// # Safety
    /// Caller owns the native lane and ensures all prior device accesses
    /// to the allocation have completed, except for ordered queue operations.
    unsafe fn import(
        &mut self,
        _memory: HostMemory,
        _available: Memory,
    ) -> Result<(Self::Allocation, Memory)> {
        Err(Error::Unsupported)
    }
    /// Clear an allocation before granting a new lease.
    ///
    /// # Errors
    /// Returns driver errors.
    ///
    /// # Safety
    /// Caller owns the native lane and ensures all prior device accesses
    /// to the allocation have completed, except for ordered queue operations.
    unsafe fn clear(&mut self, allocation: &Self::Allocation) -> Result<()>;
    /// Exclusive host staging/mapping access, before upload.
    ///
    /// # Errors
    /// Returns Unsupported for device-only allocations.
    ///
    /// # Safety
    /// Caller owns the native lane and ensures all prior device accesses
    /// to the allocation have completed, except for ordered queue operations.
    unsafe fn host_write<'a>(
        &mut self,
        allocation: &'a mut Self::Allocation,
    ) -> Result<&'a mut [u8]>;
    /// Make host writes visible to device work.
    ///
    /// # Errors
    /// Returns driver errors.
    ///
    /// # Safety
    /// Caller owns the native lane and ensures all prior device accesses
    /// to the allocation have completed, except for ordered queue operations.
    unsafe fn upload(&mut self, allocation: &Self::Allocation) -> Result<()>;
    /// Make device writes visible to subsequent host reads.
    ///
    /// # Errors
    /// Returns driver errors.
    ///
    /// # Safety
    /// Caller owns the native lane and ensures all prior device accesses
    /// to the allocation have completed, except for ordered queue operations.
    unsafe fn download(&mut self, allocation: &Self::Allocation) -> Result<()>;
    /// Read the host mapping after download and successful finish.
    ///
    /// # Errors
    /// Returns Unsupported for device-only allocations.
    ///
    /// # Safety
    /// Caller owns the native lane and ensures all prior device accesses
    /// to the allocation have completed, except for ordered queue operations.
    unsafe fn host_read<'a>(&mut self, allocation: &'a Self::Allocation) -> Result<&'a [u8]>;
    /// Establish completion before returning ownership to the caller.
    ///
    /// # Errors
    /// Returns driver or device-loss errors.
    ///
    /// # Safety
    /// Caller owns the native lane and ensures all prior device accesses
    /// to the allocation have completed, except for ordered queue operations.
    unsafe fn finish(&mut self) -> Result<()>;
}

struct Entry<A> {
    allocation: A,
    bytes: usize,
    placement: Placement,
    cost: Memory,
    reusable: bool,
}

struct State<B: Backend> {
    // Drop allocations before the owning native context.
    active: HashMap<u64, Entry<B::Allocation>>,
    idle: Vec<Entry<B::Allocation>>,
    backend: B,
    reserved: Memory,
    limit: Memory,
    next: u64,
    failed: bool,
}

impl<B: Backend> State<B> {
    fn finish<T>(&mut self, result: Result<T>) -> Result<T> {
        // SAFETY: all work was submitted on the owning native lane.
        if let Err(error) = unsafe { self.backend.finish() } {
            self.failed = true;
            return Err(error);
        }
        result
    }

    fn acquire(&mut self, bytes: usize, placement: Placement) -> Result<u64> {
        if bytes == 0 {
            return Err(Error::Range);
        }
        let id = self.next;
        self.next = id.checked_add(1).ok_or(Error::Range)?;
        let entry = if let Some(index) = self
            .idle
            .iter()
            .position(|e| e.bytes == bytes && e.placement == placement)
        {
            let entry = self.idle.swap_remove(index);
            // SAFETY: idle allocation has no live lease or pending work.
            let result = unsafe { self.backend.clear(&entry.allocation) };
            if let Err(error) = self.finish(result) {
                self.reserved = self.reserved.sub(entry.cost);
                return Err(error);
            }
            entry
        } else {
            loop {
                // SAFETY: the owning lane exclusively allocates within its budget.
                match unsafe {
                    self.backend
                        .allocate(bytes, placement, self.limit.sub(self.reserved))
                } {
                    Ok((allocation, cost)) => {
                        if !cost.fits(self.limit.sub(self.reserved)) {
                            self.failed = true;
                            return Err(Error::Budget);
                        }
                        self.reserved = self.reserved.add(cost);
                        break Entry {
                            allocation,
                            bytes,
                            placement,
                            cost,
                            reusable: true,
                        };
                    }
                    Err(Error::Budget) if !self.idle.is_empty() => {
                        if let Some(old) = self.idle.pop() {
                            self.reserved = self.reserved.sub(old.cost);
                        }
                    }
                    Err(error) => return Err(error),
                }
            }
        };
        self.active.insert(id, entry);
        Ok(id)
    }
}

type Command<B> = Box<dyn FnOnce(&mut State<B>) + Send>;

struct Inner<B: Backend> {
    tx: mpsc::Sender<Command<B>>,
    pending: Arc<AtomicUsize>,
    max_pending: usize,
}

/// A device-owned asynchronous execution lane. Clones share the same context,
/// pools, admission limits and command order.
pub struct Device<B: Backend>(Arc<Inner<B>>);

impl<B: Backend> Clone for Device<B> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

struct Lease<B: Backend> {
    device: Device<B>,
    id: u64,
    len: usize,
    placement: Placement,
}

impl<B: Backend> Drop for Lease<B> {
    fn drop(&mut self) {
        let id = self.id;
        let _ = self.device.0.tx.send(Box::new(move |state| {
            if let Some(entry) = state.active.remove(&id) {
                if entry.reusable {
                    state.idle.push(entry);
                } else {
                    state.reserved = state.reserved.sub(entry.cost);
                }
            }
        }));
    }
}

/// Shared ownership of one allocation. All native accesses are serialized
/// by its owning lane. A queued command retains its leases until completion.
pub struct Buffer<B: Backend>(Arc<Lease<B>>);

impl<B: Backend> Clone for Buffer<B> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<B: Backend> Buffer<B> {
    /// Logical allocation length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len
    }
    /// Allocations are never empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }
    /// Requested host/device access pattern.
    #[must_use]
    pub fn placement(&self) -> Placement {
        self.0.placement
    }
}

struct Admission(Arc<AtomicUsize>);
impl Drop for Admission {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

impl<B: Backend> Device<B> {
    /// Start a dedicated native lane and initialize its driver on that thread.
    ///
    /// # Errors
    /// Returns initialization or invalid-limits errors.
    pub fn open(
        limits: Limits,
        factory: impl FnOnce() -> Result<B> + Send + 'static,
    ) -> Result<Self> {
        if limits.pending == 0 {
            return Err(Error::Range);
        }
        let (tx, rx) = mpsc::channel::<Command<B>>();
        let (ready, completion) = pair();
        thread::Builder::new()
            .name("gpu-coprocessor".into())
            .spawn(move || {
                match factory() {
                    Ok(backend) => {
                        let mut state = State {
                            active: HashMap::new(),
                            idle: Vec::new(),
                            backend,
                            reserved: Memory { host: 0, device: 0 },
                            limit: limits.memory,
                            next: 0,
                            failed: false,
                        };
                        ready.send(Ok(()));
                        for command in rx {
                            command(&mut state);
                        }
                        // SAFETY: exclusive native lane, draining on shutdown.
                        let _ = unsafe { state.backend.finish() };
                    }
                    Err(error) => ready.send(Err(error)),
                }
            })
            .map_err(|error| Error::Driver(error.to_string()))?;
        completion.wait()?;
        Ok(Self(Arc::new(Inner {
            tx,
            pending: Arc::new(AtomicUsize::new(0)),
            max_pending: limits.pending,
        })))
    }

    fn enqueue<T: Send + 'static>(
        &self,
        work: impl FnOnce(&mut State<B>) -> Result<T> + Send + 'static,
    ) -> Result<Completion<T>> {
        self.0
            .pending
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < self.0.max_pending).then(|| n + 1)
            })
            .map_err(|_| Error::Busy)?;
        let admission = Admission(Arc::clone(&self.0.pending));
        let (sender, completion) = pair();
        let command = Box::new(move |state: &mut State<B>| {
            let result = if state.failed {
                Err(Error::Closed)
            } else {
                work(state)
            };
            drop(admission);
            sender.send(result);
        });
        self.0.tx.send(command).map_err(|_| Error::Closed)?;
        Ok(completion)
    }

    fn check(&self, buffer: &Buffer<B>) -> Result<()> {
        if Arc::ptr_eq(&self.0, &buffer.0.device.0) {
            Ok(())
        } else {
            Err(Error::ForeignBuffer)
        }
    }

    /// Lease a reusable initialized allocation.
    ///
    /// # Errors
    /// Returns admission, allocation or budget failures.
    pub fn allocate(&self, bytes: usize, placement: Placement) -> Result<Completion<Buffer<B>>> {
        let device = self.clone();
        self.enqueue(move |state| {
            let id = state.acquire(bytes, placement)?;
            Ok(Buffer(Arc::new(Lease {
                device,
                id,
                len: bytes,
                placement,
            })))
        })
    }

    /// Transfer ownership of an aligned initialized allocation into the device.
    /// Imported allocations are released rather than cached when their last
    /// lease is dropped.
    ///
    /// # Errors
    /// Returns admission, capability, alignment or memory budget errors.
    pub fn import(&self, memory: HostMemory) -> Result<Completion<Buffer<B>>> {
        let device = self.clone();
        let bytes = memory.len();
        self.enqueue(move |state| {
            let id = state.next;
            state.next = id.checked_add(1).ok_or(Error::Range)?;
            // Evict idle storage before attempting a consuming import.
            for old in state.idle.drain(..) {
                state.reserved = state.reserved.sub(old.cost);
            }
            let available = state.limit.sub(state.reserved);
            // SAFETY: uniquely owned memory transferred to the owning lane.
            let (allocation, cost) = unsafe { state.backend.import(memory, available) }?;
            if !cost.fits(available) {
                state.failed = true;
                return Err(Error::Budget);
            }
            state.reserved = state.reserved.add(cost);
            state.active.insert(
                id,
                Entry {
                    allocation,
                    bytes,
                    placement: Placement::HostDevice,
                    cost,
                    reusable: false,
                },
            );
            Ok(Buffer(Arc::new(Lease {
                device,
                id,
                len: bytes,
                placement: Placement::HostDevice,
            })))
        })
    }

    /// Release idle pooled storage without affecting live leases.
    ///
    /// # Errors
    /// Returns admission or closed-device errors.
    pub fn trim(&self) -> Result<Completion<()>> {
        self.enqueue(|state| {
            for old in state.idle.drain(..) {
                state.reserved = state.reserved.sub(old.cost);
            }
            Ok(())
        })
    }

    /// Fill a host-accessible allocation directly, then upload if required.
    /// The callback executes on the native lane and must not wait on this
    /// same device. Host storage is initialized but can contain stale device
    /// contents; use this operation for replacement, not read-modify-write.
    ///
    /// # Errors
    /// Returns admission, ownership or backend failures.
    pub fn write(
        &self,
        buffer: &Buffer<B>,
        fill: impl FnOnce(&mut [u8]) -> Result<()> + Send + 'static,
    ) -> Result<Completion<()>> {
        self.check(buffer)?;
        let lease = buffer.clone();
        self.enqueue(move |state| {
            let entry = state.active.get_mut(&lease.0.id).ok_or(Error::Closed)?;
            // SAFETY: the lane holds exclusive access and all previous work completed.
            fill(unsafe { state.backend.host_write(&mut entry.allocation) }?)?;
            // SAFETY: host borrow ended; allocation remains leased through completion.
            let result = unsafe { state.backend.upload(&entry.allocation) };
            state.finish(result)
        })
    }

    /// Download only when needed and consume the host mapping directly.
    ///
    /// # Errors
    /// Returns admission, ownership or backend failures.
    pub fn read<T: Send + 'static>(
        &self,
        buffer: &Buffer<B>,
        consume: impl FnOnce(&[u8]) -> Result<T> + Send + 'static,
    ) -> Result<Completion<T>> {
        self.check(buffer)?;
        let lease = buffer.clone();
        self.enqueue(move |state| {
            let entry = state.active.get(&lease.0.id).ok_or(Error::Closed)?;
            // SAFETY: allocation is live, exclusively accessed on this lane.
            let result = unsafe { state.backend.download(&entry.allocation) };
            state.finish(result)?;
            let entry = state.active.get(&lease.0.id).ok_or(Error::Closed)?;
            // SAFETY: finish succeeded; allocation remains live during the borrow.
            consume(unsafe { state.backend.host_read(&entry.allocation) }?)
        })
    }

    /// Submit native work using scoped allocation handles. Completion is
    /// established even if the operation returns an error.
    ///
    /// # Safety
    /// The operation must use only leased buffers in their bounds, the
    /// device's ordered native queue, and not retain native handles or use
    /// them asynchronously after completion. It must not panic or reenter
    /// this lane. Any additional native memory is the caller's responsibility.
    ///
    /// # Errors
    /// Returns admission, ownership, native operation or completion failures.
    pub unsafe fn submit<T: Send + 'static>(
        &self,
        buffers: &[Buffer<B>],
        operation: impl FnOnce(&mut B, &[&B::Allocation]) -> Result<T> + Send + 'static,
    ) -> Result<Completion<T>> {
        for buffer in buffers {
            self.check(buffer)?;
        }
        let leases = buffers.to_vec();
        self.enqueue(move |state| {
            let allocations = leases
                .iter()
                .map(|lease| {
                    state
                        .active
                        .get(&lease.0.id)
                        .map(|entry| &entry.allocation)
                        .ok_or(Error::Closed)
                })
                .collect::<Result<Vec<_>>>()?;
            let result = operation(&mut state.backend, &allocations);
            state.finish(result)
        })
    }

    /// Discover capabilities of the opened device.
    ///
    /// # Errors
    /// Returns admission or closed-device errors.
    pub fn capabilities(&self) -> Result<Completion<Capabilities>> {
        self.enqueue(|state| Ok(state.backend.capabilities()))
    }

    /// Inspect live and pooled allocation usage in command order.
    ///
    /// # Errors
    /// Returns admission or closed-device errors.
    pub fn statistics(&self) -> Result<Completion<Statistics>> {
        self.enqueue(|state| {
            Ok(Statistics {
                reserved: state.reserved,
                active: state.active.len(),
                idle: state.idle.len(),
            })
        })
    }
}
