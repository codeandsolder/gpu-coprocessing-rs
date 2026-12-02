use crate::{
    Completion, Error, HostAccess, HostBatch, HostMemory, Region, Result,
    completion::pair,
    mapping::{Mapping, Pointer},
};
use std::{
    collections::HashMap,
    ptr::NonNull,
    sync::{
        Arc, Mutex,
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
    const fn fits(self, limit: Self) -> bool {
        self.host <= limit.host && self.device <= limit.device
    }
    const fn add(self, other: Self) -> Self {
        Self {
            host: self.host + other.host,
            device: self.device + other.device,
        }
    }
    const fn sub(self, other: Self) -> Self {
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

/// Direction of a batch of memory transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransferDirection {
    /// Host writes become visible to the device.
    Upload,
    /// Device writes become visible to the host.
    Download,
}

/// One exact byte interval in a backend allocation.
pub struct Transfer<'a, A> {
    /// Native allocation leased by the runtime.
    pub allocation: &'a A,
    /// Logical byte offset.
    pub offset: usize,
    /// Nonzero length, within the allocation.
    pub len: usize,
}

/// Native device implementation. Created, used and destroyed exclusively on
/// its owning execution thread; no Send requirement on native state.
///
/// # Safety
/// Implementations must keep all allocations initialized, respect requested
/// budgets, retain resources until completion, and ensure that dropping a
/// failed backend/its allocations cannot race outstanding device access.
/// Host pointers must refer to stable initialized memory accessible from
/// any host thread until the allocation is released. Access is exclusive
/// while a host mapping exists; the backend may not relocate mapped storage. A successful finish establishes device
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
    /// Return a stable host mapping pointer.
    ///
    /// # Errors
    /// Returns Unsupported for device-only allocations.
    ///
    /// # Safety
    /// The caller must exclude all native accesses while host memory is
    /// borrowed, keep the allocation alive, and synchronize before reads.
    unsafe fn host_pointer(&mut self, allocation: &Self::Allocation) -> Result<NonNull<u8>>;

    /// Submit exact, nonoverlapping transfers in one ordered batch.
    /// Shared-memory backends need not copy any bytes.
    ///
    /// # Errors
    /// Returns driver errors or Unsupported for non-host-accessible memory.
    ///
    /// # Safety
    /// All ranges must be nonempty and in bounds, nonoverlapping on each
    /// allocation, with no concurrent host accesses. All allocations must
    /// remain live until finish establishes completion.
    unsafe fn transfer(
        &mut self,
        regions: &[Transfer<'_, Self::Allocation>],
        direction: TransferDirection,
    ) -> Result<()>;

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
    mapped: bool,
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
    stopping: bool,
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

    fn available_entry(&self, id: u64) -> Result<&Entry<B::Allocation>> {
        let entry = self.active.get(&id).ok_or(Error::Closed)?;
        if entry.mapped {
            return Err(Error::Busy);
        }
        Ok(entry)
    }

    fn transfer_regions(
        &mut self,
        regions: &[Region<B>],
        direction: TransferDirection,
    ) -> Result<()> {
        let native = regions
            .iter()
            .map(|region| {
                let entry = self.active.get(&region.buffer.0.id).ok_or(Error::Closed)?;
                Ok(Transfer {
                    allocation: &entry.allocation,
                    offset: region.offset,
                    len: region.len,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // SAFETY: the caller checked every range and excluded host access;
        // queued regions own the allocations until completion.
        let result = unsafe { self.backend.transfer(&native, direction) };
        self.finish(result)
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
                            mapped: false,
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
    worker: Mutex<Option<thread::JoinHandle<()>>>,
    worker_id: thread::ThreadId,
}

impl<B: Backend> Drop for Inner<B> {
    fn drop(&mut self) {
        // Close the channel before joining. If a detached command drops the
        // last reference on its own lane, the receiver will exit naturally.
        let (replacement, _) = mpsc::channel();
        drop(std::mem::replace(&mut self.tx, replacement));
        let worker = self
            .worker
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(worker) = worker
            && thread::current().id() != self.worker_id
        {
            let _ = worker.join();
        }
    }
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
    #[must_use = "Use the returned value or explicitly discard it"]
    pub fn len(&self) -> usize {
        self.0.len
    }
    /// Allocations are never empty.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Requested host/device access pattern.
    #[must_use = "Use the returned value or explicitly discard it"]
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
        let worker = thread::Builder::new()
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
                            stopping: false,
                        };
                        ready.send(Ok(()));
                        for command in rx {
                            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                command(&mut state);
                            }))
                            .is_err()
                            {
                                state.failed = true;
                                // SAFETY: the owning lane still holds every allocation.
                                let _ = unsafe { state.backend.finish() };
                            }
                            if state.stopping {
                                break;
                            }
                        }
                        // SAFETY: exclusive native lane, draining on shutdown.
                        let _ = unsafe { state.backend.finish() };
                    }
                    Err(error) => ready.send(Err(error)),
                }
            })
            .map_err(|error| Error::Driver(error.to_string()))?;
        if let Err(error) = completion.wait() {
            let _ = worker.join();
            return Err(error);
        }
        let worker_id = worker.thread().id();
        Ok(Self(Arc::new(Inner {
            tx,
            pending: Arc::new(AtomicUsize::new(0)),
            max_pending: limits.pending,
            worker: Mutex::new(Some(worker)),
            worker_id,
        })))
    }

    /// Drain the lane and destroy the native device before returning.
    /// Drop all buffers and mappings before shutdown. All cloned device
    /// handles become closed. Use this at process or daemon shutdown, even
    /// when the last device reference might otherwise be dropped on its lane.
    ///
    /// # Errors
    /// Returns Busy for live leases or reentry from the owning lane.
    /// Returns Closed if shutdown or native thread execution fails.
    pub fn shutdown(&self) -> Result<()> {
        if thread::current().id() == self.0.worker_id {
            return Err(Error::Busy);
        }
        let (sender, completion) = pair();
        self.0
            .tx
            .send(Box::new(move |state| {
                if state.active.is_empty() {
                    state.stopping = true;
                    sender.send(Ok(()));
                } else {
                    sender.send(Err(Error::Busy));
                }
            }))
            .map_err(|_| Error::Closed)?;
        completion.wait()?;
        let handle = self
            .0
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(handle) = handle {
            handle.join().map_err(|_| Error::Closed)?;
        }
        Ok(())
    }

    fn enqueue<T: Send + 'static>(
        &self,
        work: impl FnOnce(&mut State<B>) -> Result<T> + Send + 'static,
    ) -> Result<Completion<T>> {
        self.0
            .pending
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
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
                    mapped: false,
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
        let region = Region::whole(buffer);
        self.check(buffer)?;
        self.enqueue(move |state| {
            let entry = state.active.get(&region.buffer.0.id).ok_or(Error::Closed)?;
            if entry.mapped {
                return Err(Error::Busy);
            }
            // SAFETY: exclusive lane access, no outstanding host or device borrow.
            let pointer = unsafe { state.backend.host_pointer(&entry.allocation) }?;
            // SAFETY: stable initialized storage, exclusively borrowed here.
            let filled =
                fill(unsafe { std::slice::from_raw_parts_mut(pointer.as_ptr(), region.len) });
            let transferred = state.transfer_regions(&[region], TransferDirection::Upload);
            if transferred.is_err() {
                state.failed = true;
            }
            transferred.and(filled)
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
        let region = Region::whole(buffer);
        self.enqueue(move |state| {
            state.available_entry(region.buffer.0.id)?;
            state.transfer_regions(std::slice::from_ref(&region), TransferDirection::Download)?;
            let entry = state.active.get(&region.buffer.0.id).ok_or(Error::Closed)?;
            // SAFETY: exclusive lane access after successful transfer completion.
            let pointer = unsafe { state.backend.host_pointer(&entry.allocation) }?;
            // SAFETY: stable initialized storage with no concurrent native access.
            consume(unsafe { std::slice::from_raw_parts(pointer.as_ptr(), region.len) })
        })
    }

    /// Acquire exclusive host access to disjoint regions, in request order.
    /// Mapping locks the entire involved allocation against native access;
    /// unrelated buffers remain available. Download and upload are batched.
    ///
    /// # Errors
    /// Returns admission, foreign-buffer, overlap or backend errors. Busy
    /// also means one of the requested allocations is already mapped.
    pub fn map(
        &self,
        regions: &[Region<B>],
        access: HostAccess,
    ) -> Result<Completion<HostBatch<B>>> {
        if regions.is_empty() {
            return Err(Error::Range);
        }
        let mut intervals = Vec::with_capacity(regions.len());
        for region in regions {
            self.check(&region.buffer)?;
            if region.buffer.placement() != Placement::HostDevice {
                return Err(Error::Unsupported);
            }
            intervals.push((
                region.buffer.0.id,
                region.offset,
                region.offset + region.len,
            ));
        }
        intervals.sort_unstable();
        if intervals
            .windows(2)
            .any(|pair| matches!(pair, [(left_id, _, left_end), (right_id, right_start, _)] if left_id == right_id && left_end > right_start))
        {
            return Err(Error::Range);
        }
        let regions = regions.to_vec();
        self.enqueue(move |state| {
            let mut bases = HashMap::new();
            for region in &regions {
                let id = region.buffer.0.id;
                if let std::collections::hash_map::Entry::Vacant(slot) = bases.entry(id) {
                    let entry = state.active.get(&id).ok_or(Error::Closed)?;
                    if entry.mapped {
                        return Err(Error::Busy);
                    }
                    // SAFETY: the lane has exclusive access and no pending work.
                    let pointer = unsafe { state.backend.host_pointer(&entry.allocation) }?;
                    slot.insert(pointer);
                }
            }
            if access.downloads() {
                state.transfer_regions(&regions, TransferDirection::Download)?;
            }
            let pointers = regions
                .iter()
                .map(|region| {
                    let base = bases.get(&region.buffer.0.id).ok_or(Error::Closed)?;
                    // SAFETY: the range was checked on construction and the base
                    // points to the entire stable initialized allocation.
                    let address =
                        unsafe { NonNull::new_unchecked(base.as_ptr().add(region.offset)) };
                    Ok(Pointer {
                        address,
                        len: region.len,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            for id in bases.keys() {
                if let Some(entry) = state.active.get_mut(id) {
                    entry.mapped = true;
                }
            }
            Ok(HostBatch(Some(Mapping {
                regions,
                pointers,
                access,
            })))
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
                        .ok_or(Error::Closed)
                        .and_then(|entry| {
                            if entry.mapped {
                                Err(Error::Busy)
                            } else {
                                Ok(&entry.allocation)
                            }
                        })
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

// Release commands bypass admission: a full queue must never prevent an
// exclusive host mapping from relinquishing ownership. The number of such
// commands is bounded by the number of live allocation leases.
pub fn release_mapping<B: Backend>(mapping: Mapping<B>) -> Result<Completion<()>> {
    let device = mapping
        .regions
        .first()
        .ok_or(Error::Range)?
        .buffer
        .0
        .device
        .clone();
    let (sender, completion) = pair();
    let command = Box::new(move |state: &mut State<B>| {
        let Mapping {
            regions,
            pointers,
            access,
        } = mapping;
        drop(pointers);
        let result = if state.failed {
            Err(Error::Closed)
        } else if access.uploads() {
            state.transfer_regions(&regions, TransferDirection::Upload)
        } else {
            Ok(())
        };
        if result.is_err() {
            state.failed = true;
        }
        for region in &regions {
            let id = region.buffer.0.id;
            if let Some(entry) = state.active.get_mut(&id) {
                entry.mapped = false;
            }
        }
        drop(regions);
        sender.send(result);
    });
    device.0.tx.send(command).map_err(|_| Error::Closed)?;
    Ok(completion)
}
