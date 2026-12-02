use crate::{
    Completion, Error, FenceWait, HostAccess, HostBatch, HostMemory, Region, Result,
    completion::pair,
    mapping::{Mapping, Pointer},
    schedule::{Command, Flight, Message, Scheduler},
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
    /// Maximum independently fenced GPU execution slots (in addition to the control slot).
    pub streams: usize,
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
    /// Number of independently fenced native execution slots.
    pub streams: usize,
    /// Peak number of simultaneously outstanding native fences since opening.
    pub peak_in_flight: usize,
}

/// Capabilities of the selected native device, independent of CPU architecture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    /// Backend identifier.
    pub backend: &'static str,
    /// Number of distinct native queues/streams, including control.
    pub native_queues: usize,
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

/// Native device implementation.
///
/// Native state is created, mutated and destroyed on its owning execution
/// thread. Only detached fence waits run on other threads.
///
/// # Safety
/// Implementations must initialize allocations when clear succeeds, respect
/// requested budgets, retain resources until completion, and ensure that dropping a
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
    /// Allocate native storage, charging actual persistent memory.
    /// No GPU work may be submitted here. The runtime initializes storage
    /// with clear before publishing the allocation.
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
    /// No GPU work may be submitted here; the runtime uploads imported bytes.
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

    /// Configure up to the requested number of independently fenced execution slots.
    /// Slot zero is reserved for ordered control operations.
    ///
    /// # Errors
    /// Returns initialization or capability errors.
    fn configure_slots(&mut self, requested: usize) -> Result<usize>;

    /// Select an idle native slot (zero is the control slot).
    ///
    /// # Safety
    /// No pending native work or waiter may still use the selected slot.
    unsafe fn select_slot(&mut self, slot: usize);

    /// Seal the selected slot and return a sleeping completion wait.
    /// None means completion and visibility have already been established.
    ///
    /// # Errors
    /// Returns driver errors if completion cannot be recorded.
    ///
    /// # Safety
    /// Only the owning lane may seal a slot. All referenced resources and
    /// the slot remain alive and unavailable for reuse until the wait returns.
    /// On any error the runtime drains the device before releasing resources.
    unsafe fn seal(&mut self) -> Result<Option<FenceWait>>;

    /// Drain every queue after a completion failure or at shutdown.
    ///
    /// # Errors
    /// Returns an error when quiescence cannot be established. The runtime
    /// then retains allocations and quarantines the native owner.
    ///
    /// # Safety
    /// Called only on the owning lane. Success guarantees all accesses
    /// completed or terminal device loss makes reclamation legal.
    unsafe fn drain(&mut self) -> Result<()>;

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

pub struct State<B: Backend> {
    // Waiter threads must be joined before allocations and backend are dropped.
    scheduler: Scheduler<B>,
    // Drop allocations before the owning native context.
    active: HashMap<u64, Entry<B::Allocation>>,
    idle: Vec<Entry<B::Allocation>>,
    backend: B,
    reserved: Memory,
    limit: Memory,
    next: u64,
    failed: bool,
    quarantined: bool,
    pub(crate) stopping: bool,
}

impl<B: Backend> State<B> {
    fn finish<T>(&mut self, result: Result<T>) -> Result<T> {
        // SAFETY: all work was submitted on the owning native lane.
        if let Err(error) = unsafe { self.backend.finish() } {
            self.poison();
            return Err(error);
        }
        result
    }

    fn poison(&mut self) {
        self.failed = true;
        // SAFETY: only the owning lane issues driver work; draining all
        // queues establishes quiescence before error-path lease release.
        self.quarantined = unsafe { self.backend.drain() }.is_err();
    }

    fn release_entry(&mut self, entry: Entry<B::Allocation>) {
        if entry.reusable || self.quarantined {
            self.idle.push(entry);
        } else {
            self.reserved = self.reserved.sub(entry.cost);
        }
    }

    fn discard_entry(&mut self, mut entry: Entry<B::Allocation>) {
        entry.reusable = false;
        self.release_entry(entry);
    }

    fn launch(&mut self, slot: usize, flight: Flight<B>) {
        // SAFETY: dispatch selected an idle slot; flight retains its leases.
        match unsafe { self.backend.seal() } {
            Ok(Some(wait)) => {
                if let Err(flight) = self.scheduler.start(slot, wait, flight) {
                    self.poison();
                    (flight.retire)(self, Err(Error::Closed));
                }
            }
            Ok(None) => (flight.retire)(self, Ok(())),
            Err(error) => {
                self.poison();
                (flight.retire)(self, Err(error));
            }
        }
    }

    fn retire(&mut self, slot: usize, result: Result<()>) {
        if result.is_err() {
            self.poison();
        }
        if let Some(flight) = self.scheduler.take(slot) {
            (flight.retire)(self, result);
        }
    }

    fn dispatch(&mut self, command: Command<B>, slot: usize) {
        // SAFETY: scheduler excludes all pending work on this slot and all
        // allocation hazards. Slot zero is never used asynchronously.
        unsafe {
            self.backend.select_slot(slot);
        }
        (command.action)(self, slot, command.ids.unwrap_or_default());
    }

    fn process(&mut self, message: Message<B>) {
        match message {
            Message::Work(command) => self.scheduler.push(command),
            Message::Complete(slot, outcome) => self.retire(slot, outcome),
            Message::Stop => self.scheduler.stop(),
        }
    }

    fn run(&mut self, rx: &mpsc::Receiver<Message<B>>) -> Result<()> {
        while !self.stopping {
            // Process at most one incoming message before dispatch, so
            // continuous submission cannot starve the ready queue.
            if let Ok(message) = rx.try_recv()
                && std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.process(message)))
                    .is_err()
            {
                self.poison();
            }
            if let Some((command, slot)) = self.scheduler.next() {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    self.dispatch(command, slot);
                }))
                .is_err()
                {
                    self.poison();
                }
                continue;
            }
            if self.stopping {
                break;
            }
            match rx.recv() {
                Ok(message) => {
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        self.process(message);
                    }))
                    .is_err()
                    {
                        self.poison();
                    }
                }
                Err(_) => break,
            }
        }
        // SAFETY: global stop is dispatched only after all preceding flights.
        let result = unsafe { self.backend.drain() };
        self.quarantined = result.is_err();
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
        unsafe { self.backend.transfer(&native, direction) }
    }

    fn map_regions(&mut self, regions: Vec<Region<B>>, access: HostAccess) -> Result<HostBatch<B>> {
        let mut bases = HashMap::new();
        for region in &regions {
            let id = region.buffer.0.id;
            if let std::collections::hash_map::Entry::Vacant(slot) = bases.entry(id) {
                let entry = self.active.get(&id).ok_or(Error::Closed)?;
                if entry.mapped {
                    return Err(Error::Busy);
                }
                // SAFETY: the lane owns this allocation. The raw pointer
                // is not dereferenced or exposed until its fence completes.
                let pointer = unsafe { self.backend.host_pointer(&entry.allocation) }?;
                slot.insert(pointer);
            }
        }
        if access.downloads() {
            self.transfer_regions(&regions, TransferDirection::Download)?;
        }
        let pointers = regions
            .iter()
            .map(|region| {
                let base = bases.get(&region.buffer.0.id).ok_or(Error::Closed)?;
                // SAFETY: the range was checked on construction and the base
                // points to the entire stable initialized allocation.
                let address = unsafe { NonNull::new_unchecked(base.as_ptr().add(region.offset)) };
                Ok(Pointer {
                    address,
                    len: region.len,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        for id in bases.keys() {
            if let Some(entry) = self.active.get_mut(id) {
                entry.mapped = true;
            }
        }
        Ok(HostBatch(Some(Mapping {
            regions,
            pointers,
            access,
        })))
    }

    fn upload_mapping(&mut self, mapping: Mapping<B>) -> Result<()> {
        let Mapping {
            regions,
            pointers,
            access,
        } = mapping;
        drop(pointers);
        let result = if access.uploads() {
            self.transfer_regions(&regions, TransferDirection::Upload)
        } else {
            Ok(())
        };
        // Same selected native queue owns the uploaded data until its
        // fence retires. There is no host mapping after this point.
        for region in &regions {
            if let Some(entry) = self.active.get_mut(&region.buffer.0.id) {
                entry.mapped = false;
            }
        }
        if result.is_err() {
            self.failed = true;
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
            self.idle.swap_remove(index)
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
        // SAFETY: exclusively owned storage, not exposed to any other work.
        let result = unsafe { self.backend.clear(&entry.allocation) };
        if let Err(error) = self.finish(result) {
            self.discard_entry(entry);
            return Err(error);
        }
        self.active.insert(id, entry);
        Ok(id)
    }
}

struct Inner<B: Backend> {
    tx: mpsc::Sender<Message<B>>,
    pending: Arc<AtomicUsize>,
    limits: Limits,
    worker: Mutex<Option<thread::JoinHandle<Result<()>>>>,
    worker_id: thread::ThreadId,
}

impl<B: Backend> Drop for Inner<B> {
    fn drop(&mut self) {
        // Completion workers hold channel senders, so shutdown is an
        // explicit ordered message rather than channel disconnection.
        let _ = self.tx.send(Message::Stop);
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

/// One device owner with bounded independently fenced execution slots.
///
/// Clones share context, allocation pools and admission. Disjoint allocation
/// sets can execute concurrently; overlapping sets retain submission order.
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
        let _ = self.device.0.tx.send(Message::Work(Command {
            ids: Some(vec![id]),
            asynchronous: false,
            action: Box::new(move |state, _, _| {
                if let Some(entry) = state.active.remove(&id) {
                    state.release_entry(entry);
                }
            }),
        }));
    }
}

/// Shared ownership of one allocation.
///
/// Native accesses to the same allocation are ordered by its owning lane.
/// A queued command reserves the allocation until its fence completes.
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
    /// The factory receives the configured asynchronous slot count.
    ///
    /// # Errors
    /// Returns initialization or invalid-limits errors.
    pub fn open(
        limits: Limits,
        factory: impl FnOnce(usize) -> Result<B> + Send + 'static,
    ) -> Result<Self> {
        if limits.pending == 0 || limits.streams == 0 {
            return Err(Error::Range);
        }
        let (tx, rx) = mpsc::channel::<Message<B>>();
        let worker_tx = tx.clone();
        let (ready, completion) = pair();
        let worker = thread::Builder::new()
            .name("gpu-coprocessor".into())
            .spawn(move || {
                let initialize = || {
                    let mut backend = factory(limits.streams)?;
                    let count = backend.configure_slots(limits.streams)?;
                    if count == 0 || count > limits.streams {
                        return Err(Error::Range);
                    }
                    let scheduler = Scheduler::new(count, &worker_tx)?;
                    Ok(State {
                        scheduler,
                        active: HashMap::new(),
                        idle: Vec::new(),
                        backend,
                        reserved: Memory { host: 0, device: 0 },
                        limit: limits.memory,
                        next: 0,
                        failed: false,
                        quarantined: false,
                        stopping: false,
                    })
                };
                match initialize() {
                    Ok(mut state) => {
                        drop(worker_tx);
                        ready.send(Ok(()));
                        let result = state.run(&rx);
                        if state.quarantined {
                            // Driver could not establish quiescence. Never
                            // unmap/free potentially DMA-accessed memory. The
                            // bounded native owner is quarantined until process exit.
                            let State {
                                scheduler,
                                active,
                                idle,
                                backend,
                                ..
                            } = state;
                            drop(scheduler);
                            std::mem::forget((active, idle, backend));
                        }
                        result
                    }
                    Err(error) => {
                        ready.send(Err(error.clone()));
                        Err(error)
                    }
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
            limits,
            worker: Mutex::new(Some(worker)),
            worker_id,
        })))
    }

    /// Immutable configured admission and memory limits.
    #[must_use = "Use configured limits before planning a native workload"]
    pub fn limits(&self) -> Limits {
        self.0.limits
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
            .send(Message::Work(Command {
                ids: None,
                asynchronous: false,
                action: Box::new(move |state, _, _| {
                    if state.active.is_empty() {
                        state.stopping = true;
                        sender.send(Ok(()));
                    } else {
                        sender.send(Err(Error::Busy));
                    }
                }),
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
            handle.join().map_err(|_| Error::Closed)??;
        }
        Ok(())
    }

    fn admit(&self) -> Result<Admission> {
        self.0
            .pending
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < self.0.limits.pending).then(|| n + 1)
            })
            .map_err(|_| Error::Busy)?;
        Ok(Admission(Arc::clone(&self.0.pending)))
    }

    fn enqueue<T: Send + 'static>(
        &self,
        ids: Option<Vec<u64>>,
        work: impl FnOnce(&mut State<B>) -> Result<T> + Send + 'static,
    ) -> Result<Completion<T>> {
        let admission = self.admit()?;
        let (sender, completion) = pair();
        self.0
            .tx
            .send(Message::Work(Command {
                ids,
                asynchronous: false,
                action: Box::new(move |state, _, _| {
                    let result = if state.failed {
                        // Drop captured leases before publishing completion.
                        // A caller may immediately release its own leases and
                        // enqueue a global shutdown barrier after observing it.
                        drop(work);
                        Err(Error::Closed)
                    } else {
                        work(state)
                    };
                    drop(admission);
                    sender.send(result);
                }),
            }))
            .map_err(|_| Error::Closed)?;
        Ok(completion)
    }

    fn enqueue_native<P: 'static, T: Send + 'static>(
        &self,
        ids: Vec<u64>,
        work: impl FnOnce(&mut State<B>) -> Result<P> + Send + 'static,
        after: impl FnOnce(&mut State<B>, P) -> Result<T> + Send + 'static,
    ) -> Result<Completion<T>> {
        let admission = self.admit()?;
        let (sender, completion) = pair();
        self.0
            .tx
            .send(Message::Work(Command {
                ids: Some(ids),
                asynchronous: true,
                action: Box::new(move |state, slot, ids| {
                    if state.failed {
                        // The rejected callbacks can own buffer leases or an
                        // exclusive input mapping. Return them before waking
                        // a caller that can immediately shut down the device.
                        drop(work);
                        drop(after);
                        drop(admission);
                        sender.send(Err(Error::Closed));
                        return;
                    }
                    let result = work(state);
                    // Even an operation returning an error may have submitted
                    // native commands. Retain the access set through its fence.
                    state.launch(
                        slot,
                        Flight {
                            ids,
                            retire: Box::new(move |state, outcome| {
                                let result = outcome.and(result).and_then(|value| {
                                    if state.failed {
                                        Err(Error::Closed)
                                    } else {
                                        after(state, value)
                                    }
                                });
                                drop(admission);
                                sender.send(result);
                            }),
                        },
                    );
                }),
            }))
            .map_err(|_| Error::Closed)?;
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
        self.enqueue(None, move |state| {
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
        self.enqueue(None, move |state| {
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
            let entry = Entry {
                allocation,
                bytes,
                placement: Placement::HostDevice,
                cost,
                reusable: false,
                mapped: false,
            };
            // SAFETY: imported host storage is owned and not externally
            // accessible, and the control slot is reserved by this command.
            let result = unsafe {
                state.backend.transfer(
                    &[Transfer {
                        allocation: &entry.allocation,
                        offset: 0,
                        len: bytes,
                    }],
                    TransferDirection::Upload,
                )
            };
            if let Err(error) = state.finish(result) {
                state.discard_entry(entry);
                return Err(error);
            }
            state.active.insert(id, entry);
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
        self.enqueue(None, |state| {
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
        self.enqueue_native(
            vec![buffer.0.id],
            move |state| {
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
            },
            |_, ()| Ok(()),
        )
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
        self.enqueue_native(
            vec![buffer.0.id],
            move |state| {
                state.available_entry(region.buffer.0.id)?;
                state
                    .transfer_regions(std::slice::from_ref(&region), TransferDirection::Download)?;
                Ok(region)
            },
            move |state, region| {
                let entry = state.active.get(&region.buffer.0.id).ok_or(Error::Closed)?;
                // SAFETY: exclusive lane access after successful transfer completion.
                let pointer = unsafe { state.backend.host_pointer(&entry.allocation) }?;
                // SAFETY: stable initialized storage with no concurrent native access.
                consume(unsafe { std::slice::from_raw_parts(pointer.as_ptr(), region.len) })
            },
        )
    }

    fn check_regions(&self, regions: &[Region<B>]) -> Result<Vec<u64>> {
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
        let mut ids = intervals.iter().map(|(id, _, _)| *id).collect::<Vec<_>>();
        ids.dedup();
        Ok(ids)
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
        let ids = self.check_regions(regions)?;
        let regions = regions.to_vec();
        let work = move |state: &mut State<B>| state.map_regions(regions, access);
        if access.downloads() {
            self.enqueue_native(ids, work, |_, mapping| Ok(mapping))
        } else {
            self.enqueue(Some(ids), work)
        }
    }

    /// Submit native work using scoped allocation handles. Completion is
    /// established even if the operation returns an error.
    ///
    /// # Safety
    /// The operation must use only leased buffers in their bounds, the
    /// selected native queue. Do not retain native handles or change slot
    /// selection; all referenced resources must remain live through completion. It must not panic or reenter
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
        let ids = buffers.iter().map(|buffer| buffer.0.id).collect();
        let leases = buffers.to_vec();
        self.enqueue_native(
            ids,
            move |state| {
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
                operation(&mut state.backend, &allocations)
            },
            |_, value| Ok(value),
        )
    }

    /// Consume an exclusive host mapping, submit native work and return
    /// exact readback regions, all under one runtime completion.
    /// Backends may synchronize internally when recording a native chain.
    ///
    /// The caller can fill pinned/shared input off-lane, then submit upload,
    /// native work and known-length output DMA together. Readback is exposed
    /// only after the selected slot establishes completion. Additional
    /// allocations (including device-only workspace) participate in the
    /// same dependency set. This is useful for codecs and other staged GPU
    /// workloads without host fence round trips between stages. `ReadHost`
    /// skips the automatic download for native operations that explicitly
    /// populate the host storage. Both readback modes are read-only.
    ///
    /// # Safety
    /// The native operation must obey the same contract as `submit`:
    /// only the explicitly leased buffers, checked bounds and selected
    /// native queue may be used. The complete native access set must be
    /// passed in buffers. It must not panic, reenter the lane or retain
    /// handles past completion. External resources must remain live. When
    /// using `ReadHost`, the operation must arrange any backend-specific
    /// synchronization required for host visibility before the slot completes.
    ///
    /// # Errors
    /// Returns foreign-buffer, region, admission, mapping, native operation
    /// or completion errors. Consumed input ownership is always returned
    /// to the runtime, including on failure or cancellation.
    pub unsafe fn submit_mapped_readback<T: Send + 'static>(
        &self,
        mut input: HostBatch<B>,
        buffers: &[Buffer<B>],
        readback: &[Region<B>],
        access: HostAccess,
        operation: impl FnOnce(&mut B, &[&B::Allocation]) -> Result<T> + Send + 'static,
    ) -> Result<Completion<(T, HostBatch<B>)>> {
        if access.uploads() {
            return Err(Error::Unsupported);
        }
        let input_ids = self.check_regions(&input.0.as_ref().ok_or(Error::Closed)?.regions)?;
        let mut ids = self.check_regions(readback)?;
        for buffer in buffers {
            self.check(buffer)?;
            ids.push(buffer.0.id);
        }
        ids.extend(input_ids.iter().copied());
        ids.sort_unstable();
        ids.dedup();
        let checked = ids.clone();
        let leases = buffers.to_vec();
        let readback = readback.to_vec();
        self.enqueue_native(
            ids,
            move |state| {
                // Validate every access before consuming the mapping. If any
                // unrelated allocation is mapped, the input's Drop path releases it.
                for id in checked {
                    let entry = state.active.get(&id).ok_or(Error::Closed)?;
                    if entry.mapped != input_ids.binary_search(&id).is_ok() {
                        return Err(Error::Busy);
                    }
                }
                state.upload_mapping(input.0.take().ok_or(Error::Closed)?)?;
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
                let value = operation(&mut state.backend, &allocations)?;
                let mapping = state.map_regions(readback, access)?;
                Ok((value, mapping))
            },
            |_, value| Ok(value),
        )
    }

    /// Discover capabilities of the opened device.
    ///
    /// # Errors
    /// Returns admission or closed-device errors.
    pub fn capabilities(&self) -> Result<Completion<Capabilities>> {
        self.enqueue(None, |state| Ok(state.backend.capabilities()))
    }

    /// Inspect live and pooled allocation usage at an ordered global barrier.
    ///
    /// # Errors
    /// Returns admission or closed-device errors.
    pub fn statistics(&self) -> Result<Completion<Statistics>> {
        self.enqueue(None, |state| {
            Ok(Statistics {
                reserved: state.reserved,
                active: state.active.len(),
                idle: state.idle.len(),
                streams: state.scheduler.count(),
                peak_in_flight: state.scheduler.peak(),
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
    let ids = mapping
        .regions
        .iter()
        .map(|region| region.buffer.0.id)
        .collect();
    let uploads = mapping.access.uploads();
    let command = Command {
        ids: Some(ids),
        asynchronous: uploads,
        action: Box::new(move |state: &mut State<B>, slot, ids| {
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
            let retire: crate::schedule::Retire<B> =
                Box::new(move |state: &mut State<B>, outcome: Result<()>| {
                    let result = outcome.and(result);
                    for region in &regions {
                        if let Some(entry) = state.active.get_mut(&region.buffer.0.id) {
                            entry.mapped = false;
                        }
                    }
                    drop(regions);
                    if result.is_err() {
                        state.poison();
                    }
                    sender.send(result);
                });
            if uploads && !state.failed {
                state.launch(slot, Flight { ids, retire });
            } else {
                retire(state, Ok(()));
            }
        }),
    };
    device
        .0
        .tx
        .send(Message::Work(command))
        .map_err(|_| Error::Closed)?;
    Ok(completion)
}
