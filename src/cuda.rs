//! Dynamically loaded CUDA driver backend. No CUDA SDK or driver is needed
//! to compile the crate. All context and stream operations are lane-local.
use crate::{
    Backend, Capabilities, Error, FenceWait, HostMemory, Memory, Placement, Result, Transfer,
    TransferDirection,
};
use libloading::Library;
use std::{
    collections::HashMap,
    ffi::{CStr, CString, c_void},
    ptr::NonNull,
    sync::{Arc, Condvar, Mutex, PoisonError},
    time::Duration,
};

type Handle = *mut c_void;
type Status = i32;
type Unary = unsafe extern "C" fn(Handle) -> Status;
type DeviceFree = unsafe extern "C" fn(u64) -> Status;
type LaunchKernel = unsafe extern "C" fn(
    Handle,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    Handle,
    *mut Handle,
    *mut Handle,
) -> Status;

const EVENT_BLOCKING_NO_TIMING: u32 = 3;
const CUDA_ERROR_NOT_READY: Status = 600;
const STREAM_NON_BLOCKING: u32 = 1;
const HOST_DEVICE_MAP: u32 = 2;
const ATTR_INTEGRATED: i32 = 18;
const ATTR_CAN_MAP_HOST_MEMORY: i32 = 19;
const ATTR_UNIFIED_ADDRESSING: i32 = 41;
const ATTR_HOST_REGISTER_SUPPORTED: i32 = 99;

// CUDA 13's versioned batch API uses 64-bit unified virtual addresses.
// Keep the exact v2 ABI distinct from the original symbol (which has
// an extra failure-index parameter).
#[repr(C)]
struct CopyAttributes {
    source_order: i32,
    source_location: [i32; 2],
    destination_location: [i32; 2],
    flags: u32,
}
type CopyBatch = unsafe extern "C" fn(
    *mut u64,
    *mut u64,
    *mut usize,
    usize,
    *mut CopyAttributes,
    *mut usize,
    usize,
    Handle,
) -> Status;

struct Api {
    _library: Library,
    init: unsafe extern "C" fn(u32) -> Status,
    device_count: unsafe extern "C" fn(*mut i32) -> Status,
    device_get: unsafe extern "C" fn(*mut i32, i32) -> Status,
    attribute: unsafe extern "C" fn(*mut i32, i32, i32) -> Status,
    retain: unsafe extern "C" fn(*mut Handle, i32) -> Status,
    release: unsafe extern "C" fn(i32) -> Status,
    current: Unary,
    stream_create: unsafe extern "C" fn(*mut Handle, u32) -> Status,
    stream_destroy: Unary,
    stream_sync: Unary,
    event_create: unsafe extern "C" fn(*mut Handle, u32) -> Status,
    event_destroy: Unary,
    event_record: unsafe extern "C" fn(Handle, Handle) -> Status,
    host_func: unsafe extern "C" fn(Handle, unsafe extern "C" fn(Handle), Handle) -> Status,
    stream_query: Unary,
    module_load: unsafe extern "C" fn(*mut Handle, *const c_void) -> Status,
    module_unload: Unary,
    module_function: unsafe extern "C" fn(*mut Handle, Handle, *const std::ffi::c_char) -> Status,
    launch_kernel: LaunchKernel,
    event_query: Unary,
    event_sync: Unary,
    alloc: unsafe extern "C" fn(*mut u64, usize) -> Status,
    free: DeviceFree,
    host_alloc: unsafe extern "C" fn(*mut Handle, usize, u32) -> Status,
    host_free: Unary,
    register: unsafe extern "C" fn(Handle, usize, u32) -> Status,
    unregister: Unary,
    mapped_pointer: unsafe extern "C" fn(*mut u64, Handle, u32) -> Status,
    zero: unsafe extern "C" fn(u64, u8, usize, Handle) -> Status,
    batch: Option<CopyBatch>,
    h2d: unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> Status,
    d2h: unsafe extern "C" fn(Handle, u64, usize, Handle) -> Status,
}

fn check(status: Status) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Driver(format!("CUDA status {status}")))
    }
}

impl Api {
    fn load() -> Result<Self> {
        // SAFETY: CUDA's stable driver ABI; every symbol is loaded with its
        // declared C signature and the library is retained for their lifetime.
        unsafe {
            let library = Library::new("libcuda.so.1").map_err(|_| Error::Unsupported)?;
            macro_rules! symbol {
                ($name:literal) => {
                    *library
                        .get(concat!($name, "\0").as_bytes())
                        .map_err(|error| Error::Driver(error.to_string()))?
                };
            }
            Ok(Self {
                init: symbol!("cuInit"),
                device_count: symbol!("cuDeviceGetCount"),
                device_get: symbol!("cuDeviceGet"),
                attribute: symbol!("cuDeviceGetAttribute"),
                retain: symbol!("cuDevicePrimaryCtxRetain"),
                release: symbol!("cuDevicePrimaryCtxRelease_v2"),
                current: symbol!("cuCtxSetCurrent"),
                stream_create: symbol!("cuStreamCreate"),
                stream_destroy: symbol!("cuStreamDestroy_v2"),
                stream_sync: symbol!("cuStreamSynchronize"),
                event_create: symbol!("cuEventCreate"),
                event_destroy: symbol!("cuEventDestroy_v2"),
                event_record: symbol!("cuEventRecord"),
                host_func: symbol!("cuLaunchHostFunc"),
                stream_query: symbol!("cuStreamQuery"),
                module_load: symbol!("cuModuleLoadData"),
                module_unload: symbol!("cuModuleUnload"),
                module_function: symbol!("cuModuleGetFunction"),
                launch_kernel: symbol!("cuLaunchKernel"),
                event_query: symbol!("cuEventQuery"),
                event_sync: symbol!("cuEventSynchronize"),
                alloc: symbol!("cuMemAlloc_v2"),
                free: symbol!("cuMemFree_v2"),
                host_alloc: symbol!("cuMemHostAlloc"),
                host_free: symbol!("cuMemFreeHost"),
                register: symbol!("cuMemHostRegister_v2"),
                unregister: symbol!("cuMemHostUnregister"),
                mapped_pointer: symbol!("cuMemHostGetDevicePointer_v2"),
                zero: symbol!("cuMemsetD8Async"),
                batch: library
                    .get::<CopyBatch>(b"cuMemcpyBatchAsync_v2\0")
                    .ok()
                    .map(|symbol| *symbol),
                h2d: symbol!("cuMemcpyHtoDAsync_v2"),
                d2h: symbol!("cuMemcpyDtoHAsync_v2"),
                _library: library,
            })
        }
    }
}

// A stable, per-slot notification cell. The callback never calls CUDA
// and owns no resources whose destruction might call CUDA.
#[derive(Default)]
struct Signal {
    ready: Mutex<bool>,
    changed: Condvar,
}

impl Signal {
    fn reset(&self) {
        *self.ready.lock().unwrap_or_else(PoisonError::into_inner) = false;
    }

    fn notify(&self) {
        let mut ready = self.ready.lock().unwrap_or_else(PoisonError::into_inner);
        *ready = true;
        drop(ready);
        self.changed.notify_one();
    }

    fn wait(&self) -> bool {
        let ready = self.ready.lock().unwrap_or_else(PoisonError::into_inner);
        let (ready, _) = self
            .changed
            .wait_timeout_while(ready, Duration::from_millis(10), |ready| !*ready)
            .unwrap_or_else(PoisonError::into_inner);
        *ready
    }
}

unsafe extern "C" fn notify_slot(user: Handle) {
    // SAFETY: the slot retains the Arc until the stream drains; failed
    // drain quarantines the entire backend. The cell is synchronized.
    unsafe { &*user.cast::<Signal>() }.notify();
}

struct Slot {
    api: Arc<Api>,
    stream: Handle,
    event: Handle,
    signal: Arc<Signal>,
}

impl Slot {
    fn new(api: Arc<Api>) -> Result<Self> {
        let mut slot = Self {
            api,
            stream: std::ptr::null_mut(),
            event: std::ptr::null_mut(),
            signal: Arc::new(Signal::default()),
        };
        // SAFETY: the owner has made the retained CUDA context current.
        unsafe {
            check((slot.api.stream_create)(
                &raw mut slot.stream,
                STREAM_NON_BLOCKING,
            ))?;
            check((slot.api.event_create)(
                &raw mut slot.event,
                EVENT_BLOCKING_NO_TIMING,
            ))?;
        }
        Ok(slot)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // SAFETY: slots are destroyed on the owning lane after their waiters
        // have been joined and the retained context is still current.
        unsafe {
            if !self.stream.is_null() {
                let _ = (self.api.stream_sync)(self.stream);
            }
            if !self.event.is_null() {
                let _ = (self.api.event_destroy)(self.event);
            }
            if !self.stream.is_null() {
                let _ = (self.api.stream_destroy)(self.stream);
            }
        }
    }
}

/// Host-side CUDA fence wait strategy. No strategy changes stream ordering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompletionMode {
    /// Driver host-function notification, followed by event verification.
    #[default]
    Callback,
    /// Blocking CUDA event synchronization on the dedicated fence waiter.
    Event,
    /// Query the event with bounded exponential backoff. Equal initial and
    /// maximum intervals select a fixed query cadence.
    Query {
        /// First sleep following an incomplete query; nonzero.
        initial: Duration,
        /// Maximum sleep between queries; at least the initial interval.
        maximum: Duration,
    },
}

struct Fence {
    api: Arc<Api>,
    context: Handle,
    stream: Handle,
    event: Handle,
    signal: Arc<Signal>,
    mode: CompletionMode,
}

// SAFETY: retained context/event/stream remain live and exclusively
// reserved until the waiter completes. Signal is thread-safe.
unsafe impl Send for Fence {}

impl Fence {
    fn wait_current(&self) -> Result<()> {
        match self.mode {
            CompletionMode::Callback => self.wait_callback(),
            // SAFETY: the retained event is recorded on the owning stream;
            // this thread holds the current retained context.
            CompletionMode::Event => check(unsafe { (self.api.event_sync)(self.event) }),
            CompletionMode::Query { initial, maximum } => self.wait_query(initial, maximum),
        }
    }

    fn wait_query(&self, mut interval: Duration, maximum: Duration) -> Result<()> {
        loop {
            // SAFETY: retained recorded event and current context.
            match unsafe { (self.api.event_query)(self.event) } {
                0 => return Ok(()),
                CUDA_ERROR_NOT_READY => {
                    std::thread::sleep(interval);
                    interval = interval.saturating_mul(2).min(maximum);
                }
                status => return check(status),
            }
        }
    }

    fn wait_callback(&self) -> Result<()> {
        loop {
            let notified = self.signal.wait();
            // SAFETY: the owning context is current, and both native
            // handles are retained for the whole wait. A timeout checks
            // driver errors because host functions may be skipped on loss.
            let status = unsafe { (self.api.event_query)(self.event) };
            match status {
                0 if notified => return Ok(()),
                0 | CUDA_ERROR_NOT_READY => {}
                status => return check(status),
            }
            // SAFETY: same retained stream and context. This is a failure
            // probe, not the normal completion path.
            let status = unsafe { (self.api.stream_query)(self.stream) };
            if status != 0 && status != CUDA_ERROR_NOT_READY {
                return check(status);
            }
            // A completed stream guarantees its callback no longer touches
            // this signal. The event remains the completion/error authority.
            if status == 0 {
                // SAFETY: retained event and current context.
                return check(unsafe { (self.api.event_query)(self.event) });
            }
            if notified {
                std::thread::sleep(Duration::from_micros(100));
            }
        }
    }

    fn wait(self) -> Result<()> {
        // SAFETY: retained context and fence are live for the complete wait.
        unsafe {
            check((self.api.current)(self.context))?;
            let result = self.wait_current();
            let reset = check((self.api.current)(std::ptr::null_mut()));
            result.and(reset)
        }
    }
}

struct Module {
    api: Arc<Api>,
    handle: Handle,
    functions: HashMap<&'static CStr, Handle>,
}

impl Module {
    fn load(api: Arc<Api>, ptx: &str) -> Result<Self> {
        let ptx = CString::new(ptx).map_err(|_| Error::Range)?;
        let mut handle = std::ptr::null_mut();
        // SAFETY: NUL-terminated PTX, owning lane's current context. CUDA
        // consumes the input during this call.
        unsafe {
            check((api.module_load)(&raw mut handle, ptx.as_ptr().cast()))?;
        }
        Ok(Self {
            api,
            handle,
            functions: HashMap::new(),
        })
    }

    fn function(&mut self, name: &'static CStr) -> Result<Handle> {
        match self.functions.entry(name) {
            std::collections::hash_map::Entry::Occupied(entry) => Ok(*entry.get()),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let mut handle = std::ptr::null_mut();
                // SAFETY: retained module in the current CUDA context;
                // symbol is NUL-terminated and the output pointer is live.
                unsafe {
                    check((self.api.module_function)(
                        &raw mut handle,
                        self.handle,
                        name.as_ptr(),
                    ))?;
                }
                Ok(*entry.insert(handle))
            }
        }
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: the owner destroys all execution slots before modules,
        // with the retained context still current.
        unsafe {
            (self.api.module_unload)(self.handle);
        }
    }
}

/// Native CUDA kernel launch geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Launch {
    /// Grid dimensions in blocks.
    pub grid: [u32; 3],
    /// Block dimensions in threads.
    pub block: [u32; 3],
    /// Dynamic shared memory per block.
    pub shared_bytes: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HostMapping {
    Unavailable,
    Discrete,
    Shared,
}

impl HostMapping {
    const fn flags(self) -> u32 {
        match self {
            Self::Unavailable => 0,
            Self::Discrete | Self::Shared => HOST_DEVICE_MAP,
        }
    }
}

/// CUDA device with independently fenced nonblocking native streams.
pub struct Cuda {
    api: Arc<Api>,
    device: i32,
    context: Handle,
    slots: Vec<Slot>,
    modules: HashMap<&'static str, Module>,
    selected: usize,
    stream: Handle,
    event: Handle,
    host_mapping: HostMapping,
    completion: CompletionMode,
    host_import: bool,
    unified_addressing: bool,
}

enum Host {
    Pinned(NonNull<u8>),
    Imported(HostMemory),
}

impl Host {
    const fn pointer(&self) -> *mut u8 {
        match self {
            Self::Pinned(pointer) => pointer.as_ptr(),
            Self::Imported(memory) => memory.as_ptr(),
        }
    }
}

/// A scoped CUDA buffer. Device pointers are valid only for the lifetime of
/// the runtime lease and must be used on its owning stream.
pub struct Allocation {
    api: Arc<Api>,
    address: u64,
    host: Option<Host>,
    bytes: usize,
    owns_device: bool,
}

impl Allocation {
    /// Native `CUdeviceptr`.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn address(&self) -> u64 {
        self.address
    }
    /// Logical buffer size.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn len(&self) -> usize {
        self.bytes
    }
    /// Allocations are nonempty.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // SAFETY: runtime owns this allocation and establishes completion
        // before reclamation. Imported host memory drops after unregistration.
        unsafe {
            if self.owns_device && self.address != 0 {
                (self.api.free)(self.address);
            }
            match &self.host {
                Some(Host::Pinned(pointer)) => {
                    (self.api.host_free)(pointer.as_ptr().cast());
                }
                Some(Host::Imported(memory)) => {
                    (self.api.unregister)(memory.as_ptr().cast());
                }
                None => {}
            }
        }
    }
}

impl Cuda {
    /// Enumerate CUDA device ordinals without creating a compute context.
    ///
    /// # Errors
    /// Returns unavailable-driver or driver errors.
    pub fn count() -> Result<u32> {
        let api = Api::load()?;
        let mut count = 0;
        // SAFETY: driver initialization and writable count pointer.
        unsafe {
            check((api.init)(0))?;
            check((api.device_count)(&raw mut count))?;
        }
        u32::try_from(count).map_err(|_| Error::Range)
    }

    /// Retain the selected primary context and create a private ordered stream.
    ///
    /// # Errors
    /// Returns driver initialization failures.
    pub fn open(ordinal: u32) -> Result<Self> {
        Self::open_with_completion(ordinal, CompletionMode::default())
    }

    /// Open with an explicitly selected native fence wait strategy.
    /// # Errors
    /// Returns initialization failures or invalid query intervals.
    pub fn open_with_completion(ordinal: u32, completion: CompletionMode) -> Result<Self> {
        if matches!(completion, CompletionMode::Query { initial, maximum } if initial.is_zero() || initial > maximum)
        {
            return Err(Error::Range);
        }
        let api = Arc::new(Api::load()?);
        let mut device = 0;
        let mut context = std::ptr::null_mut();
        let mut integrated = 0;
        let mut mapping = 0;
        let mut unified_addressing = 0;
        let mut host_import = 0;
        // SAFETY: all output pointers are live; the driver ABI defines these
        // capability attributes independently of CPU architecture.
        unsafe {
            check((api.init)(0))?;
            check((api.device_get)(
                &raw mut device,
                i32::try_from(ordinal).map_err(|_| Error::Range)?,
            ))?;
            check((api.attribute)(
                &raw mut integrated,
                ATTR_INTEGRATED,
                device,
            ))?;
            check((api.attribute)(
                &raw mut mapping,
                ATTR_CAN_MAP_HOST_MEMORY,
                device,
            ))?;
            check((api.attribute)(
                &raw mut unified_addressing,
                ATTR_UNIFIED_ADDRESSING,
                device,
            ))?;
            check((api.attribute)(
                &raw mut host_import,
                ATTR_HOST_REGISTER_SUPPORTED,
                device,
            ))?;
            check((api.retain)(&raw mut context, device))?;
        }
        let mut this = Self {
            api,
            device,
            context,
            slots: Vec::new(),
            modules: HashMap::new(),
            selected: 0,
            stream: std::ptr::null_mut(),
            event: std::ptr::null_mut(),
            host_mapping: match (mapping != 0, integrated != 0) {
                (false, _) => HostMapping::Unavailable,
                (true, false) => HostMapping::Discrete,
                (true, true) => HostMapping::Shared,
            },
            completion,
            host_import: host_import != 0,
            unified_addressing: unified_addressing != 0,
        };
        // SAFETY: retained context is live for this native lane.
        unsafe {
            check((this.api.current)(context))?;
        }
        let slot = Slot::new(Arc::clone(&this.api))?;
        this.stream = slot.stream;
        this.event = slot.event;
        this.slots.push(slot);
        Ok(this)
    }

    /// Whether host/device allocations may directly share physical memory.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn shared_memory(&self) -> bool {
        matches!(self.host_mapping, HostMapping::Shared)
    }

    /// Device address of the pinned host storage, not its device-local mirror.
    /// Use only in a native submission leasing this allocation. On a discrete
    /// GPU, writes to this address do not update the device-local mirror.
    /// # Errors
    /// Returns Unsupported when mapping is unavailable, or a driver error.
    pub fn mapped_host_address(&self, allocation: &Allocation) -> Result<u64> {
        if self.host_mapping == HostMapping::Unavailable {
            return Err(Error::Unsupported);
        }
        let host = Self::pointer(allocation)?;
        let mut address = 0;
        // SAFETY: the live allocation owns the registered/pinned host storage;
        // the driver validates mapping on this context and writes the address.
        unsafe {
            check((self.api.mapped_pointer)(&raw mut address, host.cast(), 0))?;
        }
        Ok(address)
    }

    /// Native `CUstream` for scoped external-library submission.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn stream(&self) -> Handle {
        self.stream
    }

    /// Native `CUcontext` for interop within a scoped submission.
    #[must_use = "Use the returned value or explicitly discard it"]
    pub const fn context(&self) -> Handle {
        self.context
    }

    /// Submit a kernel from trusted static PTX to the selected stream.
    /// Modules and function handles are cached for the owning context;
    /// their lifetimes extend through all in-flight work.
    ///
    /// # Safety
    /// The caller must supply valid trusted PTX, the exact kernel argument
    /// ABI and legal launch geometry. Every accessed runtime allocation
    /// must be leased in the enclosing native submission; any external
    /// resources must remain valid until completion. Kernel argument
    /// pointers must reference initialized values for the duration of this
    /// call. The module must not use unleased external memory or mutable
    /// global state shared unsafely by concurrent launches.
    ///
    /// # Errors
    /// Returns driver/JIT, symbol lookup or launch errors.
    pub unsafe fn launch_ptx(
        &mut self,
        ptx: &'static str,
        entry: &'static CStr,
        launch: Launch,
        arguments: &mut [*mut c_void],
    ) -> Result<()> {
        let module = match self.modules.entry(ptx) {
            std::collections::hash_map::Entry::Occupied(module) => module.into_mut(),
            std::collections::hash_map::Entry::Vacant(module) => {
                module.insert(Module::load(Arc::clone(&self.api), ptx)?)
            }
        };
        let function = module.function(entry)?;
        let [gx, gy, gz] = launch.grid;
        let [bx, by, bz] = launch.block;
        // SAFETY: the caller supplies the complete kernel/argument contract;
        // the cached module and selected stream belong to the current context.
        unsafe {
            check((self.api.launch_kernel)(
                function,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                launch.shared_bytes,
                self.stream,
                arguments.as_mut_ptr(),
                std::ptr::null_mut(),
            ))
        }
    }

    fn record_fence(&self) -> Result<Option<Fence>> {
        let slot = &self.slots[self.selected];
        // SAFETY: selected slot exclusively owns a live stream/event.
        unsafe {
            check((self.api.event_record)(self.event, self.stream))?;
            match (self.api.event_query)(self.event) {
                0 => return Ok(None),
                CUDA_ERROR_NOT_READY => {}
                status => check(status)?,
            }
            if self.completion == CompletionMode::Callback {
                slot.signal.reset();
                check((self.api.host_func)(
                    self.stream,
                    notify_slot,
                    Arc::as_ptr(&slot.signal).cast_mut().cast(),
                ))?;
            }
        }
        Ok(Some(Fence {
            api: Arc::clone(&self.api),
            context: self.context,
            stream: self.stream,
            event: self.event,
            signal: Arc::clone(&slot.signal),
            mode: self.completion,
        }))
    }

    const fn reserve(&self, bytes: usize, host_bytes: usize, available: Memory) -> Result<Memory> {
        let cost = Memory {
            host: host_bytes,
            device: if self.shared_memory() && host_bytes != 0 {
                0
            } else {
                bytes
            },
        };
        if bytes == 0 || cost.host > available.host || cost.device > available.device {
            return Err(Error::Budget);
        }
        Ok(cost)
    }

    fn create(&mut self, bytes: usize, host: Option<Host>) -> Result<Allocation> {
        let mut a = Allocation {
            api: Arc::clone(&self.api),
            address: 0,
            host,
            bytes,
            owns_device: false,
        };
        // SAFETY: registered/pinned host storage is live through the allocation.
        // On discrete hardware use a separate device allocation.
        unsafe {
            if let Some(h) = &a.host
                && self.shared_memory()
            {
                check((self.api.mapped_pointer)(
                    &raw mut a.address,
                    h.pointer().cast(),
                    0,
                ))?;
            } else {
                check((self.api.alloc)(&raw mut a.address, bytes))?;
                a.owns_device = true;
            }
        }
        Ok(a)
    }

    fn pointer(a: &Allocation) -> Result<*mut u8> {
        a.host.as_ref().map(Host::pointer).ok_or(Error::Unsupported)
    }
}

// SAFETY: all allocations and native work remain on the device's owning lane.
// Persistent host buffers are initialized and only exposed after completion.
unsafe impl Backend for Cuda {
    type Allocation = Allocation;

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            backend: "cuda",
            native_queues: self.slots.len(),
            shared_host_memory: self.shared_memory(),
            host_import: self.host_import,
            import_alignment: None,
        }
    }

    unsafe fn allocate(
        &mut self,
        bytes: usize,
        placement: Placement,
        available: Memory,
    ) -> Result<(Allocation, Memory)> {
        let host_bytes = if placement == Placement::HostDevice {
            bytes
        } else {
            0
        };
        let cost = self.reserve(bytes, host_bytes, available)?;
        let host = if host_bytes != 0 {
            let mut raw = std::ptr::null_mut();
            // SAFETY: output pointer is valid; allocation is initialized before
            // exposing any host slices.
            unsafe {
                check((self.api.host_alloc)(
                    &raw mut raw,
                    bytes,
                    self.host_mapping.flags(),
                ))?;
                let pointer = NonNull::new(raw.cast::<u8>()).ok_or(Error::Budget)?;
                Some(Host::Pinned(pointer))
            }
        } else {
            None
        };
        Ok((self.create(bytes, host)?, cost))
    }

    unsafe fn import(
        &mut self,
        memory: HostMemory,
        available: Memory,
    ) -> Result<(Allocation, Memory)> {
        if !self.host_import {
            return Err(Error::Unsupported);
        }
        let bytes = memory.len();
        let cost = self.reserve(bytes, memory.allocated_bytes(), available)?;
        // SAFETY: memory is initialized, uniquely owned and remains live until
        // the allocation unregisters it; driver validates host alignment.
        unsafe {
            check((self.api.register)(
                memory.as_ptr().cast(),
                memory.allocated_bytes(),
                self.host_mapping.flags(),
            ))?;
        }
        Ok((self.create(bytes, Some(Host::Imported(memory)))?, cost))
    }

    unsafe fn clear(&mut self, a: &Allocation) -> Result<()> {
        // SAFETY: exclusive idle allocation, no pending access; zero both mirrors.
        unsafe {
            if let Some(host) = &a.host {
                std::ptr::write_bytes(host.pointer(), 0, a.bytes);
            }
            if a.owns_device {
                check((self.api.zero)(a.address, 0, a.bytes, self.stream))?;
            }
        }
        Ok(())
    }

    unsafe fn host_pointer(&mut self, a: &Allocation) -> Result<NonNull<u8>> {
        NonNull::new(Self::pointer(a)?).ok_or(Error::Unsupported)
    }

    unsafe fn transfer(
        &mut self,
        regions: &[Transfer<'_, Allocation>],
        direction: TransferDirection,
    ) -> Result<()> {
        // Validate every region before submitting any work. The runtime
        // excludes overlapping ranges, so copies within the batch are independent.
        let mut destinations: Vec<u64> = Vec::with_capacity(regions.len());
        let mut sources: Vec<u64> = Vec::with_capacity(regions.len());
        let mut sizes: Vec<usize> = Vec::with_capacity(regions.len());
        let mut previous = None;
        for region in regions {
            let allocation = region.allocation;
            let host = Self::pointer(allocation)?;
            if region.len == 0
                || region
                    .offset
                    .checked_add(region.len)
                    .is_none_or(|end| end > allocation.bytes)
            {
                return Err(Error::Range);
            }
            if !allocation.owns_device {
                continue;
            }
            let device = allocation
                .address
                .checked_add(u64::try_from(region.offset).map_err(|_| Error::Range)?)
                .ok_or(Error::Range)?;
            // SAFETY: bounded offset in pinned live host memory.
            let host = u64::try_from(unsafe { host.add(region.offset) }.expose_provenance())
                .map_err(|_| Error::Range)?;
            let (destination, source) = match direction {
                TransferDirection::Upload => (device, host),
                TransferDirection::Download => (host, device),
            };
            if let (Some(last_dst), Some(last_src), Some(last_size)) =
                (destinations.last(), sources.last(), sizes.last_mut())
                && previous == Some(std::ptr::from_ref(allocation))
                && last_dst.checked_add(u64::try_from(*last_size).map_err(|_| Error::Range)?)
                    == Some(destination)
                && last_src.checked_add(u64::try_from(*last_size).map_err(|_| Error::Range)?)
                    == Some(source)
            {
                *last_size = last_size.checked_add(region.len).ok_or(Error::Range)?;
            } else {
                destinations.push(destination);
                sources.push(source);
                sizes.push(region.len);
            }
            previous = Some(std::ptr::from_ref(allocation));
        }
        if sizes.is_empty() {
            return Ok(());
        }
        if sizes.len() > 1
            && self.unified_addressing
            && let Some(batch) = self.api.batch
        {
            let mut attributes = CopyAttributes {
                source_order: 1,
                source_location: [0; 2],
                destination_location: [0; 2],
                flags: 0,
            };
            let mut first = 0;
            // SAFETY: versioned CUDA 13 ABI. The driver consumes descriptor
            // arrays during the call; allocations remain leased through finish.
            return unsafe {
                check(batch(
                    destinations.as_mut_ptr(),
                    sources.as_mut_ptr(),
                    sizes.as_mut_ptr(),
                    sizes.len(),
                    &raw mut attributes,
                    &raw mut first,
                    1,
                    self.stream,
                ))
            };
        }
        // Older devices/drivers need not support batch DMA. Submit independent
        // copies to the same stream with one final completion event.
        for ((destination, source), size) in destinations.into_iter().zip(sources).zip(sizes) {
            // SAFETY: all addresses/lengths checked above, native memory is live.
            unsafe {
                match direction {
                    TransferDirection::Upload => check((self.api.h2d)(
                        destination,
                        std::ptr::with_exposed_provenance(
                            usize::try_from(source).map_err(|_| Error::Range)?,
                        ),
                        size,
                        self.stream,
                    ))?,
                    TransferDirection::Download => check((self.api.d2h)(
                        std::ptr::with_exposed_provenance_mut(
                            usize::try_from(destination).map_err(|_| Error::Range)?,
                        ),
                        source,
                        size,
                        self.stream,
                    ))?,
                }
            }
        }
        Ok(())
    }

    fn configure_slots(&mut self, requested: usize) -> Result<usize> {
        let total = requested.checked_add(1).ok_or(Error::Range)?;
        while self.slots.len() < total {
            self.slots.push(Slot::new(Arc::clone(&self.api))?);
        }
        Ok(self.slots.len() - 1)
    }

    unsafe fn select_slot(&mut self, index: usize) {
        // The runtime's validated slot index is the only caller.
        self.selected = index;
        let slot = &self.slots[index];
        self.stream = slot.stream;
        self.event = slot.event;
    }

    unsafe fn seal(&mut self) -> Result<Option<FenceWait>> {
        Ok(self
            .record_fence()?
            .map(|fence| Box::new(move || fence.wait()) as FenceWait))
    }

    unsafe fn drain(&mut self) -> Result<()> {
        // SAFETY: the owner exclusively submits to these retained streams.
        // Do not infer completion from an arbitrary driver failure.
        let mut result = Ok(());
        for slot in &self.slots {
            // SAFETY: live stream, current retained context.
            let status = unsafe { (self.api.stream_sync)(slot.stream) };
            if let Err(error) = check(status) {
                result = Err(error);
            }
        }
        result
    }

    unsafe fn finish(&mut self) -> Result<()> {
        self.record_fence()?
            .map_or(Ok(()), |fence| fence.wait_current())
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        // All slot/event owners must be destroyed before context release.
        self.slots.clear();
        self.modules.clear();
        // SAFETY: the retained primary context belongs to this lane.
        unsafe {
            let _ = (self.api.current)(std::ptr::null_mut());
            let _ = (self.api.release)(self.device);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_query_intervals_are_rejected_before_driver_initialization() {
        let short = Duration::from_micros(10);
        let long = Duration::from_micros(100);
        for (initial, maximum) in [(Duration::ZERO, short), (long, short)] {
            assert!(matches!(
                Cuda::open_with_completion(0, CompletionMode::Query { initial, maximum }),
                Err(Error::Range)
            ));
        }
    }

    #[test]
    fn notification_survives_early_completion_and_slot_reuse() {
        let signal = Signal::default();
        signal.notify();
        assert!(signal.wait());
        signal.reset();
        assert!(!signal.wait());
        std::thread::scope(|scope| {
            let handle = scope.spawn(|| signal.notify());
            assert!(handle.join().is_ok());
        });
        assert!(signal.wait());
        signal.reset();
        assert!(!signal.wait());
    }
}
