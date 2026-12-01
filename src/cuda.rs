//! Dynamically loaded CUDA driver backend. No CUDA SDK or driver is needed
//! to compile the crate. All context and stream operations are lane-local.
use crate::{Backend, Capabilities, Error, HostMemory, Memory, Placement, Result};
use libloading::Library;
use std::{ffi::c_void, ptr::NonNull, sync::Arc};

type Handle = *mut c_void;
type Status = i32;
type Unary = unsafe extern "C" fn(Handle) -> Status;
type DeviceFree = unsafe extern "C" fn(u64) -> Status;

const EVENT_BLOCKING_NO_TIMING: u32 = 3;
const STREAM_NON_BLOCKING: u32 = 1;
const HOST_DEVICE_MAP: u32 = 2;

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
    event_sync: Unary,
    alloc: unsafe extern "C" fn(*mut u64, usize) -> Status,
    free: DeviceFree,
    host_alloc: unsafe extern "C" fn(*mut Handle, usize, u32) -> Status,
    host_free: Unary,
    register: unsafe extern "C" fn(Handle, usize, u32) -> Status,
    unregister: Unary,
    mapped_pointer: unsafe extern "C" fn(*mut u64, Handle, u32) -> Status,
    zero: unsafe extern "C" fn(u64, u8, usize, Handle) -> Status,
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
                event_sync: symbol!("cuEventSynchronize"),
                alloc: symbol!("cuMemAlloc_v2"),
                free: symbol!("cuMemFree_v2"),
                host_alloc: symbol!("cuMemHostAlloc"),
                host_free: symbol!("cuMemFreeHost"),
                register: symbol!("cuMemHostRegister_v2"),
                unregister: symbol!("cuMemHostUnregister"),
                mapped_pointer: symbol!("cuMemHostGetDevicePointer_v2"),
                zero: symbol!("cuMemsetD8Async"),
                h2d: symbol!("cuMemcpyHtoDAsync_v2"),
                d2h: symbol!("cuMemcpyDtoHAsync_v2"),
                _library: library,
            })
        }
    }
}

/// CUDA device and its ordered native stream.
pub struct Cuda {
    api: Arc<Api>,
    device: i32,
    context: Handle,
    stream: Handle,
    event: Handle,
    shared: bool,
}

enum Host {
    Pinned(NonNull<u8>),
    Imported(HostMemory),
}

impl Host {
    fn pointer(&self) -> *mut u8 {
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
    /// Native CUdeviceptr.
    #[must_use]
    pub const fn address(&self) -> u64 {
        self.address
    }
    /// Logical buffer size.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.bytes
    }
    /// Allocations are nonempty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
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
            check((api.device_count)(&mut count))?;
        }
        u32::try_from(count).map_err(|_| Error::Range)
    }

    /// Retain the selected primary context and create a private ordered stream.
    ///
    /// # Errors
    /// Returns driver initialization failures.
    pub fn open(ordinal: u32) -> Result<Self> {
        let api = Arc::new(Api::load()?);
        let mut device = 0;
        let mut context = std::ptr::null_mut();
        let mut integrated = 0;
        let mut mapping = 0;
        // SAFETY: all output pointers live; CUDA device attributes 18 and 19
        // are INTEGRATED and CAN_MAP_HOST_MEMORY.
        unsafe {
            check((api.init)(0))?;
            check((api.device_get)(
                &mut device,
                i32::try_from(ordinal).map_err(|_| Error::Range)?,
            ))?;
            check((api.attribute)(&mut integrated, 18, device))?;
            check((api.attribute)(&mut mapping, 19, device))?;
            check((api.retain)(&mut context, device))?;
        }
        let mut this = Self {
            api,
            device,
            context,
            stream: std::ptr::null_mut(),
            event: std::ptr::null_mut(),
            shared: integrated != 0 && mapping != 0,
        };
        // SAFETY: retained context is live; partial construction is cleaned
        // by Drop even if stream/event initialization fails.
        unsafe {
            check((this.api.current)(context))?;
            check((this.api.stream_create)(
                &mut this.stream,
                STREAM_NON_BLOCKING,
            ))?;
            check((this.api.event_create)(
                &mut this.event,
                EVENT_BLOCKING_NO_TIMING,
            ))?;
        }
        Ok(this)
    }

    /// Whether host/device allocations may directly share physical memory.
    #[must_use]
    pub const fn shared_memory(&self) -> bool {
        self.shared
    }

    /// Native CUstream for scoped external-library submission.
    #[must_use]
    pub const fn stream(&self) -> Handle {
        self.stream
    }

    /// Native CUcontext for interop within a scoped submission.
    #[must_use]
    pub const fn context(&self) -> Handle {
        self.context
    }

    fn reserve(&self, bytes: usize, host_bytes: usize, available: Memory) -> Result<Memory> {
        let cost = Memory {
            host: host_bytes,
            device: if self.shared && host_bytes != 0 {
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
                && self.shared
            {
                check((self.api.mapped_pointer)(
                    &mut a.address,
                    h.pointer().cast(),
                    0,
                ))?;
            } else {
                check((self.api.alloc)(&mut a.address, bytes))?;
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
            shared_host_memory: self.shared,
            host_import: true,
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
                    &mut raw,
                    bytes,
                    if self.shared { HOST_DEVICE_MAP } else { 0 },
                ))?;
                let pointer = NonNull::new(raw.cast::<u8>()).ok_or(Error::Budget)?;
                std::ptr::write_bytes(pointer.as_ptr(), 0, bytes);
                Some(Host::Pinned(pointer))
            }
        } else {
            None
        };
        let a = self.create(bytes, host)?;
        // SAFETY: freshly created allocation, no previous access.
        let result = unsafe { self.clear(&a) };
        // SAFETY: owning lane; ordered work must finish before reuse.
        unsafe { self.finish() }?;
        result?;
        Ok((a, cost))
    }

    unsafe fn import(
        &mut self,
        memory: HostMemory,
        available: Memory,
    ) -> Result<(Allocation, Memory)> {
        let bytes = memory.len();
        let cost = self.reserve(bytes, memory.allocated_bytes(), available)?;
        // SAFETY: memory is initialized, uniquely owned and remains live until
        // the allocation unregisters it; driver validates host alignment.
        unsafe {
            check((self.api.register)(
                memory.as_ptr().cast(),
                memory.allocated_bytes(),
                if self.shared { HOST_DEVICE_MAP } else { 0 },
            ))?;
        }
        let a = self.create(bytes, Some(Host::Imported(memory)))?;
        // SAFETY: imported storage is exclusively owned by this lane.
        let result = unsafe { self.upload(&a) };
        // SAFETY: owning lane; ordered work must finish before reuse.
        unsafe { self.finish() }?;
        result?;
        Ok((a, cost))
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

    unsafe fn host_write<'a>(&mut self, a: &'a mut Allocation) -> Result<&'a mut [u8]> {
        let pointer = Self::pointer(a)?;
        // SAFETY: initialized host storage, exclusive runtime borrow, no
        // outstanding native commands access this allocation.
        Ok(unsafe { std::slice::from_raw_parts_mut(pointer, a.bytes) })
    }

    unsafe fn upload(&mut self, a: &Allocation) -> Result<()> {
        let pointer = Self::pointer(a)?;
        if a.owns_device {
            // SAFETY: valid pinned source and bounded device destination.
            unsafe {
                check((self.api.h2d)(
                    a.address,
                    pointer.cast(),
                    a.bytes,
                    self.stream,
                ))?;
            }
        }
        Ok(())
    }

    unsafe fn download(&mut self, a: &Allocation) -> Result<()> {
        let pointer = Self::pointer(a)?;
        if a.owns_device {
            // SAFETY: valid pinned destination and bounded device source.
            unsafe {
                check((self.api.d2h)(
                    pointer.cast(),
                    a.address,
                    a.bytes,
                    self.stream,
                ))?;
            }
        }
        Ok(())
    }

    unsafe fn host_read<'a>(&mut self, a: &'a Allocation) -> Result<&'a [u8]> {
        let pointer = Self::pointer(a)?;
        // SAFETY: completion established before host access; initialized memory.
        Ok(unsafe { std::slice::from_raw_parts(pointer, a.bytes) })
    }

    unsafe fn finish(&mut self) -> Result<()> {
        // SAFETY: event and stream belong to the current context. Blocking
        // event synchronization sleeps rather than polling the device.
        unsafe {
            check((self.api.event_record)(self.event, self.stream))?;
            check((self.api.event_sync)(self.event))
        }
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        // SAFETY: only this lane uses the retained primary context/stream.
        unsafe {
            if !self.stream.is_null() {
                (self.api.stream_sync)(self.stream);
            }
            if !self.event.is_null() {
                (self.api.event_destroy)(self.event);
            }
            if !self.stream.is_null() {
                (self.api.stream_destroy)(self.stream);
            }
            (self.api.current)(std::ptr::null_mut());
            (self.api.release)(self.device);
        }
    }
}
