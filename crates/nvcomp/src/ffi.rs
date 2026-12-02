//! Minimal typed ABI for the independently installed nvCOMP 5.3 library.
//! No vendor implementation, headers or redistribution artifacts are bundled.
use gpu_coprocessing::{Error, Result};
use libloading::Library;
use std::{
    ffi::c_void,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

type Ptr = *mut c_void;
type Status = i32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CompressOptions {
    reserved: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DecompressOptions {
    backend: i32,
    reserved: [u8; 60],
}

pub const COMPRESS: CompressOptions = CompressOptions { reserved: [0; 64] };
pub const DECOMPRESS: DecompressOptions = DecompressOptions {
    backend: 0,
    reserved: [0; 60],
};

#[repr(C)]
#[derive(Default)]
pub struct Alignment {
    pub input: usize,
    pub output: usize,
    pub temp: usize,
}

#[repr(C)]
#[derive(Default)]
struct Properties {
    version: u32,
    cudart_version: u32,
}

type Align<T> = unsafe extern "C" fn(T, *mut Alignment) -> Status;
type Temp<T> = unsafe extern "C" fn(usize, usize, T, *mut usize, usize) -> Status;
type Bound = unsafe extern "C" fn(usize, CompressOptions, *mut usize) -> Status;
type Compress = unsafe extern "C" fn(
    Ptr,
    Ptr,
    usize,
    usize,
    Ptr,
    usize,
    Ptr,
    Ptr,
    CompressOptions,
    Ptr,
    Ptr,
) -> Status;
type Decompress = unsafe extern "C" fn(
    Ptr,
    Ptr,
    Ptr,
    Ptr,
    usize,
    Ptr,
    usize,
    Ptr,
    DecompressOptions,
    Ptr,
    Ptr,
) -> Status;

pub struct Api {
    _library: Library,
    path: PathBuf,
    pub compress_alignment: Align<CompressOptions>,
    pub decompress_alignment: Align<DecompressOptions>,
    pub compress_temp: Temp<CompressOptions>,
    pub decompress_temp: Temp<DecompressOptions>,
    pub bound: Bound,
    pub compress: Compress,
    pub decompress: Decompress,
}

pub fn check(status: Status, operation: &str) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Driver(format!(
            "nvCOMP {operation}: status {status}"
        )))
    }
}

// A library can launch work that survives cancellation of its Rust future.
// Keep one validated library loaded for the process lifetime, not per batch.
static API: OnceLock<Api> = OnceLock::new();
static INITIALIZE: Mutex<()> = Mutex::new(());

pub unsafe fn load(path: &Path) -> Result<&'static Api> {
    if usize::BITS != 64 {
        return Err(Error::Unsupported);
    }
    let path = path
        .canonicalize()
        .map_err(|error| Error::Driver(error.to_string()))?;
    let _guard = INITIALIZE.lock().map_err(|_| Error::Closed)?;
    if let Some(api) = API.get() {
        return if api.path == path {
            Ok(api)
        } else {
            Err(Error::Unsupported)
        };
    }
    // SAFETY: caller supplies a trusted installed library. Symbols and
    // structure layouts are the nvCOMP 5.3 C ABI, verified before use.
    let api = unsafe { Api::open(path) }?;
    API.set(api).map_err(|_| Error::Closed)?;
    API.get().ok_or(Error::Closed)
}

impl Api {
    unsafe fn open(path: PathBuf) -> Result<Self> {
        // SAFETY: trusted library path and C signatures from the 5.3 ABI.
        unsafe {
            let library = Library::new(&path).map_err(|error| Error::Driver(error.to_string()))?;
            let properties: libloading::Symbol<unsafe extern "C" fn(*mut Properties) -> Status> =
                library
                    .get(b"nvcompGetProperties\0")
                    .map_err(|error| Error::Driver(error.to_string()))?;
            let mut version = Properties::default();
            check(properties(&raw mut version), "properties")?;
            if version.version != 5300 {
                return Err(Error::Unsupported);
            }
            macro_rules! symbol {
                ($name:literal) => {
                    *library
                        .get(concat!("nvcompBatchedZstd", $name, "\0").as_bytes())
                        .map_err(|error| Error::Driver(error.to_string()))?
                };
            }
            Ok(Self {
                compress_alignment: symbol!("CompressGetRequiredAlignments"),
                decompress_alignment: symbol!("DecompressGetRequiredAlignments"),
                compress_temp: symbol!("CompressGetTempSizeAsync"),
                decompress_temp: symbol!("DecompressGetTempSizeAsync"),
                bound: symbol!("CompressGetMaxOutputChunkSize"),
                compress: symbol!("CompressAsync"),
                decompress: symbol!("DecompressAsync"),
                _library: library,
                path,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn abi_layouts() {
        assert_eq!(size_of::<CompressOptions>(), 64);
        assert_eq!(align_of::<CompressOptions>(), 1);
        assert_eq!(size_of::<DecompressOptions>(), 64);
        assert_eq!(align_of::<DecompressOptions>(), 4);
        assert_eq!(size_of::<Properties>(), 8);
        assert_eq!(size_of::<Alignment>(), 3 * size_of::<usize>());
    }
}
