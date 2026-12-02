use gpu_coprocessing::{Error, Result};
use libloading::Library;
use std::{ffi::c_void, ptr::NonNull};

type Ptr = *mut c_void;
type Create = unsafe extern "C" fn() -> Ptr;
type Free = unsafe extern "C" fn(Ptr) -> usize;
type Encode = unsafe extern "C" fn(Ptr, Ptr, usize, *const c_void, usize, i32) -> usize;
type Decode = unsafe extern "C" fn(Ptr, Ptr, usize, *const c_void, usize) -> usize;

pub struct Reference {
    _library: Library,
    encoder: NonNull<c_void>,
    decoder: NonNull<c_void>,
    free_encoder: Free,
    free_decoder: Free,
    encode: Encode,
    decode: Decode,
    bound: unsafe extern "C" fn(usize) -> usize,
    is_error: unsafe extern "C" fn(usize) -> u32,
}

impl Reference {
    pub fn new() -> Result<Self> {
        // SAFETY: system-installed libzstd, stable C ABI. Context ownership
        // is local to the calling thread; library outlives all function pointers.
        unsafe {
            let library =
                Library::new("libzstd.so.1").map_err(|error| Error::Driver(error.to_string()))?;
            macro_rules! symbol {
                ($name:literal) => {
                    *library
                        .get(concat!($name, "\0").as_bytes())
                        .map_err(|error| Error::Driver(error.to_string()))?
                };
            }
            let create_encoder: Create = symbol!("ZSTD_createCCtx");
            let create_decoder: Create = symbol!("ZSTD_createDCtx");
            let free_encoder: Free = symbol!("ZSTD_freeCCtx");
            let free_decoder: Free = symbol!("ZSTD_freeDCtx");
            let encode = symbol!("ZSTD_compressCCtx");
            let decode = symbol!("ZSTD_decompressDCtx");
            let bound = symbol!("ZSTD_compressBound");
            let is_error = symbol!("ZSTD_isError");
            let encoder = NonNull::new(create_encoder()).ok_or(Error::Budget)?;
            let Some(decoder) = NonNull::new(create_decoder()) else {
                free_encoder(encoder.as_ptr());
                return Err(Error::Budget);
            };
            Ok(Self {
                _library: library,
                encoder,
                decoder,
                free_encoder,
                free_decoder,
                encode,
                decode,
                bound,
                is_error,
            })
        }
    }

    pub fn bound(&self, len: usize) -> usize {
        // SAFETY: pure size-bound query for the loaded ABI.
        unsafe { (self.bound)(len) }
    }

    pub fn encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        // SAFETY: live context, disjoint slices with exact capacities.
        let result = unsafe {
            (self.encode)(
                self.encoder.as_ptr(),
                output.as_mut_ptr().cast(),
                output.len(),
                input.as_ptr().cast(),
                input.len(),
                1,
            )
        };
        self.check(result)
    }

    pub fn decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<usize> {
        // SAFETY: live context and independent slices, bounded CPU decoder.
        let result = unsafe {
            (self.decode)(
                self.decoder.as_ptr(),
                output.as_mut_ptr().cast(),
                output.len(),
                input.as_ptr().cast(),
                input.len(),
            )
        };
        self.check(result)
    }

    fn check(&self, size: usize) -> Result<usize> {
        // SAFETY: zstd status encoding queried by the matching library.
        if unsafe { (self.is_error)(size) } != 0 {
            Err(Error::Driver("CPU Zstd error".into()))
        } else {
            Ok(size)
        }
    }
}

impl Drop for Reference {
    fn drop(&mut self) {
        // SAFETY: uniquely owned contexts and retained library.
        unsafe {
            (self.free_decoder)(self.decoder.as_ptr());
            (self.free_encoder)(self.encoder.as_ptr());
        }
    }
}
