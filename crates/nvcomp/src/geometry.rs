use crate::{
    Workload,
    ffi::{self, Alignment, Api, COMPRESS, DECOMPRESS},
};
use gpu_coprocessing::{Error, Memory, Result};

/// Maximum permitted raw frame size in this adapter. The vendor recommends
/// smaller frames for throughput. Its documented compressor call limit is 16 MiB.
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

pub fn validate_request(frames: usize, frame_bytes: usize, limit: Memory) -> Result<()> {
    if frames == 0 || frame_bytes == 0 || frame_bytes > MAX_FRAME_BYTES {
        return Err(Error::Range);
    }
    let raw = frames.checked_mul(frame_bytes).ok_or(Error::Range)?;
    let minimum_host = raw
        .checked_add(Descriptors::new(frames)?.bytes)
        .ok_or(Error::Range)?;
    if minimum_host > limit.host || limit.device == 0 {
        return Err(Error::Budget);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub frames: usize,
    pub frame_bytes: usize,
    pub workload: Workload,
    pub encoded_bound: usize,
    pub plain_alignment: usize,
    pub encoded_alignment: usize,
    pub plain_stride: usize,
    pub encoded_stride: usize,
    pub encode_scratch: usize,
    pub decode_scratch: usize,
}

impl Geometry {
    pub fn query(api: &Api, frames: usize, frame_bytes: usize, workload: Workload) -> Result<Self> {
        if frames == 0 || frame_bytes == 0 || frame_bytes > MAX_FRAME_BYTES {
            return Err(Error::Range);
        }
        let total = frames.checked_mul(frame_bytes).ok_or(Error::Range)?;
        let mut encode = Alignment {
            input: 1,
            output: 1,
            temp: 1,
        };
        let mut decode = Alignment {
            input: 1,
            output: 1,
            temp: 1,
        };
        let mut bound = 0;
        let mut encode_scratch = 0;
        let mut decode_scratch = 0;
        // SAFETY: called on the selected CUDA context's owning lane. All
        // scalar outputs are initialized and have the exact C ABI layout.
        unsafe {
            ffi::check(
                (api.bound)(frame_bytes, COMPRESS, &raw mut bound),
                "encode bound",
            )?;
            if workload.encodes() {
                ffi::check(
                    (api.compress_alignment)(COMPRESS, &raw mut encode),
                    "encode alignment",
                )?;
                ffi::check(
                    (api.compress_temp)(
                        frames,
                        frame_bytes,
                        COMPRESS,
                        &raw mut encode_scratch,
                        total,
                    ),
                    "encode workspace",
                )?;
            }
            if workload.decodes() {
                ffi::check(
                    (api.decompress_alignment)(DECOMPRESS, &raw mut decode),
                    "decode alignment",
                )?;
                ffi::check(
                    (api.decompress_temp)(
                        frames,
                        frame_bytes,
                        DECOMPRESS,
                        &raw mut decode_scratch,
                        total,
                    ),
                    "decode workspace",
                )?;
            }
        }
        if bound == 0
            || ![
                encode.input,
                encode.output,
                encode.temp,
                decode.input,
                decode.output,
                decode.temp,
            ]
            .into_iter()
            .all(|n| n.is_power_of_two() && n <= 256)
        {
            return Err(Error::Unsupported);
        }
        let plain_alignment = encode.input.max(decode.output).max(16);
        let encoded_alignment = encode.output.max(decode.input).max(16);
        let plain_stride = frame_bytes
            .checked_next_multiple_of(plain_alignment)
            .ok_or(Error::Range)?;
        let encoded_stride = bound
            .checked_next_multiple_of(encoded_alignment)
            .ok_or(Error::Range)?;
        // Vendor release notes identify a 1.5x async scratch workaround for
        // high-level Zstd 1.5.6 output. The trusted decoder is still limited
        // to valid supported frames; this is not input validation.
        let decode_scratch = decode_scratch
            .checked_add(decode_scratch.div_ceil(2))
            .ok_or(Error::Range)?;
        let geometry = Self {
            frames,
            frame_bytes,
            workload,
            encoded_bound: bound,
            plain_alignment,
            encoded_alignment,
            plain_stride,
            encoded_stride,
            encode_scratch,
            decode_scratch,
        };
        geometry.arena_sizes()?;
        Ok(geometry)
    }

    pub fn arena_sizes(self) -> Result<[usize; 4]> {
        Ok([
            self.frames
                .checked_mul(self.plain_stride)
                .ok_or(Error::Range)?,
            self.frames
                .checked_mul(self.encoded_stride)
                .ok_or(Error::Range)?,
            Descriptors::new(self.frames)?.bytes,
            self.encode_scratch.max(self.decode_scratch).max(1),
        ])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptors {
    pub count: usize,
    pub encoded_ptrs: usize,
    pub plain_sizes: usize,
    pub encoded_sizes: usize,
    pub actual: usize,
    pub statuses: usize,
    pub bytes: usize,
}

impl Descriptors {
    pub fn new(count: usize) -> Result<Self> {
        if count == 0 {
            return Err(Error::Range);
        }
        let word = count.checked_mul(8).ok_or(Error::Range)?;
        let bytes = count.checked_mul(44).ok_or(Error::Range)?;
        Ok(Self {
            count,
            encoded_ptrs: word,
            plain_sizes: 2 * word,
            encoded_sizes: 3 * word,
            actual: 4 * word,
            statuses: 5 * word,
            bytes,
        })
    }

    pub const fn words(self) -> usize {
        self.encoded_ptrs
    }

    pub fn write_word(bytes: &mut [u8], offset: usize, value: u64) -> Result<()> {
        bytes
            .get_mut(offset..offset.checked_add(8).ok_or(Error::Range)?)
            .ok_or(Error::Range)?
            .copy_from_slice(&value.to_ne_bytes());
        Ok(())
    }

    pub fn read_word(bytes: &[u8], index: usize) -> Result<usize> {
        let start = index.checked_mul(8).ok_or(Error::Range)?;
        let bytes: [u8; 8] = bytes
            .get(start..start.checked_add(8).ok_or(Error::Range)?)
            .ok_or(Error::Range)?
            .try_into()
            .map_err(|_| Error::Range)?;
        usize::try_from(u64::from_ne_bytes(bytes)).map_err(|_| Error::Range)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn descriptor_layout_is_aligned_and_checked() -> Result<()> {
        let d = Descriptors::new(3)?;
        assert_eq!(d.encoded_ptrs, 24);
        assert_eq!(d.plain_sizes, 48);
        assert_eq!(d.encoded_sizes, 72);
        assert_eq!(d.actual, 96);
        assert_eq!(d.statuses, 120);
        assert_eq!(d.bytes, 132);
        assert_eq!(Descriptors::new(0), Err(Error::Range));
        assert_eq!(Descriptors::new(usize::MAX), Err(Error::Range));
        let mut bytes = vec![0; d.bytes];
        Descriptors::write_word(&mut bytes, d.actual, 255)?;
        assert_eq!(Descriptors::read_word(&bytes[d.actual..], 0), Ok(255));
        assert_eq!(
            Descriptors::read_word(&bytes, usize::MAX),
            Err(Error::Range)
        );
        Ok(())
    }

    #[test]
    fn geometry_rejects_impossible_requests_before_driver_query() {
        let limit = Memory {
            host: 1024,
            device: 1024,
        };
        assert_eq!(validate_request(0, 64, limit), Err(Error::Range));
        assert_eq!(validate_request(usize::MAX, 64, limit), Err(Error::Range));
        assert_eq!(
            validate_request(1, MAX_FRAME_BYTES + 1, limit),
            Err(Error::Range)
        );
        assert_eq!(validate_request(100, 64, limit), Err(Error::Budget));
        assert_eq!(validate_request(2, 64, limit), Ok(()));
    }

    #[test]
    fn geometry_overflow_is_rejected() {
        let geometry = Geometry {
            frames: usize::MAX,
            frame_bytes: 64,
            workload: Workload::Both,
            encoded_bound: 128,
            plain_alignment: 16,
            encoded_alignment: 16,
            plain_stride: 64,
            encoded_stride: 128,
            encode_scratch: 0,
            decode_scratch: 0,
        };
        assert_eq!(geometry.arena_sizes(), Err(Error::Range));
    }
}
