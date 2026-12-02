//! CUDA-native output compaction. The packed layout has a checked upper
//! bound equal to the original encoded arena, so no frame can overrun it.
use crate::{
    address,
    geometry::{Descriptors, Geometry},
};
use gpu_coprocessing::{
    Error, Result,
    cuda::{Allocation, Cuda, Launch},
};
use std::ffi::c_void;

pub const ALIGNMENT: usize = 16;
const PTX: &str = include_str!("kernels/compact.ptx");

pub fn workspace(count: usize) -> Result<usize> {
    count
        .checked_add(1)
        .and_then(|n| n.checked_mul(8))
        .ok_or(Error::Range)
}

pub unsafe fn submit(
    cuda: &mut Cuda,
    encoded: &Allocation,
    packed: (&Allocation, u64),
    metadata: &Allocation,
    scratch: &Allocation,
    geometry: Geometry,
    layout: Descriptors,
) -> Result<()> {
    let count = u64::try_from(layout.count).map_err(|_| Error::Range)?;
    let stride = u64::try_from(geometry.encoded_stride).map_err(|_| Error::Range)?;
    let bound = u64::try_from(geometry.encoded_bound).map_err(|_| Error::Range)?;
    let extent = layout
        .count
        .checked_mul(geometry.encoded_stride)
        .ok_or(Error::Range)?;
    if extent > encoded.len()
        || extent > packed.0.len()
        || !packed.1.is_multiple_of(ALIGNMENT as u64)
        || layout.bytes > metadata.len()
        || workspace(layout.count)? > scratch.len()
        || !geometry.encoded_stride.is_multiple_of(ALIGNMENT)
        || geometry.encoded_bound > geometry.encoded_stride
    {
        return Err(Error::Range);
    }
    let sizes = address(metadata, layout.encoded_sizes)?;
    let statuses = address(metadata, layout.statuses)?;
    let offsets = scratch.address();
    let input = encoded.address();
    let output = packed.1;
    // CUDA copies kernel parameter values during submission. All addresses
    // are exact device pointers, and all scalar arguments are 64-bit words.
    let mut prefix = [
        std::ptr::from_ref(&sizes).cast_mut().cast::<c_void>(),
        std::ptr::from_ref(&statuses).cast_mut().cast(),
        std::ptr::from_ref(&offsets).cast_mut().cast(),
        std::ptr::from_ref(&count).cast_mut().cast(),
        std::ptr::from_ref(&bound).cast_mut().cast(),
    ];
    let mut copy = [
        std::ptr::from_ref(&input).cast_mut().cast::<c_void>(),
        std::ptr::from_ref(&output).cast_mut().cast(),
        std::ptr::from_ref(&sizes).cast_mut().cast(),
        std::ptr::from_ref(&statuses).cast_mut().cast(),
        std::ptr::from_ref(&offsets).cast_mut().cast(),
        std::ptr::from_ref(&count).cast_mut().cast(),
        std::ptr::from_ref(&stride).cast_mut().cast(),
        std::ptr::from_ref(&bound).cast_mut().cast(),
    ];
    // SAFETY: caller reserves all four allocations through completion.
    // Kernels skip invalid statuses/sizes, each slot is bounded by stride,
    // prefix sums are bounded by extent, and both launches are ordered
    // after encoding on the same stream. The PTX ABI matches the arguments.
    unsafe {
        cuda.launch_ptx(
            PTX,
            c"compact_prefix",
            Launch {
                grid: [1, 1, 1],
                block: [256, 1, 1],
                shared_bytes: 0,
            },
            &mut prefix,
        )?;
        cuda.launch_ptx(
            PTX,
            c"compact_copy",
            Launch {
                grid: [u32::try_from(layout.count).map_err(|_| Error::Range)?, 1, 1],
                block: [128, 1, 1],
                shared_bytes: 0,
            },
            &mut copy,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn workspace_bounds() -> Result<()> {
        assert_eq!(workspace(1)?, 16);
        assert_eq!(workspace(3072)?, 24_584);
        assert_eq!(workspace(usize::MAX), Err(Error::Range));
        Ok(())
    }
}
