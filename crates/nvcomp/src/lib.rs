//! Optional nvCOMP Zstd adapter using the generic GPU resource runtime.
//!
//! The application chooses frame sizes, batching and its wire format. No
//! storage, transport or network trust policy is implemented here.
mod ffi;
mod geometry;

use ffi::{Api, COMPRESS, DECOMPRESS};
use geometry::{Descriptors, Geometry};
use gpu_coprocessing::{
    Backend, Buffer, Device, Error, HostAccess, HostBatch, Placement, Region, Result, Transfer,
    TransferDirection,
    cuda::{Allocation, Cuda},
};
use std::{marker::PhantomData, path::Path};

pub use geometry::MAX_FRAME_BYTES;

/// Select the operations supported by an arena and its scratch allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Workload {
    /// Compression only.
    Encode,
    /// Trusted-input decompression only.
    TrustedDecode,
    /// Both directions, sharing the larger workspace.
    Both,
}

impl Workload {
    const fn encodes(self) -> bool {
        !matches!(self, Self::TrustedDecode)
    }
    const fn decodes(self) -> bool {
        !matches!(self, Self::Encode)
    }
}

/// A validated, process-lifetime nvCOMP library handle.
#[derive(Clone, Copy)]
pub struct Zstd(&'static Api);

impl Zstd {
    /// Load the nvCOMP 5.3 C ABI from an explicitly installed library.
    /// The first successful load is retained until process exit.
    ///
    /// # Safety
    /// The path must identify a trusted, authentic library implementing
    /// the tested nvCOMP ABI. Loading a native library executes its code.
    ///
    /// # Errors
    /// Returns loader, ABI version or initialization errors.
    pub unsafe fn load(path: &Path) -> Result<Self> {
        // SAFETY: forwarded trusted-library requirement.
        unsafe { ffi::load(path) }.map(Self)
    }

    /// Allocate a reusable, independent batch arena on the selected device.
    /// The memory budget includes plain, encoded, descriptor and scratch
    /// allocations; no codec allocation is hidden from the runtime.
    ///
    /// # Errors
    /// Returns geometry, native workspace, admission or memory errors.
    pub async fn batch(
        &self,
        device: &Device<Cuda>,
        frames: usize,
        frame_bytes: usize,
        workload: Workload,
    ) -> Result<Batch> {
        geometry::validate_request(frames, frame_bytes, device.limits().memory)?;
        let api = self.0;
        // SAFETY: geometry queries only inspect the current CUDA device;
        // no native buffers or asynchronous kernel resources are accessed.
        let geometry = unsafe {
            device.submit(&[], move |_, _| {
                Geometry::query(api, frames, frame_bytes, workload)
            })
        }?
        .await?;
        let [plain, encoded, metadata, scratch] = geometry.arena_sizes()?;
        let host = plain
            .checked_add(encoded)
            .and_then(|n| n.checked_add(metadata))
            .ok_or(Error::Range)?;
        let limit = device.limits().memory;
        if host > limit.host || scratch > limit.device {
            return Err(Error::Budget);
        }
        Ok(Batch {
            device: device.clone(),
            api,
            geometry,
            plain: device.allocate(plain, Placement::HostDevice)?.await?,
            encoded: device.allocate(encoded, Placement::HostDevice)?.await?,
            metadata: device.allocate(metadata, Placement::HostDevice)?.await?,
            scratch: device.allocate(scratch, Placement::Device)?.await?,
        })
    }
}

/// One reusable batch arena. Multiple independently owned arenas share the
/// same device's memory budget and can execute concurrently.
pub struct Batch {
    device: Device<Cuda>,
    api: &'static Api,
    geometry: Geometry,
    plain: Buffer<Cuda>,
    encoded: Buffer<Cuda>,
    metadata: Buffer<Cuda>,
    scratch: Buffer<Cuda>,
}

#[derive(Clone, Copy)]
struct Frame {
    plain: usize,
    encoded: usize,
}

#[derive(Clone, Copy)]
enum Direction {
    Encode,
    Decode,
}

impl Direction {
    const fn decode(self) -> bool {
        matches!(self, Self::Decode)
    }

    const fn input(self, frame: Frame) -> usize {
        match self {
            Self::Encode => frame.plain,
            Self::Decode => frame.encoded,
        }
    }

    const fn output_stride(self, geometry: Geometry) -> usize {
        match self {
            Self::Encode => geometry.encoded_stride,
            Self::Decode => geometry.plain_stride,
        }
    }
}

impl Batch {
    /// Maximum number of frames per batch.
    #[must_use = "Use the batch capacity to select frame count"]
    pub const fn capacity(&self) -> usize {
        self.geometry.frames
    }

    /// Maximum decoded bytes per frame.
    #[must_use = "Use the frame limit to select input lengths"]
    pub const fn frame_bytes(&self) -> usize {
        self.geometry.frame_bytes
    }

    /// Maximum compressed bytes accepted per independent frame.
    #[must_use = "Use the bound to check encoded frame lengths"]
    pub const fn encoded_bound(&self) -> usize {
        self.geometry.encoded_bound
    }

    /// The allocated device-only scratch capacity, in bytes.
    #[must_use = "Use the workspace size to plan the device memory budget"]
    pub fn workspace_bytes(&self) -> usize {
        self.scratch.len()
    }

    /// Acquire pinned/shared input slices for independent standard Zstd
    /// frames. Fill the returned exact regions, possibly using async IO,
    /// then finish the input lease to execute the codec.
    ///
    /// # Errors
    /// Returns geometry, allocation or mapping errors.
    pub async fn prepare_compress(&mut self, lengths: &[usize]) -> Result<Input<'_>> {
        self.check_count(lengths.len())?;
        let frames = lengths
            .iter()
            .map(|&plain| Frame { plain, encoded: 0 })
            .collect();
        self.prepare(Direction::Encode, frames).await
    }

    /// Compress independent standard Zstandard frames. Fill receives the
    /// exact pinned input region; callers may read a file directly into it.
    /// The result borrows this arena until its host mapping is released.
    ///
    /// # Errors
    /// Returns invalid-length, input IO, admission, native codec or
    /// per-frame status errors. No output is published on partial failure.
    pub async fn compress(
        &mut self,
        lengths: &[usize],
        fill: impl FnMut(usize, &mut [u8]) -> Result<()>,
    ) -> Result<Output<'_>> {
        let input = self.prepare_compress(lengths).await?;
        input.fill(fill).await
    }

    /// Decompress independently encoded, already validated standard Zstd
    /// frames. Each pair is (encoded bytes, exact decoded bytes).
    ///
    /// # Safety
    /// nvCOMP 5.3 does not safely handle invalid or corrupt Zstd data.
    /// Every supplied byte sequence must be known valid, dictionary-free,
    /// supported by this decoder and have the specified decoded length.
    /// In particular, do not call this for arbitrary network input, even
    /// when its outer frame header or decoded content hash is available.
    ///
    /// # Errors
    /// Returns invalid-length, IO, admission, native codec or per-frame
    /// status/length errors. No output is published on partial failure.
    pub async unsafe fn decompress_trusted(
        &mut self,
        lengths: &[(usize, usize)],
        fill: impl FnMut(usize, &mut [u8]) -> Result<()>,
    ) -> Result<Output<'_>> {
        self.check_count(lengths.len())?;
        let frames = lengths
            .iter()
            .map(|&(encoded, plain)| Frame { plain, encoded })
            .collect();
        self.prepare(Direction::Decode, frames)
            .await?
            .fill(fill)
            .await
    }

    const fn check_count(&self, count: usize) -> Result<()> {
        if count == 0 || count > self.capacity() {
            Err(Error::Range)
        } else {
            Ok(())
        }
    }

    async fn prepare(&mut self, direction: Direction, frames: Vec<Frame>) -> Result<Input<'_>> {
        let geometry = self.geometry;
        if (direction.decode() && !geometry.workload.decodes())
            || (!direction.decode() && !geometry.workload.encodes())
        {
            return Err(Error::Unsupported);
        }
        for frame in &frames {
            if frame.plain == 0
                || frame.plain > geometry.frame_bytes
                || (direction.decode()
                    && (frame.encoded == 0 || frame.encoded > geometry.encoded_bound))
            {
                return Err(Error::Range);
            }
        }
        let (input, stride) = if direction.decode() {
            (&self.encoded, geometry.encoded_stride)
        } else {
            (&self.plain, geometry.plain_stride)
        };
        let regions = frames
            .iter()
            .enumerate()
            .map(|(index, frame)| Region::new(input, index * stride, direction.input(*frame)))
            .collect::<Result<Vec<_>>>()?;
        let mapping = self.device.map(&regions, HostAccess::Overwrite)?.await?;
        Ok(Input {
            arena: self,
            mapping,
            direction,
            frames,
        })
    }

    async fn execute(
        &mut self,
        direction: Direction,
        frames: Vec<Frame>,
        input: HostBatch<Cuda>,
    ) -> Result<Output<'_>> {
        let geometry = self.geometry;
        let expected = frames.iter().map(|frame| frame.plain).collect::<Vec<_>>();
        let count = frames.len();
        let api = self.api;
        let descriptors = Descriptors::new(count)?;
        let buffers = [
            self.plain.clone(),
            self.encoded.clone(),
            self.metadata.clone(),
            self.scratch.clone(),
        ];
        let size_offset = if direction.decode() {
            descriptors.actual
        } else {
            descriptors.encoded_sizes
        };
        // For decode the exact output lengths are known already. Include
        // their ranges in the same DMA batch as size and status readback.
        let mut readback = if direction.decode() {
            self.output_regions(direction, &expected)?
        } else {
            Vec::new()
        };
        let metadata_index = readback.len();
        readback.push(Region::new(
            &self.metadata,
            size_offset,
            descriptors.words(),
        )?);
        readback.push(Region::new(
            &self.metadata,
            descriptors.statuses,
            count * 4,
        )?);
        // SAFETY: the four arenas are distinct and exclusively scheduled.
        // All lengths/strides were validated, the vendor library is retained
        // for the process lifetime, and the trusted decode contract is explicit.
        let ((), mapping) = unsafe {
            self.device
                .submit_mapped_readback(input, &buffers, &readback, move |cuda, buffers| {
                    submit(
                        cuda,
                        buffers,
                        api,
                        geometry,
                        descriptors,
                        direction,
                        &frames,
                    )
                })
        }?
        .await?;
        let sizes = result_sizes(
            mapping.bytes(metadata_index)?,
            mapping.bytes(metadata_index + 1)?,
            &expected,
            direction,
            geometry.encoded_bound,
        )?;
        let mapping = if direction.decode() {
            mapping
        } else {
            // Encoding needs one additional transfer once sizes are known;
            // download only actual frame bytes, never padded slots.
            drop(mapping.release()?);
            self.device
                .map(&self.output_regions(direction, &sizes)?, HostAccess::Read)?
                .await?
        };
        Ok(Output {
            mapping,
            count,
            arena: PhantomData,
        })
    }

    fn output_regions(&self, direction: Direction, sizes: &[usize]) -> Result<Vec<Region<Cuda>>> {
        let buffer = if direction.decode() {
            &self.plain
        } else {
            &self.encoded
        };
        let stride = direction.output_stride(self.geometry);
        sizes
            .iter()
            .enumerate()
            .map(|(index, &len)| Region::new(buffer, index * stride, len))
            .collect()
    }
}

/// Exclusive host input lease, borrowing a reusable arena.
///
/// Callers may fill these regions off the GPU submission lane. The safe
/// constructor produces compression inputs only; trusted decode uses the
/// explicitly unsafe convenience API.
pub struct Input<'a> {
    arena: &'a mut Batch,
    mapping: HostBatch<Cuda>,
    direction: Direction,
    frames: Vec<Frame>,
}

impl<'a> Input<'a> {
    /// Number of exact input regions.
    #[must_use = "Use the input count to iterate over frames"]
    pub fn len(&self) -> usize {
        self.mapping.len()
    }

    /// Whether this input lease is empty.
    #[must_use = "Use the empty-input check"]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow an exact pinned input slice. Replace all bytes before finish.
    ///
    /// # Errors
    /// Returns Range for an invalid frame index.
    pub fn frame_mut(&mut self, index: usize) -> Result<&mut [u8]> {
        self.mapping.bytes_mut(index)
    }

    /// Submit input upload, codec and known-size readback together.
    ///
    /// # Errors
    /// Returns native, admission, status or readback errors.
    pub async fn finish(self) -> Result<Output<'a>> {
        self.arena
            .execute(self.direction, self.frames, self.mapping)
            .await
    }

    async fn fill(
        mut self,
        mut fill: impl FnMut(usize, &mut [u8]) -> Result<()>,
    ) -> Result<Output<'a>> {
        for index in 0..self.len() {
            if let Err(error) = fill(index, self.frame_mut(index)?) {
                self.mapping.release()?.await?;
                return Err(error);
            }
        }
        self.finish().await
    }
}

/// A host-visible result, borrowing its reusable arena.
pub struct Output<'a> {
    mapping: HostBatch<Cuda>,
    count: usize,
    arena: PhantomData<&'a mut Batch>,
}

impl Output<'_> {
    /// Number of completed frames.
    #[must_use = "Use the result count to iterate over frames"]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Whether this result contains no frames.
    #[must_use = "Use the empty-result check"]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow an exact-length frame directly from pinned memory.
    ///
    /// # Errors
    /// Returns Range for an invalid index.
    pub fn frame(&self, index: usize) -> Result<&[u8]> {
        if index >= self.count {
            return Err(Error::Range);
        }
        self.mapping.bytes(index)
    }

    /// Return the arena's read mapping to the runtime.
    ///
    /// # Errors
    /// Returns release or device shutdown errors.
    pub async fn release(self) -> Result<()> {
        self.mapping.release()?.await
    }
}

fn result_sizes(
    sizes: &[u8],
    statuses: &[u8],
    expected: &[usize],
    direction: Direction,
    bound: usize,
) -> Result<Vec<usize>> {
    if sizes.len() != expected.len().checked_mul(8).ok_or(Error::Range)?
        || statuses.len() != expected.len().checked_mul(4).ok_or(Error::Range)?
    {
        return Err(Error::Range);
    }
    expected
        .iter()
        .zip(statuses.as_chunks::<4>().0)
        .enumerate()
        .map(|(index, (&plain, status))| {
            let status = i32::from_ne_bytes(*status);
            ffi::check(status, "frame")?;
            let len = Descriptors::read_word(sizes, index)?;
            if len == 0
                || if direction.decode() {
                    len != plain
                } else {
                    len > bound
                }
            {
                return Err(Error::Driver("nvCOMP frame length mismatch".into()));
            }
            Ok(len)
        })
        .collect()
}

fn address(allocation: &Allocation, offset: usize) -> Result<u64> {
    if offset >= allocation.len() {
        return Err(Error::Range);
    }
    allocation
        .address()
        .checked_add(u64::try_from(offset).map_err(|_| Error::Range)?)
        .ok_or(Error::Range)
}

fn pointer(allocation: &Allocation, offset: usize) -> Result<*mut std::ffi::c_void> {
    Ok(std::ptr::without_provenance_mut(
        usize::try_from(address(allocation, offset)?).map_err(|_| Error::Range)?,
    ))
}

fn fill_descriptors(
    bytes: &mut [u8],
    layout: Descriptors,
    geometry: Geometry,
    frames: &[Frame],
    plain: &Allocation,
    encoded: &Allocation,
) -> Result<()> {
    bytes.fill(0);
    bytes
        .get_mut(layout.statuses..layout.bytes)
        .ok_or(Error::Range)?
        .fill(0xff);
    for (index, frame) in frames.iter().enumerate() {
        let at = index * 8;
        Descriptors::write_word(bytes, at, address(plain, index * geometry.plain_stride)?)?;
        Descriptors::write_word(
            bytes,
            layout.encoded_ptrs + at,
            address(encoded, index * geometry.encoded_stride)?,
        )?;
        Descriptors::write_word(
            bytes,
            layout.plain_sizes + at,
            u64::try_from(frame.plain).map_err(|_| Error::Range)?,
        )?;
        Descriptors::write_word(
            bytes,
            layout.encoded_sizes + at,
            u64::try_from(frame.encoded).map_err(|_| Error::Range)?,
        )?;
    }
    Ok(())
}

fn submit(
    cuda: &mut Cuda,
    buffers: &[&Allocation],
    api: &Api,
    geometry: Geometry,
    layout: Descriptors,
    direction: Direction,
    frames: &[Frame],
) -> Result<()> {
    let [plain, encoded, metadata, scratch] = buffers else {
        return Err(Error::Range);
    };
    if layout.bytes > metadata.len() || layout.count != frames.len() {
        return Err(Error::Range);
    }
    // SAFETY: the native callback exclusively owns metadata, all previous
    // accesses to it have finished, and its initialized pinned host mirror
    // is at least layout.bytes long. We do not access it after upload.
    let bytes = unsafe {
        let host = cuda.host_pointer(metadata)?;
        std::slice::from_raw_parts_mut(host.as_ptr(), layout.bytes)
    };
    fill_descriptors(bytes, layout, geometry, frames, plain, encoded)?;
    // SAFETY: exact valid metadata range; ordered on the selected CUDA
    // stream before the vendor kernel, and all arenas remain reserved.
    unsafe {
        cuda.transfer(
            &[Transfer {
                allocation: metadata,
                offset: 0,
                len: layout.bytes,
            }],
            TransferDirection::Upload,
        )?;
    }
    let plain_ptrs = pointer(metadata, 0)?;
    let encoded_ptrs = pointer(metadata, layout.encoded_ptrs)?;
    let plain_sizes = pointer(metadata, layout.plain_sizes)?;
    let encoded_sizes = pointer(metadata, layout.encoded_sizes)?;
    let statuses = pointer(metadata, layout.statuses)?;
    let temp = pointer(scratch, 0)?;
    // SAFETY: nvCOMP's versioned options and device pointer arrays match the
    // checked layout, each frame fits the queried maximum and alignment,
    // scratch is at least the queried amount, and the selected stream is live.
    // The unsafe public decode contract supplies valid supported input.
    let status = unsafe {
        match direction {
            Direction::Encode => (api.compress)(
                plain_ptrs,
                plain_sizes,
                geometry.frame_bytes,
                layout.count,
                temp,
                geometry.encode_scratch,
                encoded_ptrs,
                encoded_sizes,
                COMPRESS,
                statuses,
                cuda.stream(),
            ),
            Direction::Decode => (api.decompress)(
                encoded_ptrs,
                encoded_sizes,
                plain_sizes,
                pointer(metadata, layout.actual)?,
                layout.count,
                temp,
                geometry.decode_scratch,
                plain_ptrs,
                DECOMPRESS,
                statuses,
                cuda.stream(),
            ),
        }
    };
    ffi::check(status, "submit")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn status_and_size_checks_reject_partial_results() {
        let sizes = [4_u64.to_ne_bytes(), 5_u64.to_ne_bytes()].concat();
        let statuses = [0; 8];
        assert_eq!(
            result_sizes(&sizes, &statuses, &[4, 5], Direction::Encode, 5),
            Ok(vec![4, 5])
        );
        assert!(result_sizes(&sizes, &statuses, &[4, 5], Direction::Encode, 4).is_err());
        assert!(result_sizes(&sizes, &statuses, &[4, 6], Direction::Decode, 100).is_err());
        assert!(
            result_sizes(
                &sizes,
                &[0, 0, 0, 0, 1, 0, 0, 0],
                &[4, 5],
                Direction::Decode,
                100
            )
            .is_err()
        );
        assert!(result_sizes(&sizes, &statuses[..4], &[4, 5], Direction::Decode, 100).is_err());
        assert!(result_sizes(&[0; 16], &statuses, &[4, 5], Direction::Encode, 100).is_err());
    }
}
