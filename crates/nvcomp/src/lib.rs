//! Optional nvCOMP Zstd adapter using the generic GPU resource runtime.
//!
//! The application chooses frame sizes, batching and its wire format. No
//! storage, transport or network trust policy is implemented here.
mod compact;
mod dispatch;
mod ffi;
mod geometry;

use ffi::{Api, COMPRESS, DECOMPRESS};
use geometry::{Descriptors, Geometry};
use gpu_coprocessing::{
    Backend, Buffer, Device, Error, HostAccess, HostBatch, Placement, Region, Result, Transfer,
    TransferDirection,
    cuda::{Allocation, Cuda},
};
use std::{marker::PhantomData, ops::Range, path::Path};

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

/// Layout of returned compressed frames in an encoding arena.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EncodingOutput {
    /// Download exact frame ranges directly from bounded codec slots.
    #[default]
    Scatter,
    /// Use a device prefix scan and parallel copy, then download a single
    /// compact extent into the consumed input arena. This is most useful
    /// for thousands of small frames.
    Compact,
    /// Compact directly into the pinned host mirror of the consumed input.
    /// Eliminates the second DMA and fence, but uses GPU stores over `PCIe`.
    /// Requires CUDA mapped-host-memory support.
    Mapped,
}

impl EncodingOutput {
    const fn compacts(self) -> bool {
        !matches!(self, Self::Scatter)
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
    /// allocations, including any enlargement for compaction. No codec
    /// allocation is hidden from the runtime.
    ///
    /// # Errors
    /// Returns geometry, native workspace, admission or memory errors.
    pub async fn batch(
        &self,
        device: &Device<Cuda>,
        frames: usize,
        frame_bytes: usize,
        workload: Workload,
        output: EncodingOutput,
    ) -> Result<Batch> {
        if output.compacts() && !workload.encodes() {
            return Err(Error::Unsupported);
        }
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
        let compact = output.compacts();
        let [plain, encoded, metadata, scratch] = arena_sizes(geometry, compact)?;
        let encoded_placement = if compact && !workload.decodes() {
            Placement::Device
        } else {
            Placement::HostDevice
        };
        let host = plain
            .checked_add(metadata)
            .and_then(|n| {
                n.checked_add(if encoded_placement == Placement::Device {
                    0
                } else {
                    encoded
                })
            })
            .ok_or(Error::Range)?;
        let limit = device.limits().memory;
        if host > limit.host || scratch > limit.device {
            return Err(Error::Budget);
        }

        let plain = device.allocate(plain, Placement::HostDevice)?.await?;
        if output == EncodingOutput::Mapped {
            // SAFETY: this submission only queries the leased host address.
            unsafe {
                device.submit(std::slice::from_ref(&plain), |cuda, buffers| {
                    let [plain] = buffers else {
                        return Err(Error::Range);
                    };
                    cuda.mapped_host_address(plain).map(|_| ())
                })
            }?
            .await?;
        }
        Ok(Batch {
            device: device.clone(),
            api,
            geometry,
            plain,
            encoded: device.allocate(encoded, encoded_placement)?.await?,
            metadata: device.allocate(metadata, Placement::HostDevice)?.await?,
            scratch: device.allocate(scratch, Placement::Device)?.await?,
            output,
        })
    }
}

fn arena_sizes(geometry: Geometry, compact: bool) -> Result<[usize; 4]> {
    let [mut plain, encoded, metadata, mut scratch] = geometry.arena_sizes()?;
    if compact {
        plain = plain.max(encoded);
        scratch = scratch.max(compact::workspace(geometry.frames)?);
    }
    Ok([plain, encoded, metadata, scratch])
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
    output: EncodingOutput,
}

#[derive(Clone, Copy)]
struct Frame {
    plain: usize,
    encoded: usize,
}

struct Plan {
    frames: Vec<Frame>,
    plain: Vec<Range<usize>>,
    encoded: Vec<Range<usize>>,
}

fn packed_ranges(
    lengths: impl IntoIterator<Item = usize>,
    alignment: usize,
) -> Result<Vec<Range<usize>>> {
    let mut end = 0_usize;
    lengths
        .into_iter()
        .map(|len| {
            let start = end
                .checked_next_multiple_of(alignment)
                .ok_or(Error::Range)?;
            end = start.checked_add(len).ok_or(Error::Range)?;
            Ok(start..end)
        })
        .collect()
}

impl Plan {
    fn new(frames: Vec<Frame>, geometry: Geometry, direction: Direction) -> Result<Self> {
        let plain = packed_ranges(frames.iter().map(|f| f.plain), geometry.plain_alignment)?;
        let encoded = if direction.decode() {
            packed_ranges(frames.iter().map(|f| f.encoded), geometry.encoded_alignment)?
        } else {
            // Output lengths are unknown at encode time; reserve bounded slots.
            packed_ranges(
                frames.iter().map(|_| geometry.encoded_bound),
                geometry.encoded_alignment,
            )?
        };
        Ok(Self {
            frames,
            plain,
            encoded,
        })
    }

    fn input(&self, direction: Direction) -> &[Range<usize>] {
        if direction.decode() {
            &self.encoded
        } else {
            &self.plain
        }
    }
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

    /// Prepare packed pinned input for known-valid, independent Zstd frames.
    /// Each pair is (encoded bytes, exact decoded bytes). The caller can
    /// read compressed files directly into the returned frame slices.
    ///
    /// # Safety
    /// Every frame supplied to the lease before finish must be known valid,
    /// dictionary-free, supported by nvCOMP 5.3 and have the specified
    /// decoded length. Do not prepare arbitrary network input or infer
    /// validity from the outer frame header or decoded content hash.
    ///
    /// # Errors
    /// Returns geometry, allocation or mapping errors.
    pub async unsafe fn prepare_decompress_trusted(
        &mut self,
        lengths: &[(usize, usize)],
    ) -> Result<Input<'_>> {
        self.check_count(lengths.len())?;
        let frames = lengths
            .iter()
            .map(|&(encoded, plain)| Frame { plain, encoded })
            .collect();
        self.prepare(Direction::Decode, frames).await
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
        // SAFETY: the caller supplies the same trusted-input contract.
        unsafe { self.prepare_decompress_trusted(lengths) }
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
        let plan = Plan::new(frames, geometry, direction)?;
        let buffer = if direction.decode() {
            &self.encoded
        } else {
            &self.plain
        };
        let end = plan.input(direction).last().ok_or(Error::Range)?.end;
        let mapping = self
            .device
            .map(&[Region::new(buffer, 0, end)?], HostAccess::Overwrite)?
            .await?;
        Ok(Input {
            arena: self,
            mapping,
            direction,
            plan,
        })
    }

    async fn execute(
        &mut self,
        direction: Direction,
        plan: Plan,
        input: HostBatch<Cuda>,
    ) -> Result<Output<'_>> {
        let geometry = self.geometry;
        let expected = plan
            .frames
            .iter()
            .map(|frame| frame.plain)
            .collect::<Vec<_>>();
        let count = plan.frames.len();
        let api = self.api;
        let descriptors = Descriptors::new(count)?;
        let buffers = [
            self.plain.clone(),
            self.encoded.clone(),
            self.metadata.clone(),
            self.scratch.clone(),
        ];
        let output = if direction.decode() {
            EncodingOutput::Scatter
        } else {
            self.output
        };
        let mapped = output == EncodingOutput::Mapped;
        let size_offset = if direction.decode() {
            descriptors.actual
        } else {
            descriptors.encoded_sizes
        };
        // For decode the exact output lengths are known already. Include
        // their ranges in the same DMA batch as size and status readback.
        let output_ranges = if direction.decode() {
            plan.plain.clone()
        } else {
            plan.encoded.clone()
        };
        let mut readback = if direction.decode() {
            vec![Region::new(
                &self.plain,
                0,
                output_ranges.last().ok_or(Error::Range)?.end,
            )?]
        } else if mapped {
            let extent = count
                .checked_mul(geometry.encoded_stride)
                .ok_or(Error::Range)?;
            vec![Region::new(&self.plain, 0, extent)?]
        } else {
            Vec::new()
        };
        let metadata_index = readback.len();
        readback.push(Region::new(
            &self.metadata,
            size_offset,
            descriptors.bytes - size_offset,
        )?);
        // SAFETY: all arena allocations are distinct and exclusively scheduled.
        // All lengths/strides were validated, the vendor library is retained
        // for the process lifetime, and the trusted decode contract is explicit.
        let ((), mapping) = unsafe {
            self.device.submit_mapped_readback(
                input,
                &buffers,
                &readback,
                if mapped {
                    HostAccess::ReadHost
                } else {
                    HostAccess::Read
                },
                move |cuda, buffers| {
                    submit(
                        cuda,
                        buffers,
                        api,
                        geometry,
                        descriptors,
                        (direction, output),
                        &plan,
                    )
                },
            )
        }?
        .await?;
        let meta = mapping.bytes(metadata_index)?;
        let sizes = result_sizes(
            meta.get(..descriptors.words()).ok_or(Error::Range)?,
            meta.get(descriptors.statuses - size_offset..)
                .ok_or(Error::Range)?,
            &expected,
            direction,
            geometry.encoded_bound,
        )?;
        let (mapping, packed) = if direction.decode() {
            (mapping, Some(output_ranges))
        } else {
            self.finish_encoding(output, mapping, output_ranges, sizes)
                .await?
        };
        Ok(Output {
            mapping,
            count,
            packed,
            arena: PhantomData,
        })
    }

    async fn finish_encoding(
        &self,
        output: EncodingOutput,
        mapping: HostBatch<Cuda>,
        output_ranges: Vec<Range<usize>>,
        sizes: Vec<usize>,
    ) -> Result<(HostBatch<Cuda>, Option<Vec<Range<usize>>>)> {
        if output == EncodingOutput::Mapped {
            return Ok((mapping, Some(packed_ranges(sizes, compact::ALIGNMENT)?)));
        }
        // The DMA paths need a second transfer after lengths are known.
        // Any compaction has already completed on the same native stream.
        drop(mapping.release()?);
        if output == EncodingOutput::Compact {
            let ranges = packed_ranges(sizes, compact::ALIGNMENT)?;
            let end = ranges.last().ok_or(Error::Range)?.end;
            let mapping = self
                .device
                .map(&[Region::new(&self.plain, 0, end)?], HostAccess::Read)?
                .await?;
            Ok((mapping, Some(ranges)))
        } else {
            let regions = output_ranges
                .iter()
                .zip(sizes)
                .map(|(range, len)| Region::new(&self.encoded, range.start, len))
                .collect::<Result<Vec<_>>>()?;
            Ok((self.device.map(&regions, HostAccess::Read)?.await?, None))
        }
    }
}

/// Exclusive host input lease, borrowing a reusable arena.
///
/// Callers may fill these regions off the GPU submission lane. The safe
/// constructor produces compression inputs only; trusted decode requires
/// the explicitly unsafe preparation or convenience API.
pub struct Input<'a> {
    arena: &'a mut Batch,
    mapping: HostBatch<Cuda>,
    direction: Direction,
    plan: Plan,
}

impl<'a> Input<'a> {
    /// Number of exact input regions.
    #[must_use = "Use the input count to iterate over frames"]
    pub const fn len(&self) -> usize {
        self.plan.frames.len()
    }

    /// Whether this input lease is empty.
    #[must_use = "Use the empty-input check"]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Borrow an exact pinned input slice. Replace all bytes before finish.
    ///
    /// # Errors
    /// Returns Range for an invalid frame index.
    pub fn frame_mut(&mut self, index: usize) -> Result<&mut [u8]> {
        let range = self
            .plan
            .input(self.direction)
            .get(index)
            .ok_or(Error::Range)?
            .clone();
        self.mapping
            .bytes_mut(0)?
            .get_mut(range)
            .ok_or(Error::Range)
    }

    /// Submit input upload, codec and known-size readback together.
    ///
    /// # Errors
    /// Returns native, admission, status or readback errors.
    pub async fn finish(mut self) -> Result<Output<'a>> {
        // Alignment gaps are part of the transfer but not exposed as frames.
        // Initialize them explicitly before upload.
        let bytes = self.mapping.bytes_mut(0)?;
        let mut end = 0;
        for range in self.plan.input(self.direction) {
            bytes.get_mut(end..range.start).ok_or(Error::Range)?.fill(0);
            end = range.end;
        }
        self.arena
            .execute(self.direction, self.plan, self.mapping)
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
    packed: Option<Vec<Range<usize>>>,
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
        if let Some(ranges) = &self.packed {
            let range = ranges.get(index).ok_or(Error::Range)?.clone();
            self.mapping.bytes(0)?.get(range).ok_or(Error::Range)
        } else {
            self.mapping.bytes(index)
        }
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
    layout_plan: &Plan,
    plain: &Allocation,
    encoded: &Allocation,
) -> Result<()> {
    bytes.fill(0);
    bytes
        .get_mut(layout.statuses..layout.bytes)
        .ok_or(Error::Range)?
        .fill(0xff);
    for (index, frame) in layout_plan.frames.iter().enumerate() {
        let at = index * 8;
        Descriptors::write_word(bytes, at, address(plain, layout_plan.plain[index].start)?)?;
        Descriptors::write_word(
            bytes,
            layout.encoded_ptrs + at,
            address(encoded, layout_plan.encoded[index].start)?,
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

// A reusable arena's maximum need not be the maximum of this particular
// submission. Query the actual geometry's requirements on the native lane;
// only use it when the preallocated arena still covers all vendor bounds.
fn compression_extent(api: &Api, geometry: Geometry, frames: &[Frame]) -> Result<(usize, usize)> {
    let (maximum, total) = frames
        .iter()
        .try_fold((0_usize, 0_usize), |(max, total), frame| {
            Ok::<_, Error>((
                max.max(frame.plain),
                total.checked_add(frame.plain).ok_or(Error::Range)?,
            ))
        })?;
    if maximum == 0 || maximum > geometry.frame_bytes || frames.len() > geometry.frames {
        return Err(Error::Range);
    }
    let original = (geometry.frame_bytes, geometry.encode_scratch);
    if maximum == geometry.frame_bytes {
        return Ok(original);
    }
    let (mut bound, mut scratch) = (0, 0);
    // SAFETY: scalar outputs match the pinned vendor ABI; the active CUDA
    // context is the same context used to query the arena geometry.
    unsafe {
        ffi::check(
            (api.bound)(maximum, COMPRESS, &raw mut bound),
            "actual encode bound",
        )?;
        ffi::check(
            (api.compress_temp)(frames.len(), maximum, COMPRESS, &raw mut scratch, total),
            "actual encode workspace",
        )?;
    }
    if bound == 0 || bound > geometry.encoded_bound || scratch > geometry.encode_scratch {
        return Ok(original);
    }
    Ok((maximum, scratch))
}

fn submit(
    cuda: &mut Cuda,
    buffers: &[&Allocation],
    api: &Api,
    geometry: Geometry,
    layout: Descriptors,
    operation: (Direction, EncodingOutput),
    layout_plan: &Plan,
) -> Result<()> {
    let (direction, output) = operation;
    let [plain, encoded, metadata, scratch] = buffers else {
        return Err(Error::Range);
    };
    if layout.bytes > metadata.len() || layout.count != layout_plan.frames.len() {
        return Err(Error::Range);
    }
    // SAFETY: the native callback exclusively owns metadata, all previous
    // accesses to it have finished, and its initialized pinned host mirror
    // is at least layout.bytes long. We do not access it after upload.
    let bytes = unsafe {
        let host = cuda.host_pointer(metadata)?;
        std::slice::from_raw_parts_mut(host.as_ptr(), layout.bytes)
    };
    fill_descriptors(bytes, layout, layout_plan, plain, encoded)?;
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
    let (maximum, encode_scratch) = if direction.decode() {
        (geometry.frame_bytes, geometry.encode_scratch)
    } else {
        compression_extent(api, geometry, &layout_plan.frames)?
    };
    // SAFETY: nvCOMP's versioned options and device pointer arrays match the
    // checked layout, each frame fits the queried maximum and alignment,
    // scratch is at least the queried amount, and the selected stream is live.
    // The unsafe public decode contract supplies valid supported input.
    let status = unsafe {
        match direction {
            Direction::Encode => (api.compress)(
                plain_ptrs,
                plain_sizes,
                maximum,
                layout.count,
                temp,
                encode_scratch,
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
    ffi::check(status, "submit")?;
    if output.compacts() {
        let destination = if output == EncodingOutput::Mapped {
            cuda.mapped_host_address(plain)?
        } else {
            plain.address()
        };
        // SAFETY: all buffers belong to the same reserved arena. The vendor
        // encode and compaction kernels run on the selected stream. Neither
        // the consumed plain input nor codec scratch is needed after encoding.
        unsafe {
            compact::submit(
                cuda,
                encoded,
                (plain, destination),
                metadata,
                scratch,
                geometry,
                layout,
            )
        }?;
        if output == EncodingOutput::Mapped {
            // SAFETY: only the metadata mirror requires DMA. The compaction
            // kernel writes the pinned plain mirror directly; both transfers
            // retire under the same ordered stream fence.
            unsafe {
                cuda.transfer(
                    &[Transfer {
                        allocation: metadata,
                        offset: layout.encoded_sizes,
                        len: layout.bytes - layout.encoded_sizes,
                    }],
                    TransferDirection::Download,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_arena_reuses_consumed_input_and_checks_bounds() -> Result<()> {
        let geometry = Geometry {
            frames: 3,
            frame_bytes: 64,
            workload: Workload::Both,
            encoded_bound: 79,
            plain_alignment: 16,
            encoded_alignment: 16,
            plain_stride: 64,
            encoded_stride: 80,
            encode_scratch: 1,
            decode_scratch: 1,
        };
        assert_eq!(arena_sizes(geometry, false)?, [192, 240, 132, 1]);
        assert_eq!(arena_sizes(geometry, true)?, [240, 240, 132, 32]);
        let larger_input = Geometry {
            plain_stride: 128,
            ..geometry
        };
        assert_eq!(arena_sizes(larger_input, true)?, [384, 240, 132, 32]);
        let overflowing = Geometry {
            frames: usize::MAX,
            ..geometry
        };
        assert_eq!(arena_sizes(overflowing, true), Err(Error::Range));
        Ok(())
    }

    #[test]
    fn packed_ranges_preserve_alignment_and_reject_overflow() -> Result<()> {
        assert_eq!(
            packed_ranges([1, 16, 17, 7], 16)?,
            vec![0..1, 16..32, 32..49, 64..71]
        );
        assert_eq!(packed_ranges([usize::MAX, 1], 16), Err(Error::Range));
        Ok(())
    }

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
