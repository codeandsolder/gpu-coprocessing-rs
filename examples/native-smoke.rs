use gpu_coprocessing::{
    Device, Error, HostAccess, HostMemory, Limits, Memory, Placement, Region, Result,
};

const fn limits(streams: usize) -> Limits {
    Limits {
        memory: Memory {
            host: 64 * 1024 * 1024,
            device: 64 * 1024 * 1024,
        },
        pending: 16,
        streams,
    }
}

#[cfg(feature = "cuda")]
fn cuda_native_memory_and_import(streams: usize) -> Result<()> {
    use gpu_coprocessing::cuda::Cuda;
    let device = Device::open(limits(streams), |_| Cuda::open(0))?;
    let buffer = device
        .allocate(1024 * 1024, Placement::HostDevice)?
        .wait()?;
    device
        .write(&buffer, |b| {
            b.fill(17);
            Ok(())
        })?
        .wait()?;
    check_fill(&device, &buffer, 17)?;
    // SAFETY: single leased allocation and the owning CUDA stream.
    unsafe {
        device.submit(std::slice::from_ref(&buffer), |cuda, buffers| {
            let allocation = buffers.first().ok_or(Error::Range)?;
            let lib = libloading::Library::new("libcuda.so.1")
                .map_err(|e| Error::Driver(e.to_string()))?;
            let fill: libloading::Symbol<
                unsafe extern "C" fn(u64, u8, usize, *mut std::ffi::c_void) -> i32,
            > = lib
                .get(b"cuMemsetD8Async\0")
                .map_err(|e| Error::Driver(e.to_string()))?;
            let status = fill(allocation.address(), 42, allocation.len(), cuda.stream());
            if status != 0 {
                return Err(Error::Driver(format!("CUDA fill {status}")));
            }
            Ok(())
        })
    }?
    .wait()?;
    check_fill(&device, &buffer, 42)?;
    check_ranges(&device, &buffer)?;
    let mut host = HostMemory::new(1024 * 1024, 65536)?;
    host.bytes_mut().fill(91);
    let imported = device.import(host)?.wait()?;
    check_fill(&device, &imported, 91)?;
    drop(imported);
    check_fused(&device, cuda_copy)?;
    check_pipeline(&device, cuda_copy)?;
    drop(buffer);
    device.shutdown()
}

#[cfg(feature = "vulkan")]
fn vulkan_native_memory_and_import(prefer_integrated: bool, streams: usize) -> Result<()> {
    use ash::vk;
    use gpu_coprocessing::vulkan::{Vulkan, adapters};
    let adapter = adapters()?
        .into_iter()
        .find(|a| a.compute && a.integrated == prefer_integrated)
        .ok_or(Error::Unsupported)?;
    let device = Device::open(limits(streams), move |streams| {
        Vulkan::open(adapter.ordinal, streams)
    })?;
    let buffer = device
        .allocate(1024 * 1024 + 3, Placement::HostDevice)?
        .wait()?;
    device
        .write(&buffer, |b| {
            b.fill(17);
            Ok(())
        })?
        .wait()?;
    check_fill(&device, &buffer, 17)?;
    // SAFETY: fill uses a live leased buffer; whole-size fill uses padded size.
    unsafe {
        device.submit(std::slice::from_ref(&buffer), |gpu, buffers| {
            let allocation = buffers.first().ok_or(Error::Range)?;
            gpu.record(buffers, |native, command| {
                native.cmd_fill_buffer(
                    command,
                    allocation.buffer(),
                    0,
                    vk::WHOLE_SIZE,
                    0x2a2a_2a2a,
                );
                Ok(())
            })
        })
    }?
    .wait()?;
    check_fill(&device, &buffer, 42)?;
    check_ranges(&device, &buffer)?;
    if let Some(alignment) = device.capabilities()?.wait()?.import_alignment {
        let mut host = HostMemory::new(1024 * 1024, alignment.max(65536))?;
        host.bytes_mut().fill(91);
        let imported = device.import(host)?.wait()?;
        check_fill(&device, &imported, 91)?;
        // SAFETY: GPU command writes directly to the imported allocation.
        unsafe {
            device.submit(std::slice::from_ref(&imported), |gpu, buffers| {
                let allocation = buffers.first().ok_or(Error::Range)?;
                gpu.record(buffers, |native, command| {
                    native.cmd_fill_buffer(
                        command,
                        allocation.buffer(),
                        0,
                        vk::WHOLE_SIZE,
                        0x6767_6767,
                    );
                    Ok(())
                })
            })
        }?
        .wait()?;
        check_fill(&device, &imported, 0x67)?;
    }
    check_fused(&device, vulkan_copy)?;
    check_vulkan_chain(&device)?;
    check_pipeline(&device, vulkan_copy)?;
    drop(buffer);
    device.shutdown()
}

fn check_fill<B: gpu_coprocessing::Backend>(
    device: &Device<B>,
    buffer: &gpu_coprocessing::Buffer<B>,
    value: u8,
) -> Result<()> {
    if device
        .read(buffer, move |bytes| Ok(bytes.iter().all(|&b| b == value)))?
        .wait()?
    {
        Ok(())
    } else {
        Err(Error::Driver(format!("readback mismatch for byte {value}")))
    }
}

fn check_ranges<B: gpu_coprocessing::Backend>(
    device: &Device<B>,
    buffer: &gpu_coprocessing::Buffer<B>,
) -> Result<()> {
    let second = device.allocate(4096, Placement::HostDevice)?.wait()?;
    let regions = [
        Region::new(buffer, 3, 65)?,
        Region::new(&second, 9, 127)?,
        Region::new(buffer, 4099, 53)?,
    ];
    let mut batch = device.map(&regions, HostAccess::Overwrite)?.wait()?;
    for (index, value) in [31, 32, 33].into_iter().enumerate() {
        batch.bytes_mut(index)?.fill(value);
    }
    batch.release()?.wait()?;
    let readback = device.map(&regions, HostAccess::Read)?.wait()?;
    for (index, value) in [31, 32, 33].into_iter().enumerate() {
        if !readback.bytes(index)?.iter().all(|&b| b == value) {
            return Err(Error::Driver("exact range mismatch".into()));
        }
    }
    readback.release()?.wait()?;
    let readback = device
        .map(
            &[Region::new(buffer, 0, 70)?, Region::new(&second, 0, 140)?],
            HostAccess::Read,
        )?
        .wait()?;
    if !readback
        .bytes(0)?
        .iter()
        .enumerate()
        .all(|(i, &b)| b == if (3..68).contains(&i) { 31 } else { 42 })
        || !readback
            .bytes(1)?
            .iter()
            .enumerate()
            .all(|(i, &b)| b == if (9..136).contains(&i) { 32 } else { 0 })
    {
        return Err(Error::Driver(
            "partial transfer overwrote adjacent bytes".into(),
        ));
    }
    readback.release()?.wait()
}

type NativeCopy<B> =
    unsafe fn(&mut B, &[&<B as gpu_coprocessing::Backend>::Allocation]) -> Result<()>;

unsafe fn cuda_copy(
    cuda: &mut gpu_coprocessing::cuda::Cuda,
    buffers: &[&gpu_coprocessing::cuda::Allocation],
) -> Result<()> {
    let [source, target] = buffers else {
        return Err(Error::Range);
    };
    if source.len() != target.len() {
        return Err(Error::Range);
    }
    // SAFETY: the two buffers are distinct, live and reserved by the
    // scheduler through completion. The native driver is retained by Cuda.
    unsafe {
        let lib = libloading::Library::new("libcuda.so.1")
            .map_err(|error| Error::Driver(error.to_string()))?;
        let copy: libloading::Symbol<
            unsafe extern "C" fn(u64, u64, usize, *mut std::ffi::c_void) -> i32,
        > = lib
            .get(b"cuMemcpyDtoDAsync_v2\0")
            .map_err(|error| Error::Driver(error.to_string()))?;
        let status = copy(
            target.address(),
            source.address(),
            source.len(),
            cuda.stream(),
        );
        if status != 0 {
            return Err(Error::Driver(format!("CUDA copy {status}")));
        }
    }
    Ok(())
}

unsafe fn vulkan_copy(
    gpu: &mut gpu_coprocessing::vulkan::Vulkan,
    buffers: &[&gpu_coprocessing::vulkan::Allocation],
) -> Result<()> {
    use ash::vk;
    let [source, target] = buffers else {
        return Err(Error::Range);
    };
    if source.len() != target.len() {
        return Err(Error::Range);
    }
    let size = u64::try_from(source.len()).map_err(|_| Error::Range)?;
    // SAFETY: complete leased access set; the distinct native allocations
    // have transfer usage and remain live until the recorded fence completes.
    unsafe {
        gpu.record(buffers, |device, command| {
            device.cmd_copy_buffer(
                command,
                source.buffer(),
                target.buffer(),
                &[vk::BufferCopy::default().size(size)],
            );
            Ok(())
        })
    }
}

fn check_vulkan_chain(device: &Device<gpu_coprocessing::vulkan::Vulkan>) -> Result<()> {
    let source = device.allocate(1 << 20, Placement::HostDevice)?.wait()?;
    let intermediate = device.allocate(1 << 20, Placement::Device)?.wait()?;
    let target = device.allocate(1 << 20, Placement::HostDevice)?.wait()?;
    let mut input = device
        .map(&[Region::whole(&source)], HostAccess::Overwrite)?
        .wait()?;
    input.bytes_mut(0)?.fill(119);
    // SAFETY: all three buffers are leased. The second record reads the
    // first record's device-only output; it requires a GPU-side dependency,
    // not a separate host-observed completion.
    let ((), readback) = unsafe {
        device.submit_mapped_readback(
            input,
            &[source, intermediate, target.clone()],
            &[Region::whole(&target)],
            HostAccess::Read,
            |gpu, buffers| {
                let [source, intermediate, target] = buffers else {
                    return Err(Error::Range);
                };
                vulkan_copy(gpu, &[*source, *intermediate])?;
                vulkan_copy(gpu, &[*intermediate, *target])
            },
        )
    }?
    .wait()?;
    if !readback.bytes(0)?.iter().all(|&b| b == 119) {
        return Err(Error::Driver("multi-record native chain mismatch".into()));
    }
    readback.release()?.wait()
}

fn check_fused<B: gpu_coprocessing::Backend>(
    device: &Device<B>,
    copy: NativeCopy<B>,
) -> Result<()> {
    let source = device.allocate(1 << 20, Placement::HostDevice)?.wait()?;
    let target = device.allocate(1 << 20, Placement::HostDevice)?.wait()?;
    let mut input = device
        .map(&[Region::whole(&source)], HostAccess::Overwrite)?
        .wait()?;
    input.bytes_mut(0)?.fill(87);
    // SAFETY: native copy accesses only the two explicitly leased buffers.
    let ((), readback) = unsafe {
        device.submit_mapped_readback(
            input,
            &[source, target.clone()],
            &[Region::new(&target, 7, 1003)?],
            HostAccess::Read,
            move |gpu, buffers| copy(gpu, buffers),
        )
    }?
    .wait()?;
    if !readback.bytes(0)?.iter().all(|&b| b == 87) {
        return Err(Error::Driver("fused native readback mismatch".into()));
    }
    readback.release()?.wait()
}

fn check_pipeline<B: gpu_coprocessing::Backend>(
    device: &Device<B>,
    copy: NativeCopy<B>,
) -> Result<()> {
    const BYTES: usize = 4 * 1024 * 1024;
    const JOBS: usize = 3;
    const ROUNDS: usize = 8;
    let pairs = (0..JOBS)
        .map(|_| {
            Ok((
                device.allocate(BYTES, Placement::HostDevice)?.wait()?,
                device.allocate(BYTES, Placement::HostDevice)?.wait()?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let caps = device.capabilities()?.wait()?;
    let start = std::time::Instant::now();
    for round in 0..ROUNDS {
        let mut writes = Vec::new();
        let mut copies = Vec::new();
        let mut reads = Vec::new();
        // Queue three upload->compute->readback chains without waiting
        // between submissions. Each byte must survive across native queues.
        for (index, (input, output)) in pairs.iter().enumerate() {
            let value = u8::try_from(round * JOBS + index + 1).map_err(|_| Error::Range)?;
            writes.push(device.write(input, move |bytes| {
                bytes.fill(value);
                Ok(())
            })?);
            // SAFETY: copy receives two distinct leased allocations.
            copies.push(unsafe {
                device.submit(&[input.clone(), output.clone()], move |gpu, buffers| {
                    copy(gpu, buffers)
                })
            }?);
            reads.push(device.read(output, move |bytes| Ok(bytes.iter().all(|&b| b == value)))?);
        }
        for write in writes {
            write.wait()?;
        }
        for copied in copies {
            copied.wait()?;
        }
        for read in reads {
            if !read.wait()? {
                return Err(Error::Driver("pipelined copy mismatch".into()));
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let stats = device.statistics()?.wait()?;
    println!(
        "pipeline backend={} streams={} native_queues={} peak={} payload_mib={} seconds={elapsed:.6}",
        caps.backend,
        stats.streams,
        caps.native_queues,
        stats.peak_in_flight,
        (BYTES / (1024 * 1024)) * JOBS * ROUNDS
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let backend = args.next().ok_or(Error::Unsupported)?;
    let streams = args.next().map_or(Ok(3), |text| {
        text.parse::<usize>().map_err(|_| Error::Range)
    })?;
    match backend.as_str() {
        "cuda" => cuda_native_memory_and_import(streams),
        "vulkan" => vulkan_native_memory_and_import(true, streams),
        "vulkan-discrete" => vulkan_native_memory_and_import(false, streams),
        _ => Err(Error::Unsupported),
    }
}
