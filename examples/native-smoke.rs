use gpu_coprocessing::{
    Device, Error, HostAccess, HostMemory, Limits, Memory, Placement, Region, Result,
};

const fn limits() -> Limits {
    Limits {
        memory: Memory {
            host: 64 * 1024 * 1024,
            device: 64 * 1024 * 1024,
        },
        pending: 16,
    }
}

#[cfg(feature = "cuda")]
fn cuda_native_memory_and_import() -> Result<()> {
    use gpu_coprocessing::cuda::Cuda;
    let device = Device::open(limits(), || Cuda::open(0))?;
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
    drop(buffer);
    device.shutdown()
}

#[cfg(feature = "vulkan")]
fn vulkan_native_memory_and_import(prefer_integrated: bool) -> Result<()> {
    use ash::vk;
    use gpu_coprocessing::vulkan::{Vulkan, adapters};
    let adapter = adapters()?
        .into_iter()
        .find(|a| a.compute && a.integrated == prefer_integrated)
        .ok_or(Error::Unsupported)?;
    let device = Device::open(limits(), move || Vulkan::open(adapter.ordinal))?;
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
            gpu.record(|native, command| {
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
                gpu.record(|native, command| {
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

fn main() -> Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("cuda") => cuda_native_memory_and_import(),
        Some("vulkan") => vulkan_native_memory_and_import(true),
        Some("vulkan-discrete") => vulkan_native_memory_and_import(false),
        _ => Err(Error::Unsupported),
    }
}
