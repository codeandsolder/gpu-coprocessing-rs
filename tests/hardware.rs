#![cfg(any(feature = "cuda", feature = "vulkan"))]
use gpu_coprocessing::{Device, HostMemory, Limits, Memory, Placement, Result};

fn limits() -> Limits {
    Limits {
        memory: Memory {
            host: 64 * 1024 * 1024,
            device: 64 * 1024 * 1024,
        },
        pending: 16,
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn cuda_native_memory_and_import() -> Result<()> {
    use gpu_coprocessing::{Error, cuda::Cuda};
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
    assert_eq!(
        device
            .read(&buffer, |b| Ok(b.iter().all(|&x| x == 17)))?
            .wait(),
        Ok(true)
    );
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
    assert_eq!(
        device
            .read(&buffer, |b| Ok(b.iter().all(|&x| x == 42)))?
            .wait(),
        Ok(true)
    );
    let mut host = HostMemory::new(1024 * 1024, 65536)?;
    host.bytes_mut().fill(91);
    let imported = device.import(host)?.wait()?;
    assert_eq!(
        device
            .read(&imported, |b| Ok(b.iter().all(|&x| x == 91)))?
            .wait(),
        Ok(true)
    );
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a Vulkan compute device"]
fn vulkan_native_memory_and_import() -> Result<()> {
    use ash::vk;
    use gpu_coprocessing::{
        Error,
        vulkan::{Vulkan, adapters},
    };
    let adapter = adapters()?
        .into_iter()
        .find(|a| a.compute && a.integrated)
        .or_else(|| adapters().ok()?.into_iter().find(|a| a.compute))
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
    assert_eq!(
        device
            .read(&buffer, |b| Ok(b.iter().all(|&x| x == 17)))?
            .wait(),
        Ok(true)
    );
    // SAFETY: fill uses a live leased buffer; whole-size fill uses padded size.
    unsafe {
        device.submit(std::slice::from_ref(&buffer), |gpu, buffers| {
            let allocation = buffers.first().ok_or(Error::Range)?;
            gpu.record(|native, command| {
                native.cmd_fill_buffer(command, allocation.buffer(), 0, vk::WHOLE_SIZE, 0x2a2a2a2a);
                Ok(())
            })
        })
    }?
    .wait()?;
    assert_eq!(
        device
            .read(&buffer, |b| Ok(b.iter().all(|&x| x == 42)))?
            .wait(),
        Ok(true)
    );
    if let Some(alignment) = device.capabilities()?.wait()?.import_alignment {
        let mut host = HostMemory::new(1024 * 1024, alignment.max(65536))?;
        host.bytes_mut().fill(91);
        let imported = device.import(host)?.wait()?;
        assert_eq!(
            device
                .read(&imported, |b| Ok(b.iter().all(|&x| x == 91)))?
                .wait(),
            Ok(true)
        );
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
                        0x67676767,
                    );
                    Ok(())
                })
            })
        }?
        .wait()?;
        assert_eq!(
            device
                .read(&imported, |b| Ok(b.iter().all(|&x| x == 0x67)))?
                .wait(),
            Ok(true)
        );
    }
    Ok(())
}
