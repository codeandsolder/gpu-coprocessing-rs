# gpu-coprocessing-rs

A thin Rust resource and execution layer for GPU coprocessing, not a shader
language, compression library, rendering API or numerical framework.

## Design

- A backend factory opens a selected native device on its dedicated thread.
  The native state need not be Send. Cloned devices share one ordered lane.
- A buffer lease owns an allocation; queued work retains its leases until
  completion even if the caller drops the completion future.
- Separate host/device allocation budgets include idle pooled allocations.
  Matching allocations are cleared and reused; idle allocations are evicted
  to make room. Queue admission is bounded and returns Busy.
- HostDevice placement provides host IO access and a GPU-accessible allocation;
  Device placement avoids persistent staging. The backend chooses shared memory
  or a pinned/mapped mirror plus asynchronous DMA.
- Host batches expose disjoint byte ranges of one or more allocations to
  callers off the device thread. Disk/network IO can fill pinned or shared
  storage directly. Other allocations can execute while a batch is mapped.
  Releasing a write mapping submits exact ranges as one transfer batch.
- HostMemory transfers an initialized aligned allocation into the runtime;
  native host import is capability-dependent. Imported allocations are released
  rather than cached. The crate does not import arbitrary borrowed pointers.
- Native submit is deliberately unsafe: it exposes scoped backend/allocations
  to native libraries or GPU kernels, with ordering and lifetime obligations.
  The runtime waits for completion before releasing leases even on a native
  operation error. Independent GPU work can remain resident across submissions.
- Completion is a Future and has a sleeping wait() for synchronous callers.
  Dropping a completion detaches observation, not execution.
- Explicit shutdown rejects live leases and joins the native thread. Normal
  last-handle drop also joins when called outside the owning lane.

## Example

```rust,no_run
use gpu_coprocessing::{Device, Limits, Memory, Placement, cuda::Cuda};

fn main() -> gpu_coprocessing::Result<()> {
    let gpu = Device::open(
        Limits {
            memory: Memory { host: 64 << 20, device: 256 << 20 },
            pending: 64,
        },
        || Cuda::open(0),
    )?;
    let buffer = gpu.allocate(1 << 20, Placement::HostDevice)?.wait()?;
    gpu.write(&buffer, |bytes| {
        bytes.fill(42);
        Ok(())
    })?.wait()?;
    // Submit native work using gpu.submit(...) with the leased allocation's
    // CUdeviceptr and the owning CUstream.
    let verified = gpu.read(&buffer, |bytes| Ok(bytes.iter().all(|&b| b == 42)))?.wait()?;
    if !verified {
        return Err(gpu_coprocessing::Error::Driver("readback mismatch".into()));
    }
    drop(buffer);
    gpu.shutdown()
}
```

All operations that touch the driver run on the native lane. Host callbacks
must not synchronously reenter that lane. No driver is necessary for generic
conformance tests. Enable backend features independently:

```sh
cargo test --locked --all-features
# Compile through the managed toolchain, export the native smoke executable,
# then run it outside the build sandbox on appropriate hardware.
cargo build --locked --features hardware --example native-smoke -Z unstable-options --artifact-dir .scratch/bin
.scratch/bin/native-smoke cuda
.scratch/bin/native-smoke vulkan
.scratch/bin/native-smoke vulkan-discrete
```

## Current backend coverage

- CUDA: dynamically load Linux CUDA driver ABI; primary context, private
  nonblocking stream and blocking event. Discrete allocations use pinned
  mirrors and exact asynchronous DMA, using the versioned CUDA batch-copy
  API when available with unified addressing; integrated devices with host
  mapping use shared memory. Caller-owned registration is queried as a
  capability.
- Vulkan: dynamically load Vulkan 1.1; compute queue, reusable command and
  fence, coherent mapped memory on integrated hardware, explicit transfer
  staging on discrete hardware, optional external host-memory import.
  Exact ranges of the same host/device pair are grouped into a single
  multi-region copy, with one recorded command batch.
- Reference backend in tests demonstrates the public backend contract without
  requiring hardware.

The current execution implementation has one ordered lane and one completion
per operation. Host IO leases and exact-range transfers are batched, but it
is not yet a multi-stream scheduler. The sccache consumer
will need measured multi-frame batching/overlap, and codec workspaces must be
charged to a budget rather than allocated outside the runtime. No domain
kernel or vendor codec is bundled. ARM64 Linux is an intended target; backend
capabilities, import alignment and driver availability are queried, not
assumed from CPU architecture. Hardware testing on ARM is still required.

See [architecture](docs/architecture.md).
