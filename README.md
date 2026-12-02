# gpu-coprocessing-rs

A thin Rust resource and execution layer for GPU coprocessing, not a shader
language, compression library, rendering API or numerical framework.

## Design

- A backend factory opens a selected native device on its dedicated thread.
  The native state need not be Send. Cloned devices share one submission
  owner, bounded memory pool and independently fenced execution slots.
  Disjoint allocation sets can overlap. Conflicting sets preserve submission
  order; allocation, trim, statistics and shutdown are ordered barriers.
- A buffer lease owns an allocation; a queued or in-flight access set
  prevents reclamation until its fence completes, even if all caller
  handles and the completion future have been dropped.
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
  Fixed per-slot fence waiters sleep without blocking submission; already
  completed work retires immediately. Dropping a completion detaches
  observation, not execution.
- Explicit shutdown rejects live leases and joins the native thread. Normal
  last-handle drop also joins when called outside the owning lane.
  If a failing driver cannot confirm quiescence, the runtime closes and
  retains its bounded native resources rather than freeing possibly
  DMA-accessed memory. A shutdown error in this case requires process
  restart before reopening the device.

## Example

```rust,no_run
use gpu_coprocessing::{Device, Limits, Memory, Placement, cuda::Cuda};

fn main() -> gpu_coprocessing::Result<()> {
    let gpu = Device::open(
        Limits {
            memory: Memory { host: 64 << 20, device: 256 << 20 },
            pending: 64,
            streams: 3,
        },
        |_| Cuda::open(0),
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

Driver state changes and submissions run on the native lane; fixed waiter
threads only wait on reserved fences. Host callbacks must not synchronously
reenter the submission lane. No driver is necessary for generic
conformance tests. Enable backend features independently:

```sh
cargo test --locked --all-features
# Compile through the managed toolchain, export the native smoke executable,
# then run it outside the build sandbox on appropriate hardware.
cargo build --locked --release --features hardware --example native-smoke -Z unstable-options --artifact-dir .scratch/bin
.scratch/bin/native-smoke cuda 3
.scratch/bin/native-smoke vulkan 3
.scratch/bin/native-smoke vulkan-discrete 3
# Compare against one asynchronous slot.
.scratch/bin/native-smoke cuda 1
```

## Current backend coverage

- CUDA: dynamically load Linux CUDA driver ABI; one primary context, private
  nonblocking streams and event-checked completion (host callbacks,
  blocking events or bounded sleeping event queries). Discrete allocations use pinned
  mirrors and exact asynchronous DMA, using the versioned CUDA batch-copy
  API when available with unified addressing; integrated devices with host
  mapping use shared memory. Caller-owned registration is queried as a
  capability.
- Vulkan: dynamically load Vulkan 1.2 with timeline semaphores. Choose the
  compute family with the largest queue count and request up to the configured
  slot count plus the control queue. Every slot has a reusable command pool,
  command buffer, fence and timeline. Allocation dependencies establish
  cross-queue memory visibility. Coherent mapped memory on integrated GPUs,
  explicit staging on discrete GPUs, optional external host-memory import.
  Exact ranges of a host/device pair are grouped into one multi-region copy.
  Native callbacks call `gpu.record(buffers, ...)` with the complete leased
  access set.
- Reference backend in tests demonstrates the public backend contract without
  requiring hardware.

The scheduler overlaps independent upload, compute and readback
operations. Access sets are conservative at allocation granularity.
`Device::submit_mapped_readback` consumes a host input lease, submits
exact input DMA, native work and exact readback in one runtime command.
CUDA chains all stages on the selected stream; Vulkan records all stages in
one command buffer with device barriers and a final fence. Dependent separate commands still
wait for host-observed fences. `Limits.streams` controls asynchronous
slots (one additional control slot); peak in-flight and native queue
count are exposed in statistics/capabilities.

The optional [nvCOMP Zstd adapter](crates/nvcomp/README.md) is a separate
workspace crate, with pooled encode/decode-specific arenas and
device-charged scratch. The adapter retains standard independent frames
and leaves framing, trust policy and admission to its consumers.
Trusted decoding is unsafe for arbitrary compressed input. No vendor
binary or GPU SDK is required to build. ARM64 Linux compile checks are
part of CI; native ARM hardware testing remains necessary.

See [execution-slot measurements](docs/experiments/20261202-execution-slots.md)
and [real CAS codec measurements](docs/experiments/20261202-nvcomp/README.md).

See [architecture](docs/architecture.md).
