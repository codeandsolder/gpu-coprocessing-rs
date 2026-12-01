# Architecture and first consumer

Approved direction: common GPU resource/transfer/execution runtime; keep
algorithm semantics separate. The first intended consumer is sccache
native CAS compression and decompression (codeandsolder/sccache-deduplicated
#623); ZFS is deferred.

## Invariants

- Native handles are scoped to the owning device lane. All buffer references
  in queued work are retained until a fence/event has completed.
- Budgets distinguish pinned/mapped host bytes and distinct device bytes;
  shared allocations are not double-charged. Runtime metadata and driver
  internal allocation granularity are separate from logical buffer budgets.
- A safe host callback never overlaps native work on its allocation.
- Import transfers ownership rather than retaining a caller's borrowed pointer.
  Imported allocation backing survives native unregistration/free.
- A driver-completion failure poisons the lane; subsequent normal work is
  rejected. Backend must establish quiescence or a terminal device failure
  before reclaiming memory.
- Native submission is unsafe because external GPU kernels/libraries can
  violate resource bounds and ordering. The library cannot validate native
  code, resource aliases, or arbitrary descriptors.
- Distinguish frame sizes from batching sizes, memory pool sizes and device
  capability. No codec, content ID, wire format, deadline policy or filesystem
  code belongs in the runtime.

## Development priorities

1. Validate allocation/import, transfer and native work on RTX 2060 (CUDA),
   Renoir (Vulkan shared memory), and Vulkan discrete. Test asynchronous
   completion, pressure, device loss, and imported-memory lifetime.
2. Generalize ordered lanes to explicit multi-stream batches with transfer
   dependencies, in-flight accounting and completion wakeups. Add compact
   scatter/gather DMA (CUDA batch copy) and Vulkan multi-region copies.
3. Expose host IO leases that can be filled/read off the native lane without
   staging copies, while preventing concurrent device access. Measure
   overhead against the existing persistent pinned DMA benchmarks.
4. Implement sccache codec executor using this library and separate
   nvCOMP adapter; portable Vulkan decoder is a separate algorithm project.
   Evaluate codec and frame size independently, maintain decoded content
   identity, measure actual traffic, CPU and p95/p99 latency.
5. Validate a second workload such as GPU hashing or geometry. Support
   ARM64 Linux and capability-dependent UMA/discrete GPU allocation,
   then additional backends based on actual workloads.

The original 256 KiB CAS framing is not a requirement. Codec or representation
changes may be coordinated in sccache; the runtime API deliberately does not
encode these choices.
