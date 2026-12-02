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
- A safe host callback or off-lane mapping never overlaps native work on
  its allocation. Disjoint regions are validated once; mapped allocations
  are excluded from native submissions. Release commands bypass queue
  admission so a full queue cannot deadlock ownership return.
- Explicit shutdown waits for the native lane to destroy its device and
  instance before the process exits.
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

## Execution model

One owner manages allocations and native submissions. A bounded pending queue
contains commands with allocation access sets, or global barriers. A command
can overtake blocked work only if its allocation set is disjoint from all
earlier blocked commands and in-flight work. This preserves order for every
allocation, permits independent GPU operations to overlap, and prevents a
later release from reclaiming storage used by a detached completion.
Allocation granularity is deliberate: external kernels may access arbitrary
regions of any leased allocation. A range-based read/write hazard API is
not inferred from a native callback.

A separate control slot performs allocation initialization and other ordered
barriers. Up to Limits.streams asynchronous slots share the same memory
budget. The owner submits transfers and native work; fixed per-slot waiters
only sleep on a reserved fence/event, then send completion to the owner.
If a single status query establishes completion already, retirement is
inline. No polling loop, thread-per-frame, or per-operation GPU context.
Admission covers queued plus running operations, including pending fences.
Release commands bypass admission but not dependencies.

CUDA: one retained primary context with nonblocking streams and reusable
blocking events. CUDA transfer descriptors retain exact host/device byte
ranges. CUDA waiters make the same retained context current while waiting.

Vulkan: Vulkan 1.2 timeline semaphore feature required. Multiple distinct
queues from one compute family (up to hardware count; slots can share a
queue). Each slot retains its own command buffer, fence and timeline.
Every allocation tracks the last successfully submitted semaphore/value.
Native record takes the complete allocation access set, waits on each
distinct previous timeline at its maximum required value, signals its own
monotonic value and publishes those dependency records only after submission
succeeds. GPU memory dependencies are required even when the CPU has
observed the preceding fence. A host-read barrier makes coherent mapped
memory visible before the fence; queue submission handles host writes.
See [Vulkan synchronization specification](https://docs.vulkan.org/spec/latest/chapters/synchronization.html).

Creation and import perform only native allocation/registration. The runtime
owns and charges storage before clear/upload is submitted; this makes
partial initialization subject to the same quiescence policy as other work.
If a native completion fails, close admission and drain all queues.
If quiescence cannot be confirmed, retain potentially accessed allocations
and the native owner, report an error at shutdown, and quarantine those
bounded resources until process exit. Do not reopen a quarantined GPU
repeatedly in one process. Confirmed terminal Vulkan device loss permits
native destruction.

## Development priorities

1. Integrate the separate nvCOMP codec adapter using the runtime's pooled
   arenas and exact range mappings. Evaluate codec/frame size independently,
   preserve decoded identity, measure actual traffic, CPU and p95/p99 latency.
   Keep the portable Vulkan decoder separate.
2. Combine upload/compute/readback phases into native chains when algorithm
   semantics allow, eliminating host fence round trips without losing lease
   ownership. Measure against existing persistent native DMA experiments.
3. Validate a second workload such as GPU hashing or geometry; test actual
   ARM64 Linux hardware with capability-dependent UMA/discrete allocation.
4. Add profiling and workload-specific admission policy outside the runtime.
   Do not assume a speedup from synthetic copy benchmarks.

The original 256 KiB CAS framing is not a requirement. Codec or representation
changes may be coordinated in sccache; the runtime API deliberately does not
encode these choices.
