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
inline. Completion uses a backend-selected wait strategy, not a
thread-per-frame or per-operation GPU context. CUDA supports notification,
driver event waits, or bounded sleeping event queries; Vulkan uses fences.
Admission covers queued plus running operations, including pending fences.
Release commands bypass admission but not dependencies.

CUDA: one retained primary context with nonblocking streams and reusable
events. CUDA transfer descriptors retain exact host/device byte ranges and
coalesce adjacent ranges within one allocation. Waiters make the retained
context current. `Cuda::open_with_completion` selects a driver host callback,
blocking event synchronization, or event queries with configurable bounded
exponential sleep backoff. An immediate successful event query retires work
inline in all modes. Event/query modes enqueue no host callback; the recorded
event remains the completion and error authority. Callback mode probes for
device loss that could suppress callbacks and retains its signal cell through
drain; uncertain quiescence quarantines the native owner. Blocking events
can spin inside the WSL driver despite the blocking event flag. The measured
WSL latency/CPU compromise is a 10–200 µs query backoff, whereas native Linux
blocking events work well for bulk jobs. Callback remains the default until
the consumer chooses a measured device/workload-specific policy. See
[completion policy experiment](experiments/20261202-cuda-completion/README.md).

Vulkan: Vulkan 1.2 timeline semaphore feature required. Multiple distinct
queues from one compute family (up to hardware count; slots can share a
queue). Each slot retains its own command buffer, fence and timeline.
Every allocation tracks the last recorded semaphore/value. Within one
outer runtime command, records append to the same command buffer, merge
prior timeline dependencies and skip its own future signal. Broad device
barriers order transfer/compute stages. The outer seal submits and signals
one timeline value; failed submissions poison the owner before reuse.
GPU memory dependencies are required even when the CPU has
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

## Fused mapped native chains

A native mapped-readback command consumes an exclusive host input lease,
validates the complete allocation access set, uploads the exact host
regions, executes the native operation and schedules exact readback
regions under one runtime completion. Input ownership is returned even
on rejection; the output lease becomes visible only after completion.
Read-only `HostAccess::ReadHost` can skip automatic downloads when native
work explicitly populates initialized host storage and establishes host
visibility. The CUDA backend exposes a checked mapped-host device address
for host-accessible allocations; it is distinct from the device mirror
on discrete GPUs. Both addresses share the same allocation lease.
CUDA uses the same stream for the complete chain. Vulkan accumulates
stages in a single native command buffer with device memory barriers
and merges timeline dependencies before one final queue submission. No application-specific
codec or framing knowledge is needed in the scheduler.

The separate nvCOMP adapter uses four pooled allocations per arena:
plain and encoded host/device buffers, a compact metadata mirror and
device-only vendor scratch. Select workload-specific workspace sizes
and query bounds on the selected CUDA context. No proprietary code
is bundled. Compression uses fused upload/codec/status readback, then
exact output DMA; trusted decoding also includes all output regions
in the first chain. Plain inputs and known-length decode outputs are
densely packed at the required alignment; compressed decode inputs are
packed too. These ranges use contiguous DMA plus bounded metadata.
Encode retains bounded output slots and exact scatter DMA; GPU
compaction is a separately measured policy choice and reuses the consumed
plain input allocation, enlarged only for the checked worst-case extent.
Encode-only compact arenas have no encoded host mirror. Mapped output
compacts directly into the plain pinned host mirror, reads only metadata
via DMA, and returns both under the same fence. The consumer selects
scatter, compact DMA, or mapped stores using workload/device evidence. Independent arenas
overlap through the runtime. Both encode and trusted decode expose
input leases for direct caller IO into pinned/shared memory.

## Independent frame dispatch

The optional application-facing `dispatch::Executor` batches owned plaintext
frames across unrelated callers using persistent CPU encoders and GPU arenas.
Its bounded queue accounts for pending and executing input bytes; completions
return independently in caller submission order with raw bypass and timing.
Measured per-geometry service profiles and CPU queue projections determine
admission. `Worker::placement` explicitly identifies CPU workers or GPU
physical contention domains, with exclusive service and measured profiles
for every allowed concurrent arena count. Missing calibration prohibits
overlap. Before admitting overlap, the scheduler reevaluates assigned and
running work against its original CPU-projected finish and deadline; it
retains peak overlap through retirement. Shared observations cannot train
exclusive service or lower the shared calibration using partial overlap.
Deadlines remain best-effort, and failed GPU batches are replayed only on
CPU with original input ownership. Targeted worker notifications and bounded
review cadence avoid per-frame GPU admission scans. Encoders own and bound
their scratch/output allocations; callers bound outstanding completed output.
No codec or storage format dependency is introduced into the generic runtime.
See [matched admission experiments](experiments/20261202-codec-dispatch/README.md)
and [physical-device-aware admission](experiments/20261205-physical-admission/README.md).

## Development priorities

1. Integrate the measured, bounded frame dispatcher into the sccache
   process-shared CAS codec executor; add bounded read-ahead and refine
   canonical-frame admission with real CAS traces and latency margins.
   Preserve current decoded identity, wire framing and raw-frame bypass.
2. Keep arbitrary received compressed data on a bounded CPU decoder.
   Develop a portable bounded Vulkan Zstd decoder and validate malformed
   input behavior, then compare actual GPU and CPU decoding latency.
3. Improve Vulkan native chains and GPU-side dependency chaining where
   justified; validate another workload such as hashing or geometry.
   Test native ARM64 devices and topology-dependent memory allocation.
4. Measure full application traffic, CPU and p95/p99 latency; add
   telemetry and workload-specific policy outside the runtime.

The original 256 KiB CAS framing is not a requirement, but the measured
256 KiB encoder size and throughput are preferable to 64 KiB on the
current verified corpus. The runtime does not encode framing choices.
