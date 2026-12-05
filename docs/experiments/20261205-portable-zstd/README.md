# Portable Zstd encode experiment — Renoir, 2026-12-05

Experimental complete GPU standard Zstd encoder, not production. OpenCL JIT via
the previous research runtime, no Rust build (managed intermediate daemon was
unavailable). Match generation and FSE sequence coding stay on the GPU; CPU
only copies finished frames, then independently verifies each with libzstd.

Initial 32 KiB block / 4 KiB parse geometry: 212 synthetic boundary and
randomized frames and all 113 real 256 KiB CAS-shaped toolchain frames verified.
Explicit aligned 32-bit loads fixed invalid matches observed with unaligned
vector loads on the Renoir Rusticl stack. An initial CPU probe also had Python
slice evaluation before compression; corrected before measurement.
Three alternating rounds, 25,165,824 raw bytes, cap 16, stride 1.
CPU Zstd1 median 87.82 ms wall / 75.08 ms process CPU, 9,450,810 stored bytes.
GPU 2645.75 ms wall / 34.80 ms process CPU, 13,517,787 stored bytes.
Separate synchronized stage diagnostic on first 32 frames: match 466.33 ms,
emit 376.42 ms, layout 0.41 ms, pack 0.75 ms, readback 1.74 ms. No claim
of acceleration yet. Next: segment-level entropy parallelism and coalesced
sequence scratch. Preserve canonical independent 256 KiB frame geometry.

## Optimization and concurrent workload

The encoder was split into small, independently entropy-coded blocks within
the same 256 KiB standard Zstd frames, with interleaved sequence scratch.
A separate candidate search, local-memory input staging, smaller history,
two hash buckets and sparse sampling were evaluated. Frame layout now
optionally reduces sizes per frame in parallel before a small batch prefix.
A full-byte-alphabet static Huffman prior is independent of the test corpus;
its FSE-coded weight header is generated once at program creation. Optional
tree reuse installs it in the first eligible block and emits treeless
literal sections thereafter. Raw blocks and predefined sequence FSE tables
are preserved. Every measured output was decoded with libzstd and checked
against input. This is a research encoder, not a production codec.

The 33 verified toolchain file prefixes (25,165,824 bytes, 113 frames) are
listed in corpus-manifest.json; they are not a live CAS capture. File
order matches the earlier toolchain24 manifest. To reproduce, extract each
listed prefix from the exact nightly toolchain (bin or
lib/rustlib/x86_64-unknown-linux-gnu/lib), check SHA-256, save using the
manifest's file name. Use uv with system Python, OpenCL and libzstd.

    uv run --no-project --python /usr/bin/python3 probe.py CORPUS --segment 256 --capacity 64 --parallel-layout --reuse-huf --local --history 16384 --hash-bits 12 --rounds 5
    uv run --no-project --python /usr/bin/python3 mixed.py CORPUS --repeat 8 --rounds 7

Selected results (decimal MB/s; medians, alternating trials, loaded host):

- Initial full GPU: 9.51 MB/s, 13.518 MB stored.
- Smaller entropy blocks: 53.75 MB/s (256 bytes), 14.371 MB stored.
- Parallel layout: 87.0 MB/s, 17.92 ms process CPU, 14.371 MB stored.
- Local input, 16 KiB history: 109.1 MB/s (without Huffman).
- Reused static Huffman: 106.1–159.0 MB/s across separate runs,
  14.249 MB stored, roughly 18 ms process CPU. CPU Zstd1: 421–495 MB/s,
  9.451 MB stored. The static tree saves only 0.122 MB versus raw literals
  at the same geometry; substantial ratio gap remains.
- Two-hash alternative: no robust advantage, 14.441 MB stored with
  Huffman reuse. Shared fleet load varies between configurations, so
  do not infer a precise kernel-level speedup from separate runs.

Mixed test: 201,326,592 bytes (eight repeats of verified frames), 904
frames, seven alternating measured rounds per mode with warmup. Fixed
index allocation, not an outcome-based oracle. All bytes verified after
each timed interval. CPU workers use independent libzstd calls, iGPU
uses 256-byte entropy blocks, 16 KiB local history, 12 hash bits, single
hash, stride 1, parallel layout and reused static Huffman. Input padding,
submission, readback and host result copies are timed. No disk/network
I/O. Stored bytes include eight bytes per frame and omit per-file headers
consistently for both paths.

| CPU workers | GPU share (nominal) | CPU only MB/s | Mixed MB/s | CPU ms only/mixed | Stored MB only/mixed |
|---:|---:|---:|---:|---:|---:|
| 1 | 20% | 483.15 | 575.46 | 412.64 / 365.12 | 75.598 / 83.531 |
| 2 | 10% | 825.73 | 751.46 | 470.91 / 466.30 | 75.598 / 79.327 |
| 4 | 5% | 1561.39 | 1175.66 | 493.85 / 523.37 | 75.598 / 77.516 |

One CPU worker benefits (+19.1% throughput, -11.5% host CPU time,
+10.5% stored bytes); two/four workers regress. The earlier three-round
run is retained separately and is noisier. No equal-ratio speedup claim.
Do not enable in production. Further work: improve match quality and
entropy efficiency before admission, or concentrate iGPU on resident
cross-version matching/decode; evaluate actual mixed CAS traffic and
memory contention rather than fixed assignment.

The driver reports an unpatched Mesa libclc warning. The aligned-load
workaround is retained. The managed Rust intermediate daemon refused
connections during the session; no cache bypass or production service
changes. These standalone OpenCL experiments require no Rust rebuild.

## 2026-12-05 — adaptive sequence and literal entropy, ratio-focused follow-up

Baseline: same SHA-256 verified 33 toolchain prefixes, 25,165,824 bytes,
113 independent 256 KiB frames; CPU Zstd1 stores 9,450,810 bytes including
the modeled 32-byte object and eight-byte frame overheads. This is a
toolchain sample, not the live CAS workload. The old 256-byte local-history
encoder stores 14,372,563 bytes.

New experimental options:
- Repeat offsets: reconstruct a known three-entry history within each
  entropy block, starting with unknown values, so no dependency on
  previously emitted blocks or raw bypass; 14,231,946 B.
- Fingerprinted bounded open-address hash: exact word check before
  emitting a match, retains an earlier position for each admitted key.
  13,450,918 B median with eight probes. Admission into saturated buckets
  is scheduling-dependent: compressed representations may differ by
  small amounts, although decoded content is identical.
- Six static full-byte Huffman priors, chosen per frame on the GPU using
  the literal histogram (no test-corpus training). 13,380,821 B.
- Frame-adaptive LL/OF/ML FSE tables constructed on GPU from sequence
  histograms. Actual repeat offsets are chosen before histogramming.
  Normalized counts use 64 states, all observed symbols represented;
  single-symbol distributions receive a dummy symbol. The first
  surviving compressed sequence block installs the table, subsequent
  blocks use Repeat_Mode. The emitter reserves room for FSE and Huffman
  headers before choosing compressed or raw blocks. 12,583,9xx B.
- Split candidate generation and parsing; bounded two/four/eight-probe
  sweep. Ordered fixed-width buckets use atomic minima and displace
  distinct entries, allowing a cheaper bounded search. Long-key matching,
  recent-distance search and position banks also tested; their additional
  cost generally outweighed the ratio improvement.

The profiling harness uses OpenCL native event timestamps without an
extra fence per kernel, completes the normal blocking output read,
then collects and releases events. Warmup and JIT/allocation are not
included. Each profile is independently verified on the 212 boundary
cases and every timed real frame. Rotate execution order by round.

    uv run --no-project --python /usr/bin/python3 compare_ratio.py CORPUS --suite final --rounds 5
    uv run --no-project --python /usr/bin/python3 compare_ratio.py CORPUS --suite matching --rounds 3

Final matched five-round sweep (loaded fleet; native stage times also
retained in CSV):

| Profile | Stored bytes (median) | MB/s | Process CPU ms |
|---|---:|---:|---:|
| Previous encoder | 14372563 | 77.2 | 17.57 |
| Four-probe split, 256 B | 12624520 | 50.0 | 19.81 |
| Ordered two-way, 256 B | 12833766 | 58.4 | 18.75 |
| Four-probe split, 512 B | 12180528 | 48.6 | 19.95 |
| Ordered two-way, 512 B | 12384320 | 55.2 | 20.31 |
| Four-probe split, 1024 B | 11955171 | 44.9 | 20.24 |

The 1024-byte profile reduces previous stored bytes 16.8%, remains
26.5% larger than CPU Zstd1, and is slower. In the separate three-round
matching sweep, the four-probe split 256 B profile achieved 166.2 MB/s
vs 263.3 MB/s old; 12.62 MB vs 14.37 MB, 15.66 vs 16.05 ms process CPU.
Matching accounted for ~96 ms native time vs 3.32 ms FSE preparation
and 18.85 ms entropy emission. During the heavily loaded final sweep
the corresponding stage times were ~384, 5.83 and 37.42 ms. Thus
adaptive entropy is inexpensive relative to candidate search; native
times vary with fleet load/clock/contention. No general throughput win
over the old encoder. All options remain research only.

Final mixed test, one CPU compression worker, nominal GPU share 10%
(19,918,104 out of 201,326,592 bytes), five alternating rounds per
profile, independently verified. Separate CPU-only measurements are
paired with each GPU profile. Host load average reached 33 on eight
logical CPUs, so cross-profile wall-time comparisons are not reliable.

| GPU profile | CPU only MB/s | Mixed MB/s | CPU ms only/mixed | Stored MB only/mixed |
|---|---:|---:|---:|---:|
| Previous | 157.6 | 205.9 | 662.4 / 638.0 | 75.598 / 79.327 |
| Four-probe split 256 B | 189.9 | 218.7 | 657.2 / 617.1 | 75.598 / 78.012 |
| Ordered two-way 256 B | 231.3 | 148.4 | 650.8 / 637.1 | 75.598 / 78.169 |
| Four-probe split 512 B | 271.4 | 241.3 | 638.8 / 636.5 | 75.598 / 77.670 |

The four-probe 256 B profile shows +15.2% paired throughput, -6.1% CPU
time and +3.2% stored bytes; no claim that it is faster than the prior GPU
profile. The 512 B profile improves ratio further but regresses paired
throughput. Preserve research configurations; do not enable by default.
Next optimization should target parallel exact-predecessor search and
local-memory occupancy, not further entropy overhead reduction alone.

## 2026-12-05 — compact predecessor index, longer history and mapped host buffers

The new predecessor.cl provides a compact bucket index: count per bucket,
exclusive Blelloch scan, scatter tagged positions, bounded exact-match
lookup. This avoids collision-resolution retries during insertion.
The fused version can keep positions in LDS; a separate build/query
version reduces LDS occupancy and can query in bucket order, so
neighboring lanes often read the same index cache lines. Small buckets
can optionally be sorted once, or queried with vectorized tag tests.
Every returned distance points backward and is checked against the
actual four-byte word. Runs of immediately repeated words are suppressed
in the index; explicit nearby matches handle them. Dense buckets are
sampled under a bounded budget. Consequently this is not an exhaustive
nearest-predecessor search. Scatter ordering is nondeterministic.

A temporal min/max hash alternative and smaller 4/8 KiB local domains
were tested. The temporal variant sacrifices ratio; fused compact
and serial per-bucket sorting are slower than separated lookup.
64 KiB domains fit the existing 16-bit position/distance representation
and use global input, keeping independent 256 KiB standard Zstd frames.
No change to the wire format or CPU decoder.

Same 33 SHA-256 verified toolchain prefixes, 25,165,824 B, 113 frames,
212 synthetic boundary cases independently round-tripped per profile.
Results include raw CSV from the exploratory sweep and two matched
five-round sweeps. Native OpenCL timestamps are collected after the
normal blocking output fence. All measured frames independently
verified with libzstd.

    uv run --no-project --python /usr/bin/python3 compare_ratio.py CORPUS --suite predecessor --rounds 5
    uv run --no-project --python /usr/bin/python3 compare_ratio.py CORPUS --suite host --rounds 5
    uv run --no-project --python /usr/bin/python3 verify_predecessor.py CORPUS

First matched sweep:

| Profile | MB/s | Stored bytes | Process CPU ms |
|---|---:|---:|---:|
| Previous four-probe | 164.6 | 12624507 | 17.42 |
| Bucket-ordered, 4096 buckets, limit 64 | 156.3 | 11627984 | 16.89 |
| Bucket-ordered, 2048 buckets, limit 16 | 179.0 | 11867705 | 16.49 |
| Bucket-ordered, 4096 buckets, vector | 161.8 | 11627487 | 16.40 |
| Bucket-ordered, 4096 buckets, 512 B entropy | 152.9 | 11189069 | 16.77 |

The limit-16 profile native median stages are 27.74 ms index build,
34.66 ms query, 20.89 ms greedy parse, 3.10 ms adaptive FSE build,
17.95 ms entropy emission. Previous four-probe search alone was 73.16
ms plus 20.88 ms parse. Vector tag testing gives only a modest gain.

Second matched sweep, after consolidating duplicate construction code:

| Profile | MB/s | Stored bytes | Process CPU ms |
|---|---:|---:|---:|
| Previous four-probe | 109.7 | 12624505 | 18.30 |
| 16 KiB, 2048 buckets, limit 16 | 149.7 | 11868232 | 17.27 |
| Same, direct host output copy | 137.9 | 11868015 | 16.07 |
| Same, mapped host input/output | 115.5 | 11867457 | 15.37 |
| 64 KiB, 8192 buckets, limit 64, 512 B entropy | 122.3 | 10651603 | 17.30 |
| 64 KiB, 8192 buckets, limit 64, 1024 B entropy | 106.8 | 10427018 | 16.82 |

16 KiB profile improves paired throughput in both sweeps (8.7% and
36.5%) and stored bytes by ~6%. 64 KiB/1024 B profile is 10.3%
larger than CPU Zstd1 (9,450,810 B) and 27.4% smaller than the initial
14,372,563 B research encoder. Mapped CL_MEM_ALLOC_HOST_PTR buffers
avoid the joined input staging and whole-output intermediate copy,
but reduce wall throughput in this sweep; do not make default.
These are different fleet loads, not a single controlled-clock test.
The separated index reserves additional memory per 16 KiB input
domain: 4 bytes per input byte for the global tagged index and
0.5 bytes per input byte for 2048 bucket-end counters (72 MiB at
64 frames), above existing candidate and sequence arenas.

Mixed test: 201,326,592 B, one CPU worker, fixed nominal 10% iGPU
assignment (19,918,104 B), five alternating rounds per profile, verified.

| Profile | CPU-only MB/s | Mixed MB/s | CPU ms only/mixed | Stored MB only/mixed |
|---|---:|---:|---:|---:|
| Previous four-probe | 419.0 | 356.4 | 457.2 / 546.8 | 75.598 / 78.012 |
| 16 KiB | 417.4 | 506.8 | 477.4 / 405.3 | 75.598 / 77.428 |
| 64 KiB, 512 B | 390.5 | 367.6 | 510.5 / 543.3 | 75.598 / 76.524 |
| 64 KiB, 1024 B | 294.6 | 357.1 | 603.0 / 530.5 | 75.598 / 76.352 |

16 KiB paired +21.4% throughput, -15.1% CPU time, +2.4% stored.
64 KiB/1024 B paired +21.2% throughput, -12.0% CPU time, +1.0%
stored. 64 KiB/512 B regresses. Host load varies, so these are
conditional gains, not reliable cross-profile speed comparisons.

Candidate verification reads the index after encoding 36 chosen
synthetic/adversarial and real frames for each of four profiles.
15,449,690 valid word positions inspected, every emitted predecessor
verified strictly backwards and exact. 16 KiB profile emits a
candidate for ~98.8% of positions with any exact predecessor; 64 KiB
profiles ~99.9%. Many are not the nearest (only ~42% and ~54% of
emitted matches respectively), because run suppression, nearby
shortcuts and bounded sampling intentionally trade quality for time.
No invalid candidates and all 144 outputs decoded byte-exactly.
Raw candidate verification CSV retained.

Research only, no production GPU activation. Next: reduce index
scratch, improve match length and distance selection, parallelize
greedy parsing, calibrate CPU/iGPU shared bandwidth and actual CAS
traffic. The Mesa Rusticl unpatched-libclc warning remains. No Rust
build or sccache bypass required for these standalone OpenCL tests.

## 2026-12-05 — resident BLAKE3, streaming tree state, scratch reuse and CAS serialization

This pass moves additional work off the host without introducing another
input transfer. Research only; production Rust dispatcher integration
is a separate step. Same SHA-256 verified 33-file toolchain corpus,
25,165,824 B, 113 independent 256 KiB frames. Native event timings are
collected after normal completion; timings include Python host staging
and result copies where indicated. Independent validation uses libzstd,
the Python blake3 1.0.11 extension and a strict parser of the canonical
SC-CAS-ZSTD-0002 format, inspected on sccache main. No disk or network
I/O in timed intervals. Fleet load and GPU clocks vary.

### Resident hash

OpenCL unkeyed BLAKE3 implementation: one lane per 1 KiB chunk,
standard seven-round compression, adjacent left-balanced subtree
reduction. Fused 128-lane frame kernel keeps the intermediate 256 CVs
in 8 KiB local memory. Object roots are reduced separately; global
chunk offsets are carried as 64-bit counters, not reset per frame.
Digest correctness checked across empty input, 64-byte block and 1 KiB
chunk boundaries, partial frames, and non-power-of-two multi-frame
objects. Both split and fused kernels checked against reference.

Seven alternating rounds (hash-fused.csv):

| Mode | Wall ms | Process CPU ms |
|---|---:|---:|
| CPU BLAKE3 | 7.111 | 7.060 |
| GPU split, resident | 3.597 | 0.568 |
| GPU fused 64 lanes, resident | 2.612 | 0.400 |
| GPU fused 128 lanes, resident | 2.454 | 0.506 |
| GPU fused 256 lanes, resident | 3.035 | 0.438 |
| GPU split including upload | 20.345 | 13.670 |
| Encode | 132.150 | 18.644 |
| Encode + CPU hash | 149.639 | 26.199 |
| Encode + fused GPU hash | 134.512 | 18.678 |

Fused 128-lane resident throughput ~10.25 GB/s, 92.8% less process CPU
than CPU hash. Encode+fused saves 28.7% CPU and 10.1% wall relative to
encode+CPU hash in this sweep. Final three-round revalidation after the
64-bit counter layout change passed; loaded GPU resident fused128 wall
8.891 ms vs CPU 8.924 ms, CPU 0.516 vs 8.836 ms. Thus no unconditional
wall speedup; uploading solely for hashing is counterproductive.

hash_stream.py: GPU frontier persists across arbitrary ordered
interleaved windows. Each active logical object needs 32 chaining
values (1024 bytes), plus 32-byte digest and host bookkeeping.
Final-frame update folds the left-balanced tree and sets ROOT exactly
once. Verified window sizes 1,3,7,16,64, objects through 65 frames plus
tail (larger than the arena), slot reuse and same-window compression.
All 15 timed streaming trials verified. Window 64 median GPU native
hash ~1.8 ms plus ~0.35 ms update; upload and host batching dominate
the wall time (~27 ms). No separate upload recommended. Prototype
requires ordered GPU windows, not yet mixed CPU/GPU subtree merging
or production object lifetime/cancellation handling.

### Memory lifetime reuse

Index and end counters die after candidate lookup; sequence and
encoded-block storage can therefore occupy the same parent allocation
using aligned OpenCL sub-buffers. In-order queue supplies lifetime
ordering, including retirement before reuse. Allocation accounting
counts parent allocations once, not sub-buffers.

| 64-frame profile | Separate MiB | Aliased MiB | Separate MB/s | Aliased MB/s |
|---|---:|---:|---:|---:|
| 16 KiB | 203.08 | 137.08 | 187.24 | 180.97 |
| 64 KiB | 200.88 | 136.38 | 119.43 | 118.43 |

66/64.5 MiB saved, 3.3/0.8% wall throughput penalty in five rotating
rounds. All 212 boundary cases and measured frames independently
verified. Prefer aliasing when arena capacity matters.

### Full physical CAS production

GPU decides whole-frame raw bypass before packing, writes 8-byte
physical record headers, then measures and serializes object envelopes
with the exact 32-byte header and no intra-object padding. Object
output is placed in retired sequence scratch. GPU hash shares the
resident input. Staged packing uses intermediate word-aligned frame
records. Direct packing saves another 32 MiB at 128-frame capacity,
but one workgroup per object iterates frames and has lower packing
parallelism. Empty objects get a 32-byte envelope and no frame;
the dummy hash input is excluded from serialization.

Parallel packing variant performs block offset scan then independently
packs each block with exclusive ownership of output words, including
straddling headers; no cross-workgroup byte-store races. It reuses
retired sequence memory for offsets. Native pack time 5.681 -> 1.617
ms with 16 lanes per entropy block; full throughput 183.18 -> 194.17
MB/s, CPU 16.47 -> 16.73 ms. Five rotating rounds and all boundary
cases verified; 4/8/16/32/64 lanes compared.

Heavily loaded seven-round full object sweep (cas-pack-direct-*.csv):
16 KiB host 415.52 ms wall, 33.38 ms CPU; staged GPU 394.70/20.30 ms,
direct 413.08/20.82 ms. 64 KiB host 487.81/31.65, staged GPU
490.04/20.19, direct 490.54/20.36. Direct reduces device reservation
274.17 -> 241.79 MiB (16 KiB) and 272.76 -> 240.66 MiB (64 KiB).
Host and GPU paths use same compressor, aliasing and input staging.

Final five-round full object sweep (cas-pack-parallel-*.csv):

| Profile | Mode | Wall ms | Process CPU ms | Native packing ms | Reserved MiB |
|---|---|---:|---:|---:|---:|
| 16 KiB | Host pack/hash | 171.65 | 27.91 | 5.46 | 274.17 |
| 16 KiB | GPU staged | 133.84 | 18.73 | 7.26 | 274.17 |
| 16 KiB | GPU direct | 144.61 | 18.16 | 17.93 | 241.79 |
| 16 KiB | GPU parallel | 149.09 | 18.11 | 3.42 | 274.17 |
| 64 KiB | Host pack/hash | 212.10 | 34.54 | 1.61 | 272.76 |
| 64 KiB | GPU staged | 222.41 | 17.59 | 3.42 | 272.76 |
| 64 KiB | GPU direct | 210.83 | 18.51 | 5.31 | 240.66 |
| 64 KiB | GPU parallel | 197.18 | 18.04 | 2.71 | 272.76 |

Parallel mode reduces process CPU by 35.1%/47.8% and wall by
13.1%/7.0% relative to host serialization/hash in this sweep. Not a
universal wall speedup; heavily loaded sweep showed near-neutral
wall time. All 92 timed full CAS corpus executions across initial,
direct and final sweeps independently parsed and verified against
original bytes and BLAKE3; 4 raw/109 compressed frames at 16 KiB,
3 raw/110 compressed at 64 KiB. 26 boundary objects include empty,
incompressible and multi-frame tails in final sweeps. Stored size
~11.868/10.427 MB unchanged aside from nondeterministic index order.

Reproduce:

    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 hash_probe.py CORPUS --rounds 7
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 hash_stream.py CORPUS --rounds 5
    uv run --no-project --python /usr/bin/python3 compare_ratio.py CORPUS --suite alias --rounds 5
    uv run --no-project --python /usr/bin/python3 compare_ratio.py CORPUS --suite pack --rounds 5
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 cas_probe.py CORPUS --parallel --rounds 5
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 cas_probe.py CORPUS --parallel --history 65536 --rounds 5

Next: integrate bounded resident hash/pack into a portable Rust
backend, extend mixed CPU/GPU subtree assembly via BLAKE3 hazmat
subtree operations, verify against the production Rust CAS reader,
retain existing validation and cancellation semantics, measure actual
file/transport traffic; then revisit GPU match length selection and
bounded portable decode. All current results use Renoir OpenCL; no
production activation, Rust rebuild or sccache bypass. Mesa warning
about unpatched libclc persists.

### SVM follow-up

Renoir Rusticl reports coarse-grained buffer SVM, but no fine-grained buffer or system SVM. svm_probe.py verifies 32 MiB CPU-written data transformed in place through a single clSVMAlloc pointer, six rounds, zero explicit clEnqueueWriteBuffer/ReadBuffer calls. Median ownership release + XOR kernel + host acquire 16.211 ms on this run. This demonstrates shared-pointer functionality, not proof of no hidden driver migration/copy. Next test full encoder using SVM-backed ingress and egress, producer reads directly into mapped input, and event-controlled ownership; compare against ordinary buffers, CL_MEM_USE_HOST_PTR and prior CL_MEM_ALLOC_HOST_PTR.

### File-backed ingress and egress experiment

`zero_copy_cas.py` compares the same full GPU BLAKE3 + Zstd + raw
frame bypass + physical CAS serialization pipeline across seven
ordinary/mapped configurations plus experimental coarse SVM. All
input files are immutable, page-cache-warm toolchain corpus files;
output is an anonymous Linux memfd. This is a real file-descriptor
handoff benchmark, not disk persistence or network throughput.

- copy: readinto host staging, explicit bulk WriteBuffer/ReadBuffer,
  write physical bytes to memfd.
- alloc/use: readinto mapped ALLOC_HOST_PTR or anonymous USE_HOST_PTR
  input, map exact packed output, write to memfd.
- file: anonymous USE_HOST_PTR mapped input; output USE_HOST_PTR
  imports a shared memfd mapping. The mapped pointer equals the original
  file mapping. Read exact extent from the fd while host owns the mapping,
  outside the timer for independent verification. No userspace output write.
- mmap: reserve a contiguous anonymous virtual address range, overlay
  each immutable input file privately at its padded 256 KiB frame offset,
  keep zero-backed tail pages; import read-only via USE_HOST_PTR. No
  userspace input copy or output write. Retire import after completion.
- file-full/mmap-full: asynchronously read small metadata and digests,
  then one full-capacity blocking output map instead of separate fences.
  Full map acquisition is counted in gpu_and_meta_ms rather than
  output_acquire_ms. Full-range map can be slower on drivers that stage.

Seven alternating timed rounds, 25,165,824 bytes / 33 objects / 113 frames
(`results/zero-copy-final.csv`); medians:

| Mode | Wall ms | CPU ms | MB/s | Ingress ms |
|---|---:|---:|---:|---:|
| copy | 149.918 | 16.500 | 167.86 | 13.523 |
| alloc | 134.270 | 16.709 | 187.43 | 14.005 |
| use | 130.096 | 17.582 | 193.44 | 13.381 |
| file | 125.770 | 14.056 | 200.09 | 13.294 |
| file-full | 131.246 | 15.224 | 191.75 | 15.028 |
| mmap | 134.913 | 10.008 | 186.53 | 8.303 |
| mmap-full | 122.840 | 11.024 | 204.87 | 7.206 |

File-backed output eliminates one userspace payload write. Both
file-backed input/output modes eliminate explicit bulk OpenCL transfers
and userspace payload copies, but the OpenCL API permits hidden driver
staging or pin/COW operations. The equality of output mapping address
is not a physical-page-identity guarantee. Host load remains variable;
the strongest result is lower CPU and ingress overhead, not a universal
wall speedup. `mmap-full` includes median 1.030 ms input import retirement.
The file backing remains alive until OpenCL releases it; input mapping
is retired only after queue quiescence. Explicit small metadata and digest
transfers remain. Verification excludes the independent fd read/decode/hash
from timing. Kernel timing includes BLAKE3, match, entropy, pack.

Coarse SVM: initial WRITE_INVALIDATE map experiment returned incorrect
plaintext, ordinary WRITE map completed 7-round persistent arenas twice,
including full corpus verification. A fresh-context-after-teardown run
segfaulted in libdrm_amdgpu amdgpu_va_get_start_addr from Rusticl
clCreateBuffer, even after releasing kernels before freeing SVM.
Persistent-context matched sequential sweep: SVM 140.880 ms / 24.204 ms CPU,
ordinary 132.673 / 17.101, USE_HOST_PTR 128.231 / 16.698. Another heavily
loaded persistent SVM sweep median 337.333 ms. Keep SVM experimental;
file-backed imports are more attractive. Boundary set contains 29 objects
(including zero, page, BLAKE3, frame and multi-frame tails, random and zero
data); all seven non-SVM modes and persistent SVM pass.

Reproduce with exact corpus from manifest, and use an isolated directory
for boundary fixtures:

    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 zero_copy_cas.py CORPUS --rounds 7 --modes copy alloc use file mmap file-full mmap-full
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 zero_copy_cas.py BOUNDARY --boundary --rounds 1 --modes copy alloc use file mmap file-full mmap-full
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 zero_copy_cas.py CORPUS --rounds 7 --modes svm --reuse

Next: direct file-to-socket/storage ownership lease (exact output ranges),
native Vulkan external-host-memory import with explicit memory type and
page-pinning evidence, compare persistent import/registration overhead,
and add mixed CPU/iGPU admission measurements. Do not activate SVM or
assume file import avoids all memory traffic in production.

### Physical host registration, DMA-BUF, and socket ownership

The preceding file-backed OpenCL results were API-level copy avoidance,
not physical zero-copy. Kernel ioctl tracing now establishes why.
Python's default anonymous mmap uses MAP_SHARED (Linux shmem), not
private anonymous pages. Both USE_HOST_PTR imports failed
DRM_IOCTL_AMDGPU_GEM_USERPTR with EPERM in the default "use" mode;
the mapped-file + memfd mode likewise failed all three userptr attempts
(output plus warmup/measured input imports). Rusticl still computed
correct outputs through driver-managed backing. New "private" and
"private-full" explicitly use MAP_PRIVATE | MAP_ANONYMOUS; both input
and output GEM_USERPTR registrations succeed. The mapped pointer is
required to match the original imported address. This is the preferred
OpenCL real shared allocation path, with ordinary file readinto ingress.

Native Vulkan diagnostic (host_import.c, host_import.comp, compiled
through Acer's managed cc wrapper, not a production codec backend):
RADV Renoir reports 4096-byte host import alignment; selected type 5
is HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (0xe).
Anonymous→anonymous compute verified. Direct regular-file pointer
and shared memfd pointer imports both fail vkAllocateMemory with
VK_ERROR_INVALID_EXTERNAL_HANDLE (-1000072003); kernel
DRM_IOCTL_AMDGPU_GEM_USERPTR returns EPERM. The Vulkan specification
allows platform-specific host pointer restrictions. libdrm's
amdgpu_create_bo_from_user_mem sets AMDGPU_GEM_USERPTR_ANONONLY.
Do not infer arbitrary file import support from memory type bits.

On Asus, /dev/udmabuf is available to jan (kvm group); on Acer it
returns EACCES, device owned root:kvm mode 0660. No permission change
made. Asus RADV 26.2.6 imports sealed (SHRINK/GROW only) memfd backing
via UDMABUF_CREATE and VK_EXT_external_memory_dma_buf, with explicit
external queue-family acquire/release and DMA_BUF_IOCTL_SYNC around
CPU access. FD info reports exp_name=udmabuf and exact size.
DRM_IOCTL_PRIME_FD_TO_HANDLE and DMA_BUF_IOCTL_SYNC succeed; the GPU
XOR kernel writes directly into the original memfd pages, independently
read and verified through pread against original source bytes. No
Vulkan staging copy or map is issued. Input memfd still requires
population from the original ordinary file. This is a true
file-descriptor-backed allocation path, not direct arbitrary source
file import. Rusticl does not advertise cl_khr_external_memory_dma_buf;
the native Vulkan compression port is required to use it.

Five rotating repetitions, three timed 24 MiB GPU transforms each
(15 per mode, 60 total; all byte-exact, original source also checked).
Median execution is fence-inclusive but excludes input population,
output reset and independent read/decode. Acquire/release columns
measure DMA_BUF_IOCTL_SYNC host read epochs, excluding verification:

| Input → output | GPU wall ms | Process CPU ms | Acquire ms | Release ms |
|---|---:|---:|---:|---:|
| anon → anon | 4.4750 | 0.2961 | 0.0009 | 0.0094 |
| anon → DMA-BUF | 4.0837 | 0.1733 | 0.0062 | 0.0092 |
| DMA-BUF → anon | 4.2748 | 0.1676 | 0.0065 | 0.0136 |
| DMA-BUF → DMA-BUF | 4.4566 | 0.1410 | 0.0103 | 0.0163 |

This is a simple bandwidth/ownership diagnostic, not measured Zstd
throughput. Import setup varies with host load and must be amortized
over persistent arenas; DMA-BUF creation itself precedes the Vulkan
import timer. smaps unavailable when anonymous VMAs merge; do not
interpret the earlier zero RSS rows as evidence of absent pages.

#### Full CAS over TCP loopback

socket_transport.py sends individual exact physical CAS extents, skipping
up to three alignment bytes between objects, and receives into a
preallocated buffer. Output remains mapped until the receiver consumes
the payload and acknowledges. Every transferred object and GPU digest
is independently verified against original input. The transport is
benchmark-only, not a production protocol. sender CPU is thread CPU;
process CPU includes receiver and driver threads. File-backed output
sendfile uses Rusticl's verified API-level mapping but is subject to
the staging finding above. vmsplice uses a bounded 1 MiB pipe, no GIFT,
and copies no payload in userspace. Kernel/NIC copies are not inferred.
MSG_ZEROCOPY waits for completion notifications, counts copied
fallbacks, and bounds outstanding bytes to 4 MiB (8 MiB memlock limit).

Initial 7 rotating rounds, same 25.17 MB corpus, ~11.87 MB transmitted:

| Mode | Wall ms | CPU ms | Transport wall ms | Transport sender CPU ms |
|---|---:|---:|---:|---:|
| copy:send | 219.412 | 21.550 | 5.019 | 4.384 |
| private:send | 181.055 | 18.976 | 5.499 | 4.782 |
| private-full:send | 177.066 | 17.103 | 4.541 | 4.024 |
| private-full:vmsplice | 242.190 | 15.105 | 3.752 | 1.398 |
| file-full:sendfile | 237.967 | 19.122 | 3.334 | 1.188 |
| mmap-full:sendfile | 244.078 | 16.243 | 4.085 | 1.484 |

Final 7 rotating rounds on identical private-full GPU allocation,
including vectored and batched pipe handoff:

| Transport | Whole wall ms | Process CPU ms | Transport wall ms | Transport sender CPU ms |
|---|---:|---:|---:|---:|
| send | 143.070 | 17.144 | 4.958 | 4.256 |
| sendmsg | 135.124 | 16.929 | 4.986 | 4.187 |
| vmsplice | 155.836 | 13.818 | 4.005 | 1.397 |
| MSG_ZEROCOPY | 185.859 | 14.658 | 50.103 | 2.236 |

All 84 MSG_ZEROCOPY sends reported COPIED on TCP loopback. An
unbounded 11.87 MB send failed ENOBUFS; bounded batches succeeded.
Loopback does not establish physical-NIC zerocopy behavior. vmsplice
reduces transport sender CPU by 67.2% and process CPU by 19.4% versus
plain send in final sweep, but GPU service varied; no general wall
speedup claimed. 42 + 28 timed full-corpus executions and final
boundary modes verified. Physical NIC measurement, kernel completion
or acknowledgement semantics for real network leases, and persistent
DMA-BUF GPU codec execution are the next tasks.

Reproduce:

    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 zero_copy_cas.py CORPUS --rounds 7 --cases private-full:send private-full:sendv private-full:vmsplice private-full:zerocopy
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 zero_copy_cas.py BOUNDARY --boundary --rounds 1 --cases copy:send private-full:sendv private-full:vmsplice private-full:zerocopy mmap-full:sendfile file-full:sendfile
    glslangValidator -V host_import.comp -o BUILD/host_import.spv
    cc -O2 -Wall -Wextra host_import.c -lvulkan -o BUILD/host_import
    cat CORPUS/*.bin > BUILD/corpus24.bin
    BUILD/host_import BUILD/host_import.spv BUILD/corpus24.bin 7 dma-dma

Use the configured managed compiler wrapper. Native DMA modes require
access to /dev/udmabuf; on Acer a narrowly scoped temporary ACL would be
`sudo setfacl -m u:jan:rw /dev/udmabuf` if desired. Asus already has
access, so no change needed for further native testing.

References:
- https://docs.vulkan.org/spec/latest/chapters/memory.html
- https://android.googlesource.com/platform/external/libdrm/+/870942e56aac024da5e0a621275f6561a4ddab1b/amdgpu/amdgpu_bo.c

### Full Vulkan Zstd + BLAKE3 + DMA-BUF pipeline

Acer now has the narrow temporary ACL `u:jan:rw` on /dev/udmabuf,
granted via the existing cold-storage root SSH route. Both 24 MiB
DMA-BUF GPU transform buffers verified; median 4.458 ms wall, 69.7 µs
process CPU. ACL may be lost if the device node is recreated.

The existing OpenCL C kernels compile with clspv into Vulkan 1.2
compatible SPIR-V, including encoder, BLAKE3 and object packing.
No shader rewrite or OpenCL driver needed for execution. The research
runtime uses reflected descriptor bindings and POD push constants,
workgroup-size specialization, device-local scratch option, one
command buffer/fence per complete batch, shader memory barriers and
timestamp queries. DMA-BUF input/output are sealed memfd allocations
imported into Vulkan and acquired/released with external queue-family
barriers plus DMA_BUF_IOCTL_SYNC CPU access epochs. Output is sent
directly from original memfd via sendfile, retained until receiver ACK.
Input readinto still copies ordinary source-file contents into the
persistent shared arena; no intermediate CPU/GPU payload transfer.

Compiler: Compiler Explorer clspv-main-20261124 (LLVM 24.0.0git)
archive SHA256 651eafe360f3738ab1b2545c218accf82deb2df10ebce6838ce390d474bc7188.
Only clspv and clspv-reflection binaries are needed, plus spirv-opt,
spirv-val, Vulkan headers/loader, and managed C compiler. Shaders
are cached by compiler binary hash, flags and source. Reflection is
generated before stripping nonsemantic instructions; SPIR-V validated.

Initial Vulkan boundary sample passed but real file 0000.bin
exposed corruption in parallel packing. Comparing the same encoded
blocks with serial packing isolated the difference. Selecting a
pointer across two storage buffer descriptors resulted in incorrect
loads; explicit aligned word loads from each buffer with scalar
selection repaired the bulk payload and boundary bytes. This is
a measured compiler/runtime interaction, not a fully isolated upstream
compiler bug. Both backends now match serial/parallel bytes on that
object. Full corpus and 29-object boundary sample subsequently
passed independently verified libzstd decode and BLAKE3 on Vulkan,
including real output fd transport. Direct object packing and
64 KiB history also passed boundary samples; 64 KiB not yet
full-corpus benchmarked in this turn.

Initial low-load 25.17 MB native GPU-only measurements (3 timed
rounds each, verification reads excluded, no socket): native mapped
103.20 ms, DMA-BUF both directions 104.62 ms, DMA-BUF + device-local
scratch 100.54 ms, about 240–250 MB/s and 6.4–6.6 ms CPU.
The initial runtime still allocated unused ordinary ingress buffers;
subsequent version removes those and unnecessary output mirrors.

Loaded-host matched loopback measurements (two rotating repetitions,
two timed runs each, all 24 full corpus trials independently verified):

| Mode | Wall ms | Process CPU ms | Sender CPU ms | Transport CPU ms |
|---|---:|---:|---:|---:|
| CPU Zstd1 + memfd sendfile | 115.315 | 97.469 | 94.515 | 0.894 |
| OpenCL private + vmsplice | 426.326 | 17.880 | 11.802 | 1.101 |
| Vulkan native + sendmsg | 344.829 | 17.877 | 14.594 | 4.272 |
| Vulkan DMA both + sendfile | 362.336 | 15.100 | 11.631 | 1.090 |
| Vulkan DMA output + sendfile | 358.116 | 14.566 | 10.999 | 1.271 |
| Vulkan direct objects DMA + sendfile | 387.621 | 14.334 | 10.881 | 1.110 |

CPU baseline uses independent canonical 256 KiB frames, reused
libzstd context, BLAKE3, direct memfd compression/raw fallback
and exact object range sendfile. GPU bytes ~11.87 MB vs CPU 9.45 MB
(+25.6%). GPU reduces process CPU by ~85%, but under heavy host
load wall is ~3.1x CPU-only. No production enablement. The loaded
native GPU timestamp breakdown shows predecessor construction and
query ~240–250 ms of ~340 ms; optimize matching and memory traffic,
not the already inexpensive transport. Direct object pack saves
29,976,640 logical reserved bytes (~28.59 MiB) but slower in this
sweep. Measurements include local TCP ACK, not real LAN/NIC speed.

Reproduce in the experiment directory with an existing build dir:

    curl -fsSL https://s3.amazonaws.com/compiler-explorer/opt/clspv-main-20261124.tar.xz -o BUILD/compiler.tar.xz
    tar -xJf BUILD/compiler.tar.xz -C BUILD --wildcards '*/bin/clspv' '*/bin/clspv-reflection'
    cc -O2 -Wall -Wextra -Werror -fPIC -shared vulkan_cas_runtime.c -lvulkan -o BUILD/libvulkan_cas_runtime.so
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 vulkan_cas_probe.py CORPUS BUILD BUILD/clspv-main-20261124/bin/clspv --rounds 7 --modes dma-scratch --transport sendfile
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 matched_vulkan.py CORPUS BUILD BUILD/clspv-main-20261124/bin/clspv results/vulkan-cas-matched.csv --repeats 5

The C/Python native runtime is a research harness, not a replacement
for the production Rust scheduler. Native Vulkan integration will need
proper Rust-owned memfd/DMA-BUF leases and budgeted allocation accounting.

#### Second Renoir and mixed scheduling

Asus RADV 26.2.6 independently passed the full 33-file manifest corpus
(verified SHA-256 reconstructed from the transferred concatenation).
Identical native helper built via Acer's managed compiler, clspv archive
hash verified on both hosts. Two rotating repeats, two measured runs
each, 20 timed full corpus trials:

| Mode | Wall ms | Process CPU ms | Sender CPU ms |
|---|---:|---:|---:|
| CPU direct memfd sendfile | 62.223 | 62.088 | 59.802 |
| Vulkan native sendmsg | 81.065 | 13.196 | 10.730 |
| Vulkan DMA both sendfile | 80.444 | 12.530 | 9.348 |
| Vulkan DMA output sendfile | 85.541 | 11.339 | 8.306 |
| Vulkan direct objects DMA sendfile | 119.431 | 20.397 | 17.630 |

Native DMA both is 313 MB/s on this host; 79.8% less process CPU
than CPU-only, 29.3% longer wall and 25.6% larger representation.
Transport sender CPU 1.889 ms vs 3.782 ms native sendmsg, with
different allocation and comparable payload. Direct object assembly
not preferred at this load.

`mixed_vulkan.py` partitions whole objects deterministically by size
without selecting on compressibility; separate persistent CPU/GPU
workers have warmed arenas and separate local TCP connections.
CPU-only and mixed trials alternate. Coordinator starts both lanes
with a GO barrier and measures the maximum completion timestamp;
only after all lanes finish does independent verification start.
This avoids verification work contaminating concurrent compute.
Both workers must pass before any measured row is accepted.
Acer 5 pairs per share, Asus 7 pairs per share:

| Host | Actual GPU byte share | CPU-only median wall ms | Mixed median wall ms | CPU-only / mixed CPU ms | Median paired throughput change | Stored bytes change |
|---|---:|---:|---:|---:|---:|---:|
| Acer | 12.4% | 142.68 | 144.94 | 99.19 / 93.04 | +20.0% | +3.56% |
| Acer | 20.7% | 125.47 | 146.66 | 97.93 / 86.24 | -13.8% | +4.83% |
| Acer | 30.0% | 143.38 | 200.75 | 99.36 / 72.54 | -28.5% | +8.07% |
| Acer | 40.0% | 170.53 | 251.94 | 100.03 / 68.65 | -32.3% | +8.94% |
| Asus | 12.4% | 87.22 | 91.30 | 86.69 / 85.45 | +7.7% | +3.56% |
| Asus | 20.7% | 65.69 | 53.19 | 65.45 / 56.72 | +18.7% | +4.83% |
| Asus | 30.0% | 85.85 | 83.28 | 85.60 / 78.53 | +2.2% | +8.07% |
| Asus | 40.0% | 80.91 | 88.27 | 80.65 / 56.77 | -9.2% | +8.94% |

Median of paired ratios is intentionally distinct from the ratio
of medians; highly variable loaded-host performance explains
differences (especially Acer 12.4%). 48 paired full corpus
measurements (96 timed CPU-only/mixed executions) all passed.
Asus 20.7% is promising, not a universal static policy.
Use measured shared CPU/GPU service and bandwidth contention,
size-aware deadlines and CPU headroom. Next work should lower
match-index memory traffic, implement budgeted native Rust DMA-BUF
ownership leases and validate real CAS reader/transport before
production. Test 64 KiB history in mixed workloads to improve ratio.

    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 mixed_vulkan.py CORPUS BUILD BUILD/clspv-main-20261124/bin/clspv results/vulkan-mixed.csv --rounds 7 --fractions 0.1 0.2 0.3 0.4

The compiler executable and native helper remain in the scoped build
directory for continued experimentation; downloaded tarballs and
redundant concatenated corpus/debug fixtures can be discarded.

### Compact predecessor index and entropy geometry (native Vulkan)

Packed 16-bit bucket counters use one 32-bit atomic_add for either
half, with no possible carry: every history domain contains at most
65533 valid 4-byte starting positions. A Blelloch scan over pairs
preserves the original even-bucket count in the low half and scans
pair totals in the high half; scatter increments the two exclusive
prefixes independently. Global bucket ends also stay packed.
Position-only index stores unsigned 16-bit positions and tests exact
input words instead of comparing truncated tags. The two options are
independent. Full-key variant combines bucket bits and a position-
sized tag to retain the complete reversible 32-bit hash; exact
input verification is retained. A dense 14-bit table increases
scan cost and allocation, and was not a useful performance choice.

Other tested options: per-lane chunk scan, fingerprint-first
selection with exact fallback, early short-period repeat filtering,
stride-2/4 sampled index with positional query, separate tiled LDS
query. Early filtering roughly halves query time but doubles build
time on loaded Acer; tag-first, vector and tiled query generally
regress. Sampled index loses match coverage and ratio. Packed positions
alone on Asus: 79.46 ms versus 78.23 ms baseline, same ratio, 10.6 MiB
lower logical reservation; stride-2 75.44 ms but +5.8% stored bytes.
Keep these as experimental controls, not new production defaults.

Final matched Acer (4 trials/profile, same 25.17 MB corpus, canonical
CAS, BLAKE3, DMA-BUF, TCP sendfile, independent verification):

| Profile | Wall ms | CPU ms | Stored MB | Reserved MiB | Build ms | Query ms |
|---|---:|---:|---:|---:|---:|---:|
| 16 KiB / 256 baseline | 119.81 | 11.06 | 11.867 | 270.30 | 23.69 | 31.68 |
| Packed heads+positions / 256 | 111.33 | 11.04 | 11.871 | 259.70 | 18.65 | 32.67 |
| Packed heads+positions / 512 | 109.38 | 10.63 | 11.434 | 257.11 | 11.04 | 32.81 |
| Packed heads+positions / 1024 | 113.83 | 10.80 | 11.209 | 255.81 | 11.09 | 31.23 |
| Unpacked / 1024 | 119.31 | 10.57 | 11.206 | 269.05 | 18.11 | 30.73 |

512-byte packed profile: wall -8.7%, throughput +9.5%, stored -3.65%,
reserved -13.19 MiB, build -53.4%. 1024-byte packed: wall -5.0%,
stored -5.55%, reserved -14.48 MiB. Higher ratio alternate 64 KiB/
1024 B: 10.425 MB (10.3% over CPU Zstd1's 9.451 MB) at 168.72 ms
versus 116.31 ms baseline in preceding Acer sweep. Packed 64 KiB
counters alone regress to 176.22 ms. 32 KiB/1024 gives 10.666 MB
at 163.18 ms. Asus loaded sweep shows large variation; packed heads
+positions/256 256.49 ms versus 307.47 ms baseline, but not a
controlled-clock result. 16 KiB/1024 unpacked 189.47 ms in that
sweep. Prefer compact 512/1024 profiles for subsequent testing;
no fixed universal ratio/latency policy or production activation.

Mixed persistent workers on Acer (7 paired rounds per profile/share):
| Profile | GPU share | CPU-only wall ms | Mixed wall ms | CPU-only / mixed CPU ms | Paired throughput | Stored growth |
|---|---:|---:|---:|---:|---:|---:|
| 16-base | 12.4% | 71.78 | 97.90 | 72.31 / 71.42 | -24.2% | 3.56% |
| 16-base | 20.7% | 63.48 | 62.76 | 63.08 / 56.21 | +1.6% | 4.83% |
| Packed 512 | 12.4% | 63.44 | 57.99 | 63.11 / 60.13 | +10.7% | 2.95% |
| Packed 512 | 20.7% | 63.33 | 60.92 | 63.13 / 56.65 | +3.7% | 3.97% |
| Packed 1024 | 12.4% | 63.96 | 58.28 | 63.45 / 60.55 | +9.7% | 2.65% |
| Packed 1024 | 20.7% | 64.29 | 70.51 | 63.94 / 56.33 | -9.8% | 3.53% |
| 64 KiB | 12.4% | 63.83 | 64.90 | 63.62 / 65.56 | -2.4% | 1.29% |
| 64 KiB | 20.7% | 67.03 | 75.86 | 66.10 / 61.77 | -13.8% | 1.79% |

Median paired ratios are distinct from ratios of medians. These are
conditional gains, not a general throughput guarantee. 176 timed
standalone full corpus runs and 112 timed mixed/CPU runs passed.
Candidate validation: 77,243,099 inspected positions, 720 frames,
20 profiles/backend combinations (18 Vulkan + 2 OpenCL). Every
nonzero distance strictly backward and exact, independent libzstd
decode. Sparse profiles emit fewer matches; no invalid matches.
Full-key geometry requires power-of-two domain and enough bucket
bits. Existing native backend remains research C/Python; actual
production Rust backend, leases and real network remain next.

Reproduce:
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 matched_predecessor_vulkan.py CORPUS BUILD CLSPV results/vulkan-pred-final.csv --repeats 2 --rounds 2 --profiles 16-base 16-heads-pos 16-heads-pos-512 16-heads-pos-1024 16-seg1024
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 mixed_vulkan.py CORPUS BUILD CLSPV results/vulkan-mixed-packed.csv --rounds 7 --fractions 0.1 0.2 --gpu-profile 16-heads-pos-512
    uv run --no-project --with blake3==1.0.11 --python /usr/bin/python3 verify_predecessor.py CORPUS --experimental --vulkan-build BUILD --compiler CLSPV --profiles 16-heads-pos-512 16-heads-pos-1024

Raw timings and candidate checks in results/vulkan-pred-*,
results/vulkan-mixed-*-acer.csv and results/opencl-pred-final-candidates.csv.
