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
