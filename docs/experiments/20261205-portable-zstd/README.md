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
