# nvCOMP adapter and fused submission — 2026-12-02

## Corpus and method

Asus RTX 2060 Max-Q, CUDA 13, nvCOMP 5.3.0.16 (vendor archive SHA-256
2c36f5af63c37e4afe13d14f912e84130e6a05f07b066547b3e028c4ca54c866).
Read-only export of 431 surviving objects from the prior 436-object
sample, exact size and SHA-256 matched to
`/home/jan/research/sccache-deduplicated/wire-compression-20261201/asus/samples.csv`.
Five evicted objects, zero changed, 216,613,683 raw bytes. No payloads
committed. 1,137 independent 256 KiB frames or 3,594 independent 64 KiB
frames, preserving object boundaries.

The optimized managed Rust example creates persistent arenas outside the
timed interval. The CPU reference uses libzstd.so.1, reused compression and
decompression contexts, level 1. CPU-compressed frames are produced before
GPU decode. Independent CPU decode validates all GPU output frames; GPU
decode compares every byte against the reference plaintext before each
timed series. Timed runs include host input copying into pinned memory,
runtime scheduling, exact DMA, codec kernels, metadata/status checking,
output mapping and release, but exclude corpus read, reference frame
generation, arena construction and full byte comparison. CPU time is
CLOCK_PROCESS_CPUTIME_ID, including driver and runtime helper threads.
Three rounds per profile, alternating CPU and GPU; other fleet builds
were active. Not a controlled peak GPU bandwidth measurement, not
request-weighted traffic, and not a production end-to-end network benchmark.

Modeled wire bytes = sum of min(encoded bytes, raw bytes) + 8 per frame +
32 per object. Raw bypass and network I/O are not executed in this harness;
the adapter downloads complete actual compressed frames, never padded slots.

## Intermediate measurements

All profiles passed complete independent encode/decode validation.
Median logical MB/s (decimal), process CPU milliseconds.

| Profile (frame / frames / slots) | CPU enc MB/s | GPU enc MB/s | CPU dec MB/s | GPU dec MB/s | CPU/GPU enc CPU ms | CPU/GPU dec CPU ms |
|---|---:|---:|---:|---:|---:|---:|
| Initial unfused 256K/96/2 | 297.8 | 259.2 | 557.7 | 1090.8 | 694.188 / 71.806 | 307.908 / 27.653 |
| Fused 256K/96/1 | 266.8 | 202.2 | 621.2 | 604.9 | 768.354 / 57.800 | 303.538 / 26.922 |
| Fused 256K/96/2 | 334.4 | 260.2 | 742.4 | 1135.3 | 640.078 / 67.690 | 264.029 / 18.852 |
| Fused 64K/384/2 | 361.3 | 204.8 | 959.5 | 1845.5 | 592.801 / 56.821 | 211.646 / 22.326 |
| Fused 64K/96/2 | 405.1 | 243.4 | 921.0 | 915.0 | 519.106 / 75.934 | 222.401 / 35.785 |

Exact modeled wire bytes: 256K CPU 71,332,529; GPU 68,619,343.
64K CPU 73,073,264; GPU 70,549,713. The 256K GPU encoding is 3.80%
smaller than the same frame CPU encoding and uses 89.4% less process
CPU in the fused two-slot series. Trusted decoding uses 92.9% less
process CPU. The 64K large-batch decode reaches 1.846 GB/s, but 64K
encoding is slower and creates 2.81% more wire bytes than 256K GPU
encoding. Retain the current CAS framing for initial integration.
These are separately timed series under variable host load: do not
infer a precise causal improvement from small timing differences.

## Workspace measurements and design

Vendor scratch queries on the actual RTX 2060:

| Frame bytes | Frames | Encode scratch bytes | Decode scratch bytes (before 1.5x margin) |
|---:|---:|---:|---:|
| 262144 | 96 | 187078343 | 76829184 |
| 65536 | 384 | 187078343 | 78160896 |
| 65536 | 96 | 156382439 | 19540224 |
| 262144 | 16 | 152971783 | 12804864 |
| 65536 | 16 | 147855799 | 3256704 |

Fused bidirectional 256K/96/2: 100,677,888 pinned host bytes,
474,834,574 device bytes. 64K/384/2: 100,709,376 host,
474,866,062 device bytes. 64K/96/2: 25,177,344 host,
337,942,222 device bytes. The large fixed encoder scratch cost motivates
dedicated decode-only arenas; the final API supports selecting the
workload. Codec scratch is charged as device-only storage, not a hidden
external allocation. Vendor-internal driver/library overhead is separate
from explicit runtime allocation accounting.

## Reproduce

```sh
cargo build --locked --release --workspace --all-features --examples \
  -Z unstable-options --artifact-dir .scratch/bin
.scratch/bin/codec-bench /absolute/path/libnvcomp.so.5 /path/to/verified/raw/blobs 262144 96 2 3 both
.scratch/bin/codec-bench /absolute/path/libnvcomp.so.5 /path/to/verified/raw/blobs 65536 384 2 3 decode
```

The directory contains raw benchmark CSV and verification logs. The
input directory contains only .bin files for sample objects. Use trusted
local corpus inputs. No untrusted compressed bytes reach nvCOMP.
