# Packed codec transfers and completion (2026-12-02)

## Method

Baseline: 1403e9b507b84ebb77bb93a7374a5a2af2f00391. Matched candidate: packed CUDA ranges and host notifications, before the final Vulkan fusion and trusted direct-input preparation additions. Managed sccache builds. Corpus: 25,165,824 bytes, SHA256 d610f02802a4b90cfd3c2e72c47a284828f29ed6d710260c0981cc1044ad3999; 123 CAS objects (122 complete, last truncated), identical bytes and object boundaries on both NVIDIA devices. Original sample and manifest remain under the WSL research directory. No payloads or vendor binaries are committed. nvCOMP 5.3.0.16. Warmup checks GPU encode against CPU decode and GPU decode against CPU-produced standard Zstd1. Five timed rounds include host input fill, scheduling, DMA, codec, status checks and output lease release; exclude initial allocation, file reading, complete byte comparison and network/hash work. CPU time is process CPU, including runtime/driver threads. Both systems were under variable fleet load.

## Matched runtime medians

Times in ms per 24 MiB. Each cell is wall / process CPU. Capacity covers all frames for one arena; two arenas split the 858-frame batch.

| GPU | Frame / count / arenas | Encode old | Encode packed | Decode old | Decode packed |
|---|---|---:|---:|---:|---:|
| 2060 | 8 KiB / 3148 / 1 | 157.786 / 10.942 | 155.169 / 8.763 | 22.311 / 7.836 | 20.137 / 3.087 |
| 2060 | 32 KiB / 858 / 1 | 141.230 / 7.255 | 142.023 / 6.317 | 20.919 / 4.109 | 20.380 / 2.517 |
| 2060 | 64 KiB / 478 / 1 | 138.628 / 6.125 | 138.968 / 6.273 | 24.430 / 3.141 | 24.122 / 2.519 |
| 2060 | 256 KiB / 198 / 1 | 113.379 / 6.021 | 114.705 / 6.110 | 33.704 / 2.664 | 33.081 / 2.549 |
| 2060 | 32 KiB / 429 / 2 | 135.210 / 9.641 | 134.955 / 10.231 | 18.844 / 5.187 | 18.455 / 3.774 |
| 3080 WSL | 8 KiB / 3148 / 1 | 29.231 / 24.294 | 26.222 / 9.491 | 13.951 / 11.255 | 11.893 / 4.168 |
| 3080 WSL | 32 KiB / 858 / 1 | 24.136 / 21.429 | 25.943 / 7.253 | 14.118 / 8.445 | 10.285 / 3.313 |
| 3080 WSL | 64 KiB / 478 / 1 | 27.792 / 24.176 | 26.459 / 7.034 | 12.156 / 10.269 | 10.916 / 3.325 |
| 3080 WSL | 256 KiB / 198 / 1 | 48.071 / 47.884 | 47.179 / 6.780 | 13.591 / 13.511 | 13.336 / 2.660 |
| 3080 WSL | 32 KiB / 429 / 2 | 21.582 / 41.972 | 22.268 / 8.162 | 8.330 / 13.359 | 8.860 / 4.011 |

Encoded modeled wire bytes unchanged: 9853281, 9345234, 9251991, 9063535 for 8/32/64/256 KiB respectively. All matched profiles verified. The native Linux driver actually sleeps on blocking events; WSL consumes CPU. Direct packed trusted Zstd6 decode with callbacks on WSL: 32 KiB 5.645 ms wall / 0.382 ms process CPU versus 5.459 / 5.483 for blocking event. Direct measurements exclude runtime bookkeeping, and are not directly comparable with full runtime medians. `packed-*.csv` contains both 32 and 64 KiB measurements.

## Output compaction diagnostic

Fixed-size frames, same 24 MiB contiguous payload, separate from object-boundary runtime test. NVRTC compiles a bounded prefix scan and parallel copy, transfers actual packed output. Independently CPU-decodes every frame for all three variants. At 8 KiB, RTX3080 scatter 16.801 / 1.972 ms, packed 15.589 / 0.846 ms, padded 15.438 / 0.620 ms; packing kernel 0.041 ms. RTX2060 scatter 151.100 / 3.420 ms, packed 148.165 / 1.074 ms, padded 151.497 / 0.688 ms; kernel 0.715 ms. Packed bytes 9852672 vs padded 25214976. For 32–256 KiB, compaction gains are smaller and sometimes negative; retain exact scatter as production default. Packing would require extra device storage. See `pack-output.csv` for every profile. Diagnostic harnesses are retained on Acer at /home/jan/research/gpu-coprocessing-rs/20261202-packed-codec (outside the Rust repository, per Python policy). From that directory they can be rerun with `uv run --no-project --python 3.12 pack-output.py /path/to/libnvcomp.so /path/to/cas24.bin /path/to/output`; `decode-wait.py` takes same arguments and expects adjacent manifest.json. The shared `compare.py` is the earlier matched driver diagnostic and supplies its FFI setup. No GPU toolkit build is required, but packing needs NVRTC.

## Renoir

vkdeflate v0.4.0, c30baf9677d8e6d6843254a10fd2a58f6db59256. Wave64, wave32 unsupported. CPU-generated GDeflate level 6, 9,221,212 bytes. Three alternating series of `gdz -gpu -nocpu -ref cas24.bin -rounds 7 -warm 2 -wave64`, all exact output verified. Median best-round kernel/end-to-end ms: default 65.91/76.38, root8 56.72/64.30, root10 52.30/64.06, droot6 59.02/70.46, ring256 53.28/61.69. GPU clock and memory contention vary with concurrent builds; first default kernel sweep reached 12.499 ms but that is not sustained. No reliable default change established. This is a GDeflate decoder, not a portable Zstd encoder or decoder. Native Vulkan multi-record chain smoke passed on Renoir and Asus integrated/discrete devices; final release native CUDA smoke also passed on Asus. Do not equate GDeflate kernel throughput with NVIDIA full Zstd runtime throughput.

## Scope

Production changes: packed aligned ranges, contiguous DMA, direct trusted decode input, per-slot CUDA host callback with event/error validation, single Vulkan command buffer with memory barriers and timeline dependencies. No changes to sccache deployment or CAS framing. Still need bounded portable decoder and GPU compressor, adaptive batching and output compaction, and integration measurements under realistic cache/network load. Raw results preserved below by device.
