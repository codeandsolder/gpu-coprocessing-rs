# GPU-native output compaction and Wyse validation — 2026-12-02

Implementation tested: 3791371bab8f7ff7ce52f036a077b8754b764716. All 20 workspace tests, strict Clippy and protected architecture checks passed. The same release codec benchmark binary ran on RTX2060 and RTX3080 WSL (SHA256 7ce3fca081e18061ccf6c9dd8d2a904c093fd976f8175f346502837f46c68cda). nvCOMP 5.3.0.16; optional output compaction uses driver-loaded PTX, reuses codec scratch for prefix offsets, and accounts for additional output allocation in both host and device budgets. No wire-format change.

## Matched public artifact sample

33 Rust nightly-2026-11-26 toolchain artifact prefixes, 25,165,824 bytes, concatenated SHA256 376fbdf8ff68b7224d226b147159469ff4ea078c48a124691927796a8bfe2482. Object names, sizes and hashes in manifest. NVIDIA benchmarks frame each object independently; vkdeflate and CPU CLI use concatenated input. This is a new sample, not the previous CAS corpus. Five timed rounds per NVIDIA profile, independent warmup verification, in-memory runtime including scheduling and transfers. CPU seconds are process CPU, not wall time. Timings depend on fleet load.

| GPU | Frame KiB | Scatter MB/s | Compact MB/s | Scatter CPU ms | Compact CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX2060 | 8 | 134.1 | 144.6 | 14.249 | 9.753 |
| RTX2060 | 32 | 164.5 | 175.6 | 9.730 | 8.540 |
| RTX2060 | 64 | 177.0 | 178.5 | 7.197 | 6.256 |
| RTX2060 | 256 | 218.2 | 207.6 | 6.141 | 8.243 |
| RTX3080 WSL | 8 | 1085.8 | 1282.9 | 8.535 | 5.888 |
| RTX3080 WSL | 32 | 1242.4 | 1322.7 | 5.327 | 4.182 |
| RTX3080 WSL | 64 | 1119.2 | 1110.7 | 4.482 | 4.587 |
| RTX3080 WSL | 256 | 550.5 | 565.6 | 5.174 | 4.747 |

Compaction preserves encoded lengths and wire bytes; extra allocation is 25,313,472 bytes each of pinned and device memory for 8 KiB geometry. Keep scatter as default and select compaction according to workload/device measurements. RTX2060 favors larger encoding frames; RTX3080 favors 32 KiB here. Decode is unchanged by compaction; measured decode variations are run-to-run noise. RTX3080 32 KiB decode 3.25–3.41 GB/s; RTX2060 32 KiB 1.11–1.17 GB/s. Boundary suite: 300 random/repeated objects, lengths from 1 through 8192, capacities 31/32/33/255/256/257/300 with two arenas; all independent encode/decode checks passed on both NVIDIA devices.

## Portable validation

Wyse: Celeron N4100, UHD600 Gemini Lake (8086:3185), Mesa 26.2.6-arch1.1, Vulkan 1.4.354 device API. Signed Arch Vulkan packages installed without system upgrade. One native queue, subgroup sizes 8–32, timeline semaphores, external host import, storageBuffer8BitAccess and shaderInt8. Native Vulkan smoke passed all tested slot counts 1–4 (96 MiB checked pipeline, 6.95–7.04 s including host validation, not raw GPU copy bandwidth). No slot scaling.

vkdeflate v0.4.0, c30baf9677d8e6d6843254a10fd2a58f6db59256: Intel wave32 GDeflate level 6 kernel 1759.90 ms, end-to-end 1925.42 ms (~13 MB/s), CPU reference 394.2 ms (~64 MB/s). Level 1 similar. Wave64 unsupported; tuning sweep timed out after completed default/root8/root10 runs, which verified successfully. CPU Zstd1 CLI on same sample: 32 KiB blocks 174.5 MB/s encode / 408.3 MB/s decode; 256 KiB blocks 172.4 / 476.2 MB/s. GDeflate and Zstd are distinct formats. Do not select this GPU for current codec. Renoir wave64 same GDeflate level 6 stream: default 496 MB/s end-to-end; root8 553; root10 473; ring256 362. All verified; no robust tuning change. These measurements do not establish a portable GPU Zstd implementation.

Next: memory-efficient compaction/readback, measured admission policy, bounded portable decoder and native ARM validation. No sccache production codec deployment.
