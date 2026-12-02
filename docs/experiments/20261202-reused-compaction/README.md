# Reused compaction arenas — 2026-12-02

Matched baseline 3c3abc6 (PR #5) versus codec candidate c4073f2. Both release builds used the managed sccache toolchain. RTX 2060 Max-Q, native Linux, nvCOMP 5.3.0.16. Same 31 hash-verified prefixes (22,561,182 bytes) from the previous toolchain24 manifest, omitting cargo-miri and miri because they are absent on Asus. Each object is framed independently. `sample.json` records concatenated input and binary hashes. Five timed rounds per configuration, independent CPU Zstd cross-verification during warmup; timings include runtime/IO-buffer copy/DMA/codec/lease overhead but not disk IO. One arena, nominal capacity 24 MiB. GPU throughput refers to raw bytes; pinned and device bytes are runtime logical reservation, not process RSS or driver-internal allocation. CSV and logs retained alongside this report.

| Workload | Frame KiB | Pinned old/new MB | Device old/new MB | Encode old/new MB/s | Decode old/new MB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encode | 8 | 75.731 / 25.350 | 190.790 / 165.624 | 167.56 / 166.28 | — |
| Encode | 32 | 75.556 / 25.212 | 221.380 / 196.214 | 183.76 / 184.05 | — |
| Encode | 256 | 75.508 / 25.173 | 262.586 / 237.420 | 156.14 / 157.16 | — |
| Both | 8 | 75.731 / 50.565 | 220.938 / 195.772 | 168.55 / 166.81 | 1296.32 / 1283.12 |
| Both | 32 | 75.556 / 50.390 | 221.380 / 196.214 | 184.58 / 181.07 | 1213.82 / 1193.33 |
| Both | 256 | 75.508 / 50.342 | 262.586 / 237.420 | 150.44 / 149.30 | 516.43 / 522.49 |

Encode-only compaction uses 66.5%–66.7% less pinned memory, both-direction compaction 33.2%–33.3% less, and both save exactly 25,165,824 device bytes per arena. The plain allocation is grown to max(plain extent, encoded extent) and is reused only after the ordered vendor encode finishes. Encoded slots are device-only in encode-only compact mode, so no pinned mirror is needed. The existing codec scratch is reused for prefix offsets. No change to CUDA kernels, Zstd frames, transfer lengths, result geometry, or status validation. Median throughput changes within 2%; no speedup claimed. Same encoded sizes in all matched profiles. Default scatter remains unchanged. Compact still uses a second exact DMA after reading lengths; direct mapped output and GPU-side adaptive policy remain future experiments.

Boundary suite: 300 random/repeated objects; 1–8192 bytes, including values around 16-, 32-, 256- and 4096-byte boundaries. Two arenas, each capacity 31, 32, 33, 255, 256, 257 or 300. All independent cross-verifications passed for encode and decode; all cases except 300 used two simultaneous in-flight fences. RTX 3080 was not rerun for this change; no change to Vulkan or portable decoder.

During repeated managed tests, the shared runtime exposed a race: rejection after lane poisoning notified the observer before destroying captured callbacks/leases, allowing immediate shutdown to overtake a late release. Drop both rejected native callbacks and rejected synchronous work before publishing completion. A wake-time witness regression checks the callback's destructor has completed when the error is published, avoiding reliance on OS scheduling to reproduce the race.
