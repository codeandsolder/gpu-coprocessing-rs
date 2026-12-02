# Fused direct mapped-host compression output — 2026-12-02

Candidate 805550f. Same release executable on native Linux RTX2060 Max-Q (driver 615.78.08) and WSL RTX3080 (driver 591.86), nvCOMP 5.3.0.16. Managed sccache build on Asus, then verified SentinelX host-to-host transfer to the WSL service account's private upload workspace. Binary SHA256 816236154f9c2681b4f7e64f85d0f2ea0949fea25cdc23615045ee8e6ddf1daf. No Windows command or elevated access needed.

The direct mapped path compacts from device encoded slots into the pinned host mirror of the consumed plain input; it does not allocate another buffer. The CUDA host alias is validated when building the arena. Only status/size metadata is downloaded; read-only HostAccess::ReadHost publishes the already initialized host mirror after the one native fence. The previous compact path uses device-local stores and a second exact DMA/fence. Both retain identical status, alignment, capacity and frame checks. The stored Zstd bytes are not changed. Default scatter remains for caller-selected measured policy; neither vendor API nor CAS format changes.

## Matched bulk experiment

Same 31 toolchain prefixes as the reused-compaction experiment, 22,561,182 bytes; concatenated SHA256 9a1153ecac3980a42cd01500743e5eb7a8208b03440e86329620f3ae5cd4cfd8. Five rounds per configuration, independent CPU Zstd cross-verification outside timing. One nominal 24 MiB arena or two nominal 12 MiB arenas. Timings include host input fill, runtime scheduling, kernel, transfers and lease release, excluding file IO and full validation. Current fleet load varies. All measurements use identical executable and input; this is not a comparison of the old PR #6 binary.

| GPU | Frame KiB | Scatter MB/s | Compact MB/s | Mapped MB/s | Compact CPU ms | Mapped CPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX2060 | 8 | 166.79 | 168.72 | 170.20 | 6.207 | 5.342 |
| RTX2060 | 32 | 186.75 | 187.56 | 187.06 | 4.275 | 4.208 |
| RTX2060 | 64 | 189.66 | 190.57 | 191.54 | 5.485 | 5.337 |
| RTX2060 | 256 | 151.55 | 150.42 | 150.96 | 4.926 | 4.596 |
| RTX3080 | 8 | 1129.70 | 1229.76 | 1281.23 | 5.691 | 4.837 |
| RTX3080 | 32 | 1223.56 | 1246.89 | 1340.77 | 4.949 | 4.080 |
| RTX3080 | 64 | 1044.55 | 1049.80 | 1083.58 | 4.528 | 3.835 |
| RTX3080 | 256 | 293.04 | 292.92 | 303.78 | 5.744 | 5.269 |

RTX3080 two arenas 8 KiB encode compact 1390.01 → mapped 1493.82 MB/s, 32 KiB 1212.05 → 1225.88, 64 KiB 730.66 → 780.88, 256 KiB 219.86 → 227.08. RTX2060 two arenas unchanged within ~2.1%. Decode path is identical; decode variation is timing noise. Pinned and device reservations identical between compact and mapped; e.g. RTX3080 32 KiB one arena: 25.212 MB pinned, 329.040 MB device. Scatter requires another encoded-sized pinned mirror. All 20 matched bulk configurations on each GPU passed independent cross-verification.

## Small-batch round-trip cost

300 deterministic random/repeated objects, each 1–8192 bytes. Seed 631; first 60 lengths cycle 1,15,16,17,31,32,33,255,256,257,4095,4096,4097,8191,8192; other lengths uniformly random 1–8192. Odd objects random bytes, even constant byte i mod 256. One arena, 8 KiB frame limit; five timed rounds. Median full-corpus wall time divided by ceil(300/capacity), i.e. mean per batch within the median round; includes all host and codec overhead, not individual latency percentiles.

| GPU | Batch frames | Scatter us/batch | Compact us/batch | Mapped us/batch |
| --- | ---: | ---: | ---: | ---: |
| RTX2060 | 1 | 491.09 | 502.14 | 489.57 |
| RTX2060 | 4 | 916.29 | 900.01 | 887.96 |
| RTX2060 | 16 | 1241.53 | 1175.74 | 1139.00 |
| RTX2060 | 64 | 1919.60 | 1809.20 | 1791.40 |
| RTX2060 | 256 | 3770.50 | 3512.00 | 3608.00 |
| RTX3080 | 1 | 2818.25 | 2808.11 | 1618.27 |
| RTX3080 | 4 | 3144.64 | 2852.23 | 1841.93 |
| RTX3080 | 16 | 2987.00 | 2738.84 | 1590.21 |
| RTX3080 | 64 | 2932.00 | 3094.40 | 1651.80 |
| RTX3080 | 256 | 3147.00 | 3146.50 | 1624.00 |

Mapped eliminates one host completion round trip; WSL 35.4–48.4% less average batch wall time versus compact, and less process CPU in all small profiles. Native Linux encode throughput mostly unchanged, but CPU cost often decreases. CPU codec remains preferable for many individual low-latency inputs; these are GPU mode comparisons, not proof of a universal GPU crossover. Keep explicit mode choice until application admission policy is measured. All 15 small-batch profiles per device verified. Seven bidirectional boundary capacities 31/32/33/255/256/257/300 with two arenas passed on both GPUs, including multiple simultaneous fences where there were enough batches. No Vulkan changes to codec algorithms.

## Reproduction

Build `cargo build --release --locked -p gpu-coprocessing-nvcomp --example codec-bench --target-dir <managed-build-dir>`. Use the 31 verified objects from the previous experiment (excluding absent cargo-miri and miri). Run `codec-bench <libnvcomp.so.5> <corpus-dir> <frame-bytes> <capacity> <arenas> 5 encode mapped` or `compact`/`scatter`. For both-direction tests use `both` and half the capacity with two arenas. Raw CSV and verification logs are preserved by GPU in this directory. No vendor binaries, corpus contents or build outputs are committed.
