# Physical-device-aware frame admission — 2026-12-05

## Implementation

`Worker::placement` is now explicit `Placement::Cpu` or `Placement::Gpu { device, shared }`. The ordinary profile is exclusive service; `shared` indexes calibrated two-, three-, ... arena concurrency levels. IDs are caller-defined contention domains within one executor. Independent devices use different IDs. Missing level or geometry forbids overlap rather than extrapolating; service is the maximum of the estimates from all levels up to the requested concurrency. Different arenas on the same device may have different geometry/profile coverage.

For every proposed overlap, the executor reevaluates all assigned/running batches in that domain using the new shared profile, retaining peak admitted parallelism and the earliest of their original CPU-projected completion or deadline. An overlap is rejected if it would predict an existing batch finishing beyond that bound. The predicted service and peak overlap are committed under the same queue lock as assignment. These are service-time estimates, not hard guarantees; partial overlap and external device load are not perfectly modeled. Solo completions train only the exclusive profile; shared completions can raise their peak-concurrency estimate but do not lower a full-sharing calibration based on a possibly partial overlap. Failed GPU batches are explicitly marked CPU-only before requeueing, not retried on a sibling arena. `shared_gpu_batches` and `peak_gpu_parallelism` expose admitted overlap (including assigned work). The final fast path avoids contention scans for prompt CPU work and avoids CPU projection when no GPU is eligible.

## Matched hardware experiment

Candidate a91f6e9, release binary SHA256 d50e6422da6dc26866ee0a38a73f522a2c079dd41b24330fb78b7e000d4fb894 on both GPUs, managed sccache build. Same 31 hash-verified toolchain prefixes, 22,561,182 bytes; nvCOMP 5.3.0.16, two mapped-output arenas, native Linux RTX2060 Event and RTX3080 WSL Query 10–200 us. Policy 1 intentionally labels each arena an independent device and uses a solo calibration (former model); policy 0 labels both as one device and calibrates levels 1 and 2. Two passes reversing policy order; five timed CPU/mixed rounds in alternating order per pass. All 40 profiles independently verified, 400 measured corpus executions plus warmups/calibration. Final changes include regression tests, lint cleanup and faster review/CPU fast paths. Compare CPU and mixed within each profile: concurrent fleet load causes large differences in CPU baseline between policies, so do not claim a controlled absolute old/new speedup.

Median ten rounds per mode; wall/process CPU ms for complete corpus; change is mixed wall reduction relative to that profile's paired CPU baseline. Negative means regression.

| GPU / frame / CPU workers / policy | CPU wall | Mixed wall | Change | CPU process | Mixed process | GPU frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX2060 / 256 KiB / 1 / independent | 127.340 | 90.559 | 28.88% | 107.651 | 81.698 | 38.5 |
| RTX2060 / 256 KiB / 1 / grouped | 62.906 | 57.757 | 8.19% | 70.648 | 64.938 | 17 |
| RTX2060 / 256 KiB / 4 / independent | 26.021 | 23.214 | 10.79% | 96.926 | 88.593 | 8 |
| RTX2060 / 256 KiB / 4 / grouped | 49.968 | 49.581 | 0.77% | 116.942 | 114.431 | 11 |
| RTX2060 / 8 KiB / 1 / independent | 72.436 | 47.370 | 34.60% | 82.132 | 62.606 | 1024 |
| RTX2060 / 8 KiB / 1 / grouped | 71.498 | 52.465 | 26.62% | 82.966 | 66.621 | 880.5 |
| RTX3080 / 256 KiB / 1 / independent | 64.368 | 73.652 | -14.42% | 72.247 | 64.392 | 29.5 |
| RTX3080 / 256 KiB / 1 / grouped | 77.630 | 64.452 | 16.97% | 85.966 | 80.750 | 23 |
| RTX3080 / 256 KiB / 4 / independent | 20.456 | 19.837 | 3.03% | 80.911 | 83.340 | 10 |
| RTX3080 / 256 KiB / 4 / grouped | 24.212 | 22.657 | 6.42% | 91.350 | 84.323 | 7.5 |
| RTX3080 / 8 KiB / 1 / independent | 160.417 | 34.924 | 78.23% | 184.570 | 60.356 | 2253 |
| RTX3080 / 8 KiB / 1 / grouped | 154.908 | 37.743 | 75.63% | 179.262 | 61.138 | 2106 |

Grouped canonical one-worker median frame p95 54.723→50.685 ms RTX2060 and 67.634→57.799 ms RTX3080. Grouped 20 ms overloaded deadline profile median late frames 63→55 RTX2060 and 73→63 RTX3080; no hard deadline guarantee. Shallow eight single-frame producers, four CPU workers, 8 KiB: both policies leave the GPU idle. Grouped RTX2060 wall 49.161→52.005 ms and p95 145→183 us; grouped WSL wall 81.748→77.850 ms and p95 296→232 us. Differences depend on load and scheduling, not GPU computation in those profiles. Deep 8 KiB grouped mode offloads fewer frames and is somewhat slower than the independent approximation. Adopt the real topology model for correctness of admission and bounded uncalibrated overlap, not as a universal throughput improvement. Preserve explicit group IDs and calibrated profiles; no production CAS integration or format change.

Reproduce: `cargo build --release --locked -p gpu-coprocessing-nvcomp --example codec-dispatch-bench --target-dir <managed-build-dir>`. Run `codec-dispatch-bench <libnvcomp.so.5> <corpus-dir> 262144 96 1 2 4 32 5 0 event 0` (native; use `query` on WSL). Final argument 0 (default) represents one physical GPU with measured concurrency profiles, 1 or 2 intentionally compare an independent-arena approximation initialized with solo or shared calibration respectively. For parallel CPU use 4 workers; deadline test 20 ms; small deep bursts 8192/1536/1/2/4/512/5/0; shallow 8192/1536/4/2/8/1/5/0. Benchmark corpus and vendor library not bundled. All raw CSVs and calibration logs below.

## Final release smoke tests

Final source 4a0bfa3 (subsequent commits are evidence/documentation), managed release binary SHA256 46b852d85f3aceec179d1a3047861770700243724414d88ed5f18e93a8305faf. Both GPUs completed grouped canonical 256 KiB and shallow eight-producer 8 KiB runs, with two alternating timed rounds per mode and complete independent verification. Raw evidence in each device's `final/` directory. Canonical native mixed 99.665/104.185 ms vs CPU 137.274/202.636 ms; WSL mixed 82.299/74.011 ms vs CPU 65.880/92.188 ms. This short smoke validates final behavior, not a statistically robust replacement for the full sweep. Shallow profiles never dispatch GPU frames. Peak admitted canonical group parallelism reached two on both GPUs.
