# Shared GPU service calibration — 2026-12-05

The dispatcher previously calibrated each GPU arena alone, although multiple workers share the same physical GPU. The benchmark now takes an optional final calibration-parallelism argument (1 through configured GPU arenas), allowing measurement under concurrent service without altering the codec or wire format. Each sample has one warmup and nine timed rounds, with a synchronized start for concurrent arenas, each arena's own service time and independent CPU decode verification. The process CPU column measures the entire concurrent calibration round, including host thread setup, not an individual lane. The CPU profile remains single-context median, GPU profile p90 order statistic across all individual arena observations. Both execution modes in every benchmark still use the same persistent workers and same number of GPU arenas; only the initial measured service profile differs. EWMA adaptation remains unchanged.

Candidate b816f0f, SHA256 847504983f94159a5aed9c42967981cd7373e4ad007ec2e194ef93005e4bc8d9 on both GPUs. Same 31 hash-verified toolchain prefixes, 22,561,182 bytes, nvCOMP 5.3.0.16, direct mapped output. Two nominal 24 MiB arenas, native RTX2060 Event and RTX3080 WSL Query 10–200 us. Two passes reversing calibration order, five measured CPU/mixed rounds per pass, alternating execution order. All 32 profiles independently verified, 320 measured corpus executions, plus warmups and calibration. Fleet load differed across runs; compare against the paired CPU baseline, not solely absolute timings across calibration policies.

## Measured shared-resource cost

Median of the per-pass p90 order statistics, 256 KiB frames, one CPU worker benchmark profile (calibration itself runs GPU arenas alone or simultaneously). Milliseconds per arena batch:

| Frames | RTX2060 solo | RTX2060 shared | RTX3080 solo | RTX3080 shared |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 31.499 | 35.840 | 25.160 | 47.508 |
| 4 | 38.001 | 49.537 | 29.946 | 62.465 |
| 16 | 59.579 | 74.005 | 38.512 | 70.081 |
| 32 | 74.599 | 96.251 | 41.005 | 73.971 |
| 64 | 101.125 | 175.530 | 45.987 | 85.046 |
| 96 | 147.211 | 242.384 | 48.832 | 90.745 |

Concurrent batches can take 1.65–1.86x longer at 96-frame geometry; on WSL even one-frame batches see substantial contention. Shared p90 is not a hard bound; samples use the same geometry per arena, not every heterogeneous overlap. A single uniform profile cannot describe both idle and shared service accurately.

## Dispatcher comparisons

Median of ten measured rounds per mode across the two passes, wall/process CPU ms for complete 22.56 MB corpus. GPU count is median frames offloaded.

| GPU / frame / CPU workers / calibration | CPU wall | Mixed wall | CPU process | Mixed process | GPU count |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX2060 / 256 KiB / 1 / solo | 105.116 | 86.500 | 109.507 | 79.567 | 31 |
| RTX2060 / 256 KiB / 1 / shared | 80.578 | 80.612 | 84.437 | 82.768 | 35.5 |
| RTX2060 / 256 KiB / 4 / solo | 23.181 | 25.070 | 93.728 | 94.343 | 8.5 |
| RTX2060 / 256 KiB / 4 / shared | 23.428 | 26.572 | 92.791 | 87.339 | 6.5 |
| RTX2060 / 8 KiB / 1 / solo | 85.124 | 53.695 | 96.926 | 70.072 | 1093.5 |
| RTX2060 / 8 KiB / 1 / shared | 135.373 | 66.080 | 141.107 | 85.646 | 1341.5 |
| RTX3080 / 256 KiB / 1 / solo | 60.119 | 67.111 | 67.523 | 61.204 | 31.5 |
| RTX3080 / 256 KiB / 1 / shared | 61.629 | 59.846 | 68.807 | 73.486 | 15 |
| RTX3080 / 256 KiB / 4 / solo | 17.686 | 17.742 | 71.054 | 75.173 | 8.5 |
| RTX3080 / 256 KiB / 4 / shared | 19.435 | 16.641 | 78.039 | 69.187 | 6 |
| RTX3080 / 8 KiB / 1 / solo | 167.922 | 34.941 | 199.627 | 60.368 | 2285 |
| RTX3080 / 8 KiB / 1 / shared | 169.285 | 38.795 | 197.713 | 71.375 | 2187 |

WSL canonical solo calibration regressed one-worker mixed wall by 11.6%; shared calibration improved paired wall by 2.9% but increased process CPU. Four-worker shared calibration improved paired wall by 14.4%, with fewer frames offloaded. RTX2060 results vary with fleet load and do not support forcing shared calibration everywhere. 20 ms overloaded deadline profile median late frames: RTX2060 solo 78→71.5, shared 75→66.5; WSL solo 72→62.5, shared 74→66. These are not deadline guarantees.

## Canonical frame distribution and next design

Existing read-only 2026-12-02 CAS sample manifest on Asus (`/home/jan/research/sccache-deduplicated/cas-storage-20261202/manifest.json`), 682 objects, 258,107,710 bytes, implies 1,530 canonical frames: 848 full 256 KiB frames (222,298,112 bytes, 86.1% of bytes), 682 tails (35,809,598 bytes, 13.9%). Tails at most 128 KiB account for 576 frames (37.6% of count), 15,297,401 bytes (5.9% of bytes). Counts by upper size bucket: 8 KiB 301; 32 KiB 109; 64 KiB 70; 128 KiB 96; 256 KiB 954 (includes 106 larger tails). Live scheduler blob paths now reject read access for benchmark account; no permission change or attempted bypass. This is historical manifest metadata, not current live traffic or an actual replay of that corpus.

Next implement a measured shared-resource admission model: distinguish solo/exclusive and calibrated shared GPU service; don't let a solo observation erase a saturated calibration or permit overlapping work to invalidate an admitted deadline. Keep independent physical devices separate. Measure on real CAS traces before deployment. Dedicated small-frame arenas may improve tail latency, but full canonical frames dominate bulk bytes; no wire format change justified from these measurements. The actual maximum experiment separately found only modest gains and is not adopted.

## Reproduction

`cargo build --release --locked -p gpu-coprocessing-nvcomp --example codec-dispatch-bench --target-dir <managed-build-dir>`.

`codec-dispatch-bench <libnvcomp.so.5> <corpus-dir> 262144 96 1 2 4 32 5 0 event 1` versus final argument `2` (native; use `query` on WSL). CPU-worker count 4 for parallel CPU, deadline argument 20 for overloaded deadline profile; 8192/1536/1/2/4/512/5/0 for small-frame deep bursts. Final argument 1 calibrates solo, 2 calibrates both GPU arenas. Raw CSV and calibration logs below.
