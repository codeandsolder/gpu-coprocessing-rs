# Mixed CPU/GPU codec admission — 2026-12-02

## Implementation and experiment

Generic process-shared encode dispatcher, with persistent worker-local CPU contexts and GPU arenas, atomic bounded admission of owned independent frames, futures in submission order, raw bypass, CPU replay on GPU failure, and exact per-frame timing. No CAS-specific framing or dependencies on a CPU codec or GPU SDK in the dispatcher. CPU-only operation is supported. Input bounds include queued, assigned and executing frames; result ownership transfers to the completion and callers bound their outstanding results separately. The nvCOMP adapter implements the encoder trait. Arbitrary compressed input is not routed to nvCOMP.

Measured service profiles cover frame counts and maximum frame lengths; a CPU-only queue simulation tests whether GPU work can finish earlier than CPU and meet each frame's deadline. Later frames can be offloaded while CPU handles urgent prefixes. Exact observations update an EWMA; smaller observations can raise but not lower the covering estimate. A deadline is a best-effort scheduling target, not a real-time guarantee. Reviews are driven by arrivals, GPU retirement, and measured CPU slowdown; geometric queue growth or a measured service interval bounds repeated reviews. Only assigned workers and one review waiter are notified. No batch dwell is imposed on idle CPU work.

Same 31 verified toolchain prefixes as previous experiments, 22,561,182 bytes. Native Linux RTX2060 Max-Q uses blocking event waits; RTX3080 WSL uses 10–200 us adaptive queries. nvCOMP 5.3.0.16, direct mapped output. CPU reference uses libzstd level 1 with persistent contexts. Two GPU arenas of nominal 24 MiB raw capacity each. Four producers submit bounded bursts of 32/128/512 frames for 256/32/8 KiB respectively, or eight producers each submit one frame for the shallow test. Each profile warms up and independently CPU-verifies every compressed frame and compares raw frames, then runs five measured rounds per mode; CPU/mixed order alternates in the final two stages. Results include owned input copies, dispatch, encoding, transfers, output copy and completion receipt; verification is outside timing. CPU process time includes worker threads. Wire byte counts include 8 bytes per frame, exclude fixed blob headers. The 8 and 32 KiB sizes are experimental, not compatible changes to the current canonical 256 KiB CAS framing.

Raw logs and CSVs record four development stages: initial 25b8de4 (SHA256 a14c53c8bcfe8413be1ec3ad0d861872a9c1329ebcb5710448d7a9f84c404155); optimized 1f3d20a (85e17c36f925a978402d64687db6f1475d7402d3baa65474f6a82b2fb45e301e); alternating ffa27d1 (1c9cdc59ce59c7ad8ebd83af8aaa76aba9441adf18aae7ae543caeff86334e0a); targeted f7dc0e9 (6222828aeaf2433f857672fa133e2c535bf938c4940671a38e0adfefb8f132d2). Same release binary on both GPUs per stage, built via managed sccache and hash-verified on transfer. 62 profiles in total across stages/devices; each profile contains CPU-only and mixed comparisons. All completed and independently verified. Host load varied substantially, so compare paired modes within each stage, not absolute times across stages.

## Final targeted-wakeup stage

Median of five rounds per mode. Wall/process CPU ms for complete corpus; p95 is median of per-round frame latency p95. Frames offloaded is median of mixed rounds.

| GPU / frame / CPU workers | CPU wall | Mixed wall | CPU process | Mixed process | CPU p95 | Mixed p95 | GPU frames |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX2060 / 256 KiB / 1 | 143.436 | 108.412 | 127.871 | 84.110 | 123.866 | 103.256 | 52 |
| RTX2060 / 256 KiB / 4 | 62.916 | 65.500 | 135.419 | 114.671 | 44.741 | 53.056 | 16 |
| RTX2060 / 32 KiB / 1 | 181.247 | 87.953 | 126.311 | 73.268 | 107.142 | 46.294 | 392 |
| RTX2060 / 32 KiB / 4 | 62.558 | 43.059 | 123.954 | 101.609 | 37.538 | 24.956 | 145 |
| RTX2060 / 8 KiB / 1 | 227.944 | 103.474 | 159.062 | 86.689 | 160.182 | 61.384 | 1607 |
| RTX2060 / 8 KiB / 4 | 74.789 | 64.967 | 158.626 | 127.897 | 43.590 | 43.782 | 681 |
| RTX3080 / 256 KiB / 1 | 59.269 | 65.849 | 66.431 | 55.265 | 51.751 | 41.747 | 29 |
| RTX3080 / 256 KiB / 4 | 17.150 | 15.742 | 69.468 | 67.288 | 12.631 | 11.192 | 11 |
| RTX3080 / 32 KiB / 1 | 74.735 | 39.288 | 83.970 | 51.618 | 47.804 | 17.612 | 396 |
| RTX3080 / 32 KiB / 4 | 17.390 | 16.636 | 71.574 | 70.094 | 10.097 | 11.151 | 63 |
| RTX3080 / 8 KiB / 1 | 130.997 | 26.941 | 151.861 | 45.188 | 85.436 | 12.625 | 2241 |
| RTX3080 / 8 KiB / 4 | 27.733 | 21.438 | 112.108 | 90.634 | 17.078 | 13.066 | 688 |

Shallow 8 KiB, four CPU workers, eight independent single-frame producers: RTX2060 51.455 -> 51.391 ms wall, CPU 176.564 -> 175.279 ms, p95 151 -> 147 us, zero GPU frames; RTX3080 41.502 -> 42.868 ms wall, CPU 194.723 -> 191.946 ms, p95 118 -> 167 us, zero GPU frames. Earlier broadcast-wakeup stage had substantial overhead on this workload; targeted notifications remove most of it. Earlier per-frame scan stage RTX2060 8 KiB/four workers mixed 378.736 ms, optimized 70.425 ms; final profiles have only tens of GPU reviews per corpus instead of thousands.

20 ms absolute deadline burst test (one CPU worker, canonical frames): RTX2060 median late frames 92 -> 87 of 103; RTX3080 70 -> 61. This is intentionally overloaded; no promise of meeting impossible deadlines. These profiles do not establish deployment acceptance: canonical 256 KiB mixed wall/p95 can regress, process CPU is often reduced, and mixed profiles' wire size is no larger in the medians here. Need workload-specific admission margin and real CAS traces before enabling production GPU encoding. No storage format change.

## Reproduction

`cargo build --release --locked -p gpu-coprocessing-nvcomp --example codec-dispatch-bench --target-dir <managed-build-dir>`.

`codec-dispatch-bench <libnvcomp.so.5> <corpus-dir> 262144 96 1 2 4 32 5 0 event` (native) or `query` (WSL). Arguments: frame bytes, GPU capacity, CPU workers, GPU arenas, producers, frames per burst, rounds, deadline ms (0 disables), completion policy. For 32 KiB use capacity 384 and burst 128; for 8 KiB use capacity 1536 and burst 512. Shallow test 8 KiB, capacity 1536, four CPU workers, two GPU arenas, eight producers, burst 1. Benchmark calibrates CPU median and GPU p90 order-statistic service estimates from nine measured samples per geometry, then learns from actual service times. Raw timings, calibration and source hashes are retained; vendor libraries, input corpus and binaries are not committed.
