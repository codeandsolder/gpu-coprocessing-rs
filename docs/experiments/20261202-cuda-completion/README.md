# CUDA completion policy — 2026-12-02

## Implementation

`Cuda::open_with_completion(ordinal, mode)` selects `Callback`, `Event`, or `Query { initial, maximum }`. All record the slot's native event and retire immediately if the initial query succeeds. Event and query modes do not enqueue a host function. Query mode sleeps after NOT_READY, doubles its interval up to the supplied maximum, and checks for driver errors on every query. Equal intervals produce fixed cadence. Invalid zero/reversed intervals fail before driver initialization. Existing slot ownership, failure drain and quarantine, mapped readback and native memory budget semantics do not change. No busy loop is introduced by the runtime; the driver can busy-wait internally in Event mode on WSL. Callback remains the default pending measured consumer selection.

## Method

Same managed sccache release binaries run on native Linux RTX2060 Max-Q and RTX3080 WSL; nvCOMP 5.3.0.16, same 31 verified toolchain prefixes (22,561,182 bytes) and 300 deterministic small objects as the mapped-output experiment. Fixed-cadence candidate 46b380b (codec SHA256 6f87cc6707a8248254b7a0014b4d08abfc1fb384734d338ef838eb062967eaa9), minimal fence harness 9133e36 (SHA256 cf55d4d7778fa160cd89a698af81bb4b49db55bbe7b038771dfac928f7adfcd2). Adaptive candidate 52df4ef (codec SHA256 393674963b375e0100422b8aa08fefa40eb152db2100e1b58faa7361c5a8328e; fence harness 108fe1bc6be96b2dee2cfd5ed94288915de785c3e5f53b705b828d750462d6af). Both hardware executables transferred to WSL using SentinelX's verified host-to-host transfer. Fixed sweep one run per configuration, adaptive sweep two passes with reversed policy order; five timed rounds each, plus independent CPU Zstd cross-verification outside timing. Device/host load varied. Raw GPU per-round timings and every verification summary are retained in the two subdirectories. All 105 codec configurations per device passed verification. An additional 14 bidirectional boundary configurations per device (capacities 31/32/33/255/256/257/300, Event and Query 10–200, two arenas, all 300 objects) passed independent cross-verification. Every configuration with multiple batches reached two concurrent native fences; capacity 300 had only one batch.

## Minimal fence benchmark

`cuda-fence-bench` executes 0/1/4/16 trusted no-op kernels within an ordinary runtime native submission. 300 samples per profile after 16 warmups. Queue is caller start to native callback; submit is callback duration; retire is callback end to caller observing completion (including native seal, waiter dispatch, event wait and runtime publication). Values are medians, with p95 in CSVs; not GPU kernel execution time. Second sweep RTX3080 total p50 / p95 in µs:

| Kernels | Callback | Blocking event | Query 10–200 µs |
| ---: | ---: | ---: | ---: |
| 0 | 49.50 / 70.60 | 58.70 / 72.80 | 5.90 / 14.80 |
| 1 | 1312.70 / 1618.09 | 142.50 / 185.20 | 178.70 / 331.50 |
| 4 | 1315.30 / 1918.09 | 150.10 / 336.30 | 222.80 / 277.50 |
| 16 | 1340.19 / 1552.89 | 241.50 / 392.70 | 245.70 / 303.60 |

First sweep callback one kernel 1312.50 µs, event 126.70 µs, fixed 10 µs query 209.80 µs. Second sweep native Linux one kernel callback 27.59 µs, event 18.40 µs, adaptive200 17.37 µs; first sweep had much more variability under fleet load. Zero-kernel operations often retire inline, and queue/wake timing varies; no subtraction of unrelated medians is used. WSL host callback retirement is roughly 1.27 ms regardless of number of tiny kernels, while event/query completion is much faster. This isolates the callback path, not nvCOMP kernel execution.

## Small-batch encoding on WSL

One arena, 8 KiB frame limit, 300 objects (1,093,283 raw bytes). Median of ten full-corpus timings divided by ceil(300/capacity): mean batch time within median round, not individual latency percentile. CPU column is median process CPU ms for all 300 objects, not per batch.

| Batch frames | Callback ms/batch | Event ms/batch | Query 10–200 ms/batch | Callback CPU ms | Event CPU ms | Query CPU ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.632 | 0.682 | 0.726 | 174.204 | 191.917 | 112.499 |
| 4 | 1.605 | 0.932 | 1.037 | 42.087 | 67.367 | 36.896 |
| 16 | 1.618 | 1.120 | 1.135 | 10.960 | 20.621 | 8.119 |
| 64 | 1.828 | 1.190 | 1.358 | 3.569 | 5.774 | 2.360 |
| 256 | 1.666 | 1.317 | 1.506 | 1.232 | 2.554 | 1.158 |

Adaptive query reduces single-frame batch wall time 55.5% and process CPU 35.4%. It reduces 4/16/64/256-frame wall times by 35.4/29.8/25.7/9.6%. Blocking event is slightly faster in these profiles but substantially more expensive in CPU time for the larger batches. CPU encoding remains faster for tiny individual objects; this is a GPU mode comparison. Native Linux query wall times are close to callback/event and CPU cost varies.

## Bulk encode/decode

Two nominal 12 MiB arenas, direct mapped output, same 22.56 MB corpus, median ten rounds. Wall/process CPU ms per full corpus. Decode continues to use trusted GPU decoder with exact reference checks.

| GPU / frame | Operation | Callback | Blocking event | Query 10–200 | Query 10–1000 |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX2060 / 8 KiB | encode | 131.142 / 10.240 | 130.764 / 9.262 | 130.162 / 14.260 | 130.164 / 15.629 |
| RTX2060 / 8 KiB | decode | 15.662 / 5.489 | 14.904 / 5.290 | 14.014 / 4.901 | 14.757 / 5.829 |
| RTX2060 / 32 KiB | encode | 120.263 / 10.553 | 117.017 / 7.308 | 117.344 / 14.393 | 117.894 / 10.363 |
| RTX2060 / 32 KiB | decode | 18.827 / 4.372 | 17.033 / 3.793 | 18.283 / 5.318 | 17.756 / 3.663 |
| RTX3080 / 8 KiB | encode | 15.726 / 5.959 | 14.768 / 23.337 | 14.971 / 6.211 | 15.866 / 6.055 |
| RTX3080 / 8 KiB | decode | 5.253 / 3.399 | 4.692 / 7.845 | 4.859 / 3.119 | 5.768 / 3.201 |
| RTX3080 / 32 KiB | encode | 18.170 / 5.549 | 17.178 / 27.620 | 17.577 / 5.888 | 17.436 / 5.228 |
| RTX3080 / 32 KiB | decode | 7.226 / 3.059 | 6.771 / 10.944 | 6.926 / 2.753 | 7.502 / 2.601 |

WSL adaptive200 gives ~1.51 GB/s 8 KiB encode and ~4.64 GB/s trusted decode, compared with ~1.43/~4.30 GB/s callback. For bulk encode blocking event consumes ~3.8–4.7 times the process CPU of adaptive200 for small extra throughput. Native Linux event mode has good bulk wall/CPU balance; query increases bulk encode CPU. Query1000 further reduces WSL CPU in some long workloads but can add enough wake latency to lose throughput. Recommend Query 10–200 on this WSL GPU for mixed low-latency/bulk use, Event on native Linux when measured driver behavior matches this result, and retain explicit configuration. No universal platform heuristic or automatic default change from two devices.

## Reproduction

`cargo build --release --locked -p gpu-coprocessing -p gpu-coprocessing-nvcomp --features gpu-coprocessing/cuda --example cuda-fence-bench --example codec-bench --target-dir <managed-build-dir>`.

`cuda-fence-bench 300` measures all seven policies across four kernel counts. `codec-bench <libnvcomp.so.5> <corpus-dir> <frame-bytes> <capacity> <arenas> 5 both mapped 10:200` selects adaptive query; `callback`, `event`, `10`, `50`, `200`, `10:1000` are other policies. Small sweep uses boundary corpus, 8192 frame bytes, capacities 1/4/16/64/256, one arena, `encode`. Bulk uses 8192/1536 or 32768/384, two arenas, `both`. Use the same hash-verified input as mapped-output experiment. No vendor binaries or generated build artifacts are committed.
