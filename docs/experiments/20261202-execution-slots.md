# Independent execution slots — 2026-12-02

## Method

Managed release build of `examples/native-smoke.rs`; executable exported
and run outside the isolated compiler on Acer and Asus. Three independent
4 MiB source/destination allocation pairs, eight rounds, 96 MiB logical
payload. Every round enqueues all three upload -> native GPU copy ->
download/readback chains before waiting. Every byte compared to its expected
value. Timing includes CPU fills, readback validation, scheduler, DMA and
native device copy; excludes device/arena setup and teardown. No compression,
TLS, disk IO, or kernel throughput claim. One asynchronous slot versus
three, both have an additional control slot. Alternating order 1,3,3,1,1,3.
Other fleet builds were active, particularly on Asus; n=3 per configuration
and variable host load make these exploratory results.

## Repeated-run results

Seconds; all runs passed exact verification. Every one-slot run reported
peak=1 and two native queues; every three-slot run peak=3 and four queues.

| Host and backend | One slot (s) | Three slots (s) | Median 1 / 3 (ms) | Median throughput ratio |
|---|---|---|---|---|
| Acer Renoir Vulkan | 0.117512, 0.087645, 0.085836 | 0.075383, 0.069228, 0.051454 | 87.645 / 69.228 | 1.27x |
| Asus RTX 2060 CUDA | 0.683227, 0.777865, 0.570027 | 0.353233, 0.346765, 0.495483 | 683.227 / 353.233 | 1.93x |
| Asus Renoir Vulkan | 1.473216, 0.231545, 0.168712 | 0.103439, 0.245408, 0.359591 | 231.545 / 245.408 | 0.94x |
| Asus RTX 2060 Vulkan | 0.284759, 0.463216, 0.516698 | 0.248692, 0.345359, 0.703154 | 463.216 / 345.359 | 1.34x |

Initial Acer pair, before repeat series: 0.176627 / 0.068752 s, excluded from
the above matched medians. The results establish actual outstanding work
across distinct streams/queues and correct cross-queue data visibility,
not that the GPU has three independent physical compute engines. CUDA
and Acer showed promising overlap. Asus integrated/discrete Vulkan times
are especially noisy; measure a real codec before choosing production
slot defaults.

## Reproduce

```sh
cargo build --locked --release --features hardware --example native-smoke \
  -Z unstable-options --artifact-dir .scratch/bin
for streams in 1 3 3 1 1 3; do
  .scratch/bin/native-smoke cuda "$streams"
done
# Select vulkan or vulkan-discrete for the respective hardware.
```

All compiler work must go through the managed sccache setup. No new cache
or local-compilation bypass is required. Native executable is exported
because the compiler sandbox does not own the hardware device.

These measurements precede the final allocation-initialization and
unconfirmed-quiescence cleanup; those changes do not change the normal
timed pipeline, but final smoke is repeated separately.
