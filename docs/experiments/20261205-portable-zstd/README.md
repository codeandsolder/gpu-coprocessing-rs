# Portable Zstd encode experiment — Renoir, 2026-12-05

Experimental complete GPU standard Zstd encoder, not production. OpenCL JIT via
the previous research runtime, no Rust build (managed intermediate daemon was
unavailable). Match generation and FSE sequence coding stay on the GPU; CPU
only copies finished frames, then independently verifies each with libzstd.

Initial 32 KiB block / 4 KiB parse geometry: 212 synthetic boundary and
randomized frames and all 113 real 256 KiB CAS-shaped toolchain frames verified.
Explicit aligned 32-bit loads fixed invalid matches observed with unaligned
vector loads on the Renoir Rusticl stack. An initial CPU probe also had Python
slice evaluation before compression; corrected before measurement.
Three alternating rounds, 25,165,824 raw bytes, cap 16, stride 1.
CPU Zstd1 median 87.82 ms wall / 75.08 ms process CPU, 9,450,810 stored bytes.
GPU 2645.75 ms wall / 34.80 ms process CPU, 13,517,787 stored bytes.
Separate synchronized stage diagnostic on first 32 frames: match 466.33 ms,
emit 376.42 ms, layout 0.41 ms, pack 0.75 ms, readback 1.74 ms. No claim
of acceleration yet. Next: segment-level entropy parallelism and coalesced
sequence scratch. Preserve canonical independent 256 KiB frame geometry.
