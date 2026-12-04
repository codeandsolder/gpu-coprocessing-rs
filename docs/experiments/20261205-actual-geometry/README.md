# Actual maximum versus reserved maximum — 2026-12-05

The nvCOMP C API permits the maximum input size to be the maximum in the actual batch. Candidate b3f1816 queries the exact maximum and total input bytes, validates the requested output bound and scratch against the existing arena, and passes the smaller maximum and scratch to CompressAsync. If the queried bounds do not fit, the original arena geometry is used. It never shrinks the reserved allocation or output slots. Baseline 19b131e has the same benchmark CLI permitting independent actual frame size and reserved frame size. The exact candidate diff is preserved in `candidate.patch` (apply with `git apply --unidiff-zero`); not adopted in production because benefit is limited and extra vendor queries cost CPU.

[NVIDIA C API documentation](https://docs.nvidia.com/cuda/nvcomp/c_api.html), nvCOMP 5.3.0.16. Same 31 hash-verified toolchain prefixes, 22,561,182 bytes. Two encode-only 96-frame arenas, 256 KiB reservation, mapped output; native RTX2060 Event and RTX3080 WSL Query 10:200. Same binaries per device, SHA256 baseline 144530e44a0e8539ff7ce030c86e482687faf9d0c36ddb44d4e9af3c507ffa63; candidate db85ef3162b847273bf7e3ba8558c40f3fbe1b7a80c16e892bc431265e539802. Two passes with reversed variant order, five timed rounds each, independent CPU cross-verification per profile. All 32 configurations verified; wire bytes identical for each geometry. Device and pinned reservations identical.

Median GPU wall/process CPU ms for complete sample:

| GPU / actual frame | Baseline wall | Candidate wall | Baseline CPU | Candidate CPU |
| --- | ---: | ---: | ---: | ---: |
| RTX2060 / 8 KiB | 128.372 | 113.046 | 14.488 | 14.276 |
| RTX2060 / 32 KiB | 104.613 | 109.499 | 11.561 | 22.014 |
| RTX2060 / 64 KiB | 104.012 | 102.779 | 13.106 | 9.846 |
| RTX2060 / 256 KiB | 105.956 | 106.849 | 11.723 | 13.496 |
| RTX3080 / 8 KiB | 51.134 | 48.494 | 18.756 | 19.591 |
| RTX3080 / 32 KiB | 48.887 | 48.908 | 10.276 | 10.590 |
| RTX3080 / 64 KiB | 49.788 | 50.344 | 8.848 | 9.312 |
| RTX3080 / 256 KiB | 73.912 | 73.121 | 10.882 | 9.180 |

8 KiB speedup is modest (wall -11.9%/-5.2%), 32–256 KiB no robust benefit; 32 KiB on RTX2060 slower in both passes. Canonical full-size frames do not change path. Separate arena-size calibration is more important than simply passing the actual size to nvCOMP. Do not incur additional workspace-query overhead for all mixed batches without stronger evidence.

Reproduce: `codec-bench <libnvcomp.so.5> <corpus-dir> <actual-frame-size> 96 2 5 encode mapped event 262144` or `10:200` on WSL. Actual frame size can be lower than arena maximum; test harness retains this optional final argument. Raw CSV and logs retained below. No build artifacts or vendor binaries committed.
