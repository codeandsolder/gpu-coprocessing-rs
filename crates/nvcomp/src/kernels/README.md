# Native compaction kernels

These are application-owned CUDA kernels, not vendor codec code. The PTX
is a shipped source resource (loaded by the CUDA driver at runtime), not
a host build artifact. The Rust build needs no CUDA compiler or SDK.

Regenerate with CUDA 13.1.115:

```sh
nvcc -ptx -arch=compute_75 -O3 compact.cu -o compact.ptx
sed -i 's/[[:blank:]]*$//' compact.ptx
ptxas -arch=sm_75 compact.ptx -o /tmp/compact-check.cubin
rm /tmp/compact-check.cubin
```

PTX ISA 9.1 is intentionally generated using the oldest driver in our
current fleet (WSL CUDA 13.1). Kernel parameters are 64-bit addresses and
sizes. A 256-thread prefix kernel uses warp scans, with eight shared
warp totals. Each thread owns a contiguous range of frame descriptors.
A 128-thread copy block handles each valid frame, aligned vector loads
and stores, and a bounded tail. The prefix upper bound is the allocated
sum of encoded slot strides. Failed or oversize outputs are ignored by
both kernels; the host checks every status and exact size before exposing
any result. The ordered stream guarantees codec scratch is reusable by
the prefix scan. The host independently reproduces the 16-byte alignment
layout from the reported sizes. No kernel changes the Zstd bytes.
