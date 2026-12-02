# gpu-coprocessing-nvcomp

Optional CUDA Zstandard codec adapter, using the generic resource and
execution runtime. No SDK, CUDA driver, nvCOMP binaries or headers are
required at build time. The caller supplies the path to an independently
installed trusted nvCOMP 5.3 shared library. The adapter verifies its
reported semantic ABI version (5300) and retains the library for the
process lifetime. The tested build is 5.3.0.16 for CUDA 13.

## Resource ownership

Open one shared `Device<Cuda>` with bounded pinned-host/device memory,
pending work and asynchronous execution slots. Load `Zstd` once. Allocate
one reusable `Batch` per independent in-flight workload. Select
`Workload::Encode`, `Workload::TrustedDecode` or `Workload::Both`. Each
arena's frame size and maximum frame count are independent choices.
Geometry is checked against configured budgets before driver queries;
every input/output arena, descriptor array and explicitly required
vendor scratch allocation is charged to the runtime's budgets.

```rust,no_run
use gpu_coprocessing::{Device, Limits, Memory, cuda::Cuda};
use gpu_coprocessing_nvcomp::{EncodingOutput, Workload, Zstd};
use std::io::Read;

async fn encode(mut source: impl Read, gpu: &Device<Cuda>, codec: Zstd)
    -> gpu_coprocessing::Result<Vec<u8>>
{
    let mut batch = codec.batch(gpu, 96, 256 * 1024, Workload::Encode, EncodingOutput::Scatter).await?;
    let mut input = batch.prepare_compress(&[4096]).await?;
    source.read_exact(input.frame_mut(0)?)
        .map_err(|error| gpu_coprocessing::Error::Driver(error.to_string()))?;
    let output = input.finish().await?;
    let result = output.frame(0)?.to_vec();
    output.release().await?;
    Ok(result)
}
```

The example shows one frame for clarity; use many frames per batch and
multiple independent arenas to amortize launch and scratch costs. The
prepared input lease exposes exact pinned/shared slices directly, so
callers can perform asynchronous disk/network IO without a separate
user-space staging allocation. A synchronous fill convenience method
is also available. Trusted decode has its own explicitly unsafe input
preparation method with the same direct-IO capability.

Inputs are packed into a contiguous aligned prefix, with only required
alignment padding. Compression uses one upload/codec/status-readback
submission, then downloads exactly the encoded frame lengths from
bounded output slots. Trusted decompression packs both input and output,
so all known output bytes and metadata can be returned by the first
submission. Output borrows the arena and exposes exact host slices;
dropping it returns the read mapping to the runtime. No padded-slot transfers or per-frame native allocation are required.
For many small frames, `EncodingOutput::Compact` uses two CUDA kernels
(parallel prefix scan and vectorized copy) to enable contiguous readback.
The consumed plain input buffer is reused for compact output, growing only
if the worst-case encoded extent exceeds its original capacity. Encode-only
compact arenas also omit the encoded host mirror. Device scratch is reused
after the codec completes.

`EncodingOutput::Mapped` uses the same allocations and layout, but the
copy kernel writes directly to the pinned host mirror of the consumed
input. The codec returns packed output and DMA-transferred status metadata
under one completion; there is no second output download. The host sees
only checked frame slices after the fence. This requires CUDA mapped host
memory and reports an error if it is unavailable. On discrete GPUs the
copy kernel uses system-memory stores, which may compete with DMA or
compute resources. Prefer measured device/workload-specific selection;
scatter remains the API default. The exact Zstd representation is unchanged.
See [matched mapped-output measurements](../../docs/experiments/20261202-mapped-output/README.md).

The adapter produces independent standard Zstd frames, not a CAS-specific
envelope. Wire framing, raw fallback selection, digest, queuing and
deadline/admission policy belong to the consumer. Empty content is an
application-level special case; this adapter handles nonempty frames.

## Decode boundary

**Do not use the vendor decoder for arbitrary received compressed input.**
The nvCOMP 5.3 C API explicitly documents undefined behavior for invalid
or corrupted frames. The decode method is unsafe and requires known-valid,
dictionary-free supported Zstd data with exact output sizes. Outer framing,
authenticated transport, decoded-content identity and post-decode hashes
are not sufficient to establish encoded-frame validity. Use a bounded
CPU/portable decoder for untrusted input. The adapter checks every returned
status and length and publishes no partial result. It reserves 1.5 times
the queried decode workspace, following NVIDIA's documented workaround
for some high-level Zstd 1.5.6 output; this is not a general validation
mechanism. The trusted decoder is benchmarked on CPU Zstd level-1 frames.
See [vendor C API](https://docs.nvidia.com/cuda/nvcomp/c_api.html) and
[release notes](https://docs.nvidia.com/cuda/nvcomp/release_notes.html).

Vendor library distribution is independent of this MIT OR Apache-2.0
adapter; no proprietary library/header is vendored.

## Measurement

See [real CAS experiment](../../docs/experiments/20261202-nvcomp/README.md).
The benchmark uses a dynamically loaded independent CPU Zstd library
to verify both directions, and runs on the actual device outside the
managed compiler sandbox. Native ARM hardware remains untested.
The optional completion argument follows the output mode: `callback`,
`event`, a fixed query interval in microseconds, or `initial:maximum`
for exponential query backoff. On the tested RTX3080 WSL driver,
`10:200` substantially reduces small-batch latency at similar bulk CPU
cost to callbacks; native Linux blocking events are efficient. See the
[matched completion measurements](../../docs/experiments/20261202-cuda-completion/README.md).
