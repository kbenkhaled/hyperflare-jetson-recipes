# Hyperflare Jetson Recipes

> [!WARNING]
> **Highly experimental.** This repository contains unofficial, experimental
> model recipes and custom SM87 (NVIDIA Jetson Orin / GA10B) CUDA kernels for
> [Hyperflare](https://github.com/NVIDIA/hyperflare-inference)
> (Flare / Helios). Expect breaking changes, rough edges, limited testing, and
> no stability or support guarantees. Official SM103/SM120/SM121 recipes live in
> [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes).

## What is in this repository

- `csrc/ptq1_0_ops.cu` — custom SM87 CUDA kernels for 1.625-bit `PTQ1_0` linear
  and SwiGLU GEMV/dequantization, aligned `Q4_0` MTP projections, fused
  RMSNorm/FWHT/Q8 quantization, fused QK-norm/RoPE/packed-FP8 KV writes, and
  Gated DeltaNet (GDN) recurrent updates.
- `hyperflare_jetson_recipes/components/` — SM87/Jetson preparation components
  (FlashInfer FA2 paged attention wrappers, GDN SM87 recurrent helpers,
  `PTQ1_0`/`Q4_0` linear wrappers, and speculative draft/verification helpers).
- `hyperflare_jetson_recipes/recipes/ternary_bonsai/` — experimental recipe for
  `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` (hybrid GDN + GQA architecture with
  single-layer `Q4_0` MTP speculation and two-plane packed FP8 E4M3 KV cache).
- `hyperflare_jetson_recipes/cli.py` — `ignition-jetson` CLI wrapper over
  `ignition.cli.main`.
- `hyperflare_jetson_recipes/gguf_reader.py` — lightweight GGUF checkpoint
  reader.
- `scripts/profile_bonsai.py` — standalone CUDA graph and kernel profiler for
  `Ternary-Bonsai-2.5-27B`.

## Requirements and status

- **Target hardware**: NVIDIA Jetson Orin (`SM87` / `ga10b`) — exercised on
  Jetson AGX Orin 64 GB (preparation and serving) and Jetson Orin Nano Super
  8 GB (serving exported cores). Other architectures are untested.
- **Dependencies**:
  - `flare` / `ignition` / `flare-heliopause` built for `aarch64` / `SM87`.
    On JetPack 6 (Python 3.10 / CUDA 12.6 / PyTorch 2.11 / Triton 3.6),
    preparation currently also depends on the experimental
    `jetson/jetpack6-toolchain` compatibility shims.
  - FlashInfer and PyTorch compiled for SM87.

## Usage

Export a `ga10b` runtime core on a host with sufficient RAM (such as Jetson AGX
Orin 64 GB):

```sh
python -m hyperflare_jetson_recipes.cli export /path/to/ternary-bonsai-2.5-27b \
  --gpus 0 \
  --max-concurrency 1 \
  --prefill-chunk-size 64 \
  --mtp-draft-tokens 4 \
  --mtp-only \
  --speculative-token-capacity 16 \
  --autotune-effort off
```

Serve the exported core with the native `flare` binary (for example, on Jetson
AGX Orin or Jetson Orin Nano Super 8 GB):

```sh
flare run /path/to/ga10b-tp1-CORE --host 127.0.0.1 --port 8000 --mtp-draft-tokens 4
```

On 8 GB Jetson Orin Nano Super, memory is extremely tight; see
[docs/jetson-low-memory.md](docs/jetson-low-memory.md) for the full low-memory
OS setup (`~7.16 GiB` `MemAvailable` idle, `nvmap` page pool disabled, single
`zram0`, `swiotlb=2048`, and MAXN Super clocks).

## License

Licensed under the [Apache License 2.0](LICENSE).
