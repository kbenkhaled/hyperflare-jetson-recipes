# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Measure AGX Orin DRAM floor and per-kernel CUDA profile for Ternary Bonsai 2.5 27B."""

from __future__ import annotations

from pathlib import Path
import sys
import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperflare_jetson_recipes.components.flashinfer_attention import FlashInferFA2Workspace
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.runtime_helpers import Metadata
from hyperflare_jetson_recipes.recipes.ternary_bonsai.decoder import PreparedBonsaiDecoder
from hyperflare_jetson_recipes.recipes.ternary_bonsai.pool import ContinuationPool
from hyperflare_jetson_recipes.recipes.ternary_bonsai.weights import BonsaiWeights


def measure_dram_floor(device: torch.device) -> float:
    nbytes = 512 << 20
    a = torch.empty(nbytes, dtype=torch.uint8, device=device)
    b = torch.empty(nbytes, dtype=torch.uint8, device=device)
    for _ in range(5):
        b.copy_(a)
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    iters = 20
    start.record()
    for _ in range(iters):
        b.copy_(a)
    end.record()
    torch.cuda.synchronize(device)
    ms = start.elapsed_time(end) / iters
    gbps = (2.0 * nbytes / 1e9) / (ms / 1e3)
    print(f"=== Orin DRAM Copy Floor (512 MiB R+W) ===")
    print(f"  {ms:.3f} ms -> {gbps:.1f} GB/s (SMs={torch.cuda.get_device_properties(device).multi_processor_count})")
    del a, b
    return gbps


def main():
    device = torch.device("cuda:0")
    gbps = measure_dram_floor(device)

    if len(sys.argv) < 2:
        raise SystemExit(f"Usage: {sys.argv[0]} CHECKPOINT_DIR")
    gguf_dir = sys.argv[1]
    weights = BonsaiWeights.load(gguf_dir, device)
    cfg = weights.config
    pool = ContinuationPool.for_model(cfg, slots=4, pages=32, device=device)
    ptq1_ws = PTQ1Workspace(device, max_tokens=16, max_k=cfg.intermediate, max_dequant_elems=cfg.intermediate * cfg.hidden)
    fi_ws = FlashInferFA2Workspace(device, float_bytes=32 << 20)

    decoder = PreparedBonsaiDecoder(
        weights, pool, tokens=1, rows=1, max_pages=32,
        ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device,
    )

    page_table = torch.zeros((1, 32), dtype=torch.int32, device=device)
    page_table[0, :4] = torch.arange(4, dtype=torch.int32, device=device)
    meta = Metadata(
        token_ids=torch.tensor([100], dtype=torch.int64, device=device),
        sample_indices=torch.tensor([0], dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
        state_rows=torch.tensor([1], dtype=torch.int64, device=device),
        starts=torch.tensor([256], dtype=torch.int64, device=device),
        lengths=torch.tensor([1], dtype=torch.int32, device=device),
        requests=torch.tensor([0], dtype=torch.int64, device=device),
        positions=torch.tensor([256], dtype=torch.int64, device=device),
        page_table=page_table,
        token_page_table=page_table,
        live_counts=torch.tensor([1, 1], dtype=torch.int32, device=device),
        max_query_tokens=1,
    )

    # Warmup
    with torch.no_grad():
        for _ in range(3):
            decoder(meta)
        torch.cuda.synchronize(device)

        # Capture CUDA graph for decode1
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            for _ in range(2):
                decoder(meta)
        stream.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            decoder(meta)
        stream.synchronize()

        # Time CUDA graph replay
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize(device)

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        iters = 20
        start.record()
        for _ in range(iters):
            g.replay()
        end.record()
        torch.cuda.synchronize(device)
        graph_ms = start.elapsed_time(end) / iters

        # Active decode bytes: weights minus token_embd + 48 GDN states R+W
        active_weight_bytes = weights.allocated_bytes - weights.token_embd.data.nbytes
        gdn_state_rw_bytes = 48 * 48 * 128 * 128 * 4 * 2
        total_bytes = active_weight_bytes + gdn_state_rw_bytes
        eff_gbps = (total_bytes / 1e9) / (graph_ms / 1e3)
        sol_ms = (total_bytes / 1e9) / gbps * 1e3

        print(f"\n=== Decode B=1 CUDA Graph Latency ===")
        print(f"  Graph latency: {graph_ms:.2f} ms ({1000.0 / graph_ms:.2f} tok/s)")
        print(f"  Traffic: {total_bytes / 1e9:.3f} GB (weights={active_weight_bytes/1e9:.3f} GB + GDN_RW={gdn_state_rw_bytes/1e9:.3f} GB)")
        print(f"  Achieved BW: {eff_gbps:.1f} GB/s ({100.0 * eff_gbps / gbps:.1f}% of measured {gbps:.1f} GB/s DRAM floor)")
        print(f"  Theoretical floor at measured DRAM BW: {sol_ms:.2f} ms ({1000.0 / sol_ms:.1f} tok/s)")

        # Per-kernel CUDA breakdown (eager 1 step)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            decoder(meta)
            torch.cuda.synchronize(device)

        print("\n=== Top 20 CUDA Kernels (Decode B=1) ===")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))


if __name__ == "__main__":
    main()
