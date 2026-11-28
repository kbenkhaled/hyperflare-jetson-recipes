# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and export Ternary Bonsai 2.5 27B PTQ1_0 GGUF for Helios on Jetson SM87."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import torch

from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
    speculative_shapes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.parameters import RecipeParameters
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import prepare_frontend
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from hyperflare_jetson_recipes.components.flashinfer_attention import FlashInferFA2Workspace
from hyperflare_jetson_recipes.components.gated_delta_sm87 import GDNSpecRecords
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace
from hyperflare_jetson_recipes.components.runtime_helpers import (
    BatchInputs,
    PreparedBatch,
    PreparedGeneration,
    PreparedMaintenance,
    PreparedResume,
)
from hyperflare_jetson_recipes.components.speculation import SpeculativeRngState

from .config import BonsaiConfig, PAGE_TOKENS
from .contract import prepare as prepare_contract
from .decoder import DecoderScratch, PreparedBonsaiDecoder
from .mtp import PreparedBonsaiMTP, PreparedSpeculativePrefill, PreparedSpeculativeRound
from .pool import ContinuationPool, continuation_layout, page_bytes
from .tokenizer_export import materialize_gguf_frontend_assets
from .weights import BonsaiWeights


@dataclass(frozen=True)
class TernaryBonsaiParameters(RecipeParameters):
    """Preparation parameters for Ternary Bonsai 2.5 27B on Jetson SM87."""


def _default_parameters() -> TernaryBonsaiParameters:
    from .recipe import RECIPE
    return RECIPE.parameters


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: TernaryBonsaiParameters = field(default_factory=_default_parameters)
    device: int = 0
    minimum_pages: int = 8
    hub_cache: Path | None = None

    @property
    def mtp(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_shapes(self):
        return speculative_shapes(self.max_active, self.speculative_widths, self.speculative_token_capacity)

    @property
    def completion_token_capacity(self) -> int:
        return max((w for _, w in self.speculative_shapes), default=1) if self.mtp else 1


@with_autotune_effort
@torch.no_grad()
def prepare(snapshot, config: PreparationConfig, *, progress=None, core_storage=None):
    from .recipe import RECIPE

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.device)
    torch.cuda.set_device(device)

    mtp_enabled = config.mtp
    with phase(progress, "Load Ternary Bonsai GGUF weights"):
        weights = BonsaiWeights.load(snapshot, device, load_mtp=mtp_enabled)
    cfg: BonsaiConfig = weights.config
    if mtp_enabled and weights.mtp is None:
        raise ValueError("MTP requested, but GGUF checkpoint contains no blk.64 MTP weights")

    effective_context = min(config.context, cfg.context_length)
    blocks = (effective_context + PAGE_TOKENS - 1) // PAGE_TOKENS
    slots = request_capacity(config.max_active)
    layout = continuation_layout(cfg, mtp=mtp_enabled)
    snapshots = max(1, config.snapshot_budget_bytes // layout.row_bytes)
    state_rows = slots + snapshots

    # Reserve only the minimum KV page count for preparation; Helios grows to fill free VRAM at runtime.
    pages = config.minimum_pages
    total_memory = torch.cuda.mem_get_info(device)[1]
    bytes_per_page = page_bytes(cfg, mtp=mtp_enabled)

    kv_va_budget = total_memory
    row_va_budget = total_memory
    if core_storage is not None:
        remaining_va = (core_storage.DEVICE_BASE + core_storage.RESERVATION_BYTES) - core_storage._device_cursor
        if remaining_va < 2 * total_memory:
            usable_va = max(0, remaining_va - (256 << 20))
            kv_va_budget = min(total_memory, (usable_va * 3) // 4)
            row_va_budget = min(total_memory, usable_va // 4)

    spec_shapes = config.speculative_shapes if mtp_enabled else ()
    max_spec_tokens = max((b * w for b, w in spec_shapes), default=0)
    max_spec_b = max((b for b, _ in spec_shapes), default=1)
    max_spec_w = max((w for _, w in spec_shapes), default=1)
    completion_tokens = config.completion_token_capacity

    with phase(progress, "Allocate hybrid GDN + KV state"):
        pool = ContinuationPool.for_model(
            cfg,
            state_rows + 1,
            pages,
            device,
            mtp=mtp_enabled,
            storage=core_storage,
            maximum_pages=max(pages, kv_va_budget // bytes_per_page),
            maximum_rows=max(state_rows + 1, row_va_budget // layout.row_bytes),
            backed_slots=min(state_rows + 1, 1 + 2 * slots) if core_storage is not None else None,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=cfg.vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(max(config.prefill_chunk_size, slots, max_spec_tokens), blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=cfg.vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + completion_tokens), device=device)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)

        # Chunked prefill dequantization limit (20 MiB BF16 chunk — keeps FX graph small for Inductor) and minimal FlashInfer FA2 workspace.
        # All other serving temporaries are allocated in-forward via torch.empty(...) for Inductor static memory planning.
        max_tokens = max(config.prefill_chunk_size, slots, max_spec_tokens)
        max_dequant_elems = 2048 * cfg.hidden
        ptq1_ws = PTQ1Workspace(
            device,
            max_tokens=max_tokens,
            max_k=max(2 * cfg.hidden, cfg.ssm_inner_size, cfg.intermediate),
            max_dequant_elems=max_dequant_elems,
        )
        fi_float_bytes = (3 << 20) if max_tokens <= 64 else ((4 << 20) if max_tokens <= 128 else (8 << 20))
        fi_ws = FlashInferFA2Workspace(device, float_bytes=fi_float_bytes, int_bytes=256 << 10)
        decoder_scratch = DecoderScratch(cfg, max_tokens, device)

        gdn_layers: tuple[int, ...] = ()
        spec_rng = None
        draft_generation = None
        draft_offset = None
        if mtp_enabled:
            gdn_layers = tuple(i for i, k in enumerate(cfg.layers) if k == "linear_attention")
            spec_rng = SpeculativeRngState.allocate(device, capacity=slots)
            draft_generation = torch.zeros_like(requests.generation)
            draft_offset = torch.zeros_like(requests.generation)

    identity = hashlib.sha256(
        json.dumps(
            {
                "architecture": cfg.architecture,
                "name": cfg.name,
                "gguf": cfg.gguf_path.name,
                "size": cfg.gguf_path.stat().st_size,
                "contract": "ternary_bonsai.sm87.v1",
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    session = RecordedPreparationSession(
        compile_workers=config.compile_workers,
        autotune_effort=config.autotune_effort,
        lock_gpu_clocks=config.lock_gpu_clocks,
        device=device,
        checkpoint=identity,
        workload_schema="ternary_bonsai",
        numerical_policy="default",
        headroom_bytes=config.headroom_bytes,
        benchmark_storage=core_storage,
    )
    session.__enter__()

    buffers = dict(
        inputs.buffers(),
        **commands.buffers(),
        **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
        state_pool=pool.backing,
        memory_capacity=pool.memory_capacity,
        request_pending_token=requests.pending_token,
        sampling_grammar_mask=requests.grammar_mask,
        frame_index=frame,
        submission_sequence=sequence,
        **completion.buffers(),
    )

    prefill_sizes = prefill_capacities(config.prefill_chunk_size)
    batch_sizes = batch_capacities(config.max_active)
    forwards, signatures = {}, {}
    forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    graph_modes = (True,) if (mtp_enabled and config.mtp_only) else ((True, False) if mtp_enabled else (False,))

    total_graphs = (
        len(graph_modes) * (len(prefill_sizes) + len(batch_sizes) * 4)
        + (len(batch_sizes) if False in graph_modes else 0)
        + len(spec_shapes)
    )
    with phase(progress, "Construct graph catalog", total=total_graphs) as stage:
        def add(name, forward, kind, rows, tokens_count, fields, *, enabled=False):
            forwards[name] = forward
            signatures[name] = GraphSignature(kind, rows, tokens_count, tuple(fields), speculation_enabled=enabled)
            stage.update(advance=1)

        for enabled in graph_modes:
            suffix = "-no-mtp" if (mtp_enabled and not enabled) else ""
            mode_inputs = tuple(f for f in forward_inputs if enabled or f != "draft_page_tables")

            for capacity in prefill_sizes:
                decoder = PreparedBonsaiDecoder(
                    weights, pool, tokens=capacity, rows=1, max_pages=blocks,
                    ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, scratch=decoder_scratch,
                )
                batch = PreparedBatch(inputs, requests, rows=1, tokens=capacity, mode="prefill", pool=pool)
                gen = PreparedGeneration(decoder, batch, completion, frame, sequence, vocabulary=cfg.vocabulary, device=device, session=session)
                if enabled:
                    absorb = PreparedBonsaiMTP(
                        weights, pool, tokens=capacity, rows=1, max_pages=blocks,
                        ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, cache_only=True, scratch=decoder_scratch,
                    )
                    gen = PreparedSpeculativePrefill(gen, absorb, inputs, requests, pool)
                add(f"prefill{capacity}{suffix}", gen, "prefill", 1, capacity, mode_inputs, enabled=enabled)

            if not enabled:
                for capacity in reversed(batch_sizes):
                    decoder = PreparedBonsaiDecoder(
                        weights, pool, tokens=capacity, rows=capacity, max_pages=blocks,
                        ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, scratch=decoder_scratch,
                    )
                    batch = PreparedBatch(inputs, requests, rows=capacity, tokens=capacity, mode="decode", pool=pool)
                    gen = PreparedGeneration(decoder, batch, completion, frame, sequence, vocabulary=cfg.vocabulary, device=device, session=session)
                    decode_fields = tuple(f for f in mode_inputs if f not in ("token_ids", "query_lengths"))
                    add(f"decode{capacity}", gen, "decode", capacity, 1, decode_fields, enabled=False)

            for capacity in reversed(batch_sizes):
                decoder = PreparedBonsaiDecoder(
                    weights, pool, tokens=capacity, rows=capacity, max_pages=blocks,
                    ptq1_ws=ptq1_ws, fi_ws=fi_ws, device=device, scratch=decoder_scratch,
                )
                resume = PreparedResume(
                    decoder, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, vocabulary=cfg.vocabulary, device=device, session=session,
                )
                add(f"resume{capacity}{suffix}", resume, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)

                for mode in ("init", "restore", "snapshot"):
                    maint = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion, frame, sequence,
                        capacity=capacity, admission_buffers=admission, mtp=enabled,
                    )
                    fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                    draft_field = ("draft_page_tables",) if enabled else ()
                    add(f"{mode}{capacity}{suffix}", maint, mode, capacity, 1, (*fields, "page_tables", *draft_field, *commands.buffers()), enabled=enabled)

        if mtp_enabled:
            spec_inputs = tuple(f for f in forward_inputs if f != "token_ids")
            for b, w in sorted(spec_shapes, key=lambda shape: shape[0] * shape[1], reverse=True):
                op = PreparedSpeculativeRound(
                    weights, pool, requests, inputs, completion, frame, sequence,
                    batch=b, width=w, max_pages=blocks,
                    ptq1_ws=ptq1_ws, fi_ws=fi_ws,
                    gdn_layers=gdn_layers, rng=spec_rng,
                    draft_generation=draft_generation, draft_offset=draft_offset,
                    device=device, session=session, decoder_scratch=decoder_scratch,
                )
                add(f"speculative{b}x{w}", op, "speculative", b, w, spec_inputs, enabled=True)

    with phase(progress, "Prepare and tune kernels") as stage:
        tuning = session.tune(show_progress=progress is not None, console=stage.console)

    stream = torch.cuda.Stream(device=device)
    graph_pool = torch.cuda.graph_pool_handle() if core_storage is None else core_storage.graph_pool.id

    # Compile compute forwards via ignition's compile_forward (make_fx + flare::storage_call +
    # standalone_compile) so Inductor plans all in-forward temporaries into one shared graph pool
    # without cloning sparse CoreStorage backing views, and without requiring PyTorch 2.10's aot_compile.
    compiled_inprocess = {}
    capture_targets = dict(forwards)
    if config.compile_decoder:
        from ignition.preparation.capture import _seed_warmup_workspaces, _warmup_stream
        from ignition.preparation.compilation import compile_forward

        compile_kinds = ("prefill", "decode", "resume", "speculative")
        to_compile = [name for name, sig in signatures.items() if sig.kind in compile_kinds]
        warm = _warmup_stream(device)
        _seed_warmup_workspaces(warm, device)
        with phase(progress, "Compile forwards with Inductor", total=len(to_compile)) as stage:
            with torch.cuda.stream(warm):
                for name in to_compile:
                    pool.clear_for_preparation()
                    cf = compile_forward(forwards[name])
                    warm.synchronize()
                    compiled_inprocess[name] = cf
                    capture_targets[name] = cf
                    stage.update(advance=1)
        torch.cuda.empty_cache()
        release_unused()

    # Capture largest graphs first so smaller graphs reuse the same shared CUDA graph pool segments
    # instead of fragmenting ascending prefill128 -> prefill256 -> prefill512 allocations.
    capture_order = tuple(
        sorted(
            capture_targets,
            key=lambda n: (signatures[n].batch_capacity * signatures[n].token_capacity, signatures[n].kind == "prefill"),
            reverse=True,
        )
    )

    graphs, compiled = capture_forwards(
        capture_targets,
        signatures,
        session=session,
        device=device,
        stream=stream,
        pool=graph_pool,
        compile_decoder=False,
        progress=progress,
        cache_root=config.kernel_cache,
        retain_graphs=config.retain_graphs,
        materialize=pool.clear_for_preparation,
        warmup_storage=core_storage,
        capture_names=capture_order,
        compile_kinds=(),
    )
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()

    # Synthesize HuggingFace tokenizer.json / tokenizer_config.json / chat_template.jinja from GGUF.
    assets_dir = cfg.gguf_path.parent / ".bonsai-frontend-assets"
    _, assets = materialize_gguf_frontend_assets(cfg.gguf_path, assets_dir)
    eos_ids = [cfg.eos_token_id]
    if cfg.bos_token_id != cfg.eos_token_id:
        eos_ids.append(cfg.bos_token_id)

    server_config = dict(
        identity=identity,
        model_id=cfg.name,
        max_sequence_tokens=effective_context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=prepare_frontend(assets_dir, eos_token_ids=eos_ids),
        sampling_defaults=RECIPE.sampling_defaults.as_dict(),
        assets=assets,
        model_contract=prepare_contract(
            signatures, buffers, pool, vocabulary=cfg.vocabulary, draft_lag=1 if mtp_enabled else None,
        ),
    )

    if mtp_enabled:
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0,
        world_size=1,
        device=config.device,
        weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0,
        offloaded_bytes=0,
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages,
        page_bytes=bytes_per_page,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * bytes_per_page,
        completion_output_bytes=completion.nbytes,
        operator_scratch_bytes=0,
        graphs=len(graphs),
        prefill_capacities=prefill_sizes,
        free_device_bytes=free,
        total_device_bytes=total,
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
    )

    scratch_zero_tensors = [
        *ptq1_ws.scratch_tensors(),
        *fi_ws.scratch_tensors(),
        *decoder_scratch.scratch_tensors(),
    ]

    return PreparedModel(
        rebuild_weights=declare_weights(
            weights,
            components=("token_embd", "output_norm", "output_head", "hadamard_signs", "mtp"),
            layers=("layers",),
        ),
        device=config.device,
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        close_resources=(),
        export_zero_ranges=(*completion.zero_ranges(), *storage_ranges(scratch_zero_tensors)),
        resources=(
            weights, pool, requests, inputs, admission, commands, completion,
            ptq1_ws, fi_ws, decoder_scratch, spec_rng, draft_generation, draft_offset,
            forwards, compiled_inprocess, compiled, stream, graph_pool, session,
        ),
    )
