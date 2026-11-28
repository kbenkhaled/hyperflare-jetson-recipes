# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Ternary Bonsai 2.5 27B (Qwen3.8-27B PTQ1_0 GGUF) recipe declaration."""

from __future__ import annotations

from types import MappingProxyType

from ignition.declaration import Checkpoint, RankCosts, RankUsage, Recipe, SamplingDefaults, SamplingRange
from ignition.parameters import SpeculationParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from .bootstrap import PreparationConfig, TernaryBonsaiParameters, prepare as prepare_model
from .config import PAGE_TOKENS


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False, core_storage=None, ranks=None):
    if plan.world_size != 1 or ranks is not None:
        raise ValueError("Ternary Bonsai Jetson preparation supports one local GPU")
    kwargs = common_preparation_kwargs(
        plan, compile_forwards=compile_forwards, kernel_cache=kernel_cache, retain_graphs=retain_graphs,
    )
    config = PreparationConfig(**kwargs)
    return prepare_model(snapshot, config, progress=progress, core_storage=core_storage)


def usage(prepared):
    return (RankUsage(prepared.memory_report["pages"], prepared.memory_report["free_device_bytes"]),)


RECIPE = Recipe(
    name="ternary_bonsai",
    served_model_name="Ternary-Bonsai-2.5-27B",
    prepare=prepare,
    usage=usage,
    sampling_defaults=SamplingDefaults(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        presence_penalty=0.0,
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        ranges={
            "temperature": SamplingRange(0.7, 1.0),
            "top_p": SamplingRange(0.8, 0.95),
            "presence_penalty": SamplingRange(0.0, 2.0),
        },
    ),
    checkpoints=(
        Checkpoint(
            alias="ternary-bonsai-2.5-27b",
            repository="prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
            revision="main",
            architecture="qwen35",
            stored_bytes=6_233_000_000,
            device_bytes=6_600_000_000,
            draft_bytes=245_000_000,
            expansion_bytes=256_000_000,
        ),
    ),
    context=262144,
    page_tokens=PAGE_TOKENS,
    parameters=TernaryBonsaiParameters(
        max_concurrency=2,
        max_concurrency_limit=8,
        prefill_chunk=64,
        speculation=SpeculationParameters(draft_tokens=3, max_draft_tokens=7, token_capacity=16),
    ),
    verification_rows=0,
    benchmark_world_sizes=(1,),
    # 48 GDN layers * (3*10240*2 + 48*128*128*2) + partial FP8 KV ~= 79.3 MiB/state row;
    # 16 GQA (+1 draft) layers * 2 * 128*4*256*1 = 4.25 MiB/page (4.0 MiB plain).
    ranks=MappingProxyType({1: RankCosts(83_175_680, 4_456_448, 2 << 30)}),
    plain_ranks=MappingProxyType({1: RankCosts(82_651_392, 4_194_304, 2 << 30)}),
)
