# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Synthesize HuggingFace tokenizer, chat template, and Qwen3.5 vision configs from GGUF metadata."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hyperflare_jetson_recipes.recipes.ternary_bonsai.tokenizer_export import (
    materialize_gguf_frontend_assets as _materialize_base,
)
from .config import Bonsai9BConfig

_QWEN35_MARK_ANCHORS = (
    "{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}",
    "{%- endfor %}\n{%- if add_generation_prompt %}",
)


def _annotate_qwen35_chat_template(template: str) -> str:
    """Insert Helios message-boundary marks matching Qwen3.8's chat_template.patch.json."""
    if "{%- mark" in template or "{% mark" in template:
        return template
    annotated = template
    for anchor in _QWEN35_MARK_ANCHORS:
        idx = annotated.find(anchor)
        if idx < 0:
            raise ValueError(f"cannot locate Qwen3.5 chat template boundary anchor: {anchor!r}")
        annotated = annotated[:idx] + "{%- mark -%}" + annotated[idx:]
    return annotated


def materialize_bonsai9b_frontend_assets(
    config: Bonsai9BConfig,
    out_dir: Path,
    *,
    vision: bool = False,
) -> tuple[Path, dict]:
    """Write tokenizer.json, tokenizer_config.json, chat_template.jinja, and Qwen3.5 vision configs."""
    out_dir, assets = _materialize_base(config.gguf_path, out_dir)
    tpl_path = out_dir / "chat_template.jinja"
    annotated = _annotate_qwen35_chat_template(tpl_path.read_text(encoding="utf-8"))
    tpl_bytes = annotated.encode("utf-8")
    tpl_path.write_bytes(tpl_bytes)
    assets["chat_template"] = {
        "path": str(tpl_path),
        "sha256": hashlib.sha256(tpl_bytes).hexdigest(),
    }
    if vision:
        if config.vision is None:
            raise ValueError("vision frontend assets require loaded vision config")
        v = config.vision
        model_cfg = {
            "model_type": "qwen3_5",
            "image_token_id": v.image_token_id,
            "video_token_id": v.video_token_id,
            "vision_config": {
                "model_type": "qwen3_5_vision",
                "patch_size": v.patch_size,
                "temporal_patch_size": v.temporal_patch_size,
                "spatial_merge_size": v.spatial_merge_size,
                "in_channels": 3,
                "num_position_embeddings": v.num_position_embeddings,
                "hidden_size": v.hidden_size,
                "num_heads": v.num_heads,
                "intermediate_size": v.intermediate_size,
                "depth": v.depth,
                "out_hidden_size": v.out_hidden_size,
            },
        }
        preproc_cfg = {
            "processor_class": "Qwen3VLProcessor",
            "image_processor_type": "Qwen2VLImageProcessorFast",
            "patch_size": v.patch_size,
            "temporal_patch_size": v.temporal_patch_size,
            "merge_size": v.spatial_merge_size,
            "image_mean": list(v.image_mean),
            "image_std": list(v.image_std),
            "size": {
                "shortest_edge": 65536,
                "longest_edge": 16777216,
            },
            "do_resize": True,
            "do_rescale": True,
            "rescale_factor": 1.0 / 255.0,
            "do_normalize": True,
            "do_convert_rgb": True,
        }
        (out_dir / "config.json").write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")
        (out_dir / "preprocessor_config.json").write_text(json.dumps(preproc_cfg, indent=2), encoding="utf-8")
    return out_dir, assets
