# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Structural configuration for Ternary Bonsai 2.5 27B loaded from GGUF metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hyperflare_jetson_recipes.gguf_reader import GGUFReader

PAGE_TOKENS = 128


def resolve_gguf_path(snapshot: str | Path) -> Path:
    path = Path(snapshot)
    if path.is_file() and path.suffix == ".gguf":
        return path
    if path.is_dir():
        ggufs = sorted(path.glob("*.gguf"))
        if len(ggufs) == 1:
            return ggufs[0]
        for g in ggufs:
            if "PTQ1_0" in g.name and "mmproj" not in g.name:
                return g
        if ggufs:
            return ggufs[0]
    raise FileNotFoundError(f"No GGUF file found at {snapshot}")


@dataclass(frozen=True)
class BonsaiConfig:
    gguf_path: Path
    architecture: str
    name: str
    hidden: int
    intermediate: int
    vocabulary: int
    num_layers: int          # trunk layers (64)
    num_mtp_layers: int      # MTP layers (1)
    full_attn_interval: int  # 4 -> layers 3, 7, ..., 63 are full attention
    num_heads: int           # 24
    num_kv_heads: int        # 4
    head_dim: int            # 256
    rope_dim: int            # 64
    rope_theta: float        # 10_000_000.0
    rms_norm_eps: float      # 1e-6
    context_length: int      # 262144
    ssm_conv_kernel: int     # 4
    ssm_num_k_heads: int     # 16
    ssm_num_v_heads: int     # 48
    ssm_head_dim: int        # 128
    ssm_inner_size: int      # 6144
    hadamard_block_size: int # 1024
    gdn_v_grouped: bool
    eos_token_id: int
    bos_token_id: int

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(
            "full_attention" if ((i + 1) % self.full_attn_interval == 0) else "linear_attention"
            for i in range(self.num_layers)
        )

    @property
    def gdn_conv_channels(self) -> int:
        return 2 * self.ssm_num_k_heads * self.ssm_head_dim + self.ssm_inner_size

    @classmethod
    def load(cls, snapshot: str | Path) -> BonsaiConfig:
        gguf_path = resolve_gguf_path(snapshot)
        with GGUFReader(gguf_path) as r:
            m = r.metadata
            arch = str(m.get("general.architecture", ""))
            if arch != "qwen35":
                raise ValueError(f"Expected GGUF architecture 'qwen35', got {arch!r}")
            total_blocks = int(m["qwen35.block_count"])
            mtp_layers = int(m.get("qwen35.nextn_predict_layers", 0))
            trunk_layers = total_blocks - mtp_layers
            tokens = m.get("tokenizer.ggml.tokens", [])
            vocab = len(tokens) if tokens else int(r.tensors["token_embd.weight"].shape[0])
            return cls(
                gguf_path=gguf_path,
                architecture=arch,
                name=str(m.get("general.name", gguf_path.stem)),
                hidden=int(m["qwen35.embedding_length"]),
                intermediate=int(m["qwen35.feed_forward_length"]),
                vocabulary=vocab,
                num_layers=trunk_layers,
                num_mtp_layers=mtp_layers,
                full_attn_interval=int(m.get("qwen35.full_attention_interval", 4)),
                num_heads=int(m["qwen35.attention.head_count"]),
                num_kv_heads=int(m["qwen35.attention.head_count_kv"]),
                head_dim=int(m["qwen35.attention.key_length"]),
                rope_dim=int(m.get("qwen35.rope.dimension_count", 64)),
                rope_theta=float(m.get("qwen35.rope.freq_base", 10_000_000.0)),
                rms_norm_eps=float(m.get("qwen35.attention.layer_norm_rms_epsilon", 1e-6)),
                context_length=int(m.get("qwen35.context_length", 262144)),
                ssm_conv_kernel=int(m.get("qwen35.ssm.conv_kernel", 4)),
                ssm_num_k_heads=int(m.get("qwen35.ssm.group_count", 16)),
                ssm_num_v_heads=int(m.get("qwen35.ssm.time_step_rank", 48)),
                ssm_head_dim=int(m.get("qwen35.ssm.state_size", 128)),
                ssm_inner_size=int(m.get("qwen35.ssm.inner_size", 6144)),
                hadamard_block_size=int(m.get("prism.hadamard.block_size", 1024)),
                gdn_v_grouped=bool(m.get("prism.hadamard.gdn_v_grouped", False)),
                eos_token_id=int(m.get("tokenizer.ggml.eos_token_id", 248046)),
                bos_token_id=int(m.get("tokenizer.ggml.bos_token_id", 248044)),
            )
