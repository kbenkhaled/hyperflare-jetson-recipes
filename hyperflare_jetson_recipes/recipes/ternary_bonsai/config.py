# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Structural configuration for Ternary Bonsai 2.5 27B loaded from GGUF metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch

from hyperflare_jetson_recipes.gguf_reader import GGUFReader

PAGE_TOKENS = 128
IMAGE_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057
DEFAULT_MROPE_SECTIONS = (11, 11, 10)


def rotary_axes(sections: tuple[int, int, int], pairs: int) -> torch.Tensor:
    """Axis index for each rotary frequency pair of a three-axis interleaved M-RoPE checkpoint."""
    if len(sections) != 3 or sum(sections) != pairs:
        raise ValueError(f"M-RoPE sections {sections} must be 3 positive integers summing to {pairs}")
    axes = torch.zeros(pairs, dtype=torch.int64)
    for axis, size in enumerate(sections):
        axes[axis : size * 3 : 3] = axis
    return axes


def resolve_gguf_path(snapshot: str | Path) -> Path:
    path = Path(snapshot)
    if path.is_file() and path.suffix == ".gguf":
        return path
    if path.is_dir():
        ggufs = sorted(path.glob("*.gguf"))
        trunks = [g for g in ggufs if "mmproj" not in g.name.lower()]
        for g in trunks:
            if "PTQ1_0" in g.name:
                return g
        if trunks:
            return trunks[0]
    raise FileNotFoundError(f"No trunk GGUF file found at {snapshot}")


def resolve_mmproj_path(snapshot: str | Path, explicit: str | Path | None = None) -> Path | None:
    if explicit is not None:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"mmproj GGUF not found: {p}")
        return p
    path = Path(snapshot).resolve()
    directory = path.parent if path.is_file() else path
    candidates = sorted(f for f in directory.glob("*.gguf") if "mmproj" in f.name.lower())
    return candidates[0] if candidates else None


@dataclass(frozen=True)
class BonsaiVisionConfig:
    mmproj_path: Path
    depth: int
    hidden_size: int
    num_heads: int
    head_dim: int
    intermediate_size: int
    out_hidden_size: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    num_position_embeddings: int
    eps: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    image_token_id: int = IMAGE_TOKEN_ID
    video_token_id: int = VIDEO_TOKEN_ID

    @classmethod
    def load(cls, path: Path) -> BonsaiVisionConfig:
        with GGUFReader(path) as r:
            m = r.metadata
            depth = int(m["clip.vision.block_count"])
            hidden = int(m["clip.vision.embedding_length"])
            heads = int(m["clip.vision.attention.head_count"])
            intermediate = int(m["clip.vision.feed_forward_length"])
            out_hidden = int(m["clip.vision.projection_dim"])
            patch = int(m["clip.vision.patch_size"])
            merge = int(m["clip.vision.spatial_merge_size"])
            eps = float(m.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
            num_pos = int(r.tensors["v.position_embd.weight"].shape[0])
            mean = tuple(float(x) for x in m.get("clip.vision.image_mean", (0.5, 0.5, 0.5)))
            std = tuple(float(x) for x in m.get("clip.vision.image_std", (0.5, 0.5, 0.5)))
        if hidden % heads != 0:
            raise ValueError(f"Vision hidden {hidden} not divisible by heads {heads}")
        return cls(
            mmproj_path=path,
            depth=depth,
            hidden_size=hidden,
            num_heads=heads,
            head_dim=hidden // heads,
            intermediate_size=intermediate,
            out_hidden_size=out_hidden,
            patch_size=patch,
            temporal_patch_size=2,
            spatial_merge_size=merge,
            num_position_embeddings=num_pos,
            eps=eps,
            image_mean=mean,
            image_std=std,
        )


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
    rotary_sections: tuple[int, int, int]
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
    vision: BonsaiVisionConfig | None = None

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
    def load(
        cls,
        snapshot: str | Path,
        *,
        vision: bool = False,
        mmproj_path: str | Path | None = None,
    ) -> BonsaiConfig:
        gguf_path = resolve_gguf_path(snapshot)
        with GGUFReader(gguf_path) as r:
            m = r.metadata
            arch = str(m.get("general.architecture", ""))
            if arch != "qwen35":
                raise ValueError(f"Expected GGUF architecture 'qwen35', got {arch!r}")
            total_blocks = int(m["qwen35.block_count"])
            mtp_layers = int(m.get("qwen35.nextn_predict_layers", 0))
            trunk_layers = total_blocks - mtp_layers
            hidden = int(m["qwen35.embedding_length"])
            tokens = m.get("tokenizer.ggml.tokens", [])
            vocab = len(tokens) if tokens else int(r.tensors["token_embd.weight"].shape[0])
            raw_sections = m.get("qwen35.rope.dimension_sections", list(DEFAULT_MROPE_SECTIONS))
            sections = (int(raw_sections[0]), int(raw_sections[1]), int(raw_sections[2]))

            vision_cfg = None
            if vision:
                mp = resolve_mmproj_path(snapshot, mmproj_path)
                if mp is None:
                    raise FileNotFoundError(f"Vision requested, but no *mmproj*.gguf found alongside {gguf_path}")
                vision_cfg = BonsaiVisionConfig.load(mp)
                if vision_cfg.out_hidden_size != hidden:
                    raise ValueError(
                        f"Vision out_hidden_size {vision_cfg.out_hidden_size} != trunk hidden {hidden}"
                    )

            return cls(
                gguf_path=gguf_path,
                architecture=arch,
                name=str(m.get("general.name", gguf_path.stem)),
                hidden=hidden,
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
                rotary_sections=sections,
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
                vision=vision_cfg,
            )
