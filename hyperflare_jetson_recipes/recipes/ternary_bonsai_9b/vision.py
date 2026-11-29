# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 Qwen3.5 vision encoder (Q8_0 projections + FlashInfer ragged FA2) and feature publication."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

from ignition.components.vision_delivery import PreparedFeaturePublication
from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.flashinfer_attention import (
    FlashInferFA2Workspace,
    FlashInferRaggedAttention,
)
from hyperflare_jetson_recipes.components.pq2_q8_linear import Q8Linear
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Workspace

from .config import Bonsai9BVisionConfig, IMAGE_TOKEN_ID
from .weights import Bonsai9BVisionWeights

FEATURES = 1024
PATCHES = 4096


@dataclass(frozen=True)
class VisionMetadata:
    interpolation_indices: torch.Tensor
    interpolation_weights: torch.Tensor
    position_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    num_patches: torch.Tensor


@dataclass(frozen=True)
class VisionInputs:
    vision_pixel_values: torch.Tensor
    vision_interpolation_indices: torch.Tensor
    vision_interpolation_weights: torch.Tensor
    vision_position_ids: torch.Tensor
    vision_cu_seqlens: torch.Tensor
    vision_num_patches: torch.Tensor
    vision_slot: torch.Tensor
    vision_generation: torch.Tensor
    vision_feature_offset: torch.Tensor

    @classmethod
    def allocate(cls, device: torch.device) -> VisionInputs:
        def zeros(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device=device)

        return cls(
            zeros((PATCHES, 1536), torch.float32),
            zeros((PATCHES, 4), torch.int64),
            zeros((PATCHES, 4), torch.float32),
            zeros((PATCHES, 2), torch.int64),
            zeros(2, torch.int32),
            zeros(1, torch.int32),
            torch.full((1,), -1, dtype=torch.int32, device=device),
            zeros(1, torch.int64),
            zeros(1, torch.int32),
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_vision_rope_one(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    out = (xf * cos + _rotate_half(xf) * sin).to(x.dtype)
    del xf
    return out


def _apply_vision_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    cf, sf = cos.float(), sin.float()
    q_rot = _apply_vision_rope_one(q, cf, sf)
    k_rot = _apply_vision_rope_one(k, cf, sf)
    return q_rot, k_rot


class PreparedBonsai9BVision:
    """Captured Qwen3.5 27-block ViT + patch merger on SM87 using Q8_0 projections and FlashInfer ragged FA2."""

    def __init__(
        self,
        config: Bonsai9BVisionConfig,
        weights: Bonsai9BVisionWeights,
        *,
        capacity: int,
        ptq1_ws: PTQ1Workspace,
        fi_ws: FlashInferFA2Workspace,
        device: torch.device,
    ):
        if capacity <= 0 or capacity % 4 != 0:
            raise ValueError("vision patch capacity must be positive and divisible by 4")
        self.config = config
        self.weights = weights
        self.capacity = capacity
        self.device = device

        spatial_dim = config.head_dim // 2  # 36
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.inv_freq = persistent_copy(inv_freq.to(device))

        # Pad head_dim 72 -> 128 for FlashInfer FA2 SM87 with exact sm_scale = 1 / sqrt(72).
        self.padded_head_dim = 128
        self.head_pad = self.padded_head_dim - config.head_dim
        self.flashinfer_ragged = FlashInferRaggedAttention(
            num_qo_heads=config.num_heads,
            num_kv_heads=config.num_heads,
            head_dim=self.padded_head_dim,
            max_tokens=capacity,
            batch_size=1,
            dtype=torch.bfloat16,
            workspace=fi_ws,
            causal=False,
            sm_scale=1.0 / math.sqrt(config.head_dim),
        )

        self.block_ops = []
        for blk in weights.blocks:
            self.block_ops.append(
                {
                    "w": blk,
                    "qkv": Q8Linear(
                        blk.attn_qkv.qs,
                        blk.attn_qkv.scales,
                        blk.attn_qkv.out_features,
                        blk.attn_qkv.in_features,
                        workspace=ptq1_ws,
                        bias=blk.attn_qkv_bias,
                    ),
                    "out": Q8Linear(
                        blk.attn_out.qs,
                        blk.attn_out.scales,
                        blk.attn_out.out_features,
                        blk.attn_out.in_features,
                        workspace=ptq1_ws,
                        bias=blk.attn_out_bias,
                    ),
                    "ffn_up": Q8Linear(
                        blk.ffn_up.qs,
                        blk.ffn_up.scales,
                        blk.ffn_up.out_features,
                        blk.ffn_up.in_features,
                        workspace=ptq1_ws,
                        bias=blk.ffn_up_bias,
                    ),
                }
            )

        self.mm_0 = Q8Linear(
            weights.mm_0.qs,
            weights.mm_0.scales,
            weights.mm_0.out_features,
            weights.mm_0.in_features,
            workspace=ptq1_ws,
            bias=weights.mm_0_bias,
        )
        self.mm_2 = Q8Linear(
            weights.mm_2.qs,
            weights.mm_2.scales,
            weights.mm_2.out_features,
            weights.mm_2.in_features,
            workspace=ptq1_ws,
            bias=weights.mm_2_bias,
        )

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.flashinfer_ragged.scratch_tensors()

    def __call__(self, pixels: torch.Tensor, metadata: VisionMetadata) -> torch.Tensor:
        cfg = self.config
        w = self.weights
        N = self.capacity
        H = cfg.num_heads
        D = cfg.head_dim

        # Patch embedding + bilinear interpolated learned 2D position embeddings (accumulated per corner to avoid 4x FP32 gather peak).
        hidden = F.linear(pixels.to(torch.bfloat16), w.patch_embd_weight, w.patch_embd_bias)
        pos_acc = (
            w.position_embd_weight[metadata.interpolation_indices[:, 0]].float()
            * metadata.interpolation_weights[:, 0:1]
        )
        for corner in range(1, 4):
            pos_acc = pos_acc + (
                w.position_embd_weight[metadata.interpolation_indices[:, corner]].float()
                * metadata.interpolation_weights[:, corner : corner + 1]
            )
        hidden = hidden + pos_acc.to(torch.bfloat16)
        del pos_acc

        # 2D axial RoPE embeddings [N, 1, 72].
        freqs_h = metadata.position_ids[:, 0].float()[:, None] * self.inv_freq[None, :]
        freqs_w = metadata.position_ids[:, 1].float()[:, None] * self.inv_freq[None, :]
        freqs = torch.cat((freqs_h, freqs_w), dim=-1)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(1).contiguous()
        sin = emb.sin().unsqueeze(1).contiguous()
        del freqs_h, freqs_w, freqs, emb

        # Plan FlashInfer ragged FA2 once for all 27 blocks.
        self.flashinfer_ragged.plan_device(metadata.cu_seqlens)

        for ops in self.block_ops:
            blk = ops["w"]
            x = F.layer_norm(hidden.float(), (cfg.hidden_size,), blk.ln1_weight, blk.ln1_bias, cfg.eps).to(torch.bfloat16)
            qkv = ops["qkv"](x).view(N, 3, H, D)
            del x
            q, k = _apply_vision_rope(qkv[:, 0], qkv[:, 1], cos, sin)
            v = qkv[:, 2]
            q_pad = F.pad(q, (0, self.head_pad)).contiguous()
            del q
            k_pad = F.pad(k, (0, self.head_pad)).contiguous()
            del k
            v_pad = F.pad(v, (0, self.head_pad)).contiguous()
            del v, qkv
            attn_pad = torch.zeros((N, H, self.padded_head_dim), dtype=torch.bfloat16, device=self.device)
            self.flashinfer_ragged(q_pad, k_pad, v_pad, metadata.cu_seqlens, attn_pad, already_planned=True)
            del q_pad, k_pad, v_pad
            attn_flat = attn_pad[:, :, :D].reshape(N, cfg.hidden_size).contiguous()
            del attn_pad
            hidden = hidden + ops["out"](attn_flat)
            del attn_flat

            x2 = F.layer_norm(hidden.float(), (cfg.hidden_size,), blk.ln2_weight, blk.ln2_bias, cfg.eps).to(torch.bfloat16)
            mlp = F.gelu(ops["ffn_up"](x2), approximate="tanh")
            del x2
            mlp = F.linear(mlp, blk.ffn_down_weight, blk.ffn_down_bias)
            hidden = hidden + mlp
            del mlp

        # Spatial merger: LayerNorm(1152) -> view(N//4, 4608) -> mm.0 -> GELU -> mm.2.
        merged = F.layer_norm(hidden.float(), (cfg.hidden_size,), w.post_ln_weight, w.post_ln_bias, cfg.eps).to(torch.bfloat16)
        merged = merged.view(N // 4, cfg.hidden_size * 4)
        merged = F.gelu(self.mm_0(merged))
        result = self.mm_2(merged)

        output_rows = torch.arange(N // 4, device=self.device)
        result = result.masked_fill((output_rows >= metadata.num_patches // 4)[:, None], 0)
        return result


class PreparedVisionGeneration:
    """Validate/sanitize uploaded patches, run PreparedBonsai9BVision, and publish features."""

    def __init__(self, encoder: PreparedBonsai9BVision, inputs: VisionInputs, state, completion, frame, sequence):
        self.encoder = encoder
        self.inputs = inputs
        self.state = state
        self.publish = PreparedFeaturePublication(state, inputs, completion, frame, sequence)

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.encoder.scratch_tensors()

    def __call__(self):
        self.forward()

    def forward(self):
        e, i, s = self.encoder, self.inputs, self.state
        r, capacity = s.requests, e.capacity
        slot = i.vision_slot.long().clamp(0, r.capacity - 1)
        count, offset = i.vision_num_patches, i.vision_feature_offset
        features = count // 4
        current = (i.vision_slot >= 0) & (i.vision_slot < r.capacity)
        current &= (i.vision_generation > 0) & (i.vision_generation == r.generation[slot]) & (r.status[slot] == 1)
        valid = current & (count > 0) & (count <= capacity) & (count % 4 == 0)
        same_epoch = s.generation[slot] == i.vision_generation
        valid &= (offset >= 0) & (offset.long() + features.long() <= s.arena.shape[1])
        valid &= offset == torch.where(same_epoch, s.count[slot], 0)
        valid &= (i.vision_cu_seqlens[0] == 0) & (i.vision_cu_seqlens[1] == count)
        valid &= (s.feature_slot >= 0) & (s.feature_slot < s.arena.shape[0])
        live = torch.arange(capacity, device=count.device) < count
        pixels = i.vision_pixel_values[:capacity]
        indices = i.vision_interpolation_indices[:capacity]
        weights = i.vision_interpolation_weights[:capacity]
        positions = i.vision_position_ids[:capacity]
        valid &= (~live[:, None] | torch.isfinite(pixels)).all()
        valid &= (~live[:, None] | ((indices >= 0) & (indices < e.config.num_position_embeddings))).all()
        valid &= (~live[:, None] | ((weights >= 0.0) & (weights <= 1.0))).all()
        valid &= (~live[:, None] | ((positions >= 0) & (positions < PATCHES))).all()
        errors = (~valid).to(torch.int32)
        m = VisionMetadata(
            torch.where(valid & live[:, None], indices, 0),
            torch.where(valid & live[:, None], weights, 0.0),
            torch.where(valid & live[:, None], positions, 0),
            torch.where(valid, i.vision_cu_seqlens, 0),
            torch.where(valid, count, 0),
        )
        output = e(torch.where(valid & live[:, None], pixels, 0.0).to(torch.bfloat16), m)
        live_features = m.num_patches // 4
        feature_live = torch.arange(capacity // 4, device=count.device) < live_features
        finite = (~feature_live[:, None] | torch.isfinite(output)).all()
        errors = errors | (~finite).to(torch.int32) * 64
        self.publish(output, live_features, errors)
        return output, errors
