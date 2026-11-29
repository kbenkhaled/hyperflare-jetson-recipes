# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.8-27B hybrid decoder for Ternary Bonsai 2.5 27B (aligned PTQ2 + fused kernels + SM87 K4V8 FA2)."""

from __future__ import annotations

import math
import torch

from ignition.preparation.persistent import persistent_copy, persistent_empty

from hyperflare_jetson_recipes.components.fa2_sm87 import (
    FA2SM87PagedAttention,
    FA2SM87Workspace,
    op_fused_qk_norm_rope_kv_write_packed_k4v8,
)
from hyperflare_jetson_recipes.components.gated_delta_sm87 import gdn_forward
from hyperflare_jetson_recipes.components.ptq1_0_linear import (
    PTQ1Linear,
    PTQ1SwiGLU,
    PTQ1Workspace,
    fused_add_rmsnorm,
    op_fused_add_rrms_bf16,
    op_fused_attn_sigmoid_gate_bf16,
    op_fused_attn_sigmoid_gate_fwht_q8,
    op_fused_fwht_1024_q8_pt_bf16,
    op_fused_norm_fwht_q8_bf16,
    op_fwht_1024_bf16,
    op_quantize_q8_128_pt_bf16,
    op_small_q8_g128_gemv,
    op_small_q8_g128_gemv_norm,
    ptq1_0_embedding,
    q8_128_bytes,
)
from hyperflare_jetson_recipes.components.runtime_helpers import rotary_positions

from .config import BonsaiConfig, PAGE_TOKENS, rotary_axes
from .pool import ContinuationPool
from .weights import BonsaiLayerWeights, BonsaiWeights, PTQ1Weight


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * weight).to(x.dtype)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_dim: int) -> torch.Tensor:
    x_rot = x[..., :rope_dim].float()
    x_pass = x[..., rope_dim:]
    half = rope_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    rotated = torch.cat((y1, y2), dim=-1).to(x.dtype)
    return torch.cat((rotated, x_pass), dim=-1)


class DecoderScratch:
    """Placeholder kept for API compatibility; temporaries are allocated in-forward for Inductor."""

    def __init__(self, cfg: BonsaiConfig, max_tokens: int, device: torch.device):
        pass

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return ()


class PreparedBonsaiDecoder:
    """Single-GPU SM87 Ternary Bonsai 2.5 27B decoder (48 GDN + 16 vendored SM87 K4V8 FA2 GQA)."""

    def __init__(
        self,
        weights: BonsaiWeights,
        pool: ContinuationPool,
        *,
        tokens: int,
        rows: int,
        max_pages: int,
        ptq1_ws: PTQ1Workspace,
        fi_ws: FA2SM87Workspace,
        device: torch.device,
        scratch: DecoderScratch | None = None,
        vision_state=None,
    ):
        self.weights = weights
        self.config: BonsaiConfig = weights.config
        self.pool = pool
        self.tokens = tokens
        self.rows = rows
        self.device = device
        self.ptq1_ws = ptq1_ws
        self.vision_state = vision_state

        cfg = self.config
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rope_dim, 2, dtype=torch.float32) / cfg.rope_dim))
        self.inv_freq = persistent_copy(inv_freq.to(device))
        self.rotary_axes = persistent_copy(rotary_axes(cfg.rotary_sections, cfg.rope_dim // 2).to(device))

        def make_lin(w: PTQ1Weight) -> PTQ1Linear:
            signs = weights.hadamard_signs.get(w.in_features) if w.hadamard else None
            perm = (
                (cfg.ssm_num_v_heads // cfg.ssm_num_k_heads, cfg.ssm_num_k_heads, cfg.ssm_head_dim)
                if w.gdn_v_grouped
                else None
            )
            return PTQ1Linear(w.data, w.out_features, w.in_features, signs=signs, workspace=ptq1_ws, gdn_v_perm=perm)

        self.lm_head = make_lin(weights.output_head)

        self.flashinfer_attn = FA2SM87PagedAttention(
            num_qo_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            head_dim_qk=cfg.head_dim,
            head_dim_vo=cfg.head_dim,
            page_size=PAGE_TOKENS,
            max_tokens=tokens,
            batch_size=rows,
            max_pages=max_pages,
            kv_mode="k4v8_int4",
            workspace=fi_ws,
            window_left=-1,
            sm_scale=1.0 / math.sqrt(cfg.head_dim),
        )

        self.num_attn_layers = sum(1 for k in cfg.layers if k == "full_attention")
        self.layer_ops = []
        attn_idx = 0
        for lw in weights.layers:
            signs_h = weights.hadamard_signs.get(cfg.hidden) if lw.ffn_up_gate.hadamard else None
            ops: dict = {
                "w": lw,
                "ffn_swiglu": PTQ1SwiGLU(
                    lw.ffn_up_gate.data,
                    lw.ffn_up_gate.out_features, lw.ffn_up_gate.in_features,
                    signs=signs_h, workspace=ptq1_ws,
                ),
                "ffn_down": make_lin(lw.ffn_down),
            }
            if lw.kind == "full_attention":
                ops["attn_qkv"] = make_lin(lw.attn_qkv_packed)
                ops["attn_output"] = make_lin(lw.attn_output)
                ops["attn_layer_idx"] = attn_idx
                attn_idx += 1
            else:
                ops["attn_qkvz"] = make_lin(lw.attn_qkvz_packed)
                # gdn_forward already performs the gdn_v_grouped head permutation inside its fused norm+gate kernel.
                ops["ssm_out"] = PTQ1Linear(
                    lw.ssm_out.data, lw.ssm_out.out_features, lw.ssm_out.in_features,
                    signs=weights.hadamard_signs.get(lw.ssm_out.in_features) if lw.ssm_out.hadamard else None,
                    workspace=ptq1_ws, gdn_v_perm=None,
                )
                ops["gdn_layer_idx"] = lw.index
            self.layer_ops.append(ops)

    def _rotate_and_quantize(self, x: torch.Tensor, signs: torch.Tensor | None):
        M, K = x.shape
        if M <= 8 or (K % 512 == 0 and K >= 512):
            q8 = torch.empty((q8_128_bytes(M, K),), dtype=torch.uint8, device=x.device)
            if signs is not None:
                op_fused_fwht_1024_q8_pt_bf16(x.contiguous(), signs, q8)
            else:
                op_quantize_q8_128_pt_bf16(x.contiguous(), q8)
            return q8, None
        if signs is not None:
            rot = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
            op_fwht_1024_bf16(x.contiguous(), signs, False, rot)
            return None, rot
        return None, x.contiguous()

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        M = hidden.shape[0]
        if self.lm_head.signs is not None and (M <= 8 or self.config.hidden % 512 == 0):
            src = hidden.contiguous()
            rrms = torch.empty((M,), dtype=torch.float32, device=src.device)
            op_fused_add_rrms_bf16(src, None, rrms, float(self.config.rms_norm_eps))
            q8 = torch.empty((q8_128_bytes(M, self.config.hidden),), dtype=torch.uint8, device=src.device)
            op_fused_norm_fwht_q8_bf16(src, rrms, self.weights.output_norm, self.lm_head.signs, q8)
            return self.lm_head(src, pre_rotated_q8=q8)
        normed = torch.empty_like(hidden)
        fused_add_rmsnorm(hidden, None, self.weights.output_norm, normed, self.config.rms_norm_eps)
        return self.lm_head(normed)

    def __call__(self, metadata, *, spec_records=None, return_all_hidden: bool = False):
        cfg = self.config
        w = self.weights

        emb_signs = w.hadamard_signs.get(cfg.hidden) if w.token_embd_inverse_hadamard else None
        hidden = ptq1_0_embedding(
            w.token_embd.data,
            metadata.token_ids,
            vocab_size=cfg.vocabulary,
            hidden_size=cfg.hidden,
            signs=emb_signs,
        )
        if self.vision_state is not None:
            self.vision_state.inject(metadata, hidden)

        rpos = rotary_positions(metadata)
        if rpos.ndim == 1:
            freqs = rpos.clamp_min(0).float()[:, None] * self.inv_freq[None, :]
        else:
            rcols = rpos.clamp_min(0).expand(-1, 3) if rpos.shape[1] == 1 else rpos.clamp_min(0)
            freqs = rcols[:, self.rotary_axes].float() * self.inv_freq[None, :]
        cos = freqs.cos().contiguous()
        sin = freqs.sin().contiguous()

        cols = (metadata.positions.clamp_min(0) // PAGE_TOKENS).clamp(max=metadata.token_page_table.shape[1] - 1)
        tok_rows = torch.arange(metadata.positions.numel(), device=self.device)
        tok_pages = metadata.token_page_table[tok_rows, cols]
        slots = torch.where(
            (metadata.positions >= 0) & (tok_pages >= 0),
            tok_pages.long() * PAGE_TOKENS + metadata.positions.remainder(PAGE_TOKENS),
            -1,
        )
        cache_seqlens = torch.where(metadata.lengths > 0, (metadata.starts + metadata.lengths).int(), 0)
        state_idx = metadata.state_rows.to(torch.int32)
        hidden_signs = w.hadamard_signs.get(cfg.hidden)

        # Plan FlashInfer FA2 once per forward pass (identical across all 16 full-attention layers).
        self.flashinfer_attn.plan_device(metadata.page_table, cache_seqlens, metadata.query_start_loc)

        q_w = cfg.num_heads * cfg.head_dim * 2
        kv_w = cfg.num_kv_heads * cfg.head_dim
        gdn_qkv_w = cfg.gdn_conv_channels
        v_heads = cfg.ssm_num_v_heads

        # First layer's attn_norm has no prior residual to fuse.
        delta = None
        use_rrms_fused = hidden_signs is not None and (self.tokens <= 8 or cfg.hidden % 512 == 0)
        for ops in self.layer_ops:
            lw: BonsaiLayerWeights = ops["w"]
            if use_rrms_fused:
                rrms = torch.empty((self.tokens,), dtype=torch.float32, device=self.device)
                op_fused_add_rrms_bf16(hidden, delta, rrms, float(cfg.rms_norm_eps))
                q8_in = torch.empty((q8_128_bytes(self.tokens, cfg.hidden),), dtype=torch.uint8, device=self.device)
                op_fused_norm_fwht_q8_bf16(hidden, rrms, lw.attn_norm, hidden_signs, q8_in)
                bf16_in = None
                normed = hidden
            else:
                normed = fused_add_rmsnorm(
                    hidden, delta, lw.attn_norm,
                    torch.empty((self.tokens, cfg.hidden), dtype=torch.bfloat16, device=self.device),
                    cfg.rms_norm_eps,
                )
                q8_in, bf16_in = self._rotate_and_quantize(normed, hidden_signs)

            if lw.kind == "linear_attention":
                qkvz = ops["attn_qkvz"](normed, pre_rotated_q8=q8_in, pre_rotated_bf16=bf16_in)
                qkv = qkvz[:, :gdn_qkv_w]
                z = qkvz[:, gdn_qkv_w:]
                ab = torch.empty((self.tokens, 2 * v_heads), dtype=torch.bfloat16, device=self.device)
                if use_rrms_fused:
                    op_small_q8_g128_gemv_norm(
                        hidden, rrms, lw.attn_norm, lw.ssm_alpha_beta.qs, lw.ssm_alpha_beta.scales, ab
                    )
                else:
                    op_small_q8_g128_gemv(normed, lw.ssm_alpha_beta.qs, lw.ssm_alpha_beta.scales, ab)
                alpha = ab[:, :v_heads]
                beta = ab[:, v_heads:]
                conv_state, ssm_state = self.pool.recurrent(ops["gdn_layer_idx"])
                conv_out = torch.empty((self.tokens, cfg.gdn_conv_channels), dtype=torch.bfloat16, device=self.device)
                gdn_buf = torch.empty((self.tokens, v_heads, cfg.ssm_head_dim), dtype=torch.bfloat16, device=self.device)
                ssm_out_op = ops["ssm_out"]
                use_fused_gdn_q8 = ssm_out_op.signs is not None and (
                    self.tokens <= 8 or (v_heads * cfg.ssm_head_dim) % 512 == 0
                )
                gdn_res = gdn_forward(
                    qkv, z, alpha, beta,
                    lw.ssm_conv1d, lw.ssm_dt_bias, lw.ssm_a, lw.ssm_norm,
                    conv_state, ssm_state,
                    metadata.query_start_loc, state_idx,
                    conv_out, gdn_buf,
                    num_k_heads=cfg.ssm_num_k_heads,
                    num_v_heads=v_heads,
                    head_k_dim=cfg.ssm_head_dim,
                    head_v_dim=cfg.ssm_head_dim,
                    eps=cfg.rms_norm_eps,
                    permute_grouped=cfg.gdn_v_grouped,
                    spec_records=spec_records,
                    layer_index=lw.index,
                    fused_q8_signs=ssm_out_op.signs if use_fused_gdn_q8 else None,
                )
                if use_fused_gdn_q8:
                    attn_out = ssm_out_op(gdn_buf, pre_rotated_q8=gdn_res)
                else:
                    attn_out = ssm_out_op(gdn_res)
            else:
                qkv_all = ops["attn_qkv"](normed, pre_rotated_q8=q8_in, pre_rotated_bf16=bf16_in)
                attn_layer_idx = ops["attn_layer_idx"]
                trunk_kv_u8 = self.pool.pages["trunk_kv"]
                attn_q = torch.empty((self.tokens, cfg.num_heads, cfg.head_dim), dtype=torch.bfloat16, device=self.device)
                attn_gate = torch.empty((self.tokens, cfg.num_heads * cfg.head_dim), dtype=torch.bfloat16, device=self.device)
                op_fused_qk_norm_rope_kv_write_packed_k4v8(
                    qkv_all,
                    lw.attn_q_norm,
                    lw.attn_k_norm,
                    cos,
                    sin,
                    slots,
                    attn_q,
                    attn_gate,
                    trunk_kv_u8,
                    attn_layer_idx,
                    self.num_attn_layers,
                    PAGE_TOKENS,
                    cfg.num_heads,
                    cfg.num_kv_heads,
                    cfg.rms_norm_eps,
                    False,
                )
                attn_out_buf = torch.empty((self.tokens, cfg.num_heads, cfg.head_dim), dtype=torch.bfloat16, device=self.device)
                attended = self.flashinfer_attn.run_packed(
                    attn_q, trunk_kv_u8, attn_layer_idx, self.num_attn_layers,
                    metadata.page_table, cache_seqlens,
                    metadata.query_start_loc, attn_out_buf, already_planned=True,
                )
                attn_out_op = ops["attn_output"]
                if attn_out_op.signs is not None and (
                    self.tokens <= 8 or (cfg.num_heads * cfg.head_dim) % 512 == 0
                ):
                    attn_q8 = torch.empty(
                        (q8_128_bytes(self.tokens, cfg.num_heads * cfg.head_dim),),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    op_fused_attn_sigmoid_gate_fwht_q8(attended, attn_gate, attn_out_op.signs, attn_q8)
                    attn_out = attn_out_op(attn_gate, pre_rotated_q8=attn_q8)
                else:
                    attn_gated = torch.empty((self.tokens, cfg.num_heads * cfg.head_dim), dtype=torch.bfloat16, device=self.device)
                    op_fused_attn_sigmoid_gate_bf16(attended, attn_gate, attn_gated)
                    attn_out = attn_out_op(attn_gated)

            # Fused residual add (hidden += attn_out) + post_attn_norm + FWHT + Q8 for both decode and prefill!
            if use_rrms_fused:
                rrms_f = torch.empty((self.tokens,), dtype=torch.float32, device=self.device)
                op_fused_add_rrms_bf16(hidden, attn_out, rrms_f, float(cfg.rms_norm_eps))
                q8_f = torch.empty((q8_128_bytes(self.tokens, cfg.hidden),), dtype=torch.uint8, device=self.device)
                op_fused_norm_fwht_q8_bf16(hidden, rrms_f, lw.post_attn_norm, hidden_signs, q8_f)
                swiglu_out = ops["ffn_swiglu"](hidden, pre_rotated_q8=q8_f)
            else:
                ffn_in = fused_add_rmsnorm(
                    hidden, attn_out, lw.post_attn_norm,
                    torch.empty((self.tokens, cfg.hidden), dtype=torch.bfloat16, device=self.device),
                    cfg.rms_norm_eps,
                )
                q8_f, bf16_f = self._rotate_and_quantize(ffn_in, hidden_signs)
                swiglu_out = ops["ffn_swiglu"](ffn_in, pre_rotated_q8=q8_f, pre_rotated_bf16=bf16_f)
            delta = ops["ffn_down"](swiglu_out)

        # Final residual add before gathering sample rows.
        if use_rrms_fused and self.lm_head.signs is not None and (
            metadata.sample_indices.numel() <= 8 or cfg.hidden % 512 == 0
        ):
            rrms_out = torch.empty((self.tokens,), dtype=torch.float32, device=self.device)
            op_fused_add_rrms_bf16(hidden, delta, rrms_out, float(cfg.rms_norm_eps))
            sample_hidden = hidden[metadata.sample_indices].contiguous()
            rrms_sample = rrms_out[metadata.sample_indices].contiguous()
            q8_out = torch.empty((q8_128_bytes(sample_hidden.shape[0], cfg.hidden),), dtype=torch.uint8, device=self.device)
            op_fused_norm_fwht_q8_bf16(sample_hidden, rrms_sample, self.weights.output_norm, self.lm_head.signs, q8_out)
            logits = self.lm_head(sample_hidden, pre_rotated_q8=q8_out)
        else:
            hidden = hidden + delta
            sample_hidden = hidden[metadata.sample_indices]
            logits = self.project_logits(sample_hidden)
        if return_all_hidden:
            return sample_hidden, logits, hidden
        return sample_hidden, logits
