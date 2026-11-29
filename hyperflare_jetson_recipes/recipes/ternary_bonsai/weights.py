# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Load Ternary Bonsai 2.5 27B native 1.625-bit PTQ1_0 GGUF weights (zero PTQ2 expansion)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch

from ignition.preparation.persistent import active_core_storage, persistent_copy

from hyperflare_jetson_recipes.components.ptq1_0_linear import repack_q4_0_persistent
from hyperflare_jetson_recipes.gguf_reader import GGUFReader, GGML_TYPE_PTQ1_0, GGML_TYPE_Q4_0
from .config import BonsaiConfig
from .vision import BonsaiVisionWeights, load_vision_weights_q2q4_gptq


@dataclass
class PTQ1Weight:
    name: str
    data: torch.Tensor       # persistent uint8 [N * (K // 128) * 28]
    out_features: int
    in_features: int
    hadamard: bool = False
    gdn_v_grouped: bool = False


@dataclass
class PTQ2Weight:
    name: str
    qs: torch.Tensor         # persistent int32 [N * (K // 128) * 8]
    scales: torch.Tensor     # persistent float16 [N * (K // 128)]
    out_features: int
    in_features: int
    hadamard: bool
    gdn_v_grouped: bool = False


@dataclass
class Q4Weight:
    name: str
    qs: torch.Tensor         # persistent int32 [N * (K // 32) * 4]
    scales: torch.Tensor     # persistent float16 [N * (K // 32)]
    out_features: int
    in_features: int


@dataclass
class Q8G128Weight:
    name: str
    qs: torch.Tensor         # persistent int8 [N, K]
    scales: torch.Tensor     # persistent float16 [N, K // 128]
    out_features: int
    in_features: int


@dataclass
class BonsaiMTPWeights:
    enorm: torch.Tensor              # F32 [hidden]
    hnorm: torch.Tensor              # F32 [hidden]
    eh_proj: Q4Weight                # [hidden, 2*hidden] (Q4_0)
    attn_norm: torch.Tensor          # F32 [hidden]
    attn_kv_packed: Q4Weight         # [2048, hidden] (Q4_0, exact draft_kv)
    attn_q: Q4Weight                 # [12288, hidden] (Q4_0)
    attn_q_norm: torch.Tensor        # F32 [256]
    attn_k_norm: torch.Tensor        # F32 [256]
    attn_output: Q4Weight            # [hidden, 6144] (Q4_0)
    post_attn_norm: torch.Tensor     # F32 [hidden]
    ffn_gate: Q4Weight               # [17408, hidden] (Q4_0)
    ffn_up: Q4Weight                 # [17408, hidden] (Q4_0)
    ffn_down: Q4Weight               # [hidden, 17408] (Q4_0)
    shared_head_norm: torch.Tensor   # F32 [hidden]


@dataclass
class BonsaiLayerWeights:
    index: int
    kind: str  # "linear_attention" or "full_attention"
    attn_norm: torch.Tensor          # F32 [hidden]
    post_attn_norm: torch.Tensor     # F32 [hidden]
    ffn_up_gate: PTQ1Weight          # row-interleaved [N, 2, row_bytes] (up row 2*r, gate row 2*r+1)
    ffn_down: PTQ1Weight
    # Full attention (packed Q+K+V)
    attn_qkv_packed: PTQ1Weight | None = None
    attn_output: PTQ1Weight | None = None
    attn_q_norm: torch.Tensor | None = None
    attn_k_norm: torch.Tensor | None = None
    # Linear attention / GDN (packed QKV+Z and Alpha+Beta)
    attn_qkvz_packed: PTQ1Weight | None = None
    ssm_out: PTQ1Weight | None = None
    ssm_alpha_beta: Q8G128Weight | None = None  # Q8_G128 [96, hidden]
    ssm_a: torch.Tensor | None = None           # F32 [48]
    ssm_dt_bias: torch.Tensor | None = None     # F32 [48]
    ssm_conv1d: torch.Tensor | None = None      # F32 [10240, 4]
    ssm_norm: torch.Tensor | None = None        # F32 [128]


@dataclass
class BonsaiWeights:
    config: BonsaiConfig
    token_embd: PTQ1Weight
    token_embd_inverse_hadamard: bool
    output_norm: torch.Tensor
    output_head: PTQ1Weight
    hadamard_signs: dict[int, torch.Tensor]
    layers: tuple[BonsaiLayerWeights, ...]
    allocated_bytes: int
    mtp: BonsaiMTPWeights | None = None
    vision: BonsaiVisionWeights | None = None

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        device: torch.device,
        *,
        load_mtp: bool = False,
        load_vision: bool = False,
        mmproj_path: str | Path | None = None,
    ) -> BonsaiWeights:
        config = BonsaiConfig.load(snapshot, vision=load_vision, mmproj_path=mmproj_path)
        total_bytes = 0

        def move_persistent(t: torch.Tensor) -> torch.Tensor:
            nonlocal total_bytes
            out = persistent_copy(t.to(device=device))
            total_bytes += out.nbytes
            return out

        with GGUFReader(config.gguf_path) as r:
            m = r.metadata
            hadamard_weights = set(m.get("prism.hadamard.weight_names", ()))
            inverse_weights = set(m.get("prism.hadamard.inverse_weight_names", ()))

            signs_by_width: dict[int, torch.Tensor] = {}
            if m.get("prism.hadamard.sign_mode") == "explicit":
                widths = m.get("prism.hadamard.sign_widths", [])
                values = m.get("prism.hadamard.sign_values", [])
                off = 0
                for w in widths:
                    w = int(w)
                    vec = torch.tensor(values[off : off + w], dtype=torch.float32)
                    signs_by_width[w] = move_persistent(vec)
                    off += w

            def load_ptq1(name: str, *, gdn_v_grouped: bool = False) -> PTQ1Weight:
                info = r.tensors[name]
                if info.ggml_type != GGML_TYPE_PTQ1_0:
                    raise ValueError(f"Expected PTQ1_0 for {name}, got {info.type_name}")
                out_f, in_f = info.shape
                data = move_persistent(r.read_raw_uint8(name))
                return PTQ1Weight(
                    name=name, data=data,
                    out_features=out_f, in_features=in_f,
                    hadamard=(name in hadamard_weights),
                    gdn_v_grouped=gdn_v_grouped,
                )

            def load_ptq1_concat(names: tuple[str, ...], packed_name: str) -> PTQ1Weight:
                raws = []
                total_out = 0
                in_f = None
                had = None
                for name in names:
                    info = r.tensors[name]
                    if info.ggml_type != GGML_TYPE_PTQ1_0:
                        raise ValueError(f"Expected PTQ1_0 for {name}, got {info.type_name}")
                    if in_f is None:
                        in_f = info.shape[1]
                    elif info.shape[1] != in_f:
                        raise ValueError(f"Mismatched in_features for {packed_name}")
                    h = name in hadamard_weights
                    if had is None:
                        had = h
                    elif had != h:
                        raise ValueError(f"Mismatched hadamard flag for {packed_name}")
                    total_out += info.shape[0]
                    raws.append(r.read_raw_uint8(name))
                data = move_persistent(torch.cat(raws, dim=0))
                del raws
                return PTQ1Weight(
                    name=packed_name, data=data,
                    out_features=total_out, in_features=in_f,
                    hadamard=bool(had),
                )

            def load_ptq1_interleaved(up_name: str, gate_name: str, packed_name: str) -> PTQ1Weight:
                up_info = r.tensors[up_name]
                gate_info = r.tensors[gate_name]
                if up_info.ggml_type != GGML_TYPE_PTQ1_0 or gate_info.ggml_type != GGML_TYPE_PTQ1_0:
                    raise ValueError(f"Expected PTQ1_0 for {packed_name}")
                out_f, in_f = up_info.shape
                if gate_info.shape != (out_f, in_f):
                    raise ValueError(f"Mismatched shapes for {packed_name}")
                up_had = up_name in hadamard_weights
                if up_had != (gate_name in hadamard_weights):
                    raise ValueError(f"Mismatched hadamard flag for {packed_name}")
                up_raw = r.read_raw_uint8(up_name).view(out_f, -1)
                gate_raw = r.read_raw_uint8(gate_name).view(out_f, -1)
                interleaved = torch.stack((up_raw, gate_raw), dim=1).reshape(-1).contiguous()
                data = move_persistent(interleaved)
                del up_raw, gate_raw, interleaved
                return PTQ1Weight(
                    name=packed_name, data=data,
                    out_features=out_f, in_features=in_f,
                    hadamard=up_had,
                )

            def load_dense(name: str, dtype: torch.dtype) -> torch.Tensor:
                return move_persistent(r.read_tensor(name, dtype=dtype))

            def load_q4(name: str) -> Q4Weight:
                nonlocal total_bytes
                info = r.tensors[name]
                if info.ggml_type != GGML_TYPE_Q4_0:
                    raise ValueError(f"Expected Q4_0 for {name}, got {info.type_name}")
                raw_gpu = r.read_raw_uint8(name).to(device=device)
                out_f, in_f = info.shape
                qs, scales = repack_q4_0_persistent(raw_gpu, out_f, in_f)
                del raw_gpu
                total_bytes += qs.nbytes + scales.nbytes
                return Q4Weight(name=name, qs=qs, scales=scales, out_features=out_f, in_features=in_f)

            def load_q4_concat(names: tuple[str, ...], packed_name: str) -> Q4Weight:
                nonlocal total_bytes
                raws = []
                total_out = 0
                in_f = None
                for name in names:
                    info = r.tensors[name]
                    if info.ggml_type != GGML_TYPE_Q4_0:
                        raise ValueError(f"Expected Q4_0 for {name}, got {info.type_name}")
                    if in_f is None:
                        in_f = info.shape[1]
                    total_out += info.shape[0]
                    raws.append(r.read_raw_uint8(name))
                raw_gpu = torch.cat(raws, dim=0).to(device=device)
                qs, scales = repack_q4_0_persistent(raw_gpu, total_out, in_f)
                del raw_gpu, raws
                total_bytes += qs.nbytes + scales.nbytes
                return Q4Weight(name=packed_name, qs=qs, scales=scales, out_features=total_out, in_features=in_f)

            emb_info = r.tensors["token_embd.weight"]
            token_embd = PTQ1Weight(
                name="token_embd.weight",
                data=move_persistent(r.read_raw_uint8("token_embd.weight")),
                out_features=emb_info.shape[0],
                in_features=emb_info.shape[1],
            )
            output_norm = load_dense("output_norm.weight", torch.float32)
            output_head = load_ptq1("output.weight")

            layers = []
            for idx, kind in enumerate(config.layers):
                p = f"blk.{idx}."
                attn_norm = load_dense(p + "attn_norm.weight", torch.float32)
                post_attn_norm = load_dense(p + "post_attention_norm.weight", torch.float32)
                ffn_up_gate = load_ptq1_interleaved(
                    p + "ffn_up.weight", p + "ffn_gate.weight", p + "ffn_up_gate_packed",
                )
                ffn_down = load_ptq1(p + "ffn_down.weight")
                if kind == "full_attention":
                    layers.append(
                        BonsaiLayerWeights(
                            index=idx,
                            kind=kind,
                            attn_norm=attn_norm,
                            post_attn_norm=post_attn_norm,
                            ffn_up_gate=ffn_up_gate,
                            ffn_down=ffn_down,
                            attn_qkv_packed=load_ptq1_concat(
                                (p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"),
                                p + "attn_qkv_packed",
                            ),
                            attn_output=load_ptq1(p + "attn_output.weight"),
                            attn_q_norm=load_dense(p + "attn_q_norm.weight", torch.float32),
                            attn_k_norm=load_dense(p + "attn_k_norm.weight", torch.float32),
                        )
                    )
                else:
                    alpha_w = r.read_tensor(p + "ssm_alpha.weight", dtype=torch.bfloat16)
                    beta_w = r.read_tensor(p + "ssm_beta.weight", dtype=torch.bfloat16)
                    ab_bf16 = torch.cat((alpha_w, beta_w), dim=0).to(device=device)
                    ab_n, ab_k = ab_bf16.shape
                    ab_g = ab_bf16.float().view(ab_n, ab_k // 128, 128)
                    ab_d = (ab_g.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-8).to(torch.float16)
                    ab_q = torch.clamp(torch.round(ab_g / ab_d.float()), -127.0, 127.0).to(torch.int8).view(ab_n, ab_k).contiguous()
                    alpha_beta = Q8G128Weight(
                        name=p + "ssm_alpha_beta_q8",
                        qs=move_persistent(ab_q),
                        scales=move_persistent(ab_d.squeeze(-1).contiguous()),
                        out_features=ab_n,
                        in_features=ab_k,
                    )
                    del alpha_w, beta_w, ab_bf16, ab_g, ab_d, ab_q
                    layers.append(
                        BonsaiLayerWeights(
                            index=idx,
                            kind=kind,
                            attn_norm=attn_norm,
                            post_attn_norm=post_attn_norm,
                            ffn_up_gate=ffn_up_gate,
                            ffn_down=ffn_down,
                            attn_qkvz_packed=load_ptq1_concat(
                                (p + "attn_qkv.weight", p + "attn_gate.weight"),
                                p + "attn_qkvz_packed",
                            ),
                            ssm_out=load_ptq1(p + "ssm_out.weight", gdn_v_grouped=config.gdn_v_grouped),
                            ssm_alpha_beta=alpha_beta,
                            ssm_a=load_dense(p + "ssm_a", torch.float32),
                            ssm_dt_bias=load_dense(p + "ssm_dt.bias", torch.float32),
                            ssm_conv1d=load_dense(p + "ssm_conv1d.weight", torch.float32),
                            ssm_norm=load_dense(p + "ssm_norm.weight", torch.float32),
                        )
                    )

            mtp_weights = None
            if load_mtp and config.num_mtp_layers > 0:
                mp = f"blk.{config.num_layers}."
                mtp_weights = BonsaiMTPWeights(
                    enorm=load_dense(mp + "nextn.enorm.weight", torch.float32),
                    hnorm=load_dense(mp + "nextn.hnorm.weight", torch.float32),
                    eh_proj=load_q4(mp + "nextn.eh_proj.weight"),
                    attn_norm=load_dense(mp + "attn_norm.weight", torch.float32),
                    attn_kv_packed=load_q4_concat(
                        (mp + "attn_k.weight", mp + "attn_v.weight"),
                        mp + "attn_kv_packed",
                    ),
                    attn_q=load_q4(mp + "attn_q.weight"),
                    attn_q_norm=load_dense(mp + "attn_q_norm.weight", torch.float32),
                    attn_k_norm=load_dense(mp + "attn_k_norm.weight", torch.float32),
                    attn_output=load_q4(mp + "attn_output.weight"),
                    post_attn_norm=load_dense(mp + "post_attention_norm.weight", torch.float32),
                    ffn_gate=load_q4(mp + "ffn_gate.weight"),
                    ffn_up=load_q4(mp + "ffn_up.weight"),
                    ffn_down=load_q4(mp + "ffn_down.weight"),
                    shared_head_norm=load_dense(mp + "nextn.shared_head_norm.weight", torch.float32),
                )
                torch.cuda.empty_cache()
                storage = active_core_storage()
                if storage is not None:
                    storage.seal_low_window()

        vision_weights = None
        if load_vision:
            assert config.vision is not None
            vision_weights = load_vision_weights_q2q4_gptq(config.vision, device)
            total_bytes += vision_weights.allocated_bytes

        return cls(
            config=config,
            token_embd=token_embd,
            token_embd_inverse_hadamard=("token_embd.weight" in inverse_weights),
            output_norm=output_norm,
            output_head=output_head,
            hadamard_signs=signs_by_width,
            layers=tuple(layers),
            allocated_bytes=total_bytes,
            mtp=mtp_weights,
            vision=vision_weights,
        )
