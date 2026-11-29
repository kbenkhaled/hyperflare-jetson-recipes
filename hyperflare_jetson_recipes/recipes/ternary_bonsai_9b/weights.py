# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Load Ternary Bonsai 2 9B weights: aligned PQ2_0 trunk + Q8_0 ViT mmproj + Q8_0 DFlash2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch

from ignition.preparation.persistent import persistent_copy

from hyperflare_jetson_recipes.components.pq2_q8_linear import (
    repack_pq2_0_persistent,
    repack_q8_0_persistent,
)
from hyperflare_jetson_recipes.gguf_reader import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_PQ2_0,
    GGML_TYPE_Q8_0,
    GGUFReader,
)
from .config import Bonsai9BConfig


@dataclass
class PQ2Weight:
    name: str
    qs: torch.Tensor       # persistent int32 [N * (K // 128) * 8]
    scales: torch.Tensor   # persistent float16 [N * (K // 128)]
    out_features: int
    in_features: int
    hadamard: bool = False
    gdn_v_grouped: bool = False


@dataclass
class Q8Weight:
    name: str
    qs: torch.Tensor       # persistent int8 [N * (K // 32) * 32]
    scales: torch.Tensor   # persistent float16 [N * (K // 32)]
    out_features: int
    in_features: int


@dataclass
class Bonsai9BLayerWeights:
    index: int
    kind: str  # "linear_attention" or "full_attention"
    attn_norm: torch.Tensor          # F32 [4096]
    post_attn_norm: torch.Tensor     # F32 [4096]
    ffn_up_gate: PQ2Weight           # row-interleaved [2*12288, 4096]
    ffn_down: PQ2Weight              # [4096, 12288]
    # Full attention
    attn_qkv_packed: PQ2Weight | None = None
    attn_output: PQ2Weight | None = None
    attn_q_norm: torch.Tensor | None = None
    attn_k_norm: torch.Tensor | None = None
    # Linear attention (GDN)
    attn_qkvz_packed: PQ2Weight | None = None
    ssm_out: PQ2Weight | None = None
    ssm_alpha_beta: torch.Tensor | None = None  # BF16 [64, 4096]
    ssm_a: torch.Tensor | None = None           # F32 [32]
    ssm_dt_bias: torch.Tensor | None = None     # F32 [32]
    ssm_conv1d: torch.Tensor | None = None      # F32 [8192, 4]
    ssm_norm: torch.Tensor | None = None        # F32 [128]


@dataclass
class VisionBlockWeights:
    ln1_weight: torch.Tensor         # F32 [1152]
    ln1_bias: torch.Tensor           # F32 [1152]
    ln2_weight: torch.Tensor         # F32 [1152]
    ln2_bias: torch.Tensor           # F32 [1152]
    attn_qkv: Q8Weight               # [3456, 1152]
    attn_qkv_bias: torch.Tensor      # BF16 [3456]
    attn_out: Q8Weight               # [1152, 1152]
    attn_out_bias: torch.Tensor      # BF16 [1152]
    ffn_up: Q8Weight                 # [4304, 1152]
    ffn_up_bias: torch.Tensor        # BF16 [4304]
    ffn_down_weight: torch.Tensor    # BF16 [1152, 4304] (F16 in GGUF because 4304 % 32 != 0)
    ffn_down_bias: torch.Tensor      # BF16 [1152]


@dataclass
class Bonsai9BVisionWeights:
    patch_embd_weight: torch.Tensor     # BF16 [1152, 1536]
    patch_embd_bias: torch.Tensor       # BF16 [1152]
    position_embd_weight: torch.Tensor  # BF16 [2304, 1152]
    blocks: tuple[VisionBlockWeights, ...]
    post_ln_weight: torch.Tensor        # F32 [1152]
    post_ln_bias: torch.Tensor          # F32 [1152]
    mm_0: Q8Weight                      # [4608, 4608]
    mm_0_bias: torch.Tensor             # BF16 [4608]
    mm_2: Q8Weight                      # [4096, 4608]
    mm_2_bias: torch.Tensor             # BF16 [4096]
    allocated_bytes: int


@dataclass
class DFlashLayerWeights:
    index: int
    attn_norm: torch.Tensor          # F32 [4096]
    attn_conv_proj: Q8Weight         # [1024, 4096]
    attn_conv_base: torch.Tensor     # BF16 [2, 2, 4096]
    attn_qkv_packed: Q8Weight        # [6144, 4096]
    attn_q_norm: torch.Tensor        # F32 [128]
    attn_k_norm: torch.Tensor        # F32 [128]
    attn_output: Q8Weight            # [4096, 4096]
    ffn_norm: torch.Tensor           # F32 [4096]
    ffn_conv_proj: Q8Weight          # [1024, 4096]
    ffn_conv_base: torch.Tensor      # BF16 [2, 2, 4096]
    ffn_up_gate: Q8Weight            # row-interleaved [2*12288, 4096]
    ffn_down: Q8Weight               # [4096, 12288]


@dataclass
class Bonsai9BDFlashWeights:
    fc: Q8Weight                         # [4096, 32768]
    enc_output_norm: torch.Tensor        # F32 [4096]
    output_norm: torch.Tensor            # F32 [4096]
    context_kv_packed: Q8Weight          # [6 * 2 * 1024, 4096] = [12288, 4096]
    context_k_norms: torch.Tensor        # F32 [6, 128]
    layers: tuple[DFlashLayerWeights, ...]
    selector_hidden: Q8Weight            # [256, 4096]
    selector_predecessor: Q8Weight       # [248320, 256]
    selector_successor: Q8Weight         # [248320, 256]
    allocated_bytes: int


@dataclass
class Bonsai9BWeights:
    config: Bonsai9BConfig
    token_embd: PQ2Weight
    token_embd_inverse_hadamard: bool
    output_norm: torch.Tensor
    output_head: PQ2Weight
    hadamard_signs: dict[int, torch.Tensor]
    layers: tuple[Bonsai9BLayerWeights, ...]
    allocated_bytes: int
    vision: Bonsai9BVisionWeights | None = None
    dflash: Bonsai9BDFlashWeights | None = None

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        device: torch.device,
        *,
        load_vision: bool = False,
        load_dflash: bool = False,
        mmproj_path: str | Path | None = None,
        dflash_path: str | Path | None = None,
    ) -> Bonsai9BWeights:
        config = Bonsai9BConfig.load(
            snapshot,
            vision=load_vision,
            dflash=load_dflash,
            mmproj_path=mmproj_path,
            dflash_path=dflash_path,
        )
        total_bytes = 0

        def move_persistent(t: torch.Tensor) -> torch.Tensor:
            nonlocal total_bytes
            out = persistent_copy(t.to(device=device))
            total_bytes += out.nbytes
            return out

        def read_raw_u8(r: GGUFReader, name: str) -> torch.Tensor:
            mv = r.raw_bytes(name)
            arr = np.array(mv, dtype=np.uint8, copy=True)
            del mv
            return torch.from_numpy(arr)

        def load_pq2(r: GGUFReader, name: str, *, hadamard_set: set[str], gdn_v_grouped: bool = False) -> PQ2Weight:
            nonlocal total_bytes
            info = r.tensors[name]
            if info.ggml_type != GGML_TYPE_PQ2_0:
                raise ValueError(f"Expected PQ2_0 for {name}, got ggml_type={info.ggml_type}")
            out_f, in_f = int(info.shape[0]), int(info.shape[1])
            raw = read_raw_u8(r, name).to(device=device)
            qs, scales = repack_pq2_0_persistent(raw, out_f, in_f)
            del raw
            total_bytes += qs.nbytes + scales.nbytes
            return PQ2Weight(
                name=name,
                qs=qs,
                scales=scales,
                out_features=out_f,
                in_features=in_f,
                hadamard=(name in hadamard_set),
                gdn_v_grouped=gdn_v_grouped,
            )

        def load_pq2_packed(
            r: GGUFReader, names: tuple[str, ...], packed_name: str, *, hadamard_set: set[str], interleave: bool = False
        ) -> PQ2Weight:
            nonlocal total_bytes
            raw_parts = []
            out_dims = []
            in_f = None
            had = all(n in hadamard_set for n in names)
            for n in names:
                info = r.tensors[n]
                if info.ggml_type != GGML_TYPE_PQ2_0:
                    raise ValueError(f"Expected PQ2_0 for {n}, got ggml_type={info.ggml_type}")
                n_out, n_in = int(info.shape[0]), int(info.shape[1])
                if in_f is None:
                    in_f = n_in
                elif in_f != n_in:
                    raise ValueError(f"Mismatched in_features for {names}")
                out_dims.append(n_out)
                raw_parts.append(read_raw_u8(r, n))
            assert in_f is not None
            row_bytes = (in_f // 128) * 34
            if interleave:
                if len(raw_parts) != 2 or out_dims[0] != out_dims[1]:
                    raise ValueError(f"interleave requires 2 equal-height matrices, got {out_dims}")
                p0 = raw_parts[0].view(out_dims[0], row_bytes)
                p1 = raw_parts[1].view(out_dims[1], row_bytes)
                raw_cat = torch.stack((p0, p1), dim=1).reshape(-1).to(device=device)
                total_out = out_dims[0] * 2
            else:
                raw_cat = torch.cat(raw_parts, dim=0).to(device=device)
                total_out = sum(out_dims)
            del raw_parts
            qs, scales = repack_pq2_0_persistent(raw_cat, total_out, in_f)
            del raw_cat
            total_bytes += qs.nbytes + scales.nbytes
            return PQ2Weight(
                name=packed_name,
                qs=qs,
                scales=scales,
                out_features=out_dims[0] if interleave else total_out,
                in_features=in_f,
                hadamard=had,
                gdn_v_grouped=False,
            )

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
                    wi = int(w)
                    vec = torch.tensor(values[off : off + wi], dtype=torch.float32)
                    signs_by_width[wi] = move_persistent(vec)
                    off += wi

            token_embd = load_pq2(r, "token_embd.weight", hadamard_set=hadamard_weights)
            token_embd_inv = "token_embd.weight" in inverse_weights
            output_norm = move_persistent(r.read_tensor("output_norm.weight").float())
            output_head = load_pq2(r, "output.weight", hadamard_set=hadamard_weights)

            layers: list[Bonsai9BLayerWeights] = []
            for idx, kind in enumerate(config.layers):
                p = f"blk.{idx}."
                attn_norm = move_persistent(r.read_tensor(p + "attn_norm.weight").float())
                post_attn_norm = move_persistent(r.read_tensor(p + "post_attention_norm.weight").float())
                ffn_up_gate = load_pq2_packed(
                    r,
                    (p + "ffn_up.weight", p + "ffn_gate.weight"),
                    p + "ffn_up_gate",
                    hadamard_set=hadamard_weights,
                    interleave=True,
                )
                ffn_down = load_pq2(r, p + "ffn_down.weight", hadamard_set=hadamard_weights)

                if kind == "full_attention":
                    attn_qkv = load_pq2_packed(
                        r,
                        (p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"),
                        p + "attn_qkv_packed",
                        hadamard_set=hadamard_weights,
                    )
                    attn_output = load_pq2(r, p + "attn_output.weight", hadamard_set=hadamard_weights)
                    attn_q_norm = move_persistent(r.read_tensor(p + "attn_q_norm.weight").float())
                    attn_k_norm = move_persistent(r.read_tensor(p + "attn_k_norm.weight").float())
                    layers.append(
                        Bonsai9BLayerWeights(
                            index=idx,
                            kind=kind,
                            attn_norm=attn_norm,
                            post_attn_norm=post_attn_norm,
                            ffn_up_gate=ffn_up_gate,
                            ffn_down=ffn_down,
                            attn_qkv_packed=attn_qkv,
                            attn_output=attn_output,
                            attn_q_norm=attn_q_norm,
                            attn_k_norm=attn_k_norm,
                        )
                    )
                else:
                    attn_qkvz = load_pq2_packed(
                        r,
                        (p + "attn_qkv.weight", p + "attn_gate.weight"),
                        p + "attn_qkvz_packed",
                        hadamard_set=hadamard_weights,
                    )
                    ssm_out = load_pq2(
                        r,
                        p + "ssm_out.weight",
                        hadamard_set=hadamard_weights,
                        gdn_v_grouped=config.gdn_v_grouped,
                    )
                    alpha_w = r.read_tensor(p + "ssm_alpha.weight").to(torch.bfloat16)
                    beta_w = r.read_tensor(p + "ssm_beta.weight").to(torch.bfloat16)
                    ssm_alpha_beta = move_persistent(torch.cat((alpha_w, beta_w), dim=0).contiguous())
                    ssm_a = move_persistent(r.read_tensor(p + "ssm_a").float())
                    ssm_dt_bias = move_persistent(r.read_tensor(p + "ssm_dt.bias").float())
                    ssm_conv1d = move_persistent(r.read_tensor(p + "ssm_conv1d.weight").float())
                    ssm_norm = move_persistent(r.read_tensor(p + "ssm_norm.weight").float())
                    layers.append(
                        Bonsai9BLayerWeights(
                            index=idx,
                            kind=kind,
                            attn_norm=attn_norm,
                            post_attn_norm=post_attn_norm,
                            ffn_up_gate=ffn_up_gate,
                            ffn_down=ffn_down,
                            attn_qkvz_packed=attn_qkvz,
                            ssm_out=ssm_out,
                            ssm_alpha_beta=ssm_alpha_beta,
                            ssm_a=ssm_a,
                            ssm_dt_bias=ssm_dt_bias,
                            ssm_conv1d=ssm_conv1d,
                            ssm_norm=ssm_norm,
                        )
                    )

        vision_weights = None
        if load_vision:
            assert config.vision is not None
            vision_weights = _load_vision_weights(config.vision, device)
            total_bytes += vision_weights.allocated_bytes

        dflash_weights = None
        if load_dflash:
            assert config.dflash is not None
            dflash_weights = _load_dflash_weights(config.dflash, device)
            total_bytes += dflash_weights.allocated_bytes

        return cls(
            config=config,
            token_embd=token_embd,
            token_embd_inverse_hadamard=token_embd_inv,
            output_norm=output_norm,
            output_head=output_head,
            hadamard_signs=signs_by_width,
            layers=tuple(layers),
            allocated_bytes=total_bytes,
            vision=vision_weights,
            dflash=dflash_weights,
        )


def _read_raw_u8(r: GGUFReader, name: str) -> torch.Tensor:
    mv = r.raw_bytes(name)
    arr = np.array(mv, dtype=np.uint8, copy=True)
    del mv
    return torch.from_numpy(arr)


def _load_q8_weight(r: GGUFReader, name: str, device: torch.device) -> tuple[Q8Weight, int]:
    info = r.tensors[name]
    if info.ggml_type != GGML_TYPE_Q8_0:
        raise ValueError(f"Expected Q8_0 for {name}, got ggml_type={info.ggml_type}")
    out_f, in_f = int(info.shape[0]), int(info.shape[1])
    raw = _read_raw_u8(r, name).to(device=device)
    qs, scales = repack_q8_0_persistent(raw, out_f, in_f)
    del raw
    nbytes = qs.nbytes + scales.nbytes
    return Q8Weight(name=name, qs=qs, scales=scales, out_features=out_f, in_features=in_f), nbytes


def _load_q8_packed(
    r: GGUFReader,
    names: tuple[str, ...],
    packed_name: str,
    device: torch.device,
    *,
    interleave: bool = False,
) -> tuple[Q8Weight, int]:
    raw_parts = []
    out_dims = []
    in_f = None
    for n in names:
        info = r.tensors[n]
        if info.ggml_type != GGML_TYPE_Q8_0:
            raise ValueError(f"Expected Q8_0 for {n}, got ggml_type={info.ggml_type}")
        n_out, n_in = int(info.shape[0]), int(info.shape[1])
        if in_f is None:
            in_f = n_in
        elif in_f != n_in:
            raise ValueError(f"Mismatched in_features for {names}")
        out_dims.append(n_out)
        raw_parts.append(_read_raw_u8(r, n))
    assert in_f is not None
    row_bytes = (in_f // 32) * 34
    if interleave:
        if len(raw_parts) != 2 or out_dims[0] != out_dims[1]:
            raise ValueError(f"interleave requires 2 equal-height matrices, got {out_dims}")
        p0 = raw_parts[0].view(out_dims[0], row_bytes)
        p1 = raw_parts[1].view(out_dims[1], row_bytes)
        raw_cat = torch.stack((p0, p1), dim=1).reshape(-1).to(device=device)
        total_out = out_dims[0] * 2
    else:
        raw_cat = torch.cat(raw_parts, dim=0).to(device=device)
        total_out = sum(out_dims)
    del raw_parts
    qs, scales = repack_q8_0_persistent(raw_cat, total_out, in_f)
    del raw_cat
    nbytes = qs.nbytes + scales.nbytes
    return Q8Weight(
        name=packed_name,
        qs=qs,
        scales=scales,
        out_features=out_dims[0] if interleave else total_out,
        in_features=in_f,
    ), nbytes


def _load_vision_weights(cfg, device: torch.device) -> Bonsai9BVisionWeights:
    alloc = 0

    def move(t: torch.Tensor) -> torch.Tensor:
        nonlocal alloc
        out = persistent_copy(t.to(device=device))
        alloc += out.nbytes
        return out

    with GGUFReader(cfg.mmproj_path) as r:
        # Stack v.patch_embd.weight (1152, 3, 16, 16) and .1 (1152, 3, 16, 16) along temporal axis
        # -> (1152, 3, 2, 16, 16) -> (1152, 1536) matching Helios QWEN_IMAGE_LAYOUT [C=3, T=2, H=16, W=16].
        pw0 = r.read_tensor("v.patch_embd.weight").float()
        pw1 = r.read_tensor("v.patch_embd.weight.1").float()
        patch_w = torch.stack((pw0, pw1), dim=2).reshape(cfg.hidden_size, -1).to(torch.bfloat16).contiguous()
        patch_embd_weight = move(patch_w)
        patch_embd_bias = move(r.read_tensor("v.patch_embd.bias").to(torch.bfloat16))
        position_embd_weight = move(r.read_tensor("v.position_embd.weight").to(torch.bfloat16))

        blocks: list[VisionBlockWeights] = []
        for i in range(cfg.depth):
            p = f"v.blk.{i}."
            ln1_w = move(r.read_tensor(p + "ln1.weight").float())
            ln1_b = move(r.read_tensor(p + "ln1.bias").float())
            ln2_w = move(r.read_tensor(p + "ln2.weight").float())
            ln2_b = move(r.read_tensor(p + "ln2.bias").float())
            qkv_w, nb = _load_q8_weight(r, p + "attn_qkv.weight", device)
            alloc += nb
            qkv_b = move(r.read_tensor(p + "attn_qkv.bias").to(torch.bfloat16))
            out_w, nb = _load_q8_weight(r, p + "attn_out.weight", device)
            alloc += nb
            out_b = move(r.read_tensor(p + "attn_out.bias").to(torch.bfloat16))
            up_w, nb = _load_q8_weight(r, p + "ffn_up.weight", device)
            alloc += nb
            up_b = move(r.read_tensor(p + "ffn_up.bias").to(torch.bfloat16))
            down_info = r.tensors[p + "ffn_down.weight"]
            if down_info.ggml_type not in (GGML_TYPE_F16, GGML_TYPE_F32):
                raise ValueError(f"Expected F16/F32 for {p}ffn_down.weight, got {down_info.ggml_type}")
            down_w = move(r.read_tensor(p + "ffn_down.weight").to(torch.bfloat16).contiguous())
            down_b = move(r.read_tensor(p + "ffn_down.bias").to(torch.bfloat16))
            blocks.append(
                VisionBlockWeights(
                    ln1_weight=ln1_w,
                    ln1_bias=ln1_b,
                    ln2_weight=ln2_w,
                    ln2_bias=ln2_b,
                    attn_qkv=qkv_w,
                    attn_qkv_bias=qkv_b,
                    attn_out=out_w,
                    attn_out_bias=out_b,
                    ffn_up=up_w,
                    ffn_up_bias=up_b,
                    ffn_down_weight=down_w,
                    ffn_down_bias=down_b,
                )
            )

        post_ln_weight = move(r.read_tensor("v.post_ln.weight").float())
        post_ln_bias = move(r.read_tensor("v.post_ln.bias").float())
        mm_0, nb = _load_q8_weight(r, "mm.0.weight", device)
        alloc += nb
        mm_0_bias = move(r.read_tensor("mm.0.bias").to(torch.bfloat16))
        mm_2, nb = _load_q8_weight(r, "mm.2.weight", device)
        alloc += nb
        mm_2_bias = move(r.read_tensor("mm.2.bias").to(torch.bfloat16))

    return Bonsai9BVisionWeights(
        patch_embd_weight=patch_embd_weight,
        patch_embd_bias=patch_embd_bias,
        position_embd_weight=position_embd_weight,
        blocks=tuple(blocks),
        post_ln_weight=post_ln_weight,
        post_ln_bias=post_ln_bias,
        mm_0=mm_0,
        mm_0_bias=mm_0_bias,
        mm_2=mm_2,
        mm_2_bias=mm_2_bias,
        allocated_bytes=alloc,
    )


def _load_dflash_weights(cfg, device: torch.device) -> Bonsai9BDFlashWeights:
    alloc = 0

    def move(t: torch.Tensor) -> torch.Tensor:
        nonlocal alloc
        out = persistent_copy(t.to(device=device))
        alloc += out.nbytes
        return out

    with GGUFReader(cfg.dflash_path) as r:
        fc, nb = _load_q8_weight(r, "fc.weight", device)
        alloc += nb
        enc_output_norm = move(r.read_tensor("enc.output_norm.weight").float())
        output_norm = move(r.read_tensor("output_norm.weight").float())

        ctx_names = tuple(
            f"blk.{i}.attn_{kv}.weight"
            for i in range(cfg.num_layers)
            for kv in ("k", "v")
        )
        context_kv_packed, nb = _load_q8_packed(r, ctx_names, "dflash.context_kv_packed", device)
        alloc += nb

        k_norms_list = []
        layers: list[DFlashLayerWeights] = []
        for i in range(cfg.num_layers):
            p = f"blk.{i}."
            attn_norm = move(r.read_tensor(p + "attn_norm.weight").float())
            attn_conv_proj, nb = _load_q8_weight(r, p + "attn_conv_proj.weight", device)
            alloc += nb
            attn_conv_base = move(r.read_tensor(p + "attn_conv_base").to(torch.bfloat16).contiguous())
            attn_qkv, nb = _load_q8_packed(
                r,
                (p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"),
                p + "attn_qkv_packed",
                device,
            )
            alloc += nb
            q_norm = move(r.read_tensor(p + "attn_q_norm.weight").float())
            k_norm_cpu = r.read_tensor(p + "attn_k_norm.weight").float()
            k_norms_list.append(k_norm_cpu)
            k_norm = move(k_norm_cpu)
            attn_out, nb = _load_q8_weight(r, p + "attn_output.weight", device)
            alloc += nb
            ffn_norm = move(r.read_tensor(p + "ffn_norm.weight").float())
            ffn_conv_proj, nb = _load_q8_weight(r, p + "ffn_conv_proj.weight", device)
            alloc += nb
            ffn_conv_base = move(r.read_tensor(p + "ffn_conv_base").to(torch.bfloat16).contiguous())
            ffn_up_gate, nb = _load_q8_packed(
                r,
                (p + "ffn_up.weight", p + "ffn_gate.weight"),
                p + "ffn_up_gate",
                device,
                interleave=True,
            )
            alloc += nb
            ffn_down, nb = _load_q8_weight(r, p + "ffn_down.weight", device)
            alloc += nb
            layers.append(
                DFlashLayerWeights(
                    index=i,
                    attn_norm=attn_norm,
                    attn_conv_proj=attn_conv_proj,
                    attn_conv_base=attn_conv_base,
                    attn_qkv_packed=attn_qkv,
                    attn_q_norm=q_norm,
                    attn_k_norm=k_norm,
                    attn_output=attn_out,
                    ffn_norm=ffn_norm,
                    ffn_conv_proj=ffn_conv_proj,
                    ffn_conv_base=ffn_conv_base,
                    ffn_up_gate=ffn_up_gate,
                    ffn_down=ffn_down,
                )
            )

        context_k_norms = move(torch.stack(k_norms_list, dim=0).contiguous())
        sel_hidden, nb = _load_q8_weight(r, "selector_hidden.weight", device)
        alloc += nb
        sel_pred, nb = _load_q8_weight(r, "selector_predecessor.weight", device)
        alloc += nb
        sel_succ, nb = _load_q8_weight(r, "selector_successor.weight", device)
        alloc += nb

    return Bonsai9BDFlashWeights(
        fc=fc,
        enc_output_norm=enc_output_norm,
        output_norm=output_norm,
        context_kv_packed=context_kv_packed,
        context_k_norms=context_k_norms,
        layers=tuple(layers),
        selector_hidden=sel_hidden,
        selector_predecessor=sel_pred,
        selector_successor=sel_succ,
        allocated_bytes=alloc,
    )
