# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 block-local dynamic depthwise convolution backed by Q8_0 projections."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .pq2_q8_linear import Q8Linear


@triton.jit
def _round_bf16(value):
    return tl.inline_asm_elementwise(
        "cvt.rn.bf16.f32 $0, $1;",
        constraints="=h,f",
        args=[value],
        dtype=tl.bfloat16,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _convolve(
    X, Delta, Base, Y,
    N: tl.constexpr,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    TAPS: tl.constexpr,
    DS: tl.constexpr,
    SIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, feature = offset // H, offset % H
    valid = offset < N * H
    total = tl.full((BLOCK,), 0, tl.bfloat16)
    for tap in tl.static_range(TAPS):
        x = tl.load(X + offset - tap * H, valid & (row % WIDTH >= tap), other=0).to(tl.float32)
        delta = tl.load(
            Delta + row * DS + (SIDE * TAPS + tap) * (H // GROUP) + feature // GROUP,
            valid,
            other=0,
        ).to(tl.float32)
        base = tl.load(Base + (SIDE * TAPS + tap) * H + feature, valid, other=0).to(tl.float32)
        coefficient = _round_bf16(base + delta)
        product = _round_bf16(coefficient.to(tl.float32) * x)
        total = _round_bf16(total.to(tl.float32) + product.to(tl.float32))
    tl.store(Y + offset, total, valid)


class Q8GroupedConvolution:
    """Block-local grouped dynamic convolution using a Q8_0 kernel projection."""

    def __init__(
        self,
        proj: Q8Linear,
        base: torch.Tensor,
        *,
        block_size: int,
        group_size: int,
    ):
        if base.ndim != 3 or base.shape[0] != 2:
            raise ValueError("dynamic convolution base must have shape (2, taps, hidden)")
        self.proj = proj
        self.base = base.contiguous()
        self.taps = int(base.shape[1])
        self.hidden = int(base.shape[2])
        self.block_size = int(block_size)
        self.group_size = int(group_size)
        if self.hidden % self.group_size != 0:
            raise ValueError("hidden size must be divisible by conv group size")
        if not 1 <= self.taps <= self.block_size:
            raise ValueError("conv taps must be in [1, block_size]")

    def _run_convolve(self, source: torch.Tensor, coefficients: torch.Tensor, side: int) -> torch.Tensor:
        tokens = source.shape[0]
        output = torch.empty_like(source)
        torch.library.wrap_triton(_convolve)[(triton.cdiv(source.numel(), 256),)](
            source,
            coefficients,
            self.base,
            output,
            tokens,
            self.hidden,
            self.group_size,
            self.block_size,
            self.taps,
            coefficients.stride(0),
            side,
            256,
        )
        return output

    def prepare(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.proj(source)
        before = self._run_convolve(source, coefficients, side=0)
        return before, coefficients

    def finish(self, source: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        return self._run_convolve(source, coefficients, side=1)
