# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM87 FlashInfer FA2 paged attention with a GPU-side CUDA-graph planner."""

from __future__ import annotations

import math
import torch
import triton
import triton.language as tl

from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper, BatchPrefillWithRaggedKVCacheWrapper
from ignition.preparation.persistent import persistent_empty


@triton.jit
def _kv_write_kernel(
    key_ptr, value_ptr, k_cache_ptr, v_cache_ptr, slots_ptr,
    stride_k_t, stride_k_h, stride_k_d,
    stride_v_t, stride_v_h, stride_v_d,
    stride_kc_p, stride_kc_t, stride_kc_h, stride_kc_d,
    stride_vc_p, stride_vc_t, stride_vc_h, stride_vc_d,
    NUM_KV_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    D_K: tl.constexpr,
    D_V: tl.constexpr,
):
    tok = tl.program_id(0)
    slot = tl.load(slots_ptr + tok)
    if slot < 0:
        return
    page = slot // PAGE_SIZE
    off = slot % PAGE_SIZE
    offs_dk = tl.arange(0, D_K)
    offs_dv = tl.arange(0, D_V)
    for h in range(NUM_KV_HEADS):
        k_val = tl.load(key_ptr + tok * stride_k_t + h * stride_k_h + offs_dk * stride_k_d)
        tl.store(
            k_cache_ptr + page * stride_kc_p + off * stride_kc_t + h * stride_kc_h + offs_dk * stride_kc_d,
            k_val,
        )
        v_val = tl.load(value_ptr + tok * stride_v_t + h * stride_v_h + offs_dv * stride_v_d)
        tl.store(
            v_cache_ptr + page * stride_vc_p + off * stride_vc_t + h * stride_vc_h + offs_dv * stride_vc_d,
            v_val,
        )


def paged_kv_write(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    num_tokens, num_kv_heads, d_k = key.shape
    d_v = value.shape[2]
    page_size = k_cache.shape[1]
    _kv_write_kernel[(num_tokens,)](
        key, value, k_cache, v_cache, slot_mapping,
        key.stride(0), key.stride(1), key.stride(2),
        value.stride(0), value.stride(1), value.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        NUM_KV_HEADS=num_kv_heads,
        PAGE_SIZE=page_size,
        D_K=d_k,
        D_V=d_v,
        num_warps=4,
    )


@triton.jit
def _flashinfer_fa2_device_plan_kernel(
    pt_ptr, seqlens_ptr, cu_ptr,
    stride_pt_b, stride_pt_p,
    qo_indptr_ptr,
    kv_indptr_ptr,
    kv_indices_ptr,
    kv_last_len_ptr,
    req_idx_ptr,
    qo_tile_ptr,
    kv_tile_ptr,
    o_indptr_ptr,
    kv_chunk_ptr,
    total_rows_ptr,
    merge_indptr_ptr,
    valid_mask_ptr,
    BATCH_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    CTA_TILE_Q: tl.constexpr,
    PADDED_BATCH_SIZE: tl.constexpr,
    TOTAL_NUM_ROWS: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
    SPLIT_KV: tl.constexpr,
):
    # Single-thread device-side equivalent of FlashInfer's PrefillSplitQOKVIndptr.
    for b in range(BATCH_SIZE + 1):
        tl.store(qo_indptr_ptr + b, tl.load(cu_ptr + b))
    actual_total_rows = tl.load(cu_ptr + BATCH_SIZE)
    tl.store(total_rows_ptr, actual_total_rows)

    kv_cursor = 0
    max_eff_kv = 1
    tl.store(kv_indptr_ptr + 0, 0)
    for b in range(BATCH_SIZE):
        seqlen = tl.load(seqlens_ptr + b)
        q_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        if (seqlen > 0) & (q_len > 0):
            n_pages = (seqlen + PAGE_SIZE - 1) // PAGE_SIZE
            last_len = ((seqlen - 1) % PAGE_SIZE) + 1
        else:
            n_pages = 0
            last_len = 0
        for p in range(n_pages):
            page_id = tl.load(pt_ptr + b * stride_pt_b + p * stride_pt_p)
            tl.store(kv_indices_ptr + kv_cursor + p, page_id)
        kv_cursor += n_pages
        tl.store(kv_indptr_ptr + b + 1, kv_cursor)
        tl.store(kv_last_len_ptr + b, last_len)
        if WINDOW_LEFT >= 0:
            win_pages = (WINDOW_LEFT + CTA_TILE_Q + PAGE_SIZE - 1) // PAGE_SIZE
            eff = tl.minimum(win_pages, n_pages)
        else:
            eff = n_pages
        max_eff_kv = tl.maximum(max_eff_kv, eff)

    kv_chunk_pages = 1
    if SPLIT_KV:
        min_chunk = tl.maximum(128 // PAGE_SIZE, 1)
        lo = min_chunk
        hi = tl.maximum(max_eff_kv, min_chunk)
        for _ in range(16):
            mid = (lo + hi) // 2
            total_ctas = 0
            for b in range(BATCH_SIZE):
                q_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
                n_pages = tl.load(kv_indptr_ptr + b + 1) - tl.load(kv_indptr_ptr + b)
                if (q_len > 0) & (n_pages > 0):
                    if WINDOW_LEFT >= 0:
                        win_pages = (WINDOW_LEFT + CTA_TILE_Q + PAGE_SIZE - 1) // PAGE_SIZE
                        eff = tl.minimum(win_pages, n_pages)
                    else:
                        eff = n_pages
                    eff = tl.maximum(eff, 1)
                    num_tiles_q = (q_len * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
                    num_chunks = (eff + mid - 1) // mid
                    total_ctas += num_tiles_q * num_chunks
            if total_ctas <= PADDED_BATCH_SIZE:
                hi = mid
            else:
                lo = mid + 1
        kv_chunk_pages = hi
        tl.store(kv_chunk_ptr, kv_chunk_pages * PAGE_SIZE)
    else:
        tl.store(kv_chunk_ptr, 2147483647)

    cta_cursor = 0
    o_cursor = 0
    row_cursor = 0
    tl.store(o_indptr_ptr + 0, 0)
    if SPLIT_KV:
        tl.store(merge_indptr_ptr + 0, 0)

    for b in range(BATCH_SIZE):
        q_len = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        n_pages = tl.load(kv_indptr_ptr + b + 1) - tl.load(kv_indptr_ptr + b)
        has_work = (q_len > 0) & (n_pages > 0)
        if has_work:
            if WINDOW_LEFT >= 0:
                win_pages = (WINDOW_LEFT + CTA_TILE_Q + PAGE_SIZE - 1) // PAGE_SIZE
                eff = tl.minimum(win_pages, n_pages)
            else:
                eff = n_pages
            eff = tl.maximum(eff, 1)
            num_tiles_q = (q_len * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
            num_chunks = (eff + kv_chunk_pages - 1) // kv_chunk_pages if SPLIT_KV else 1
        else:
            num_tiles_q = 0
            num_chunks = 0
        for qt in range(num_tiles_q):
            for kt in range(num_chunks):
                tl.store(req_idx_ptr + cta_cursor, b)
                tl.store(qo_tile_ptr + cta_cursor, qt)
                tl.store(kv_tile_ptr + cta_cursor, kt)
                cta_cursor += 1
        if SPLIT_KV:
            for _ in range(q_len):
                o_cursor += num_chunks
                row_cursor += 1
                tl.store(merge_indptr_ptr + row_cursor, o_cursor)
        else:
            o_cursor += q_len if has_work else 0
        tl.store(o_indptr_ptr + b + 1, o_cursor)

    if SPLIT_KV:
        while row_cursor < TOTAL_NUM_ROWS:
            row_cursor += 1
            tl.store(merge_indptr_ptr + row_cursor, o_cursor)

    for i in range(PADDED_BATCH_SIZE):
        tl.store(valid_mask_ptr + i, (i < cta_cursor).to(tl.uint8))


class FlashInferFA2Workspace:
    """Shared persistent FlashInfer workspace reused sequentially across all graphs and layers."""

    def __init__(self, device: torch.device, *, float_bytes: int = 32 << 20, int_bytes: int = 8 << 20):
        self.device = device
        self.float_buf = persistent_empty((float_bytes,), torch.uint8, device)
        self.int_buf = persistent_empty((int_bytes,), torch.uint8, device)
        self._csr_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        csr = tuple(t for bufs in self._csr_cache.values() for t in bufs)
        return (self.float_buf, self.int_buf, *csr)

    def csr_buffers(self, batch_size: int, max_pages: int):
        key = (batch_size, max_pages)
        bufs = self._csr_cache.get(key)
        if bufs is None:
            bufs = (
                persistent_empty((batch_size + 1,), torch.int32, self.device),
                persistent_empty((batch_size + 1,), torch.int32, self.device),
                persistent_empty((max(1, batch_size * max_pages),), torch.int32, self.device),
                persistent_empty((batch_size,), torch.int32, self.device),
            )
            self._csr_cache[key] = bufs
        return bufs


_FLASHINFER_WRAPPERS: dict[int, BatchPrefillWithPagedKVCacheWrapper] = {}


@torch.library.custom_op("bonsai::flashinfer_fa2_run", mutates_args=("output", "float_buf"))
def _op_flashinfer_fa2_run(
    wrapper_id: int,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    output: torch.Tensor,
    int_buf: torch.Tensor,
    float_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_len: torch.Tensor,
) -> None:
    _FLASHINFER_WRAPPERS[wrapper_id].run(q, (k_cache, v_cache), out=output)


@torch.library.custom_op("bonsai::flashinfer_fa2_run_packed", mutates_args=("output", "float_buf"))
def _op_flashinfer_fa2_run_packed(
    wrapper_id: int,
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    layer_idx: int,
    num_layers: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    output: torch.Tensor,
    int_buf: torch.Tensor,
    float_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_len: torch.Tensor,
) -> None:
    packed = kv_cache_u8.view(torch.float8_e4m3fn).view(-1, num_layers, 2, page_size, num_kv_heads, head_dim)
    _FLASHINFER_WRAPPERS[wrapper_id].run(q, (packed[:, layer_idx, 0], packed[:, layer_idx, 1]), out=output)


@torch.library.custom_op("bonsai::flashinfer_fa2_run_packed_lse", mutates_args=("output", "lse", "float_buf"))
def _op_flashinfer_fa2_run_packed_lse(
    wrapper_id: int,
    q: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    layer_idx: int,
    num_layers: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    output: torch.Tensor,
    lse: torch.Tensor,
    int_buf: torch.Tensor,
    float_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_last_len: torch.Tensor,
) -> None:
    packed = kv_cache_u8.view(torch.float8_e4m3fn).view(-1, num_layers, 2, page_size, num_kv_heads, head_dim)
    _FLASHINFER_WRAPPERS[wrapper_id].run(
        q, (packed[:, layer_idx, 0], packed[:, layer_idx, 1]), out=output, lse=lse, return_lse=True,
    )


_FLASHINFER_RAGGED_WRAPPERS: dict[int, BatchPrefillWithRaggedKVCacheWrapper] = {}


@triton.jit
def _flashinfer_fa2_ragged_device_plan_kernel(
    cu_ptr,
    qo_indptr_ptr,
    kv_indptr_ptr,
    req_idx_ptr,
    qo_tile_ptr,
    kv_tile_ptr,
    o_indptr_ptr,
    kv_chunk_ptr,
    total_rows_ptr,
    merge_indptr_ptr,
    valid_mask_ptr,
    BATCH_SIZE: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    CTA_TILE_Q: tl.constexpr,
    PADDED_BATCH_SIZE: tl.constexpr,
    TOTAL_NUM_ROWS: tl.constexpr,
    SPLIT_KV: tl.constexpr,
):
    for b in range(BATCH_SIZE + 1):
        val = tl.load(cu_ptr + b)
        tl.store(qo_indptr_ptr + b, val)
        tl.store(kv_indptr_ptr + b, val)
    actual_total_rows = tl.load(cu_ptr + BATCH_SIZE)
    tl.store(total_rows_ptr, actual_total_rows)

    max_kv = 1
    for b in range(BATCH_SIZE):
        seq = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        max_kv = tl.maximum(max_kv, seq)

    kv_chunk = 2147483647
    if SPLIT_KV:
        min_chunk = 128
        lo = 1
        hi = tl.maximum((max_kv + min_chunk - 1) // min_chunk, 1)
        for _ in range(16):
            mid = (lo + hi) // 2
            chunk_toks = mid * min_chunk
            total_ctas = 0
            for b in range(BATCH_SIZE):
                seq = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
                if seq > 0:
                    num_tiles_q = (seq * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
                    num_chunks = (seq + chunk_toks - 1) // chunk_toks
                    total_ctas += num_tiles_q * num_chunks
            if total_ctas <= PADDED_BATCH_SIZE:
                hi = mid
            else:
                lo = mid + 1
        kv_chunk = hi * min_chunk
        tl.store(kv_chunk_ptr, kv_chunk)
    else:
        tl.store(kv_chunk_ptr, 2147483647)

    cta_cursor = 0
    o_cursor = 0
    row_cursor = 0
    tl.store(o_indptr_ptr + 0, 0)
    if SPLIT_KV:
        tl.store(merge_indptr_ptr + 0, 0)

    for b in range(BATCH_SIZE):
        seq = tl.load(cu_ptr + b + 1) - tl.load(cu_ptr + b)
        if seq > 0:
            num_tiles_q = (seq * GQA_GROUP + CTA_TILE_Q - 1) // CTA_TILE_Q
            num_chunks = (seq + kv_chunk - 1) // kv_chunk if SPLIT_KV else 1
        else:
            num_tiles_q = 0
            num_chunks = 0
        for qt in range(num_tiles_q):
            for kt in range(num_chunks):
                tl.store(req_idx_ptr + cta_cursor, b)
                tl.store(qo_tile_ptr + cta_cursor, qt)
                tl.store(kv_tile_ptr + cta_cursor, kt)
                cta_cursor += 1
        if SPLIT_KV:
            for _ in range(seq):
                o_cursor += num_chunks
                row_cursor += 1
                tl.store(merge_indptr_ptr + row_cursor, o_cursor)
        else:
            o_cursor += seq
        tl.store(o_indptr_ptr + b + 1, o_cursor)

    if SPLIT_KV:
        while row_cursor < TOTAL_NUM_ROWS:
            row_cursor += 1
            tl.store(merge_indptr_ptr + row_cursor, o_cursor)

    for i in range(PADDED_BATCH_SIZE):
        tl.store(valid_mask_ptr + i, (i < cta_cursor).to(tl.uint8))


@torch.library.custom_op("bonsai::flashinfer_fa2_ragged_run", mutates_args=("output", "float_buf"))
def _op_flashinfer_fa2_ragged_run(
    wrapper_id: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    output: torch.Tensor,
    int_buf: torch.Tensor,
    float_buf: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
) -> None:
    _FLASHINFER_RAGGED_WRAPPERS[wrapper_id].run(q, k, v, out=output)


class FlashInferRaggedAttention:
    """Native FlashInfer SM87 FA2 ragged non-causal self-attention with GPU-side CUDA-graph planner."""

    def __init__(
        self,
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_tokens: int,
        batch_size: int = 1,
        dtype: torch.dtype = torch.bfloat16,
        workspace: FlashInferFA2Workspace,
        causal: bool = False,
        sm_scale: float | None = None,
    ):
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.causal = causal
        self.sm_scale = (1.0 / math.sqrt(head_dim)) if sm_scale is None else float(sm_scale)
        self.device = workspace.device

        self.qo_indptr_buf = persistent_empty((batch_size + 1,), torch.int32, self.device)
        self.kv_indptr_buf = persistent_empty((batch_size + 1,), torch.int32, self.device)
        self.wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            workspace.float_buf,
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=self.qo_indptr_buf,
            kv_indptr_buf=self.kv_indptr_buf,
            backend="fa2",
        )
        self.wrapper._int_workspace_buffer = workspace.int_buf

        cu_h = torch.zeros(batch_size + 1, dtype=torch.int32)
        cu_h[1:] = max_tokens
        self.wrapper.plan(
            cu_h,
            cu_h,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim,
            head_dim_vo=head_dim,
            causal=causal,
            sm_scale=self.sm_scale,
            q_data_type=dtype,
            kv_data_type=dtype,
            o_data_type=dtype,
            disable_split_kv=True,
        )
        plan = tuple(int(x) for x in self.wrapper._plan_info)
        (
            self.padded_batch_size,
            self.total_num_rows,
            self.total_num_rows_offset,
            self.cta_tile_q,
            self.request_indices_offset,
            self.qo_tile_indices_offset,
            self.kv_tile_indices_offset,
            self.merge_indptr_offset,
            self.o_indptr_offset,
            self.kv_chunk_size_ptr_offset,
            self.v_offset,
            self.s_offset,
            self.block_valid_mask_offset,
            self.enable_cuda_graph,
            self.split_kv,
        ) = plan

        self._int_buf = self.wrapper._int_workspace_buffer
        self._float_buf = workspace.float_buf
        int_end = max(
            self.request_indices_offset + 4 * self.padded_batch_size,
            self.qo_tile_indices_offset + 4 * self.padded_batch_size,
            self.kv_tile_indices_offset + 4 * self.padded_batch_size,
            self.o_indptr_offset + 4 * (self.batch_size + 1),
            self.kv_chunk_size_ptr_offset + 4,
            self.total_num_rows_offset + 4,
            self.block_valid_mask_offset + self.padded_batch_size,
            (self.merge_indptr_offset + 4 * (self.total_num_rows + 1)) if self.split_kv else 0,
        )
        if int_end > self._int_buf.numel():
            raise ValueError(f"FlashInfer ragged int workspace requires {int_end} bytes, got {self._int_buf.numel()}")

        q_warm = torch.zeros((max_tokens, num_qo_heads, head_dim), dtype=dtype, device=self.device)
        k_warm = torch.zeros((max_tokens, num_kv_heads, head_dim), dtype=dtype, device=self.device)
        v_warm = torch.zeros((max_tokens, num_kv_heads, head_dim), dtype=dtype, device=self.device)
        o_warm = torch.zeros((max_tokens, num_qo_heads, head_dim), dtype=dtype, device=self.device)
        self.wrapper.run(q_warm, k_warm, v_warm, out=o_warm)
        torch.cuda.synchronize(self.device)
        self._wrapper_id = id(self.wrapper)
        _FLASHINFER_RAGGED_WRAPPERS[self._wrapper_id] = self.wrapper

    def scratch_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.qo_indptr_buf, self.kv_indptr_buf)

    def plan_device(self, cu_seqlens: torch.Tensor) -> None:
        ib = self._int_buf
        req_idx = ib[self.request_indices_offset : self.request_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        qo_tile = ib[self.qo_tile_indices_offset : self.qo_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        kv_tile = ib[self.kv_tile_indices_offset : self.kv_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        o_indptr = ib[self.o_indptr_offset : self.o_indptr_offset + 4 * (self.batch_size + 1)].view(torch.int32)
        kv_chunk = ib[self.kv_chunk_size_ptr_offset : self.kv_chunk_size_ptr_offset + 4].view(torch.int32)
        total_rows = ib[self.total_num_rows_offset : self.total_num_rows_offset + 4].view(torch.int32)
        valid_mask = ib[self.block_valid_mask_offset : self.block_valid_mask_offset + self.padded_batch_size]
        merge_indptr = (
            ib[self.merge_indptr_offset : self.merge_indptr_offset + 4 * (self.total_num_rows + 1)].view(torch.int32)
            if self.split_kv
            else o_indptr
        )
        torch.library.wrap_triton(_flashinfer_fa2_ragged_device_plan_kernel)[(1,)](
            cu_seqlens,
            self.qo_indptr_buf,
            self.kv_indptr_buf,
            req_idx,
            qo_tile,
            kv_tile,
            o_indptr,
            kv_chunk,
            total_rows,
            merge_indptr,
            valid_mask,
            BATCH_SIZE=self.batch_size,
            GQA_GROUP=self.num_qo_heads // self.num_kv_heads,
            CTA_TILE_Q=self.cta_tile_q,
            PADDED_BATCH_SIZE=self.padded_batch_size,
            TOTAL_NUM_ROWS=self.total_num_rows,
            SPLIT_KV=bool(self.split_kv),
            num_warps=1,
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        output: torch.Tensor,
        *,
        already_planned: bool = False,
    ) -> torch.Tensor:
        if not already_planned:
            self.plan_device(cu_seqlens)
        _op_flashinfer_fa2_ragged_run(
            self._wrapper_id, q, k, v, output,
            self._int_buf, self._float_buf,
            self.qo_indptr_buf, self.kv_indptr_buf,
        )
        return output


class FlashInferPagedAttention:
    """Native FlashInfer SM87 FA2 paged attention driven by a GPU-side planner."""

    def __init__(
        self,
        *,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: int,
        page_size: int,
        max_tokens: int,
        batch_size: int,
        max_pages: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        k_cache_sample: torch.Tensor,
        v_cache_sample: torch.Tensor,
        workspace: FlashInferFA2Workspace,
        causal: bool = True,
        window_left: int = -1,
        sm_scale: float | None = None,
        disable_split_kv: bool | None = None,
    ):
        self.num_qo_heads = num_qo_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim_qk = head_dim_qk
        self.head_dim_vo = head_dim_vo
        self.page_size = page_size
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.max_pages = max_pages
        self.causal = causal
        self.window_left = window_left
        self.sm_scale = (1.0 / math.sqrt(head_dim_qk)) if sm_scale is None else float(sm_scale)
        self.disable_split_kv = (max_tokens >= 256) if disable_split_kv is None else bool(disable_split_kv)
        self.device = workspace.device

        qo_buf, kv_indptr_buf, kv_indices_buf, kv_last_len_buf = workspace.csr_buffers(batch_size, max_pages)
        self.qo_indptr_buf = qo_buf
        self.paged_kv_indptr_buf = kv_indptr_buf
        self.paged_kv_indices_buf = kv_indices_buf
        self.paged_kv_last_page_len_buf = kv_last_len_buf

        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
            workspace.float_buf,
            "NHD",
            use_cuda_graph=True,
            qo_indptr_buf=qo_buf,
            paged_kv_indptr_buf=kv_indptr_buf,
            paged_kv_indices_buf=kv_indices_buf,
            paged_kv_last_page_len_buf=kv_last_len_buf,
            backend="fa2",
        )
        # Share the single persistent int_workspace_buffer across all graphs (executed serially).
        self.wrapper._int_workspace_buffer = workspace.int_buf

        # Plan once on host to obtain exact workspace byte offsets and JIT-compile the SM87 module.
        qo_h = torch.zeros(batch_size + 1, dtype=torch.int32)
        qo_h[1:] = max_tokens
        dummy_pages = min(max_pages, 32)
        kv_indptr_h = torch.arange(batch_size + 1, dtype=torch.int32) * dummy_pages
        kv_indices_h = torch.zeros(max(1, batch_size * dummy_pages), dtype=torch.int32)
        kv_last_h = torch.full((batch_size,), page_size, dtype=torch.int32)

        self.wrapper.plan(
            qo_h,
            kv_indptr_h,
            kv_indices_h,
            kv_last_h,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim_qk,
            head_dim_vo=head_dim_vo,
            page_size=page_size,
            causal=causal,
            window_left=window_left,
            sm_scale=self.sm_scale,
            q_data_type=q_dtype,
            kv_data_type=kv_dtype,
            o_data_type=q_dtype,
            disable_split_kv=self.disable_split_kv,
        )
        plan = tuple(int(x) for x in self.wrapper._plan_info)
        (
            self.padded_batch_size,
            self.total_num_rows,
            self.total_num_rows_offset,
            self.cta_tile_q,
            self.request_indices_offset,
            self.qo_tile_indices_offset,
            self.kv_tile_indices_offset,
            self.merge_indptr_offset,
            self.o_indptr_offset,
            self.kv_chunk_size_ptr_offset,
            self.v_offset,
            self.s_offset,
            self.block_valid_mask_offset,
            self.enable_cuda_graph,
            self.split_kv,
        ) = plan

        # Store base uint8 workspace buffer and byte offsets so torch.compile / aot_autograd
        # never sees multiple different-dtype input views of the same storage.
        self._int_buf = self.wrapper._int_workspace_buffer
        self._float_buf = workspace.float_buf
        int_end = max(
            self.request_indices_offset + 4 * self.padded_batch_size,
            self.qo_tile_indices_offset + 4 * self.padded_batch_size,
            self.kv_tile_indices_offset + 4 * self.padded_batch_size,
            self.o_indptr_offset + 4 * (self.batch_size + 1),
            self.kv_chunk_size_ptr_offset + 4,
            self.total_num_rows_offset + 4,
            self.block_valid_mask_offset + self.padded_batch_size,
            (self.merge_indptr_offset + 4 * (self.total_num_rows + 1)) if self.split_kv else 0,
        )
        if int_end > self._int_buf.numel():
            raise ValueError(f"FlashInfer int workspace plan requires {int_end} bytes, got {self._int_buf.numel()}")

        # Warm up once outside CUDA graph capture so FlashInfer finishes any JIT/module selection.
        q_warm = torch.zeros((max_tokens, num_qo_heads, head_dim_qk), dtype=q_dtype, device=self.device)
        o_warm = torch.zeros((max_tokens, num_qo_heads, head_dim_vo), dtype=q_dtype, device=self.device)
        self.wrapper.run(q_warm, (k_cache_sample, v_cache_sample), out=o_warm)
        torch.cuda.synchronize(self.device)
        self._wrapper_id = id(self.wrapper)
        _FLASHINFER_WRAPPERS[self._wrapper_id] = self.wrapper

    def plan_device(
        self,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
    ) -> None:
        ib = self._int_buf
        req_idx = ib[self.request_indices_offset : self.request_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        qo_tile = ib[self.qo_tile_indices_offset : self.qo_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        kv_tile = ib[self.kv_tile_indices_offset : self.kv_tile_indices_offset + 4 * self.padded_batch_size].view(torch.int32)
        o_indptr = ib[self.o_indptr_offset : self.o_indptr_offset + 4 * (self.batch_size + 1)].view(torch.int32)
        kv_chunk = ib[self.kv_chunk_size_ptr_offset : self.kv_chunk_size_ptr_offset + 4].view(torch.int32)
        total_rows = ib[self.total_num_rows_offset : self.total_num_rows_offset + 4].view(torch.int32)
        valid_mask = ib[self.block_valid_mask_offset : self.block_valid_mask_offset + self.padded_batch_size]
        merge_indptr = (
            ib[self.merge_indptr_offset : self.merge_indptr_offset + 4 * (self.total_num_rows + 1)].view(torch.int32)
            if self.split_kv
            else o_indptr
        )
        torch.library.wrap_triton(_flashinfer_fa2_device_plan_kernel)[(1,)](
            page_table, cache_seqlens, cu_seqlens_q,
            page_table.stride(0), page_table.stride(1),
            self.qo_indptr_buf,
            self.paged_kv_indptr_buf,
            self.paged_kv_indices_buf,
            self.paged_kv_last_page_len_buf,
            req_idx,
            qo_tile,
            kv_tile,
            o_indptr,
            kv_chunk,
            total_rows,
            merge_indptr,
            valid_mask,
            BATCH_SIZE=self.batch_size,
            PAGE_SIZE=self.page_size,
            GQA_GROUP=self.num_qo_heads // self.num_kv_heads,
            CTA_TILE_Q=self.cta_tile_q,
            PADDED_BATCH_SIZE=self.padded_batch_size,
            TOTAL_NUM_ROWS=self.total_num_rows,
            WINDOW_LEFT=self.window_left,
            SPLIT_KV=bool(self.split_kv),
            num_warps=1,
        )

    def __call__(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        output: torch.Tensor,
        *,
        already_planned: bool = False,
    ) -> torch.Tensor:
        if not already_planned:
            self.plan_device(page_table, cache_seqlens, cu_seqlens_q)
        _op_flashinfer_fa2_run(
            self._wrapper_id, q, k_cache, v_cache, output,
            self._int_buf, self._float_buf,
            self.qo_indptr_buf, self.paged_kv_indptr_buf,
            self.paged_kv_indices_buf, self.paged_kv_last_page_len_buf,
        )
        return output

    def run_packed(
        self,
        q: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        layer_idx: int,
        num_layers: int,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        output: torch.Tensor,
        *,
        already_planned: bool = False,
    ) -> torch.Tensor:
        if not already_planned:
            self.plan_device(page_table, cache_seqlens, cu_seqlens_q)
        _op_flashinfer_fa2_run_packed(
            self._wrapper_id, q, kv_cache_u8,
            layer_idx, num_layers, self.page_size, self.num_kv_heads, self.head_dim_qk,
            output,
            self._int_buf, self._float_buf,
            self.qo_indptr_buf, self.paged_kv_indptr_buf,
            self.paged_kv_indices_buf, self.paged_kv_last_page_len_buf,
        )
        return output

    def run_packed_lse(
        self,
        q: torch.Tensor,
        kv_cache_u8: torch.Tensor,
        layer_idx: int,
        num_layers: int,
        page_table: torch.Tensor,
        cache_seqlens: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        output: torch.Tensor,
        lse: torch.Tensor,
        *,
        already_planned: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not already_planned:
            self.plan_device(page_table, cache_seqlens, cu_seqlens_q)
        _op_flashinfer_fa2_run_packed_lse(
            self._wrapper_id, q, kv_cache_u8,
            layer_idx, num_layers, self.page_size, self.num_kv_heads, self.head_dim_qk,
            output, lse,
            self._int_buf, self._float_buf,
            self.qo_indptr_buf, self.paged_kv_indptr_buf,
            self.paged_kv_indices_buf, self.paged_kv_last_page_len_buf,
        )
        return output, lse
