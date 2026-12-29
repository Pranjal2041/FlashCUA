# SPDX-License-Identifier: Apache-2.0
"""Fast zero-sync, strided-Triton-gather QSA attention fallback for head_dim != 128 on CANN 9.2.1.

Drop-in replacement for `vllm_ascend/models/qwen4_exp/qsa_head256_fallback.py`
with prefill optimizations, host-provided `kv_len_cpu` zero-sync support, and
fused decode KV gather already integrated.

On non-contiguous fused KV-cache views (`pool[:, 0]` / `pool[:, 1]`), naive
fancy indexing triggers expensive `AsStrided`/`Slice` HBM copies per step.
This module provides fused strided Triton-Ascend kernels (explicit `int64`
strides, NPUGraph-safe) plus a zero-copy 3D dense paged `TND` FIA path.

Env vars:
  VLLM_QSA_HEAD256_BACKEND=auto|fia|bmm                    (default: auto)
  VLLM_QSA_HEAD256_GATHER_BACKEND=auto|triton|torch        (default: auto)
  VLLM_QSA_HEAD256_GATHER_BLOCK_R=32                       (default: 32)
  VLLM_QSA_HEAD256_PREFILL_MODE=auto|dense|exact_fia|union (default: auto)
  VLLM_QSA_HEAD256_DENSE_MAX_KV=8192                       (default: 8192)
  VLLM_QSA_HEAD256_FORCE_DENSE_PREFILL=0|1                 (default: 0)
  VLLM_QSA_HEAD256_PREFILL_FIA=0|1                         (union mode only)
  VLLM_QSA_HEAD256_EXACT_BMM=0|1                           (default: 0)
  VLLM_QSA_HEAD256_CHUNK_ROWS=512                          (default: 512)
"""

from __future__ import annotations

import os

import torch

GBSA_COMPRESS_RATIO = 4
GBSA_PAGE_SIZE = 128

_BACKEND = os.environ.get("VLLM_QSA_HEAD256_BACKEND", "auto").lower()
_GATHER_BACKEND = os.environ.get("VLLM_QSA_HEAD256_GATHER_BACKEND", "auto").lower()
_GATHER_BLOCK_R = int(os.environ.get("VLLM_QSA_HEAD256_GATHER_BLOCK_R", "32") or "32")
_PREFILL_MODE = os.environ.get("VLLM_QSA_HEAD256_PREFILL_MODE", "auto").lower()
_DENSE_MAX_KV = int(os.environ.get("VLLM_QSA_HEAD256_DENSE_MAX_KV", "8192") or "8192")
_FORCE_DENSE_PREFILL = os.environ.get("VLLM_QSA_HEAD256_FORCE_DENSE_PREFILL", "0") == "1"
_PREFILL_FIA = os.environ.get("VLLM_QSA_HEAD256_PREFILL_FIA", "0") == "1"
_EXACT_BMM = os.environ.get("VLLM_QSA_HEAD256_EXACT_BMM", "0") == "1"
_DEFAULT_CHUNK_ROWS = int(os.environ.get("VLLM_QSA_HEAD256_CHUNK_ROWS", "512") or "512")
_DENSE_MASK_SIZE = max(2048, int(os.environ.get("VLLM_QSA_DENSE_MASK_SIZE", "2048") or "2048"))  # FCUA_QSA_V5_PREFILL_OPT
_HOIST_PREFIX = os.environ.get("VLLM_QSA_HOIST_PREFIX", "0") == "1"
_FAST_DECODE_GATHER = os.environ.get("VLLM_QSA_FAST_DECODE_GATHER", "0") == "1"  # [FCUA_QSA_FAST_DECODE_GATHER]
_FAST_GATHER_PIDS = max(3, int(os.environ.get("VLLM_QSA_DECODE_GATHER_PIDS", "48") or "48"))

_HAS_NPU_FIA = False
_torch_npu = None
try:
    import torch_npu as _tnpu  # type: ignore[import-not-found]

    if hasattr(_tnpu, "npu_fused_infer_attention_score"):
        _torch_npu = _tnpu
        _HAS_NPU_FIA = True
except Exception:
    pass

_HAS_TRITON = False
_triton = None
_tl = None
try:
    import triton as _tr  # type: ignore[import-not-found]
    import triton.language as _tr_l  # type: ignore[import-not-found]

    _triton = _tr
    _tl = _tr_l
    _HAS_TRITON = True
except Exception:
    pass

_CONST_CACHE: dict[
    tuple[torch.device, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}
_CAUSAL_MASK_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_consts(device: torch.device, num_groups: int):
    key = (device, num_groups)
    entry = _CONST_CACHE.get(key)
    if entry is None:
        grp_off = torch.arange(GBSA_COMPRESS_RATIO, dtype=torch.int32, device=device)
        tail_off = torch.arange(GBSA_COMPRESS_RATIO - 1, dtype=torch.int32, device=device)
        grp_pos = torch.arange(num_groups, dtype=torch.int32, device=device)
        neg_inf = torch.tensor(-1e30, dtype=torch.float32, device=device)
        zero_i64 = torch.zeros(1, dtype=torch.long, device=device)
        entry = (grp_off, tail_off, grp_pos, neg_inf, zero_i64)
        _CONST_CACHE[key] = entry
    return entry


def _get_dense_causal_mask(device: torch.device) -> torch.Tensor:
    """Cached [2048, 2048] int8 upper-tri mask matching AttentionMaskBuilder."""
    mask = _CAUSAL_MASK_CACHE.get(device)
    if mask is None:
        mask = torch.triu(
            torch.ones(_DENSE_MASK_SIZE, _DENSE_MASK_SIZE, dtype=torch.int8, device=device),
            diagonal=1,
        )
        _CAUSAL_MASK_CACHE[device] = mask
    return mask


def warmup_head256_consts(device: torch.device, num_groups: int = 512) -> None:
    _get_consts(device, num_groups)
    if _HAS_NPU_FIA and device.type == "npu":
        _get_dense_causal_mask(device)


def _use_decode_fia(device: torch.device) -> bool:
    if _BACKEND == "bmm":
        return False
    if _BACKEND == "fia":
        return _HAS_NPU_FIA
    return _HAS_NPU_FIA and device.type == "npu"


def _use_triton_gather(k_flat: torch.Tensor, v_flat: torch.Tensor) -> bool:
    if _GATHER_BACKEND == "torch" or not _HAS_TRITON:
        return False
    d = int(k_flat.shape[3])
    is_pow2_d = d > 0 and (d & (d - 1)) == 0
    if not is_pow2_d:
        return False
    if k_flat.stride(3) != 1 or v_flat.stride(3) != 1:
        return False
    if _GATHER_BACKEND == "triton":
        return k_flat.device.type == "npu"
    return k_flat.device.type == "npu"


if _HAS_TRITON:
    @_triton.jit
    def _fused_sparse_kv_gather_kernel(
        K_ptr,
        V_ptr,
        Idx_ptr,      # [T, G] int32
        Cnt_ptr,      # [T] int32
        Vis_ptr,      # [T] int32
        BT_ptr,       # [T, max_pages] int32
        OutK_ptr,     # [T, S, H_kv, D]
        OutV_ptr,     # [T, S, H_kv, D]
        OutMask_ptr,  # [T, S] uint8 (1=masked out, 0=valid; ready for FIA!)
        n_rows,       # T * S
        S_val,        # G * 4 + 3
        G_tok,        # G * 4
        max_pages,
        num_blocks,
        k_s0, k_s1, k_s2,
        v_s0, v_s1, v_s2,
        idx_st, idx_sg,
        cnt_st,
        vis_st,
        bt_st, bt_sp,
        H_KV: _tl.constexpr,
        D_VAL: _tl.constexpr,
        BLOCK_R: _tl.constexpr,
    ):
        pid_r = _tl.program_id(0)
        h_idx = _tl.program_id(1)
        offs_r = pid_r * BLOCK_R + _tl.arange(0, BLOCK_R)
        rmask = offs_r < n_rows

        t = offs_r // S_val
        s = offs_r - t * S_val

        cnt = _tl.load(Cnt_ptr + t * cnt_st, mask=rmask, other=0)
        vis = _tl.load(Vis_ptr + t * vis_st, mask=rmask, other=0)

        is_grp = s < G_tok
        g_col = s >> 2
        g_lane = s & 3
        in_grp = rmask & is_grp & (g_col < cnt)
        g_id = _tl.load(Idx_ptr + t * idx_st + g_col * idx_sg, mask=in_grp, other=-1)
        pos_grp = (g_id << 2) + g_lane

        tail_lane = s - G_tok
        pos_tail = (vis & (-4)) + tail_lane

        pos = _tl.where(is_grp, pos_grp, pos_tail)
        valid_pos = rmask & _tl.where(is_grp, (g_col < cnt) & (g_id >= 0), True) & (pos >= 0) & (pos < vis)

        page_idx = pos >> 7
        page_off = pos & 127
        in_bt = valid_pos & (page_idx >= 0) & (page_idx < max_pages)
        safe_pidx = _tl.where(in_bt, page_idx, 0)
        phys_p = _tl.load(BT_ptr + t * bt_st + safe_pidx * bt_sp, mask=in_bt, other=0).to(_tl.int64)
        ok = in_bt & (phys_p >= 0) & (phys_p < num_blocks)

        if h_idx == 0:
            # FIA BSND mask: 1 = masked out, 0 = attend.
            masked_out = _tl.where(ok, 0, 1).to(_tl.uint8)
            _tl.store(OutMask_ptr + offs_r, masked_out, mask=rmask)

        offs_d = _tl.arange(0, D_VAL)
        po = page_off.to(_tl.int64)
        k_base = phys_p * k_s0 + po * k_s1 + h_idx * k_s2
        v_base = phys_p * v_s0 + po * v_s1 + h_idx * v_s2
        load_m = ok[:, None]
        kv_k = _tl.load(K_ptr + k_base[:, None] + offs_d[None, :], mask=load_m, other=0.0)
        kv_v = _tl.load(V_ptr + v_base[:, None] + offs_d[None, :], mask=load_m, other=0.0)

        out_off = ((offs_r.to(_tl.int64) * H_KV + h_idx) * D_VAL)[:, None] + offs_d[None, :]
        _tl.store(OutK_ptr + out_off, kv_k, mask=rmask[:, None])
        _tl.store(OutV_ptr + out_off, kv_v, mask=rmask[:, None])

    @_triton.jit  # [FCUA_QSA_FAST_DECODE_GATHER]
    def _fused_sparse_kv_gather_group_kernel(
        K_ptr,
        V_ptr,
        Idx_ptr,      # [T, G] int32
        Cnt_ptr,      # [T] int32
        Vis_ptr,      # [T] int32
        BT_ptr,       # [T, max_pages] int32
        OutK_ptr,     # [T, S, H_kv, D]
        OutV_ptr,     # [T, S, H_kv, D]
        OutMask_ptr,  # [T, S] uint8 (1=masked out, 0=valid)
        T_val,
        G_val,
        S_val,        # G * 4 + 3
        max_pages,
        num_blocks,
        num_pids,
        k_s0,
        v_s0,
        idx_st, idx_sg,
        cnt_st,
        vis_st,
        bt_st, bt_sp,
        TOK_ELEMS: _tl.constexpr,   # H_KV * D_VAL
        GRP_ELEMS: _tl.constexpr,   # 4 * H_KV * D_VAL
    ):
        pid = _tl.program_id(0)
        offs_g = _tl.arange(0, GRP_ELEMS)
        offs_t = _tl.arange(0, TOK_ELEMS)
        offs_m4 = _tl.arange(0, 4)
        zeros_g = _tl.zeros((GRP_ELEMS,), dtype=OutK_ptr.dtype.element_ty)
        zeros_t = _tl.zeros((TOK_ELEMS,), dtype=OutK_ptr.dtype.element_ty)
        ones_4 = _tl.full((4,), 1, dtype=_tl.uint8)
        zeros_4 = _tl.zeros((4,), dtype=_tl.uint8)
        one_u8 = _tl.full((1,), 1, dtype=_tl.uint8)
        zero_u8 = _tl.zeros((1,), dtype=_tl.uint8)
        g_tok = G_val * 4
        n_iters = _tl.where(pid < G_val, (G_val - 1 - pid) // num_pids + 1, 0)

        for t in _tl.range(0, T_val):
            cnt = _tl.load(Cnt_ptr + t * cnt_st).to(_tl.int32)
            vis = _tl.load(Vis_ptr + t * vis_st).to(_tl.int32)
            vis_groups = _tl.where(vis >= 0, vis >> 2, 0)
            idx_row = Idx_ptr + t * idx_st
            bt_row = BT_ptr + t * bt_st
            out_k_row = OutK_ptr + t.to(_tl.int64) * S_val * TOK_ELEMS
            out_v_row = OutV_ptr + t.to(_tl.int64) * S_val * TOK_ELEMS
            out_m_row = OutMask_ptr + t.to(_tl.int64) * S_val

            for step in _tl.range(0, n_iters):
                g_col = pid + step * num_pids
                out_s = g_col * 4
                ok_base = out_s.to(_tl.int64) * TOK_ELEMS
                in_cnt = g_col < cnt
                g_id = _tl.load(idx_row + g_col * idx_sg, mask=in_cnt, other=-1).to(_tl.int32)
                in_g = in_cnt & (g_id >= 0) & (g_id < vis_groups)
                page_idx = g_id >> 5
                in_bt = in_g & (page_idx >= 0) & (page_idx < max_pages)
                safe_pidx = _tl.where(in_bt, page_idx, 0)
                phys_p = _tl.load(bt_row + safe_pidx * bt_sp, mask=in_bt, other=-1).to(_tl.int64)
                ok = in_bt & (phys_p >= 0) & (phys_p < num_blocks)
                if ok:
                    page_off_base = ((g_id & 31) << 2).to(_tl.int64)
                    k_off = phys_p * k_s0 + page_off_base * TOK_ELEMS
                    v_off = phys_p * v_s0 + page_off_base * TOK_ELEMS
                    _tl.store(out_k_row + ok_base + offs_g, _tl.load(K_ptr + k_off + offs_g))
                    _tl.store(out_v_row + ok_base + offs_g, _tl.load(V_ptr + v_off + offs_g))
                    _tl.store(out_m_row + out_s + offs_m4, zeros_4)
                else:
                    _tl.store(out_k_row + ok_base + offs_g, zeros_g)
                    _tl.store(out_v_row + ok_base + offs_g, zeros_g)
                    _tl.store(out_m_row + out_s + offs_m4, ones_4)

            # 3 residual tail tokens handled across pid in {0, 1, 2}.
            if pid < 3:
                tail_lane = pid
                pos = (vis & (-4)) + tail_lane
                out_s = g_tok + tail_lane
                ot_base = out_s.to(_tl.int64) * TOK_ELEMS
                t_pidx = pos >> 7
                t_in_bt = (pos >= 0) & (pos < vis) & (t_pidx >= 0) & (t_pidx < max_pages)
                t_safe_pidx = _tl.where(t_in_bt, t_pidx, 0)
                t_phys = _tl.load(bt_row + t_safe_pidx * bt_sp, mask=t_in_bt, other=-1).to(_tl.int64)
                t_ok = t_in_bt & (t_phys >= 0) & (t_phys < num_blocks)
                if t_ok:
                    t_poff = (pos & 127).to(_tl.int64)
                    tk_off = t_phys * k_s0 + t_poff * TOK_ELEMS
                    tv_off = t_phys * v_s0 + t_poff * TOK_ELEMS
                    _tl.store(out_k_row + ot_base + offs_t, _tl.load(K_ptr + tk_off + offs_t))
                    _tl.store(out_v_row + ot_base + offs_t, _tl.load(V_ptr + tv_off + offs_t))
                    _tl.store(out_m_row + out_s + _tl.arange(0, 1), zero_u8)
                else:
                    _tl.store(out_k_row + ot_base + offs_t, zeros_t)
                    _tl.store(out_v_row + ot_base + offs_t, zeros_t)
                    _tl.store(out_m_row + out_s + _tl.arange(0, 1), one_u8)

    @_triton.jit
    def _fused_paged_prefix_gather_kernel(
        K_ptr,
        V_ptr,
        BT_ptr,      # [max_pages] int32
        OutK_ptr,    # [kv_len, H_kv, D]
        OutV_ptr,    # [kv_len, H_kv, D]
        kv_len,
        max_pages,
        num_blocks,
        k_s0, k_s1, k_s2,
        v_s0, v_s1, v_s2,
        bt_sp,
        H_KV: _tl.constexpr,
        D_VAL: _tl.constexpr,
        BLOCK_R: _tl.constexpr,
    ):
        pid_r = _tl.program_id(0)
        h_idx = _tl.program_id(1)
        offs_r = pid_r * BLOCK_R + _tl.arange(0, BLOCK_R)
        rmask = offs_r < kv_len

        page_idx = offs_r >> 7
        page_off = offs_r & 127
        in_bt = rmask & (page_idx >= 0) & (page_idx < max_pages)
        safe_pidx = _tl.where(in_bt, page_idx, 0)
        phys_p = _tl.load(BT_ptr + safe_pidx * bt_sp, mask=in_bt, other=0).to(_tl.int64)
        ok = in_bt & (phys_p >= 0) & (phys_p < num_blocks)

        offs_d = _tl.arange(0, D_VAL)
        po = page_off.to(_tl.int64)
        k_base = phys_p * k_s0 + po * k_s1 + h_idx * k_s2
        v_base = phys_p * v_s0 + po * v_s1 + h_idx * v_s2
        load_m = ok[:, None]
        kv_k = _tl.load(K_ptr + k_base[:, None] + offs_d[None, :], mask=load_m, other=0.0)
        kv_v = _tl.load(V_ptr + v_base[:, None] + offs_d[None, :], mask=load_m, other=0.0)

        out_off = ((offs_r.to(_tl.int64) * H_KV + h_idx) * D_VAL)[:, None] + offs_d[None, :]
        _tl.store(OutK_ptr + out_off, kv_k, mask=rmask[:, None])
        _tl.store(OutV_ptr + out_off, kv_v, mask=rmask[:, None])


def _gather_tokens_from_paged_kv(
    k_flat: torch.Tensor,                # [num_blocks, PAGE, H_kv, D]
    v_flat: torch.Tensor,                # [num_blocks, PAGE, H_kv, D]
    tok_pos: torch.Tensor,               # [..., S] int32/int64
    tok_valid: torch.Tensor,             # [..., S] bool
    row_block_table_long: torch.Tensor,  # [R, max_pages] or [max_pages] int64
    *,
    num_blocks: int,
    zero_i64: torch.Tensor,
    zero_val: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Paged KV gather with pre-attention zero-masking (no full-pool AsStrided!)."""
    max_pages = row_block_table_long.shape[-1]
    page_idx = torch.div(tok_pos, GBSA_PAGE_SIZE, rounding_mode="floor").clamp(0, max(max_pages - 1, 0)).to(torch.long)
    page_off = torch.bitwise_and(tok_pos, GBSA_PAGE_SIZE - 1).to(torch.long)
    if row_block_table_long.ndim == 2:
        phys_page = torch.gather(row_block_table_long, 1, page_idx)
    else:
        phys_page = row_block_table_long.index_select(0, page_idx.reshape(-1)).view_as(page_idx)
    shape = tok_pos.shape
    h_kv, d = k_flat.shape[2], k_flat.shape[3]
    flat_p = phys_page.clamp(0, num_blocks - 1).reshape(-1)
    flat_o = page_off.clamp(0, GBSA_PAGE_SIZE - 1).reshape(-1)
    vmask = tok_valid.view(*shape, 1, 1)

    # On NPU fused KV pool (pool[:, 0] / pool[:, 1]), avoid k_flat[flat_p, flat_o]
    # which triggers 981 MB AsStrided/Slice copies; use 2D strided view + index_select.
    if (
        k_flat.device.type == "npu"
        and k_flat.stride(1) == h_kv * d
        and k_flat.stride(2) == d
        and k_flat.stride(3) == 1
        and k_flat.stride(0) % (h_kv * d) == 0
        and v_flat.stride(1) == h_kv * d
        and v_flat.stride(2) == d
        and v_flat.stride(3) == 1
        and v_flat.stride(0) % (h_kv * d) == 0
    ):
        k_rows_per_blk = k_flat.stride(0) // (h_kv * d)
        v_rows_per_blk = v_flat.stride(0) // (h_kv * d)
        k_2d = torch.as_strided(k_flat, size=(num_blocks * k_rows_per_blk, h_kv * d), stride=(h_kv * d, 1))
        v_2d = torch.as_strided(v_flat, size=(num_blocks * v_rows_per_blk, h_kv * d), stride=(h_kv * d, 1))
        k_raw = k_2d.index_select(0, flat_p * k_rows_per_blk + flat_o).view(*shape, h_kv, d)
        v_raw = v_2d.index_select(0, flat_p * v_rows_per_blk + flat_o).view(*shape, h_kv, d)
        return torch.where(vmask, k_raw, zero_val), torch.where(vmask, v_raw, zero_val)

    k_sel = torch.where(vmask, k_flat[flat_p, flat_o].view(*shape, h_kv, d), zero_val)
    v_sel = torch.where(vmask, v_flat[flat_p, flat_o].view(*shape, h_kv, d), zero_val)
    return k_sel, v_sel


def _gather_prefix_from_paged_kv(
    k_flat: torch.Tensor,         # [num_blocks, PAGE, H_kv, D]
    v_flat: torch.Tensor,         # [num_blocks, PAGE, H_kv, D]
    req_block_table: torch.Tensor,# [max_pages] int32/int64
    kv_len: int,
    *,
    num_blocks: int,
    zero_i64: torch.Tensor,
    zero_val: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather contiguous prefix [0..kv_len) via fused strided Triton kernel on NPU."""
    h_kv, d = int(k_flat.shape[2]), int(k_flat.shape[3])
    max_pages = int(req_block_table.shape[0])
    if _use_triton_gather(k_flat, v_flat) and req_block_table.dtype == torch.int32:
        k_out = torch.empty((kv_len, h_kv, d), dtype=k_flat.dtype, device=k_flat.device)
        v_out = torch.empty((kv_len, h_kv, d), dtype=v_flat.dtype, device=v_flat.device)
        br = _GATHER_BLOCK_R
        grid = (_triton.cdiv(kv_len, br), h_kv)
        _fused_paged_prefix_gather_kernel[grid](
            k_flat, v_flat, req_block_table, k_out, v_out,
            kv_len, max_pages, num_blocks,
            int(k_flat.stride(0)), int(k_flat.stride(1)), int(k_flat.stride(2)),
            int(v_flat.stride(0)), int(v_flat.stride(1)), int(v_flat.stride(2)),
            int(req_block_table.stride(0)),
            H_KV=h_kv, D_VAL=d, BLOCK_R=br,
        )
        return k_out, v_out

    kv_pos = torch.arange(kv_len, dtype=torch.int64, device=k_flat.device)
    kv_valid = kv_pos < kv_len
    return _gather_tokens_from_paged_kv(
        k_flat, v_flat, kv_pos, kv_valid, req_block_table.to(torch.long),
        num_blocks=num_blocks, zero_i64=zero_i64, zero_val=zero_val,
    )


def _decode_sparse_attention(
    query: torch.Tensor,           # [T, H_q, D]
    k_flat: torch.Tensor,          # [num_blocks, PAGE, H_kv, D]
    v_flat: torch.Tensor,          # [num_blocks, PAGE, H_kv, D]
    sparse_idx: torch.Tensor,      # [H_kv, T, G] int32 (identical across H_kv)
    sparse_count: torch.Tensor,    # [H_kv, T] int32
    visible_lens: torch.Tensor,    # [T] int32
    row_block_table: torch.Tensor, # [T, max_pages] int32
    *,
    scale: float,
    num_blocks: int,
) -> torch.Tensor:
    """Zero-sync, NPUGraph-safe exact decode/MTP-verify sparse attention."""
    rows, h_q, d = int(query.shape[0]), int(query.shape[1]), int(query.shape[2])
    h_kv = int(k_flat.shape[2])
    g_per_kv = h_q // h_kv
    num_groups = int(sparse_idx.shape[2])

    grp_off, tail_off, grp_pos, neg_inf, zero_i64 = _get_consts(query.device, num_groups)
    zero_val = query.new_zeros((1,))

    idx_0 = sparse_idx[0]
    cnt_0 = sparse_count[0]

    if (
        _use_triton_gather(k_flat, v_flat)
        and idx_0.dtype == torch.int32
        and cnt_0.dtype == torch.int32
        and visible_lens.dtype == torch.int32
        and row_block_table.dtype == torch.int32
    ):
        g_tok = num_groups * GBSA_COMPRESS_RATIO
        s_kv = g_tok + (GBSA_COMPRESS_RATIO - 1)
        max_pages = int(row_block_table.shape[1])
        k_sel = torch.empty((rows, s_kv, h_kv, d), dtype=k_flat.dtype, device=k_flat.device)
        v_sel = torch.empty((rows, s_kv, h_kv, d), dtype=v_flat.dtype, device=v_flat.device)
        mask_u8 = torch.empty((rows, s_kv), dtype=torch.uint8, device=query.device)
        tok_elems = h_kv * d
        if (  # [FCUA_QSA_FAST_DECODE_GATHER]
            _FAST_DECODE_GATHER
            and num_groups > 0
            and (h_kv & (h_kv - 1)) == 0
            and k_flat.stride(1) == tok_elems
            and k_flat.stride(2) == d
            and v_flat.stride(1) == tok_elems
            and v_flat.stride(2) == d
            and k_flat.dtype == v_flat.dtype
        ):
            n_pids = min(max(num_groups, 3), _FAST_GATHER_PIDS)
            _fused_sparse_kv_gather_group_kernel[(n_pids,)](
                k_flat, v_flat,
                idx_0, cnt_0, visible_lens, row_block_table,
                k_sel, v_sel, mask_u8,
                rows, num_groups, s_kv, max_pages, num_blocks, n_pids,
                int(k_flat.stride(0)), int(v_flat.stride(0)),
                int(idx_0.stride(0)), int(idx_0.stride(1)),
                int(cnt_0.stride(0)), int(visible_lens.stride(0)),
                int(row_block_table.stride(0)), int(row_block_table.stride(1)),
                TOK_ELEMS=tok_elems, GRP_ELEMS=4 * tok_elems,
                num_warps=4,
            )
        else:
            n_rows = rows * s_kv
            br = _GATHER_BLOCK_R
            grid = (_triton.cdiv(n_rows, br), h_kv)
            _fused_sparse_kv_gather_kernel[grid](
                k_flat, v_flat,
                idx_0, cnt_0, visible_lens, row_block_table,
                k_sel, v_sel, mask_u8,
                n_rows, s_kv, g_tok, max_pages, num_blocks,
                int(k_flat.stride(0)), int(k_flat.stride(1)), int(k_flat.stride(2)),
                int(v_flat.stride(0)), int(v_flat.stride(1)), int(v_flat.stride(2)),
                int(idx_0.stride(0)), int(idx_0.stride(1)),
                int(cnt_0.stride(0)),
                int(visible_lens.stride(0)),
                int(row_block_table.stride(0)), int(row_block_table.stride(1)),
                H_KV=h_kv, D_VAL=d, BLOCK_R=br,
            )
        # mask_u8: 1 = masked out, 0 = valid (zero-copy view as bool).
        mask_bool = mask_u8.view(torch.bool)
        row_has_valid = ~mask_bool.all(dim=1)
        if _use_decode_fia(query.device):
            out_fia, _ = _torch_npu.npu_fused_infer_attention_score(
                query=query.unsqueeze(1),
                key=k_sel,
                value=v_sel,
                atten_mask=mask_bool.view(rows, 1, 1, s_kv),
                num_heads=h_q,
                num_key_value_heads=h_kv,
                input_layout="BSND",
                scale=scale,
                sparse_mode=0,
            )
            out = out_fia.squeeze(1)
            return torch.where(row_has_valid.view(rows, 1, 1), out, zero_val)
        tok_valid = ~mask_bool
    else:
        valid_g = (grp_pos.unsqueeze(0) < cnt_0.unsqueeze(1)) & (idx_0 >= 0)
        safe_g = idx_0.clamp_min(0)
        grp_tok = (safe_g.unsqueeze(2) * GBSA_COMPRESS_RATIO + grp_off.view(1, 1, -1)).reshape(rows, -1)
        grp_valid = valid_g.unsqueeze(2).expand(-1, -1, GBSA_COMPRESS_RATIO).reshape(rows, -1)

        tail_base = torch.bitwise_and(visible_lens, -GBSA_COMPRESS_RATIO)
        tail_tok = tail_base.unsqueeze(1) + tail_off.unsqueeze(0)
        tail_valid = tail_tok < visible_lens.unsqueeze(1)

        tok_pos = torch.cat([grp_tok, tail_tok], dim=1)
        tok_valid = torch.cat([grp_valid, tail_valid], dim=1)
        tok_valid = tok_valid & (tok_pos >= 0) & (tok_pos < visible_lens.unsqueeze(1))
        row_has_valid = tok_valid.any(dim=1)

        bt_long = row_block_table.to(torch.long)
        k_sel, v_sel = _gather_tokens_from_paged_kv(
            k_flat, v_flat, tok_pos, tok_valid, bt_long,
            num_blocks=num_blocks, zero_i64=zero_i64, zero_val=zero_val,
        )
        if _use_decode_fia(query.device):
            s_kv = tok_pos.shape[1]
            atten_mask = (~tok_valid).view(rows, 1, 1, s_kv).contiguous()
            out_fia, _ = _torch_npu.npu_fused_infer_attention_score(
                query=query.unsqueeze(1),
                key=k_sel,
                value=v_sel,
                atten_mask=atten_mask,
                num_heads=h_q,
                num_key_value_heads=h_kv,
                input_layout="BSND",
                scale=scale,
                sparse_mode=0,
            )
            out = out_fia.squeeze(1)
            return torch.where(row_has_valid.view(rows, 1, 1), out, zero_val)

    q_g = query.view(rows, h_kv, g_per_kv, d)
    k_t = k_sel.permute(0, 2, 3, 1)
    v_g = v_sel.permute(0, 2, 1, 3)
    logits = torch.matmul(q_g, k_t).float() * scale
    logits = torch.where(tok_valid.view(rows, 1, 1, -1), logits, neg_inf)
    probs = torch.softmax(logits, dim=-1).to(query.dtype)
    probs = torch.where(row_has_valid.view(rows, 1, 1, 1), probs, zero_val)
    out = torch.matmul(probs, v_g)
    return out.reshape(rows, h_q, d)


def _prefill_dense_paged_fia(
    query: torch.Tensor,         # [T, H_q, D]
    key_cache: torch.Tensor,     # [num_blocks, 128, H_kv, D]
    value_cache: torch.Tensor,   # [num_blocks, 128, H_kv, D]
    block_table_1: torch.Tensor, # [1, max_pages] int32
    kv_len: int,
    output: torch.Tensor,        # [T, H_q, D]
    *,
    scale: float,
) -> torch.Tensor:
    """Direct causal paged TND FIA over key_cache/value_cache (zero gather/unique/sync).

    Uses zero-copy 3D views `key_cache.view(NB, 128, H_kv * D)` so CANN 9.2.1
    TND paged FIA works even on non-contiguous fused KV-cache pools (verified
    in #109: `max_abs_err=0.001953`, `0.892 ms/layer` at T=2040, kv=20K).
    """
    num_tokens, h_q, _ = query.shape
    num_blocks, page_size, h_kv, d = key_cache.shape
    if kv_len <= 0:
        output.zero_()
        return output

    k_3d = key_cache.view(num_blocks, page_size, h_kv * d)
    v_3d = value_cache.view(num_blocks, page_size, h_kv * d)
    causal_mask = _get_dense_causal_mask(query.device)
    for start in range(0, num_tokens, _DENSE_MASK_SIZE):
        end = min(start + _DENSE_MASK_SIZE, num_tokens)
        q_chunk = query[start:end]
        q_len = end - start
        chunk_kv_len = kv_len - (num_tokens - end)
        if chunk_kv_len <= 0:
            output[start:end].zero_()
            continue
        attn_out, _ = _torch_npu.npu_fused_infer_attention_score(
            query=q_chunk,
            key=k_3d,
            value=v_3d,
            atten_mask=causal_mask,
            block_table=block_table_1,
            input_layout="TND",
            block_size=GBSA_PAGE_SIZE,
            actual_seq_lengths=[q_len],
            actual_seq_lengths_kv=[chunk_kv_len],
            num_key_value_heads=h_kv,
            num_heads=h_q,
            scale=scale,
            sparse_mode=3,
            pre_tokens=2147483647,
            next_tokens=0,
        )
        output[start:end].copy_(attn_out)
    return output


def _build_exact_sparse_mask_nosync(
    idx_0: torch.Tensor,         # [R, G] int32
    cnt_0: torch.Tensor,         # [R] int32
    visible_lens: torch.Tensor,  # [R] int32
    kv_len: int,
    grp_off: torch.Tensor,       # [4] int32
    tail_off: torch.Tensor,      # [3] int32
    grp_pos: torch.Tensor,       # [G] int32
) -> torch.Tensor:
    """Exact boolean attend mask [R, kv_len] via fixed-shape dummy-sink scatter_.

    Zero `torch.unique`, zero `searchsorted`, zero `nonzero`, zero host syncs.
    Invalid indices are routed to the discarded sink column (`num_all_groups` /
    `kv_len`), so valid slot 0 is never clobbered.
    """
    rows = idx_0.shape[0]
    device = idx_0.device
    num_all_groups = (kv_len + GBSA_COMPRESS_RATIO - 1) // GBSA_COMPRESS_RATIO

    valid_g = (grp_pos.unsqueeze(0) < cnt_0.unsqueeze(1)) & (idx_0 >= 0) & (idx_0 < num_all_groups)
    safe_g = idx_0.clamp(0, num_all_groups - 1).to(torch.long)
    target_g = torch.where(valid_g, safe_g, num_all_groups)

    attend_g = torch.zeros((rows, num_all_groups + 1), dtype=torch.bool, device=device)
    attend_g.scatter_(1, target_g, valid_g)
    full_tok_len = num_all_groups * GBSA_COMPRESS_RATIO
    attend_full = attend_g[:, :num_all_groups].unsqueeze(2).expand(rows, num_all_groups, GBSA_COMPRESS_RATIO)
    attend_tok = attend_full.reshape(rows, full_tok_len)[:, :kv_len]

    attend_ext = torch.zeros((rows, kv_len + 1), dtype=torch.bool, device=device)
    attend_ext[:, :kv_len] = attend_tok
    tail_base = torch.bitwise_and(visible_lens, -GBSA_COMPRESS_RATIO)
    tail_tok = (tail_base.unsqueeze(1) + tail_off.unsqueeze(0)).to(torch.long)
    tail_valid = (tail_tok >= 0) & (tail_tok < visible_lens.unsqueeze(1)) & (tail_tok < kv_len)
    safe_tail = tail_tok.clamp(0, kv_len - 1)
    target_tail = torch.where(tail_valid, safe_tail, kv_len)
    attend_ext.scatter_(1, target_tail, tail_valid)

    tok_arange = torch.arange(kv_len, dtype=torch.int32, device=device).unsqueeze(0)
    return attend_ext[:, :kv_len] & (tok_arange < visible_lens.unsqueeze(1))


def _prefill_exact_fia_single_req(
    query: torch.Tensor,          # [R, H_q, D]
    k_flat: torch.Tensor,         # [num_blocks, PAGE, H_kv, D]
    v_flat: torch.Tensor,         # [num_blocks, PAGE, H_kv, D]
    idx_0: torch.Tensor,          # [R, G] int32
    cnt_0: torch.Tensor,          # [R] int32
    visible_lens: torch.Tensor,   # [R] int32
    req_block_table: torch.Tensor,# [max_pages] int32
    *,
    scale: float,
    num_blocks: int,
    kv_len_hint: int | None = None,
    pre_gathered_kv: tuple[torch.Tensor, torch.Tensor] | None = None,  # FCUA_QSA_V5_PREFILL_OPT
) -> torch.Tensor:
    """Exact single-request sparse prefill with fused strided gather & zero unique/searchsorted/nonzero."""
    rows, h_q, d = query.shape
    h_kv = k_flat.shape[2]
    g_per_kv = h_q // h_kv
    num_groups = idx_0.shape[1]

    grp_off, tail_off, grp_pos, neg_inf, zero_i64 = _get_consts(query.device, num_groups)
    zero_val = query.new_zeros((1,))

    max_pages = req_block_table.shape[0]
    kv_len = int(visible_lens.max().item()) if kv_len_hint is None else min(kv_len_hint, max_pages * GBSA_PAGE_SIZE)
    if kv_len <= 0:
        return query.new_zeros((rows, h_q, d))

    if pre_gathered_kv is not None:  # FCUA_QSA_V5_PREFILL_OPT
        k_u, v_u = pre_gathered_kv
    else:
        k_u, v_u = _gather_prefix_from_paged_kv(
            k_flat, v_flat, req_block_table, kv_len,
            num_blocks=num_blocks, zero_i64=zero_i64, zero_val=zero_val,
        )

    attend = _build_exact_sparse_mask_nosync(
        idx_0, cnt_0, visible_lens, kv_len, grp_off, tail_off, grp_pos
    )
    row_has_valid = attend.any(dim=1)

    if not _EXACT_BMM and _HAS_NPU_FIA and query.device.type == "npu":
        atten_mask = (~attend).view(1, 1, rows, kv_len).contiguous()
        out_fia, _ = _torch_npu.npu_fused_infer_attention_score(
            query=query.unsqueeze(0),
            key=k_u.unsqueeze(0),
            value=v_u.unsqueeze(0),
            atten_mask=atten_mask,
            num_heads=h_q,
            num_key_value_heads=h_kv,
            input_layout="BSND",
            scale=scale,
            sparse_mode=0,
        )
        out = out_fia.squeeze(0)
        return torch.where(row_has_valid.view(rows, 1, 1), out, zero_val)

    q_m = query.view(rows, h_kv, g_per_kv, d).permute(1, 0, 2, 3).reshape(h_kv, rows * g_per_kv, d)
    k_t = k_u.permute(1, 2, 0)
    v_m = v_u.permute(1, 0, 2)
    logits = torch.bmm(q_m, k_t).float() * scale
    mask = (~attend).unsqueeze(1).expand(-1, g_per_kv, -1).reshape(1, rows * g_per_kv, kv_len)
    logits = logits.masked_fill(mask, neg_inf)
    probs = torch.softmax(logits, dim=-1).to(query.dtype)
    probs = torch.where(
        row_has_valid.view(1, rows, 1, 1).expand(1, rows, g_per_kv, 1).reshape(1, rows * g_per_kv, 1),
        probs,
        zero_val,
    )
    out = torch.bmm(probs, v_m)
    return out.view(h_kv, rows, g_per_kv, d).permute(1, 0, 2, 3).reshape(rows, h_q, d)


def _prefill_union_attention_single_req(
    query: torch.Tensor,
    k_flat: torch.Tensor,
    v_flat: torch.Tensor,
    idx_0: torch.Tensor,
    cnt_0: torch.Tensor,
    visible_lens: torch.Tensor,
    req_block_table: torch.Tensor,
    *,
    scale: float,
    num_blocks: int,
) -> torch.Tensor:
    """Legacy v2 union-group KV gather (kept for VLLM_QSA_HEAD256_PREFILL_MODE=union A/B)."""
    rows, h_q, d = query.shape
    h_kv = k_flat.shape[2]
    g_per_kv = h_q // h_kv
    num_groups = idx_0.shape[1]

    grp_off, tail_off, grp_pos, neg_inf, zero_i64 = _get_consts(query.device, num_groups)
    zero_val = query.new_zeros((1,))

    valid_g = (grp_pos.unsqueeze(0) < cnt_0.unsqueeze(1)) & (idx_0 >= 0)
    tail_base = torch.bitwise_and(visible_lens, -GBSA_COMPRESS_RATIO)
    tail_group = torch.div(tail_base, GBSA_COMPRESS_RATIO, rounding_mode="floor")
    tail_valid = (tail_base.unsqueeze(1) + tail_off.unsqueeze(0)) < visible_lens.unsqueeze(1)
    has_tail = tail_valid.any(dim=1)

    max_vis = int(visible_lens.max().item())
    if max_vis <= 0:
        return query.new_zeros((rows, h_q, d))

    all_g = torch.cat([idx_0[valid_g].to(torch.int64), tail_group[has_tail].to(torch.int64)])
    if all_g.numel() == 0:
        return query.new_zeros((rows, h_q, d))

    u_groups = torch.unique(all_g, sorted=True)
    num_u = int(u_groups.numel())
    max_pages = req_block_table.shape[0]
    bt_long = req_block_table.to(torch.long)

    if num_u * GBSA_COMPRESS_RATIO >= max_vis:
        s_kv = max_vis
        kv_pos = torch.arange(s_kv, dtype=torch.int64, device=query.device)
        kv_valid = kv_pos < max_vis
        k_u, v_u = _gather_tokens_from_paged_kv(
            k_flat, v_flat, kv_pos, kv_valid, bt_long,
            num_blocks=num_blocks, zero_i64=zero_i64, zero_val=zero_val,
        )
        attend = torch.zeros((rows, s_kv), dtype=torch.bool, device=query.device)
        safe_g = idx_0.clamp(min=0).to(torch.int64)
        grp_tok = (safe_g.unsqueeze(2) * GBSA_COMPRESS_RATIO + grp_off.view(1, 1, -1).to(torch.int64)).reshape(rows, -1)
        grp_val = valid_g.unsqueeze(2).expand(-1, -1, GBSA_COMPRESS_RATIO).reshape(rows, -1)
        grp_val = grp_val & (grp_tok < visible_lens.unsqueeze(1))
        row_ids_d = torch.arange(rows, device=query.device).unsqueeze(1).expand_as(grp_tok)
        attend[row_ids_d[grp_val], grp_tok[grp_val]] = True
        tail_tok = tail_base.unsqueeze(1).to(torch.int64) + tail_off.unsqueeze(0).to(torch.int64)
        t_val = tail_valid & (tail_tok >= 0) & (tail_tok < visible_lens.unsqueeze(1))
        t_idx = tail_tok.clamp(0, s_kv - 1)
        row_ids = torch.arange(rows, device=query.device).unsqueeze(1).expand_as(t_idx)
        attend[row_ids[t_val], t_idx[t_val]] = True
    else:
        s_kv = num_u * GBSA_COMPRESS_RATIO
        kv_pos = (u_groups.unsqueeze(1) * GBSA_COMPRESS_RATIO + grp_off.view(1, -1).to(torch.int64)).reshape(-1)
        kv_valid = (kv_pos >= 0) & (kv_pos < max_vis) & (kv_pos < max_pages * GBSA_PAGE_SIZE)
        k_u, v_u = _gather_tokens_from_paged_kv(
            k_flat, v_flat, kv_pos, kv_valid, bt_long,
            num_blocks=num_blocks, zero_i64=zero_i64, zero_val=zero_val,
        )
        safe_g = idx_0.clamp(min=0).to(torch.int64)
        g_col = torch.searchsorted(u_groups, safe_g).clamp(0, num_u - 1)
        attend_g = torch.zeros((rows, num_u), dtype=torch.bool, device=query.device)
        row_ids_g = torch.arange(rows, device=query.device).unsqueeze(1).expand_as(g_col)
        attend_g[row_ids_g[valid_g], g_col[valid_g]] = True
        attend = attend_g.unsqueeze(2).expand(-1, -1, GBSA_COMPRESS_RATIO).reshape(rows, s_kv).contiguous()
        tg_col = torch.searchsorted(u_groups, tail_group.to(torch.int64)).clamp(0, num_u - 1)
        t_tok_col = tg_col.unsqueeze(1) * GBSA_COMPRESS_RATIO + tail_off.unsqueeze(0).to(torch.int64)
        t_tok_abs = tail_base.unsqueeze(1).to(torch.int64) + tail_off.unsqueeze(0).to(torch.int64)
        t_val = tail_valid & (t_tok_abs >= 0) & (t_tok_abs < visible_lens.unsqueeze(1))
        row_ids_t = torch.arange(rows, device=query.device).unsqueeze(1).expand_as(t_tok_col)
        attend[row_ids_t[t_val], t_tok_col[t_val]] = True
        attend = attend & kv_valid.unsqueeze(0)

    row_has_valid = attend.any(dim=1)
    if _PREFILL_FIA and _HAS_NPU_FIA and query.device.type == "npu":
        atten_mask = (~attend).view(1, 1, rows, s_kv).contiguous()
        out_fia, _ = _torch_npu.npu_fused_infer_attention_score(
            query=query.unsqueeze(0),
            key=k_u.unsqueeze(0),
            value=v_u.unsqueeze(0),
            atten_mask=atten_mask,
            num_heads=h_q,
            num_key_value_heads=h_kv,
            input_layout="BSND",
            scale=scale,
            sparse_mode=0,
        )
        out = out_fia.squeeze(0)
        return torch.where(row_has_valid.view(rows, 1, 1), out, zero_val)

    q_m = query.view(rows, h_kv, g_per_kv, d).permute(1, 0, 2, 3).reshape(h_kv, rows * g_per_kv, d)
    k_t = k_u.permute(1, 2, 0)
    v_m = v_u.permute(1, 0, 2)
    logits = torch.bmm(q_m, k_t).float() * scale
    mask = (~attend).unsqueeze(1).expand(-1, g_per_kv, -1).reshape(1, rows * g_per_kv, s_kv)
    logits = logits.masked_fill(mask, neg_inf)
    probs = torch.softmax(logits, dim=-1).to(query.dtype)
    probs = torch.where(
        row_has_valid.view(1, rows, 1, 1).expand(1, rows, g_per_kv, 1).reshape(1, rows * g_per_kv, 1),
        probs,
        zero_val,
    )
    out = torch.bmm(probs, v_m)
    return out.view(h_kv, rows, g_per_kv, d).permute(1, 0, 2, 3).reshape(rows, h_q, d)


def qsa_head256_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    *,
    chunk_rows: int = _DEFAULT_CHUNK_ROWS,
    kv_len_cpu: int | None = None,  # [FLASHCUA_QSA_NOSYNC_V1]
) -> torch.Tensor:
    """Fast QSA attention for head_dim != 128 without GBSA ACLNN (v4)."""
    num_tokens = int(query.shape[0])
    if num_tokens == 0:
        return output
    num_blocks, page_size, h_kv, d = key_cache.shape
    assert page_size == GBSA_PAGE_SIZE, f"Expected page_size={GBSA_PAGE_SIZE}, got {page_size}"
    scale = d ** -0.5
    q_contig = query.contiguous()

    # Decode / MTP verify fast path: zero-sync, NPUGraph-safe, fused strided Triton gather + FIA.
    if num_tokens <= 8:
        from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs

        sparse_idx, sparse_count, visible_lens, _, row_block_table = prepare_qsa_gbsa_inputs(
            compact_indices, logical_positions, seq_lens, token_to_req, block_table, h_kv
        )
        res = _decode_sparse_attention(
            q_contig, key_cache, value_cache, sparse_idx, sparse_count, visible_lens, row_block_table,
            scale=scale, num_blocks=num_blocks,
        )
        output.copy_(res)
        return output

    # [FLASHCUA_QSA_NOSYNC_V1]
    import os as _fcua_qns_os
    _fcua_qns_on = _fcua_qns_os.environ.get("VLLM_QSA_NOSYNC", "0") == "1"
    _fcua_kv_cached = (
        int(kv_len_cpu)
        if (_fcua_qns_on and kv_len_cpu is not None and int(kv_len_cpu) > 0 and block_table.shape[0] == 1)
        else None
    )
    # Single-request fast prefill dispatch.
    mode = "dense" if _FORCE_DENSE_PREFILL else _PREFILL_MODE
    if (
        block_table.shape[0] == 1
        and mode in ("auto", "dense")
        and _HAS_NPU_FIA
        and q_contig.device.type == "npu"
    ):
        if _fcua_kv_cached is None:
            _fcua_kv_cached = int(seq_lens[0].item())
        kv_len = _fcua_kv_cached
        if mode == "dense" or _FORCE_DENSE_PREFILL or kv_len <= _DENSE_MAX_KV:
            return _prefill_dense_paged_fia(
                q_contig, key_cache, value_cache, block_table[:1], kv_len, output, scale=scale
            )

    from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs

    use_legacy_union = mode == "union"
    single_req_mode = block_table.shape[0] == 1
    if single_req_mode and not use_legacy_union:
        if _fcua_kv_cached is None:
            _fcua_kv_cached = int(seq_lens[0].item())
        kv_len_hint = _fcua_kv_cached
    else:
        kv_len_hint = None
    # [/FLASHCUA_QSA_NOSYNC_V1]
    _pre_kv = None  # FCUA_QSA_V5_PREFILL_OPT
    if (
        _HOIST_PREFIX
        and single_req_mode
        and not use_legacy_union
        and num_tokens > chunk_rows
        and kv_len_hint is not None
        and kv_len_hint > 0
    ):
        _h_kv_len = min(kv_len_hint, int(block_table.shape[1]) * GBSA_PAGE_SIZE)
        if _h_kv_len > 0:
            _, _, _, _, _h_zero_i64 = _get_consts(q_contig.device, max(1, int(compact_indices.shape[1])))
            _pre_kv = _gather_prefix_from_paged_kv(
                key_cache, value_cache, block_table[0], _h_kv_len,
                num_blocks=num_blocks, zero_i64=_h_zero_i64, zero_val=q_contig.new_zeros((1,)),
            )

    for start in range(0, num_tokens, chunk_rows):
        end = min(start + chunk_rows, num_tokens)
        req_slice = token_to_req[start:end]
        sparse_idx, sparse_count, visible_lens, _, row_block_table = prepare_qsa_gbsa_inputs(
            compact_indices[start:end],
            logical_positions[start:end],
            seq_lens,
            req_slice,
            block_table,
            h_kv,
        )
        idx_0 = sparse_idx[0]
        cnt_0 = sparse_count[0]
        single_fn = _prefill_union_attention_single_req if use_legacy_union else _prefill_exact_fia_single_req
        extra = {} if use_legacy_union else {"kv_len_hint": kv_len_hint, "pre_gathered_kv": _pre_kv}
        if single_req_mode:
            res = single_fn(
                q_contig[start:end], key_cache, value_cache, idx_0, cnt_0,
                visible_lens, row_block_table[0], scale=scale, num_blocks=num_blocks, **extra,
            )
            output[start:end].copy_(res)
            continue

        uniq_reqs = torch.unique(req_slice)
        if int(uniq_reqs.numel()) == 1:
            res = single_fn(
                q_contig[start:end], key_cache, value_cache, idx_0, cnt_0,
                visible_lens, row_block_table[0], scale=scale, num_blocks=num_blocks, **extra,
            )
            output[start:end].copy_(res)
        else:
            for rq in uniq_reqs.tolist():
                sel = (req_slice == rq).nonzero(as_tuple=False).squeeze(-1)
                first_row = int(sel[0].item())
                res = single_fn(
                    q_contig[start:end].index_select(0, sel),
                    key_cache, value_cache,
                    idx_0.index_select(0, sel),
                    cnt_0.index_select(0, sel),
                    visible_lens.index_select(0, sel),
                    row_block_table[first_row],
                    scale=scale, num_blocks=num_blocks,
                )
                output[start:end].index_copy_(0, sel, res)
    return output
