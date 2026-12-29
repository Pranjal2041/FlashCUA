"""Fused HyperConnection Triton kernels, GDN prefill/gating/verify kernels, and shared-pool GDN prefill NPUGraph."""
from __future__ import annotations

from _patchlib import CopyFile, Edit, FilePatch, PatchItem

PATCHES: list[PatchItem] = [
    FilePatch(
        rel_path='vllm_ascend/models/qwen4_exp/hc_fused.py',
        name='fast_hc',
        marker='# [FLASHCUA_FAST_HC_PATCH_V2]',
        reject_markers=('# [FLASHCUA_FAST_HC_PATCH_V1]',),
        edits=(
            Edit(
                name='helpers',
                target='from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final',
                replacement='''from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final

# [FLASHCUA_FAST_HC_PATCH_V2]
import os as _fcua_hc_os
import torch.nn.functional as _fcua_F
from vllm.triton_utils import tl as _fcua_tl, triton as _fcua_triton


@_fcua_triton.jit
def _fcua_cn_unit_1r4s_kernel(
    res_ptr,
    bo_ptr,
    inj_ptr,
    comb_ptr,
    norm_ptr,
    rows,
    stride_res,
    stride_bo,
    stride_inj,
    stride_comb,
    stride_norm,
    GROUP_DIM: _fcua_tl.constexpr,
    HC_COUNT: _fcua_tl.constexpr,
    HAS_INJ: _fcua_tl.constexpr,
    BLOCK_SIZE: _fcua_tl.constexpr,
    EPS: _fcua_tl.constexpr,
    PERSISTENT: _fcua_tl.constexpr,
) -> None:
    col = _fcua_tl.arange(0, BLOCK_SIZE)
    mask = col < GROUP_DIM
    pid = _fcua_tl.program_id(0)
    nprog = _fcua_tl.num_programs(0)
    row = pid
    while row < rows:
        bo = _fcua_tl.load(bo_ptr + row * stride_bo + col, mask=mask, other=0.0).to(_fcua_tl.float32)
        for s in _fcua_tl.static_range(HC_COUNT):
            off = s * GROUP_DIM + col
            res = _fcua_tl.load(res_ptr + row * stride_res + off, mask=mask, other=0.0).to(_fcua_tl.float32)
            if HAS_INJ:
                inj = _fcua_tl.load(inj_ptr + row * stride_inj + s).to(_fcua_tl.float32)
                w = 2.0 * _fcua_tl.sigmoid(inj / HC_COUNT)
                cf_in = res + bo * w
            else:
                cf_in = res + bo
            comb = cf_in.to(comb_ptr.dtype.element_ty)
            _fcua_tl.store(comb_ptr + row * stride_comb + off, comb, mask=mask)
            cf = comb.to(_fcua_tl.float32)
            rrms = _fcua_tl.rsqrt(_fcua_tl.sum(cf * cf) / GROUP_DIM + EPS)
            _fcua_tl.store(norm_ptr + row * stride_norm + off, cf * rrms, mask=mask)
        if PERSISTENT:
            row += nprog
        else:
            row = rows


@_fcua_triton.jit
def _fcua_cn_unit_mr4s_kernel(
    res_ptr,
    bo_ptr,
    inj_ptr,
    comb_ptr,
    norm_ptr,
    rows,
    stride_res,
    stride_bo,
    stride_inj,
    stride_comb,
    stride_norm,
    GROUP_DIM: _fcua_tl.constexpr,
    HC_COUNT: _fcua_tl.constexpr,
    HAS_INJ: _fcua_tl.constexpr,
    RPB: _fcua_tl.constexpr,
    BLOCK_SIZE: _fcua_tl.constexpr,
    EPS: _fcua_tl.constexpr,
) -> None:
    rb = _fcua_tl.program_id(0)
    r_off = rb * RPB + _fcua_tl.arange(0, RPB)
    col = _fcua_tl.arange(0, BLOCK_SIZE)
    r_mask = r_off < rows
    c_mask = col < GROUP_DIM
    mask = r_mask[:, None] & c_mask[None, :]
    bo = _fcua_tl.load(bo_ptr + r_off[:, None] * stride_bo + col[None, :], mask=mask, other=0.0).to(_fcua_tl.float32)
    for s in _fcua_tl.static_range(HC_COUNT):
        off = s * GROUP_DIM + col[None, :]
        res = _fcua_tl.load(res_ptr + r_off[:, None] * stride_res + off, mask=mask, other=0.0).to(_fcua_tl.float32)
        if HAS_INJ:
            inj = _fcua_tl.load(inj_ptr + r_off * stride_inj + s, mask=r_mask, other=0.0).to(_fcua_tl.float32)
            w = 2.0 * _fcua_tl.sigmoid(inj / HC_COUNT)
            cf_in = res + bo * w[:, None]
        else:
            cf_in = res + bo
        comb = cf_in.to(comb_ptr.dtype.element_ty)
        _fcua_tl.store(comb_ptr + r_off[:, None] * stride_comb + off, comb, mask=mask)
        cf = comb.to(_fcua_tl.float32)
        rrms = _fcua_tl.rsqrt(_fcua_tl.sum(cf * cf, axis=1) / GROUP_DIM + EPS)
        _fcua_tl.store(norm_ptr + r_off[:, None] * stride_norm + off, cf * rrms[:, None], mask=mask)


@_fcua_triton.jit
def _fcua_gm_gamma_rb_kernel(
    x_ptr,
    gate_ptr,
    g_ptr,
    out_ptr,
    rows,
    stride_x,
    stride_gate,
    stride_out,
    GROUP_DIM: _fcua_tl.constexpr,
    HC_COUNT: _fcua_tl.constexpr,
    WEIGHT_SHARED: _fcua_tl.constexpr,
    RPB: _fcua_tl.constexpr,
    BLOCK_SIZE: _fcua_tl.constexpr,
) -> None:
    rb = _fcua_tl.program_id(0)
    tile = _fcua_tl.program_id(1)
    r_off = rb * RPB + _fcua_tl.arange(0, RPB)
    col = tile * BLOCK_SIZE + _fcua_tl.arange(0, BLOCK_SIZE)
    r_mask = r_off < rows
    c_mask = col < GROUP_DIM
    mask = r_mask[:, None] & c_mask[None, :]
    acc = _fcua_tl.zeros([RPB, BLOCK_SIZE], dtype=_fcua_tl.float32)
    if WEIGHT_SHARED:
        g_vec = _fcua_tl.load(g_ptr + col, mask=c_mask, other=0.0).to(_fcua_tl.float32)
    for s in _fcua_tl.static_range(HC_COUNT):
        c_off = s * GROUP_DIM + col
        xv = _fcua_tl.load(x_ptr + r_off[:, None] * stride_x + c_off[None, :], mask=mask, other=0.0).to(_fcua_tl.float32)
        gv = _fcua_tl.load(gate_ptr + r_off[:, None] * stride_gate + c_off[None, :], mask=mask, other=0.0).to(_fcua_tl.float32)
        if WEIGHT_SHARED:
            w = g_vec[None, :]
        else:
            w = _fcua_tl.load(g_ptr + c_off, mask=c_mask, other=0.0).to(_fcua_tl.float32)[None, :]
        acc += _fcua_tl.sigmoid(gv) * xv * w
    _fcua_tl.store(out_ptr + r_off[:, None] * stride_out + col[None, :], acc, mask=mask)


@_fcua_triton.jit
def _fcua_gm_gamma_persist_kernel(
    x_ptr,
    gate_ptr,
    g_ptr,
    out_ptr,
    rows,
    stride_x,
    stride_gate,
    stride_out,
    GROUP_DIM: _fcua_tl.constexpr,
    HC_COUNT: _fcua_tl.constexpr,
    WEIGHT_SHARED: _fcua_tl.constexpr,
    RPB: _fcua_tl.constexpr,
    BLOCK_SIZE: _fcua_tl.constexpr,
) -> None:
    tiles_per_row = _fcua_tl.cdiv(GROUP_DIM, BLOCK_SIZE)
    row_blocks = _fcua_tl.cdiv(rows, RPB)
    total = row_blocks * tiles_per_row
    pid = _fcua_tl.program_id(0)
    nprog = _fcua_tl.num_programs(0)
    idx = pid
    while idx < total:
        rb = idx // tiles_per_row
        tile = idx % tiles_per_row
        r_off = rb * RPB + _fcua_tl.arange(0, RPB)
        col = tile * BLOCK_SIZE + _fcua_tl.arange(0, BLOCK_SIZE)
        r_mask = r_off < rows
        c_mask = col < GROUP_DIM
        mask = r_mask[:, None] & c_mask[None, :]
        acc = _fcua_tl.zeros([RPB, BLOCK_SIZE], dtype=_fcua_tl.float32)
        if WEIGHT_SHARED:
            g_vec = _fcua_tl.load(g_ptr + col, mask=c_mask, other=0.0).to(_fcua_tl.float32)
        for s in _fcua_tl.static_range(HC_COUNT):
            c_off = s * GROUP_DIM + col
            xv = _fcua_tl.load(x_ptr + r_off[:, None] * stride_x + c_off[None, :], mask=mask, other=0.0).to(_fcua_tl.float32)
            gv = _fcua_tl.load(gate_ptr + r_off[:, None] * stride_gate + c_off[None, :], mask=mask, other=0.0).to(_fcua_tl.float32)
            if WEIGHT_SHARED:
                w = g_vec[None, :]
            else:
                w = _fcua_tl.load(g_ptr + c_off, mask=c_mask, other=0.0).to(_fcua_tl.float32)[None, :]
            acc += _fcua_tl.sigmoid(gv) * xv * w
        _fcua_tl.store(out_ptr + r_off[:, None] * stride_out + col[None, :], acc, mask=mask)
        idx += nprog


def _fcua_is_nd(t: torch.Tensor) -> bool:
    try:
        import torch_npu as _tn

        if t.device.type == "npu":
            return _tn.get_npu_format(t) == 2
    except (ImportError, AttributeError, RuntimeError):
        pass
    return True


def _fcua_to_nd(t: torch.Tensor) -> torch.Tensor:
    """Cast NPU FRACTAL_NZ tensor back to ND (format=2) before slicing/folding."""
    try:
        import torch_npu as _tn

        if t.device.type == "npu" and _tn.get_npu_format(t) != 2:
            return _tn.npu_format_cast(t, 2).contiguous()
    except (ImportError, AttributeError, RuntimeError):
        pass
    return t.contiguous()


def _fcua_maybe_nz_t(w_out_in: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Optionally transpose [out, in] -> [in, out] and cast to FRACTAL_NZ."""
    if _fcua_hc_os.environ.get("VLLM_FAST_HC_NZ", "0") == "1":
        try:
            from vllm_ascend.utils import maybe_trans_nz

            wt = w_out_in.transpose(0, 1).contiguous()
            if wt.device.type == "npu":
                return maybe_trans_nz(wt), True
            return wt, True
        except (ImportError, AttributeError, RuntimeError):
            pass
    return w_out_in.contiguous(), False


def _fcua_get_fast_hc_mode() -> str:
    mode = _fcua_hc_os.environ.get("VLLM_FAST_HC", "0").strip().lower()
    if mode in ("aclnn", "addnorm", "torch", "prefill_addnorm", "prefill_triton"):
        return mode
    return ""


def _fcua_prepare_fast_hc(mod: "AscendTextGatedResidual", mode: str) -> None:
    if getattr(mod, "_fcua_fast_hc_prepared", False):
        return
    c = int(mod.hc_count)
    h = int(mod.hidden_size)
    d = int(mod.hyper_hidden_size)
    r = int(mod.config.hc_lowrank)
    eps = float(mod.config.rms_norm_eps)
    is_prefill_mode = mode in ("prefill_addnorm", "prefill_triton")

    down_mod = mod.input_mix_weight_down_block_inject if mod.use_combine else mod.input_mix_weight_down
    w_down_raw = _fcua_to_nd(down_mod.weight.detach())
    up_weight = mod.input_mix_weight_up.weight.detach()
    keep_pad = is_prefill_mode and (_fcua_hc_os.environ.get("VLLM_FAST_HC_KEEP_PAD", "1") == "1")
    if mod.use_combine and not keep_pad:
        # Drop unused alignment pad rows (e.g., 272 -> 260 on Qwen4-35B-A3B).
        w_down_raw = w_down_raw[: r + c].contiguous()

    target_dtype = w_down_raw.dtype
    gamma = mod.hc_norm.weight.detach().to(torch.float32)
    gamma1 = 1.0 + gamma
    if gamma1.numel() == h:
        gamma1_full = gamma1.unsqueeze(0).expand(c, h).reshape(d)
        gamma_div_c_1d = (gamma1 / float(c)).to(target_dtype).contiguous()
        gamma_div_c = gamma_div_c_1d.reshape(1, 1, h).contiguous()
    elif gamma1.numel() == d:
        gamma1_full = gamma1
        gamma_div_c_1d = (gamma1 / float(c)).to(target_dtype).contiguous()
        gamma_div_c = gamma_div_c_1d.reshape(1, c, h).contiguous()
    else:
        raise ValueError(f"Unexpected hc_norm.weight numel={gamma1.numel()} for C={c}, H={h}")

    if is_prefill_mode and mod.use_combine:
        # Prefill modes preserve stock Triton's raw injection logits contract:
        #   rows 0:r     -> folded by gamma1 / C (direct into F.silu)
        #   rows r:r+c   -> folded by gamma1     (raw injection logits!)
        #   rows r+c:    -> zeroed alignment pad (keeps 16-aligned N=272 Cube tile!)
        n_down = int(w_down_raw.shape[0])
        row_scale = torch.zeros((n_down, 1), dtype=torch.float32, device=w_down_raw.device)
        row_scale[:r] = 1.0 / float(c)
        row_scale[r : r + c] = 1.0
        w_down_folded = (
            w_down_raw.to(torch.float32) * gamma1_full.unsqueeze(0) * row_scale
        ).to(target_dtype).contiguous()
    else:
        # Exact algebraic folding (V1 modes emit final 2*sigmoid(inj/C)):
        w_down_folded = (
            w_down_raw.to(torch.float32) * (gamma1_full.unsqueeze(0) / float(c))
        ).to(target_dtype).contiguous()

    w_down_buf, down_is_t = _fcua_maybe_nz_t(w_down_folded)
    want_nz = _fcua_hc_os.environ.get("VLLM_FAST_HC_NZ", "0") == "1"
    if not want_nz and _fcua_is_nd(up_weight) and up_weight.is_contiguous():
        # Reuse existing ND weight tensor without duplicating ~336 MB/die.
        w_up_buf, up_is_t = up_weight, False
    else:
        w_up_raw = _fcua_to_nd(up_weight)
        w_up_buf, up_is_t = _fcua_maybe_nz_t(w_up_raw)

    ones_h = torch.ones((h,), dtype=target_dtype, device=w_down_buf.device)

    mod._fcua_w_down = w_down_buf
    mod._fcua_down_is_t = down_is_t
    mod._fcua_w_up = w_up_buf
    mod._fcua_up_is_t = up_is_t
    mod._fcua_gamma_div_c = gamma_div_c
    mod._fcua_gamma_div_c_1d = gamma_div_c_1d
    mod._fcua_ones_h = ones_h
    mod._fcua_eps = eps
    mod._fcua_r = r
    mod._fcua_c = c
    mod._fcua_h = h
    mod._fcua_d = d
    mod._fcua_fast_hc_mode = mode
    mod._fcua_prefill_min_m = int(_fcua_hc_os.environ.get("VLLM_FAST_HC_PREFILL_MIN_M", "9"))
    mod._fcua_cn_mode = _fcua_hc_os.environ.get("VLLM_FAST_HC_CN_MODE", "1r4s").strip().lower()
    mod._fcua_cn_rpb = int(_fcua_hc_os.environ.get("VLLM_FAST_HC_CN_RPB", "4"))
    mod._fcua_cn_persist = int(_fcua_hc_os.environ.get("VLLM_FAST_HC_CN_PERSIST", "96"))
    mod._fcua_gm_rpb = int(_fcua_hc_os.environ.get("VLLM_FAST_HC_GM_RPB", "4"))
    mod._fcua_gm_bh = int(_fcua_hc_os.environ.get("VLLM_FAST_HC_GM_BH", "1024"))
    mod._fcua_gm_persist = int(_fcua_hc_os.environ.get("VLLM_FAST_HC_GM_PERSIST", "48"))
    mod._fcua_fast_hc_prepared = True
    mod._textgr_enabled = False
    logger.info_once(
        "FlashCUA VLLM_FAST_HC=%s (nz=%d min_m=%d cn=%s/r%d/p%d gm=r%d/b%d/p%d): fused HC active (C=%d H=%d R=%d, pad %d->%d, up_reused=%d)",
        mode,
        int(down_is_t),
        mod._fcua_prefill_min_m,
        mod._fcua_cn_mode,
        mod._fcua_cn_rpb,
        mod._fcua_cn_persist,
        mod._fcua_gm_rpb,
        mod._fcua_gm_bh,
        mod._fcua_gm_persist,
        c,
        h,
        r,
        int(down_mod.weight.shape[0]),
        int(w_down_raw.shape[0]),
        int(w_up_buf.data_ptr() == up_weight.data_ptr()),
    )


def _fcua_norm_unit(x_mc_h: torch.Tensor, ones_h: torch.Tensor, eps: float, mode: str) -> torch.Tensor:
    if mode in ("aclnn", "addnorm", "prefill_addnorm", "prefill_triton") and x_mc_h.device.type == "npu":
        import torch_npu as _tn

        return _tn.npu_rms_norm(x_mc_h, ones_h, eps)[0]
    xf = x_mc_h.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x_mc_h.dtype)


def _fcua_triton_cn_unit(
    mod: "AscendTextGatedResidual",
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = hidden_states.shape[0]
    c = mod._fcua_c
    h = mod._fcua_h
    comb = hidden_states.new_empty(hidden_states.shape)
    norm = hidden_states.new_empty(hidden_states.shape)
    bs = _fcua_triton.next_power_of_2(h)
    inj_ptr = hidden_states if prev_injection is None else prev_injection
    inj_stride = 0 if prev_injection is None else prev_injection.stride(0)
    if mod._fcua_cn_mode == "mr4s":
        rpb = mod._fcua_cn_rpb
        _fcua_cn_unit_mr4s_kernel[(_fcua_triton.cdiv(rows, rpb),)](
            hidden_states,
            prev_block_output,
            inj_ptr,
            comb,
            norm,
            rows,
            hidden_states.stride(0),
            prev_block_output.stride(0),
            inj_stride,
            comb.stride(0),
            norm.stride(0),
            GROUP_DIM=h,
            HC_COUNT=c,
            HAS_INJ=prev_injection is not None,
            RPB=rpb,
            BLOCK_SIZE=bs,
            EPS=mod._fcua_eps,
        )
    else:
        persist_n = mod._fcua_cn_persist
        grid = (min(persist_n, rows),) if persist_n > 0 else (rows,)
        _fcua_cn_unit_1r4s_kernel[grid](
            hidden_states,
            prev_block_output,
            inj_ptr,
            comb,
            norm,
            rows,
            hidden_states.stride(0),
            prev_block_output.stride(0),
            inj_stride,
            comb.stride(0),
            norm.stride(0),
            GROUP_DIM=h,
            HC_COUNT=c,
            HAS_INJ=prev_injection is not None,
            BLOCK_SIZE=bs,
            EPS=mod._fcua_eps,
            PERSISTENT=persist_n > 0,
        )
    return comb, norm


def _fcua_triton_gm_gamma(
    mod: "AscendTextGatedResidual",
    xn_2d: torch.Tensor,
    gate_2d: torch.Tensor,
) -> torch.Tensor:
    rows = xn_2d.shape[0]
    c = mod._fcua_c
    h = mod._fcua_h
    out = xn_2d.new_empty((rows, h))
    g_1d = mod._fcua_gamma_div_c_1d
    w_shared = g_1d.numel() == h
    rpb = mod._fcua_gm_rpb
    bs = mod._fcua_gm_bh
    persist_n = mod._fcua_gm_persist
    if persist_n > 0:
        _fcua_gm_gamma_persist_kernel[(persist_n,)](
            xn_2d,
            gate_2d,
            g_1d,
            out,
            rows,
            xn_2d.stride(0),
            gate_2d.stride(0),
            out.stride(0),
            GROUP_DIM=h,
            HC_COUNT=c,
            WEIGHT_SHARED=w_shared,
            RPB=rpb,
            BLOCK_SIZE=bs,
        )
    else:
        _fcua_gm_gamma_rb_kernel[(_fcua_triton.cdiv(rows, rpb), _fcua_triton.cdiv(h, bs))](
            xn_2d,
            gate_2d,
            g_1d,
            out,
            rows,
            xn_2d.stride(0),
            gate_2d.stride(0),
            out.stride(0),
            GROUP_DIM=h,
            HC_COUNT=c,
            WEIGHT_SHARED=w_shared,
            RPB=rpb,
            BLOCK_SIZE=bs,
        )
    return out


def _fcua_mix_from_xn_unit(
    mod: "AscendTextGatedResidual",
    xn_unit_mc_h: torch.Tensor,
    m: int,
    raw_inj: bool = False,
    use_triton_gm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    c = mod._fcua_c
    h = mod._fcua_h
    d = mod._fcua_d
    r = mod._fcua_r
    xn_2d = xn_unit_mc_h.view(m, d)
    if mod._fcua_down_is_t:
        down_inj = torch.matmul(xn_2d, mod._fcua_w_down)
    else:
        down_inj = _fcua_F.linear(xn_2d, mod._fcua_w_down)
    if mod.use_combine:
        lowrank = _fcua_F.silu(down_inj[:, :r])
        inj_slice = down_inj[:, r : r + c]
        inj_out = inj_slice if raw_inj else (2.0 * torch.sigmoid(inj_slice))
    else:
        lowrank = _fcua_F.silu(down_inj)
        inj_out = None
    if mod._fcua_up_is_t:
        gate = torch.matmul(lowrank, mod._fcua_w_up)
    else:
        gate = _fcua_F.linear(lowrank, mod._fcua_w_up)
    if use_triton_gm and xn_2d.is_contiguous() and gate.is_contiguous():
        block_input = _fcua_triton_gm_gamma(mod, xn_2d, gate)
    else:
        block_input = (
            xn_unit_mc_h.view(m, c, h)
            * mod._fcua_gamma_div_c
            * torch.sigmoid(gate).view(m, c, h)
        ).sum(dim=1)
    return block_input, inj_out


# [/FLASHCUA_FAST_HC_PATCH_V2]''',
            ),
            Edit(
                name='prepare_textgr_weights',
                target='''    def prepare_textgr_weights(self) -> None:
        """Prepare immutable inference views after normal checkpoint loading."""
        if not getattr(self, "_textgr_enabled", True):
            return''',
                replacement='''    def prepare_textgr_weights(self) -> None:
        """Prepare immutable inference views after normal checkpoint loading."""
        # [FLASHCUA_FAST_HC_PATCH_V2]
        _fcua_mode = _fcua_get_fast_hc_mode()
        if _fcua_mode and getattr(self.config, "hc_per_branch_norm", True):
            _fcua_prepare_fast_hc(self, _fcua_mode)
            return
        # [/FLASHCUA_FAST_HC_PATCH_V2]
        if not getattr(self, "_textgr_enabled", True):
            return''',
            ),
            Edit(
                name='mix',
                target="""    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)""",
                replacement="""    def mix(self, hidden_states: torch.Tensor):
        # [FLASHCUA_FAST_HC_PATCH_V2]
        _fcua_mode = getattr(self, "_fcua_fast_hc_mode", "")
        if _fcua_mode:
            m = hidden_states.shape[0]
            _is_pf = _fcua_mode in ("prefill_addnorm", "prefill_triton")
            if not _is_pf or m >= self._fcua_prefill_min_m:
                c = self._fcua_c
                h = self._fcua_h
                xn_unit = _fcua_norm_unit(
                    hidden_states.view(m * c, h), self._fcua_ones_h, self._fcua_eps, _fcua_mode
                )
                block_input, inj_out = _fcua_mix_from_xn_unit(
                    self, xn_unit, m, raw_inj=_is_pf, use_triton_gm=_is_pf
                )
                return hidden_states, block_input, inj_out
        # [/FLASHCUA_FAST_HC_PATCH_V2]
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)""",
            ),
            Edit(
                name='combine_and_mix',
                target="""    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)""",
                replacement="""    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        # [FLASHCUA_FAST_HC_PATCH_V2]
        _fcua_mode = getattr(self, "_fcua_fast_hc_mode", "")
        if _fcua_mode:
            m = hidden_states.shape[0]
            _is_pf = _fcua_mode in ("prefill_addnorm", "prefill_triton")
            if not _is_pf or m >= self._fcua_prefill_min_m:
                c = self._fcua_c
                h = self._fcua_h
                d = self._fcua_d
                if _fcua_mode == "prefill_triton" and hidden_states.is_contiguous() and prev_block_output.is_contiguous():
                    hidden_states, xn_unit = _fcua_triton_cn_unit(
                        self, hidden_states, prev_block_output, prev_injection
                    )
                elif _fcua_mode in ("addnorm", "prefill_addnorm") and hidden_states.device.type == "npu":
                    import torch_npu as _tn

                    if prev_injection is None:
                        delta = prev_block_output.unsqueeze(1).expand(m, c, h).reshape(m * c, h)
                    else:
                        if _is_pf:
                            _inj_w = 2.0 * torch.sigmoid(prev_injection.float() / float(c)).to(prev_block_output.dtype)
                        else:
                            _inj_w = prev_injection
                        delta = (prev_block_output.unsqueeze(1) * _inj_w.unsqueeze(-1)).reshape(m * c, h)
                    xn_unit, _, combined = _tn.npu_add_rms_norm(
                        hidden_states.view(m * c, h),
                        delta,
                        self._fcua_ones_h,
                        self._fcua_eps,
                    )
                    hidden_states = combined.view(m, d)
                else:
                    if prev_injection is None:
                        hidden_states = (hidden_states.view(m, c, h) + prev_block_output.unsqueeze(1)).view(m, d)
                    else:
                        _inj_w = (
                            2.0 * torch.sigmoid(prev_injection.float() / float(c)).to(prev_block_output.dtype)
                            if _is_pf
                            else prev_injection
                        )
                        hidden_states = (
                            hidden_states.view(m, c, h)
                            + prev_block_output.unsqueeze(1) * _inj_w.unsqueeze(-1)
                        ).view(m, d)
                    xn_unit = _fcua_norm_unit(
                        hidden_states.view(m * c, h), self._fcua_ones_h, self._fcua_eps, _fcua_mode
                    )
                block_input, inj_out = _fcua_mix_from_xn_unit(
                    self, xn_unit, m, raw_inj=_is_pf, use_triton_gm=_is_pf
                )
                return hidden_states, block_input, inj_out
        # [/FLASHCUA_FAST_HC_PATCH_V2]
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)""",
            ),
            Edit(
                name='combine',
                target="""    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)""",
                replacement="""    def combine(self, hidden_states, block_output, injection):
        # [FLASHCUA_FAST_HC_PATCH_V2]
        _fcua_mode = getattr(self, "_fcua_fast_hc_mode", "")
        if _fcua_mode and _fcua_mode not in ("prefill_addnorm", "prefill_triton"):
            m = hidden_states.shape[0]
            c = self._fcua_c
            h = self._fcua_h
            d = self._fcua_d
            if injection is None:
                return (hidden_states.view(m, c, h) + block_output.unsqueeze(1)).view(m, d)
            return (
                hidden_states.view(m, c, h)
                + block_output.unsqueeze(1) * injection.unsqueeze(-1)
            ).view(m, d)
        # [/FLASHCUA_FAST_HC_PATCH_V2]
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/ops/triton/fla/chunk_scaled_dot_kkt.py',
        name='fast_gdn_prefill',
        marker='# [FLASHCUA_FAST_GDN_PREFILL_V1]',
        edits=(
            Edit(
                target="""def chunk_scaled_dot_kkt_fwd(
    k: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:""",
                replacement="""def chunk_scaled_dot_kkt_fwd(
    k: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = 64,
    output_dtype: torch.dtype = torch.float32,
    beta_pretransposed: torch.Tensor | None = None,  # [FLASHCUA_FAST_GDN_PREFILL_V1]
    g_pretransposed: torch.Tensor | None = None,
) -> torch.Tensor:""",
            ),
            Edit(
                target="""        beta=torch.permute(beta, (2, 0, 1)).contiguous(),
        g_cumsum=torch.permute(g_cumsum, (2, 0, 1)).contiguous(),""",
                replacement="""        beta=beta_pretransposed if beta_pretransposed is not None else torch.permute(beta, (2, 0, 1)).contiguous(),  # [FLASHCUA_FAST_GDN_PREFILL_V1]
        g_cumsum=g_pretransposed if g_pretransposed is not None else torch.permute(g_cumsum, (2, 0, 1)).contiguous(),""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/ops/triton/fla/wy_fast.py',
        name='fast_gdn_prefill',
        marker='# [FLASHCUA_FAST_GDN_PREFILL_V1]',
        edits=(
            Edit(
                target="""def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:""",
                replacement="""def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    beta_pretransposed: torch.Tensor | None = None,  # [FLASHCUA_FAST_GDN_PREFILL_V1]
) -> tuple[torch.Tensor, torch.Tensor]:""",
            ),
            Edit(
                target='    beta = beta.transpose(1, 2).contiguous()',
                replacement='    beta = beta_pretransposed if beta_pretransposed is not None else beta.transpose(1, 2).contiguous()  # [FLASHCUA_FAST_GDN_PREFILL_V1]',
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/ops/triton/fla/chunk_o.py',
        name='fast_gdn_prefill',
        marker='# [FLASHCUA_FAST_GDN_PREFILL_V1]',
        edits=(
            Edit(
                target="""def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_offsets: torch.Tensor | None = None,
) -> torch.Tensor:""",
                replacement="""def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_offsets: torch.Tensor | None = None,
    g_pretransposed: torch.Tensor | None = None,  # [FLASHCUA_FAST_GDN_PREFILL_V1]
) -> torch.Tensor:""",
            ),
            Edit(
                target='    g = g.transpose(1, 2).contiguous()',
                replacement='    g = g_pretransposed if g_pretransposed is not None else g.transpose(1, 2).contiguous()  # [FLASHCUA_FAST_GDN_PREFILL_V1]',
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/ops/triton/fla/chunk.py',
        name='fast_gdn_prefill',
        marker='# [FLASHCUA_FAST_GDN_PREFILL_V1]',
        edits=(
            Edit(
                target="""import warnings
""",
                replacement="""import os as _fcua_gdn_os  # [FLASHCUA_FAST_GDN_PREFILL_V1]
import warnings

_FCUA_FAST_GDN_PREFILL = _fcua_gdn_os.environ.get("VLLM_FAST_GDN_PREFILL", "0") == "1"
_FCUA_FAST_GDN_TRITON_O = _fcua_gdn_os.environ.get("VLLM_FAST_GDN_TRITON_O", "0") == "1"
""",
            ),
            Edit(
                target="""    # obtain WY representation. u is actually the new v.
    A = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g_cumsum=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
        output_dtype=torch.float32,
    )
    A = solve_tril(
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices_large_block=chunk_indices_large_block,
        chunk_indices_bt=chunk_indices_chunk64,
        output_dtype=k.dtype,
    )
    g_transpose = g.transpose(1, 2).contiguous()
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g_transpose,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
    )

    k_ascendc = k.to(torch.bfloat16).transpose(1, 2).contiguous()
    q_ascendc = q.to(torch.bfloat16).transpose(1, 2).contiguous()""",
                replacement="""    # [FLASHCUA_FAST_GDN_PREFILL_V1]
    _fcua_hoist = _FCUA_FAST_GDN_PREFILL and k.shape[0] == 1
    if _fcua_hoist:
        _fcua_B, _fcua_T, _fcua_H = beta.shape
        _fcua_beta_t = beta.transpose(1, 2).contiguous()
        g_transpose = g.transpose(1, 2).contiguous()
        _fcua_beta_kkt = _fcua_beta_t.view(_fcua_H, _fcua_B, _fcua_T)
        _fcua_g_kkt = g_transpose.view(_fcua_H, _fcua_B, _fcua_T)
    else:
        _fcua_beta_t = None
        _fcua_beta_kkt = None
        _fcua_g_kkt = None
        g_transpose = None
    # obtain WY representation. u is actually the new v.
    A = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g_cumsum=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
        output_dtype=torch.float32,
        beta_pretransposed=_fcua_beta_kkt,
        g_pretransposed=_fcua_g_kkt,
    )
    A = solve_tril(
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices_large_block=chunk_indices_large_block,
        chunk_indices_bt=chunk_indices_chunk64,
        output_dtype=k.dtype,
    )
    if g_transpose is None:
        g_transpose = g.transpose(1, 2).contiguous()
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=A,
        g_cumsum=g_transpose,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices_chunk64,
        beta_pretransposed=_fcua_beta_t,
    )
    _fcua_use_triton_o = (
        _FCUA_FAST_GDN_TRITON_O
        and (checkpoint_output is not None or use_triton_recurrence)
        and get_pcp_group().world_size == 1
        and SUPPRESS_LEVEL < 3
    )
    if not _fcua_use_triton_o:
        k_ascendc = k.to(torch.bfloat16).transpose(1, 2).contiguous()
        q_ascendc = q.to(torch.bfloat16).transpose(1, 2).contiguous()""",
            ),
            Edit(
                target="""        h = h.transpose(1, 2).contiguous()
        v_new = v_new.transpose(1, 2).contiguous()
    else:""",
                replacement="""        if not _fcua_use_triton_o:  # [FLASHCUA_FAST_GDN_PREFILL_V1]
            h = h.transpose(1, 2).contiguous()
            v_new = v_new.transpose(1, 2).contiguous()
    else:""",
            ),
            Edit(
                target="""    o_ascendc = torch.ops._C_ascend.chunk_fwd_o_vllm(
        q_ascendc,
        k_ascendc,
        v_new,
        h,
        scale,
        g=g_transpose,
        g_gamma=None,
        cu_seqlens=cu_seqlens_host,
        chunk_indices=chunk_indices_chunk64_host,
        chunk_size=64,
        transpose_state_layout=False,
    )

    o = o_ascendc.to(torch.bfloat16).transpose(1, 2).contiguous()""",
                replacement="""    if _fcua_use_triton_o:  # [FLASHCUA_FAST_GDN_PREFILL_V1]
        o = chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_size=64,
            chunk_offsets=chunk_offsets_chunk64,
            g_pretransposed=g_transpose,
        ).to(torch.bfloat16)
    else:
        o_ascendc = torch.ops._C_ascend.chunk_fwd_o_vllm(
            q_ascendc,
            k_ascendc,
            v_new,
            h,
            scale,
            g=g_transpose,
            g_gamma=None,
            cu_seqlens=cu_seqlens_host,
            chunk_indices=chunk_indices_chunk64_host,
            chunk_size=64,
            transpose_state_layout=False,
        )
        o = o_ascendc.to(torch.bfloat16).transpose(1, 2).contiguous()""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/ops/triton/fused_gdn_gating.py',
        name='fast_gdn_gating',
        marker='# [FLASHCUA_FAST_GDN_GATING_V1]',
        edits=(
            Edit(
                target="""    batch, num_heads = a.shape
    seq_len = 1

    num_cores = get_vectorcore_num()""",
                replacement="""    batch, num_heads = a.shape
    seq_len = 1

    # [FLASHCUA_FAST_GDN_GATING_V1]
    import os as _fcua_gg_os
    if (
        _fcua_gg_os.environ.get("VLLM_FAST_GDN_GATING", "0") == "1"
        and batch <= 16
        and num_heads <= 128
        and a.is_contiguous()
        and b.is_contiguous()
    ):
        g = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
        beta_output = torch.empty(1, batch, num_heads, dtype=b.dtype, device=b.device)
        _fcua_gdn_gating_1core_kernel[(1,)](
            g,
            beta_output,
            A_log,
            a,
            b,
            dt_bias,
            batch,
            num_heads,
            beta,
            threshold,
            BB=triton.next_power_of_2(max(batch, 1)),
            BH=triton.next_power_of_2(max(num_heads, 1)),
        )
        return g, beta_output
    # [/FLASHCUA_FAST_GDN_GATING_V1]

    num_cores = get_vectorcore_num()""",
            ),
            Edit(
                target='def fused_gdn_gating_patch(',
                replacement="""# [FLASHCUA_FAST_GDN_GATING_V1]
@triton.jit
def _fcua_gdn_gating_1core_kernel(
    g_ptr,
    beta_ptr,
    A_log_ptr,
    a_ptr,
    b_ptr,
    dt_bias_ptr,
    B,
    H,
    beta,
    threshold,
    BB: tl.constexpr,
    BH: tl.constexpr,
):
    offs_b = tl.arange(0, BB)
    offs_h = tl.arange(0, BH)
    mask_h = offs_h < H
    mask = (offs_b[:, None] < B) & mask_h[None, :]
    off = offs_b[:, None] * H + offs_h[None, :]
    blk_A_log = tl.load(A_log_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    blk_bias = tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
    blk_a = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32)
    blk_b = tl.load(b_ptr + off, mask=mask, other=0.0).to(tl.float32)
    x = blk_a + blk_bias[None, :]
    softplus_x = tl.where(beta * x <= threshold, (1.0 / beta) * tl.log(1.0 + tl.exp(beta * x)), x)
    blk_g = -tl.exp(blk_A_log[None, :]) * softplus_x
    tl.store(g_ptr + off, blk_g.to(g_ptr.dtype.element_ty), mask=mask)
    tl.store(beta_ptr + off, tl.sigmoid(blk_b).to(beta_ptr.dtype.element_ty), mask=mask)
# [/FLASHCUA_FAST_GDN_GATING_V1]


def fused_gdn_gating_patch(""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/attention/gdn.py',
        name='fused_gdn_verify',
        marker='# [FLASHCUA_FUSED_GDN_VERIFY_V1]',
        edits=(
            Edit(
                name='helper',
                target='def _flatten_recurrent_state_indices(',
                replacement="""# [FLASHCUA_FUSED_GDN_VERIFY_V1]
import os as _fcua_gdn_os
from vllm.triton_utils import tl as _fcua_gdn_tl, triton as _fcua_gdn_triton

_FCUA_GDN_BV = int(_fcua_gdn_os.environ.get("VLLM_FUSED_GDN_BV", "64") or "64")


@_fcua_gdn_triton.jit
def _fcua_gdn_fused_verify_kernel(
    A_log_ptr,
    a_ptr,
    b_ptr,
    dt_bias_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    state_ptr,
    qsl_ptr,
    state_indices_ptr,
    num_accepted_ptr,
    out_ptr,
    scale,
    softplus_beta,
    softplus_threshold,
    stride_a_t,
    stride_a_h,
    stride_b_t,
    stride_b_h,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_s_b,
    stride_s_h,
    stride_s_v,
    stride_s_k,
    stride_si_b,
    stride_si_s,
    stride_out_t,
    stride_out_h,
    stride_qsl,
    stride_acc,
    NUM_KEY_HEADS: _fcua_gdn_tl.constexpr,
    NUM_VALUE_HEADS: _fcua_gdn_tl.constexpr,
    K: _fcua_gdn_tl.constexpr,
    V: _fcua_gdn_tl.constexpr,
    BV: _fcua_gdn_tl.constexpr,
    MAX_SLOTS,
):
    pid_v = _fcua_gdn_tl.program_id(0)
    pid_h = _fcua_gdn_tl.program_id(1)
    pid_b = _fcua_gdn_tl.program_id(2)

    bos = _fcua_gdn_tl.load(qsl_ptr + pid_b * stride_qsl).to(_fcua_gdn_tl.int64)
    eos = _fcua_gdn_tl.load(qsl_ptr + (pid_b + 1) * stride_qsl).to(_fcua_gdn_tl.int64)
    if eos <= bos:
        return
    qlen = eos - bos

    offs_k = _fcua_gdn_tl.arange(0, K)
    offs_v = pid_v * BV + _fcua_gdn_tl.arange(0, BV)
    key_head = pid_h // (NUM_VALUE_HEADS // NUM_KEY_HEADS)

    acc = _fcua_gdn_tl.load(num_accepted_ptr + pid_b * stride_acc).to(_fcua_gdn_tl.int32)
    init_slot = _fcua_gdn_tl.maximum(_fcua_gdn_tl.minimum(acc - 1, MAX_SLOTS - 1), 0).to(_fcua_gdn_tl.int64)
    init_blk = _fcua_gdn_tl.load(
        state_indices_ptr + pid_b * stride_si_b + init_slot * stride_si_s
    ).to(_fcua_gdn_tl.int64)

    if init_blk <= 0:
        for t in range(qlen):
            tok = bos + t
            _fcua_gdn_tl.store(out_ptr + tok * stride_out_t + pid_h * stride_out_h + offs_v, 0.0)
        return

    state = _fcua_gdn_tl.load(
        state_ptr
        + init_blk * stride_s_b
        + pid_h * stride_s_h
        + offs_v[:, None] * stride_s_v
        + offs_k[None, :] * stride_s_k
    ).to(_fcua_gdn_tl.float32)

    neg_A = -_fcua_gdn_tl.exp(_fcua_gdn_tl.load(A_log_ptr + pid_h).to(_fcua_gdn_tl.float32))
    dt_b = _fcua_gdn_tl.load(dt_bias_ptr + pid_h).to(_fcua_gdn_tl.float32)

    for t in range(qlen):
        tok = bos + t
        q = _fcua_gdn_tl.load(q_ptr + tok * stride_q_t + key_head * stride_q_h + offs_k).to(_fcua_gdn_tl.float32)
        k = _fcua_gdn_tl.load(k_ptr + tok * stride_k_t + key_head * stride_k_h + offs_k).to(_fcua_gdn_tl.float32)
        v = _fcua_gdn_tl.load(v_ptr + tok * stride_v_t + pid_h * stride_v_h + offs_v).to(_fcua_gdn_tl.float32)
        a_val = _fcua_gdn_tl.load(a_ptr + tok * stride_a_t + pid_h * stride_a_h).to(_fcua_gdn_tl.float32)
        b_val = _fcua_gdn_tl.load(b_ptr + tok * stride_b_t + pid_h * stride_b_h).to(_fcua_gdn_tl.float32)

        x = a_val + dt_b
        bx = softplus_beta * x
        sp = _fcua_gdn_tl.where(bx <= softplus_threshold, _fcua_gdn_tl.log(1.0 + _fcua_gdn_tl.exp(bx)) / softplus_beta, x)
        decay = _fcua_gdn_tl.exp(neg_A * sp)
        beta = _fcua_gdn_tl.sigmoid(b_val)

        q = q * _fcua_gdn_tl.rsqrt(_fcua_gdn_tl.sum(q * q, axis=0) + 1e-6) * scale
        k = k * _fcua_gdn_tl.rsqrt(_fcua_gdn_tl.sum(k * k, axis=0) + 1e-6)

        decayed = state * decay
        corr = (v - _fcua_gdn_tl.sum(decayed * k[None, :], axis=1)) * beta
        state = decayed + corr[:, None] * k[None, :]
        out = _fcua_gdn_tl.sum(state * q[None, :], axis=1)

        _fcua_gdn_tl.store(out_ptr + tok * stride_out_t + pid_h * stride_out_h + offs_v, out.to(out_ptr.dtype.element_ty))
        if t < MAX_SLOTS:
            dst_blk = _fcua_gdn_tl.load(
                state_indices_ptr + pid_b * stride_si_b + t * stride_si_s
            ).to(_fcua_gdn_tl.int64)
            if dst_blk > 0:
                _fcua_gdn_tl.store(
                    state_ptr
                    + dst_blk * stride_s_b
                    + pid_h * stride_s_h
                    + offs_v[:, None] * stride_s_v
                    + offs_k[None, :] * stride_s_k,
                    state.to(state_ptr.dtype.element_ty),
                )


def _fcua_run_fused_gdn_verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    query_spec: torch.Tensor,
    key_spec: torch.Tensor,
    value_spec: torch.Tensor,
    ssm_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
) -> torch.Tensor:
    q = query_spec.squeeze(0)
    k = key_spec.squeeze(0)
    v = value_spec.squeeze(0)
    num_tok, num_k_heads, dim_k = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_v_heads, dim_v = int(v.shape[1]), int(v.shape[2])
    num_reqs = int(state_indices.shape[0])
    max_slots = int(state_indices.shape[1])
    out = torch.empty((1, num_tok, num_v_heads, dim_v), dtype=v.dtype, device=v.device)
    out_3d = out.squeeze(0)
    bv = _FCUA_GDN_BV if (dim_v % _FCUA_GDN_BV == 0) else dim_v
    grid = (dim_v // bv, num_v_heads, num_reqs)
    _fcua_gdn_fused_verify_kernel[grid](
        A_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        ssm_state,
        query_start_loc,
        state_indices,
        num_accepted_tokens,
        out_3d,
        dim_k ** -0.5,
        1.0,
        20.0,
        int(a.stride(0)),
        int(a.stride(1)),
        int(b.stride(0)),
        int(b.stride(1)),
        int(q.stride(0)),
        int(q.stride(1)),
        int(k.stride(0)),
        int(k.stride(1)),
        int(v.stride(0)),
        int(v.stride(1)),
        int(ssm_state.stride(0)),
        int(ssm_state.stride(1)),
        int(ssm_state.stride(2)),
        int(ssm_state.stride(3)),
        int(state_indices.stride(0)),
        int(state_indices.stride(1)),
        int(out_3d.stride(0)),
        int(out_3d.stride(1)),
        int(query_start_loc.stride(0)),
        int(num_accepted_tokens.stride(0)),
        NUM_KEY_HEADS=num_k_heads,
        NUM_VALUE_HEADS=num_v_heads,
        K=dim_k,
        V=dim_v,
        BV=bv,
        MAX_SLOTS=max_slots,
    )
    return out
# [/FLASHCUA_FUSED_GDN_VERIFY_V1]


def _flatten_recurrent_state_indices(""",
            ),
            Edit(
                name='gate',
                target="""        if use_recoverssm:
            # Verify computes its own gates from the raw projections.
            a_spec, b_spec = a, b
            if is_mixed_batch:
                a_spec = a.index_select(0, spec_token_indx)
                b_spec = b.index_select(0, spec_token_indx)
                g_non_spec, beta_non_spec = DeviceOperator.fused_gdn_gating(
                    self.A_log,
                    a.index_select(0, non_spec_token_indx),
                    b.index_select(0, non_spec_token_indx),
                    self.dt_bias,
                )
        else:
            if fuse_recurrent:
                g, beta = a.unsqueeze(0), b.unsqueeze(0)
            else:
                g, beta = DeviceOperator.fused_gdn_gating(self.A_log, a, b, self.dt_bias)
            if is_mixed_batch:
                g_spec = g.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                g_non_spec = g.index_select(1, non_spec_token_indx)
                beta_non_spec = beta.index_select(1, non_spec_token_indx)
            elif has_spec_decode:
                g_spec, beta_spec = g, beta
            else:
                g_non_spec, beta_non_spec = g, beta""",
                replacement="""        # [FLASHCUA_FUSED_GDN_VERIFY_V1]
        _fcua_fused_verify = (
            _fcua_gdn_os.environ.get("VLLM_FUSED_GDN_VERIFY", "0") == "1"
            and has_spec_decode
            and not is_mixed_batch
            and not use_recoverssm
            and not use_upstream_recurrent
            and self.head_k_dim == 128
            and self.head_v_dim == 128
            and self.dt_bias is not None
            and spec_state_indices_tensor is not None
            and spec_state_indices_tensor.ndim == 2
            and spec_causal_conv1d_meta.query_start_loc.shape[0] > spec_state_indices_tensor.shape[0]
            and query_spec is not None
            and query_spec.shape[0] == 1
            and query_spec.stride(3) == 1
            and key_spec.stride(3) == 1
            and value_spec.stride(3) == 1
            and query_spec.device.type == "npu"
            and (self.num_v_heads // self.num_k_heads) * self.num_k_heads == self.num_v_heads
        )
        if _fcua_gdn_os.environ.get("VLLM_FUSED_GDN_VERIFY", "0") == "1" and _fcua_gdn_os.environ.get("VLLM_GDN_VERIFY_DEBUG", "0") == "1" and has_spec_decode:
            _fcua_dc = getattr(self, "_fcua_gdn_dbg_cnt", 0) + 1
            self._fcua_gdn_dbg_cnt = _fcua_dc
            if _fcua_dc <= 2 or _fcua_dc in (50, 200):
                print(
                    f"[GDN_VERIFY_DBG] #{_fcua_dc} hit={int(_fcua_fused_verify)} mixed={int(is_mixed_batch)} "
                    f"rec={int(use_recoverssm)} up={int(use_upstream_recurrent)} "
                    f"qshape={None if query_spec is None else tuple(query_spec.shape)} "
                    f"qstr={None if query_spec is None else tuple(query_spec.stride())} "
                    f"si={None if spec_state_indices_tensor is None else tuple(spec_state_indices_tensor.shape)}",
                    flush=True,
                )
        # [/FLASHCUA_FUSED_GDN_VERIFY_V1]
        if use_recoverssm:
            # Verify computes its own gates from the raw projections.
            a_spec, b_spec = a, b
            if is_mixed_batch:
                a_spec = a.index_select(0, spec_token_indx)
                b_spec = b.index_select(0, spec_token_indx)
                g_non_spec, beta_non_spec = DeviceOperator.fused_gdn_gating(
                    self.A_log,
                    a.index_select(0, non_spec_token_indx),
                    b.index_select(0, non_spec_token_indx),
                    self.dt_bias,
                )
        elif _fcua_fused_verify:
            g_spec = beta_spec = None
        else:
            if fuse_recurrent:
                g, beta = a.unsqueeze(0), b.unsqueeze(0)
            else:
                g, beta = DeviceOperator.fused_gdn_gating(self.A_log, a, b, self.dt_bias)
            if is_mixed_batch:
                g_spec = g.index_select(1, spec_token_indx)
                beta_spec = beta.index_select(1, spec_token_indx)
                g_non_spec = g.index_select(1, non_spec_token_indx)
                beta_non_spec = beta.index_select(1, non_spec_token_indx)
            elif has_spec_decode:
                g_spec, beta_spec = g, beta
            else:
                g_non_spec, beta_non_spec = g, beta""",
            ),
            Edit(
                name='call',
                target="""            if use_recoverssm:
                assert a_spec is not None
                assert b_spec is not None
                core_attn_out_spec = gdn_recoverssm_verify(
                    self.A_log,
                    a_spec,
                    b_spec,
                    self.dt_bias,
                    query_spec,
                    key_spec,
                    value_spec,
                    checkpoint_state=ssm_state,
                    replay_cache=self_kv_cache[2],
                    query_start_loc=spec_causal_conv1d_meta.query_start_loc,
                    state_indices=spec_state_indices_tensor[:, 0],
                    spec_query_len=self.num_spec + 1,
                )
            else:""",
                replacement="""            if use_recoverssm:
                assert a_spec is not None
                assert b_spec is not None
                core_attn_out_spec = gdn_recoverssm_verify(
                    self.A_log,
                    a_spec,
                    b_spec,
                    self.dt_bias,
                    query_spec,
                    key_spec,
                    value_spec,
                    checkpoint_state=ssm_state,
                    replay_cache=self_kv_cache[2],
                    query_start_loc=spec_causal_conv1d_meta.query_start_loc,
                    state_indices=spec_state_indices_tensor[:, 0],
                    spec_query_len=self.num_spec + 1,
                )
            elif _fcua_fused_verify:
                # [FLASHCUA_FUSED_GDN_VERIFY_V1]
                core_attn_out_spec = _fcua_run_fused_gdn_verify(
                    self.A_log,
                    a,
                    b,
                    self.dt_bias,
                    query_spec,
                    key_spec,
                    value_spec,
                    ssm_state,
                    spec_causal_conv1d_meta.query_start_loc,
                    spec_state_indices_tensor,
                    spec_causal_conv1d_meta.num_accepted_tokens,
                )
                # [/FLASHCUA_FUSED_GDN_VERIFY_V1]
            else:""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/attention/gdn_attn_builder.py',
        name='gdn_prefill_graph',
        marker='# [FLASHCUA_GDN_PREFILL_GRAPH_V5]',
        edits=(
            Edit(
                target="""@dataclass
class GDNChunkedPrefillMetadata:""",
                replacement="""# [FLASHCUA_GDN_PREFILL_GRAPH_V5]
import os as _fcua_gb_os
_FCUA_GDN_STATIC_META_RINGS: dict[tuple, list[torch.Tensor]] = {}
_FCUA_GDN_STATIC_META_IDX: dict[tuple, int] = {}
_FCUA_GDN_RING_SIZE = 4


def _fcua_to_static_dev(key: str, src: torch.Tensor, device: torch.device) -> torch.Tensor:
    if _fcua_gb_os.environ.get("VLLM_GDN_STATIC_META", "0") != "1":
        return src.to(device=device, non_blocking=True)
    n = int(src.numel())
    rows = int(src.shape[0])
    ck = (key, int(device.index) if device.index is not None else -1, src.dtype, tuple(src.shape[1:]))
    ring = _FCUA_GDN_STATIC_META_RINGS.get(ck)
    if ring is None or int(ring[0].shape[0]) < rows:
        new_rows = max(64, rows * 2)
        new_shape = (new_rows,) + tuple(src.shape[1:])
        ring = [torch.empty(new_shape, dtype=src.dtype, device=device) for _ in range(_FCUA_GDN_RING_SIZE)]
        _FCUA_GDN_STATIC_META_RINGS[ck] = ring
        _FCUA_GDN_STATIC_META_IDX[ck] = 0
    slot = _FCUA_GDN_STATIC_META_IDX[ck]
    _FCUA_GDN_STATIC_META_IDX[ck] = (slot + 1) % _FCUA_GDN_RING_SIZE
    out = ring[slot][:rows]
    if n > 0:
        out.copy_(src, non_blocking=True)
    return out
# [/FLASHCUA_GDN_PREFILL_GRAPH_V5]


@dataclass
class GDNChunkedPrefillMetadata:""",
            ),
            Edit(
                target="""        device_chunk_metadata = {
            "chunk_indices_chunk64": chunk_indices_chunk64.to(device=device, non_blocking=True),
            "chunk_offsets_chunk64": chunk_offsets_chunk64.to(device=device, non_blocking=True),
            "update_chunk_offsets_chunk64": update_chunk_offsets_chunk64.to(device=device, non_blocking=True),
            "final_chunk_indices_chunk64": final_chunk_indices_chunk64.to(device=device, non_blocking=True),
            "chunk_indices_large_block": chunk_indices_large_block.to(device=device, non_blocking=True),
            "block_indices_cumsum": block_indices_cumsum.to(device=device, non_blocking=True),
        }""",
                replacement="""        device_chunk_metadata = {  # [FLASHCUA_GDN_PREFILL_GRAPH_V5]
            "chunk_indices_chunk64": _fcua_to_static_dev("ci64", chunk_indices_chunk64, device),
            "chunk_offsets_chunk64": _fcua_to_static_dev("co64", chunk_offsets_chunk64, device),
            "update_chunk_offsets_chunk64": _fcua_to_static_dev("uco64", update_chunk_offsets_chunk64, device),
            "final_chunk_indices_chunk64": _fcua_to_static_dev("fci64", final_chunk_indices_chunk64, device),
            "chunk_indices_large_block": _fcua_to_static_dev("cilb", chunk_indices_large_block, device),
            "block_indices_cumsum": _fcua_to_static_dev("bics", block_indices_cumsum, device),
        }""",
            ),
        ),
    ),
    FilePatch(
        rel_path='vllm_ascend/ops/triton/fla/chunk.py',
        name='gdn_prefill_graph',
        marker='# [FLASHCUA_GDN_PREFILL_GRAPH_V5]',
        edits=(
            Edit(
                target="""@torch.compiler.disable
def chunk_gated_delta_rule_checkpoint(""",
                replacement="""# [FLASHCUA_GDN_PREFILL_GRAPH_V5]
import types as _fcua_gdn_types

_FCUA_GDN_PF_GRAPHS: dict[tuple, dict] = {}
_FCUA_GDN_PF_POOL = None
_FCUA_GDN_PF_STATS: dict[str, int] = {"cap": 0, "hit": 0, "miss": 0}


def _fcua_gdn_pf_graph_call(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    cu_seqlens,
    prebuilt_meta,
    checkpoint_output,
    checkpoint_offsets,
    checkpoint_state_dtype,
):
    # Only capture the pure-Triton path (zero host-tuple AscendC args in graph).
    if not _FCUA_FAST_GDN_TRITON_O:
        return None
    if _fcua_gdn_os.environ.get("VLLM_GDN_PREFILL_GRAPH", "0") != "1":
        return None
    if q.device.type != "npu" or q.ndim != 4 or int(q.shape[0]) != 1:
        return None
    if cu_seqlens is None or int(cu_seqlens.numel()) != 2:
        return None
    if checkpoint_output is not None and int(checkpoint_output.shape[0]) != 1:
        return None
    if checkpoint_offsets is not None and int(checkpoint_offsets.numel()) != 1:
        return None
    t_len = int(q.shape[1])
    max_t = int(_fcua_gdn_os.environ.get("VLLM_GDN_GRAPH_MAX_T", "512"))
    if t_len <= 0 or t_len > max_t:
        return None
    if torch.npu.is_current_stream_capturing():
        return None

    nt = (t_len + 63) // 64
    t_pad = nt * 64
    # Require exact matching device meta shapes for safe replay without dynamic shapes.
    ci = getattr(prebuilt_meta, "chunk_indices_chunk64", None)
    co = getattr(prebuilt_meta, "chunk_offsets_chunk64", None)
    cl = getattr(prebuilt_meta, "chunk_indices_large_block", None)
    bc = getattr(prebuilt_meta, "block_indices_cumsum", None)
    if ci is None or co is None or cl is None or bc is None:
        return None

    has_ckpt = checkpoint_output is not None
    dev_idx = int(q.device.index) if q.device.index is not None else 0
    key = (
        dev_idx,
        nt,
        int(q.shape[2]),
        int(q.shape[3]),
        int(v.shape[2]),
        int(v.shape[3]),
        q.dtype,
        v.dtype,
        g.dtype,
        beta.dtype,
        initial_state.dtype,
        has_ckpt,
        checkpoint_state_dtype if has_ckpt else None,
        tuple(checkpoint_output.shape) if has_ckpt else None,
        tuple(checkpoint_offsets.shape) if (has_ckpt and checkpoint_offsets is not None) else None,
        checkpoint_offsets.dtype if (has_ckpt and checkpoint_offsets is not None) else None,
        tuple(ci.shape),
        tuple(co.shape),
        tuple(cl.shape),
        tuple(bc.shape),
        ci.dtype,
        co.dtype,
        cl.dtype,
        bc.dtype,
    )
    dbg = _fcua_gdn_os.environ.get("VLLM_GDN_GRAPH_DEBUG", "0") == "1"
    entry = _FCUA_GDN_PF_GRAPHS.get(key)
    if entry is None:
        max_entries = int(_fcua_gdn_os.environ.get("VLLM_GDN_GRAPH_MAX_ENTRIES", "16"))
        if max_entries > 0 and len(_FCUA_GDN_PF_GRAPHS) >= max_entries:
            _FCUA_GDN_PF_STATS["miss"] += 1
            return None
        dev = q.device
        sq = torch.zeros((1, t_pad, q.shape[2], q.shape[3]), dtype=q.dtype, device=dev)
        sk = torch.zeros((1, t_pad, k.shape[2], k.shape[3]), dtype=k.dtype, device=dev)
        sv = torch.zeros((1, t_pad, v.shape[2], v.shape[3]), dtype=v.dtype, device=dev)
        sg = torch.zeros((1, t_pad, g.shape[2]), dtype=g.dtype, device=dev)
        sb = torch.zeros((1, t_pad, beta.shape[2]), dtype=beta.dtype, device=dev)
        # Always allocate contiguous buffers: gdn_checkpoint passes initial_state.transpose(-1, -2),
        # and torch.zeros_like() would preserve non-contiguous strides (corrupting Triton reads).
        sinit = torch.zeros(initial_state.shape, dtype=initial_state.dtype, device=dev)
        scu = torch.tensor([0, t_len], dtype=cu_seqlens.dtype, device=dev)
        s_ci = ci.clone().contiguous()
        s_co = co.clone().contiguous()
        s_cl = cl.clone().contiguous()
        s_bc = bc.clone().contiguous()
        s_meta = _fcua_gdn_types.SimpleNamespace(
            block_indices_cumsum=s_bc,
            cu_seqlens_host=(0, t_pad),
            cu_seqlens_kern=None,
            keep_meta=None,
            head_sharded_pcp=False,
            chunk_indices_chunk64=s_ci,
            chunk_indices_chunk64_host=tuple(getattr(prebuilt_meta, "chunk_indices_chunk64_host", ())),
            chunk_offsets_chunk64=s_co,
            update_chunk_offsets_chunk64=None,
            final_chunk_indices_chunk64=None,
            chunk_indices_large_block=s_cl,
        )
        s_ckpt = (
            torch.zeros(checkpoint_output.shape, dtype=checkpoint_output.dtype, device=dev)
            if has_ckpt
            else None
        )
        s_coff = checkpoint_offsets.clone().contiguous() if (has_ckpt and checkpoint_offsets is not None) else None

        sq[:, :t_len].copy_(q)
        sk[:, :t_len].copy_(k)
        sv[:, :t_len].copy_(v)
        sg[:, :t_len].copy_(g)
        sb[:, :t_len].copy_(beta)
        sinit.copy_(initial_state)
        if has_ckpt:
            s_ckpt.copy_(checkpoint_output)

        def _run_once():
            qn = l2norm_fwd(sq)
            kn = l2norm_fwd(sk)
            _, o, _, fs, _, _, _ = chunk_gated_delta_rule_fwd(
                qn,
                kn,
                sv,
                sg,
                sb,
                kn.shape[-1] ** -0.5,
                sinit,
                True,
                cu_seqlens=scu,
                prebuilt_meta=s_meta,
                checkpoint_output=s_ckpt,
                checkpoint_offsets=s_coff,
                use_triton_recurrence=True,
                checkpoint_state_dtype=checkpoint_state_dtype,
            )
            return o, fs

        # Warmup outside capture so Triton JIT & ACLNN workspaces initialize cleanly.
        _run_once()
        torch.npu.synchronize()

        global _FCUA_GDN_PF_POOL
        if _FCUA_GDN_PF_POOL is None and hasattr(torch.npu, "graph_pool_handle"):
            _FCUA_GDN_PF_POOL = torch.npu.graph_pool_handle()
        grp = torch.npu.NPUGraph()
        ctx_mgr = (
            torch.npu.graph(grp, pool=_FCUA_GDN_PF_POOL)
            if _FCUA_GDN_PF_POOL is not None
            else torch.npu.graph(grp)
        )
        with ctx_mgr:
            so, sfs = _run_once()
        # On Ascend, graph capture only records kernels without executing them;
        # replay once so the capture call returns exact computed (so, sfs, s_ckpt).
        grp.replay()
        torch.npu.synchronize()

        entry = {
            "graph": grp,
            "sq": sq,
            "sk": sk,
            "sv": sv,
            "sg": sg,
            "sb": sb,
            "sinit": sinit,
            "scu": scu,
            "s_ci": s_ci,
            "s_co": s_co,
            "s_cl": s_cl,
            "s_bc": s_bc,
            "s_ckpt": s_ckpt,
            "s_coff": s_coff,
            "so": so,
            "sfs": sfs,
        }
        _FCUA_GDN_PF_GRAPHS[key] = entry
        _FCUA_GDN_PF_STATS["cap"] += 1
        if dbg:
            print(
                f"[GDN_PF_GRAPH] CAPTURE nt={nt} t={t_len} t_pad={t_pad} ckpt={int(has_ckpt)} n_graphs={len(_FCUA_GDN_PF_GRAPHS)}",
                flush=True,
            )
        if has_ckpt:
            checkpoint_output.copy_(s_ckpt)
        return so[:, :t_len].clone(), sfs.clone()

    # Fast replay path (zero Python Triton/ACLNN kernel launches!)
    sq = entry["sq"]
    sk = entry["sk"]
    sv = entry["sv"]
    sg = entry["sg"]
    sb = entry["sb"]
    sq[:, :t_len].copy_(q)
    sk[:, :t_len].copy_(k)
    sv[:, :t_len].copy_(v)
    sg[:, :t_len].copy_(g)
    sb[:, :t_len].copy_(beta)
    if t_len < t_pad:
        sq[:, t_len:].zero_()
        sk[:, t_len:].zero_()
        sv[:, t_len:].zero_()
        sg[:, t_len:].zero_()
        sb[:, t_len:].zero_()
    entry["sinit"].copy_(initial_state)
    entry["scu"].copy_(cu_seqlens)
    entry["s_ci"].copy_(ci)
    entry["s_co"].copy_(co)
    entry["s_cl"].copy_(cl)
    entry["s_bc"].copy_(bc)
    if has_ckpt:
        entry["s_ckpt"].copy_(checkpoint_output)
        if entry["s_coff"] is not None and checkpoint_offsets is not None:
            entry["s_coff"].copy_(checkpoint_offsets)
    entry["graph"].replay()
    if has_ckpt:
        checkpoint_output.copy_(entry["s_ckpt"])
    _FCUA_GDN_PF_STATS["hit"] += 1
    if dbg and (_FCUA_GDN_PF_STATS["hit"] <= 3 or _FCUA_GDN_PF_STATS["hit"] % 200 == 0):
        print(
            f"[GDN_PF_GRAPH] HIT #{_FCUA_GDN_PF_STATS['hit']} nt={nt} t={t_len} t_pad={t_pad} ckpt={int(has_ckpt)}",
            flush=True,
        )
    return entry["so"][:, :t_len].clone(), entry["sfs"].clone()
# [/FLASHCUA_GDN_PREFILL_GRAPH_V5]


@torch.compiler.disable
def chunk_gated_delta_rule_checkpoint(""",
            ),
            Edit(
                target="""    q = l2norm_fwd(q.contiguous())
    k = l2norm_fwd(k.contiguous())
    v = v.contiguous()
    g = g.contiguous()
    beta = beta.contiguous()
    initial_state = initial_state.contiguous()
    cu_seqlens = cu_seqlens.contiguous()
    checkpoint_offsets = None if checkpoint_offsets is None else checkpoint_offsets.contiguous()""",
                replacement="""    # [FLASHCUA_GDN_PREFILL_GRAPH_V5]
    _fcua_gr = _fcua_gdn_pf_graph_call(
        q, k, v, g, beta, initial_state, cu_seqlens, prebuilt_meta,
        checkpoint_output, checkpoint_offsets, checkpoint_state_dtype,
    )
    if _fcua_gr is not None:
        return _fcua_gr
    q = l2norm_fwd(q.contiguous())
    k = l2norm_fwd(k.contiguous())
    v = v.contiguous()
    g = g.contiguous()
    beta = beta.contiguous()
    initial_state = initial_state.contiguous()
    cu_seqlens = cu_seqlens.contiguous()
    checkpoint_offsets = None if checkpoint_offsets is None else checkpoint_offsets.contiguous()""",
            ),
        ),
    ),
]
