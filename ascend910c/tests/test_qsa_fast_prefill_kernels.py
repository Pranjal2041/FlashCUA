#!/usr/bin/env python3
"""Parity + microbenchmark test for p02_qsa.py fast QSA prefill Triton kernels.

Modes:
  --cpu  NumPy exact simulation of stock vs fast logic for all 3 kernels:
         (1) pack_qsa_group_indices_npu
         (2) qsa_compress_groups_with_ratio (fused norm+mrope+store, all_raw + state-cache boundary + invalid slots + MRoPE)
         (3) triton_qsa_rmsnorm_mrope (GATHER_CACHE+HAS_MROPE same/diff pos, no-mrope, direct cos_sin)
  --npu  Live Triton-Ascend 3.6 parity + us/call + ms/11L benchmark on 910C
         at full2112 (2112 tokens) and T=3294 (s0 prefill).
"""
from __future__ import annotations

import argparse
import sys


def _cpu_pack_test() -> None:
    import numpy as np

    rng = np.random.default_rng(7)
    for name, rows, n_req, block_topk, ratio in [
        ("qwen4_full", 257, 3, 512, 4),
        ("nonpow2_small", 37, 2, 12, 4),
        ("ratio1_edge", 19, 2, 8, 1),
    ]:
        out_w = block_topk + ratio - 1
        blocks = rng.integers(0, 1000, size=(rows, block_topk), dtype=np.int32)
        qp = rng.integers(-2, 2100, size=(rows,), dtype=np.int64)
        lens = rng.integers(-1, 2100, size=(n_req,), dtype=np.int32)
        reqs = rng.integers(-1, n_req + 1, size=(rows,), dtype=np.int32)

        stock = np.full((rows, out_w), -99, dtype=np.int32)
        fast = np.full((rows, out_w), -99, dtype=np.int32)

        for r in range(rows):
            q = int(qp[r])
            rq = int(reqs[r])
            ln = int(lens[rq]) if 0 <= rq < n_req else 0
            cg = max(0, min((q + 1) // ratio, ln // ratio, block_topk))
            t_start = ((q + 1) // ratio) * ratio
            t_cnt = max(0, min(min((q + 1) - t_start, ratio - 1), ln - t_start))
            for c in range(out_w):
                if c < block_topk:
                    v = int(blocks[r, c]) if c < cg else -1
                else:
                    to = c - block_topk
                    v = (t_start + to) if (0 <= to < t_cnt) else -1
                stock[r, c] = v

            # Fast split path
            for c in range(block_topk):
                fast[r, c] = int(blocks[r, c]) if c < cg else -1
            for to in range(ratio - 1):
                fast[r, block_topk + to] = (t_start + to) if (to < t_cnt) else -1

        assert np.array_equal(stock, fast), f"pack mismatch in {name}"
        print(f"CPU PASS [pack:{name}]: rows={rows} out_w={out_w} bitwise_exact=True")


def _cpu_compress_test() -> None:
    import numpy as np

    rng = np.random.default_rng(13)
    rows, head_dim, ratio, state_sz = 16, 128, 4, 8
    rope_dim, half_rope = 64, 32
    sec_h, sec_w = 11, 10
    rot_rows = 64
    num_req = 2
    qsl = np.array([0, 9, rows], dtype=np.int32)
    req_of = np.array([0] * 9 + [1] * (rows - 9), dtype=np.int32)
    # Mix of chunk-start boundary (<3 tokens in chunk -> hits state cache!) and all_raw!
    lpos = np.concatenate([
        np.arange(1, 10, dtype=np.int32),   # req 0 starts at pos 1 -> pos 1,2 invalid; pos 3 uses state cache; pos 4..9 all_raw
        np.arange(5, 5 + (rows - 9), dtype=np.int32),  # req 1 starts at pos 5 -> pos 5,6,7 use state cache; pos 8+ all_raw
    ])
    slots = np.arange(rows, dtype=np.int32)
    slots[0] = -1  # invalid slot
    slots[10] = 9999  # OOB slot
    cs_table = np.array([[0], [1]], dtype=np.int32)
    raw_k = rng.standard_normal((rows, head_dim)).astype(np.float32)
    raw_p = rng.integers(0, 50, size=(rows, 3), dtype=np.int64)
    raw_p[5] = np.array([7, 7, 7], dtype=np.int64)  # same-pos token
    raw_p[6] = np.array([12, 13, 14], dtype=np.int64)  # diff-pos M-RoPE token
    cs_k = rng.standard_normal((2, state_sz, head_dim)).astype(np.float32)
    cs_p = rng.integers(0, 50, size=(2, state_sz, 3), dtype=np.int64)
    nw = rng.standard_normal((head_dim,)).astype(np.float32)
    rot_cache = rng.standard_normal((rot_rows, rope_dim)).astype(np.float32)
    eps = 1e-6

    num_slots = 32
    stock_out = np.zeros((num_slots, head_dim), dtype=np.float32)
    fast_out = np.zeros((num_slots, head_dim), dtype=np.float32)

    for load_rope in (False, True):
        stock_out.fill(0.0)
        fast_out.fill(0.0)
        for r in range(rows):
            sl = int(slots[r])
            if not (0 <= sl < num_slots):
                continue
            rq = int(req_of[r])
            qs, qe = int(qsl[rq]), int(qsl[rq + 1])
            ep = int(lpos[r])
            cs_blk = int(cs_table[rq, 0])
            cs_start = ep - (r - qs)
            valid_row = (qs <= r < qe) and (ep >= 3)

            # Stock
            acc = np.zeros((head_dim,), dtype=np.float32)
            for go in range(4):
                pg = ep - (3 - go)
                if pg >= cs_start:
                    rr = qs + pg - cs_start
                    if valid_row and qs <= rr < qe and rr < rows:
                        acc += raw_k[rr]
                elif valid_row and 0 <= cs_blk < 2:
                    acc += cs_k[cs_blk, pg % state_sz]
            fp = ep - 3
            if load_rope:
                if fp >= cs_start:
                    rfr = qs + fp - cs_start
                    pv = raw_p[rfr] if (valid_row and qs <= rfr < qe and rfr < rows) else np.zeros(3, np.int64)
                elif valid_row and 0 <= cs_blk < 2:
                    pv = cs_p[cs_blk, fp % state_sz]
                else:
                    pv = np.zeros(3, np.int64)
            else:
                pv = np.array([fp, fp, fp], dtype=np.int64) if valid_row else np.zeros(3, np.int64)
            pooled = acc / 4.0
            var = float(np.sum(pooled * pooled) / head_dim)
            norm = pooled * (1.0 / np.sqrt(var + eps)) * (nw + 1.0)
            out_s = norm.copy()
            for d in range(half_rope):
                ax = 1 if (d % 3 == 1 and d < 3 * sec_h) else (2 if (d % 3 == 2 and d < 3 * sec_w) else 0)
                rp = int(np.clip(pv[ax], 0, rot_rows - 1))
                c, s = rot_cache[rp, d], rot_cache[rp, d + half_rope]
                out_s[d] = norm[d] * c - norm[d + half_rope] * s
                out_s[d + half_rope] = norm[d + half_rope] * c + norm[d] * s
            stock_out[sl] = out_s

            # Fast
            if not valid_row:
                fast_out[sl] = 0.0
                continue
            rfr = r - 3
            all_raw = (fp >= cs_start) and (rfr >= qs) and (r < qe)
            if all_raw:
                acc_f = raw_k[rfr] + raw_k[rfr + 1] + raw_k[rfr + 2] + raw_k[rfr + 3]
                pt, ph, pw = (int(raw_p[rfr, 0]), int(raw_p[rfr, 1]), int(raw_p[rfr, 2])) if load_rope else (fp, fp, fp)
            else:
                acc_f = np.zeros((head_dim,), dtype=np.float32)
                for go in range(4):
                    pg = ep - (3 - go)
                    if pg >= cs_start:
                        rr = qs + pg - cs_start
                        if qs <= rr < qe and rr < rows:
                            acc_f += raw_k[rr]
                    elif 0 <= cs_blk < 2:
                        acc_f += cs_k[cs_blk, pg % state_sz]
                if load_rope:
                    if fp >= cs_start:
                        pt, ph, pw = (int(raw_p[rfr, 0]), int(raw_p[rfr, 1]), int(raw_p[rfr, 2])) if (qs <= rfr < qe and rfr < rows) else (0, 0, 0)
                    elif 0 <= cs_blk < 2:
                        pt, ph, pw = int(cs_p[cs_blk, fp % state_sz, 0]), int(cs_p[cs_blk, fp % state_sz, 1]), int(cs_p[cs_blk, fp % state_sz, 2])
                    else:
                        pt, ph, pw = 0, 0, 0
                else:
                    pt = ph = pw = fp
            p_lo, p_hi, p_tail = acc_f[:32] * 0.25, acc_f[32:64] * 0.25, acc_f[64:] * 0.25
            var_f = float((np.sum(p_lo * p_lo) + np.sum(p_hi * p_hi) + np.sum(p_tail * p_tail)) / 128.0)
            rstd = 1.0 / np.sqrt(var_f + eps)
            n_lo = p_lo * rstd * (nw[:32] + 1.0)
            n_hi = p_hi * rstd * (nw[32:64] + 1.0)
            n_tail = p_tail * rstd * (nw[64:] + 1.0)
            pt = int(np.clip(pt, 0, rot_rows - 1))
            ph = int(np.clip(ph, 0, rot_rows - 1))
            pw = int(np.clip(pw, 0, rot_rows - 1))
            d_lo = np.arange(32)
            h_m = (d_lo % 3 == 1) & (d_lo < 3 * sec_h)
            w_m = (d_lo % 3 == 2) & (d_lo < 3 * sec_w)
            if load_rope and (pt != ph or pt != pw):
                cos = np.where(h_m, rot_cache[ph, :32], np.where(w_m, rot_cache[pw, :32], rot_cache[pt, :32]))
                sin = np.where(h_m, rot_cache[ph, 32:], np.where(w_m, rot_cache[pw, 32:], rot_cache[pt, 32:]))
            else:
                cos = rot_cache[pt, :32]
                sin = rot_cache[pt, 32:]
            fast_out[sl, :32] = n_lo * cos - n_hi * sin
            fast_out[sl, 32:64] = n_hi * cos + n_lo * sin
            fast_out[sl, 64:] = n_tail

        max_diff = float(np.max(np.abs(stock_out - fast_out)))
        assert max_diff < 1e-5, f"compress mismatch load_rope={load_rope}: {max_diff}"
        print(f"CPU PASS [compress:load_rope={load_rope}]: max_diff={max_diff:.2e}")


def _cpu_norm_test() -> None:
    import numpy as np

    rng = np.random.default_rng(29)
    tokens, heads, dim, rope_dim, cache_rows = 12, 8, 256, 64, 64
    half = rope_dim // 2
    sec_h, sec_w = 11, 10
    x = rng.standard_normal((tokens, heads, dim)).astype(np.float32)
    w = rng.standard_normal((dim,)).astype(np.float32)
    cs = rng.standard_normal((cache_rows, rope_dim)).astype(np.float32)
    pos = rng.integers(0, cache_rows, size=(3, tokens), dtype=np.int64)
    pos[:, 0] = 5  # same-pos fast path
    pos[:, 1] = np.array([3, 7, 11])  # diff-pos M-RoPE
    d_lo = np.arange(half)
    h_m = (d_lo % 3 == 1) & (d_lo < 3 * sec_h)
    w_m = (d_lo % 3 == 2) & (d_lo < 3 * sec_w)

    out_ref = np.zeros_like(x)
    out_fast = np.zeros_like(x)
    for t in range(tokens):
        pt, ph, pw = int(pos[0, t]), int(pos[1, t]), int(pos[2, t])
        if pt == ph and pt == pw:
            cos_f, sin_f = cs[pt, :half], cs[pt, half:]
        else:
            cos_f = np.where(h_m, cs[ph, :half], np.where(w_m, cs[pw, :half], cs[pt, :half]))
            sin_f = np.where(h_m, cs[ph, half:], np.where(w_m, cs[pw, half:], cs[pt, half:]))
        for h in range(heads):
            v = x[t, h]
            rstd = 1.0 / np.sqrt(float(np.sum(v * v) / dim) + 1e-6)
            n = v * rstd * (w + 1.0)
            o = n.copy()
            for d in range(half):
                ax = 1 if h_m[d] else (2 if w_m[d] else 0)
                p = int(pos[ax, t])
                o[d] = n[d] * cs[p, d] - n[d + half] * cs[p, d + half]
                o[d + half] = n[d + half] * cs[p, d] + n[d] * cs[p, d + half]
            out_ref[t, h] = o
            of = n.copy()
            of[:half] = n[:half] * cos_f - n[half:rope_dim] * sin_f
            of[half:rope_dim] = n[half:rope_dim] * cos_f + n[:half] * sin_f
            out_fast[t, h] = of
    max_diff = float(np.max(np.abs(out_ref - out_fast)))
    assert max_diff < 1e-5, f"norm mismatch: {max_diff}"
    print(f"CPU PASS [norm_mrope]: tokens={tokens} heads={heads} max_diff={max_diff:.2e}")


def run_cpu() -> int:
    _cpu_pack_test()
    _cpu_compress_test()
    _cpu_norm_test()
    return 0


def run_npu(iters: int, warmup: int) -> int:
    import torch
    import vllm_ascend.ops.triton.qwen4_exp.qsa as tqsa
    import vllm_ascend.ops.triton.linearnorm.qsa_rmsnorm_mrope as tnorm

    assert hasattr(tqsa, "_pack_qsa_group_indices_fast_kernel"), "Patch not applied!"
    assert hasattr(tnorm, "_qsa_rmsnorm_mrope_fast_kernel"), "Patch not applied!"
    device = torch.device("npu")

    def bench(fn):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize()
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            fn()
        e1.record()
        torch.npu.synchronize()
        return e0.elapsed_time(e1) / iters

    for T in (2112, 3294):
        print(f"=== T={T} ===")
        # 1. pack_qsa_group_indices_npu
        block_topk, ratio = 512, 4
        out_w = block_topk + ratio - 1
        blocks = torch.randint(0, 800, (T, block_topk), dtype=torch.int32, device=device)
        qp = torch.arange(T, dtype=torch.int64, device=device)
        lens = torch.tensor([T], dtype=torch.int32, device=device)
        reqs = torch.zeros((T,), dtype=torch.int32, device=device)
        out_s = torch.empty((T, out_w), dtype=torch.int32, device=device)
        out_f = torch.empty((T, out_w), dtype=torch.int32, device=device)

        tqsa._FAST_PREFILL_KERNELS = False
        tqsa.pack_qsa_group_indices_npu(blocks, qp, lens, reqs, ratio, 2048, out_s)
        tqsa._FAST_PREFILL_KERNELS = True
        tqsa.pack_qsa_group_indices_npu(blocks, qp, lens, reqs, ratio, 2048, out_f)
        torch.npu.synchronize()
        assert torch.equal(out_s, out_f), f"pack mismatch at T={T}"

        tqsa._FAST_PREFILL_KERNELS = False
        ms_s = bench(lambda: tqsa.pack_qsa_group_indices_npu(blocks, qp, lens, reqs, ratio, 2048, out_s))
        tqsa._FAST_PREFILL_KERNELS = True
        ms_f = bench(lambda: tqsa.pack_qsa_group_indices_npu(blocks, qp, lens, reqs, ratio, 2048, out_f))
        print(f"  pack:     exact=True  stock={ms_s*1e3:.1f} us  fast={ms_f*1e3:.1f} us  delta={(ms_f-ms_s)*11:+.3f} ms/11L")

        # 2. qsa_compress_groups_with_ratio (fused)
        raw_k = torch.randn((T, 1, 128), dtype=torch.bfloat16, device=device)
        raw_p = torch.arange(T, dtype=torch.int64, device=device).view(T, 1, 1).expand(T, 1, 3).contiguous()
        raw_p[10:20, 0, 1] += 3  # mixed M-RoPE axes
        cs_k = torch.randn((4, 8, 1, 128), dtype=torch.bfloat16, device=device)
        cs_p = torch.zeros((4, 8, 1, 3), dtype=torch.int64, device=device)
        cs_bt = torch.zeros((1, 1), dtype=torch.int32, device=device)
        qsl = torch.tensor([0, T], dtype=torch.int32, device=device)
        lpos = torch.arange(T, dtype=torch.int32, device=device)
        cslots = torch.arange(T, dtype=torch.int32, device=device)
        cslots[:3] = -1
        nw = torch.randn((128,), dtype=torch.bfloat16, device=device)
        rc = torch.randn((4096, 64), dtype=torch.bfloat16, device=device)
        cc_s = torch.zeros((32, 128, 1, 128), dtype=torch.bfloat16, device=device)
        cc_f = torch.zeros((32, 128, 1, 128), dtype=torch.bfloat16, device=device)

        tqsa._FAST_PREFILL_KERNELS = False
        tqsa.qsa_compress_groups_with_ratio(
            raw_k, raw_p, cs_k, cs_bt, reqs, qsl, lpos, cslots, 4, cs_p,
            norm_weight=nw, rotary_cache=rc, compressed_cache=cc_s,
        )
        tqsa._FAST_PREFILL_KERNELS = True
        tqsa.qsa_compress_groups_with_ratio(
            raw_k, raw_p, cs_k, cs_bt, reqs, qsl, lpos, cslots, 4, cs_p,
            norm_weight=nw, rotary_cache=rc, compressed_cache=cc_f,
        )
        torch.npu.synchronize()
        c_diff = float((cc_s.float() - cc_f.float()).abs().max().item())
        assert c_diff <= 0.05, f"compress max_abs={c_diff}"

        tqsa._FAST_PREFILL_KERNELS = False
        ms_s = bench(lambda: tqsa.qsa_compress_groups_with_ratio(
            raw_k, raw_p, cs_k, cs_bt, reqs, qsl, lpos, cslots, 4, cs_p,
            norm_weight=nw, rotary_cache=rc, compressed_cache=cc_s,
        ))
        tqsa._FAST_PREFILL_KERNELS = True
        ms_f = bench(lambda: tqsa.qsa_compress_groups_with_ratio(
            raw_k, raw_p, cs_k, cs_bt, reqs, qsl, lpos, cslots, 4, cs_p,
            norm_weight=nw, rotary_cache=rc, compressed_cache=cc_f,
        ))
        print(f"  compress: max_abs={c_diff:.6f}  stock={ms_s*1e3:.1f} us  fast={ms_f*1e3:.1f} us  delta={(ms_f-ms_s)*11:+.3f} ms/11L")

        # 3. triton_qsa_rmsnorm_mrope (QSA indexer Q: [T, 16, 128] and K/Q [T, 8, 256])
        for h, hd in ((16, 128), (8, 256)):
            x = torch.randn((T, h, hd), dtype=torch.bfloat16, device=device)
            w = torch.randn((hd,), dtype=torch.bfloat16, device=device)
            pos = torch.arange(T, dtype=torch.int64, device=device).unsqueeze(0).expand(3, T).contiguous()
            pos[1, 10:50] += 5
            tnorm._FAST_PREFILL_KERNELS = False
            os_n = tnorm.triton_qsa_rmsnorm_mrope(x, w, rc, 1e-6, [11, 11, 10], 64, pos)
            tnorm._FAST_PREFILL_KERNELS = True
            of_n = tnorm.triton_qsa_rmsnorm_mrope(x, w, rc, 1e-6, [11, 11, 10], 64, pos)
            torch.npu.synchronize()
            n_diff = float((os_n.float() - of_n.float()).abs().max().item())
            assert n_diff <= 0.05, f"norm ({h},{hd}) max_abs={n_diff}"

            tnorm._FAST_PREFILL_KERNELS = False
            ms_s = bench(lambda: tnorm.triton_qsa_rmsnorm_mrope(x, w, rc, 1e-6, [11, 11, 10], 64, pos))
            tnorm._FAST_PREFILL_KERNELS = True
            ms_f = bench(lambda: tnorm.triton_qsa_rmsnorm_mrope(x, w, rc, 1e-6, [11, 11, 10], 64, pos))
            print(f"  norm({h}x{hd}): max_abs={n_diff:.6f}  stock={ms_s*1e3:.1f} us  fast={ms_f*1e3:.1f} us  delta={(ms_f-ms_s)*11:+.3f} ms/11L")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cpu", action="store_true")
    g.add_argument("--npu", action="store_true")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()
    return run_cpu() if args.cpu else run_npu(args.iters, args.warmup)


if __name__ == "__main__":
    raise SystemExit(main())
