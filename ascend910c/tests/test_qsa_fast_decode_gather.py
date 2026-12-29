#!/usr/bin/env python3
"""Parity + microbenchmark test for qsa_head256_fallback.py fused decode KV gather.

Modes:
  --cpu  Pure-NumPy bit-exact parity simulation across short/long/holes/OOB/tail cases.
  --npu  Live Triton-Ascend 3.6 parity + us/layer + ms/12L benchmark on 910C
         at BOTH short prompt (24 tok) AND full screenshot (3300 tok, 512 groups),
         across T in [1, 3, 4] and PIDS sweep [24, 48, 64, 96].
"""
from __future__ import annotations

import argparse


def run_cpu() -> int:
    import numpy as np

    rng = np.random.default_rng(101)
    num_blocks, H_kv, D = 32, 2, 256
    pool = rng.standard_normal((num_blocks, 2, 128, H_kv, D)).astype(np.float32)
    k = pool[:, 0]
    v = pool[:, 1]
    R, max_pages = 4, 32
    bt = rng.integers(0, num_blocks, size=(R, max_pages), dtype=np.int32)
    bt[0, 5] = -1
    bt[1, 7] = num_blocks + 3

    for name, T, G, cnt_vals, vis_vals in [
        ("short_24tok_T3", 3, 512, [6, 6, 6], [24, 25, 27]),
        ("full_3300tok_T3", 3, 512, [512, 480, 300], [3300, 3301, 3303]),
        ("empty_and_edges_T4", 4, 16, [0, 16, 8, 3], [0, 3, 35, 130]),
    ]:
        S = G * 4 + 3
        idx = rng.integers(-2, max_pages * 32 + 2, size=(T, G), dtype=np.int32)
        cnt = np.array(cnt_vals, dtype=np.int32)
        vis = np.array(vis_vals, dtype=np.int32)
        rbt = bt[:T]

        # Stock ref
        sk = np.zeros((T, S, H_kv, D), dtype=np.float32)
        sv = np.zeros((T, S, H_kv, D), dtype=np.float32)
        sm = np.ones((T, S), dtype=np.uint8)
        for t in range(T):
            for s in range(S):
                if s < G * 4:
                    gc, gl = s >> 2, s & 3
                    if gc >= cnt[t]:
                        continue
                    gid = int(idx[t, gc])
                    if gid < 0:
                        continue
                    pos = (gid << 2) + gl
                else:
                    pos = (int(vis[t]) & (-4)) + (s - G * 4)
                if not (0 <= pos < vis[t]):
                    continue
                pidx, poff = pos >> 7, pos & 127
                if not (0 <= pidx < max_pages):
                    continue
                phys = int(rbt[t, pidx])
                if not (0 <= phys < num_blocks):
                    continue
                sm[t, s] = 0
                sk[t, s] = k[phys, poff]
                sv[t, s] = v[phys, poff]

        # Group-coalesced fast sim
        fk = np.zeros((T, S, H_kv, D), dtype=np.float32)
        fv = np.zeros((T, S, H_kv, D), dtype=np.float32)
        fm = np.ones((T, S), dtype=np.uint8)
        for t in range(T):
            vg = (int(vis[t]) >> 2) if vis[t] >= 0 else 0
            for gc in range(G):
                if gc >= cnt[t]:
                    continue
                gid = int(idx[t, gc])
                if not (0 <= gid < vg):
                    continue
                pidx = gid >> 5
                if not (0 <= pidx < max_pages):
                    continue
                phys = int(rbt[t, pidx])
                if not (0 <= phys < num_blocks):
                    continue
                pbase = (gid & 31) << 2
                fk[t, gc * 4 : gc * 4 + 4] = k[phys, pbase : pbase + 4]
                fv[t, gc * 4 : gc * 4 + 4] = v[phys, pbase : pbase + 4]
                fm[t, gc * 4 : gc * 4 + 4] = 0
            for tl in range(3):
                pos = (int(vis[t]) & (-4)) + tl
                if not (0 <= pos < vis[t]):
                    continue
                pidx = pos >> 7
                if not (0 <= pidx < max_pages):
                    continue
                phys = int(rbt[t, pidx])
                if not (0 <= phys < num_blocks):
                    continue
                poff = pos & 127
                fk[t, G * 4 + tl] = k[phys, poff]
                fv[t, G * 4 + tl] = v[phys, poff]
                fm[t, G * 4 + tl] = 0

        assert np.array_equal(sm, fm), f"{name}: mask mismatch!"
        assert np.array_equal(sk, fk), f"{name}: K mismatch!"
        assert np.array_equal(sv, fv), f"{name}: V mismatch!"
        print(f"CPU PASS [{name}]: valid_cnt={(fm == 0).sum(axis=1).tolist()} bitwise_exact=True")
    return 0


def run_npu(iters: int, warmup: int) -> int:
    import torch
    import vllm_ascend.models.qwen4_exp.qsa_head256_fallback as qfb

    assert hasattr(qfb, "_fused_sparse_kv_gather_group_kernel"), "Patch not applied!"
    device = torch.device("npu")
    dtype = torch.bfloat16
    num_blocks, page_size, h_kv, h_q, d = 64, 128, 2, 16, 256
    G = 512
    S = G * 4 + 3
    max_pages = 32
    pool = torch.randn((num_blocks, 2, page_size, h_kv, d), dtype=dtype, device=device)
    k_cache = pool[:, 0]
    v_cache = pool[:, 1]
    scale = d ** -0.5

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

    for scenario, kv_len, cnt_val in [("short_24tok", 24, 6), ("full_3300tok", 3300, 512)]:
        for T in (1, 3, 4):
            q = torch.randn((T, h_q, d), dtype=dtype, device=device)
            si = torch.full((h_kv, T, G), -1, dtype=torch.int32, device=device)
            max_g = kv_len // 4
            for t in range(T):
                g_sel = torch.randint(0, max(1, max_g), (cnt_val,), dtype=torch.int32, device=device)
                si[:, t, :cnt_val] = g_sel.unsqueeze(0)
            sc = torch.full((h_kv, T), cnt_val, dtype=torch.int32, device=device)
            vl = torch.full((T,), kv_len, dtype=torch.int32, device=device)
            rbt = torch.randint(0, num_blocks, (T, max_pages), dtype=torch.int32, device=device)

            qfb._FAST_DECODE_GATHER = False
            out_s = qfb._decode_sparse_attention(q, k_cache, v_cache, si, sc, vl, rbt, scale=scale, num_blocks=num_blocks)
            qfb._FAST_DECODE_GATHER = True
            qfb._FAST_GATHER_PIDS = 48
            out_f = qfb._decode_sparse_attention(q, k_cache, v_cache, si, sc, vl, rbt, scale=scale, num_blocks=num_blocks)
            torch.npu.synchronize()
            diff = float((out_s.float() - out_f.float()).abs().max().item())
            assert diff == 0.0, f"{scenario} T={T}: max_abs={diff}"

            # Time gather+FIA end-to-end
            qfb._FAST_DECODE_GATHER = False
            ms_s = bench(lambda: qfb._decode_sparse_attention(q, k_cache, v_cache, si, sc, vl, rbt, scale=scale, num_blocks=num_blocks))
            best = (999.0, 0)
            for pids in (24, 48, 64, 96):
                qfb._FAST_DECODE_GATHER = True
                qfb._FAST_GATHER_PIDS = pids
                ms_f = bench(lambda: qfb._decode_sparse_attention(q, k_cache, v_cache, si, sc, vl, rbt, scale=scale, num_blocks=num_blocks))
                if ms_f < best[0]:
                    best = (ms_f, pids)
            print(
                f"NPU PASS [{scenario} T={T}]: max_abs=0.000000 | "
                f"stock={ms_s*1e3:.1f} us  fast(p={best[1]})={best[0]*1e3:.1f} us  "
                f"delta={(best[0]-ms_s)*12:+.3f} ms/12L"
            )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cpu", action="store_true")
    g.add_argument("--npu", action="store_true")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()
    return run_cpu() if args.cpu else run_npu(args.iters, args.warmup)


if __name__ == "__main__":
    raise SystemExit(main())
