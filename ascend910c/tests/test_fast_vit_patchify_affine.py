#!/usr/bin/env python3
"""Parity + microbenchmark for p05_vision_mm.py affine ViT patchify kernel.

Compares stock `_fcua_u8_lut_patchify_kernel` vs `_fcua_u8_affine_patchify_kernel`
at 1920x1088 (8,160 patches, C=3, PS=16, TPS=2, MS=2) and 960x544 (2,040 patches),
sweeping PIDS in [48, 64, 96, 128, 256] and checking exact `max_abs=0.000000`.
"""
from __future__ import annotations

import argparse


def run_cpu() -> int:
    import numpy as np

    # Exact float32 -> float32 (BF16 rounding checked on NPU) parity of LUT vs affine.
    rng = np.random.default_rng(7)
    w = rng.standard_normal(3).astype(np.float32) * 0.01
    b = rng.standard_normal(3).astype(np.float32) * 0.5
    vals = np.arange(256, dtype=np.float32)[None, :]
    lut = vals * w[:, None] + b[:, None]
    u8 = rng.integers(0, 256, size=(3, 1088, 1920), dtype=np.uint8)
    for c in range(3):
        ref = lut[c, u8[c]]
        aff = u8[c].astype(np.float32) * w[c] + b[c]
        assert np.array_equal(ref, aff), f"channel {c} mismatch!"
    print("CPU PASS [1920x1088 LUT vs affine]: bitwise_exact=True")
    return 0


def run_npu(iters: int, warmup: int) -> int:
    import torch
    import triton
    import vllm_ascend.models.qwen3_5_vl as qvl

    assert hasattr(qvl, "_fcua_u8_affine_patchify_kernel"), "Patch not applied!"
    device = torch.device("npu")
    dtype = torch.bfloat16
    w = torch.tensor([0.0078431377, 0.0078431377, 0.0078431377], dtype=dtype, device=device)
    b = torch.tensor([-1.0, -1.0, -1.0], dtype=dtype, device=device)

    class _Norm:
        weight = w
        bias = b

    lut = qvl._fcua_get_norm_lut(_Norm, dtype, device)
    aff = qvl._fcua_get_norm_affine(_Norm, device)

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

    ps, tps, ms = 16, 2, 2
    for H, W in ((1088, 1920), (544, 960)):
        gh, gw = H // ps, W // ps
        n_patches = gh * gw
        src = torch.randint(0, 256, (3 * H * W,), dtype=torch.uint8, device=device)
        dst_s = torch.empty((n_patches, 3 * tps * ps * ps), dtype=dtype, device=device)
        dst_a = torch.empty_like(dst_s)
        bhw = triton.next_power_of_2(ps * ps)

        def run_lut():
            qvl._fcua_u8_lut_patchify_kernel[(n_patches,)](
                src, lut, dst_s, H, W, gw, C=3, PS=ps, TPS=tps, MS=ms, BLOCK_HW=bhw, num_warps=2
            )

        run_lut()
        ms_lut = bench(run_lut)
        best = (999.0, 0)
        for pids in (48, 64, 96, 128, 256):
            npids = min(n_patches, pids)

            def run_aff(npids=npids):
                qvl._fcua_u8_affine_patchify_kernel[(npids,)](
                    src, dst_a, H, W, gw, n_patches, npids,
                    aff[0], aff[1], aff[2], aff[3], aff[4], aff[5],
                    PS=ps, TPS=tps, MS=ms, BLOCK_HW=bhw, num_warps=4,
                )

            run_aff()
            torch.npu.synchronize()
            diff = float((dst_s.float() - dst_a.float()).abs().max().item())
            assert diff == 0.0, f"{W}x{H} pids={npids}: max_abs={diff}"
            ms_a = bench(run_aff)
            if ms_a < best[0]:
                best = (ms_a, npids)
        print(
            f"NPU PASS [{W}x{H}, {n_patches}p]: max_abs=0.000000 | "
            f"lut={ms_lut*1e3:.1f} us  affine(p={best[1]})={best[0]*1e3:.1f} us  "
            f"delta={(best[0]-ms_lut)*1e3:+.1f} us ({ms_lut/best[0]:.2f}x)"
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
