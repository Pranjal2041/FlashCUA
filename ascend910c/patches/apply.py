#!/usr/bin/env python3
"""Unified CLI to apply, check, dry-run, or revert all lossless Ascend 910C
Qwen4-35B-A3B patches for vllm==0.34.0 + vllm-ascend==0.34.0rc1 (-a3).

Usage:
  python3 ascend910c/patches/apply.py [--site-packages PATH] [--check | --revert | --dry-run] [--only MODULE...]
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _patchlib import apply_item, find_site_packages  # noqa: E402

MODULES = (
    "p01_qwen4_shim",
    "p02_qsa",
    "p03_gdn_hc",
    "p04_spec_decode",
    "p05_vision_mm",
    "p06_runtime_cpu",
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site-packages", default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--revert", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="+", choices=MODULES, default=None)
    args = ap.parse_args()

    mode = "check" if args.check else "revert" if args.revert else "dry-run" if args.dry_run else "apply"
    sp = find_site_packages(args.site_packages)
    selected = [m for m in MODULES if not args.only or m in args.only]
    if mode == "revert":
        selected = list(reversed(selected))

    ok_count = 0
    fail_count = 0
    for mod_name in selected:
        mod = importlib.import_module(mod_name)
        items = list(reversed(mod.PATCHES)) if mode == "revert" else mod.PATCHES
        print(f"=== {mode}: {mod_name} ({len(items)} items) ===")
        for item in items:
            ok, msg = apply_item(sp, HERE, item, mode)
            print(f"  {msg}")
            if ok:
                ok_count += 1
            else:
                fail_count += 1
                if mode != "check":
                    return 1

    print(f"Summary ({mode}): {ok_count} ok, {fail_count} failed")
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
