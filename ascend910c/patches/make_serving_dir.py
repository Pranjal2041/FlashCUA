#!/usr/bin/env python3
"""Create a symlinked serving directory overlaying `<model_dir>/tokenizer-compat/`
over `<model_dir>` (modeled on FlashCUA `v1/modal_v1.py:serving_dir`).

Why:
  Qwen4's native tokenizer (`tokenization_qwen4.py`) ignores Jinja chat templates,
  wraps prompts into another chat turn, and opens `<think>` blocks. Overlaying
  `tokenizer-compat/` lets vLLM serve with:
    --tokenizer-mode hf \
    --chat-template ril/passthrough.jinja \
    --chat-template-content-format openai
  so `ril_replay.py` runs verbatim against the exact recorded 120-step workload
  with zero mutation of the source checkpoint.

Usage:
  python make_serving_dir.py \
    --src /path/to/Qwen4-35B-A3B \
    --dst /tmp/flashcua_npu/serving_model/Qwen4-35B-A3B-bf16-ril
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

# Files replaced by `<src>/tokenizer-compat/` (mirrors modal_v1.py:serving_dir).
TOKENIZER_PREFIXES = (
    "tokeniz",
    "tiktoken",
    "encoding_",
    "chat_template",
    "vocab.",
    "merges.",
    "special_tokens",
    "added_tokens",
)

# Never symlink these from root (either replaced or unneeded metadata).
SKIP_NAMES = {"tokenizer-compat", ".git", ".gitattributes"}


def is_tokenizer_file(name: str) -> bool:
    return name.startswith(TOKENIZER_PREFIXES)


def make_serving_dir(src: Path, dst: Path, compat_subdir: str = "tokenizer-compat", force: bool = False) -> Path:
    src = src.resolve()
    compat = src / compat_subdir
    if not src.is_dir():
        raise SystemExit(f"Source model dir does not exist: {src}")
    if not compat.is_dir():
        raise SystemExit(f"Missing {compat_subdir}/ inside {src}")
    if not (compat / "tokenizer.json").is_file():
        raise SystemExit(f"Missing tokenizer.json inside {compat}")

    # Refuse to mutate source model dir directly.
    dst_str = str(dst.resolve()) if dst.exists() else os.path.abspath(str(dst))
    if dst_str == str(src):
        raise SystemExit(f"Destination must be separate from source model dir: {dst_str}")

    if dst.exists():
        if not force:
            raise SystemExit(f"Destination already exists: {dst} (pass --force to recreate)")
        # Only delete symlink dir safely.
        if any(p.is_file() and not p.is_symlink() for p in dst.iterdir()):
            raise SystemExit(f"Refusing to remove non-symlink files inside {dst}")
        shutil.rmtree(dst)

    dst.mkdir(parents=True, exist_ok=True)

    n_model = 0
    for entry in sorted(src.iterdir()):
        if entry.name in SKIP_NAMES:
            continue
        if is_tokenizer_file(entry.name):
            continue
        (dst / entry.name).symlink_to(entry)
        n_model += 1

    n_tok = 0
    for entry in sorted(compat.iterdir()):
        link = dst / entry.name
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(entry)
        n_tok += 1

    print(f"Created serving dir: {dst}")
    print(f"  linked from {src}: {n_model} entries (weights, config, processor, vision)")
    print(f"  linked from {compat}: {n_tok} tokenizer-compat entries")
    print("  serve flags: --tokenizer-mode hf --chat-template /tmp/flashcua_npu/flashcua_bench/ril/passthrough.jinja --chat-template-content-format openai")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source checkpoint dir (read-only)")
    ap.add_argument("--dst", required=True, help="Output symlinked serving dir (under /tmp/flashcua_npu/)")
    ap.add_argument("--compat-subdir", default="tokenizer-compat")
    ap.add_argument("--force", action="store_true", help="Recreate dst if it already contains only symlinks")
    args = ap.parse_args()
    make_serving_dir(Path(args.src), Path(args.dst), args.compat_subdir, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
