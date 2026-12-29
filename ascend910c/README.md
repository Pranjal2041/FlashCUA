# FlashCUA on Huawei Ascend 910C (NPU)

Opt-in, lossless adaptation of **FlashCUA Live** (`Qwen4-35B-A3B` BF16, TP=4) on **4× Huawei Ascend 910C** NPUs using `vllm==0.34.0` + `vllm-ascend==0.34.0rc1` (`-a3`) and `CANN 9.2.1` on Kunpeng 920 (`aarch64`).

Every NPU optimization and every `live/` extension (`LIVE_TCP=1`, `full_tail`, `min_after_ms`) is strictly **opt-in** and preserves existing CUDA/B300, Windows, macOS, and QUIC behavior when unset.

## What's included

| Path | Purpose |
| --- | --- |
| `ascend910c/patches/apply.py` | Single CLI entrypoint (`--site-packages`, `--check`, `--revert`, `--dry-run`, `--only`) |
| `ascend910c/patches/_patchlib.py` | Shared idempotent patch/backup/revert helpers |
| `ascend910c/patches/p01_qwen4_shim.py` – `p06_runtime_cpu.py` | 6 cohesive domain modules covering Qwen4 shim, QSA, GDN/HC, spec-decode/CoW/PLE, ViT/multimodal, and CPU ingress/binding |
| `ascend910c/patches/qsa_head256_fallback.py` | Unified zero-sync, strided-Triton-gather QSA `head_dim=256` attention fallback (no stacked post-patches) |
| `ascend910c/patches/qwen4_shim/` | Qwen4 config, parser, and renderer shims for `vllm-ascend` |
| `ascend910c/patches/make_serving_dir.py` | Symlinked serving directory helper overlaying `tokenizer-compat/` |
| `ascend910c/scripts/serve_live_ascend910c.sh` | Live server launcher supporting `LIVE_MODE=smart` (`effort=low`, official Qwen4 sampling, `full_keep=24`, `full_tail=6`) and `LIVE_MODE=fast` (`effort=off`, greedy reflex mode) |
| `ascend910c/tests/` | CPU/NPU parity tests for affine ViT patchify, QSA decode gather, and QSA prefill kernels (`live/session.py` tests live in `tests/test_live_session_fixes.py`) |
| `live/` compatibility changes | Opt-in cross-platform `LIVE_TCP=1` Rust (`socket2`)/Python transport (preserving `LIVE_BIND`), `vllm 0.34.0` `keep_mm` & 1D-CHW compat, `</think>` / `end_str` handling (compatible with `PieceTokenizer`), `full_tail`, `max_model_len` auto-clamp, `min_after_ms`, and swapped `»"` parser fix |

## Requirements

- **Server**: 4× Huawei Ascend 910C (`aarch64` Kunpeng 920 host), `CANN 9.2.1`, Python 3.12, `torch==2.10.0`, `torch_npu==2.10.0.post7`, `vllm==0.34.0`, `vllm-ascend==0.34.0rc1`, `Qwen4-35B-A3B` BF16 weights with `tokenizer-compat/`.
- **Client**: Standard FlashCUA clients (`live/cli.py`, macOS `Live.app`, or Windows client) with `LIVE_TCP=1` when connecting over an SSH tunnel or NAT-restricted host.

## Quickstart

```bash
# 1. Apply all lossless NPU patches into your vLLM-Ascend venv
python3 ascend910c/patches/apply.py \
  --site-packages /path/to/venv/lib/python3.12/site-packages
python3 ascend910c/patches/apply.py \
  --site-packages /path/to/venv/lib/python3.12/site-packages --check

# 2. Create a symlinked serving dir overlaying tokenizer-compat/ (never mutates source weights)
python3 ascend910c/patches/make_serving_dir.py \
  --src /path/to/Qwen4-35B-A3B \
  --dst /tmp/flashcua_npu/serving_model/Qwen4-35B-A3B-bf16-ril

# 3. Start the Live server (defaults to LIVE_TCP=1 on 127.0.0.1:9000, LIVE_MODE=smart)
LIVE_KEY=<secret> \
MODEL_DIR=/tmp/flashcua_npu/serving_model/Qwen4-35B-A3B-bf16-ril \
bash ascend910c/scripts/serve_live_ascend910c.sh

# 4. Forward port 9000 over SSH (if remote) and connect with live/cli.py
ssh -N -L 9000:127.0.0.1:9000 <npu-host>
LIVE_TCP=1 LIVE_KEY=<secret> python3 live/cli.py run \
  "Open the Python tutorial in the official Python 3 documentation, then finish." \
  --relay 127.0.0.1:9000 --xvfb 1280x736 --timeout 45
```

## Demos (1× real-time)

Recorded in headless Chromium/Chrome against `Qwen4-35B-A3B` (pure BF16, lossless) on 4× Huawei Ascend 910C. Red reticles mark each model-emitted `click!x,y`.

| Aim Trainer (`fast` mode, `960×544`) | Wikipedia QA (`smart` mode, `1280×736`) |
| :---: | :---: |
| ![FlashCUA on 4x Ascend 910C playing Aim Trainer at 1x speed (414 ms/target, 30/30)](assets/aim-trainer-910c.gif) | ![FlashCUA on 4x Ascend 910C answering Wikipedia QA at 1x speed (330 metres)](assets/wiki-qa-910c.gif) |
| **`414 ms/target`** (`30/30` first-shot, 0 errors) | **`330 metres (1,083 ft)`** (8 turns, clean `done!`) |

## Benchmarks (4× Ascend 910C, pure BF16, lossless)

### 120-step RIL replay workload (`1920×1088`)

| Metric | Baseline (unpatched TP=4) | Optimized (lossless stack) | Speedup |
| --- | ---: | ---: | ---: |
| Median action time | `6,099.4 ms` | **`373.7 ms`** (`min 294.4 ms`) | **`16.3×`** |
| `s1_ttft` / `s0_ttft` | — | **`303.4 ms` / `293.0 ms`** | — |
| Strict RIL / wait / click error | — | **`120/120` / `5/5` / `7.7 px`** | Lossless |

### Live real-web suite (headless Chrome & macOS `Live.app`)

| Task | Mode / Size | Result | Latency (`ttft_med` / `min`) |
| --- | --- | --- | --- |
| Aim Trainer (macOS `Live.app`) | `fast` / `960×544` | **`397 ms/target`** (`30/30` first-shot, 0 double-clicks) | `201.1` / `152.0 ms` |
| Aim Trainer (headless) | `fast` / `960×544` | **`414 ms/target`** (`30/30` first-shot, 0 errors) | `205.2` / `113.4 ms` |
| Reaction Time | `fast` / `960×544` | **`891 ms`** (5/5 rounds) | `209.8` / `84.4 ms` |
| Typing Test | `smart` / `1280×736` | **`3109 WPM`** (5 turns, 432 chars) | `162.6` / `73.5 ms` |
| Visual Memory | `smart` / `1280×736` | **`Level 9`** (6×6 grid, 3/3 lives) | `245.9` / `81.4 ms` |
| Chimp Test | `smart` / `1280×736` | **`Level 11`** (0 strikes through 10) | `233.4` / `79.7 ms` |
| Verbal Memory | `smart` / `1280×736` | **`Score 106`** (3/3 lives, timeout) | `224.4` / `148.9 ms` |
| Number Memory | `smart` / `1280×736` | **`Level 6`** (cleared 1–5, timeout at input) | `248.6` / `87.7 ms` |
| Sequence Memory | `smart` / `1280×736` | **`Level 4`** (`full_tail=10`, clean `done!`) | `229.6` / `90.5 ms` |
| Wikipedia QA (`eiffel-height`) | `smart` / `1280×736` | **PASS** (`330 metres / 1,083 ft`) | `207.9` / `150.6 ms` |
| Python 3 Docs (`python-tutorial`) | `smart` / `1280×736` | **PASS** (`/3/tutorial/index.html`, 2 turns) | `207.3` / `195.9 ms` |
| Wikipedia Nav (`cmu-article`) | `smart` / `1280×736` | Race note: `t=6` clicked empty Search before dropdown nav settled (`Special:Search`) | `223.8` / `86.6 ms` |
