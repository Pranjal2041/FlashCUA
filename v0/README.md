# v0 serving

The RIL no-think fine-tune of Qwen3.8-27B in NVFP4 on one Modal B300: our vLLM branch, PEAR's decode megakernel, a DFlash2
draft trained on RIL. This is the baseline later versions are compared with.

    v0/serve.sh          start it; prints the URL and where the key is; Ctrl-C stops the server and the GPU
    v0/serve.sh bench    measure the baseline again and compare
    v0/serve.sh ask      one recorded step to the running server (also the smallest example of a request)
    v0/serve.sh stop     stop a server left running

`HOURS=4 v0/serve.sh` keeps it up longer than the default 2 hours.

## Baseline (2026-12-15, 4 servers x 120 recorded steps, medians)

| action | first token | decode | programs equal to bf16 |
|---|---|---|---|
| 109 ms (mean 117, p90 153) | 75 ms | ~880 tok/s | 67-73 of 120 (plain 4-bit: 72) |

Measured with the client on the same machine, sending only changed screen tiles, and with the known part of the next prompt
prefilled while the action runs (`ril/ril_replay.py --frame-format delta --prewarm all`). A client elsewhere adds its network.

## What is pinned

- Code: git tag `v0-serving` in this repository (v0, ril, PEAR) and in `vllm/`. `serve.sh` runs the tag, not the working files.
- Image: `kit/` (checked against `KIT.sha256`). The wheels and source archives in it are not in git.
- Weights, in the Modal volume `rt-vllm-models`: `ril/q38_27b_ril_nothink_s260_nvfp4` and `ril/v0_dflash2`.

## Limits

- One session at a time (`--max-num-seqs 1`); further requests wait.
- The chat template passes text through, so a request carries the whole prompt with its `<|im_start|>` markers.
- One GPU hang in prefill was seen once in about 40 server runs, before the last fix, and is not explained. The slower setup
  without the megakernel (126 ms) is `pf_mtp6` in `ril/modal_ril.py`.
