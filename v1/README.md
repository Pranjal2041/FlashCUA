# v1 serving

Qwen4-35B-A3B (the base model, no RIL fine-tune) in NVFP4 on one Modal B300: our vLLM branch, our own decode megakernel, the model's
own drafter.

    v1/serve.sh          start it; prints the URL and where the key is; Ctrl-C stops the server and the GPU
    v1/serve.sh bench    measure it again and compare
    v1/serve.sh ask      one recorded step to the running server (also the smallest example of a request)
    v1/serve.sh stop     stop a server left running

`HOURS=4 v1/serve.sh` keeps it up longer than the default 2 hours.

## Numbers (2026-12-15, 3 servers x 120 recorded steps each, in turn on one B300 with a slow CPU)

| | action | mean | p90 | first token | decode step | valid programs |
|---|---|---|---|---|---|---|
| v1 | 75 ms | 86 | 124 | 45 ms | 3.82 ms | 360/360 |
| stock vLLM kernels, otherwise the same setup | 82 ms | 94 | 138 | 52 ms | 4.20 ms | 360/360 |

v1 gives the same program as stock on 64-65 of 120 steps, stock with itself on 65. On a fast CPU the gain is smaller (2-3 ms an action):
much of the first token's is time the GPU no longer waits for the CPU.

GPU time of one new screenshot (vision encoder + prefill): 720p 6 + 13 ms, 1080p 16 + 20, 1440p 37 + 31, 4K 159 + 65.

Measured as v0: client on the same machine, only changed screen tiles sent, the known part of the next prompt prefilled while the action
runs. A client elsewhere adds its network.

## What is in it

- Decode: the verify step of 6 tokens as 11 persistent launches (`q4/kern/mk.cu`), drafts from the first 98,304 tokens and the special ones,
  greedy tokens from 256 candidates scored exactly.
- Prefill: one attention plan for all sparse layers of a pass. CPU: no unused embeddings, unchanged state metadata kept between steps.
- Screens: only changed rows go to the GPU, the vision encoder starts before the request's bookkeeping.

## What is pinned

- Code: git tag `v1-serving` in this repository (v1, ril, q4/kern) and in `vllm/` (branch `rt-qwen4`). `serve.sh` runs the tag.
- vLLM: the nightly wheel of `VLLM_BASE` (a copy in `.wheel/`, not in git; checksum in `WHEEL.sha256`); all packages in `requirements.lock`.
- Weights, in the Modal volume `rt-vllm-models`: `hf/RadixArk__Qwen4-35B-A3B-NVFP4`, and v0's `ril/q38_27b_ril_nothink_s260_nvfp4` for its
  tokenizer and processor files.

## Limits

- One session at a time (`--max-num-seqs 1`); further requests wait.
- Set up for 1920 x 1080 screenshots. Other sizes work, but run outside the captured graphs; for speed they need their own encoder budget and
  prefill sizes (`WIDE` in `q4/modal_q4.py`).
- The verify shortcut is for greedy requests (temperature 0). Others take the regular path, ~0.08 ms a step slower.
- The chat template passes text through, so a request carries the whole prompt with its `<|im_start|>` markers.
- After a change to the kernel, run the plan `m_check` of `q4/modal_q4.py`: every launch against vLLM's own modules on the real weights.
