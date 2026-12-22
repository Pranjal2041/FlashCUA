# Live computer use

Live has a small Swift panel on macOS and a command-line client for Linux. A Rust link transports frames, microphone samples or text, and streamed actions. The [server](server.py) feeds the newest available image and context to vLLM through [session.py](session.py). Live handles one active session. A new connection can replace an older connection.

## Profiles

| `LIVE_MODEL` | Hardware for each candidate | Default warm-up frames | Action coordinates | Speculative decoding |
| --- | --- | --- | --- | --- |
| `qwen4` (default) | One B300 or B200 | 1280×736 and 1920×1088 | 0–1279, 0–735 | MTP, 5 draft tokens, 6-token verify kernel |
| `inkling` | Two B300s | 1280×736 | Pixels of the first configured size | DSpark, 7 draft tokens |
| `deepseek` | Four B300s by default, two with `DS_TP=2` | 1600×896 | 0–999 on each axis | DSpark |
| `glimmer` | One B300 | 1344×896 | 0–999 on each axis | DFlash, 15 draft tokens |

`SIZES` is a JSON list of `[width, height]` pairs, for example `SIZES='[[1280,736]]'`. It does not change the capture size on a client. Set the client's size separately, using multiples of 32. For Inkling, keep its size equal to the first configured pair. For Qwen4, the historical system prompt names 1280×720 and the client maps to a 1280×736 frame. The mapping is retained for compatibility. Changing the prompt or coordinate system is a separate experiment.

DeepSeek uses the specialized decode backend and FP8 KV cache at TP4. Its TP2 profile uses the standard backend. The default prompt asks for point tags. `{"calls":true}` selects the experimental tool-call format. The image path pads a scaled frame to the patch grid. When resizing, Live uses bilinear interpolation and the upstream processor uses bicubic. [The CPU comparison](../tools/check_vllm.py) checks the padding and reports the channel differences on sample screens.

## Set up the server

Follow the [local build instructions](../README.md#build-and-check-the-source) on Linux. Use a Modal account with access to the requested GPUs. The launcher uses the active environment or `UFV_VENV`, falling back to the checkout's `.modal_venv` if it exists. Set `MODAL_PROFILE` and `MODAL_ENVIRONMENT` as needed. The optional files `.local/MODAL_PROFILE` and `.local/MODAL_ENVIRONMENT` provide per-checkout defaults for the Bash launchers.

Live expects an existing Modal volume named `rt-vllm-models` mounted at `/models`. Place these assets in it for the profile you use.

| Profile | Path relative to the volume root |
| --- | --- |
| Qwen4 | `hf/RadixArk__Qwen4-35B-A3B-NVFP4` and compatible tokenizer and processor files from `ril/q38_27b_ril_nothink_s260_nvfp4` |
| Inkling | `hf/thinkingmachines__Inkling-2-Small` |
| DeepSeek | `hf/deepseek-ai__DeepSeek-V4.1-Flash-1214` |
| Glimmer | `hf/meta-models__Muse-Glimmer-1.5-30B-NVFP4` and `hf/meta-models__Muse-Glimmer-1.5-30B-NVFP4-assistant` |

The Qwen4 profile loads the NVFP4 weights and uses a different processor directory for the prompt and tokenizer conventions. Set `LIVE_QWEN_PROCESSOR=/models/path/to/processor` to supply compatible files. Only the processor and tokenizer subset is linked from that directory. Check token IDs before substituting another processor.

The image build installs PyAV and checks that it can create the HEVC decoder for Mac frames. Voice input on the server is enabled by default. It requires `X2Streaming-ASR-4B-1009` in a second volume named `rt-asr` mounted at `/v`. Set `LIVE_ASR=0` for typed input without this volume. The Mac client also supports local speech recognition.

## Run

Preparing the sources and Linux transport is local. It can download Rust dependencies and pinned upstream files.

```bash
live/serve.sh prepare
```

**The following command allocates cloud GPUs.** This example requests a single B300 for Qwen4 with server speech disabled. Use the same value of `LIVE_RUN` in all shells when running multiple servers.

```bash
N=1 HOURS=1 IDLE=20 GPU=B300 LIVE_ASR=0 LIVE_MODEL=qwen4 live/serve.sh
```

With `N` omitted, the launcher probes four candidates for Qwen4 or Glimmer and two for Inkling or DeepSeek. Each candidate requests the GPU count in the table. Only the worker with the lowest measured round trip proceeds to model loading. Probing can itself incur charges. `WHICH` selects comma-separated Modal regions and defaults to `us-east`. The default duration is three hours. The function timeout is four hours including startup. `IDLE` is in minutes and zero disables the idle limit.

The controller runs with Modal's detach flag. Keep the local process attached to receive session files. Use another shell for these commands.

```bash
live/serve.sh log
live/serve.sh push '{"dump":false}'
live/serve.sh stop
```

`push` reloads the session, wire, speech and prompt files for the next session. A supplied JSON object replaces the prior override object. A code-only push keeps the overrides. A new launch is needed for engine flags, models and kernels.

The default run directory is `live/.run`. Set `LIVE_RUN` to an absolute path for a separate run ID, endpoint and logs. The key is shared from `live/.run/key`. The optional `MAC` setting names a machine registered with the external `ut` tool. It probes from that Mac and copies the endpoint to `~/live/endpoint.json`. Without `MAC`, probing runs on the launcher host.

## Clients

### macOS

Use macOS 26, Xcode with Swift 6.2, and Rust. From the repository root on the Mac, build the Rust static library first. SwiftPM expects the default Cargo target directory shown below.

```bash
(cd live/net && CARGO_TARGET_DIR=target cargo build --release --locked)
cd live/mac
swift build -c release
swift test -c release
LIVE_SIGN_IDENTITY=- bash bundle.sh
```

The example creates a local ad hoc signed `Live.app`. Set `LIVE_SIGN_IDENTITY` to a signing identity for a stable local identity across rebuilds. Without the variable, the script looks for an Apple Development or Developer ID Application identity, then falls back to ad hoc signing. The optional `MAC=my-mac live/push_mac.sh` helper transfers the client sources and builds them in `~/live` using `ut`.

The panel reads `~/live/endpoint.json`, a private JSON object with string fields `relay`, `key` and optionally `asr` (`"0"` or `"1"`). If configuring manually, copy the printed relay and the key from `live/.run/key` over a trusted channel and restrict the file to its owner. Run `.build/release/Live app --size 1280x736 --tick 100` for explicit settings. Saved preferences can override the defaults when flags are omitted. A 100 ms tick is the screen sampling period, not a measured answer time.

- Allow Screen Recording and Accessibility for the client. Start by typing a request and pressing Return. From pause this starts with the microphone off.
- The microphone button starts voice input. Server recognition sends audio to the configured server. Setting the `voice` preference to `mac` uses the system recognizer and sends text. Voice modes may require Microphone and Speech Recognition permissions.
- Escape stops the current action and cancels a queued request. Hover over the panel and use × to pause. Using × again while paused quits.

### Linux

`python live/cli.py --help` lists the X11 client commands. It reads the endpoint from `LIVE_RUN` or `live/.run` and accepts `--relay`. Set `LIVE_KEY` or use the launcher's key file. For an isolated test with no cloud model or existing desktop, use `python tools/check_desktop.py` from the repository root.

## Context and timing

The Live engine uses a 131,072-token limit by default. The server can prefill a frame while waiting for a request. The turn loop normally waits for the client to report an applied action before using a new frame. It can proceed after a 1.5-second fallback if the acknowledgment has not arrived.

- Each captured turn can prepare a smaller image during generation. By default the session switches the previous batch to small images after 16 eligible screenshots. Waits are retained unless `keep_waits` is disabled.
- `shrink_ahead` prepares the future small-image prefix in groups of four turns and handles any final remainder. It waits for at least three gap samples and compares recent gaps against measured prefill time. It skips preparation when a fresh frame or instruction is queued. The foreground turn commits the change. This predicts idle time and cannot guarantee a latency reduction.
- `keep` defaults to `[120,240]`. The normal history path collapses older screenshots in batches. The `full` threshold of 115,000 estimated tokens can force earlier shortening. DeepSeek defaults to `shots=1`, keeping the newest screenshot even on a text-only follow-up.
- For a controlled comparison, use `{"shrink_ahead":false}`. This leaves the older prefix prefill (`ahead`) and history collapse preparation (`prepare` in the code) separate. Inspect the `shrunk` and `prepared` records in session logs to see what actually ran.

## Privacy and deployment

Treat this as a research system for trusted environments. The rendezvous sends the shared key over an unencrypted TCP relay. The direct QUIC implementation does not authenticate a public server certificate. Restrict network access to trusted peers. Do not expose the controller, reload interface, or development servers to untrusted clients.

The server saves session JSON with instructions, actions, timings, and by default screenshots and rendered prompts. `{"dump":false}` disables screenshot and prompt dumps for subsequent sessions. Other session records remain. The Linux client writes its own screenshots and reports. Generated HTML can contain sensitive content. Keep these files private. Only run trusted replay data, shell setup and check commands, and serialized Python inputs.

For local review, use `python live/viewer.py PATH_TO_SESSION OUTPUT.html`. The [design notes](DESIGN.md) document historical experiments.
