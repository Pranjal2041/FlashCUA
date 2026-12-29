<div align="center">
  <h1>FlashCUA</h1>
  <p><strong>Real-time computer use with open‑source VLMs</strong></p>
  <p>
    <a href="https://x.com/PranjalAggarw16">Pranjal Aggarwal</a> &nbsp;·&nbsp;
    <a href="https://wellecks.com">Sean Welleck</a><br>
    Carnegie Mellon University
  </p>
  <p>
    <a href="https://cmu-l3.github.io/blog/2026/flashcua/"><img src="https://img.shields.io/badge/Blog-C84124?style=for-the-badge" alt="Blog"></a>
    <a href="#demos"><img src="https://img.shields.io/badge/Demos-2563EB?style=for-the-badge" alt="Demos"></a>
    <a href="#quickstart"><img src="https://img.shields.io/badge/Quickstart-0F766E?style=for-the-badge" alt="Quickstart"></a>
    <a href="live/README.md"><img src="https://img.shields.io/badge/Docs-414856?style=for-the-badge" alt="Live guide"></a>
  </p>
</div>

Give FlashCUA a typed or spoken instruction. A vision-language model reads your screen and streams clicks and keystrokes back to your desktop.

On Click Grid, the [time from screen capture to click](https://cmu-l3.github.io/blog/2026/flashcua/#results-models) was **~100&nbsp;ms** with **Qwen4-35B-A3B** on one B300 and **~114&nbsp;ms** with **DeepSeek-V4.1-Flash-1214** on four B300s. We used both models without additional training.

## Demos

Watch FlashCUA and Skydive side by side.

<table>
  <tr>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-flights"><img src="docs/demos/flights.jpg" width="300" alt="Find a flight from Pittsburgh to New York"><br><strong>▶ Google Flights</strong></a><br><sub>Qwen4</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-robot"><img src="docs/demos/robot.jpg" width="300" alt="Use a pair of robot arms to pick up a cup"><br><strong>▶ Real Robot</strong></a><br><sub>DeepSeek</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-mona-lisa"><img src="docs/demos/mona-lisa.jpg" width="300" alt="Paint the Mona Lisa from a reference"><br><strong>▶ Paint Mona Lisa</strong></a><br><sub>DeepSeek</sub></td>
  </tr>
  <tr>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-doom"><img src="docs/demos/doom.jpg" width="300" alt="Play DOOM in real time"><br><strong>▶ Play DOOM</strong></a><br><sub>DeepSeek</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-aim"><img src="docs/demos/aim.jpg" width="300" alt="Click 30 targets in Human Benchmark Aim Trainer"><br><strong>▶ Aim Trainer</strong></a><br><sub>Qwen4</sub></td>
    <td align="center" width="33%"><a href="https://cmu-l3.github.io/blog/2026/flashcua/#qual-story"><img src="docs/demos/story.jpg" width="300" alt="Write a 2,000-word story in Google Docs"><br><strong>▶ Write a Story</strong></a><br><sub>Qwen4</sub></td>
  </tr>
</table>

## Where can I run FlashCUA?

You can use FlashCUA on [macOS](live/README.md#macos), [Windows](live/WINDOWS.md), or [Linux](live/README.md#linux) with a local or cloud GPU.

| Server | Setup |
| :--- | :--- |
| [**Modal**](#run-qwen4-on-a-live-desktop) | You can run Qwen4 on one B300 or choose [DeepSeek, Inkling, or Glimmer](live/README.md#profiles). |
| [**Reactor Serve**](https://www.reactor.inc/product/serve) | You can use [BlueDiver](https://github.com/reactor-team/reactor-cookbook/tree/main/examples/bluediver#set-up-reactor-serve)’s Mac app or Python client to run Qwen4 on one B200. |
| [**Local GPU**](#run-qwen4-on-your-own-gpu) | You can run Qwen4 on [Windows (RTX&nbsp;3090)](live/WINDOWS.md#build-from-source), [Linux (RTX&nbsp;5090)](live/README.md#linux-server), and soon&nbsp;on&nbsp;Mac. |

## Quickstart

On **Windows 11**, start with the [native Windows client](live/WINDOWS.md). It includes a desktop panel, a CLI and a source build of NInfer for the RTX 3090. The Linux quickstart below uses a private X11 desktop.

### Build and check the source

Try a click on a private virtual desktop. This uses the real client, transport and session loop with scripted model replies. You can run it without a GPU, weights or cloud credentials.

Use Linux x86-64 with Python 3.12, Git, Bash, a C compiler, current stable Rust with Cargo, `Xvfb`, `xvfb-run` and `xauth`.

```bash
git clone https://github.com/Pranjal2041/FlashCUA.git
cd FlashCUA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
python -m pip install -r tools/requirements-test.txt

live/net/build.sh
python tools/check_desktop.py --out .build/demo
```

All profiles should click the green stripe at **`(511, 413)`**. Open `.build/demo/qwen4/index.html` in a browser to inspect the frames and actions. Use a new output directory for each run, or omit `--out` to discard the reports.

### Run Qwen4 on a live desktop

[Set up Modal and the model volume](live/README.md#set-up-the-server) first. You need B300 access and the Qwen4 NVFP4 weights, tokenizer and compatible processor in the `rt-vllm-models` volume. You supply these files separately.

**This launches a paid GPU.** Live can operate your desktop and saves screenshots and prompts by default. Use an isolated desktop on a trusted network and read the [privacy and deployment notes](live/README.md#privacy-and-deployment) before connecting.

```bash
# Start one B300 with typed input and a 20-minute idle timeout.
N=1 HOURS=1 IDLE=20 GPU=B300 LIVE_ASR=0 LIVE_MODEL=qwen4 live/serve.sh
```

Keep that terminal open. Once the server is ready, run a request from another terminal in the same checkout. This example gives the model its own virtual X11 display.

```bash
source .venv/bin/activate
python live/cli.py run "Click the center of the screen, then finish." \
  --xvfb 1280x736 --timeout 30
```

For the floating **Live** panel, follow the [macOS build and connection instructions](live/README.md#macos). Type a request and press Return. Press Escape to interrupt an action. The [Live guide](live/README.md) also covers voice input, screen size and session playback.

When finished, run `live/serve.sh stop`. The server runs detached and can keep billing after you close the terminal.

### Run Qwen4 on Reactor

[BlueDiver](https://github.com/reactor-team/reactor-cookbook/tree/main/examples/bluediver) runs this repository's Qwen4 engine on [Reactor Serve](https://www.reactor.inc/product/serve) with one B200, with its own Python and macOS clients. It fetches the weights for you. Serve is in early access, so you need to [request access](https://www.reactor.inc/product/serve#access) first. The GPU is billed while it is on. Follow the [deployment guide](https://github.com/reactor-team/reactor-cookbook/blob/main/examples/bluediver/DEPLOY.md).

### Run Qwen4 on your own GPU

On **Windows with an RTX 3090**, install the [build prerequisites](live/WINDOWS.md#build-from-source), then run these commands from PowerShell at the repository root. The two model files need about 31 GiB.

```powershell
python live/windows.py setup
python live/windows.py build
python live/windows.py model
python live/windows.py app
```

Click **Control computer** at the top of the screen, type a request and press **Enter**. You can also click the microphone to speak. Live can control the real desktop. Press **Esc** once to stop, even from another app. The [Windows guide](live/WINDOWS.md) covers packaging, connecting to an existing server and measuring capture-to-click latency.

[live/local.sh](live/local.sh) runs the live server on a Linux machine with its own GPU, without Modal or vLLM. The model runs in a [ninfer](https://github.com/Neroued/ninfer) server, which must be built from a fork for now. It has been tested on one RTX 5090. [Setup and differences](live/README.md#run-locally-with-ninfer).

## How it works

A click is just `«click!511,413»` in FlashCUA’s real-time interaction language (RIL). For longer actions such as `«type!"Hello">key!return»`, the client can start typing **Hello** while the model is still generating the rest of the command.

| Stage | What happens |
| --- | --- |
| [Capture and upload](live/net/) | The client keeps a QUIC connection open. [Linux](live/cli.py) sends changed tiles and [macOS](live/mac/Sources/Live/Video.swift) can stream HEVC video. |
| [Read the screen](live/session.py) | A [patched vLLM engine](live/vllm.patch) can process a frame before the instruction arrives. Live uses gaps between turns to [compact older screenshots](live/README.md#context-and-timing). |
| [Decode](q4/kern/) | Qwen4 proposes up to five tokens with multi-token prediction. A custom CUDA kernel checks the draft alongside the current token in one pass. |
| Execute | The [Python](live/ril.py) and [Swift](live/mac/Sources/Live/Ril.swift) parsers emit text as it arrives and dispatch each complete action. |

Read the [engineering walkthrough](https://cmu-l3.github.io/blog/2026/flashcua/#efficient-kernels) or follow the [developer guide](docs/development.md) to rebuild the vLLM patches, compile the CUDA kernels and run the tests.

## Models and results

[![FlashCUA and Skydive playing Human Benchmark Aim Trainer side by side at normal speed](docs/aim-trainer.gif)](https://cmu-l3.github.io/blog/2026/flashcua/#qual-aim)

**Aim Trainer at 1× speed.** Across 30 targets, FlashCUA averaged **219 ms per target** with Qwen4, compared with **504 ms** for Skydive. The next target appears only after a hit, so the [game clock](https://cmu-l3.github.io/blog/2026/flashcua/#results-reaction) also includes the wait for the browser to draw it and the client to capture it.

Each [Aim Trainer time](https://cmu-l3.github.io/blog/2026/flashcua/#results-reaction) is an average over 30 targets. Use `LIVE_MODEL` to select a [serving profile](live/README.md#profiles).

| Model | Time per target | `LIVE_MODEL` | GPUs per worker |
| --- | ---: | --- | --- |
| [Qwen4-35B-A3B](q4/) | **219&nbsp;ms** | `qwen4` | 1 × B300 or B200 |
| [DeepSeek-V4.1-Flash-1214](deepseek/) | 225&nbsp;ms | `deepseek` | 4 × B300 by default |
| [Inkling 2 Small](inkling/) | 235&nbsp;ms | `inkling` | 2 × B300 |
| [Muse Glimmer 1.5 30B](glimmer/) | 383&nbsp;ms | `glimmer` | 1 × B300 |

Inkling can place clicks [about 40 pixels above or below the target](https://cmu-l3.github.io/blog/2026/flashcua/#limitations). The quickstart tests coordinate mapping with fixed replies. It cannot measure how accurately a model picks a target.

## Citation

If you use FlashCUA in your research, please cite the [blog post](https://cmu-l3.github.io/blog/2026/flashcua/).

```bibtex
@misc{aggarwal2026flashcua,
  title  = {{FlashCUA}: Turning Open-Source {VLMs} into Real-Time Computer-Use},
  author = {Aggarwal, Pranjal and Welleck, Sean},
  year   = {2026},
  url    = {https://cmu-l3.github.io/blog/2026/flashcua/}
}
```

## License

FlashCUA is licensed under the [Apache License, Version 2.0](LICENSE). Third-party code and separately distributed model weights retain their own licenses. See [NOTICE](NOTICE) for third-party credits and license files.
