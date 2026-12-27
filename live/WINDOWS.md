# FlashCUA on Windows

Open **FlashCUA.exe**. Click **Control computer** at the top of the screen, type what you want done and press **Enter**. Live returns keyboard focus to the previous app. Click the microphone for local Windows dictation. You can send a request while the model loads.

The floating bar and CLI work with a trusted Live server or a local Qwen4 stack on an RTX 3090. Local inference uses native Windows processes and requires neither WSL nor a cloud account. Live can operate your real desktop. Keep it supervised.

**Press Esc once to stop a task**, even from another app. This cancels queued actions and releases held keys and mouse buttons. While a task runs, Live consumes your Esc press and lets the model send Escape to the app. Esc works normally when idle. Live refuses to start control if it cannot enable the stop key.

## Build from source

Run commands in 64-bit PowerShell from the checkout root. The tested setup was Windows 11 x64 with Python 3.12.10, a single 3840×2160 display at 200% scaling, 64 GiB of system RAM and a 24 GiB RTX 3090. Local inference used almost all VRAM. Close other GPU-heavy applications first.

For the client, install Git, 64-bit Python 3.12 with Tcl/Tk, Rust with the `x86_64-pc-windows-msvc` toolchain, and Visual Studio 2022 C++ Build Tools with MSVC 14.44 and the Windows SDK (including `fxc.exe`). The launcher uses `uv` if installed, otherwise `venv` and `pip`. It sets up the compiler environment for the build process only.

```powershell
python live/windows.py setup
python live/windows.py test
```

[Setup](windows.py) installs the [client dependencies](../tools/requirements-ninfer.txt) in `.venv`, builds the [Rust QUIC transport](net/) with Cargo's lockfile, and compiles the [capture code](capture.cpp), [shader](capture.hlsl) and [Esc control](escape.cpp) into `livecapture.dll`. The scripted test uses a real window, real capture, loopback transport and Windows input. It exercises drag, scroll, stopping with Esc, sending Escape to the app, a Ctrl+A replacement, Unicode text and submission. Leave the window uncovered and avoid using the keyboard and mouse while it runs. The test needs an unlocked interactive desktop with space for a 1280×736 window. Use `--fullscreen` to fill the primary display.

### Local RTX 3090 server

Also install the NVIDIA driver, CUDA Toolkit 12.8 with `nvcc` on PATH, CMake and Ninja (the Visual Studio C++ CMake tools work). The build uses the system `curl.exe` and `tar.exe`. Allow room for the source and build trees in addition to the 30.9 GiB of model data.

```powershell
python live/windows.py build --jobs 8
python live/windows.py model
python live/windows.py test --gpu --fullscreen
python live/windows.py app
```

The [build script](../tools/build_ninfer_windows.py) verifies the pinned [NInfer source](https://github.com/iamwavecut/ninfer-all/tree/79d5ab5a2d7189aa5bfdc7a4ddcd543f7fa57ecd), applies [FlashCUA's changes](ninfer/windows.patch), builds zlib and zstd, and links the CUDA server for SM 8.6 against a pinned [FFmpeg LGPL shared build](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/tag/autobuild-2026-11-30-12-45). NInfer fetches its pinned mbedTLS source through CMake. A complete x64 Windows vcpkg triplet with those media libraries can be supplied via `NINFER_VCPKG_TREE`. Run `build` again after changing the overlay. The server's `--version` includes the source revision and a digest of the FlashCUA changes.

The model command fetches the [Qwen4-35B-A3B UD-IQ4_XS model](https://huggingface.co/WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-all/tree/38b9a3d03b29d1879b4d3c6142ab639eec748d36) and [IQ4_NL n-gram table](https://huggingface.co/WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all/tree/4e81eccacbc8ce049b043784fd1207049b78e394) to `.build/ninfer`. It resumes partial downloads and verifies SHA-256 even for existing files. Model and dependency licenses apply separately.

## Use the floating bar

- The [native Windows bar](win/Live.cs) expands as you type. **Shift+Enter** adds a line. A result appears below the bar. Type a follow-up in the same place to continue the conversation. Live keeps the connection and history while idle and stops sending screenshots between requests.
- The mic starts off. Click it to listen and click again to mute. [Windows speech recognition](win/Speech.cs) turns each recognized sentence into a request locally. It uses the installed desktop dictation language and default recording device. Only text goes to Live.
- Press **Esc** or click the square stop button to cancel current and queued actions. Hover and click **×** to pause, disconnect and turn off the microphone. Send another request to resume. Click **×** while paused to quit. Right-click the bar for **Quit Live** at any time.
- Press **Enter** to send. The bar stays in place with the request and stop button visible. Agent clicks can reach the app underneath it. Right-click the bar to switch screens, center it or clear marks.
- Live sends the selected screen at 1280×736 by default. Its [capture filter](window_filter.h) removes the bar and annotations only from Live's own frames. Your prompts and results are visible in ordinary screenshots and desktop shares. Keyboard input follows Windows focus and shortcuts can affect the entire desktop. Use a dedicated desktop without private content. Elevated windows, the secure desktop and a locked session are unsuitable targets.
- Right-click for **View report** or **Save screenshots**. Recording is off by default. The client and server log task text, model responses and actions. These can contain private data.
- Quitting the local app releases the GPU by shutting down its own Live and NInfer child processes. The launcher assigns each child to a kill-on-close Windows job before it starts.

### Package an executable

```powershell
python live/windows.py package
.\.build\FlashCUA.exe
```

Packaging recompiles the capture DLL and [the bar](win/Pill.xaml) from this checkout. The bar uses the Windows .NET Framework 4.8 C# compiler and WPF. The executable contains the native bar, Python, Live, both client DLLs and the prompt. The CUDA server and model data stay separate. The local executable expects the following layout beneath its own directory, or set `NINFER_HOME` to the directory containing both model files and the `build` subdirectory.

```text
FlashCUA.exe
ninfer/
    build/apps/ninfer-serve.exe
    build/apps/*.dll
    Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer
    Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer
```

Use a writable location. The packaged launcher defaults to `runs` beside the executable. Source launches use `live/.run`. Set `LIVE_RUN` to change the location. Keep the key, reports and logs private. Local server logs go under `windows-*` and each conversation writes a separate `client-*` report. The generated executable is a local unsigned build.

## Use a server separately

To keep Qwen loaded across CLI tasks, run `python live/windows.py local` and leave that terminal open. In a second PowerShell in the same checkout, use one of the following commands.

```powershell
python live/windows.py panel
python live/windows.py test --relay 127.0.0.1:9000
python live/windows.py run "Describe the visible window and finish." --frames none
python live/windows.py run --help
```

The CLI also supports `look`, `act` and `batch`. The CLI records changed screenshots and a final image by default under `site/cli`. Use `--frames none` to omit images. Both task and batch commands accept `--display 1`, `--size 1280x736`, `--relay HOST:PORT` and `--out DIR`. Batch setup and check commands execute in a local shell. Only use trusted datasets.

To connect to an existing Live server, set `LIVE_KEY` to its key over a trusted channel and use `python live/windows.py panel --relay HOST:PORT` or `.\.build\FlashCUA.exe --relay HOST:PORT`. This requires no local model or CUDA server. See [privacy and deployment](README.md#privacy-and-deployment) before connecting to another machine. The rendezvous sends the key over plaintext TCP.

### Local settings

| Setting | Behavior |
| --- | --- |
| `NINFER_PORT`, `LIVE_PORT` | Local HTTP and Live rendezvous ports, default 8000 and 9000 on 127.0.0.1. Use different ports if occupied. |
| `LIVE_CAPTURE` | `auto` uses DXGI Desktop Duplication and GPU area scaling. It can fall back to GDI on unsupported displays at startup. Set `dxgi` or `gdi` to test one path. Access loss during a task stops control. |
| `LIVE_OPTIONS` | JSON overrides for Live. Defaults include `{"sizes":[[1280,736]],"dump":false,"keep":[8,32],"full":14000}`. The launcher increases the history budget for larger configured frames. Match the CLI capture size to the first configured size. |
| `NINFER_KV_DTYPE` | `bf16` by default. `rk8v4` leaves more memory for the desktop at the cost of reduced precision. |
| `NINFER_URL`, `NINFER_MODEL`, `NINFER_API_KEY` | For `python live/windows.py serve` against an existing patched NInfer on this Windows machine, in the same login session. The managed launcher generates a fresh local NInfer key on each startup. |

The 3090 profile uses one sequence, a 32,768-token engine context, a 512-token prefill chunk, three MTP draft tokens, embeddings and the n-gram table in system memory, and vision weights streamed through a GPU workspace. A normal update fits in two prefill chunks. Live shrinks full screenshots in batches of eight, collapses older images and can trim history earlier than the engine limit. This trades older visual context for shorter rebuilds.

FlashCUA uses more than the standard chat route. The [request parser](ninfer/serialized_request.inc) and [vision adapter](ninfer/serialized_vision.inc) handle text, prior token IDs, cache boundaries and RGB images in `/v1/chat/serialized`. New pixels arrive through a named Windows mapping. Later requests use an image ID. A cache miss returns HTTP 409 and the [Python backend](backends/ninfer.py) republishes the pixels. The action grammar constrains streaming output and the final event carries the sampled token IDs for the next prompt.

## Check the capture filter

With FlashCUA open and idle over a light background, run the following in PowerShell. The test compares ordinary and filtered captures of the bar's rectangle with both DirectX and GDI. It keeps the pixels in memory and sends no input.

```powershell
$previous = $env:LIVE_TEST_PANEL
try {
    $env:LIVE_TEST_PANEL = '1'
    .\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_windows.py -k VisiblePanelTests
} finally {
    $env:LIVE_TEST_PANEL = $previous
}
```

## Measure the local GPU

Close the local app before launching these commands. Each starts its own server and releases it afterwards. The two desktop checks need the test window in the foreground.

```powershell
python live/windows.py test --gpu --fullscreen --out .build/verified-form
python live/windows.py test --gpu --fullscreen --grid 24 --seed 4032 --out .build/verified-grid
python live/windows.py benchmark --turns 60 --seed 3090
python live/windows.py benchmark --turns 230 --seed 3090
```

- The [form test](../tools/check_windows.py) verifies the field value, submission and the model's completion message. The [grid test](../tools/windows_grid.py) draws a native 16×16 grid inspired by the [FlashCUA blog](https://cmu-l3.github.io/blog/2026/flashcua/). Only the scripted variant gets target positions. The real model receives screenshots and instructions. Each hit moves the blue square, and the test requires all targets. The grid accepts only unmodified clicks in its own foreground window.
- Open `index.html` in the output directory to see actions and timings. `run.json` reports capture mode, fallback reason, frame counts and recording status. `grid.json` pairs the capture timestamp of each acted-on frame with the button-down event received by the window. This includes encoding, Live, inference and input delivery. It excludes server startup and time spent waiting for the next capture.
- The benchmark first [checks the server contract](../tools/check_ninfer_windows.py), including authentication, the normal chat route, invalid metadata, missing images, a real Windows mapping, image reuse, streamed token IDs, grammar and cancellation. Then [the moving-button test](../tools/check_ninfer.py) uses synthetic frames and measures from frame arrival to the complete action. There is no desktop input in this test. It reports waits and stops separately from hits and misses. The seed fixes the sequence of targets. It does not fix model sampling.

### Results on one RTX 3090

These are individual local runs, using 1280×736 model inputs. The desktop runs used DirectX capture of a 3840×2160 screen. The numbers are specific to this machine and the quantized model.

| Check | Observed result |
| --- | --- |
| Guarded form | Entered `Flash3090`, submitted and finished in 3.27 s. 28 frames, zero skipped. |
| Grid, 24 targets, seed 4032 | 24 hits in 24 clicks. Median 373.5 ms, p90 384.9 ms, slowest 1.51 s. |
| Grid, 16 targets, seed 3090 | 16 hits in 17 clicks. Median 373.3 ms, p90 1.38 s. |
| Moving button, 60 turns, seed 3090 | 60 hits. Median 442 ms to complete an ordinary action. |
| Moving button, 230 turns, seed 3090 | 196 hits, 19 misses, 13 waits, 2 stops. Typed 221 tokens/s with grammar and 253 without. |
| Moving button, 230 turns, seed 8612 | 198 hits, 22 misses, 9 waits, 1 stop. |

Ordinary turns in the two long runs took about 0.4 s from frame arrival to complete action and read a median of 960 uncached tokens. Rebuilding history can take 1–2 s. A long generated response took 6.4 s in one run. Long sessions can repeat a missed click. The GPU reached 84–85 °C and reported software thermal throttling during sustained load. Keep headroom for other applications and monitor temperature on your own hardware.
