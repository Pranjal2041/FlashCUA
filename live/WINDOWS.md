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
- Press **Enter** to send. The bar stays in place with the request and stop button visible. Agent clicks can reach the app underneath it. After a click, the input worker returns the pointer to its previous position after 60 ms if you have not moved it or held a button and no new action has arrived. Right-click the bar to switch screens, center it or clear marks.
- Live sends the selected screen at 1280×736 by default. Its [Windows capture session](graphics_capture.h) excludes the bar and annotations from Live's own frames. Older systems use a [fallback filter](window_filter.h). Your prompts and results remain visible in ordinary screenshots and desktop shares. Keyboard input follows Windows focus and shortcuts can affect the entire desktop. Use a dedicated desktop without private content. Elevated windows, the secure desktop and a locked session are unsuitable targets.
- Right-click for **View report** or **Save screenshots**. Recording is off by default. The client and server log task text, model responses and actions. These can contain private data.
- Quitting the local app stops its Live session and releases the GPU. The launcher keeps the NInfer child in a kill-on-close Windows job.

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
| `NINFER_PORT`, `LIVE_PORT` | NInfer listens on 127.0.0.1:8000. The separate Live server uses 127.0.0.1:9000. The local app and local GPU tests only need the first port. |
| `LIVE_CAPTURE` | `auto` starts with Windows.Graphics.Capture (WGC) for local tasks. It can fall back to DXGI Desktop Duplication and then GDI at startup. Remote clients start with DXGI. Set `wgc`, `dxgi` or `gdi` to test a specific backend. Losing capture during a task stops control. |
| `LIVE_CLICK` | By default, eligible single left clicks on the foreground window use [pen taps](pointer.cpp). A site can see `pointerType="pen"`. Set `mouse` for apps that handle a pen differently. Right clicks, modified clicks, drags and background targets use mouse input. For a target under the bar, Live temporarily enables click-through and checks the exposed window. |
| `LIVE_PROFILE` | Set to `1` before startup to log native request timings and show a stage breakdown after local GPU grid tests. |
| `NINFER_FLASHCUA_AMPERE` | Set to `0` before startup to use the original NInfer kernels and verification widths for [GPU comparisons](#comparing-the-gpu-kernels). |
| `NINFER_DRAFT_TOKENS`, `NINFER_DRAFT_MIN_P` | The Windows launcher uses at most five MTP proposals. It stops proposing after a draft with probability at or below 0.75. Set these to `3` and `0` for the previous fixed width. |
| `NINFER_VISION_RESIDENCY` | The launcher chooses `resident` at 22,272 MiB or more of reported free GPU memory. With less memory or no reading from nvidia-smi it uses `overlay` to stream the vision weights. Set either value to override the choice. |
| `LIVE_OPTIONS` | JSON overrides for Live. Defaults include `{"sizes":[[1280,736]],"dump":false,"keep":[8,32],"full":14000}`. The launcher increases the history budget for larger configured frames. Match the CLI capture size to the first configured size. |
| `NINFER_KV_DTYPE` | `bf16` by default. `rk8v4` leaves more memory for the desktop at the cost of reduced precision. |
| `NINFER_URL`, `NINFER_MODEL`, `NINFER_API_KEY` | For `python live/windows.py serve` against an existing patched NInfer on this Windows machine, in the same login session. The managed launcher generates a fresh local NInfer key on each startup. |

The 3090 profile uses one sequence, a 32,768-token engine context, 1,024-token prefill chunks and up to five MTP draft tokens. Embeddings and the n-gram table live in system memory. The 920 image tokens and the usual text for a new turn fit in one chunk. Warm-up caches the same system prompt used by the Windows client.

The [local client](windows_local.py) runs the Live session in process. It prepares the Direct3D shader and readback buffers on a synthetic black texture at startup. It calls `StartCapture` only during an active request and releases the active pool on pause or completion. The standalone server and remote clients still use the network transport.

After input, Windows can present a cursor movement, a pressed button or an unrelated animation before it paints the response. [Capture](graphics_capture.h) checks the time and dirty regions of each presentation. The [Windows adapter](win32desk.py) also checks a 9×9 patch near the tap. A substantial change across most of the patch can wake the client immediately. For a subtle change or a dialog that appears elsewhere, it keeps the latest frame for up to 80 ms after expected input delivery. The first pen contact allows an extra 32 ms for Windows to translate it into mouse input. These are ceilings. There is no fixed post-click sleep. The [click rings](win/Marks.cs) use small preallocated windows and wait 16 ms to draw so they interfere less with input.

Direct3D scales the desktop to RGB. For local WGC, the client writes each result to its own Windows mapping, sends a read-only view to Live and passes the mapping name to NInfer over authenticated loopback HTTP. [CUDA kernels](ninfer/screenshot.cu) convert the RGB bytes to BF16 image patches and fuse vision projection biases with the next activation or residual addition, keeping the original BF16 rounding. HTTP carries prompt text, token IDs and the streamed answer. No image bytes traverse the socket.

Live makes a 448×256 thumbnail while each request runs. With the resident vision tower it can encode that thumbnail during the redraw without changing the current text sequence. When the next turn requires a history rebuild, it starts prefilling the known prefix while Windows draws the result. [Batched vision](ninfer/screenshot_batch.inc) keeps each thumbnail's positions and attention independent. Live still shrinks full screenshots in batches of eight, collapses older images and can trim history before the engine limit. Rebuilding can outlast the wait for the next frame. For comparisons, set `vision_ahead` to `false` in `LIVE_OPTIONS` to disable thumbnail pre-encoding or `shrink_ahead` to `false` to disable both kinds of advance work.

With the automatic local history budget, a trim that falls partway through an eight-image batch can wait for the resize. Live then applies the trim to the original turns and includes the new turns in the same rebuild. This avoids prefilling full-size images immediately before replacing them. It checks both the estimated size and the previous request's token usage against the available context, reserving 2,500 tokens for the next image and instruction plus the configured answer allowance. A custom `full` or `"batch_trim": false` restores immediate trimming.

FlashCUA uses more than the standard chat route. The [request parser](ninfer/serialized_request.inc) and [vision adapter](ninfer/serialized_vision.inc) handle text, prior token IDs, cache boundaries and RGB images in `/v1/chat/serialized`. New pixels arrive through a named Windows mapping. Later requests use an image ID. A cache miss returns HTTP 409 and the [Python backend](backends/ninfer.py) republishes the pixels. The action grammar constrains streaming output and the final event carries the sampled token IDs for the next prompt.

## Check the capture filter

With FlashCUA open and idle over a light background, run the following in PowerShell. The test compares ordinary and filtered captures of the bar's rectangle with WGC, DXGI and GDI. It keeps the pixels in memory and sends no input.

```powershell
$previous = $env:LIVE_TEST_PANEL
try {
    $env:LIVE_TEST_PANEL = '1'
    .\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_windows.py -k VisiblePanelTests
} finally {
    $env:LIVE_TEST_PANEL = $previous
}
```

With the app closed, the second check launches just the bar and draws and clears marks. It compares the first mark and a later click ring in two simultaneous WGC sessions. Use a plain background.

```powershell
$previous = $env:LIVE_TEST_MARKS
try {
    $env:LIVE_TEST_MARKS = '1'
    .\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_windows.py -k VisibleMarkTests
} finally {
    $env:LIVE_TEST_MARKS = $previous
}
```

## Measure the local GPU

Quit the app before running the following checks. Leave the test window in the foreground and keep your hands off the keyboard and mouse. Press Esc to stop. Each GPU command starts its own local server and releases it afterwards.

```powershell
python live/windows.py test --gpu --fullscreen --out .build/verified-form
python live/windows.py test --animate --fullscreen --grid 256 --seed 300 --out .build/verified-script
$profileBefore = $env:LIVE_PROFILE
try {
    $env:LIVE_PROFILE = '1'
    python live/windows.py test --gpu --fullscreen --grid 60 --seed 4032 --out .build/verified-grid
    python live/windows.py test --gpu --fullscreen --animate --grid 60 --seed 300 --out .build/verified-motion
} finally {
    $env:LIVE_PROFILE = $profileBefore
}
python live/windows.py benchmark --turns 60 --seed 3090
```

- The [form](../tools/check_windows.py) checks the submitted field and the model's completion message. The [grid](../tools/windows_grid.py) uses a foreground window with 16×16 cells. A target moves only after a hit. The scripted check inspects the expected target pixel in every frame and can expose a stale screenshot even if a subsequent click would have hit. With `--gpu` only the test harness knows the target order. The model receives screenshots and instructions. `--animate` adds unrelated updates at the edge of the desktop.
- The [server checks](../tools/check_ninfer_windows.py) cover authentication, the regular chat route, malformed requests, image lifetime and retry, streamed token IDs, grammar changes, prompt reuse and cancellation. The [moving-button benchmark](../tools/check_ninfer.py) then feeds synthetic frames to NInfer without desktop input. It counts waits, stops and misses separately. Seeds control the target positions. Sampling and Windows scheduling can still vary.
- For a separate numerical check, set `NINFER_FLASHCUA_VERIFY_BATCH=1` before the benchmark. Inspect `ninfer.log` for the comparisons of one full screenshot and batches of 2, 4 and 8 thumbnails against individual unfused encodes. A single differing BF16 value fails the request. Disable the check before timing.

### Reading the timings

The packaged app records client timings without enabling profiling. Pause to finish the session and flush its log. Open `index.html` in its `.build/runs/client-*` directory for median and p95 timings. Frame times in local reports start at the first capture request. For a text breakdown of the latest local conversation, run the following from the checkout.

```powershell
$lastRun = Get-ChildItem .build/runs -Directory -Filter 'client-*' | Sort-Object Name -Descending | Select-Object -First 1
python tools/windows_latency.py $lastRun.FullName
```

The ordinary report counts completed turns with one successful click. It can time submission to Windows. Only the instrumented grid can confirm target receipt and hits. Add a matching NInfer timing log for native vision and prefill times.

For an independent measurement of the packaged app, open **FlashCUA.exe** and run the following in a normal, non-elevated PowerShell at the same privilege level as Live. The receiver only observes messages delivered to its own window. It creates a new file for each test.

```powershell
$receipt = ".build/receipt-$([DateTime]::UtcNow.Ticks).json"
.\.venv\Scripts\python.exe -B tools/windows_grid.py $receipt --grid 60 --seed 4032
```

Start a fresh conversation over the full-screen grid and give Live this instruction.

> Click the blue square once. Each time it moves, click it again. Keep going until you see 'Grid complete', then finish. Stay in this grid.

After completion, pause Live with **×**, then press **Esc** in the grid. Use the same PowerShell window to compare both clocks.

```powershell
$lastRun = Get-ChildItem .build/runs -Directory -Filter 'client-*' | Sort-Object Name -Descending | Select-Object -First 1
python tools/windows_latency.py $lastRun.FullName --receiver $receipt
```

The comparison rejects mismatched counts or timestamps. The receiver records the native pen down (`WM_POINTERDOWN`), its translation to mouse down (`WM_LBUTTONDOWN`) and the grid's own Python handler. The model's final text can miscount clicks. The receiver counts the actual hits.

On a GPU grid test, `LIVE_PROFILE=1` prints a [breakdown](../tools/windows_latency.py) for all clicks, the first click, incremental updates and long prefills. To repeat the analysis use `python tools/windows_latency.py .build/verified-grid PATH_TO_TIMINGS_JSONL`. The launcher prints the path to `ninfer.log` and writes `timings.jsonl` beside it. Keep each run's logs together. Client timestamps and Windows server timestamps share a monotonic clock. The reporter checks request IDs, token counts, action IDs and frame numbers.

| Metric | What it measures |
| --- | --- |
| `wait_for_frame` | Time blocked in WGC waiting for the desktop to present a suitable frame. |
| `capture_to_ninfer` | Active time from the capture request through scale, readback, local handoff, dispatch and HTTP request arrival at NInfer. Excludes presentation wait and blocking on an earlier prefix. |
| `wall_to_ninfer` | Elapsed time to the same endpoint, including those waits. |
| `capture_to_admission` | Active time through native prompt preparation. |
| `capture_to_headers` | Active time through receipt of the HTTP response headers. |
| `capture_to_submit` | Wall time until Windows input submission, including model execution. |
| `active_to_submit` | Also includes the response headers, streamed action delivery and Windows input submission. |
| `active_to_pointer` | Active time through the target window's native pointer-down message. Available only for matched pointer events. |
| `active_to_mouse` | Active time through the target's mouse-down message, including translation for older mouse controls. |
| `pointer_to_mouse` | Elapsed time between the two messages in the same receiver. |
| `active_to_receipt` | Uses the grid's actual button-down callback as the endpoint, including Windows input delivery. |
| `residual_to_receipt` | Total elapsed time less frame wait, vision, prefill and decode through the action. Includes engine costs outside those stages. |
| `outside_model_wall` | Time left after model computation, with presentation wait included. |
| `capture_to_receipt` | Full wall time from requesting that frame to button-down, including the waits and model. |
| `between_clicks` | Interval between successive button-down events, including intervening model waits. |

The tool charges the part of history or thumbnail work that overlaps other stages only once. These overlaps are estimates from native durations and stream timestamps. Stage medians need not sum to the median of a whole turn. Open `index.html` in the output directory for the timeline. `grid.json` contains actual click positions and times. Run logs and saved screenshots can contain private data.

### Test the packaged app in Edge

Open [the offline click test](../tools/windows_click_test.html) from disk in a maximized Edge window. Use the default order or append `?seed=3090` to the file URL. Open **FlashCUA.exe**, click the bar and enter the following request.

> Click the blue circle once each time it moves. Keep clicking until the page says Complete at 30 of 30, then finish. Stay on this page.

The page counts trusted clicks, misses in the page and pointer types. It measures the 29 intervals from the first successful click to the last, including app rendering, retries and history rebuilds. Reload for another run. The page makes no network requests.


### Comparing the GPU kernels

With the local app closed, run the following from the checkout root after rebuilding NInfer.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B tools/compare_ninfer_gpu.py --turns 60 --pairs 2
```

The [comparison](../tools/compare_ninfer_gpu.py) starts fresh servers from the same binary, alternates which path goes first and keeps vision residency fixed. It uses generated screens with a moving button. No desktop is captured or clicked. A scripted client clock keeps the time since the previous action identical in both prompts, including after waits. Timings come from the server's real clock. It checks every final token sequence, sampling seed, prompt timestamp, prompt length, number of newly computed tokens and volume of streamed vision weights. Low-accuracy runs are flagged and retained for comparison. Raw server logs are under `.build/gpu/compare-*`.

By default the command compares the complete profiles. Add `--compare kernels` to hold drafting at three or `--compare drafting` to hold the optimized engine fixed. The Windows kernels preserve the model formats, 32,768-token context, BF16 KV cache, 920 visual tokens, action grammar and sampling settings. The original implementations remain available for other layouts and for comparisons.

* [Vision attention](ninfer/ampere_vision.inc) stages the vision encoder's 72-element heads directly. Each warp keeps its queries in registers and pads the last tensor core operation with zeros.
* [QKV preparation](ninfer/screenshot.cu) combines the vision bias and rotary embedding in one pass. The bias still rounds to BF16 before rotation.
* [Sparse attention](ninfer/ampere_sparse.inc) shares the lookup for four consecutive positions between K and V. The transposed value calculation fills the eight-head dimension and preserves the three BF16 terms of each FP32 probability.
* [Expert products](ninfer/ampere_moe.inc) unpack IQ4_XS and Q4_K weights into registers on the 512×2048 and 2048×512 projections. Each warp processes 16 rows. They skip unused groups of eight columns at the end of each expert's work. The kernels cover 256 to 2,048 tokens, including pairs of 1,024-token chunks during prompt rebuilds.
* The [hyper-connection mix](ninfer/ampere_mix.inc) loads the 256 input values for the Q8 projection into registers. Each thread computes two neighboring hidden values per token. Sharing only the weights reduces shared memory per block from 52,224 to 33,792 bytes.
* For local sessions the target model still samples the final token when an MTP proposal predicts a stop. Columns after that proposal cannot contribute to the current round. Leaving them out saves GPU work whether the target accepts or rejects the proposed stop.

Two 60-turn pairs on an RTX 3090 with CUDA 12.8, resident vision, screen seed 3090 and first sampling seed 59000 produced identical token IDs and 120 hits per configuration. The table shows medians over 100 incremental turns per configuration. Each had 960 new prompt tokens. Decode excludes the first output token, which comes from prefill. Server time includes image encoding and generation, and excludes screen capture and input delivery.

| Measure | Original, 3 drafts | Optimized, up to 5 drafts |
| --- | ---: | ---: |
| Vision | 90.38 ms | 84.65 ms |
| Prefill | 178.34 ms | 151.82 ms |
| Prefill tokens/s | 5,383 | 6,323 |
| Decode | 80.84 ms | 67.00 ms |
| Decode tokens/s | 323 | 393 |
| Time to first token | 271.60 ms | 239.45 ms |
| Server time per turn | 351.37 ms | 306.43 ms |
| Total server time across all 120 turns, including first prompts and rebuilds | 55.716 s | 48.703 s |

The GPU reached 86 °C and reported thermal throttling during both configurations. These are paired measurements on one machine. Accuracy varies with the inputs and sampling seed. A separate 32-turn test on an earlier build produced the same 21 hits, seven misses and four waits on both paths.

### Measured latency on one RTX 3090

Windows 11, a 3840×2160 display at 59 Hz, WGC, resident vision weights and Qwen4-35B-A3B UD-IQ4_XS. The model saw a 1280×736 image (920 tokens) on each turn. Times in milliseconds include every button-down, including the first one, misses and history rebuilds.

| Stage | Grid median | Grid p95 | Animated median | Animated p95 |
| --- | ---: | ---: | ---: | ---: |
| Capture, filtering, scaling and readback | 1.10 | 1.53 | 1.07 | 1.44 |
| Local handoff | 0.18 | 0.23 | 0.19 | 0.23 |
| Active through NInfer arrival | 2.28 | 3.20 | 2.28 | 2.99 |
| Active through native prompt preparation | 3.50 | 4.31 | 3.48 | 4.19 |
| Active through Windows input submission | 4.69 | 5.85 | 4.77 | 5.62 |
| Active through target button-down | 6.92 | 8.74 | 7.26 | 8.78 |
| Residual through target button-down | 7.12 | 8.99 | 7.48 | 9.47 |
| Wait for a fresh frame | 37.59 | 45.58 | 38.43 | 48.55 |
| Wall time to NInfer arrival | 40.87 | 340.00 | 42.99 | 343.75 |
| Wall time outside model stages | 33.16 | 40.88 | 32.54 | 45.77 |
| Total capture request to button-down | 365.45 | 721.03 | 377.69 | 669.15 |

The grid took 24.91 s at seed 4032, with 60 hits in 60 clicks. The animated grid took 26.18 s at seed 300, with 60 hits in 61 clicks and one wait. The missed click was one cell to the right of the visible target. The first pen press took longer for Windows to deliver. Active overhead through receipt was 27.53 and 35.38 ms for the first clicks. All 119 subsequent clicks were below 10 ms on both active and residual measurements. Waiting for the target application and Windows to display new pixels can take multiple refreshes.

[Figure 2 in the FlashCUA post](https://pranjal2041.github.io/realtime-vlm-blog/) illustrates a 1080p turn on a MacBook and remote B300. Its ~25 ms capture and upload stage is about 11 times the local active median through NInfer arrival. The post's ~20 ms return and execution stage compares with 3.11 ms on the grid. The endpoints, hardware and workloads differ. The separate 219 ms Human Benchmark result includes browser rendering.

For the grid's 52 incremental turns, median vision was 91.26 ms, screenshot prefill 190.41 ms and decode through the click 39.82 ms. The post shows 16, 20 and ~19 ms respectively. Thumbnail encoding fit into the redraw. On seven history rebuilds, median prefix prefill was 325.68 ms and the median time still blocking after frame arrival was 304.06 ms. The single-sequence server can overlap only part of a rebuild.

Before aligning the trim with the resize, the same 60 targets took 30.45 s. Nine rebuilds blocked for 5.38 s in total, with a maximum of 1.53 s. With alignment the corresponding times were 2.59 s and 0.69 s. Decode through the clicks also varied from 5.30 s to 2.58 s in total, so only part of the speedup came from the new schedule.

The packaged bar completed two offline Edge runs with resident vision weights, 30 pen clicks and zero misses each. The page measured median intervals of 380 ms at seed 3090 and 384 ms at seed 114, with means of 415 and 419 ms. The client measured active overhead through Windows submission of 5.79 and 5.41 ms median, 8.29 and 7.33 ms p95. The first submissions took 11.29 and 10.43 ms. All subsequent submissions took under 10 ms. These traces stop at input submission. The browser page measures intervals separately.

An independent receiver on the regular desktop measured the packaged bar at seed 4032. The grid completed in 29.55 s with 60 hits in 61 clicks. One click landed three pixels to the left of its target. Capture and local transfer together took 1.64 ms median and 3.29 ms p95. Active time through submission was 5.31/7.25 ms (median/p95), through native pointer down 6.13/8.48 ms, through mouse down 13.63/17.83 ms and through the Tk handler 13.91/18.20 ms. Desktop presentation wait was 25.18/40.87 ms. The first native press took 25.83 ms of active time. Only the submission measurement was under 10 ms on every click.

Before delaying the ring, the receiver saw 60 hits in 60 clicks in 25.99 s. Active time to native pointer down was 8.27/11.24 ms and to mouse down 19.98/24.40 ms. The shorter overall run reflects different model responses. For an input-only comparison, delaying the ring dropped median native pointer delivery from 1.81 to 0.99 ms and mouse delivery from 11.73 to 7.64 ms over 28 marked clicks each.

A third run at seed 4032 with overlay vision weights also hit 30 of 30 with zero misses. The browser measured a 488 ms median and 702 ms mean. Active overhead through submission was 5.53 ms median and 7.47 ms p95. Decoding the longest action alone took 1.76 s. The runs differ in generated response lengths as well as vision residency.

The foreground form was submitted correctly in 1.65 s. The server-only benchmark at seed 3090 scored 60 hits in 60 turns with a 354 ms median to complete an incremental action. An earlier build at the same seed had 55 hits, three misses and two waits. The target sequence alone does not determine the model's answers. During sustained testing this GPU reached 85 °C and reported thermal throttling.
