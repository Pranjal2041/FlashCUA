# FlashCUA on Windows

Use the Windows 11 floating bar or CLI with an existing Live server, including one [running on Modal](README.md#profiles). Inference runs on the server. The client needs no CUDA toolkit or model weights. Live can operate your real desktop. Keep it supervised.

**Press Esc once to stop a task**, even from another app. This cancels queued actions and releases held keys and mouse buttons. While a task runs, Live consumes your Esc press and lets the model send Escape to the app. Esc works normally when idle. Live refuses to start control if it cannot enable the stop key.

## Build from source

Run the following commands in 64-bit PowerShell from the checkout root.

For the client, install Git, 64-bit Python 3.12 with Tcl/Tk, Rust with the `x86_64-pc-windows-msvc` toolchain, and Visual Studio 2022 C++ Build Tools with MSVC 14.44 and the Windows SDK (including `fxc.exe`). The launcher uses `uv` if installed, otherwise `venv` and `pip`. It sets up the compiler environment for the build process only.

```powershell
python live/windows.py setup
python live/windows.py test
```

[Setup](windows.py) installs the [client dependencies](../tools/requirements-ninfer.txt) in `.venv`, builds the [Rust QUIC transport](net/) with Cargo's lockfile, and compiles the [capture code](capture.cpp), [shader](capture.hlsl) and [Esc control](escape.cpp) into `livecapture.dll`. The scripted test uses a real window, real capture, loopback transport and Windows input. It exercises drag, scroll, stopping with Esc, sending Escape to the app, a Ctrl+A replacement, Unicode text and submission. Leave the window uncovered and avoid using the keyboard and mouse while it runs. The test needs an unlocked interactive desktop with space for a 1280×736 window. Use `--fullscreen` to fill the primary display.

## Connect to a Live server

Set `LIVE_KEY` to the server's key in PowerShell. Replace `HOST:PORT` with the Live relay address. Use a trusted connection and review [privacy and deployment](README.md#privacy-and-deployment) first. The rendezvous sends the key over plaintext TCP.

```powershell
python live/windows.py panel --relay HOST:PORT
```

Click **Control computer** at the top of the screen, type a request and press **Enter**. Live returns keyboard focus to the previous app. Click the microphone for local Windows dictation.

## Use the floating bar

- The [native Windows bar](win/Live.cs) expands as you type. **Shift+Enter** adds a line. A result appears below the bar. Type a follow-up in the same place to continue the conversation. Live keeps the connection and history while idle and stops sending screenshots between requests.
- The mic starts off. Click it to listen and click again to mute. [Windows speech recognition](win/Speech.cs) turns each recognized sentence into a request locally. It uses the installed desktop dictation language and default recording device. Only text goes to Live.
- Press **Esc** or click the square stop button to cancel current and queued actions. Hover and click **×** to pause, disconnect and turn off the microphone. Send another request to resume. Click **×** while paused to quit. Right-click the bar for **Quit Live** at any time.
- Press **Enter** to send. The bar stays in place with the request and stop button visible. Agent clicks can reach the app underneath it. After a click, the input worker returns the pointer to its previous position after 60 ms if you have not moved it or held a button and no new action has arrived. Right-click the bar to switch screens, center it or clear marks.
- Live sends the selected screen at 1280×736 by default. The [window filter](window_filter.h) excludes the bar and annotations from Live's own frames. Your prompts and results remain visible in ordinary screenshots and desktop shares. Keyboard input follows Windows focus and shortcuts can affect the entire desktop. Use a dedicated desktop without private content. Elevated windows, the secure desktop and a locked session are unsuitable targets.
- Right-click for **View report** or **Save screenshots**. Recording is off by default. The client and server log task text, model responses and actions. These can contain private data.

### Package an executable

```powershell
python live/windows.py package
.\.build\FlashCUA.exe --relay HOST:PORT
```

The unsigned executable includes Python, the Windows bar, capture DLL and Rust transport. Run it from a writable directory. The executable saves logs and reports in `runs` beside it. Source launches use `live/.run`. Set `LIVE_RUN` to override the directory. Keep keys, logs and reports private.

## Use the CLI

```powershell
python live/windows.py run "Describe the visible window and finish." --relay HOST:PORT --frames none
python live/windows.py run --help
```

The CLI also supports `look`, `act` and `batch`. The CLI records changed screenshots and a final image by default under `site/cli`. Use `--frames none` to omit images. Both task and batch commands accept `--display 1`, `--size 1280x736`, `--relay HOST:PORT` and `--out DIR`. Batch setup and check commands execute in a local shell. Only use trusted datasets.

## Capture and testing

The client uses DXGI Desktop Duplication with Direct3D scaling. It falls back to GDI during setup. Set `LIVE_CAPTURE` to `dxgi` or `gdi` to select a backend. Losing capture during a task stops control.

To test real inference on a guarded Windows form, use `python live/windows.py test --relay HOST:PORT`. Add `--grid 16 --fullscreen` to test a sequence of clicks. Keep the target in the foreground until the test finishes.

With FlashCUA open and idle over a light background, run the following in PowerShell. The test compares ordinary and filtered captures of the bar's rectangle with DXGI and GDI. It keeps the pixels in memory and sends no input.

```powershell
$previous = $env:LIVE_TEST_PANEL
try {
    $env:LIVE_TEST_PANEL = '1'
    .\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_windows.py -k VisiblePanelTests
} finally {
    $env:LIVE_TEST_PANEL = $previous
}
```
