"""FlashCUA Live for Windows 11 x64. Run from the checkout with Python 3.12.

  python live/windows.py setup           install client dependencies and build transport and capture DLLs
  python live/windows.py build           compile the SM 8.6 NInfer server from source
  python live/windows.py model           fetch and verify the Qwen4 model and n-gram table
  python live/windows.py package         build .build/FlashCUA.exe with its own Python runtime
  python live/windows.py app             start NInfer, Live and the desktop panel
  python live/windows.py local           run both servers until Ctrl+C
  python live/windows.py serve           run Live against an already running patched NInfer
  python live/windows.py panel           open the panel for an existing Live server
  python live/windows.py run "task"      use the CLI (also look, act, batch)
  python live/windows.py test            guarded desktop test, scripted model
  python live/windows.py test --gpu      run the local app stack on a guarded form, shut down
  python live/windows.py test --gpu --grid 16 --fullscreen   time actual clicks on a guarded grid
  python live/windows.py test --relay 127.0.0.1:9000    guarded test through a running Live server
  python live/windows.py benchmark        launch NInfer for the GPU checks, then shut it down
"""
import contextlib
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VENV = ROOT / ".venv"
PYTHON = VENV / "Scripts/python.exe"
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))
import build_ninfer_windows as compiler

FROZEN = getattr(sys, "frozen", False)
if FROZEN:
    ROOT = Path(sys.executable).parent
    compiler.WORK = Path(os.getenv("NINFER_HOME", ROOT / "ninfer")).resolve()
    compiler.EXE = compiler.WORK / "build/apps/ninfer-serve.exe"
    os.environ["LIVENET_LIB"] = str(HERE / "livenet.dll")
    os.environ.setdefault("LIVE_RUN", str(ROOT / "runs"))


def build_capture(directory):
    """Use the Windows SDK shader compiler. Client-only machines need no CUDA toolkit."""
    compiler.load_msvc()
    directory.mkdir(parents=True, exist_ok=True)
    if not shutil.which("fxc"):
        sys.exit("Install the Windows SDK with the Direct3D shader compiler (fxc.exe)")
    subprocess.run(["fxc", "/nologo", "/T", "cs_5_0", "/E", "main", "/O3",
                    "/Fh", "capture_shader.h", "/Vn", "capture_shader", HERE / "capture.hlsl"],
                   cwd=directory, check=True)
    subprocess.run(["cl", "/nologo", "/std:c++17", "/utf-8", "/W4", "/MT", "/EHsc", "/LD", "/O2",
                    "/I.", HERE / "capture.cpp", HERE / "escape.cpp", HERE / "pointer.cpp",
                    "/Fe:livecapture.dll",
                    "dxgi.lib", "d3d11.lib", "user32.lib", "gdi32.lib", "magnification.lib", "windowsapp.lib"],
                   cwd=directory, check=True)


def build_panel(directory, icon=None):
    """Build the WPF bar with the .NET Framework included in Windows 11."""
    dotnet = Path(os.environ["WINDIR"]) / "Microsoft.NET"
    framework = dotnet / "Framework64/v4.0.30319"
    wpf = framework / "WPF"
    source = HERE / "win"
    speech = next((dotnet / "assembly/GAC_MSIL/System.Speech").glob("v4.*/System.Speech.dll"), None)
    if not speech or not (framework / "csc.exe").exists():
        sys.exit("Install the Windows .NET Framework 4.8 runtime with System.Speech.")
    directory.mkdir(parents=True, exist_ok=True)
    exe = directory / "LivePanel.exe"
    refs = [wpf / (name + ".dll") for name in ("WindowsBase", "PresentationCore", "PresentationFramework")]
    refs.extend([speech, framework / "System.Xaml.dll", framework / "System.Web.Extensions.dll"])
    subprocess.run([framework / "csc.exe", "/nologo", "/platform:x64", "/optimize+", "/codepage:65001",
                    "/target:exe", f"/out:{exe}", f"/resource:{source / 'Pill.xaml'},Pill.xaml",
                    *([f"/win32icon:{icon}"] if icon else []), *(f"/reference:{r}" for r in refs),
                    *sorted(source.glob("*.cs"))], check=True)
    return exe


def setup():
    requirements = TOOLS / "requirements-ninfer.txt"
    if shutil.which("uv"):
        if not PYTHON.exists():
            subprocess.run(["uv", "venv", "--python", sys.executable, VENV], check=True)
        subprocess.run(["uv", "pip", "install", "-p", PYTHON, "-r", requirements], check=True)
    else:
        if not PYTHON.exists():
            subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
        subprocess.run([PYTHON, "-m", "pip", "install", "-r", requirements], check=True)
    os.environ["PATH"] += os.pathsep + str(Path.home() / ".cargo/bin")
    if not shutil.which("cargo"):
        sys.exit("Install Rust for x86_64-pc-windows-msvc and the Visual Studio C++ Build Tools")
    if shutil.which("rustup") and not os.getenv("RUSTUP_TOOLCHAIN"):
        active = subprocess.run(["rustup", "show", "active-toolchain"], capture_output=True)
        if active.returncode:
            installed = subprocess.check_output(["rustup", "toolchain", "list"], text=True)
            choices = [s.split()[0] for s in installed.splitlines() if "x86_64-pc-windows-msvc" in s]
            if len(choices) == 1:
                os.environ["RUSTUP_TOOLCHAIN"] = choices[0]
    target = Path(os.getenv("CARGO_TARGET_DIR", ROOT / ".target")).resolve()
    subprocess.run(["cargo", "build", "--release", "--locked", "--lib",
                    "--manifest-path", HERE / "net/Cargo.toml", "--target-dir", target], check=True)
    build_capture(target / "release")
    build_panel(target / "release")
    print(f"Live client ready in {VENV}. Transport and capture DLLs in {target / 'release'}")


@contextlib.contextmanager
def service(name, args, log):
    """Only the child we start belongs to this job. Closing the console also releases its GPU."""
    import msvcrt
    import win32con
    import win32event
    import win32job
    import win32process

    job = win32job.CreateJobObject(None, "")
    kind = win32job.JobObjectExtendedLimitInformation
    info = win32job.QueryInformationJobObject(job, kind)
    info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job, kind, info)
    print(f"Starting {name}. Log at {log}", flush=True)
    # A Windows venv interpreter starts a second process. Assign the job before
    # the first instruction so even that child cannot outlive this session.
    with log.open("wb") as output, open(os.devnull, "rb") as empty:
        si = win32process.STARTUPINFO()
        si.dwFlags = win32con.STARTF_USESTDHANDLES
        si.hStdOutput = si.hStdError = msvcrt.get_osfhandle(output.fileno())
        si.hStdInput = msvcrt.get_osfhandle(empty.fileno())
        os.set_handle_inheritable(si.hStdOutput, True)
        os.set_handle_inheritable(si.hStdInput, True)
        flags = subprocess.CREATE_NO_WINDOW | win32con.CREATE_SUSPENDED
        proc, thread, _, _ = win32process.CreateProcess(
            str(args[0]), subprocess.list2cmdline(args), None, None, True, flags, None, str(ROOT), si)
    try:
        try:
            win32job.AssignProcessToJobObject(job, proc)
            win32process.ResumeThread(thread)
        except BaseException:
            win32process.TerminateProcess(proc, 1)
            raise
        finally:
            thread.Close()

        def check():
            if win32event.WaitForSingleObject(proc, 0) == win32event.WAIT_OBJECT_0:
                raise RuntimeError(f"{name} exited with code {win32process.GetExitCodeProcess(proc)}. See {log}")
        yield check
    finally:
        job.Close()
        win32event.WaitForSingleObject(proc, win32event.INFINITE)
        proc.Close()


def until_ready(check, ready, name, timeout=240, closing=None):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if closing is not None and closing.is_set():
            raise InterruptedError()
        check()
        if ready():
            return
        time.sleep(.2)
    raise TimeoutError(f"{name} failed to become ready in {timeout} seconds")


def check_ports(command):
    """Report a conflicting local server before loading another model into VRAM."""
    ports = set()
    for name, default in (("NINFER_PORT", 8000), ("LIVE_PORT", 9000)):
        if (command == "serve" and name == "NINFER_PORT") or (
                command in ("app", "test", "benchmark") and name == "LIVE_PORT"):
            continue
        port = int(os.getenv(name, default))
        if not 0 < port <= 65535:
            raise ValueError(f"Set {name} to a port between 1 and 65535.")
        if port in ports:
            raise ValueError("NINFER_PORT and LIVE_PORT must be different.")
        ports.add(port)
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as error:
                raise RuntimeError(f"Local port {port} is unavailable. Close the other instance or change {name}.") from error


def vision_residency():
    """Leave room for Windows and D3D when the desktop is already busy."""
    if mode := os.getenv("NINFER_VISION_RESIDENCY"):
        if mode not in ("resident", "overlay"):
            raise ValueError("NINFER_VISION_RESIDENCY must be resident or overlay")
        return mode
    # Sharing the grouped expert workspace saved 74 MiB on a 3090 during
    # paired inference. Keep the previous desktop headroom on other paths.
    shared = (os.getenv("NINFER_FLASHCUA_COMPACT", "1") == "1" and
              os.getenv("NINFER_FLASHCUA_AMPERE") != "0")
    minimum = 22208 if shared else 22272
    try:
        gpu = (os.getenv("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
        free = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "--id=" + gpu],
            stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW, timeout=3)
        return "resident" if int(free) >= minimum else "overlay"
    except (OSError, ValueError, subprocess.SubprocessError):
        return "overlay"


@contextlib.contextmanager
def inference(run, closing=None):
    weights, table = compiler.WORK / compiler.MODEL, compiler.WORK / compiler.TABLE
    for path, command in ((compiler.EXE, "build"), (weights, "model"), (table, "model")):
        if not path.is_file():
            sys.exit(f"Missing {path}. Run python live/windows.py {command}")
    port = int(os.getenv("NINFER_PORT", "8000"))
    url = f"http://127.0.0.1:{port}"
    model = "qwen4-35b-a3b"
    secret = secrets.token_hex(24)
    os.environ.update(NINFER_URL=url, NINFER_MODEL=model, NINFER_API_KEY=secret)
    os.environ.setdefault("NINFER_FLASHCUA_COMPACT", "1")
    vision = vision_residency()
    ahead = vision == "resident" and os.environ["NINFER_FLASHCUA_COMPACT"] == "1"
    os.environ["NINFER_FLASHCUA_PREENCODE"] = "1" if ahead else "0"
    args = [compiler.EXE, weights, "--ngram-table", table, "--ngram-residency", "ram",
            "--model-id", model, "--host", "127.0.0.1", "--port", str(port), "--api-key", secret,
            "--max-context", "32768", "--kv-dtype", os.getenv("NINFER_KV_DTYPE", "bf16"),
            "--prefill-chunk", "1024",
            "--embedding-residency", "host", "--host-cache-mib", "2048",
            "--vision", "--vision-residency", vision,
            "--vision-max-merged", "2048", "--spec", "mtp",
            "--draft-tokens", os.getenv("NINFER_DRAFT_TOKENS", "5"),
            "--draft-min-p", os.getenv("NINFER_DRAFT_MIN_P", "0.75"),
            "--structured-output", "--log-colours", "off", "--log-stats-panel", "off"]
    if os.getenv("LIVE_PROFILE") == "1":
        args += ["--request-log-jsonl", run / "timings.jsonl"]

    def ready():
        req = urllib.request.Request(url + "/v1/models", headers={"Authorization": "Bearer " + secret})
        try:
            with urllib.request.urlopen(req, timeout=2) as response:
                return any(item["id"] == model for item in json.load(response)["data"])
        except urllib.error.HTTPError as e:
            if e.code == 503:
                return False
            raise
        except OSError:
            return False

    with service("NInfer", args, run / "ninfer.log") as check:
        until_ready(check, ready, "NInfer", closing=closing)
        print(f"NInfer loaded {model} at {url}", flush=True)
        yield check


def live_key():
    path = Path(os.environ["LIVE_RUN"]) / "key"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("x", encoding="ascii") as file:
            file.write(secrets.token_hex(24))
    key = path.read_text(encoding="ascii").strip()
    if not key:
        raise RuntimeError(f"empty Live key in {path}")
    return key


def settings(run, *, local=False):
    from backends import ninfer
    options = {"dump": False, "sizes": [[1280, 736]], **json.loads(os.getenv("LIVE_OPTIONS", "{}"))}
    if local:
        # A user-specified history limit takes effect immediately.
        options.setdefault("batch_trim", "full" not in options)
        # Capture waits for the presentation caused by the input itself.
        options.setdefault("settle_ms", 0)
        # The local panel does not capture idle frames. The frame and the
        # command arrive together, so an idle prefill would race the command.
        options.setdefault("prime", False)
    options = {**ninfer.windows_history(*options["sizes"][0]), **options}
    (run / "options.json").write_text(json.dumps(options), encoding="utf-8")
    return options


@contextlib.contextmanager
def serve(run, closing=None):
    import cli
    host = "127.0.0.1"
    port = int(os.getenv("LIVE_PORT", "9000"))
    settings(run)
    (run / "go").touch()
    os.environ.update(LIVE_ENGINE="ninfer", LIVENET=cli.library(), LIVE_PORT=str(port), LIVE_BIND=host)
    if not os.getenv("LIVE_KEY"):
        os.environ["LIVE_KEY"] = live_key()
    cmd = [sys.executable, "--live-server", run] if FROZEN else [PYTHON, "-B", "-u", HERE / "server.py", run]
    with service("Live", cmd, run / "live.log") as check:
        until_ready(check, (run / "ready").exists, "Live", closing=closing)
        path = run.parent / "endpoint"
        endpoint = f"{host}:{port}"
        previous = path.read_bytes() if path.exists() else None
        path.write_text(endpoint, encoding="utf-8")
        print(f"Live ready at {endpoint}. Press Ctrl+C to stop.", flush=True)
        try:
            yield check
        finally:
            if path.exists() and path.read_bytes() == endpoint.encode():
                if previous is None:
                    path.unlink()
                else:
                    path.write_bytes(previous)


def local_panel(run, args):
    import cli
    import panel
    import windows_local

    def launch(pending, closing, hwnd):
        try:
            check_ports("app")
            with inference(run, closing) as gpu:
                pending.put(("loading", "Warming up Live…"))
                with windows_local.start(run, settings(run, local=True), cli.WINDOWS_MACHINE, hwnd) as live:
                    pending.put(("ready", live))
                    while not closing.wait(.3):
                        gpu()
        except (Exception, SystemExit) as error:
            if not closing.is_set():
                pending.put(("failure", str(error)))
    return panel.main(args, launch=launch)


def session(command, args):
    directory = Path(os.getenv("LIVE_RUN", HERE / ".run")).resolve()
    os.environ["LIVE_RUN"] = str(directory)
    run = directory / f"windows-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    run.mkdir(parents=True)
    if command == "app":
        return local_panel(run, args)
    check_ports(command)
    with contextlib.ExitStack() as stack:
        checks = []
        if command != "serve":
            checks.append(stack.enter_context(inference(run)))
        if command == "benchmark":
            subprocess.run([PYTHON, "-B", "-u", TOOLS / "check_ninfer_windows.py"], check=True)
            return subprocess.call([PYTHON, "-B", "-u", TOOLS / "check_ninfer.py", *args])
        if command == "test":
            settings(run, local=True)
            return subprocess.call([PYTHON, "-B", "-u", TOOLS / "check_windows.py", "--local", run, *args])
        checks.append(stack.enter_context(serve(run)))
        while True:
            for check in checks:
                check()
            time.sleep(.5)


def main():
    if FROZEN:
        if sys.argv[1:2] == ["--live-server"]:
            import asyncio
            import server
            from backends import ninfer
            run = Path(sys.argv[2])
            with (run / "live.log").open("a", encoding="utf-8", buffering=1) as log:
                sys.stdout = sys.stderr = log
                try:
                    return asyncio.run(server.main(run, [], backend=ninfer))
                except BaseException:
                    import traceback
                    traceback.print_exc()
                    return 1
        if any(a == "--relay" or a.startswith("--relay=") for a in sys.argv[1:]):
            import panel
            return panel.main(sys.argv[1:])
        return session("app", sys.argv[1:])
    command, *args = sys.argv[1:] or ["app"]
    if command in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if sys.platform != "win32" or sys.maxsize < 2**32 or sys.version_info < (3, 12):
        sys.exit("Use 64-bit Python 3.12 on Windows")
    if command == "setup":
        return setup()
    if command in ("build", "model"):
        return subprocess.call([sys.executable, "-B", TOOLS / "build_ninfer_windows.py", command, *args])
    if not PYTHON.exists():
        sys.exit("Run python live/windows.py setup first")
    if command == "package":
        packager = "pyinstaller==6.22.3"
        if shutil.which("uv"):
            subprocess.run(["uv", "pip", "install", "-p", PYTHON, packager], check=True)
        else:
            subprocess.run([PYTHON, "-m", "pip", "install", packager], check=True)
        return subprocess.call([PYTHON, "-B", "-X", "utf8", TOOLS / "package_windows.py", *args])
    if not Path(sys.executable).samefile(PYTHON) or not sys.flags.utf8_mode:
        # Use the project interpreter even from an unactivated PowerShell.
        child = subprocess.Popen([PYTHON, "-X", "utf8", "-B", "-u", __file__, command, *args])
        try:
            return child.wait()
        except KeyboardInterrupt:
            return child.wait()
    os.environ["PYTHONUTF8"] = "1"
    if command in ("run", "batch", "look", "act"):
        import cli
        return cli.main()
    if command in ("test", "benchmark") and any(arg in ("-h", "--help") for arg in args):
        script = "check_windows.py" if command == "test" else "check_ninfer.py"
        if command == "test":
            print("Use --gpu to run the local Live client with NInfer for this test.")
        return subprocess.call([PYTHON, "-B", TOOLS / script, "--help"])
    if command == "test":
        if "--gpu" in args:
            if any(s == "--relay" or s.startswith("--relay=") for s in args):
                sys.exit("Choose --gpu for local servers or --relay host:port for an existing server")
            args.remove("--gpu")
            return session(command, args)
        return subprocess.call([PYTHON, "-B", TOOLS / "check_windows.py", *args])
    if command == "panel" or (command == "app" and any(a == "--relay" or a.startswith("--relay=") for a in args)):
        import panel
        return panel.main(args)
    if command in ("app", "local", "serve", "benchmark"):
        return session(command, args)
    sys.exit(__doc__)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
