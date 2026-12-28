"""FlashCUA Live for Windows 11 x64. Run from the checkout with Python 3.12.

  python live/windows.py setup           install client dependencies and build transport and capture DLLs
  python live/windows.py package         build .build/FlashCUA.exe with its own Python runtime
  python live/windows.py panel --relay HOST:PORT      open the panel for an existing Live server
  python live/windows.py run "task"      use the CLI (also look, act, batch)
  python live/windows.py test            guarded desktop test, scripted model
  python live/windows.py test --relay 127.0.0.1:9000    guarded test through a running Live server
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VENV = ROOT / ".venv"
PYTHON = VENV / "Scripts/python.exe"
TOOLS = ROOT / "tools"

FROZEN = getattr(sys, "frozen", False)
if FROZEN:
    ROOT = Path(sys.executable).parent
    os.environ["LIVENET_LIB"] = str(HERE / "livenet.dll")
    os.environ.setdefault("LIVE_RUN", str(ROOT / "runs"))


def load_msvc():
    # Import the build environment for this process alone, without changing the user's PATH.
    if not shutil.which("cl.exe"):
        vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        found = subprocess.check_output([vswhere, "-latest", "-version", "[17.0,18.0)", "-products", "*",
                                         "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                                         "-property", "installationPath"], text=True).strip()
        vcvars = Path(found) / "VC/Auxiliary/Build/vcvars64.bat"
        if not vcvars.is_file():
            sys.exit("Install Visual Studio 2022 C++ Build Tools 14.44 and a Windows SDK")
        data = subprocess.check_output(f'cmd.exe /d /s /c ""{vcvars}" -vcvars_ver=14.44 >nul && set"', text=True)
        for line in data.splitlines():
            key, sep, value = line.partition("=")
            if key and sep:
                os.environ[key] = value


def build_capture(directory):
    """Use the Windows SDK shader compiler. Client-only machines need no CUDA toolkit."""
    load_msvc()
    directory.mkdir(parents=True, exist_ok=True)
    if not shutil.which("fxc"):
        sys.exit("Install the Windows SDK with the Direct3D shader compiler (fxc.exe)")
    subprocess.run(["fxc", "/nologo", "/T", "cs_5_0", "/E", "main", "/O3",
                    "/Fh", "capture_shader.h", "/Vn", "capture_shader", HERE / "capture.hlsl"],
                   cwd=directory, check=True)
    subprocess.run(["cl", "/nologo", "/std:c++17", "/utf-8", "/W4", "/MT", "/EHsc", "/LD", "/O2",
                    "/I.", HERE / "capture.cpp", HERE / "escape.cpp",
                    "/Fe:livecapture.dll",
                    "dxgi.lib", "d3d11.lib", "user32.lib", "gdi32.lib", "magnification.lib"],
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


def main():
    if FROZEN:
        import panel
        return panel.main(sys.argv[1:])
    command, *args = sys.argv[1:] or ["app"]
    if command in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if sys.platform != "win32" or sys.maxsize < 2**32 or sys.version_info < (3, 12):
        sys.exit("Use 64-bit Python 3.12 on Windows")
    if command == "setup":
        return setup()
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
    if command == "test":
        return subprocess.call([PYTHON, "-B", TOOLS / "check_windows.py", *args])
    if command in ("app", "panel"):
        import panel
        return panel.main(args)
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
