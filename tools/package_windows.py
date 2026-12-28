"""Bundle the Windows control panel, local Live server and Rust transport into FlashCUA.exe."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "live"
BUILD = ROOT / ".build"
sys.path.insert(0, str(LIVE))
import cli
import panel
import windows


def package():
    dll = Path(cli.library()).resolve()
    if not dll.is_file():
        sys.exit("Run python live/windows.py setup first")
    work = BUILD / "package"
    work.mkdir(parents=True, exist_ok=True)
    # The capture exports and the Python client must come from the same build.
    # An earlier setup can leave an incompatible DLL next to the Rust transport.
    windows.build_capture(work)
    capture = work / "livecapture.dll"
    icon = work / "FlashCUA.ico"
    panel.logo_image(256).save(icon, sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
    bar = windows.build_panel(work, icon)
    subprocess.run([
        sys.executable, "-m", "PyInstaller", "--onefile", "--windowed", "--noupx",
        "--name", "FlashCUA", "--distpath", BUILD, "--workpath", work, "--specpath", work,
        "--paths", LIVE, "--paths", ROOT / "ril", "--paths", ROOT / "tools", "--icon", icon,
        "--add-binary", f"{dll};.", "--add-binary", f"{capture};.", "--add-binary", f"{bar};.",
        "--add-data", f"{LIVE / 'prompt.txt'};.",
        "--hidden-import", "mss.windows", "--hidden-import", "win32timezone",
        LIVE / "windows.py",
    ], check=True, cwd=ROOT)
    print(f"Ready at {BUILD / 'FlashCUA.exe'}")


if __name__ == "__main__":
    package()
