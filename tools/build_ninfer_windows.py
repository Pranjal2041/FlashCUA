"""Build the native FlashCUA NInfer server for SM 8.6. Only uses the Python standard library."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".build/ninfer"
OVERLAY = ROOT / "live/ninfer"
EXE = WORK / "build/apps/ninfer-serve.exe"
REVISION = "79d5ab5a2d7189aa5bfdc7a4ddcd543f7fa57ecd"
MODEL = "Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer"
TABLE = "Qwen4-35B-A3B-ngram-table-IQ4_NL-ninfer-v3.ninfer"
MODELS = {
    MODEL: ("Qwen4-35B-A3B-UD-IQ4_XS-NInfer-all", "38b9a3d03b29d1879b4d3c6142ab639eec748d36",
            "27d44f12ff04f6609391fed9882408aea60644f7623cf0198d451cba17420e48"),
    TABLE: ("Qwen4-35B-A3B-ngram-table-NInfer-all", "4e81eccacbc8ce049b043784fd1207049b78e394",
            "3e80ff27db61a06ada8e8357b68be81318159396b86e38254c9fa235d56c7c24"),
}
ARCHIVES = {
    "src": ("all.tar.gz", f"https://codeload.github.com/iamwavecut/ninfer-all/tar.gz/{REVISION}",
            "f8eeedb45cfbacf2b14bfb4cbefcd5dd548f11150e1e7d950d5363df0920a66e"),
    # Use a retained month-end build. Daily builds disappear after two weeks.
    "ffmpeg": ("ffmpeg-20261130.zip", "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/"
               "autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-shared-8.1.zip",
               "ee25bbe9f737686b2184ff119cada3f3db3371e73d9a5839c63feaee84537d4e"),
    "zlib": ("zlib.tar.gz", "https://codeload.github.com/madler/zlib/tar.gz/refs/tags/v1.3.2",
             "b99a0b86c0ba9360ec7e78c4f1e43b1cbdf1e6936c8fa0f6835c0cd694a495a1"),
    "zstd": ("zstd.tar.gz", "https://codeload.github.com/facebook/zstd/tar.gz/refs/tags/v1.5.7",
             "37d7284556b20954e56e1ca85b80226768902e2edabd3b649e9e72c0c9012ee3"),
}


def run(*cmd, cwd=WORK):
    subprocess.run(cmd, cwd=cwd, check=True)


def fetch(name, url, expected):
    dest = WORK / name
    partial = dest.with_suffix(dest.suffix + ".part")
    if not dest.is_file():
        print(f"Fetching {name}", flush=True)
        run("curl.exe", "--fail", "--location", "--retry", "5", "--continue-at", "-",
            "--connect-timeout", "30", "--speed-limit", "1000", "--speed-time", "60",
            "--output", partial, url)
    path = dest if dest.is_file() else partial
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        sys.exit(f"SHA-256 mismatch for {path}. Expected {expected}, got {digest}")
    if path == partial:
        partial.rename(dest)
    print(f"Verified {name}", flush=True)
    return dest


def model():
    for name, (repo, rev, digest) in MODELS.items():
        fetch(name, f"https://huggingface.co/WaveCut/{repo}/resolve/{rev}/{name}", digest)


def unpack(name):
    archive = fetch(*ARCHIVES[name])
    directory = WORK / (archive.stem if name == "ffmpeg" else name)
    marker = directory / ".source-sha256"
    digest = ARCHIVES[name][-1]
    if marker.is_file() and marker.read_text().strip() == digest:
        return directory
    if directory.is_dir() and any(directory.iterdir()):
        sys.exit(f"Unrecognized build source directory {directory}. Preserve it and use a clean build folder.")
    directory.mkdir(exist_ok=True)
    run("tar.exe", "-xf", archive, "--strip-components", "1", "-C", directory)
    marker.write_text(digest)
    return directory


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


def toolchain():
    load_msvc()
    for tool in ("cl", "nvcc", "ninja", "cmake", "git"):
        if not shutil.which(tool):
            sys.exit(f"Missing {tool}. See live/README.md for Windows build prerequisites")


def apply_overlay(src):
    patch = OVERLAY / "windows.patch"
    cmd = ["git", "-c", "core.autocrlf=false", "apply", "--no-index",
           "--directory=" + src.relative_to(ROOT).as_posix()]
    previous = WORK / "applied.patch"
    if previous.is_file() and previous.read_bytes() != patch.read_bytes():
        # Only reverse the exact previously applied hunks in the generated source.
        run(*cmd, "--reverse", "--check", previous, cwd=ROOT)
        run(*cmd, "--reverse", previous, cwd=ROOT)
    if subprocess.run([*cmd, "--reverse", "--check", patch], cwd=ROOT, stderr=subprocess.DEVNULL).returncode:
        run(*cmd, "--check", patch, cwd=ROOT)
        run(*cmd, patch, cwd=ROOT)
    shutil.copyfile(patch, previous)
    stamp = hashlib.sha256(patch.read_bytes())
    for name, folder in (("serialized.h", "include/ninfer"), ("serialized_request.inc", "src/serve"),
                         ("serialized_vision.inc", "src/models/qwen3_5/frontend"),
                         ("screenshot_batch.inc", "src/models/qwen4_exp"),
                         ("screenshot.cu", "src/models/qwen3_5/execution"),
                         ("ampere.h", "src/ops/common"),
                         ("ampere_vision.inc", "src/ops/softmax_attention/dense/packed"),
                         ("ampere_sparse.inc", "src/ops/sparse_attention"),
                         ("ampere_moe.inc", "src/ops/linear/gguf"),
                         ("ampere_mix.inc", "src/ops/hyper_connection")):
        data = (OVERLAY / name).read_bytes()
        target = src / folder / name
        if not target.exists() or target.read_bytes() != data:
            target.write_bytes(data)
        stamp.update(data)
    os.environ["NINFER_BUILD_ID"] = f"{REVISION[:12]}-flashcua-{stamp.hexdigest()[:12]}"


def build(jobs):
    toolchain()
    src = unpack("src")
    apply_overlay(src)
    cmake = ["cmake", "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-Wno-deprecated"]
    tree = os.getenv("NINFER_VCPKG_TREE")
    if tree:
        # A complete prebuilt x64-windows triplet can supply FFmpeg, zlib and zstd.
        dependencies = [f"-DNINFER_VCPKG_TREE={Path(tree).resolve()}"]
    else:
        ffmpeg = unpack("ffmpeg")
        deps = WORK / "deps"
        for name, subdir, flags in (
                ("zlib", ".", ["-DZLIB_BUILD_SHARED=OFF", "-DZLIB_BUILD_TESTING=OFF"]),
                ("zstd", "build/cmake", ["-DZSTD_BUILD_SHARED=OFF", "-DZSTD_BUILD_PROGRAMS=OFF",
                                         "-DZSTD_BUILD_TESTS=OFF"])):
            source = unpack(name) / subdir
            out = WORK / f"{name}-out"
            run(*cmake, "-S", source, "-B", out, f"-DCMAKE_INSTALL_PREFIX={deps}", *flags)
            run("cmake", "--build", out, "--target", "install", "--parallel", str(jobs))
        dependencies = [f"-DNINFER_VCPKG_TREE={ffmpeg}", f"-DCMAKE_PREFIX_PATH={deps}",
                        f"-DZLIB_LIBRARY={deps / 'lib/zs.lib'}"]
    run("cmake", "-DNINFER_MEDIA_SOURCES_DIR=third_party/media-sources",
        "-DNINFER_MEDIA_SOURCES_ONLY=MBEDTLS", "-P", "cmake/FetchMediaSources.cmake", cwd=src)
    run(*cmake, "-S", src, "-B", "build", "-DCMAKE_CUDA_ARCHITECTURES=86", "-DNINFER_CUDA_PTX=OFF",
        "-DBUILD_TESTING=ON", *dependencies)
    run("cmake", "--build", "build", "--parallel", str(jobs), "--target", "ninfer-serve")
    run(EXE, "--version")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "model"])
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if sys.platform != "win32" or args.jobs <= 0:
        parser.error("requires Windows and a positive job count")
    WORK.mkdir(parents=True, exist_ok=True)
    if args.command == "model":
        model()
    else:
        build(args.jobs)


if __name__ == "__main__":
    main()
