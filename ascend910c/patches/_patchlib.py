"""Shared, idempotent patch primitives for Ascend 910C vLLM/vLLM-Ascend patches."""
from __future__ import annotations

import py_compile
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class Edit:
    target: str
    replacement: str
    name: str = ""


@dataclass(frozen=True)
class FilePatch:
    rel_path: str
    marker: str
    edits: tuple[Edit, ...] = ()
    transform: Callable[[str], str] | None = None
    bak_suffix: str = ".fcua_orig"
    optional: bool = False
    reject_markers: tuple[str, ...] = ()
    expected_markers: int | None = None
    name: str = ""


@dataclass(frozen=True)
class CopyFile:
    src_rel: str
    dst_rel: str
    bak_suffix: str = ".fcua_orig"


PatchItem = FilePatch | CopyFile


def find_site_packages(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    for p in sys.path:
        cand = Path(p)
        if (cand / "vllm_ascend").is_dir() and (cand / "vllm").is_dir():
            return cand
    raise SystemExit("Could not locate site-packages containing both vllm and vllm_ascend; pass --site-packages.")


def backup_once(path: Path, bak_suffix: str) -> None:
    bak = path.with_suffix(path.suffix + bak_suffix)
    if not bak.is_file() and path.is_file():
        shutil.copy2(path, bak)


def _label(item: PatchItem) -> str:
    if isinstance(item, CopyFile):
        return item.dst_rel
    return f"{item.rel_path} [{item.name}]" if item.name else item.rel_path


def apply_item(sp: Path, base_dir: Path, item: PatchItem, mode: str) -> tuple[bool, str]:
    """Run one patch item in mode: 'apply', 'dry-run', 'check', or 'revert'."""
    lbl = _label(item)
    if isinstance(item, CopyFile):
        src = base_dir / item.src_rel
        dst = sp / item.dst_rel
        bak = dst.with_suffix(dst.suffix + item.bak_suffix)
        if mode == "check":
            ok = src.is_file() and dst.is_file() and dst.read_bytes() == src.read_bytes()
            return ok, f"{lbl}: {'PATCHED' if ok else 'UNPATCHED'}"
        if mode == "revert":
            if bak.is_file():
                shutil.copy2(bak, dst)
                bak.unlink()
                if dst.suffix == ".py":
                    py_compile.compile(str(dst), doraise=True)
                return True, f"{lbl}: reverted from backup"
            if dst.is_file():
                dst.unlink()
                return True, f"{lbl}: removed"
            return True, f"{lbl}: absent"
        if not src.is_file():
            return False, f"{lbl}: missing source {src}"
        if dst.is_file() and dst.read_bytes() == src.read_bytes():
            return True, f"{lbl}: already_patched"
        if mode == "dry-run":
            return True, f"{lbl}: dry-run OK (copy)"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file():
            backup_once(dst, item.bak_suffix)
        shutil.copy2(src, dst)
        if dst.suffix == ".py":
            py_compile.compile(str(dst), doraise=True)
        return True, f"{lbl}: copied"

    path = sp / item.rel_path
    bak = path.with_suffix(path.suffix + item.bak_suffix)

    if mode == "check":
        if not path.is_file():
            if item.optional:
                return True, f"{lbl}: skipped (optional, missing)"
            return False, f"{lbl}: MISSING"
        txt = path.read_text(encoding="utf-8")
        if item.expected_markers is not None:
            ok = txt.count(item.marker) >= item.expected_markers
        else:
            ok = item.marker in txt
        return ok, f"{lbl}: {'PATCHED' if ok else 'UNPATCHED'}"

    if mode == "revert":
        if bak.is_file():
            shutil.copy2(bak, path)
            bak.unlink()
            if path.suffix == ".py":
                py_compile.compile(str(path), doraise=True)
            return True, f"{lbl}: reverted"
        return True, f"{lbl}: no backup"

    if not path.is_file():
        if item.optional:
            return True, f"{lbl}: skipped (optional, missing)"
        return False, f"{lbl}: MISSING"

    txt = path.read_text(encoding="utf-8")
    for rm in item.reject_markers:
        if rm in txt:
            return False, f"{lbl}: rejected stale marker {rm!r}; revert first"

    if item.expected_markers is not None:
        cnt = txt.count(item.marker)
        if cnt >= item.expected_markers:
            return True, f"{lbl}: already_patched"
    elif item.marker in txt:
        return True, f"{lbl}: already_patched"

    cur = txt
    if item.transform is not None:
        cur = item.transform(cur)
    else:
        for idx, edit in enumerate(item.edits):
            n = cur.count(edit.target)
            if n != 1:
                tag = edit.name or f"#{idx}"
                return False, f"{lbl}: edit {tag} expected 1 match, found {n}"
            cur = cur.replace(edit.target, edit.replacement, 1)

    if item.expected_markers is not None:
        if cur.count(item.marker) < item.expected_markers:
            return False, f"{lbl}: marker count {cur.count(item.marker)} < {item.expected_markers}"
    elif item.marker not in cur:
        return False, f"{lbl}: marker {item.marker!r} missing after apply"

    if mode == "dry-run":
        return True, f"{lbl}: dry-run OK"

    backup_once(path, item.bak_suffix)
    path.write_text(cur, encoding="utf-8")
    if path.suffix == ".py":
        py_compile.compile(str(path), doraise=True)
    return True, f"{lbl}: patched"
