"""Compile native/libmeend_dsp.dylib on macOS with clang++ -O3."""

from __future__ import annotations

import logging
import os
import platform
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

NATIVE_DIR = Path(__file__).resolve().parent
SRC_CPP = NATIVE_DIR / "meend_dsp.cpp"
SRC_HPP = NATIVE_DIR / "meend_dsp.hpp"
LIB_EXT = ".dylib" if platform.system() == "Darwin" else ".so"


def _resolve_lib_path() -> Path:
    if os.access(NATIVE_DIR, os.W_OK):
        return NATIVE_DIR / f"libmeend_dsp{LIB_EXT}"
    cache_dir = Path.home() / ".cache" / "meend"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"libmeend_dsp{LIB_EXT}"


LIB_PATH = _resolve_lib_path()


def needs_rebuild() -> bool:
    if not LIB_PATH.exists():
        return True
    lib_mtime = LIB_PATH.stat().st_mtime
    for src in (SRC_CPP, SRC_HPP):
        if src.exists() and src.stat().st_mtime > lib_mtime:
            return True
    return False


def build_native_dsp(force: bool = False) -> Path:
    """Build native C++17 DSP shared library if missing or outdated."""
    if not force and not needs_rebuild():
        return LIB_PATH

    cmd = [
        "clang++",
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-fno-exceptions",
        "-fno-rtti",
        "-Wall",
        "-Wextra",
    ]
    if platform.system() == "Darwin":
        cmd.extend(["-dynamiclib", "-install_name", "@loader_path/libmeend_dsp.dylib"])
        sdk_res = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True)
        sdk = sdk_res.stdout.strip()
        if sdk and Path(sdk).exists():
            cmd.extend(["-isysroot", sdk])
            cxx_inc = Path(sdk) / "usr" / "include" / "c++" / "v1"
            if cxx_inc.exists():
                cmd.extend(["-isystem", str(cxx_inc)])
    else:
        cmd.append("-shared")

    cmd.extend([str(SRC_CPP), "-o", str(LIB_PATH)])
    logger.info("Building native Meend DSP library: %s", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile native DSP:\n{res.stderr}\n{res.stdout}")
    return LIB_PATH


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    out = build_native_dsp(force=force_flag)
    print(f"Built: {out}")
