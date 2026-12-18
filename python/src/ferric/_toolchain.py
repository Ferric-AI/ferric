# Copyright 2022 The Ferric AI Project Developers
"""Finding and checking the Rust toolchain."""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
from pathlib import Path

from ._sources import crate_sources

INSTALL_HINT = (
    "ferric compiles models with Rust. Install it from https://rustup.rs, "
    "then restart Python so that `cargo` is on the PATH."
)


class ToolchainError(RuntimeError):
    """``cargo`` is missing or too old to build ferric models."""


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


@functools.cache
def cargo() -> str:
    """The path of ``cargo``, after checking that it is new enough."""
    found = shutil.which("cargo")
    if found is None:
        home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
        candidate = home / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
        if candidate.is_file():
            found = str(candidate)
    if found is None:
        raise ToolchainError(f"`cargo` was not found. {INSTALL_HINT}")
    try:
        output = subprocess.run(
            [found, "--version"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as err:
        raise ToolchainError(f"`{found} --version` failed: {err}. {INSTALL_HINT}") from err
    match = re.search(r"cargo (\d+\.\d+\.\d+)", output)
    required = crate_sources().rust_version
    if match is None:
        raise ToolchainError(f"cannot read the version of `{found}`: {output.strip()!r}")
    if _version_tuple(match.group(1)) < _version_tuple(required):
        raise ToolchainError(
            f"ferric needs Rust {required} or later, but `{found}` is "
            f"{match.group(1)}. Run `rustup update stable`."
        )
    return found


@functools.cache
def rustc_version() -> str:
    """``rustc -vV`` of the compiler cargo uses, for cache keys."""
    rustc = os.environ.get("RUSTC")
    if rustc is None:
        beside = Path(cargo()).with_name("rustc.exe" if os.name == "nt" else "rustc")
        rustc = str(beside) if beside.is_file() else "rustc"
    try:
        return subprocess.run(
            [rustc, "-vV"], capture_output=True, text=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as err:
        raise ToolchainError(f"`{rustc} -vV` failed: {err}. {INSTALL_HINT}") from err
