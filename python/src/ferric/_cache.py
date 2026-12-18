# Copyright 2022 The Ferric AI Project Developers
"""The cache of compiled models."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import sysconfig
from pathlib import Path

from filelock import FileLock


def cache_dir() -> Path:
    """Where compiled models are kept: ``$FERRIC_CACHE_DIR``, or the user
    cache directory of the platform."""
    configured = os.environ.get("FERRIC_CACHE_DIR")
    if configured:
        return Path(configured).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "ferric" / "cache"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "ferric"


def python_tag() -> str:
    """The interpreter an extension is built for: its version, ABI and
    platform. Extensions for different interpreters are not interchangeable."""
    abiflags = getattr(sys, "abiflags", "")
    platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    return f"{sys.implementation.cache_tag}{abiflags}-{platform}"


def target_dir() -> Path:
    """The Cargo target directory every model built for this interpreter
    shares, so that dependencies compile once."""
    return cache_dir() / "target" / python_tag()


def entry_key(parts: dict) -> str:
    """A short hash of everything a build depends on."""
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def entry_dir(key: str) -> Path:
    return cache_dir() / "models" / key


def entry_lock(key: str) -> FileLock:
    """Held while an entry is built, so concurrent processes build it once."""
    path = cache_dir() / "locks" / f"{key}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    return FileLock(str(path))


def clear_cache() -> list[Path]:
    """Deletes every compiled model and the shared build directory.

    Returns the files that could not be deleted, such as a model extension
    that a running Python process still has loaded on Windows.
    """
    root = cache_dir()
    if not root.exists():
        return []
    left: list[Path] = []

    def keep(_function, path, _exc):
        left.append(Path(path))

    if sys.version_info >= (3, 12):
        shutil.rmtree(root, onexc=keep)
    else:
        shutil.rmtree(root, onerror=keep)
    return left
