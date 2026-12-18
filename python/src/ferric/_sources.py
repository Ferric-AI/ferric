# Copyright 2022 The Ferric AI Project Developers
"""Where the Rust crates that models build against come from.

An installed package carries the sources of ``ferric``, ``ferric-macros`` and
``ferric-pyo3`` in ``ferric/_vendor``, copied in when the wheel was built. A
source checkout has none; there the crates are found in the repository.
"""

from __future__ import annotations

import functools
import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class CrateSources:
    ferric: Path
    ferric_macros: Path
    ferric_pyo3: Path
    #: A lock file pinning third-party crates, when the wheel has one.
    lock: Path | None

    def manifest(self, crate: Path) -> dict:
        with open(crate / "Cargo.toml", "rb") as f:
            return tomllib.load(f)

    @functools.cached_property
    def ferric_dependencies(self) -> dict[str, object]:
        """The third-party crates ``ferric`` depends on, with their specs."""
        deps = dict(self.manifest(self.ferric).get("dependencies", {}))
        deps.pop("ferric-macros", None)
        return deps

    @functools.cached_property
    def pyo3_version(self) -> str:
        spec = self.manifest(self.ferric_pyo3)["dependencies"]["pyo3"]
        return spec if isinstance(spec, str) else spec["version"]

    @functools.cached_property
    def rust_version(self) -> str:
        return self.manifest(self.ferric)["package"]["rust-version"]

    @functools.cached_property
    def fingerprint(self) -> str:
        """A hash of the crates' sources, so a changed crate gets new builds."""
        digest = hashlib.sha256()
        for crate in (self.ferric, self.ferric_macros, self.ferric_pyo3):
            files = [crate / "Cargo.toml", *sorted((crate / "src").rglob("*"))]
            for path in files:
                if path.is_file():
                    digest.update(str(path.relative_to(crate)).encode())
                    digest.update(path.read_bytes())
        if self.lock is not None:
            digest.update(self.lock.read_bytes())
        return digest.hexdigest()


@functools.cache
def crate_sources() -> CrateSources:
    vendor = PACKAGE_DIR / "_vendor"
    if (vendor / "ferric" / "Cargo.toml").is_file():
        lock = vendor / "Cargo.lock"
        return CrateSources(
            ferric=vendor / "ferric",
            ferric_macros=vendor / "ferric-macros",
            ferric_pyo3=vendor / "ferric-pyo3",
            lock=lock if lock.is_file() else None,
        )
    # A source checkout: python/src/ferric is three levels below the root.
    root = PACKAGE_DIR.parents[2]
    if (root / "ferric" / "Cargo.toml").is_file() and (
        root / "python" / "ferric-pyo3" / "Cargo.toml"
    ).is_file():
        return CrateSources(
            ferric=root / "ferric",
            ferric_macros=root / "ferric-macros",
            ferric_pyo3=root / "python" / "ferric-pyo3",
            lock=None,
        )
    raise RuntimeError(
        "ferric-ppl cannot find the Rust sources it builds models with; "
        "reinstall the package"
    )
