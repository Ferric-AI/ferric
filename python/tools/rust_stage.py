# Copyright 2022 The Ferric AI Project Developers
"""Stages the Rust sources that ship with ferric-ppl and ferric-ppl-offline.

Used by the build hooks of both packages, and runnable by hand:

    python tools/rust_stage.py vendor-crates OUT    # ferric, ferric-macros, ferric-pyo3, Cargo.lock
    python tools/rust_stage.py vendor-deps OUT      # every third-party crate (cargo vendor)

Both need the repository checkout and `cargo`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

PYTHON_DIR = Path(__file__).resolve().parents[1]
REPO = PYTHON_DIR.parent

CRATES = {
    "ferric": REPO / "ferric",
    "ferric-macros": REPO / "ferric-macros",
    "ferric-pyo3": PYTHON_DIR / "ferric-pyo3",
}


def _copy_crate(src: Path, dest: Path) -> None:
    """Copies what building a crate needs: its manifest, sources and
    licenses. Tests, examples and benchmarks stay behind."""
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "Cargo.toml", dest / "Cargo.toml")
    shutil.copytree(src / "src", dest / "src", dirs_exist_ok=True)
    for license_file in ("LICENSE-MIT", "LICENSE-APACHE"):
        for candidate in (src / license_file, REPO / license_file):
            if candidate.is_file():
                shutil.copy2(candidate, dest / license_file)
                break


def _manifest(crate: Path) -> dict:
    with open(crate / "Cargo.toml", "rb") as f:
        return tomllib.load(f)


def _lock_workspace(crates: Path, root: Path) -> None:
    """A workspace with every dependency a compiled model has, without any
    code: enough to resolve, lock and vendor them."""
    ferric_deps = dict(_manifest(crates / "ferric").get("dependencies", {}))
    ferric_deps.pop("ferric-macros", None)
    pyo3 = _manifest(crates / "ferric-pyo3")["dependencies"]["pyo3"]
    pyo3_version = pyo3 if isinstance(pyo3, str) else pyo3["version"]

    def toml(value):
        if isinstance(value, str):
            return json.dumps(value)
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, list):
            return "[" + ", ".join(toml(v) for v in value) + "]"
        if isinstance(value, dict):
            return "{ " + ", ".join(f"{k} = {toml(v)}" for k, v in value.items()) + " }"
        return repr(value)

    (root / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["model", "bindings"]\nresolver = "3"\n'
    )
    for member in ("model", "bindings"):
        (root / member / "src").mkdir(parents=True)
        (root / member / "src" / "lib.rs").write_text("")
    deps = "".join(f"{k} = {toml(v)}\n" for k, v in ferric_deps.items())
    (root / "model" / "Cargo.toml").write_text(
        '[package]\nname = "model"\nversion = "0.0.0"\nedition = "2024"\n\n'
        f"[dependencies]\nferric = {{ path = {json.dumps(str(crates / 'ferric'))} }}\n{deps}"
    )
    (root / "bindings" / "Cargo.toml").write_text(
        '[package]\nname = "bindings"\nversion = "0.0.0"\nedition = "2024"\n\n'
        '[dependencies]\nmodel = { path = "../model" }\n'
        f"ferric-pyo3 = {{ path = {json.dumps(str(crates / 'ferric-pyo3'))} }}\n"
        f'pyo3 = {{ version = "{pyo3_version}", features = ["extension-module"] }}\n\n'
        f'[build-dependencies]\npyo3-build-config = "{pyo3_version}"\n'
    )


def _cargo(*args: str, cwd: Path) -> None:
    subprocess.run(["cargo", *args], cwd=cwd, check=True)


def vendor_crates(out: Path) -> None:
    """Copies the three crates into `out` as siblings, pointing ferric-pyo3
    at its sibling ferric, and writes a Cargo.lock that pins every
    third-party crate."""
    if out.exists():
        shutil.rmtree(out)
    for name, src in CRATES.items():
        _copy_crate(src, out / name)
    manifest = out / "ferric-pyo3" / "Cargo.toml"
    text = manifest.read_text()
    if 'path = "../../ferric"' not in text:
        raise RuntimeError("ferric-pyo3/Cargo.toml no longer points at ../../ferric")
    manifest.write_text(text.replace('path = "../../ferric"', 'path = "../ferric"'))
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        _lock_workspace(out, workspace)
        _cargo("generate-lockfile", cwd=workspace)
        shutil.copy2(workspace / "Cargo.lock", out / "Cargo.lock")


def vendor_dependencies(out: Path) -> None:
    """Runs `cargo vendor` for every third-party crate a compiled model
    needs, at the versions in the lock file ferric-ppl ships."""
    if out.exists():
        shutil.rmtree(out)
    with tempfile.TemporaryDirectory() as tmp:
        crates = Path(tmp) / "crates"
        vendor_crates(crates)
        workspace = Path(tmp) / "workspace"
        workspace.mkdir()
        _lock_workspace(crates, workspace)
        shutil.copy2(crates / "Cargo.lock", workspace / "Cargo.lock")
        _cargo("vendor", "--locked", "--quiet", str(out), cwd=workspace)


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] not in ("vendor-crates", "vendor-deps"):
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[1]).resolve()
    if argv[0] == "vendor-crates":
        vendor_crates(out)
    else:
        vendor_dependencies(out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
