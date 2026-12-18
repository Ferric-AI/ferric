# Copyright 2022 The Ferric AI Project Developers
"""Adds the Rust crates that models build against to the sdist and wheel.

In a repository checkout, the crates are staged from the checkout (see
tools/rust_stage.py). Building a wheel from an sdist finds them already in
src/ferric/_vendor.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

HERE = Path(__file__).resolve().parent


class RustSourcesHook(BuildHookInterface):
    PLUGIN_NAME = "rust-sources"

    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name not in ("wheel", "sdist"):
            return
        if version == "editable":
            # An editable install finds the crates in the checkout.
            return
        shipped = HERE / "src" / "ferric" / "_vendor"
        repo_crates = HERE.parent / "ferric" / "Cargo.toml"
        if repo_crates.is_file():
            sys.path.insert(0, str(HERE / "tools"))
            try:
                import rust_stage
            finally:
                sys.path.pop(0)
            self._stage = Path(tempfile.mkdtemp(prefix="ferric-vendor-"))
            staged = self._stage / "_vendor"
            rust_stage.vendor_crates(staged)
            source = staged
        elif (shipped / "ferric" / "Cargo.toml").is_file():
            source = shipped
        else:
            raise RuntimeError(
                "cannot find the ferric crates: build from the repository or from an sdist"
            )
        target = "src/ferric/_vendor" if self.target_name == "sdist" else "ferric/_vendor"
        build_data["force_include"][str(source)] = target

    def finalize(self, version: str, build_data: dict, artifact_path: str) -> None:
        stage = getattr(self, "_stage", None)
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
