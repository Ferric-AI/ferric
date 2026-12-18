# Copyright 2022 The Ferric AI Project Developers
"""Adds the output of `cargo vendor` to the sdist and wheel."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

HERE = Path(__file__).resolve().parent


class VendorHook(BuildHookInterface):
    PLUGIN_NAME = "cargo-vendor"

    def initialize(self, version: str, build_data: dict) -> None:
        if self.target_name not in ("wheel", "sdist"):
            return
        shipped = HERE / "src" / "ferric_offline" / "vendor"
        tools = HERE.parent / "tools"
        if (tools / "rust_stage.py").is_file():
            sys.path.insert(0, str(tools))
            try:
                import rust_stage
            finally:
                sys.path.pop(0)
            self._stage = Path(tempfile.mkdtemp(prefix="ferric-offline-"))
            source = self._stage / "vendor"
            rust_stage.vendor_dependencies(source)
        elif shipped.is_dir():
            source = shipped
        else:
            raise RuntimeError("build ferric-ppl-offline from the repository or from its sdist")
        target = (
            "src/ferric_offline/vendor" if self.target_name == "sdist" else "ferric_offline/vendor"
        )
        build_data["force_include"][str(source)] = target

    def finalize(self, version: str, build_data: dict, artifact_path: str) -> None:
        stage = getattr(self, "_stage", None)
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
