# Copyright 2022 The Ferric AI Project Developers
"""Running cargo, and reporting compile errors in terms of the user's code."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ._cache import target_dir
from ._toolchain import cargo


class CompileError(RuntimeError):
    """The model, its helpers or a proposer did not compile.

    The message is the compiler's, with file names and line numbers rewritten
    to name the argument and the line within it.
    """


@dataclass(frozen=True)
class Source:
    """Where a piece of user code sits in a generated file."""

    #: The generated file, relative to the workspace.
    file: str
    #: How the user knows it, such as ``"code"`` or ``"helpers"``.
    label: str
    #: Lines of generated text before the user's first line.
    offset: int
    #: Lines of user code; later lines are generated.
    lines: int


_LOCATION = re.compile(r"^(?P<indent>\s*)(?P<arrow>-->|:::)\s+(?P<path>.+?):(?P<line>\d+):(?P<col>\d+)\s*$")
_GUTTER = re.compile(r"^(?P<num>\d+)(?P<rest>\s+\|.*)$")


def _find_source(path: str, sources: list[Source]) -> Source | None:
    normalized = path.replace("\\", "/")
    for source in sources:
        if normalized == source.file or normalized.endswith("/" + source.file):
            return source
    return None


def rewrite_diagnostic(text: str, sources: list[Source]) -> str:
    """Rewrites ``--> model/src/lib.rs:7:3`` as ``--> code, line 4, column 3``
    and renumbers the source lines shown under it."""
    out = []
    current: Source | None = None
    gutter_width = 0
    for line in text.splitlines():
        match = _LOCATION.match(line)
        if match:
            current = _find_source(match["path"], sources)
            if current is not None:
                user_line = int(match["line"]) - current.offset
                where = (
                    f"{current.label}, line {user_line}"
                    if 1 <= user_line <= current.lines
                    else f"code generated for {current.label}"
                )
                out.append(f"{match['indent']}{match['arrow']} {where}, column {match['col']}")
                gutter_width = len(match["indent"])
                continue
            out.append(line)
            continue
        if current is not None:
            stripped = line.lstrip()
            gutter = _GUTTER.match(stripped)
            if gutter and len(line) - len(stripped) <= gutter_width + 1:
                number = int(gutter["num"]) - current.offset
                if 1 <= number <= current.lines:
                    pad = len(line) - len(stripped)
                    width = len(gutter["num"])
                    out.append(" " * pad + f"{number:>{width}}" + gutter["rest"])
                    continue
        out.append(line)
    return "\n".join(out)


@dataclass(frozen=True)
class Artifact:
    package: str
    target: str
    filenames: list[str]
    executable: str | None


def build(workspace: Path, package: str, sources: list[Source]) -> list[Artifact]:
    """Builds ``package`` of ``workspace`` in release mode.

    Raises :class:`CompileError` with the compiler's errors if it fails.
    """
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir())
    env["PYO3_PYTHON"] = sys.executable
    env.setdefault("CARGO_TERM_COLOR", "never")
    result = subprocess.run(
        [cargo(), "build", "--release", "--message-format=json", "-p", package],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
    )
    messages = []
    for line in result.stdout.splitlines():
        try:
            messages.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if result.returncode != 0:
        errors = []
        for message in messages:
            if message.get("reason") != "compiler-message":
                continue
            diagnostic = message["message"]
            if diagnostic.get("level") not in ("error", "error: internal compiler error"):
                continue
            rendered = diagnostic.get("rendered") or diagnostic.get("message", "")
            if rendered.startswith("error: aborting due to"):
                continue
            errors.append(rewrite_diagnostic(rendered.rstrip(), sources))
        if errors:
            raise CompileError("\n\n".join(errors))
        raise CompileError(result.stderr.strip() or f"cargo failed with status {result.returncode}")
    artifacts = []
    for message in messages:
        if message.get("reason") == "compiler-artifact":
            artifacts.append(
                Artifact(
                    package=message["package_id"],
                    target=message["target"]["name"],
                    filenames=message.get("filenames", []),
                    executable=message.get("executable"),
                )
            )
    return artifacts
