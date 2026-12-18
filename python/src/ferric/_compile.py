# Copyright 2022 The Ferric AI Project Developers
"""Compiling models and proposers: the two-pass build and the cache."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType

from . import __version__
from ._cache import entry_dir, entry_key, entry_lock, python_tag
from ._cargo import CompileError, build
from ._codegen import ModelSource, Workspace, check_dependencies, model_name, proposer_type
from ._sources import crate_sources
from ._toolchain import rustc_version

_loaded: dict[str, ModuleType] = {}


def _offline_vendor() -> Path | None:
    """The vendored crates of ``ferric-ppl-offline``, when it is installed."""
    try:
        import ferric_offline  # type: ignore[import-not-found]
    except ImportError:
        return None
    vendor = Path(ferric_offline.__file__).resolve().parent / "vendor"
    return vendor if vendor.is_dir() else None


def _key(source: ModelSource) -> str:
    crates = crate_sources()
    return entry_key(
        {
            "code": source.code,
            "helpers": source.helpers,
            "dependencies": source.dependencies,
            "proposer": source.proposer,
            "proposer_dependencies": source.proposer_dependencies,
            "ferric-ppl": __version__,
            "crates": crates.fingerprint,
            "rustc": rustc_version(),
            "python": python_tag(),
            "offline": _offline_vendor() is not None,
        }
    )


def _has_path_dependency(source: ModelSource) -> bool:
    deps = list(source.dependencies.values()) + list((source.proposer_dependencies or {}).values())
    return any(isinstance(spec, dict) and "path" in spec for spec in deps)


def _extension_name(key: str) -> str:
    return f"_ferric_{key}{importlib.machinery.EXTENSION_SUFFIXES[0]}"


def _cdylib(filenames: list[str]) -> Path:
    for name in filenames:
        if name.endswith((".so", ".dylib", ".dll", ".pyd")):
            return Path(name)
    raise CompileError(f"cargo built no library: {filenames}")


def _describe(workspace: Workspace) -> dict:
    """Pass 1: builds the user's code as plain Rust and reads its fields."""
    artifacts = build(workspace.root, workspace.describe_crate, workspace.sources)
    executables = [
        a.executable for a in artifacts if a.executable and a.target == workspace.describe_crate
    ]
    if not executables:
        raise CompileError("cargo built no describe program")
    result = subprocess.run([executables[0]], capture_output=True, text=True)
    if result.returncode != 0:
        raise CompileError(f"describing the model failed:\n{result.stderr}")
    return json.loads(result.stdout)


def _check_supported(info: dict) -> None:
    """Every field must have a type the bindings can convert."""

    def opaque(ty: dict) -> str | None:
        if "opaque" in ty:
            return ty["opaque"]
        for key in ("option", "list", "array", "matrix"):
            if key in ty:
                return opaque(ty[key])
        return None

    unsupported = [
        f"`{field['name']}` ({field['role']}, type `{name}`)"
        for field in info["fields"]
        if (name := opaque(field["type"])) is not None
    ]
    if unsupported:
        raise TypeError(
            "these fields have types that cannot be passed to or from Python: "
            + ", ".join(unsupported)
            + ". Constants, observations and queries must be numbers, booleans, "
            "strings, Option, Vec, arrays or nalgebra matrices of those; query "
            "a deterministic variable of such a type instead."
        )


def _build(source: ModelSource, key: str) -> tuple[Path, dict]:
    """Runs both passes for a cache entry, or reuses a finished one."""
    root = entry_dir(key)
    extension = root / _extension_name(key)
    schema = root / "schema.json"
    with entry_lock(key):
        rebuild = _has_path_dependency(source)
        if extension.is_file() and schema.is_file() and not rebuild:
            return extension, json.loads(schema.read_text())
        crates = crate_sources()
        root.mkdir(parents=True, exist_ok=True)
        workspace = Workspace(root, key, source, crates)
        workspace.write_pass1(_offline_vendor())
        info = _describe(workspace)
        _check_supported(info)
        workspace.write_pass2(info)
        artifacts = build(root, workspace.module, workspace.sources)
        library = _cdylib(
            [f for a in artifacts if a.target == workspace.module for f in a.filenames]
        )
        if not extension.is_file() or rebuild:
            # Written under another name and renamed, so no process ever
            # loads a partly written file.
            fd, temporary = tempfile.mkstemp(dir=root, suffix=".tmp")
            os.close(fd)
            Path(temporary).write_bytes(library.read_bytes())
            os.replace(temporary, extension)
        schema.write_text(json.dumps(info, indent=2))
        return extension, info


def _load(key: str, extension: Path) -> ModuleType:
    if key in _loaded:
        return _loaded[key]
    name = f"_ferric_{key}"
    spec = importlib.util.spec_from_file_location(name, extension)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {extension}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    _loaded[key] = module
    return module


def _check_offline(source: ModelSource) -> None:
    """With ferric-ppl-offline, crates.io is replaced by its vendored crates,
    so a crate from crates.io that it lacks cannot be found."""
    vendor = _offline_vendor()
    if vendor is None:
        return
    available = {p.name for p in vendor.iterdir() if p.is_dir()}
    missing = [
        name
        for name, spec in source.all_dependencies().items()
        if not (isinstance(spec, dict) and ("path" in spec or "git" in spec))
        and name not in available
        and not any(a.startswith(name + "-") for a in available)
    ]
    if missing:
        raise CompileError(
            "ferric-ppl-offline is installed, so crates come from its vendored copies, "
            "which do not include " + ", ".join(f"`{n}`" for n in missing) + ". "
            "To use other crates offline, uninstall ferric-ppl-offline and run "
            "ferric.prefetch(dependencies=...) while online."
        )


def compile_source(source: ModelSource) -> tuple[ModuleType, dict, str]:
    """Builds (or finds in the cache) the extension module for `source`."""
    _check_offline(source)
    key = _key(source)
    extension, info = _build(source, key)
    return _load(key, extension), info, key


def _check_code(argument: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"`{argument}` must be a string of Rust code, not {type(value).__name__}")
    return value


def compile_model(code: str, helpers: str | None = None, dependencies: dict | None = None) -> type:
    """Compiles a ferric model and returns a class for it.

    Parameters
    ----------
    code:
        The body of a ``make_model! { ... }`` invocation, exactly as in Rust,
        starting with ``name <model name>;``.
    helpers:
        Rust code placed before the ``make_model!`` invocation, at the root of
        the model's crate: functions, types and constants the model uses. The
        model reaches them with ``use super::name;``.
    dependencies:
        Extra crates, in the format of a ``Cargo.toml`` ``[dependencies]``
        table: crate names mapping to a version string or a dict of Cargo
        keys. ``ferric``'s own dependencies (``rand``, ``rand_distr``,
        ``nalgebra``, ``libm``, ...) are always available.

    The first build on a machine compiles ferric's dependencies and takes on
    the order of a minute; later models compile in seconds, and a model
    compiled before is loaded from the cache at once.
    """
    from ._model import make_model_class

    _check_code("code", code)
    helpers = "" if helpers is None else _check_code("helpers", helpers)
    deps = check_dependencies(dependencies)
    try:
        model_name(code)
    except ValueError as err:
        raise CompileError(str(err)) from None
    source = ModelSource(code=code, helpers=helpers, dependencies=deps)
    module, info, key = compile_source(source)
    return make_model_class(module, info, key, source)


def compile_proposer(model: type, code: str, dependencies: dict | None = None):
    """Compiles an importance-sampling proposer for a compiled model.

    Parameters
    ----------
    model:
        A class returned by :func:`compile_model`.
    code:
        Rust code defining a type and ``impl Proposer<SampleRng> for`` it. The
        model's generated types (``Proposer``, ``Proposal``, ``ObservedData``,
        ...), its helpers and ``SampleRng`` are already imported.
    dependencies:
        Extra crates for the proposer, in the same format as for
        :func:`compile_model`.

    Returns a :class:`ferric.Proposer` to pass to ``importance_sample``.
    """
    from ._model import ModelBase, Proposer

    if not (isinstance(model, type) and issubclass(model, ModelBase) and model is not ModelBase):
        raise TypeError("`model` must be a class returned by ferric.compile_model")
    _check_code("code", code)
    deps = check_dependencies(dependencies)
    try:
        ptype = proposer_type(code)
    except ValueError as err:
        raise CompileError(str(err)) from None
    base: ModelSource = model._ferric_source
    source = ModelSource(
        code=base.code,
        helpers=base.helpers,
        dependencies=base.dependencies,
        proposer=code,
        proposer_dependencies=deps,
    )
    source.all_dependencies()  # raises for conflicting specifications
    module, _info, key = compile_source(source)
    return Proposer(model, module, key, ptype)
