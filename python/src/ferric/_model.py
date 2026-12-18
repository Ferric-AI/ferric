# Copyright 2022 The Ferric AI Project Developers
"""Compiled models in Python: instances, sampling, and the DataFrames."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from ._codegen import ModelSource


@dataclass(frozen=True)
class Field:
    """One field of a model: a constant, an observed variable or a query."""

    name: str
    #: ``"constant"``, ``"observed"`` or ``"query"``.
    role: str
    #: The Rust type, as ``Model::info()`` describes it (see ``ferric::TypeDesc``).
    type: dict
    #: For an indexed variable, how long each index runs.
    index_bounds: tuple
    #: For a range type ``0..n``, the ``n``.
    range: dict | None

    @property
    def rust_type(self) -> str:
        return rust_type_name(self.type)


def rust_type_name(ty: dict) -> str:
    if "scalar" in ty:
        return ty["scalar"]
    if "option" in ty:
        return f"Option<{rust_type_name(ty['option'])}>"
    if "list" in ty:
        return f"Vec<{rust_type_name(ty['list'])}>"
    if "array" in ty:
        return f"[{rust_type_name(ty['array'])}; {ty['len']}]"
    if "matrix" in ty:
        rows = ty["rows"] if ty["rows"] is not None else "Dyn"
        cols = ty["cols"] if ty["cols"] is not None else "Dyn"
        return f"Matrix<{rust_type_name(ty['matrix'])}, {rows}, {cols}>"
    return ty.get("opaque", "?")


_FLOATS = {"f32", "f64"}
_INTEGERS = {"i8", "i16", "i32", "i64", "isize", "u8", "u16", "u32", "u64", "usize"}


def _is_continuous(ty: dict) -> bool:
    if "scalar" in ty:
        return ty["scalar"] in _FLOATS
    return any(_is_continuous(ty[k]) for k in ("option", "list", "array", "matrix") if k in ty)


# -- Python values into the values the bindings accept -------------------


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is np.ma.masked:
        return True
    if isinstance(value, (float, np.floating)) and math.isnan(value):
        return True
    return False


def _plain(value: Any) -> Any:
    """A numpy scalar as the Python scalar it holds."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _sequence(value: Any, what: str) -> list:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"expected a list for {what}, got a string")
    if isinstance(value, np.ma.MaskedArray):
        return value.tolist()  # masked entries become None
    if isinstance(value, (pd.Series, pd.Index)):
        return value.astype(object).where(value.notna(), None).tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        return list(value)
    except TypeError:
        raise TypeError(
            f"expected a list for {what}, got {type(value).__name__}"
        ) from None


def to_native(value: Any, ty: dict) -> Any:
    """Converts a Python value given for a field of type `ty` into plain
    Python values: ``None``, scalars and nested lists."""
    if "option" in ty:
        return None if _is_missing(value) else to_native(value, ty["option"])
    if "scalar" in ty:
        value = _plain(value)
        scalar = ty["scalar"]
        if scalar in _FLOATS and isinstance(value, int) and not isinstance(value, bool):
            return float(value)
        if scalar in _INTEGERS and isinstance(value, float) and value.is_integer():
            # A float array holding whole numbers, as numpy makes of an
            # integer array with NaN for the cells not observed.
            return int(value)
        return value
    if "list" in ty or "array" in ty:
        inner = ty.get("list") or ty.get("array")
        return [to_native(item, inner) for item in _sequence(value, rust_type_name(ty))]
    if "matrix" in ty:
        array = np.asarray(value)
        if ty["cols"] == 1 and array.ndim == 2 and array.shape[1] == 1:
            array = array[:, 0]
        return to_native_nested(array.tolist(), ty["matrix"])
    return value


def to_native_nested(value: Any, elem: dict) -> Any:
    if isinstance(value, list):
        return [to_native_nested(v, elem) for v in value]
    return to_native(value, elem)


# -- columns into a DataFrame -------------------------------------------

_DTYPES = {
    "bool": (np.bool_, "boolean"),
    "i64": (np.int64, "Int64"),
    "u64": (np.uint64, "UInt64"),
    "f64": (np.float64, "Float64"),
}


def _column(kind: str, data: Any, missing: bytes | None, rows: int) -> Any:
    if kind == "str":
        return np.array(data, dtype=object)
    numpy_dtype, nullable = _DTYPES[kind]
    values = np.frombuffer(data, dtype=numpy_dtype, count=rows).copy()
    if missing is None:
        return values
    mask = np.frombuffer(missing, dtype=np.bool_, count=rows).copy()
    return _masked(values, mask, nullable)


def _masked(values: np.ndarray, mask: np.ndarray, nullable: str) -> Any:
    if nullable == "boolean":
        return pd.arrays.BooleanArray(values, mask)
    if nullable == "Float64":
        return pd.arrays.FloatingArray(values, mask)
    return pd.arrays.IntegerArray(values, mask)


def column_name(field: str, path: tuple) -> str:
    if not path:
        return field
    return f"{field}[{','.join(str(i) for i in path)}]"


def _size(size: dict, constants: dict) -> int | None:
    if "literal" in size:
        return int(size["literal"])
    value = constants.get(size["constant"])
    return int(value) if value is not None else None


def _peel_indices(ty: dict, levels: int) -> dict | None:
    """The cell type of a field with `levels` index dimensions, or ``None``
    when it is not a scalar (or an optional scalar)."""
    if "option" in ty and levels > 0:
        ty = ty["option"]
    for _ in range(levels):
        if "list" not in ty:
            return None
        ty = ty["list"]
    if "option" in ty:
        ty = ty["option"]
    return ty if "scalar" in ty else None


def expected_paths(field: Field, constants: dict) -> list[tuple] | None:
    """Every index path a field of this instance can have, when the bounds
    are known and each cell is a scalar; otherwise ``None``."""
    bounds = field.index_bounds
    if not bounds or _peel_indices(field.type, len(bounds)) is None:
        return None
    sizes = []
    for bound in bounds:
        size = bound.get("exactly") or bound.get("at_most")
        if size is None:
            return None
        n = _size(size, constants)
        if n is None:
            return None
        sizes.append(n)
    return [tuple(int(i) for i in p) for p in np.ndindex(*sizes)] if all(sizes) else []


def _empty_column(kind: str, rows: int) -> Any:
    if kind == "str":
        return np.array([None] * rows, dtype=object)
    return pd.array([None] * rows, dtype=_DTYPES[kind][1])


def _scalar_kind(ty: dict) -> str:
    scalar = ty["scalar"]
    if scalar == "bool":
        return "bool"
    if scalar in _FLOATS:
        return "f64"
    if scalar == "String":
        return "str"
    return "u64" if scalar.startswith("u") else "i64"


def build_frame(
    result: dict, queries: list[Field], constants: dict, attrs: dict
) -> pd.DataFrame:
    """The DataFrame for the columns a sampler returned."""
    rows = result["num_samples"]
    by_field: dict[str, dict[tuple, Any]] = {f.name: {} for f in queries}
    for field, path, kind, data, missing in result["columns"]:
        by_field[field][tuple(path)] = _column(kind, data, missing, rows)
    columns: dict[str, Any] = {}
    for field in queries:
        found = by_field[field.name]
        paths = expected_paths(field, constants)
        if paths is not None:
            kind = _scalar_kind(_peel_indices(field.type, len(field.index_bounds)))
            for path in paths:
                if path not in found:
                    found[path] = _empty_column(kind, rows)
            ordered = sorted(found)
        else:
            ordered = sorted(found)
        for path in ordered:
            columns[column_name(field.name, path)] = found[path]
    if result.get("log_weight") is not None:
        columns["log_weight"] = np.frombuffer(result["log_weight"], dtype=np.float64, count=rows).copy()
    frame = pd.DataFrame(columns, index=pd.RangeIndex(rows))
    frame.attrs["ferric"] = attrs
    return frame


# -- the model classes ---------------------------------------------------


class Proposer:
    """An importance-sampling proposer compiled for one model class, from
    :func:`ferric.compile_proposer`."""

    def __init__(self, model: type, module: ModuleType, key: str, type_name: str):
        self.model = model
        self._module = module
        self._key = key
        self.type_name = type_name

    def __repr__(self) -> str:
        return f"<ferric.Proposer {self.type_name} for {self.model.__name__}>"


class ModelBase:
    """Base class of the classes :func:`ferric.compile_model` returns.

    Create an instance with the model's constants and observed values as
    keyword arguments, then draw samples from it. Each sampling method returns
    a :class:`pandas.DataFrame` with one row per sample.
    """

    _ferric_module: ModuleType
    _ferric_info: dict
    _ferric_key: str
    _ferric_source: ModelSource
    #: The model's fields: constants, observed variables and queries.
    fields: tuple[Field, ...]

    def __init__(self, **data: Any):
        cls = type(self)
        inputs = cls._inputs()
        names = {f.name for f in inputs}
        unknown = sorted(set(data) - names)
        if unknown:
            raise TypeError(
                f"{cls.__name__} has no constant or observed variable "
                + ", ".join(f"`{n}`" for n in unknown)
            )
        missing = [f.name for f in inputs if f.name not in data]
        if missing:
            raise TypeError(
                f"{cls.__name__} needs a value for "
                + ", ".join(f"`{n}`" for n in missing)
            )
        native = {}
        for field in inputs:
            try:
                native[field.name] = to_native(data[field.name], field.type)
            except (TypeError, ValueError) as err:
                raise type(err)(f"`{field.name}`: {err}") from None
        self._data = native
        self._native = cls._ferric_module.Model(**native)
        self._with_proposer: dict[str, Any] = {}

    @classmethod
    def _inputs(cls) -> list[Field]:
        return [f for f in cls.fields if f.role in ("constant", "observed")]

    @classmethod
    def _queries(cls) -> list[Field]:
        return [f for f in cls.fields if f.role == "query"]

    def _constants(self) -> dict:
        return {
            f.name: self._data[f.name]
            for f in type(self).fields
            if f.role == "constant"
        }

    def __repr__(self) -> str:
        values = ", ".join(f"{k}={_short(v)}" for k, v in self._data.items())
        return f"{type(self).__name__}({values})"

    def _frame(self, result: dict, method: str, seed: int | None, extra: dict | None = None) -> pd.DataFrame:
        cls = type(self)
        attrs = {
            "model": cls._ferric_info["name"],
            "method": method,
            "seed": seed,
            "fields": [
                {
                    "name": f.name,
                    "type": f.type,
                    "index_bounds": list(f.index_bounds),
                }
                for f in cls._queries()
            ],
        }
        if extra:
            attrs.update(extra)
        return build_frame(result, cls._queries(), self._constants(), attrs)

    @staticmethod
    def _check_args(num_samples: Any, parallelism: Any, seed: Any) -> None:
        if not isinstance(num_samples, (int, np.integer)) or isinstance(num_samples, bool) or num_samples < 0:
            raise ValueError("`num_samples` must be a non-negative integer")
        if parallelism is not None and (
            not isinstance(parallelism, (int, np.integer)) or isinstance(parallelism, bool) or parallelism < 0
        ):
            raise ValueError("`parallelism` must be None or a non-negative integer (0 for one thread per core)")
        if seed is not None and (
            not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or not 0 <= seed < 2**64
        ):
            raise ValueError("`seed` must be None or an integer in [0, 2**64)")

    def sample(self, num_samples: int, parallelism: int | None = None, seed: int | None = None) -> pd.DataFrame:
        """Draws exact posterior samples by rejection sampling
        (``Model::sample_iter``).

        Only for models whose observed variables are all discrete: a
        continuous observation is matched with probability zero, so this
        raises ``ValueError`` for such models; use :meth:`weighted_sample`.

        ``parallelism`` is the number of worker threads (``0`` for one per
        core); ``None`` samples on the calling thread. With a ``seed`` the
        same call returns the same samples, whatever the parallelism.
        """
        self._check_args(num_samples, parallelism, seed)
        continuous = [f.name for f in type(self).fields if f.role == "observed" and _is_continuous(f.type)]
        if continuous:
            raise ValueError(
                "rejection sampling needs every observed variable to be discrete, but "
                + ", ".join(f"`{n}`" for n in continuous)
                + " is continuous; use weighted_sample or importance_sample"
            )
        result = self._native.sample(int(num_samples), parallelism, seed)
        return self._frame(result, "rejection", seed)

    def weighted_sample(
        self, num_samples: int, parallelism: int | None = None, seed: int | None = None
    ) -> pd.DataFrame:
        """Draws samples by likelihood weighting
        (``Model::weighted_sample_iter``).

        The DataFrame has a ``log_weight`` column: the log likelihood of the
        observations given each sample. Use :func:`ferric.weighted_mean` and
        :func:`ferric.effective_sample_size` with it, or
        :func:`ferric.to_arviz`.
        """
        self._check_args(num_samples, parallelism, seed)
        if not type(self)._ferric_info["weighted"]:
            raise TypeError(
                "this model observes a deterministic variable, so it has no "
                "likelihood weighting; use sample or importance_sample"
            )
        result = self._native.weighted_sample(int(num_samples), parallelism, seed)
        return self._frame(result, "likelihood_weighting", seed)

    def _proposer_model(self, proposer: Proposer) -> Any:
        if not isinstance(proposer, Proposer):
            raise TypeError("`proposer` must come from ferric.compile_proposer")
        if proposer.model._ferric_key != type(self)._ferric_key:
            raise TypeError(
                f"this proposer was compiled for {proposer.model.__name__}, "
                f"not for {type(self).__name__}"
            )
        native = self._with_proposer.get(proposer._key)
        if native is None:
            native = proposer._module.Model(**self._data)
            self._with_proposer[proposer._key] = native
        return native

    def importance_sample(
        self,
        num_samples: int,
        proposer: Proposer,
        parallelism: int | None = None,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """Draws samples by importance sampling with a compiled proposer
        (``Model::importance_sample_iter``).

        The DataFrame has a ``log_weight`` column.
        """
        self._check_args(num_samples, parallelism, seed)
        native = self._proposer_model(proposer)
        result = native.importance_sample(int(num_samples), parallelism, seed)
        return self._frame(result, "importance", seed, {"proposer": proposer.type_name})

    def importance_sample_debug(
        self,
        num_samples: int,
        proposer: Proposer,
        samples_to_trace: int,
        seed: int | None = None,
    ) -> pd.DataFrame:
        """Like :meth:`importance_sample`, but prints a trace of the first
        ``samples_to_trace`` samples to ``sys.stdout``: the proposal, the
        prior and likelihood terms and the final weight
        (``Model::importance_sample_iter_debug``). It samples on the calling
        thread only.
        """
        self._check_args(num_samples, None, seed)
        if not isinstance(samples_to_trace, (int, np.integer)) or samples_to_trace < 0:
            raise ValueError("`samples_to_trace` must be a non-negative integer")
        native = self._proposer_model(proposer)
        result = native.importance_sample_debug(int(num_samples), int(samples_to_trace), seed)
        return self._frame(result, "importance", seed, {"proposer": proposer.type_name})


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _class_name(name: str) -> str:
    return "".join(part[:1].upper() + part[1:] for part in name.split("_") if part) or "Model"


def make_model_class(module: ModuleType, info: dict, key: str, source: ModelSource) -> type:
    fields = tuple(
        Field(
            name=f["name"],
            role=f["role"],
            type=f["type"],
            index_bounds=tuple(f["index_bounds"]),
            range=f["range"],
        )
        for f in info["fields"]
    )
    name = _class_name(info["name"])
    return type(
        name,
        (ModelBase,),
        {
            "__doc__": f"The compiled ferric model `{info['name']}`.\n\n{ModelBase.__doc__}",
            "__module__": "ferric",
            "_ferric_module": module,
            "_ferric_info": info,
            "_ferric_key": key,
            "_ferric_source": source,
            "fields": fields,
        },
    )
