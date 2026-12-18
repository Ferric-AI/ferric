# Copyright 2022 The Ferric AI Project Developers
"""Conversion of samples to ArviZ."""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd

from ._stats import effective_sample_size

_INDEXED = re.compile(r"^(?P<name>.+)\[(?P<path>\d+(?:,\d+)*)\]$")


def _variables(df: pd.DataFrame) -> dict[str, dict[tuple, str]]:
    """Columns grouped by variable: name -> {index path: column}."""
    names = [f["name"] for f in df.attrs.get("ferric", {}).get("fields", [])]
    variables: dict[str, dict[tuple, str]] = {name: {} for name in names}
    for column in df.columns:
        if column == "log_weight":
            continue
        match = _INDEXED.match(str(column))
        if match:
            name, path = match["name"], tuple(int(i) for i in match["path"].split(","))
        else:
            name, path = str(column), ()
        variables.setdefault(name, {})[path] = column
    return {name: cols for name, cols in variables.items() if cols}


def _numeric(series: pd.Series) -> np.ndarray | None:
    """A column as a numpy array ArviZ can use: bool, int or float, with
    missing values as NaN. ``None`` for strings."""
    if series.dtype == object or pd.api.types.is_string_dtype(series.dtype):
        return None
    if series.isna().any():
        return series.astype("float64").to_numpy(na_value=np.nan)
    return series.to_numpy()


def _resample(log_weights: np.ndarray, num_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling: row indices drawn with probability proportional
    to ``exp(log_weight)``."""
    top = np.max(log_weights)
    if not np.isfinite(top):
        raise ValueError("every log weight is -inf, or one is +inf or NaN; nothing to resample")
    weights = np.exp(log_weights - top)
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    positions = (rng.random() + np.arange(num_draws)) / num_draws
    return np.minimum(np.searchsorted(cumulative, positions, side="right"), len(weights) - 1)


def to_arviz(df: pd.DataFrame, num_draws: int | None = None, seed: int | None = None) -> Any:
    """Converts samples from a ferric model into ArviZ data.

    ArviZ's summaries and plots assume equally weighted draws. If ``df`` has a
    ``log_weight`` column, ``num_draws`` rows (default: as many as ``df`` has)
    are drawn with probability proportional to ``exp(log_weight)`` by
    systematic resampling, using ``seed`` for the one random number it needs.
    Samples from rejection sampling are used as they are.

    Array-valued variables get back their shape, with one dimension per index.
    Missing cells become NaN; string variables are left out. The result has a
    ``posterior`` group with a single chain, and its attributes hold the
    effective sample size of the weights. With ArviZ 1.x it is a
    ``xarray.DataTree``; with ArviZ 0.x an ``InferenceData``. Either way the
    attributes are on the ``posterior`` group.
    """
    try:
        import arviz as az
    except ImportError:
        raise ImportError(
            "ferric.to_arviz needs ArviZ: pip install 'ferric-ppl[arviz]'"
        ) from None

    if not isinstance(df, pd.DataFrame):
        raise TypeError("`df` must be a DataFrame returned by a ferric sampling method")
    rows = len(df)
    if rows == 0:
        raise ValueError("`df` has no samples")
    attrs: dict[str, Any] = {"num_samples": rows}
    ferric_attrs = df.attrs.get("ferric", {})
    for key in ("model", "method", "seed", "proposer"):
        if ferric_attrs.get(key) is not None:
            attrs[key] = ferric_attrs[key]

    if "log_weight" in df.columns:
        log_weights = df["log_weight"].to_numpy(dtype=np.float64)
        ess = effective_sample_size(log_weights)
        draws = rows if num_draws is None else int(num_draws)
        if draws <= 0:
            raise ValueError("`num_draws` must be positive")
        rows_drawn = _resample(log_weights, draws, np.random.default_rng(seed))
        attrs["effective_sample_size"] = ess
        attrs["resampled"] = 1
        if ess < draws / 10:
            warnings.warn(
                f"the effective sample size of the weights is {ess:.1f}, far below "
                f"the {draws} draws, so many draws repeat the same sample",
                stacklevel=2,
            )
    else:
        if num_draws is not None and int(num_draws) != rows:
            raise ValueError("`num_draws` only applies to weighted samples")
        rows_drawn = np.arange(rows)
        attrs["effective_sample_size"] = float(rows)
        attrs["resampled"] = 0

    posterior: dict[str, np.ndarray] = {}
    skipped = []
    for name, columns in _variables(df).items():
        paths = list(columns)
        if paths == [()]:
            values = _numeric(df[columns[()]])
            if values is None:
                skipped.append(name)
                continue
            posterior[name] = values[rows_drawn][np.newaxis, ...]
            continue
        dims = len(paths[0])
        if any(len(p) != dims for p in paths):
            skipped.append(name)
            continue
        shape = tuple(max(p[d] for p in paths) + 1 for d in range(dims))
        arrays = {path: _numeric(df[column]) for path, column in columns.items()}
        if any(a is None for a in arrays.values()):
            skipped.append(name)
            continue
        complete = len(paths) == int(np.prod(shape))
        dtype = np.result_type(*arrays.values()) if complete else np.float64
        out = np.full((rows,) + shape, np.nan if not complete else 0, dtype=dtype)
        for path, values in arrays.items():
            out[(slice(None),) + path] = values
        posterior[name] = out[rows_drawn][np.newaxis, ...]
    if skipped:
        warnings.warn(
            "left out of the ArviZ data, as they are not numbers: " + ", ".join(skipped),
            stacklevel=2,
        )

    major = int(str(az.__version__).split(".")[0])
    if major >= 1:
        return az.from_dict({"posterior": posterior}, attrs={"posterior": attrs})
    # ArviZ 0.x's from_dict does not put `attrs` on the posterior group.
    data = az.from_dict(posterior=posterior)
    data.posterior.attrs.update(attrs)
    return data
