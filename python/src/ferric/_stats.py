# Copyright 2022 The Ferric AI Project Developers
"""Statistics of weighted samples, matching ``ferric``'s Rust functions."""

from __future__ import annotations

from typing import Any

import numpy as np


def _array(values: Any, what: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"`{what}` must be one-dimensional")
    return array


def _weights(log_weights: Any) -> np.ndarray:
    """Weights scaled so the largest is 1."""
    log_w = _array(log_weights, "log_weights")
    if log_w.size == 0:
        raise ValueError("`log_weights` is empty")
    top = log_w.max()
    if not np.isfinite(top):
        raise ValueError("every log weight is -inf, or one is +inf or NaN")
    return np.exp(log_w - top)


def weighted_mean(values: Any, log_weights: Any) -> float:
    """The self-normalised importance-sampling estimate of the mean of
    `values`, weighting each by ``exp(log_weight)``."""
    v = _array(values, "values")
    w = _weights(log_weights)
    if v.shape != w.shape:
        raise ValueError("`values` and `log_weights` must have the same length")
    return float(np.sum(v * w) / np.sum(w))


def weighted_std(values: Any, log_weights: Any) -> float:
    """The weighted standard deviation of `values`."""
    v = _array(values, "values")
    w = _weights(log_weights)
    if v.shape != w.shape:
        raise ValueError("`values` and `log_weights` must have the same length")
    mean = np.sum(v * w) / np.sum(w)
    return float(np.sqrt(np.sum(w * (v - mean) ** 2) / np.sum(w)))


def effective_sample_size(log_weights: Any) -> float:
    """Kish's effective sample size ``(sum w)^2 / sum w^2`` of the weights
    ``exp(log_weight)``: about how many equally weighted samples the weighted
    samples are worth."""
    log_w = _array(log_weights, "log_weights")
    if log_w.size == 0:
        return 0.0
    if np.isnan(log_w).any():
        return float("nan")
    top = log_w.max()
    if top == -np.inf:
        return 0.0
    if top == np.inf:
        return float(np.count_nonzero(log_w == np.inf))
    w = np.exp(log_w - top)
    return float(np.sum(w) ** 2 / np.sum(w * w))
