# Copyright 2022 The Ferric AI Project Developers
"""Preparing for offline use: downloading and compiling crates ahead of time."""

from __future__ import annotations

import copy

from ._sources import crate_sources

#: A model that uses every kind of value the bindings handle, so compiling it
#: builds every crate a model needs.
PREFETCH_MODEL = """
    name ferric_prefetch;
    use ferric::distributions::Bernoulli;
    use ferric::distributions::Normal;
    use ferric::distributions::MultivariateNormal;
    use nalgebra::DMatrix;
    use nalgebra::DVector;

    const n : u64;

    let mu : f64 ~ Normal::new(0.0, 1.0);
    let flip[i of n] : bool ~ Bernoulli::new(0.5);
    let point : DVector<f64> ~ MultivariateNormal::new(
        DVector::from_vec(vec![0.0, 0.0]),
        DMatrix::identity(2, 2),
    );
    let y : f64 ~ Normal::new(mu, 1.0);

    observe y;
    query mu;
    query flip;
    query point;
"""


def prefetch(dependencies: dict | None = None) -> None:
    """Downloads and compiles ferric's crates, and any `dependencies`, so that
    later models compile quickly and without network access.

    Downloaded crates are kept in Cargo's registry cache (``$CARGO_HOME``,
    by default ``~/.cargo``) and compiled ones in ferric's cache directory
    (``$FERRIC_CACHE_DIR``). Keep both, for example in a Docker image, to use
    them later. Setting ``CARGO_NET_OFFLINE=true`` then makes a build that
    needs anything else fail at once instead of trying the network.

    The same is available as ``python -m ferric prefetch``.
    """
    from ._compile import compile_model

    compile_model(PREFETCH_MODEL, dependencies=dependencies)


def rust_dependencies() -> dict:
    """The crates ``ferric`` depends on, with their version requirements.

    They are always available to models, helpers and proposers. To list one
    of them in ``dependencies`` too, use a compatible version: an
    incompatible one is built as a second copy, and values passed between the
    two copies do not type check.
    """
    return copy.deepcopy(crate_sources().ferric_dependencies)
