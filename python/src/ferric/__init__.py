# Copyright 2022 The Ferric AI Project Developers
"""Ferric probabilistic models, compiled from Python.

Compile a model once, create an instance with its constants and observations,
then sample from it::

    import ferric

    Grass = ferric.compile_model('''
        name grass;
        use ferric::distributions::Bernoulli;

        let rain : bool ~ Bernoulli::new(0.2);
        let sprinkler : bool ~ if rain { Bernoulli::new(0.01) } else { Bernoulli::new(0.4) };
        let grass_wet : bool ~ Bernoulli::new(
            if sprinkler && rain { 0.99 } else if sprinkler { 0.9 } else if rain { 0.8 } else { 0.0 }
        );

        observe grass_wet;
        query rain;
        query sprinkler;
    ''')

    model = Grass(grass_wet=True)
    df = model.weighted_sample(100_000, parallelism=8, seed=1)
    ferric.weighted_mean(df["rain"], df["log_weight"])

Compiling needs Rust (https://rustup.rs). Compiled models are cached.
"""

__version__ = "0.4.0"

from ._arviz import to_arviz
from ._cache import clear_cache
from ._cargo import CompileError
from ._compile import compile_model, compile_proposer
from ._model import Field, ModelBase, Proposer
from ._prefetch import prefetch, rust_dependencies
from ._stats import effective_sample_size, weighted_mean, weighted_std
from ._toolchain import ToolchainError

__all__ = [
    "CompileError",
    "Field",
    "ModelBase",
    "Proposer",
    "ToolchainError",
    "clear_cache",
    "compile_model",
    "compile_proposer",
    "effective_sample_size",
    "prefetch",
    "rust_dependencies",
    "to_arviz",
    "weighted_mean",
    "weighted_std",
]
