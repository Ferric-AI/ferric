# Copyright 2022 The Ferric AI Project Developers
"""Shared models and settings for the ferric-ppl tests.

Compiling is slow the first time, so the tests share one cache directory per
session. Set FERRIC_CACHE_DIR to keep it between runs.
"""

import os

import pytest

GRASS = """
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
"""

#: P(rain | grass is wet) for GRASS.
GRASS_EXACT_RAIN = (0.2 * (0.01 * 0.99 + 0.99 * 0.8)) / (
    0.2 * (0.01 * 0.99 + 0.99 * 0.8) + 0.8 * (0.4 * 0.9)
)


@pytest.fixture(scope="session", autouse=True)
def cache_dir(tmp_path_factory):
    configured = os.environ.get("FERRIC_CACHE_DIR")
    path = configured or str(tmp_path_factory.mktemp("ferric-cache"))
    os.environ["FERRIC_CACHE_DIR"] = path
    return path


@pytest.fixture(scope="session")
def Grass():
    import ferric

    return ferric.compile_model(GRASS)
