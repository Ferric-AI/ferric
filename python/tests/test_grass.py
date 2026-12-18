# Copyright 2022 The Ferric AI Project Developers
"""The three steps on the sprinkler model: compile, instantiate, sample."""

import numpy as np
import pandas as pd
import pytest

import ferric
from conftest import GRASS, GRASS_EXACT_RAIN


def test_the_class_describes_the_model(Grass):
    assert Grass.__name__ == "Grass"
    assert issubclass(Grass, ferric.ModelBase)
    assert [(f.name, f.role, f.rust_type) for f in Grass.fields] == [
        ("grass_wet", "observed", "bool"),
        ("rain", "query", "bool"),
        ("sprinkler", "query", "bool"),
    ]


def test_compiling_again_hits_the_cache(Grass):
    again = ferric.compile_model(GRASS)
    assert again._ferric_key == Grass._ferric_key
    assert again._ferric_module is Grass._ferric_module


def test_instances_need_exactly_the_inputs(Grass):
    assert repr(Grass(grass_wet=True)) == "Grass(grass_wet=True)"
    assert repr(Grass(grass_wet=np.bool_(False))) == "Grass(grass_wet=False)"
    with pytest.raises(TypeError, match="needs a value for `grass_wet`"):
        Grass()
    with pytest.raises(TypeError, match="no constant or observed variable `rain`"):
        Grass(grass_wet=True, rain=False)
    with pytest.raises(TypeError, match="`grass_wet`"):
        Grass(grass_wet=1)


def test_rejection_sampling_matches_the_exact_posterior(Grass):
    df = Grass(grass_wet=True).sample(40_000, seed=1)
    assert list(df.columns) == ["rain", "sprinkler"]
    assert df.dtypes.tolist() == [np.dtype(bool), np.dtype(bool)]
    assert len(df) == 40_000
    assert abs(df["rain"].mean() - GRASS_EXACT_RAIN) < 0.015
    assert df.attrs["ferric"]["method"] == "rejection"
    assert df.attrs["ferric"]["seed"] == 1


def test_likelihood_weighting_matches_the_exact_posterior(Grass):
    df = Grass(grass_wet=True).weighted_sample(100_000, parallelism=4, seed=2)
    assert list(df.columns) == ["rain", "sprinkler", "log_weight"]
    assert df["log_weight"].dtype == np.float64
    estimate = ferric.weighted_mean(df["rain"], df["log_weight"])
    assert abs(estimate - GRASS_EXACT_RAIN) < 0.015
    ess = ferric.effective_sample_size(df["log_weight"])
    assert 20_000 < ess < 100_000


@pytest.mark.parametrize("method", ["sample", "weighted_sample"])
def test_a_seed_gives_the_same_samples_with_any_parallelism(Grass, method):
    model = Grass(grass_wet=True)
    run = getattr(model, method)
    first = run(2_000, seed=7)
    pd.testing.assert_frame_equal(first, run(2_000, seed=7))
    pd.testing.assert_frame_equal(first, run(2_000, parallelism=3, seed=7))
    pd.testing.assert_frame_equal(first, run(2_000, parallelism=0, seed=7))
    assert not first.equals(run(2_000, seed=8))


def test_unseeded_runs_differ(Grass):
    model = Grass(grass_wet=True)
    assert not model.weighted_sample(500).equals(model.weighted_sample(500))


def test_argument_checks(Grass):
    model = Grass(grass_wet=True)
    assert len(model.sample(0)) == 0
    with pytest.raises(ValueError, match="num_samples"):
        model.sample(-1)
    with pytest.raises(ValueError, match="parallelism"):
        model.sample(10, parallelism=-2)
    with pytest.raises(ValueError, match="seed"):
        model.sample(10, seed=-1)
    with pytest.raises(ValueError, match="seed"):
        model.sample(10, seed=2**64)
    assert len(model.sample(3, seed=2**64 - 1)) == 3
