# Copyright 2022 The Ferric AI Project Developers
"""Every kind of value: conversions in, columns out."""

import warnings

import numpy as np
import pandas as pd
import pytest

import ferric

KINDS = """
    name kinds;
    use ferric::distributions::Bernoulli;
    use ferric::distributions::DiscreteUniform;
    use ferric::distributions::Poisson;
    use ferric::distributions::Normal;
    use ferric::distributions::MultivariateNormal;
    use nalgebra::DMatrix;
    use nalgebra::DVector;

    const max_count : u64;
    const draws : u64;
    const center : f64;

    let count : u64 ~ Poisson::new(2.0) max max_count;
    let coin[c of count] : bool ~ Bernoulli::new(0.5);
    let draw[d of draws] : 0..4 ~ DiscreteUniform::new(0, 3);
    let level : f64 ~ Normal::new(center, 1.0);
    let point : DVector<f64> ~ MultivariateNormal::new(
        DVector::from_vec(vec![0.0, 0.0]),
        DMatrix::identity(2, 2),
    );
    let maybe : u64 = if level > 0.0 { 1 } else { None };
    let label : String = format!("n{}", count);
    let signed : i64 = count as i64 - 2;
    let reading : f64 ~ Normal::new(level, 1.0);

    observe draw;
    observe reading;
    query count;
    query coin;
    query draw;
    query level;
    query point;
    query maybe;
    query label;
    query signed;
"""


@pytest.fixture(scope="module")
def Kinds():
    return ferric.compile_model(KINDS)


@pytest.fixture(scope="module")
def frame(Kinds):
    model = Kinds(max_count=6, draws=3, center=0.5, draw=[1, None, 3], reading=0.2)
    return model.weighted_sample(4_000, seed=3)


def test_fields_describe_types_and_bounds(Kinds):
    fields = {(f.role, f.name): f for f in Kinds.fields}
    assert fields[("observed", "draw")].rust_type == "Vec<Option<u64>>"
    assert fields[("observed", "draw")].range == {"literal": 4}
    assert fields[("query", "coin")].index_bounds == ({"at_most": {"constant": "max_count"}},)
    assert fields[("query", "point")].rust_type == "Matrix<f64, Dyn, 1>"
    assert fields[("query", "maybe")].rust_type == "Option<u64>"


def test_columns_and_dtypes(frame):
    assert list(frame.columns) == [
        "count",
        *[f"coin[{i}]" for i in range(6)],
        "draw[0]", "draw[1]", "draw[2]",
        "level",
        "point[0]", "point[1]",
        "maybe",
        "label",
        "signed",
        "log_weight",
    ]
    assert frame["count"].dtype == np.uint64
    assert frame["coin[0]"].dtype == "boolean"
    assert frame["draw[0]"].dtype == np.uint64
    assert frame["level"].dtype == np.float64
    assert frame["point[1]"].dtype == np.float64
    assert frame["maybe"].dtype == "UInt64"
    assert pd.api.types.is_string_dtype(frame["label"])
    assert frame["signed"].dtype == np.int64


def test_cells_past_a_random_bound_are_missing(frame):
    for i in range(6):
        present = frame[f"coin[{i}]"].notna()
        assert (present == (frame["count"] > i)).all()
    # count never reaches 6 here, but its column exists.
    assert frame["count"].max() <= 6


def test_observed_cells_keep_their_values(frame):
    assert (frame["draw[0]"] == 1).all()
    assert (frame["draw[2]"] == 3).all()
    assert frame["draw[1]"].nunique() > 1


def test_undefined_values_are_missing(frame):
    assert (frame["maybe"].isna() == (frame["level"] <= 0)).all()
    assert (frame["label"] == "n" + frame["count"].astype(str)).all()
    assert (frame["signed"] == frame["count"].astype(np.int64) - 2).all()


def test_inputs_accept_numpy_masked_and_pandas(Kinds):
    base = dict(max_count=4, draws=3, center=0.0, reading=1.0)
    for draw in (
        np.array([1, 2, 0], dtype=np.uint8),
        np.ma.masked_array([1, 2, 0], mask=[False, True, False]),
        pd.Series([1, None, 0], dtype="UInt64"),
        np.array([1.0, np.nan, 0.0]),
        (1, None, 0),
    ):
        model = Kinds(**base, draw=draw)
        df = model.weighted_sample(10, seed=1)
        assert (df["draw[0]"] == 1).all()
    assert Kinds(**{**base, "max_count": np.int64(4)}, draw=[0, 0, 0])


def test_bad_inputs_name_the_field(Kinds):
    base = dict(max_count=4, draws=3, center=0.0, reading=1.0)
    with pytest.raises(RuntimeError, match="draw"):
        Kinds(**base, draw=[1, 9, 0])  # outside 0..4
    with pytest.raises((TypeError, OverflowError, ValueError), match="max_count"):
        Kinds(**{**base, "max_count": -1}, draw=[0, 0, 0])
    with pytest.raises(TypeError, match="`draw`"):
        Kinds(**base, draw="abc")
    with pytest.raises(TypeError, match="`center`"):
        Kinds(**{**base, "center": "x"}, draw=[0, 0, 0])


def test_rejection_sampling_refuses_continuous_observations(Kinds):
    model = Kinds(max_count=4, draws=1, center=0.0, draw=[1], reading=1.0)
    with pytest.raises(ValueError, match="`reading` is continuous"):
        model.sample(10)


def test_to_arviz_rebuilds_shapes_and_resamples(frame):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = ferric.to_arviz(frame, num_draws=500, seed=1)
    assert any("label" in str(w.message) for w in caught)
    posterior = data["posterior"]
    assert posterior["coin"].shape == (1, 500, 6)
    assert posterior["point"].shape == (1, 500, 2)
    assert posterior["count"].shape == (1, 500)
    assert "label" not in posterior
    assert np.isnan(posterior["coin"].values).any()
    assert posterior.attrs["model"] == "kinds"
    assert posterior.attrs["resampled"] == 1
    assert posterior.attrs["effective_sample_size"] == pytest.approx(
        ferric.effective_sample_size(frame["log_weight"])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = ferric.to_arviz(frame, num_draws=500, seed=1)
    np.testing.assert_array_equal(again["posterior"]["level"].values, posterior["level"].values)
