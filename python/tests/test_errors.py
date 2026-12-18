# Copyright 2022 The Ferric AI Project Developers
"""Compile errors, unsupported types and misuse."""

import pytest

import ferric
from conftest import GRASS


def test_errors_in_the_model_point_into_the_code():
    with pytest.raises(ferric.CompileError) as caught:
        ferric.compile_model(
            """
    name broken;
    use ferric::distributions::Normal;
    let x : f64 ~ Normal::new(0.0, 1.0);
    let y : f64 ~ Normal::new(z, 1.0);
    observe y;
    query x;
"""
        )
    message = str(caught.value)
    assert "cannot find value `z`" in message
    assert "--> code, line 5, column 31" in message
    assert "5 |     let y : f64 ~ Normal::new(z, 1.0);" in message
    assert "lib.rs" not in message


def test_errors_in_helpers_point_into_the_helpers():
    with pytest.raises(ferric.CompileError) as caught:
        ferric.compile_model(
            """
    name broken_helpers;
    use ferric::distributions::Normal;
    use super::spread;
    let x : f64 ~ Normal::new(0.0, spread());
    query x;
""",
            helpers="pub fn spread() -> f64 {\n    missing_value\n}\n",
        )
    assert "--> helpers, line 2, column 5" in str(caught.value)


def test_errors_in_a_proposer_point_into_the_proposer(Grass):
    with pytest.raises(ferric.CompileError) as caught:
        ferric.compile_proposer(
            Grass,
            """struct P;
impl Proposer<SampleRng> for P {
    fn new(_data: &ObservedData) -> Self { P }
    fn propose(&self, _rng: &mut SampleRng) -> Proposal {
        Proposal::new(not_defined)
    }
}
""",
        )
    assert "--> proposer, line 5, column 23" in str(caught.value)


def test_a_proposer_needs_one_impl(Grass):
    with pytest.raises(ferric.CompileError, match="exactly one"):
        ferric.compile_proposer(Grass, "struct P;")


def test_the_model_needs_a_name():
    with pytest.raises(ferric.CompileError, match="name <model name>"):
        ferric.compile_model("let x : f64 = 1.0;")


def test_arguments_are_checked(Grass):
    with pytest.raises(TypeError, match="`code`"):
        ferric.compile_model(42)
    with pytest.raises(TypeError, match="dependencies"):
        ferric.compile_model(GRASS, dependencies=["rand"])
    with pytest.raises(ValueError, match="must be absolute"):
        ferric.compile_model(GRASS, dependencies={"x": {"path": "relative/dir"}})
    with pytest.raises(TypeError, match="compile_model"):
        ferric.compile_proposer(dict, "impl Proposer<SampleRng> for P {}")


def test_types_python_cannot_hold_are_refused():
    with pytest.raises(TypeError, match="`seen` \\(query, type `.*BTreeSet"):
        ferric.compile_model(
            """
    name opaque;
    use ferric::distributions::Bernoulli;
    let a : bool ~ Bernoulli::new(0.5);
    let seen : std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
    query a;
    query seen;
"""
        )


def test_a_deterministic_observation_has_no_weighted_sampling():
    Det = ferric.compile_model(
        """
    name det_observed;
    use ferric::distributions::Bernoulli;
    let a : bool ~ Bernoulli::new(0.3);
    let b : bool = !a;
    observe b;
    query a;
"""
    )
    model = Det(b=True)
    assert model.sample(2_000, seed=1)["a"].sum() == 0
    with pytest.raises(TypeError, match="no likelihood weighting"):
        model.weighted_sample(10)


def test_a_panic_while_sampling_is_a_runtime_error():
    Panics = ferric.compile_model(
        """
    name panics;
    use ferric::distributions::Normal;
    let x : f64 ~ Normal::new(0.0, 1.0);
    let y : f64 = if x > 3.0 { panic!("x is too large: {}", x) } else { x };
    query y;
"""
    )
    with pytest.raises(RuntimeError, match="x is too large"):
        Panics().weighted_sample(1_000_000, parallelism=2, seed=1)
