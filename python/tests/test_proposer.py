# Copyright 2022 The Ferric AI Project Developers
"""Helpers, extra crates, proposers and importance sampling."""

import numpy as np
import pandas as pd
import pytest

import ferric

ANNOTATION = """
    name annotation;
    use ferric::distributions::Categorical;
    use ferric::distributions::Dirichlet;
    use super::noisy_label;
    use super::uniform_prior;

    const num_classes : u64;
    const num_items : u64;
    const num_labels : u64;
    const label_item[num_labels] : 0..num_items;

    let prevalence : Vec<f64> ~ Dirichlet::new(uniform_prior(num_classes));
    let true_label[item of num_items] : 0..num_classes ~ Categorical::new(prevalence);
    let label[l of num_labels] : 0..num_classes ~
        Categorical::new(noisy_label(true_label[label_item[l]], num_classes));

    observe label;
    query prevalence;
    query true_label;
"""

HELPERS = """
/// A flat Dirichlet prior over the classes.
pub fn uniform_prior(num_classes: u64) -> Vec<f64> {
    vec![1.0; num_classes as usize]
}

/// An annotator labels correctly with probability `accuracy::ACCURACY`,
/// and otherwise picks another class at random.
pub fn noisy_label(true_class: u64, num_classes: u64) -> Vec<f64> {
    let wrong = (1.0 - accuracy::ACCURACY) / (num_classes - 1) as f64;
    (0..num_classes)
        .map(|c| if c == true_class { accuracy::ACCURACY } else { wrong })
        .collect()
}
"""

PROPOSER = """
use ferric::distributions::{Categorical, Distribution};

/// Proposes each item's class from its labels alone; the prevalence is
/// left to the prior.
struct FromLabels {
    num_classes: u64,
    /// Per item, the probability of each class given its labels.
    item_probs: Vec<Vec<f64>>,
}

impl Proposer<SampleRng> for FromLabels {
    fn new(data: &ObservedData) -> Self {
        let k = data.num_classes as usize;
        let mut log_probs = vec![vec![0.0; k]; data.num_items as usize];
        for (l, label) in data.label.iter().enumerate() {
            if let Some(label) = label {
                let item = data.label_item[l] as usize;
                for c in 0..k {
                    log_probs[item][c] += noisy_label(c as u64, data.num_classes)[*label as usize].ln();
                }
            }
        }
        let item_probs = log_probs
            .into_iter()
            .map(|lp| {
                let top = lp.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = lp.iter().map(|x| (x - top).exp()).collect();
                let total: f64 = w.iter().sum();
                w.into_iter().map(|x| x / total).collect()
            })
            .collect();
        FromLabels { num_classes: data.num_classes, item_probs }
    }

    fn propose(&self, rng: &mut SampleRng) -> Proposal {
        let mut log_prob = 0.0;
        let mut true_label = Vec::new();
        for probs in &self.item_probs {
            let dist = Categorical::new(probs.clone()).unwrap();
            let class = dist.sample(rng);
            log_prob += <Categorical as Distribution<SampleRng>>::log_prob(&dist, &class);
            true_label.push(Some(class as u64));
        }
        let _ = self.num_classes;
        let mut proposal = Proposal::new(log_prob);
        proposal.true_label = true_label;
        proposal
    }
}
"""

DATA = dict(
    num_classes=3,
    num_items=4,
    num_labels=8,
    label_item=[0, 0, 1, 1, 2, 2, 3, 3],
    label=[0, 0, 1, 1, 2, 1, 0, 2],
)


@pytest.fixture(scope="module")
def accuracy_crate(tmp_path_factory):
    """A tiny local crate, to test `dependencies` without the network."""
    root = tmp_path_factory.mktemp("accuracy")
    (root / "src").mkdir()
    (root / "Cargo.toml").write_text(
        '[package]\nname = "accuracy"\nversion = "0.1.0"\nedition = "2021"\n'
    )
    (root / "src" / "lib.rs").write_text("pub const ACCURACY: f64 = 0.8;\n")
    return root


@pytest.fixture(scope="module")
def Annotation(accuracy_crate):
    return ferric.compile_model(
        ANNOTATION,
        helpers=HELPERS,
        dependencies={"accuracy": {"path": str(accuracy_crate)}},
    )


@pytest.fixture(scope="module")
def proposer(Annotation):
    return ferric.compile_proposer(Annotation, PROPOSER)


def test_helpers_and_path_dependencies_compile(Annotation):
    names = [(f.role, f.name) for f in Annotation.fields]
    assert ("query", "prevalence") in names


def test_importance_sampling_agrees_with_likelihood_weighting(Annotation, proposer):
    model = Annotation(**DATA)
    weighted = model.weighted_sample(60_000, parallelism=0, seed=1)
    importance = model.importance_sample(20_000, proposer, parallelism=0, seed=2)
    assert importance.attrs["ferric"]["proposer"] == "FromLabels"
    for item in range(4):
        for c in range(3):
            column = f"true_label[{item}]"
            a = ferric.weighted_mean(weighted[column] == c, weighted["log_weight"])
            b = ferric.weighted_mean(importance[column] == c, importance["log_weight"])
            assert abs(a - b) < 0.05, (item, c, a, b)
    ess_is = ferric.effective_sample_size(importance["log_weight"]) / len(importance)
    ess_lw = ferric.effective_sample_size(weighted["log_weight"]) / len(weighted)
    assert ess_is > ess_lw, "the proposer should beat the prior"


def test_prevalence_is_a_vector_of_columns(Annotation, proposer):
    df = Annotation(**DATA).importance_sample(200, proposer, seed=3)
    for c in range(3):
        assert df[f"prevalence[{c}]"].dtype == np.float64
    totals = df[[f"prevalence[{c}]" for c in range(3)]].sum(axis=1)
    np.testing.assert_allclose(totals, 1.0)


def test_importance_samples_are_reproducible(Annotation, proposer):
    model = Annotation(**DATA)
    first = model.importance_sample(500, proposer, seed=4)
    pd.testing.assert_frame_equal(first, model.importance_sample(500, proposer, parallelism=3, seed=4))


def test_the_debug_sampler_traces_to_stdout(Annotation, proposer, capsys):
    model = Annotation(**DATA)
    traced = model.importance_sample_debug(5, proposer, samples_to_trace=2, seed=5)
    out = capsys.readouterr().out
    assert "Ferric importance sample trace #0" in out
    assert "Ferric importance sample trace #1" in out
    assert "trace #2" not in out
    assert "final log_weight" in out
    plain = model.importance_sample(5, proposer, seed=5)
    pd.testing.assert_frame_equal(traced, plain)


def test_a_proposer_belongs_to_its_model(proposer):
    Other = ferric.compile_model(ANNOTATION.replace("annotation", "annotation_two"),
                                 helpers=HELPERS.replace("accuracy::ACCURACY", "0.8"))
    other = Other(**DATA)
    with pytest.raises(TypeError, match="compiled for Annotation"):
        other.importance_sample(10, proposer)
    with pytest.raises(TypeError, match="compile_proposer"):
        other.importance_sample(10, "not a proposer")


def test_conflicting_dependencies_are_refused(Annotation, accuracy_crate):
    with pytest.raises(ValueError, match="different specifications"):
        ferric.compile_proposer(Annotation, PROPOSER, dependencies={"accuracy": "0.1"})
