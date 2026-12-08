// Copyright 2022 The Ferric AI Project Developers
// Evaluation suite: Dawid-Skene on 100 data sets simulated from the prior
// (10 annotators, 100 items, 3 labels per item).  Likelihood weighting and
// importance sampling with the vote count, annotator count and EM sweep
// proposers are scored, as samples accumulate, by the probability
// they give each item's true class, against majority vote and Dawid-Skene EM.
// Writes target/eval/dawid_skene.csv and target/eval/dawid_skene.svg.  Too
// slow for CI, so the test is ignored by `cargo test` and run with:
//
//   cargo eval

#[path = "../examples/dawid_skene.rs"]
#[allow(dead_code)]
mod example;

#[test]
#[ignore = "evaluation suite; run with `cargo eval`"]
fn dawid_skene_true_class_probability_over_simulated_data_sets() {
    let num_samples = 10_000;
    let evaluation = example::evaluate_and_write(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/eval"),
        100,
        num_samples,
        10,
        100,
        3,
    );
    let last = evaluation.checkpoints.len() - 1;
    let [lw, simple, annotator, is] = &evaluation.samplers[..] else {
        panic!("expected four samplers")
    };
    let [majority, em] = &evaluation.baselines[..] else {
        panic!("expected two baselines")
    };

    // Importance sampling with the EM sweep scores better than every other
    // method, paired over data sets.
    for (other, index) in [
        (lw, last),
        (simple, last),
        (annotator, last),
        (majority, 0),
        (em, 0),
    ] {
        let (difference, se) = evaluation.paired_difference(is, other, index);
        assert!(
            difference > 0.0,
            "IS minus {} log score {difference} ± {se}",
            other.name
        );
    }
    // The EM sweep keeps most of its samples on average and at least 1% on
    // every data set, and likelihood weighting collapses.
    let mean_ess = is.ess.iter().sum::<f64>() / (is.ess.len() as f64);
    assert!(
        mean_ess > 0.5 * num_samples as f64,
        "IS mean ESS {mean_ess}"
    );
    for &ess in &is.ess {
        assert!(ess > 0.01 * num_samples as f64, "IS ESS {ess}");
    }
    assert!(
        lw.ess.iter().sum::<f64>() / (lw.ess.len() as f64) < 0.01 * num_samples as f64,
        "LW ESS {:?}",
        lw.ess
    );
}
