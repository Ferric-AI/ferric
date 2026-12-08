// Copyright 2022 The Ferric AI Project Developers
// Evaluation suite: Dawid-Skene at PPL Bench's default size (2,000 items,
// 10 annotators, 3 labels per item, half the items held out), comparing
// likelihood weighting, importance sampling and collapsed Gibbs by the
// predictive log likelihood (PLL) of the held-out labels.  Too slow for CI,
// so the test is ignored by `cargo test` and run with:
//
//   cargo eval

#[path = "../examples/dawid_skene.rs"]
#[allow(dead_code)]
mod example;

#[test]
#[ignore = "evaluation suite; run with `cargo eval`"]
fn dawid_skene_held_out_predictive_log_likelihood() {
    let dataset = example::simulate(11, example::Hyperparameters::default(), 10, 1000, 1000, 3);
    let trials = 3;
    let num_samples = 20_000;
    println!(
        "Dawid-Skene held-out PLL: {} annotators, {} training items ({} labels), {} test items, {trials} trials of {num_samples} samples",
        dataset.num_annotators,
        dataset.num_items,
        dataset.label.len(),
        dataset.test_items.len()
    );
    let (checkpoints, reports) = example::compare_pll(&dataset, trials, num_samples);
    example::print_pll_report(&checkpoints, &reports);

    let last = checkpoints.len() - 1;
    let [lw, is, gibbs] = &reports[..] else {
        panic!("expected three samplers")
    };
    let reference = gibbs.mean_pll(last);
    // Importance sampling reaches the PLL of the collapsed Gibbs reference.
    assert!(
        (is.mean_pll(last) - reference).abs() < 2.0,
        "IS PLL {} vs Gibbs {reference}",
        is.mean_pll(last)
    );
    // Likelihood weighting stays far below it.
    assert!(
        lw.mean_pll(last) < reference - 50.0,
        "LW PLL {} vs Gibbs {reference}",
        lw.mean_pll(last)
    );
    // The EM-guided sweep keeps a large share of its samples.
    for &ess in &is.ess {
        assert!(ess > 0.05 * num_samples as f64, "IS ESS {ess}");
    }
}
