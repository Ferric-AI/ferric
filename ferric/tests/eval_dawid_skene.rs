// Copyright 2022 The Ferric AI Project Developers
// Evaluation suite: Dawid-Skene on 200 items and 600 labels, comparing
// likelihood weighting with importance sampling.  Too slow for CI, so the test
// is ignored by `cargo test` and run with:
//
//   cargo eval

#[path = "../examples/dawid_skene.rs"]
#[allow(dead_code)]
mod example;

#[test]
#[ignore = "evaluation suite; run with `cargo eval`"]
fn dawid_skene_likelihood_weighting_vs_importance_sampling() {
    let dataset = example::simulate(11, 3, 10, 200, 3, (0.55, 0.85));
    let num_samples = 100_000;
    let em_accuracy = dataset.em_accuracy();
    let lw = example::run_likelihood_weighting(&dataset, num_samples);
    let is = example::run_importance_sampling(&dataset, num_samples);
    let truth = &dataset.true_label;

    println!(
        "Dawid-Skene, {} items, {} labels, {num_samples} samples each",
        dataset.num_items,
        dataset.label.len()
    );
    println!("  EM point estimate:    accuracy {em_accuracy:.3}");
    println!(
        "  likelihood weighting: ESS {:9.1}, accuracy {:.3}, {:.1}s",
        lw.ess,
        lw.accuracy(truth),
        lw.seconds
    );
    println!(
        "  importance sampling:  ESS {:9.1}, accuracy {:.3}, {:.1}s",
        is.ess,
        is.accuracy(truth),
        is.seconds
    );

    // Likelihood weighting collapses onto a handful of samples at this size.
    assert!(lw.ess < 0.001 * num_samples as f64, "LW ESS {}", lw.ess);
    // The EM-guided sweep keeps a large share of its samples.
    assert!(is.ess > 0.05 * num_samples as f64, "IS ESS {}", is.ess);
    assert!(
        is.accuracy(truth) >= em_accuracy - 0.03,
        "IS accuracy {} well below EM accuracy {em_accuracy}",
        is.accuracy(truth)
    );
}
