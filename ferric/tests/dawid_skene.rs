// Copyright 2022 The Ferric AI Project Developers
// Fast checks of the Dawid-Skene example's EM sweep proposer against exact
// answers on small data sets.  The comparison with Dawid-Skene EM and
// majority vote over 100 simulated data sets is in the evaluation suite
// (tests/eval_dawid_skene.rs, run with `cargo eval`).

#[path = "../examples/dawid_skene.rs"]
#[allow(dead_code)]
mod example;

use example::{DawidSkeneProposer, Hyperparameters};

#[test]
fn em_sweep_matches_exact_posterior() {
    let dataset = example::simulate(7, Hyperparameters::default(), 4, 10, 3);
    let exact = example::exact_posterior(&dataset);
    let num_samples = 20_000;
    let check = example::importance_sampling_posterior::<DawidSkeneProposer>(&dataset, num_samples);
    let error = check.posterior.max_abs_error(&exact.posterior);
    assert!(
        error < 0.03,
        "EM sweep proposer is {error} from the exact posterior"
    );
    assert!(
        check.ess > 0.5 * num_samples as f64,
        "EM sweep proposer ESS {} of {num_samples}",
        check.ess
    );
}

/// The average importance weight is an unbiased estimate of p(labels) only
/// if the proposal's log probability is exactly the log density of what it
/// draws.  A missing or wrong term would shift the average away from the
/// exact p(labels) even when the normalised posterior looks right.
#[test]
fn em_sweep_weights_average_to_exact_evidence() {
    let hyper = Hyperparameters::default();
    let mut datasets: Vec<_> = [1, 7, 11]
        .into_iter()
        .map(|seed| example::simulate(seed, hyper, 4, 5, 3))
        .collect();
    // Annotator 0 also gives annotator 2's labels, so it labels some items
    // twice.
    let mut repeated = example::simulate(5, hyper, 3, 5, 3);
    for annotator in repeated.label_annotator.iter_mut() {
        if *annotator == 2 {
            *annotator = 0;
        }
    }
    datasets.push(repeated);

    let num_samples = 50_000;
    for dataset in &datasets {
        let exact = example::exact_posterior(dataset);
        let check =
            example::importance_sampling_posterior::<DawidSkeneProposer>(dataset, num_samples);
        // The standard error comes from the weights themselves, so a broken
        // proposal with very uneven weights would get a wide tolerance.  The
        // EM sweep's weights are close to even.
        assert!(
            check.ess > 0.5 * num_samples as f64,
            "EM sweep proposer ESS {} of {num_samples}",
            check.ess
        );
        let ratio = check.weight_ratio(exact.log_evidence);
        let se = check.relative_se * ratio;
        assert!(
            (ratio - 1.0).abs() < 5.0 * se + 1e-3,
            "average weight / p(labels) = {ratio} ± {se}"
        );
    }
}

#[test]
fn em_sweep_skips_unobserved_labels() {
    let hyper = Hyperparameters {
        num_classes: 2,
        ..Hyperparameters::default()
    };
    let dataset = example::simulate(3, hyper, 3, 4, 2);
    let mut model = dataset.model();
    model.label[0] = None;
    let samples: Vec<_> = model
        .importance_sampler::<DawidSkeneProposer>()
        .take(200)
        .collect();
    assert!(samples.iter().all(|s| s.log_weight.is_finite()));
    assert!(samples.iter().all(|s| s.sample.true_label.len() == 4));
}
