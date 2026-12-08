// Copyright 2022 The Ferric AI Project Developers
// Fast check of the Dawid-Skene example: importance sampling with the
// EM-guided proposer must match the exact posterior on a small data set.
// The larger comparison with likelihood weighting is in the evaluation suite
// (tests/eval_dawid_skene.rs, run with `cargo eval`).

#[path = "../examples/dawid_skene.rs"]
#[allow(dead_code)]
mod example;

#[test]
fn importance_sampling_matches_exact_posterior() {
    let dataset = example::simulate(7, 3, 4, 10, 3, (0.55, 0.85));
    let exact = example::exact_posterior(&dataset);
    let num_samples = 20_000;
    let is = example::run_importance_sampling(&dataset, num_samples);

    let error = is.max_abs_error(&exact);
    assert!(
        error < 0.03,
        "importance sampling is {error} from the exact posterior"
    );
    assert!(
        is.ess > 0.5 * num_samples as f64,
        "importance sampling ESS {} of {num_samples}",
        is.ess
    );
}

#[test]
fn proposer_skips_unobserved_labels() {
    let dataset = example::simulate(3, 2, 3, 4, 2, (0.6, 0.9));
    let mut model = dataset.model();
    model.label[0] = None;
    let samples: Vec<_> = model
        .importance_sampler::<example::DawidSkeneProposer>()
        .take(200)
        .collect();
    assert!(samples.iter().all(|s| s.log_weight.is_finite()));
    assert!(samples.iter().all(|s| s.sample.true_label.len() == 4));
}
