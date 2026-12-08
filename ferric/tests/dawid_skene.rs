// Copyright 2022 The Ferric AI Project Developers
// Fast check of the Dawid-Skene example: importance sampling with the
// EM-guided proposer must match the exact posterior on a small data set.
// The comparison over 100 simulated data sets is in the evaluation suite
// (tests/eval_dawid_skene.rs, run with `cargo eval`).

#[path = "../examples/dawid_skene.rs"]
#[allow(dead_code)]
mod example;

use example::Hyperparameters;

#[test]
fn importance_sampling_matches_exact_posterior() {
    let dataset = example::simulate(7, Hyperparameters::default(), 4, 10, 3);
    let exact = example::exact_posterior(&dataset);
    let num_samples = 20_000;
    let (is, ess) = example::importance_sampling_posterior::<example::DawidSkeneProposer>(
        &dataset,
        num_samples,
    );
    let error = is.max_abs_error(&exact);
    assert!(
        error < 0.03,
        "EM sweep proposer is {error} from the exact posterior"
    );
    assert!(
        ess > 0.5 * num_samples as f64,
        "EM sweep proposer ESS {ess} of {num_samples}"
    );

    let (simple, ess) = example::importance_sampling_posterior::<example::PseudoCountProposer>(
        &dataset,
        num_samples,
    );
    let error = simple.max_abs_error(&exact);
    assert!(
        error < 0.05,
        "pseudo-count proposer is {error} from the exact posterior"
    );
    assert!(
        ess > 100.0,
        "pseudo-count proposer ESS {ess} of {num_samples}"
    );
}

#[test]
fn proposers_skip_unobserved_labels() {
    let hyper = Hyperparameters {
        num_classes: 2,
        ..Hyperparameters::default()
    };
    let dataset = example::simulate(3, hyper, 3, 4, 2);
    let mut model = dataset.model();
    model.label[0] = None;
    let samples: Vec<_> = model
        .importance_sampler::<example::DawidSkeneProposer>()
        .take(200)
        .chain(
            model
                .importance_sampler::<example::PseudoCountProposer>()
                .take(200),
        )
        .chain(
            model
                .importance_sampler::<example::AnnotatorCountProposer>()
                .take(200),
        )
        .collect();
    assert!(samples.iter().all(|s| s.log_weight.is_finite()));
    assert!(samples.iter().all(|s| s.sample.true_label.len() == 4));
}
