// Copyright 2022 The Ferric AI Project Developers
// Fast check of the Dawid-Skene example: importance sampling with the
// EM-guided proposer must match the exact posterior on a small data set.
// The held-out predictive log likelihood comparison with likelihood weighting
// and collapsed Gibbs is in the evaluation suite (tests/eval_dawid_skene.rs,
// run with `cargo eval`).

#[path = "../examples/dawid_skene.rs"]
#[allow(dead_code)]
mod example;

use example::Hyperparameters;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[test]
fn importance_sampling_matches_exact_posterior() {
    let dataset = example::simulate(7, Hyperparameters::default(), 4, 10, 0, 3);
    let exact = example::exact_posterior(&dataset);
    let num_samples = 20_000;
    let (is, ess) = example::importance_sampling_posterior(&dataset, num_samples);

    let error = is.max_abs_error(&exact);
    assert!(
        error < 0.03,
        "importance sampling is {error} from the exact posterior"
    );
    assert!(
        ess > 0.5 * num_samples as f64,
        "importance sampling ESS {ess} of {num_samples}"
    );
}

#[test]
fn proposer_skips_unobserved_labels() {
    let hyper = Hyperparameters {
        num_classes: 2,
        ..Hyperparameters::default()
    };
    let dataset = example::simulate(3, hyper, 3, 4, 0, 2);
    let mut model = dataset.model();
    model.label[0] = None;
    let samples: Vec<_> = model
        .importance_sampler::<example::DawidSkeneProposer>()
        .take(200)
        .collect();
    assert!(samples.iter().all(|s| s.log_weight.is_finite()));
    assert!(samples.iter().all(|s| s.sample.true_label.len() == 4));
}

#[test]
fn autocorrelation_ess_of_independent_and_repeated_draws() {
    let mut rng = StdRng::seed_from_u64(1);
    let independent: Vec<f64> = (0..1000).map(|_| rng.gen_range(0.0..1.0)).collect();
    let ess = example::autocorrelation_ess(&independent);
    assert!(ess > 500.0, "ESS {ess} of uncorrelated values");
    let repeated: Vec<f64> = (0..1000).map(|i| (i / 50) as f64).collect();
    let ess = example::autocorrelation_ess(&repeated);
    assert!(ess < 100.0, "ESS {ess} of values repeated 50 times");
}
