// Copyright 2022 The Ferric AI Project Developers
use ferric::make_model;

// Regression test: observed variables must not be re-sampled during reset.
//
// Model:
//   var1 ~ Beta(1.0, 1.0)
//   var2 ~ Bernoulli(var1)
//
// Observation: var1 = 1.0  (probability of success is 1.0)
// Query:       var2
//
// Because var1 is pinned to the observed value 1.0, Bernoulli(1.0) always fires, so every
// sample of var2 must be `true`.  If reset() incorrectly sets var1 back to
// Unknown and the eval path re-samples it from the prior, some samples will
// draw var1 < 1.0 and produce var2 = false, causing the assertion to fail.

#[test]
fn observed_var_not_resampled() {
    make_model! {
        name observed_var_not_resampled;
        use ferric::distributions::Beta;
        use ferric::distributions::Bernoulli;

        let var1 : f64 ~ Beta::new(1.0, 1.0);
        let var2 : bool ~ Bernoulli::new(var1);

        observe var1;
        query var2;
    };

    let model = observed_var_not_resampled::Model { var1: 1.0 };

    let num_samples = 10000;
    for ws in model.weighted_sample_iter().take(num_samples) {
        assert!(
            ws.sample.var2,
            "var2 must always be true when var1 is observed to be 1.0"
        );
    }
}

// Observed values are read whenever an observed variable is evaluated.  Here
// the observed count `n` sizes the observed array `x`, and the unknown cell of
// `x` is drawn from the prior.
#[test]
fn observed_values_are_read_when_evaluated() {
    make_model! {
        name observed_count_and_cells;
        use ferric::distributions::Bernoulli;
        use ferric::distributions::Beta;
        use ferric::distributions::Poisson;

        let p : f64 ~ Beta::new(1.0, 1.0);
        let n : u64 ~ Poisson::new(2.0) max 6;
        let x[i of n] : bool ~ Bernoulli::new(p);

        observe n;
        observe x;
        query p;
        query n;
        query x;
    };

    let model = observed_count_and_cells::Model {
        n: 4,
        x: vec![Some(true), Some(true), None, Some(false)],
    };
    let mut values = Vec::new();
    let mut log_weights = Vec::new();
    for ws in model.weighted_sample_iter().take(100_000) {
        assert_eq!(ws.sample.n, 4);
        assert_eq!(ws.sample.x.len(), 4);
        assert!(ws.sample.x[0] && ws.sample.x[1] && !ws.sample.x[3]);
        values.push(ws.sample.p);
        log_weights.push(ws.log_weight);
    }
    // Two successes and one failure under a uniform prior: Beta(3, 2).
    let mean = ferric::weighted_mean(&values, &log_weights);
    assert!((mean - 0.6).abs() < 0.01, "posterior mean {mean}");
}
