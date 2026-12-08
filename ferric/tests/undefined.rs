// Copyright 2022 The Ferric AI Project Developers
//! Undefined random variables.
//!
//! A Ferric variable never has the value `None`.  A dependency that ends in
//! `None` makes the variable undefined in that world.
//! Anything that reads an undefined variable is undefined too, an undefined
//! variable can never be observed, and a query of a variable that can be
//! undefined returns an `Option`.
use ferric::distributions::{Bernoulli, Distribution, Poisson};
use ferric::make_model;
use rand::Rng;

// An urn with an unknown number of marbles.  With no marbles there is nothing
// to draw, so each draw, and the observed colour of each draw, is undefined.
make_model! {
    name urn;
    use ferric::distributions::Bernoulli;
    use ferric::distributions::DiscreteUniform;
    use ferric::distributions::Poisson;

    const max_marbles : u64;
    const draws : u64;

    let n : u64 ~ Poisson::new(2.0) max max_marbles;
    let true_blue[marble of n] : bool ~ Bernoulli::new(0.5);
    let draw[d of draws] : i64 ~ if n == 0 { None } else { DiscreteUniform::new(0, n as i64 - 1) };
    let observed_blue[d of draws] : bool ~ Bernoulli::new(if true_blue[draw[d]] { 0.9 } else { 0.1 });

    observe observed_blue;
    query n;
}

// The same urn with nothing observed, querying the draws themselves and a
// deterministic variable that reads them.
make_model! {
    name urn_prior;
    use ferric::distributions::DiscreteUniform;
    use ferric::distributions::Poisson;

    const draws : u64;

    let n : u64 ~ Poisson::new(1.0) max 3;
    let draw[d of draws] : i64 ~ if n == 0 { None } else { DiscreteUniform::new(0, n as i64 - 1) };
    let shifted[d of draws] : i64 = draw[d] + 100;
    let last_marble_draws : u64 = draw.iter().filter(|&&d| d as u64 == n - 1).count() as u64;

    query n;
    query draw;
    query shifted;
    query last_marble_draws;
}

// Scalar variables: `value` is undefined whenever `coin` is true, and
// `doubled` and `flag` read it.
make_model! {
    name scalar;
    use ferric::distributions::Bernoulli;
    use ferric::distributions::Normal;

    let coin : bool ~ Bernoulli::new(0.3);
    let value : f64 ~ if coin { None } else { Normal::new(0.0, 1.0) };
    let doubled : f64 = value * 2.0;
    let positive_part : f64 = if value > 0.0 { value } else { None };
    let flag : bool ~ Bernoulli::new(if value > 0.0 { 0.8 } else { 0.2 });

    observe flag;
    query coin;
    query value;
    query doubled;
    query positive_part;
}

// Observed arrays whose undefined cells are marked unknown.  Cell 1 of `x`
// (stochastic) and of `shown` (deterministic) is undefined in every world.
make_model! {
    name masked;
    use ferric::distributions::Bernoulli;
    use ferric::distributions::Beta;

    const len : u64;

    let p : f64 ~ Beta::new(2.0, 2.0);
    let x[i of len] : bool ~ if i == 1 { None } else { Bernoulli::new(p) };
    let label[i of len] : i64 = if i == 1 { None } else { i as i64 * 10 };

    observe x;
    query p;
    query label;
}

make_model! {
    name masked_det;
    use ferric::distributions::Bernoulli;

    const len : u64;

    let coin[i of len] : bool ~ Bernoulli::new(0.5);
    let shown[i of len] : bool = if i == 1 { None } else { coin[i] };

    observe shown;
    query coin;
}

type R = rand::rngs::ThreadRng;

const MAX: u64 = 4;
const OBS: [bool; 3] = [true, true, false];
const NUM_SAMPLES: usize = 100_000;

fn urn_model() -> urn::Model {
    urn::Model {
        max_marbles: MAX,
        draws: OBS.len() as u64,
        observed_blue: OBS.iter().map(|&b| Some(b)).collect(),
    }
}

fn bernoulli_log_prob(p: f64, value: bool) -> f64 {
    <Bernoulli as Distribution<R>>::log_prob(&Bernoulli::new(p).unwrap(), &value)
}

/// Exact P(n | observed_blue).  With n = 0 the observed draws are undefined,
/// so that world has probability zero.
fn exact_posterior() -> Vec<f64> {
    let prior = Poisson::new(2.0).unwrap();
    let joint: Vec<f64> = (0..=MAX)
        .map(|n| {
            if n == 0 {
                return 0.0;
            }
            let prior_n = <Poisson as Distribution<R>>::log_prob(&prior, &n).exp();
            let likelihood: f64 = (0..(1u32 << n))
                .map(|mask| {
                    let mut l = 0.5f64.powi(n as i32);
                    for &obs in OBS.iter() {
                        let per_draw: f64 = (0..n)
                            .map(|k| {
                                let p_blue = if (mask >> k) & 1 == 1 { 0.9 } else { 0.1 };
                                if obs { p_blue } else { 1.0 - p_blue }
                            })
                            .sum();
                        l *= per_draw / n as f64;
                    }
                    l
                })
                .sum();
            // The `max` truncation renormalises the prior; it cancels here.
            prior_n * likelihood
        })
        .collect();
    let z: f64 = joint.iter().sum();
    joint.iter().map(|j| j / z).collect()
}

/// Weighted P(n = k) from (n, log weight) pairs.
fn posterior_estimate(samples: impl Iterator<Item = (u64, f64)>) -> Vec<f64> {
    let (ns, log_weights): (Vec<u64>, Vec<f64>) = samples.unzip();
    let max_lw = log_weights
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut probs = vec![0.0; MAX as usize + 1];
    for (&n, &lw) in ns.iter().zip(&log_weights) {
        probs[n as usize] += (lw - max_lw).exp();
    }
    let z: f64 = probs.iter().sum();
    probs.iter_mut().for_each(|p| *p /= z);
    probs
}

fn assert_matches_exact(label: &str, probs: &[f64]) {
    let exact = exact_posterior();
    println!("{label}: estimate {probs:.4?}, exact {exact:.4?}");
    assert_eq!(
        probs[0], 0.0,
        "{label}: a world with no marbles must be rejected"
    );
    for (k, (p_est, p_exact)) in probs.iter().zip(&exact).enumerate() {
        assert!(
            (p_est - p_exact).abs() < 0.02,
            "{label}: P(n = {k}) = {p_est} but exact is {p_exact}"
        );
    }
}

#[test]
fn rejection_sampling_rejects_undefined_observations() {
    let probs = posterior_estimate(
        urn_model()
            .sample_iter()
            .take(NUM_SAMPLES / 4)
            .map(|s| (s.n, 0.0)),
    );
    assert_matches_exact("rejection", &probs);
}

#[test]
fn likelihood_weighting_rejects_undefined_observations() {
    let probs = posterior_estimate(
        urn_model()
            .weighted_sample_iter()
            .take(NUM_SAMPLES)
            .map(|s| (s.sample.n, s.log_weight)),
    );
    assert_matches_exact("likelihood weighting", &probs);
}

/// Proposes the count (uniform over 0..=max) and exactly that many colours,
/// leaving the draws to the prior.  With n = 0 the draws are undefined and the
/// world gets zero weight.
struct ProposeCountAndCells;

impl urn::Proposer<R> for ProposeCountAndCells {
    fn new(_data: &urn::ObservedData) -> Self {
        ProposeCountAndCells
    }

    fn propose(&mut self, rng: &mut R) -> urn::Proposal {
        let n = rng.gen_range(0..=MAX);
        let mut log_prob = -((MAX + 1) as f64).ln();
        let mut cells = Vec::new();
        for _ in 0..n {
            let blue = rng.gen_bool(0.7);
            log_prob += bernoulli_log_prob(0.7, blue);
            cells.push(Some(blue));
        }
        let mut proposal = urn::Proposal::new(log_prob);
        proposal.n = Some(n);
        proposal.true_blue = cells;
        proposal
    }
}

#[test]
fn importance_sampling_rejects_undefined_observations() {
    let probs = posterior_estimate(
        urn_model()
            .importance_sampler::<ProposeCountAndCells>()
            .take(NUM_SAMPLES)
            .map(|s| (s.sample.n, s.log_weight)),
    );
    assert_matches_exact("importance sampling", &probs);
}

/// Gives the draws values even when there are no marbles.
struct ProposeDrawsFromEmptyUrn;

impl urn::Proposer<R> for ProposeDrawsFromEmptyUrn {
    fn new(_data: &urn::ObservedData) -> Self {
        ProposeDrawsFromEmptyUrn
    }

    fn propose(&mut self, _rng: &mut R) -> urn::Proposal {
        let mut proposal = urn::Proposal::new(0.0);
        proposal.n = Some(0);
        proposal.draw = vec![Some(0); OBS.len()];
        proposal
    }
}

#[test]
#[should_panic(
    expected = "Ferric proposal gives `draw[0]` a value, but it is undefined in this world"
)]
fn proposing_a_value_for_an_undefined_variable_panics() {
    for _ in urn_model()
        .importance_sampler::<ProposeDrawsFromEmptyUrn>()
        .take(1)
    {}
}

/// Proposes more marble colours than there are marbles.
struct ProposeTooManyCells;

impl urn::Proposer<R> for ProposeTooManyCells {
    fn new(_data: &urn::ObservedData) -> Self {
        ProposeTooManyCells
    }

    fn propose(&mut self, _rng: &mut R) -> urn::Proposal {
        let mut proposal = urn::Proposal::new(0.0);
        proposal.n = Some(1);
        proposal.true_blue = vec![Some(true); 3];
        proposal
    }
}

#[test]
#[should_panic(
    expected = "Ferric proposal gives `true_blue[1]` a value, but that cell does not exist in this world: index `marble` must be below `n` = 1"
)]
fn proposing_cells_past_the_count_panics() {
    for _ in urn_model()
        .importance_sampler::<ProposeTooManyCells>()
        .take(1)
    {}
}

#[test]
fn indexed_queries_return_none_for_undefined_cells() {
    let model = urn_prior::Model { draws: 2 };
    let mut empty = 0;
    for sample in model.sample_iter().take(2_000) {
        let draw: Vec<Option<i64>> = sample.draw;
        let shifted: Vec<Option<i64>> = sample.shifted;
        assert_eq!(draw.len(), 2);
        for (d, s) in draw.iter().zip(&shifted) {
            match d {
                None => {
                    assert_eq!(sample.n, 0);
                    assert_eq!(*s, None);
                }
                Some(value) => {
                    assert!(sample.n > 0 && *value >= 0 && (*value as u64) < sample.n);
                    assert_eq!(*s, Some(value + 100));
                }
            }
        }
        // A whole-array read is undefined if any cell is.
        let last: Option<u64> = sample.last_marble_draws;
        if sample.n == 0 {
            empty += 1;
            assert_eq!(last, None);
        } else {
            let expected = draw
                .iter()
                .filter(|d| d.unwrap() as u64 == sample.n - 1)
                .count();
            assert_eq!(last, Some(expected as u64));
        }
    }
    // P(n = 0) is about 0.38 for Poisson(1) truncated at 3.
    assert!(empty > 500 && empty < 1_000, "empty urns: {empty}");
}

#[test]
fn scalar_undefined_values_propagate_and_cannot_be_observed() {
    let model = scalar::Model { flag: true };
    // `flag` reads `value`, so it is undefined whenever `coin` is true, and
    // an observed variable is never undefined.
    for sample in model.sample_iter().take(2_000) {
        assert!(!sample.coin);
        let value: Option<f64> = sample.value;
        let doubled: Option<f64> = sample.doubled;
        assert_eq!(doubled, value.map(|v| v * 2.0));
        assert!(value.is_some());
    }
    for weighted in model.weighted_sample_iter().take(2_000) {
        if weighted.sample.coin {
            assert_eq!(weighted.log_weight, f64::NEG_INFINITY);
            assert_eq!(weighted.sample.value, None);
            assert_eq!(weighted.sample.doubled, None);
        } else {
            assert!(weighted.log_weight.is_finite());
        }
    }
}

#[test]
fn debug_trace_reports_undefined_observations() {
    // The traced sampler prints its terms; with n = 0 proposed about one time
    // in five, a few traced worlds exercise the undefined branch.
    for weighted in urn_model()
        .importance_sampler_debug::<ProposeCountAndCells>(20)
        .take(20)
    {
        if weighted.sample.n == 0 {
            assert_eq!(weighted.log_weight, f64::NEG_INFINITY);
        }
    }
}

#[test]
fn no_marbles_has_prior_mass_but_no_posterior_mass() {
    // With nothing observed, worlds with no marbles are common: P(n = 0) is
    // about 0.14 for Poisson(2) truncated at 4.
    let prior = urn::Model {
        max_marbles: MAX,
        draws: 0,
        observed_blue: vec![],
    };
    let prior_empty = prior
        .sample_iter()
        .take(20_000)
        .filter(|s| s.n == 0)
        .count();
    assert!(
        (2_400..3_300).contains(&prior_empty),
        "prior P(n = 0) * 20000 = {prior_empty}"
    );

    // Observing the colour of draw[0], which exists only when n > 0, leaves
    // n = 0 no posterior mass.
    let posterior = urn::Model {
        max_marbles: MAX,
        draws: 1,
        observed_blue: vec![Some(true)],
    };
    let posterior_empty = posterior
        .sample_iter()
        .take(20_000)
        .filter(|s| s.n == 0)
        .count();
    assert_eq!(posterior_empty, 0);
}

#[test]
fn deterministic_none_makes_a_scalar_undefined() {
    let model = scalar::Model { flag: true };
    let mut positive = 0;
    for sample in model.sample_iter().take(2_000) {
        let value = sample.value.expect("observed flag needs value defined");
        let positive_part: Option<f64> = sample.positive_part;
        if value > 0.0 {
            assert_eq!(positive_part, Some(value));
            positive += 1;
        } else {
            assert_eq!(positive_part, None);
        }
    }
    assert!(positive > 0 && positive < 2_000);
}

#[test]
fn observed_arrays_may_leave_undefined_cells_unknown() {
    // x[1] is undefined and marked None (unknown), so it is simply skipped:
    // the posterior of p is Beta(2 + 2, 2 + 0), with mean 2/3.
    let model = masked::Model {
        len: 3,
        x: vec![Some(true), None, Some(true)],
    };
    let samples: Vec<f64> = model.sample_iter().take(40_000).map(|s| s.p).collect();
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    assert!((mean - 2.0 / 3.0).abs() < 0.01, "rejection mean {mean}");

    let (values, log_weights): (Vec<f64>, Vec<f64>) = model
        .weighted_sample_iter()
        .take(40_000)
        .map(|w| (w.sample.p, w.log_weight))
        .unzip();
    assert!(log_weights.iter().all(|lw| lw.is_finite()));
    let mean = ferric::weighted_mean(&values, &log_weights);
    assert!((mean - 2.0 / 3.0).abs() < 0.01, "weighted mean {mean}");

    let label: Vec<Option<i64>> = model.sample_iter().next().unwrap().label;
    assert_eq!(label, vec![Some(0), None, Some(20)]);
}

#[test]
fn observing_an_undefined_cell_rejects_every_world() {
    let model = masked::Model {
        len: 3,
        x: vec![Some(true), Some(true), Some(true)],
    };
    assert!(
        model
            .weighted_sample_iter()
            .take(1_000)
            .all(|w| w.log_weight == f64::NEG_INFINITY)
    );
}

#[test]
fn observed_deterministic_arrays_may_leave_undefined_cells_unknown() {
    let model = masked_det::Model {
        len: 3,
        shown: vec![Some(true), None, Some(false)],
    };
    let mut heads_1 = 0;
    for sample in model.sample_iter().take(4_000) {
        assert!(sample.coin[0]);
        assert!(!sample.coin[2]);
        if sample.coin[1] {
            heads_1 += 1;
        }
    }
    // coin[1] is unconstrained.
    assert!((1_700..2_300).contains(&heads_1), "heads at 1: {heads_1}");
}
