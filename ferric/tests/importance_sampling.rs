// Copyright 2022 The Ferric AI Project Developers
use ferric::distributions::{Distribution, Normal};
use ferric::make_model;

#[test]
fn scalar_importance_sampler_uses_user_proposal() {
    make_model! {
        name scalar_importance;
        use ferric::distributions::Normal;

        let a : f64 ~ Normal::new(0.0, 1.0);
        let b : f64 ~ Normal::new(5.0 * a, 3.0);

        observe b;
        query a;
    };

    struct ProposalFromObservation {
        proposal_dist: Normal,
    }

    impl scalar_importance::Proposer<rand::rngs::ThreadRng> for ProposalFromObservation {
        fn new(data: &scalar_importance::ObservedData) -> Self {
            Self {
                proposal_dist: Normal::new(data.b / 5.0, 4.0).unwrap(),
            }
        }

        fn propose(&mut self, rng: &mut rand::rngs::ThreadRng) -> scalar_importance::Proposal {
            let a = self.proposal_dist.sample(rng);
            let log_prob =
                <Normal as Distribution<rand::rngs::ThreadRng>>::log_prob(&self.proposal_dist, &a);
            let mut proposal = scalar_importance::Proposal::new(log_prob);
            proposal.a = Some(a);
            proposal
        }
    }

    let model = scalar_importance::Model { b: 20.0 };
    let num_samples = 100000;
    let mut values = Vec::with_capacity(num_samples);
    let mut log_weights = Vec::with_capacity(num_samples);

    for ws in model
        .importance_sampler::<ProposalFromObservation>()
        .take(num_samples)
    {
        values.push(ws.sample.a);
        log_weights.push(ws.log_weight);
    }

    let post_mean = ferric::weighted_mean(&values, &log_weights);
    let post_std = ferric::weighted_std(&values, &log_weights);
    let effective_sample_size = ferric::effective_sample_size(&log_weights);

    // A ~ N(0, 1), B | A ~ N(5A, 3^2), observed B = 20.
    // Gaussian conditioning gives:
    //   Var(A | B) = 1 / (1 / 1^2 + 5^2 / 3^2) = 9 / 34
    //   E(A | B)  = Var(A | B) * (5 * 20 / 3^2) = 100 / 34
    let expected_mean = 100.0 / 34.0;
    let expected_std = (9.0f64 / 34.0).sqrt();

    assert!(
        (post_mean - expected_mean).abs() < 0.08,
        "posterior mean {post_mean} not close to {expected_mean}"
    );
    assert!(
        (post_std - expected_std).abs() < 0.08,
        "posterior std {post_std} not close to {expected_std}"
    );
    assert!(effective_sample_size > 1.0);
    assert!(effective_sample_size <= num_samples as f64);
}

#[test]
fn indexed_deterministic_observation_filters_user_proposal() {
    make_model! {
        name indexed_deterministic_importance;
        use ferric::distributions::Bernoulli;

        const n : u64;
        let latent[i of n] : bool ~ Bernoulli::new(0.5);
        let copied[i of n] : bool = latent[i];

        observe copied;
        query latent;
    };

    struct MatchingProposal {
        proposal: Vec<Option<bool>>,
    }

    impl indexed_deterministic_importance::Proposer<rand::rngs::ThreadRng> for MatchingProposal {
        fn new(data: &indexed_deterministic_importance::ObservedData) -> Self {
            Self {
                proposal: data
                    .copied
                    .iter()
                    .map(|observed| Some(observed.unwrap_or(true)))
                    .collect(),
            }
        }

        fn propose(
            &mut self,
            _rng: &mut rand::rngs::ThreadRng,
        ) -> indexed_deterministic_importance::Proposal {
            let mut proposal = indexed_deterministic_importance::Proposal::new(0.0);
            proposal.latent = self.proposal.clone();
            proposal
        }
    }

    let model = indexed_deterministic_importance::Model {
        n: 3,
        copied: vec![Some(true), None, Some(false)],
    };

    let sample = model
        .importance_sampler::<MatchingProposal>()
        .next()
        .unwrap();

    assert_eq!(sample.sample.latent, vec![true, true, false]);
    assert!(sample.log_weight.is_finite());
}

#[test]
fn proposed_values_are_used_whenever_a_variable_is_evaluated() {
    make_model! {
        name lazy_proposal;
        use ferric::distributions::Bernoulli;
        use ferric::distributions::Poisson;

        let n : u64 ~ Poisson::new(2.0) max 6;
        let colours[i of n] : bool ~ Bernoulli::new(0.5);
        let blue_count : u64 = colours.iter().filter(|&&blue| blue).count() as u64;

        query n;
        query colours;
        query blue_count;
    };

    // Proposes the count and every colour but one.  Evaluating any variable
    // uses its proposed value, so it does not matter whether `n` or a colour
    // is evaluated first; the unproposed colour is drawn from its prior.
    struct ProposeFourColours;

    impl lazy_proposal::Proposer<rand::rngs::ThreadRng> for ProposeFourColours {
        fn new(_data: &lazy_proposal::ObservedData) -> Self {
            ProposeFourColours
        }

        fn propose(&mut self, _rng: &mut rand::rngs::ThreadRng) -> lazy_proposal::Proposal {
            let mut proposal = lazy_proposal::Proposal::new(0.0);
            proposal.n = Some(4);
            proposal.colours = vec![Some(true), Some(true), None, Some(true)];
            proposal
        }
    }

    // log p(n = 4) under Poisson(2) truncated to n <= 6, plus log 0.5 for
    // each proposed colour.
    let poisson_pmf =
        |k: u64| (-2.0f64).exp() * 2.0f64.powi(k as i32) / (1..=k).product::<u64>() as f64;
    let truncated_mass: f64 = (0..=6).map(poisson_pmf).sum();
    let expected_log_weight = (poisson_pmf(4) / truncated_mass).ln() + 3.0 * 0.5f64.ln();
    let model = lazy_proposal::Model {};
    for ws in model.importance_sampler::<ProposeFourColours>().take(200) {
        let sample = ws.sample;
        assert_eq!(sample.n, 4);
        assert_eq!(sample.colours.len(), 4);
        assert!(sample.colours[0] && sample.colours[1] && sample.colours[3]);
        assert_eq!(sample.blue_count, 3 + sample.colours[2] as u64);
        assert!((ws.log_weight - expected_log_weight).abs() < 1e-9);
    }
}
