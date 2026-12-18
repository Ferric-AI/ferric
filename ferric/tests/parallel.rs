// Copyright 2022 The Ferric AI Project Developers
// Parallel rejection sampling, likelihood weighting and importance sampling
// against the exact posterior, and a check that a parallel run shares the
// model's constants among its threads instead of copying them.

use ferric::distributions::{Bernoulli, Distribution};
use ferric::make_model;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

make_model! {
    name coin;
    use ferric::distributions::Bernoulli;

    const num_flips : u64;

    let fair : bool ~ Bernoulli::new(0.5);
    let flip[f of num_flips] : bool ~ if fair {
        Bernoulli::new(0.5)
    } else {
        Bernoulli::new(0.8)
    };

    observe flip;
    query fair;
}

fn model() -> coin::Model {
    coin::Model {
        num_flips: 6,
        flip: [true, true, true, true, true, false]
            .into_iter()
            .map(Some)
            .collect(),
    }
}

/// P(fair | five heads and one tail).
fn exact_prob_fair() -> f64 {
    let fair = 0.5f64.powi(6);
    let biased = 0.8f64.powi(5) * 0.2;
    fair / (fair + biased)
}

fn weighted_prob_fair(samples: &[coin::WeightedSample]) -> f64 {
    let values: Vec<f64> = samples.iter().map(|s| s.sample.fair as u8 as f64).collect();
    let log_weights: Vec<f64> = samples.iter().map(|s| s.log_weight).collect();
    ferric::weighted_mean(&values, &log_weights)
}

/// Proposes `fair` with probability 0.3, far from its prior, so the weights
/// must correct for the proposal.
struct SkewedProposer;

impl coin::Proposer<ferric::SampleRng> for SkewedProposer {
    fn new(_data: &coin::ObservedData) -> Self {
        SkewedProposer
    }

    fn propose(&self, rng: &mut ferric::SampleRng) -> coin::Proposal {
        let dist = Bernoulli::new(0.3).unwrap();
        let fair = dist.sample(rng);
        let mut proposal = coin::Proposal::new(
            <Bernoulli as Distribution<ferric::SampleRng>>::log_prob(&dist, &fair),
        );
        proposal.fair = Some(fair);
        proposal
    }
}

fn assert_near_exact(prob_fair: f64) {
    assert!(
        (prob_fair - exact_prob_fair()).abs() < 0.02,
        "P(fair) {prob_fair}, exact {}",
        exact_prob_fair()
    );
}

#[test]
fn parallel_rejection_sampling_matches_exact_posterior() {
    let num_samples = 20_000;
    let fair = model()
        .sample_iter()
        .parallelism(4)
        .take(num_samples)
        .filter(|s| s.fair)
        .count();
    assert_near_exact(fair as f64 / num_samples as f64);
}

#[test]
fn parallel_likelihood_weighting_matches_exact_posterior() {
    let samples: Vec<_> = model()
        .weighted_sample_iter()
        .parallelism(4)
        .take(20_000)
        .collect();
    assert_eq!(samples.len(), 20_000);
    assert_near_exact(weighted_prob_fair(&samples));
}

#[test]
fn parallel_importance_sampling_matches_exact_posterior() {
    let samples: Vec<_> = model()
        .importance_sampler::<SkewedProposer>()
        .parallelism(4)
        .take(20_000)
        .collect();
    assert_near_exact(weighted_prob_fair(&samples));
}

#[test]
fn every_parallelism_gives_the_samples_asked_for() {
    let model = model();
    assert_eq!(model.sample_iter().take(7).count(), 7);
    assert_eq!(model.weighted_sample_iter().take(13).count(), 13);
    for parallelism in [0, 1, 3] {
        assert_eq!(
            model.sample_iter().parallelism(parallelism).take(7).count(),
            7
        );
        assert_eq!(
            model
                .weighted_sample_iter()
                .parallelism(parallelism)
                .take(13)
                .count(),
            13
        );
        assert_eq!(
            model
                .importance_sampler::<SkewedProposer>()
                .parallelism(parallelism)
                .take(1)
                .count(),
            1
        );
    }
}

#[test]
#[should_panic(expected = "before any sample is taken")]
fn parallelism_on_the_debug_sampler_panics() {
    let _ = model()
        .importance_sampler_debug::<SkewedProposer>(1)
        .parallelism(2);
}

/// A sampler builds one proposer, on the calling thread or on many, and every
/// proposal comes from that one object.
#[test]
fn every_worker_thread_shares_one_proposer() {
    struct CountedProposer;
    static BUILT: AtomicUsize = AtomicUsize::new(0);
    static USED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    impl coin::Proposer<ferric::SampleRng> for CountedProposer {
        fn new(_data: &coin::ObservedData) -> Self {
            BUILT.fetch_add(1, Ordering::SeqCst);
            CountedProposer
        }
        fn propose(&self, _rng: &mut ferric::SampleRng) -> coin::Proposal {
            USED.lock().unwrap().push(self as *const Self as usize);
            coin::Proposal::new(0.0)
        }
    }
    let used_by = |parallelism: Option<usize>| {
        USED.lock().unwrap().clear();
        let sampler = model().importance_sampler::<CountedProposer>();
        let samples = match parallelism {
            None => sampler.take(10).count(),
            Some(n) => sampler.parallelism(n).take(100).count(),
        };
        assert!(samples > 0);
        let mut used = USED.lock().unwrap().clone();
        used.sort();
        used.dedup();
        used.len()
    };
    assert_eq!(used_by(None), 1);
    assert_eq!(BUILT.load(Ordering::SeqCst), 1);
    assert_eq!(used_by(Some(4)), 1, "the workers share one proposer");
    assert_eq!(BUILT.load(Ordering::SeqCst), 2);
}

/// Counts its clones, so a test can see how often a constant is copied.
static CLONES: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, PartialEq)]
pub struct Counted {
    pub prob: f64,
}

impl Clone for Counted {
    fn clone(&self) -> Self {
        CLONES.fetch_add(1, Ordering::SeqCst);
        Counted { prob: self.prob }
    }
}

make_model! {
    name counted;
    use ferric::distributions::Bernoulli;
    use super::Counted;

    const num_flips : u64;
    const bias[num_flips] : Counted;

    let fair : bool ~ Bernoulli::new(0.5);
    let flip[f of num_flips] : bool ~ if fair {
        Bernoulli::new(0.5)
    } else {
        Bernoulli::new(bias[f].prob)
    };

    observe flip;
    query fair;
}

// The only test that clones a `Counted`, so the count is not disturbed by
// tests running at the same time.
#[test]
fn parallel_runs_share_constants_among_threads() {
    let num_flips = 1_000;
    let model = counted::Model {
        num_flips: num_flips as u64,
        bias: (0..num_flips).map(|_| Counted { prob: 0.8 }).collect(),
        flip: vec![Some(true); num_flips],
    };
    let clones_with = |parallelism: Option<usize>| {
        let before = CLONES.load(Ordering::SeqCst);
        let samples = match parallelism {
            None => model.weighted_sample_iter().take(64).count(),
            Some(n) => model.weighted_sample_iter().parallelism(n).take(64).count(),
        };
        assert_eq!(samples, 64);
        CLONES.load(Ordering::SeqCst) - before
    };
    let sequential = clones_with(None);
    assert_eq!(
        sequential, num_flips,
        "a sampler copies the constants out of the model once"
    );
    assert_eq!(
        clones_with(Some(1)),
        sequential,
        "one worker thread uses that copy"
    );
    assert_eq!(
        clones_with(Some(8)),
        sequential,
        "eight worker threads share it"
    );
}

/// A weighted sample as plain values, for comparing runs.
fn key(sample: &coin::WeightedSample) -> (bool, u64) {
    (sample.sample.fair, sample.log_weight.to_bits())
}

/// The same seed gives the same samples in the same order, on the calling
/// thread or on any number of worker threads.
#[test]
fn a_seed_reproduces_rejection_samples() {
    let model = model();
    let run = |threads: Option<usize>| -> Vec<bool> {
        let samples = model.sample_iter().seed(11);
        let samples = match threads {
            Some(n) => samples.parallelism(n),
            None => samples,
        };
        samples.take(300).map(|s| s.fair).collect()
    };
    let sequential = run(None);
    assert_eq!(run(None), sequential);
    assert_eq!(run(Some(1)), sequential);
    assert_eq!(run(Some(4)), sequential);
}

#[test]
fn a_seed_reproduces_weighted_samples() {
    let model = model();
    let run = |threads: Option<usize>| -> Vec<(bool, u64)> {
        let samples = model.weighted_sample_iter().seed(12);
        let samples = match threads {
            Some(n) => samples.parallelism(n),
            None => samples,
        };
        samples.take(300).map(|s| key(&s)).collect()
    };
    let sequential = run(None);
    assert_eq!(run(Some(3)), sequential);
    assert_eq!(run(Some(8)), sequential);
    let other: Vec<_> = model
        .weighted_sample_iter()
        .seed(13)
        .take(300)
        .map(|s| key(&s))
        .collect();
    assert_ne!(other, sequential, "another seed gives other samples");
}

#[test]
fn a_seed_reproduces_importance_samples() {
    let model = model();
    let run = |threads: Option<usize>| -> Vec<(bool, u64)> {
        let samples = model.importance_sampler::<SkewedProposer>().seed(14);
        let samples = match threads {
            Some(n) => samples.parallelism(n),
            None => samples,
        };
        samples.take(300).map(|s| key(&s)).collect()
    };
    let sequential = run(None);
    assert_eq!(run(Some(4)), sequential);
}

/// Unseeded samplers pick a seed of their own each time.
#[test]
fn unseeded_samplers_differ_between_runs() {
    let model = model();
    let run = || -> Vec<(bool, u64)> {
        model
            .weighted_sample_iter()
            .take(64)
            .map(|s| key(&s))
            .collect()
    };
    assert_ne!(run(), run());
}

/// Tracing a sample does not change it, and the trace goes to the writer.
#[test]
fn the_debug_sampler_writes_its_trace_and_draws_the_same_samples() {
    #[derive(Clone, Default)]
    struct Shared(std::sync::Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Shared {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let model = model();
    let out = Shared::default();
    let traced: Vec<_> = model
        .importance_sample_iter_debug_to::<SkewedProposer, _>(2, out.clone())
        .seed(15)
        .take(5)
        .map(|s| key(&s))
        .collect();
    let plain: Vec<_> = model
        .importance_sampler::<SkewedProposer>()
        .seed(15)
        .take(5)
        .map(|s| key(&s))
        .collect();
    assert_eq!(traced, plain);

    let trace = String::from_utf8(out.0.lock().unwrap().clone()).unwrap();
    assert!(
        trace.contains("Ferric importance sample trace #0"),
        "{trace}"
    );
    assert!(
        trace.contains("Ferric importance sample trace #1"),
        "{trace}"
    );
    assert!(!trace.contains("trace #2"), "only two samples are traced");
    assert!(trace.contains("final log_weight"), "{trace}");
}

#[test]
#[should_panic(expected = "before any sample is taken")]
fn parallelism_on_the_debug_sampler_to_a_writer_panics() {
    let _ = model()
        .importance_sample_iter_debug_to::<SkewedProposer, _>(1, std::io::sink())
        .parallelism(2);
}
