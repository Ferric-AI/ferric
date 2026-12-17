// Copyright 2022 The Ferric AI Project Developers
// Evaluation suite: how parallel sampling scales with the number of threads
// on a large Dawid-Skene model (20 annotators, 2,000 items, 3 labels per
// item, so 6,000 observed labels).  Times rejection sampling, likelihood
// weighting and importance sampling with the EM sweep proposer on the
// calling thread and on 1, 2, 4, ... worker threads up to the number of
// cores, and prints the speedup over the calling thread.  Rejection sampling
// observes only the first few labels, or it would never accept a sample, but
// it still simulates every label.
//
// The weighted samplers should scale close to linearly up to the number of
// performance cores.  Rejection sampling here scales less well: every trial
// rebuilds the caches of the 6,000 labels and 2,000 true labels, and large
// allocations go through locks shared by every thread (the macOS allocator
// barely scales them at all).
//
// Too slow for CI, so the test is ignored by `cargo test` and run with:
//
//   cargo eval

#[path = "../examples/dawid_skene.rs"]
#[allow(dead_code)]
mod example;

use example::{DawidSkeneProposer, Hyperparameters};
use std::time::Instant;

/// The fastest of three runs, in seconds.
fn best_of_three(mut run: impl FnMut() -> usize, num_samples: usize) -> f64 {
    (0..3)
        .map(|_| {
            let started = Instant::now();
            assert_eq!(run(), num_samples);
            started.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
#[ignore = "evaluation suite; run with `cargo eval`"]
fn parallel_sampling_scales_with_threads() {
    let dataset = example::simulate(1, Hyperparameters::default(), 20, 2_000, 3);
    let model = dataset.model();
    let mut few_observed = dataset.model();
    for label in few_observed.label.iter_mut().skip(3) {
        *label = None;
    }

    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    // `None` samples on the calling thread; the rest are numbers of worker
    // threads.
    let mut parallelisms: Vec<Option<usize>> = vec![None];
    parallelisms.extend(
        std::iter::successors(Some(1), |n| Some(n * 2))
            .take_while(|&n| n < cores)
            .map(Some),
    );
    parallelisms.push(Some(cores));

    /// Draws `n` samples on the calling thread or on worker threads.
    fn draw<I: Iterator>(samples: ferric::Samples<I>, threads: Option<usize>, n: usize) -> usize {
        match threads {
            None => samples.take(n).count(),
            Some(threads) => samples.parallelism(threads).take(n).count(),
        }
    }

    type Sampler<'a> = Box<dyn Fn(Option<usize>, usize) -> usize + 'a>;
    // Name, number of samples, whether two threads must nearly halve the
    // time, and the sampler.
    let samplers: [(&str, usize, bool, Sampler); 3] = [
        (
            "rejection",
            1_000,
            false,
            Box::new(|threads, n| draw(few_observed.sample_iter(), threads, n)),
        ),
        (
            "likelihood weighting",
            8_000,
            true,
            Box::new(|threads, n| draw(model.weighted_sample_iter(), threads, n)),
        ),
        (
            "IS, EM sweep",
            2_000,
            true,
            Box::new(|threads, n| {
                draw(model.importance_sampler::<DawidSkeneProposer>(), threads, n)
            }),
        ),
    ];

    println!(
        "Dawid-Skene, {} items, {} labels, {cores} cores: seconds (speedup over the calling thread)",
        dataset.num_items,
        dataset.label.len()
    );
    print!("  {:22} {:>8}", "", "samples");
    for &parallelism in &parallelisms {
        let label = match parallelism {
            None => "calling thread".to_string(),
            Some(1) => "1 thread".to_string(),
            Some(n) => format!("{n} threads"),
        };
        print!(" {label:>16}");
    }
    println!();
    for (name, num_samples, check_scaling, sample) in &samplers {
        // Warm up: the first run pays for page faults and lazy setup.
        sample(None, num_samples / 10);
        print!("  {name:22} {num_samples:>8}");
        let mut sequential = 0.0;
        for &parallelism in &parallelisms {
            let seconds = best_of_three(|| sample(parallelism, *num_samples), *num_samples);
            if parallelism.is_none() {
                sequential = seconds;
            }
            let speedup = sequential / seconds;
            print!(" {:>16}", format!("{seconds:.3} ({speedup:.2}x)"));
            // A loose check, since the machine may be busy: two threads
            // should come close to halving the time.
            if *check_scaling && parallelism == Some(2) {
                assert!(speedup > 1.5, "{name}: two threads give {speedup:.2}x");
            }
        }
        println!();
    }
}
