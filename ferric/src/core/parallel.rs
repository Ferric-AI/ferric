// Copyright 2022 The Ferric AI Project Developers

//! Drawing independent samples on several threads.
//!
//! Rejection sampling, likelihood weighting and importance sampling draw
//! independent samples, so a parallel sampler gives each thread its own world
//! and random number generator and hands the samples to the caller as the
//! threads finish them.  Constants and observations are shared by the
//! threads, not copied.

use std::any::Any;
use std::num::NonZeroUsize;
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// The worker threads that [`Samples::parallelism`] asks for: one per
/// available core for `0`, and `n` threads otherwise.
fn num_threads(parallelism: usize) -> usize {
    match parallelism {
        0 => std::thread::available_parallelism()
            .map(NonZeroUsize::get)
            .unwrap_or(1),
        n => n,
    }
}

/// An iterator of samples, drawn on the calling thread or by worker threads.
///
/// Rejection sampling, likelihood weighting and importance sampling each
/// return one.  By default each
/// [`Iterator::next`] draws one sample on the calling thread; call
/// [`Samples::parallelism`] before taking any samples to draw them on worker
/// threads instead.  In parallel, the worker threads draw samples ahead of the
/// caller, so they are ready when [`Iterator::next`] asks for them: the
/// samples come in the order they are finished, at most one per thread is
/// drawn ahead of those taken, and dropping the iterator stops the threads
/// once their current sample is done.  A panic on a worker thread is resumed
/// on the caller's thread.
pub struct Samples<I: Iterator> {
    state: State<I>,
}

type Start<I> = Box<dyn FnOnce(Option<usize>) -> Samples<I>>;

enum State<I: Iterator> {
    /// Nothing drawn yet: `start` builds the sampler for `threads`.
    Pending {
        threads: Option<usize>,
        start: Start<I>,
    },
    Starting,
    Sequential(I),
    Parallel(ParallelSamples<I::Item>),
}

impl<I: Iterator> Samples<I> {
    /// Samples from the sampler that `start` builds on the first
    /// [`Iterator::next`]: on the calling thread when it is given `None`, or
    /// on that many worker threads.
    #[doc(hidden)]
    pub fn lazy(start: impl FnOnce(Option<usize>) -> Samples<I> + 'static) -> Self {
        Samples {
            state: State::Pending {
                threads: None,
                start: Box::new(start),
            },
        }
    }

    /// Samples drawn by `iter` on the calling thread.
    #[doc(hidden)]
    pub fn sequential(iter: I) -> Self {
        Samples {
            state: State::Sequential(iter),
        }
    }

    /// Samples drawn by `num_threads` worker threads.
    ///
    /// `make_state` runs on the calling thread, once per thread, and builds
    /// the state that thread starts from.  On the thread, `start` turns that
    /// state into a sampler, and `draw` draws one sample from it whenever a
    /// permit allows.
    #[doc(hidden)]
    pub fn parallel<S, W>(
        num_threads: usize,
        make_state: impl FnMut() -> S,
        start: impl Fn(S) -> W + Send + Sync + 'static,
        draw: impl Fn(&mut W) -> I::Item + Send + Sync + 'static,
    ) -> Self
    where
        S: Send + 'static,
        I::Item: Send + 'static,
    {
        Samples {
            state: State::Parallel(ParallelSamples::new(num_threads, make_state, start, draw)),
        }
    }

    /// Draws the samples on worker threads instead of the calling thread:
    /// one per core for `0`, or `n` threads.
    ///
    /// The constants and observations are copied out of the model once and
    /// shared by every thread, and so is an importance sampler's one
    /// proposer.
    ///
    /// ```ignore
    /// let samples = model.weighted_sample_iter().parallelism(0).take(10_000);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if samples were already taken, or if the sampler only draws on
    /// the calling thread, such as `importance_sample_iter_debug`.
    #[must_use]
    pub fn parallelism(mut self, parallelism: usize) -> Self {
        match &mut self.state {
            State::Pending { threads, .. } => *threads = Some(num_threads(parallelism)),
            _ => panic!(
                "parallelism must be set before any sample is taken, \
                 on a sampler that can draw on worker threads"
            ),
        }
        self
    }
}

impl<I: Iterator> Iterator for Samples<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        if matches!(self.state, State::Pending { .. }) {
            let State::Pending { threads, start } =
                std::mem::replace(&mut self.state, State::Starting)
            else {
                unreachable!()
            };
            *self = start(threads);
        }
        match &mut self.state {
            State::Sequential(iter) => iter.next(),
            State::Parallel(parallel) => Some(parallel.next_sample()),
            State::Pending { .. } | State::Starting => {
                unreachable!("a sampler started as another lazy sampler")
            }
        }
    }
}

/// A counting semaphore of samples the workers may draw, with a flag that
/// tells them to stop.
struct Permits {
    state: Mutex<PermitState>,
    changed: Condvar,
}

struct PermitState {
    available: usize,
    stopped: bool,
}

impl Permits {
    /// Waits for a permit and takes it, or returns `false` once stopped.
    fn acquire(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.stopped {
                return false;
            }
            if state.available > 0 {
                state.available -= 1;
                return true;
            }
            state = self.changed.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn release(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.available += 1;
        self.changed.notify_one();
    }

    fn stop(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.stopped = true;
        self.changed.notify_all();
    }
}

type Panic = Box<dyn Any + Send>;

struct ParallelSamples<T> {
    permits: Arc<Permits>,
    receiver: Receiver<Result<T, Panic>>,
    workers: Vec<JoinHandle<()>>,
}

impl<T: Send + 'static> ParallelSamples<T> {
    fn new<S, W>(
        num_threads: usize,
        mut make_state: impl FnMut() -> S,
        start: impl Fn(S) -> W + Send + Sync + 'static,
        draw: impl Fn(&mut W) -> T + Send + Sync + 'static,
    ) -> Self
    where
        S: Send + 'static,
    {
        let num_threads = num_threads.max(1);
        // Each thread may draw one sample ahead of the caller, so every
        // thread has work while the caller uses the last sample.
        let permits = Arc::new(Permits {
            state: Mutex::new(PermitState {
                available: num_threads,
                stopped: false,
            }),
            changed: Condvar::new(),
        });
        let (sender, receiver) = mpsc::channel();
        let start = Arc::new(start);
        let draw = Arc::new(draw);
        let workers = (0..num_threads)
            .map(|_| {
                let state = make_state();
                let (permits, sender) = (Arc::clone(&permits), sender.clone());
                let (start, draw) = (Arc::clone(&start), Arc::clone(&draw));
                std::thread::spawn(move || {
                    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut sampler = start(state);
                        while permits.acquire() {
                            if sender.send(Ok(draw(&mut sampler))).is_err() {
                                return;
                            }
                        }
                    }));
                    if let Err(panic) = run {
                        let _ = sender.send(Err(panic));
                    }
                })
            })
            .collect();
        ParallelSamples {
            permits,
            receiver,
            workers,
        }
    }
}

impl<T> ParallelSamples<T> {
    fn next_sample(&mut self) -> T {
        // Taking a sample lets the workers draw one more.
        self.permits.release();
        match self.receiver.recv() {
            Ok(Ok(sample)) => sample,
            Ok(Err(panic)) => {
                self.permits.stop();
                std::panic::resume_unwind(panic)
            }
            Err(_) => unreachable!("a sampling thread stopped without a panic"),
        }
    }
}

impl<T> Drop for ParallelSamples<T> {
    fn drop(&mut self) {
        self.permits.stop();
        for worker in self.workers.drain(..) {
            // A worker's panic was sent to the caller, or no sample was
            // asked for after it.
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn counting(
        num_threads: usize,
        drawn: Arc<AtomicUsize>,
    ) -> Samples<std::iter::Empty<std::thread::ThreadId>> {
        Samples::parallel(
            num_threads,
            || Arc::clone(&drawn),
            |drawn| drawn,
            |drawn| {
                drawn.fetch_add(1, Ordering::SeqCst);
                std::thread::current().id()
            },
        )
    }

    #[test]
    fn parallelism_picks_the_threads() {
        assert!(num_threads(0) >= 1);
        assert_eq!(num_threads(3), 3);
    }

    #[test]
    fn lazy_samples_start_on_the_threads_asked_for() {
        let start = |threads: Option<usize>| match threads {
            None => Samples::sequential(std::iter::repeat(0)),
            Some(n) => Samples::parallel(n, || n, |n| n, |&mut n| n),
        };
        assert_eq!(Samples::lazy(start).next(), Some(0));
        assert_eq!(Samples::lazy(start).parallelism(3).next(), Some(3));
    }

    #[test]
    #[should_panic(expected = "before any sample is taken")]
    fn parallelism_after_a_sample_panics() {
        let mut samples = Samples::lazy(|_| Samples::sequential(0..));
        samples.next();
        let _ = samples.parallelism(2);
    }

    #[test]
    fn sequential_samples_come_from_the_iterator() {
        let samples: Vec<_> = Samples::sequential(0..).take(3).collect();
        assert_eq!(samples, vec![0, 1, 2]);
    }

    #[test]
    fn workers_draw_at_most_one_sample_each_ahead() {
        let drawn = Arc::new(AtomicUsize::new(0));
        let samples: Vec<_> = counting(4, Arc::clone(&drawn)).take(100).collect();
        assert_eq!(samples.len(), 100);
        // Dropping the iterator waits for the workers, so the count is final.
        let drawn = drawn.load(Ordering::SeqCst);
        assert!((100..=104).contains(&drawn), "drew {drawn} for 100");
    }

    #[test]
    fn nothing_is_drawn_ahead_of_the_permits() {
        let drawn = Arc::new(AtomicUsize::new(0));
        let samples = counting(3, Arc::clone(&drawn));
        std::thread::sleep(std::time::Duration::from_millis(50));
        drop(samples);
        assert!(drawn.load(Ordering::SeqCst) <= 3);
    }

    #[test]
    fn samples_are_drawn_on_worker_threads() {
        let started = Arc::new(Mutex::new(HashSet::new()));
        let record = Arc::clone(&started);
        let ids: Vec<_> = Samples::<std::iter::Empty<_>>::parallel(
            4,
            || Arc::clone(&record),
            |record| {
                record.lock().unwrap().insert(std::thread::current().id());
            },
            |_| std::thread::current().id(),
        )
        .take(20)
        .collect();
        let started = started.lock().unwrap();
        assert_eq!(started.len(), 4, "each thread starts its own sampler");
        assert!(!started.contains(&std::thread::current().id()));
        assert!(ids.iter().all(|id| started.contains(id)));
    }

    #[test]
    fn a_slow_thread_draws_fewer_samples() {
        let first = Arc::new(AtomicUsize::new(0));
        let slow_draws = Samples::<std::iter::Empty<bool>>::parallel(
            2,
            || Arc::clone(&first),
            |first| first.fetch_add(1, Ordering::SeqCst) == 0,
            |&mut slow| {
                if slow {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                slow
            },
        )
        .take(400)
        .filter(|&slow| slow)
        .count();
        assert!(slow_draws < 100, "the slow thread drew {slow_draws} of 400");
    }

    #[test]
    #[should_panic(expected = "boom")]
    fn panics_reach_the_caller() {
        Samples::<std::iter::Empty<()>>::parallel(2, || (), |()| (), |_| panic!("boom"))
            .take(4)
            .for_each(drop);
    }
}
