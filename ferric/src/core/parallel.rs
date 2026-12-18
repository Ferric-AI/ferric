// Copyright 2022 The Ferric AI Project Developers

//! Drawing independent samples on several threads.
//!
//! Rejection sampling, likelihood weighting and importance sampling draw
//! independent samples, so a parallel sampler gives each thread its own world
//! and random number generator and hands the samples to the caller as the
//! threads finish them.  Constants and observations are shared by the
//! threads, not copied.
//!
//! Every sample has an index, counting from zero, and sample `i` draws all of
//! its randomness from a [`SampleRng`] started for the sampler's seed and
//! index `i`.  So a sample depends only on the seed and its index, not on
//! which thread draws it.  With [`Samples::seed`] the samples also come in
//! index order, so a seed gives the same samples however many threads draw
//! them.

use std::any::Any;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use rand::{RngCore, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

/// The random number generator every sampler draws from.
///
/// It is xoshiro256++, restarted for every sample from the sampler's seed and
/// the sample's index, so each sample has a stream of its own.  Restarting
/// costs a few nanoseconds, so it suits samples that take little time.  A
/// proposer for importance sampling implements `Proposer<SampleRng>`.
#[derive(Clone, Debug)]
pub struct SampleRng {
    seed: u64,
    rng: Xoshiro256PlusPlus,
}

impl SampleRng {
    /// A generator for the samples of a sampler seeded with `seed`, at the
    /// start of sample 0.
    pub fn new(seed: u64) -> Self {
        let mut rng = SampleRng {
            seed,
            rng: Xoshiro256PlusPlus::seed_from_u64(0),
        };
        rng.start_sample(0);
        rng
    }

    /// Restarts the generator for the sample with this index.
    pub fn start_sample(&mut self, index: u64) {
        // `splitmix64` is a bijection, so different indices give different
        // seeds, and `seed_from_u64` spreads each over the whole state.
        self.rng = Xoshiro256PlusPlus::seed_from_u64(splitmix64(splitmix64(self.seed) ^ index));
    }
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl RngCore for SampleRng {
    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.rng.next_u32()
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.rng.next_u64()
    }

    #[inline]
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.rng.fill_bytes(dest)
    }

    #[inline]
    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), rand::Error> {
        self.rng.try_fill_bytes(dest)
    }
}

/// A generator for the samples of a sampler seeded with `seed`.
#[doc(hidden)]
pub fn sample_rng(seed: u64) -> SampleRng {
    SampleRng::new(seed)
}

/// Restarts `rng` for the sample with this index.
#[doc(hidden)]
pub fn start_sample(rng: &mut SampleRng, index: u64) {
    rng.start_sample(index);
}

/// How a lazy sampler is to start: on which threads, and with which seed.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct SamplerStart {
    /// `None` for the calling thread, or the number of worker threads.
    pub threads: Option<usize>,
    /// The seed every sample's stream comes from.
    pub seed: u64,
}

/// How many samples each worker may draw ahead of the caller.  Unseeded
/// samplers hand samples over as they finish, so one is enough to keep every
/// thread busy.  Seeded ones hand them over in index order, so a thread that
/// finished early can wait on a slow sample; a few more keep it working.
const AHEAD_UNORDERED: usize = 1;
const AHEAD_ORDERED: usize = 4;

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

type Start<I> = Box<dyn FnOnce(SamplerStart) -> Samples<I>>;

enum State<I: Iterator> {
    /// Nothing drawn yet: `start` builds the sampler for `threads` and
    /// `seed`, or a seed of its own when `seed` is `None`.
    Pending {
        threads: Option<usize>,
        seed: Option<u64>,
        /// The sampler only draws on the calling thread.
        sequential_only: bool,
        start: Start<I>,
    },
    Starting,
    Sequential {
        iter: I,
        /// Called with each sample's index before the sample is drawn.
        start_sample: Option<fn(&mut I, u64)>,
        next_index: u64,
    },
    Parallel(ParallelSamples<I::Item>),
}

impl<I: Iterator> Samples<I> {
    /// Samples from the sampler that `start` builds on the first
    /// [`Iterator::next`]: on the calling thread when its `threads` is
    /// `None`, or on that many worker threads.
    #[doc(hidden)]
    pub fn lazy(start: impl FnOnce(SamplerStart) -> Samples<I> + 'static) -> Self {
        Samples {
            state: State::Pending {
                threads: None,
                seed: None,
                sequential_only: false,
                start: Box::new(start),
            },
        }
    }

    /// Like [`Samples::lazy`], for a sampler that only draws on the calling
    /// thread: [`Samples::parallelism`] panics, and `start` is always given
    /// `threads: None`.
    #[doc(hidden)]
    pub fn lazy_sequential(start: impl FnOnce(SamplerStart) -> Samples<I> + 'static) -> Self {
        Samples {
            state: State::Pending {
                threads: None,
                seed: None,
                sequential_only: true,
                start: Box::new(start),
            },
        }
    }

    /// Samples drawn by `iter` on the calling thread.
    #[doc(hidden)]
    pub fn sequential(iter: I) -> Self {
        Samples {
            state: State::Sequential {
                iter,
                start_sample: None,
                next_index: 0,
            },
        }
    }

    /// Samples drawn by `iter` on the calling thread, calling
    /// `start_sample` with each sample's index, from zero, before drawing it.
    #[doc(hidden)]
    pub fn sequential_streams(iter: I, start_sample: fn(&mut I, u64)) -> Self {
        Samples {
            state: State::Sequential {
                iter,
                start_sample: Some(start_sample),
                next_index: 0,
            },
        }
    }

    /// Samples drawn by `num_threads` worker threads.
    ///
    /// `make_state` runs on the calling thread, once per thread, and builds
    /// the state that thread starts from.  On the thread, `start` turns that
    /// state into a sampler, and `draw` draws the sample with the given index
    /// from it whenever a permit allows.  Indices count from zero across all
    /// the threads, and each is drawn once.
    #[doc(hidden)]
    pub fn parallel<S, W>(
        num_threads: usize,
        make_state: impl FnMut() -> S,
        start: impl Fn(S) -> W + Send + Sync + 'static,
        draw: impl Fn(&mut W, u64) -> I::Item + Send + Sync + 'static,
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
            State::Pending {
                threads,
                sequential_only: false,
                ..
            } => *threads = Some(num_threads(parallelism)),
            _ => panic!(
                "parallelism must be set before any sample is taken, \
                 on a sampler that can draw on worker threads"
            ),
        }
        self
    }

    /// Makes the samples reproducible: the same seed gives the same samples
    /// in the same order, whatever the [`Samples::parallelism`].
    ///
    /// Without a seed, the sampler takes one from the operating system, and a
    /// parallel sampler hands samples over as the threads finish them.
    ///
    /// ```ignore
    /// let samples = model.weighted_sample_iter().seed(42).parallelism(0).take(10_000);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if samples were already taken.
    #[must_use]
    pub fn seed(mut self, seed: u64) -> Self {
        match &mut self.state {
            State::Pending { seed: slot, .. } => *slot = Some(seed),
            _ => panic!("the seed must be set before any sample is taken"),
        }
        self
    }
}

impl<I: Iterator> Iterator for Samples<I> {
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        if matches!(self.state, State::Pending { .. }) {
            let State::Pending {
                threads,
                seed,
                start,
                ..
            } = std::mem::replace(&mut self.state, State::Starting)
            else {
                unreachable!()
            };
            let ordered = seed.is_some();
            let seed = seed.unwrap_or_else(rand::random);
            *self = start(SamplerStart { threads, seed });
            if let State::Parallel(parallel) = &mut self.state {
                parallel.set_ordered(ordered);
            }
        }
        match &mut self.state {
            State::Sequential {
                iter,
                start_sample,
                next_index,
            } => {
                if let Some(start_sample) = start_sample {
                    start_sample(iter, *next_index);
                    *next_index += 1;
                }
                iter.next()
            }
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
    receiver: Receiver<(u64, Result<T, Panic>)>,
    workers: Vec<JoinHandle<()>>,
    num_threads: usize,
    /// Hand samples over in index order, not as they finish.
    ordered: bool,
    /// The index of the next sample to hand over, when ordered.
    next_index: u64,
    /// Samples that finished before an earlier one, when ordered.
    early: BTreeMap<u64, T>,
}

impl<T: Send + 'static> ParallelSamples<T> {
    fn new<S, W>(
        num_threads: usize,
        mut make_state: impl FnMut() -> S,
        start: impl Fn(S) -> W + Send + Sync + 'static,
        draw: impl Fn(&mut W, u64) -> T + Send + Sync + 'static,
    ) -> Self
    where
        S: Send + 'static,
    {
        let num_threads = num_threads.max(1);
        // Each thread may draw one sample ahead of the caller, so every
        // thread has work while the caller uses the last sample.  An ordered
        // sampler raises this in `set_ordered`.
        let permits = Arc::new(Permits {
            state: Mutex::new(PermitState {
                available: num_threads * AHEAD_UNORDERED,
                stopped: false,
            }),
            changed: Condvar::new(),
        });
        let next_to_draw = Arc::new(AtomicU64::new(0));
        let (sender, receiver) = mpsc::channel();
        let start = Arc::new(start);
        let draw = Arc::new(draw);
        let workers = (0..num_threads)
            .map(|_| {
                let state = make_state();
                let (permits, sender) = (Arc::clone(&permits), sender.clone());
                let (start, draw) = (Arc::clone(&start), Arc::clone(&draw));
                let next_to_draw = Arc::clone(&next_to_draw);
                std::thread::spawn(move || {
                    let mut index = u64::MAX;
                    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let mut sampler = start(state);
                        while permits.acquire() {
                            index = next_to_draw.fetch_add(1, Ordering::Relaxed);
                            let sample = draw(&mut sampler, index);
                            if sender.send((index, Ok(sample))).is_err() {
                                return;
                            }
                        }
                    }));
                    if let Err(panic) = run {
                        let _ = sender.send((index, Err(panic)));
                    }
                })
            })
            .collect();
        ParallelSamples {
            permits,
            receiver,
            workers,
            num_threads,
            ordered: false,
            next_index: 0,
            early: BTreeMap::new(),
        }
    }
}

impl<T> ParallelSamples<T> {
    /// Hands samples over in index order.  Called before any sample is
    /// taken.
    fn set_ordered(&mut self, ordered: bool) {
        self.ordered = ordered;
        if ordered {
            for _ in 0..self.num_threads * (AHEAD_ORDERED - AHEAD_UNORDERED) {
                self.permits.release();
            }
        }
    }

    fn next_sample(&mut self) -> T {
        // Taking a sample lets the workers draw one more.
        self.permits.release();
        if !self.ordered {
            return self.receive().1;
        }
        // Every index below the ones drawn so far was claimed with a permit,
        // so the worker drawing `next_index` will send it.
        let wanted = self.next_index;
        self.next_index += 1;
        if let Some(sample) = self.early.remove(&wanted) {
            return sample;
        }
        loop {
            let (index, sample) = self.receive();
            if index == wanted {
                return sample;
            }
            self.early.insert(index, sample);
        }
    }

    fn receive(&mut self) -> (u64, T) {
        match self.receiver.recv() {
            Ok((index, Ok(sample))) => (index, sample),
            Ok((_, Err(panic))) => {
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
            |drawn, _| {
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
        let start = |start: SamplerStart| match start.threads {
            None => Samples::sequential(std::iter::repeat(0)),
            Some(n) => Samples::parallel(n, || n, |n| n, |&mut n, _| n),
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
            |_, _| std::thread::current().id(),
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
            |&mut slow, _| {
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
        Samples::<std::iter::Empty<()>>::parallel(2, || (), |()| (), |_, _| panic!("boom"))
            .take(4)
            .for_each(drop);
    }

    /// A sampler whose samples are their indices, drawn on `threads`, with
    /// sample `slow` taking longer than the rest.
    fn indices(slow: u64) -> Samples<std::iter::Empty<u64>> {
        Samples::lazy(move |start: SamplerStart| match start.threads {
            None => Samples::sequential_streams(std::iter::empty(), |_, _| ()),
            Some(n) => Samples::parallel(
                n,
                || (),
                |()| (),
                move |_, index| {
                    if index == slow {
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                    index
                },
            ),
        })
    }

    #[test]
    fn seeded_parallel_samples_come_in_index_order() {
        let samples: Vec<_> = indices(3).seed(7).parallelism(4).take(200).collect();
        assert_eq!(samples, (0..200).collect::<Vec<_>>());
    }

    #[test]
    fn unseeded_parallel_samples_come_as_they_finish() {
        let mut samples: Vec<_> = indices(0).parallelism(4).take(50).collect();
        assert_ne!(samples[0], 0, "the slow first sample is handed over late");
        samples.sort();
        samples.dedup();
        assert_eq!(samples.len(), 50, "each index is drawn once");
    }

    #[test]
    fn sequential_streams_see_every_index() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let record = Arc::clone(&seen);
        let samples = Samples::lazy(move |start: SamplerStart| {
            assert_eq!(start.seed, 5);
            assert!(start.threads.is_none());
            *record.lock().unwrap() = Vec::new();
            Samples::sequential_streams(Recorder(record), |recorder, index| {
                recorder.0.lock().unwrap().push(index)
            })
        });
        assert_eq!(samples.seed(5).take(3).count(), 3);
        assert_eq!(*seen.lock().unwrap(), vec![0, 1, 2]);
    }

    struct Recorder(Arc<Mutex<Vec<u64>>>);

    impl Iterator for Recorder {
        type Item = ();
        fn next(&mut self) -> Option<()> {
            Some(())
        }
    }

    #[test]
    #[should_panic(expected = "seed must be set before")]
    fn seed_after_a_sample_panics() {
        let mut samples = Samples::lazy(|_| Samples::sequential(0..));
        samples.next();
        let _ = samples.seed(1);
    }

    #[test]
    fn a_stream_depends_only_on_the_seed_and_index() {
        let mut a = sample_rng(9);
        let mut b = sample_rng(9);
        start_sample(&mut a, 3);
        let first = a.next_u64();
        // Drawing from another stream, then coming back, starts over.
        start_sample(&mut b, 4);
        b.next_u64();
        start_sample(&mut b, 3);
        assert_eq!(b.next_u64(), first);
        start_sample(&mut a, 3);
        assert_eq!(a.next_u64(), first);
        let mut other_seed = sample_rng(10);
        start_sample(&mut other_seed, 3);
        assert_ne!(other_seed.next_u64(), first);
        let mut other_index = sample_rng(9);
        start_sample(&mut other_index, 2);
        assert_ne!(other_index.next_u64(), first);
    }

    #[test]
    fn sample_rng_forwards_every_method() {
        let mut a = sample_rng(1);
        let mut b = a.clone();
        assert_eq!(a.next_u32(), b.next_u32());
        let (mut x, mut y) = ([0u8; 5], [0u8; 5]);
        a.fill_bytes(&mut x);
        b.try_fill_bytes(&mut y).unwrap();
        assert_eq!(x, y);
        assert!(format!("{a:?}").contains("SampleRng"));
    }
}
