// Copyright 2022 The Ferric AI Project Developers
//! Drawing samples for Python.

use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::cells::Rows;

/// How long the GIL stays released between checks for Ctrl-C.
const SIGNAL_CHECK: Duration = Duration::from_millis(100);

/// How long an interrupted run may take to stop before it is left to finish
/// on its own.
const STOP_GRACE: Duration = Duration::from_secs(2);

/// Applies the Python arguments `parallelism` and `seed` to a sampler.
pub fn configure<I: Iterator>(
    samples: ferric::Samples<I>,
    parallelism: Option<usize>,
    seed: Option<u64>,
) -> ferric::Samples<I> {
    let samples = match seed {
        Some(seed) => samples.seed(seed),
        None => samples,
    };
    match parallelism {
        Some(parallelism) => samples.parallelism(parallelism),
        None => samples,
    }
}

/// The message of a panic.
fn panic_message(panic: &(dyn Any + Send)) -> String {
    if let Some(message) = panic.downcast_ref::<&str>() {
        message.to_string()
    } else if let Some(message) = panic.downcast_ref::<String>() {
        message.clone()
    } else {
        "the model panicked".to_string()
    }
}

/// Set when the worker thread ends, by returning or by panicking.
#[derive(Default)]
struct Done {
    done: Mutex<bool>,
    changed: Condvar,
}

impl Done {
    fn set(&self) {
        *self.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.changed.notify_all();
    }

    /// Waits up to `timeout` for the worker to end; returns whether it has.
    fn wait(&self, timeout: Duration) -> bool {
        let done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        let (done, _) = self
            .changed
            .wait_timeout_while(done, timeout, |done| !*done)
            .unwrap_or_else(|e| e.into_inner());
        *done
    }
}

/// Sets [`Done`] when dropped, so a panicking worker sets it too.
struct SetOnDrop(Arc<Done>);

impl Drop for SetOnDrop {
    fn drop(&mut self) {
        self.0.set();
    }
}

/// Runs `f`, turning a panic into `RuntimeError`.
pub fn catch_panic<T>(f: impl FnOnce() -> T) -> PyResult<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .map_err(|panic| PyRuntimeError::new_err(panic_message(&*panic)))
}

/// Draws `num_samples` samples and returns them as columns (see
/// [`Rows::into_py`]).
///
/// `make` builds the sampler and `write` writes one sample into the row
/// being built. Both run on a worker thread while the GIL is released, so the
/// sampler itself need not be `Send`. Every [`SIGNAL_CHECK`] the calling
/// thread takes the GIL back to check for signals: on Ctrl-C the worker stops
/// after its current sample and the `KeyboardInterrupt` is raised. A panic on
/// the worker, or on the sampler's own threads, becomes `RuntimeError`.
pub fn run<'py, S, I>(
    py: Python<'py>,
    num_samples: usize,
    names: &'static [&'static str],
    weighted: bool,
    make: impl FnOnce() -> I + Send + 'static,
    write: impl Fn(&S, &mut Rows) + Send + 'static,
) -> PyResult<Bound<'py, PyAny>>
where
    I: Iterator<Item = S>,
{
    let stop = Arc::new(AtomicBool::new(false));
    let done = Arc::new(Done::default());
    let worker = {
        let stop = Arc::clone(&stop);
        let done = Arc::clone(&done);
        std::thread::spawn(move || {
            let _done = SetOnDrop(done);
            let mut rows = Rows::new(names, weighted);
            let mut samples = make();
            while rows.len() < num_samples && !stop.load(Ordering::Relaxed) {
                let sample = samples.next().expect("samplers never run out");
                write(&sample, &mut rows);
                rows.end_row();
            }
            rows
        })
    };

    loop {
        if py.detach(|| done.wait(SIGNAL_CHECK)) {
            break;
        }
        if let Err(interrupt) = py.check_signals() {
            stop.store(true, Ordering::Relaxed);
            // A sample that never finishes, such as rejection sampling with
            // impossible observations, cannot be interrupted; leave its
            // thread rather than hang.
            py.detach(|| done.wait(STOP_GRACE));
            return Err(interrupt);
        }
    }

    match py.detach(|| worker.join()) {
        Ok(rows) => rows.into_py(py),
        Err(panic) => Err(PyRuntimeError::new_err(panic_message(&*panic))),
    }
}
