// Copyright 2022 The Ferric AI Project Developers
//! Importance-sampling traces into Python's `sys.stdout`.

use std::io::Write;

use pyo3::prelude::*;

/// A writer that collects text and, on every flush, writes it to Python's
/// `sys.stdout`, so a trace shows up where Python's own output does, such as
/// a notebook cell.
///
/// The traced sampler flushes after each traced sample. Writing takes the
/// GIL, so it works from the worker thread that [`run`](crate::run) samples
/// on.
#[derive(Default)]
pub struct PyStdout {
    pending: Vec<u8>,
}

impl PyStdout {
    pub fn new() -> Self {
        Self::default()
    }
}

impl Write for PyStdout {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.pending.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        Python::attach(|py| -> PyResult<()> {
            let stdout = py.import("sys")?.getattr("stdout")?;
            stdout.call_method1("write", (text,))?;
            stdout.call_method0("flush")?;
            Ok(())
        })
        .map_err(std::io::Error::other)
    }
}

impl Drop for PyStdout {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}
