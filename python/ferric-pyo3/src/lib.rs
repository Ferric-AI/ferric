// Copyright 2022 The Ferric AI Project Developers
//! Support code for the Python bindings that `ferric-ppl` generates for each
//! model.
//!
//! This crate and the generated bindings are the only Rust code that knows
//! about Python. A model and its proposer are compiled as an ordinary Rust
//! library; the bindings that `ferric-ppl` generates from the model's
//! `Model::info()` use this crate to
//!
//! - convert Python values into the model's constants and observations
//!   ([`FromPy`], [`field`]),
//! - flatten each sample's queries into named columns ([`ToCells`], [`Rows`]),
//! - draw samples on a worker thread with the GIL released, stopping on
//!   Ctrl-C and turning panics into `RuntimeError` ([`run`]), and
//! - write importance-sampling traces to Python's `sys.stdout`
//!   ([`PyStdout`]).

mod cells;
mod convert;
mod run;
mod trace;

pub use cells::{Cell, Rows, ToCells};
pub use convert::{FromPy, field};
pub use run::{catch_panic, configure, run};
pub use trace::PyStdout;
