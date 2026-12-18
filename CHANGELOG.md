# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

## [0.4.0] - 2026-12-17

- Added `ferric-ppl`, a Python package (imported as `ferric`) in `python/`.
  `ferric.compile_model` compiles a model written as a Python string with the
  user's cargo and caches the result; instances take the constants and
  observations as keyword arguments; `sample`, `weighted_sample`,
  `importance_sample` and `importance_sample_debug` return pandas DataFrames.
  Proposers are compiled with `ferric.compile_proposer`. Also
  `ferric.to_arviz`, ESS and weighted statistics helpers, `ferric.prefetch()`
  and an `offline` extra with vendored crates. See `python/README.md` and
  `docs/design/python-package.md`.
- Samplers can be seeded: `.seed(n)` on a `ferric::Samples` iterator makes
  the run reproducible, and a seeded parallel sampler returns the same samples
  in the same order as a sequential one. Calling `seed` after sampling started
  panics.
- **Breaking:** generated samplers use `ferric::SampleRng`, a seedable
  Xoshiro256++ generator, instead of `rand::rngs::ThreadRng`. Proposers
  implement `Proposer<SampleRng>` (or stay generic over the `Rng`). Sampling is
  also slightly faster.
- `make_model!` generates `Model::info()`, which lists the model's
  constants, observed variables and queries with their types, index bounds and
  ranges (`ferric::ModelInfo`), and can write them as JSON.
- Added `importance_sample_iter_debug_to`, which writes the debug trace to any
  `std::io::Write` instead of standard output.

## [0.3.0] - 2026-12-17

- Samplers can draw on several threads: `sample_iter`,
  `weighted_sample_iter`, `importance_sampler` and `importance_sample_iter`
  return a `ferric::Samples` iterator, which samples on the calling thread as
  before unless `.parallelism(n)` asks for worker threads (`0` for one per
  core). Worker threads draw at most one sample each ahead of those taken and
  share one copy of the constants and observations, and an importance
  sampler's one proposer.
- **Breaking:** `Proposer::propose` takes `&self`, so a proposer is a fixed
  proposal distribution that keeps no history, and an importance sampling
  proposer must be `Send + Sync + 'static`.
- Observed arrays are no longer copied for every weighted sample.
- Added a Dawid-Skene annotator model example, with an importance sampling
  proposer built from a run of Dawid-Skene EM. It is checked against the
  exact posterior and the exact probability of the labels, and the evaluation
  suite compares it with likelihood weighting, Dawid-Skene EM and majority
  vote on 100 simulated data sets.
- Added an evaluation suite for runs too slow for CI: ignored tests in
  `ferric/tests/eval_*.rs`, run with `cargo eval`.
- Added array constants with a declared size: `const xs[n] : f64;` is
  supplied as a `Vec<f64>` that must have exactly `n` entries, and
  `const grid[n, m] : f64;` as a `Vec<Vec<f64>>`. They are indexed like
  indexed variables, `xs[i]` or `grid[i, j]`, with indices of any integer
  type.
- **Breaking:** a constant can no longer have a `Vec`, array or slice type.
  Replace `const xs : Vec<f64>;` with `const xs[n] : f64;`, and `xs[i as usize]`
  with `xs[i]`.
- Added range types: a constant or variable declared as `x : 0..n` holds a
  `u64` less than `n`. Values outside the range panic, for constants and
  observations when a sampler is created. The `n` of a range, and the size of
  an array constant, must be a literal or a constant or variable declared `u64`
  (or itself `0..m`).
- `DiscreteUniform::new` accepts bounds of any integer type, so a `u64` count
  `n` can be passed as `DiscreteUniform::new(0, n - 1)` without a cast. Samples
  are still `i64`.
- **Breaking:** every index into an array constant or an indexed variable must
  be known at compile time to be in range, so a variable used as an index needs
  a range type. For example, `let draw : i64 ~ ...` becomes
  `let draw : 0..n ~ ...` if it is used as `true_blue[draw]`.
- Fixed two dependencies that did not compile: one that ends in `None` on one
  branch and uses several indices (`x[i, j]`) on another, and a block that ends
  in an expression starting with an indexed variable (`{ x[i] + 1 }`).
- A dependency no longer needs `.clone()` to use a constant by value, as in
  `Dirichlet::new(alpha)`. (Reading a random variable never needed one.)
- Added undefined variables. Ending a dependency, or one of its branches, with
  `None` makes the variable undefined in that world, as in
  `if n == 0 { None } else { DiscreteUniform::new(0, n - 1) }`.
  Anything that reads an undefined variable is undefined too, a world in
  which an observed variable is undefined is rejected, and queries of
  variables that can be undefined return `Option<T>` (or `Vec<Option<T>>`).
- An array is undefined as a whole when one of its index bounds is
  undefined; queries of such arrays return `Option<Vec<T>>`.
- Observed arrays may now have a latent index bound. Unknown cells past the
  bound may be missing, while an observed cell past the bound rejects the
  world, in rejection sampling and weighted sampling alike (likelihood
  weighting used to ignore such cells).
- Likelihood weighting and importance sampling now read an observed value
  whenever they evaluate that variable, instead of writing observed values
  into the world first.
- A Ferric variable never has the value `None`: `None` in an observation or a
  proposal always means the value is unknown. Variables can no longer have an
  `Option` type, and a dependency can no longer `return`.
- A proposal that gives a value to an undefined variable, or to a cell past
  its index bound, now panics with a message naming the variable instead of
  an index-out-of-bounds error.
- User-proposal importance sampling now reads a proposed value whenever it
  evaluates that variable, instead of writing every proposed value into the
  world first. Previously a proposed index bound could be written after the
  cells it sizes, in an order that changed between builds, so those cells
  were sized by a prior draw of the bound.

## [0.2.1] - 2026-05-10

- Changed `Proposer` trait: `initialize(&mut self, data)` is replaced by an associated
  constructor `fn new(data: &ObservedData) -> Self`.
- `importance_sampler`, `importance_sample_iter`, and their debug variants no longer accept
  a pre-built proposer value; use turbofish syntax instead: `model.importance_sampler::<MyProposer>()`.

## [0.2.0] - 2026-05-04

- Added indexed random variables, including one-dimensional, two-dimensional,
  and higher-dimensional array-valued declarations such as
  `let x[row of n, col of m] : bool ~ Bernoulli::new(0.5);`.
- Added explicit named indices so dependency expressions can refer to the
  current index by name instead of relying on implicit `i`, `j`, `k` names.
- Switched indexed variables to zero-based ranges, so `row of n` means
  `row` takes values from `0` through `n - 1`.
- Added direct indexed dependency syntax such as `alive[person, time - 1]`.
- Added runtime dependency-loop detection for scalar and indexed variables.
- Changed the model header syntax from Rust-flavored `mod name;` to Ferric's
  own `name model_name;`.
- Added `const` declarations for model instantiation parameters and required
  explicit `max ...` annotations for stochastic integer variables used as
  index upper bounds.
- Added bounded-domain semantics for `max ...` so sampled values are drawn from
  the distribution restricted to values at or below the maximum.
- Added bounded likelihood normalization via
  `Distribution::log_cum_prob`.
- Cached bounded-domain normalization terms in generated worlds so each
  bounded random variable value computes its log CDF at most once per sampled
  world state.
- Added mask-aware observations for indexed stochastic variables using nested
  vectors with `Option<T>` leaves.
- Added support for deterministic dependencies over indexed random variables,
  including deterministic observed aggregates over arrays with stochastic
  cardinality.
- Added an unknown-urn-size marble-color example using indexed random
  variables, stochastic cardinality, noisy observations, and deterministic
  summary queries.
- Added a radar forward-simulation example with named indices, bounded counts,
  3D latent aircraft paths, real and false blips, and a deterministic
  per-timestep blip-set query.
- Added a Gelfand rats hierarchical growth-model example with the full
  observed weight table.
- Reworked the crate-level documentation landing page into a language guide
  covering model declarations, observations, queries, indexed variables,
  bounded domains, samplers, distributions, and worked examples.

## [0.1.4] - 2026-05-03

- Added and re-exported a broader well-known distribution set: beta-binomial,
  categorical, chi, chi-squared, Dirac, discrete uniform, empirical, Erlang,
  Fisher F, Frechet, Gumbel, half-normal, hypergeometric, inverse-gamma,
  inverse-Gaussian, Laplace, logistic, matrix normal, multivariate Student-t,
  negative binomial, Pareto, Rayleigh, triangular, Weibull, and Wishart.
- Added Dirichlet, multinomial, and multivariate normal examples covering
  vector-valued random variables and conjugate Bayesian updates.
- Added a deterministic dependency example with a queried deterministic value.
- Updated README and crate documentation for the expanded distribution surface.
- Removed references to the retired project domain.
- Fixed a bug in weighted sampling.

## [0.1.3] - 2026-04-30

- Added continuous random variables and likelihood weighted sampling
- Added beta, binomial, cauchy, exponential, gamma, geometric, log-normal,
  student-t, uniform, Dirichlet, multinomial, and multivariate normal
  distributions
- Updated code to rust version 1.95.0

## [0.1.2] - 2022-6-24

- Added discrete variables and rejection sampling
