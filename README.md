[![Github Actions Tests](https://github.com/Ferric-AI/ferric/actions/workflows/ci.yml/badge.svg)](https://github.com/Ferric-AI/ferric/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/ferric.svg)](https://crates.io/crates/ferric)
[![Coverage Status](https://coveralls.io/repos/github/Ferric-AI/ferric/badge.svg)](https://coveralls.io/github/Ferric-AI/ferric)

# Ferric

A Probabilistic Programming Language in Rust with a declarative syntax.

## Installation

Add this to your `Cargo.toml`:

```toml
[dependencies]
ferric = "0.4"
```

### From Python

The [`ferric-ppl`](python/README.md) package compiles a model written in a
Python string with your Rust toolchain and returns samples as pandas
DataFrames:

```python
import ferric

Grass = ferric.compile_model("""
    name grass;
    use ferric::distributions::Bernoulli;
    ...
""")
df = Grass(grass_wet=True).weighted_sample(100_000, parallelism=8, seed=1)
ferric.weighted_mean(df["rain"], df["log_weight"])
```

See [`python/README.md`](python/README.md) for installation and the full API.

## How it works

Ferric's `make_model!` macro declares a Bayesian model and the relationships between random
variables. Inside the macro you:

- Define random variables and their distributions using `let name : Type ~ Distribution;`.
- Define model constants using `const name : Type;`, and array constants of a declared size
  using `const name[size] : Type;`.
- Give whole numbers a range with `0..n` in place of a type, which lets them index arrays of
  size `n`.
- Mark variables with `observe` to condition the model on observed data.
- Mark variables with `query` to include variables in posterior samples.

After expansion the macro produces a module containing a `Model` struct.  Construct the model
by supplying values for the observed fields, then draw from the posterior using one of the two
sampling strategies below.

## Sampling strategies

### Rejection sampling — `sample_iter`

Valid for **discrete observations only**.  Each call to `next()` draws from the prior and
discards the sample if the discrete observations don't match.  Every returned `Sample` is an
exact draw from the posterior.

```rust
use ferric::make_model;

make_model! {
    name grass;
    use ferric::distributions::Bernoulli;

    let rain       : bool ~ Bernoulli::new(0.2);
    let sprinkler  : bool ~ if rain { Bernoulli::new(0.01) } else { Bernoulli::new(0.4) };
    let grass_wet  : bool ~ Bernoulli::new(
        if sprinkler && rain  { 0.99 }
        else if sprinkler     { 0.90 }
        else if rain          { 0.80 }
        else                  { 0.00 }
    );

    observe grass_wet;
    query rain;
    query sprinkler;
}

fn main() {
    let model = grass::Model { grass_wet: true };
    let num_samples = 100_000;
    let mut num_rain = 0;
    let mut num_sprinkler = 0;

    for sample in model.sample_iter().take(num_samples) {
        if sample.rain      { num_rain      += 1; }
        if sample.sprinkler { num_sprinkler += 1; }
    }

    println!(
        "P(rain | wet) ≈ {:.3}   P(sprinkler | wet) ≈ {:.3}",
        num_rain      as f64 / num_samples as f64,
        num_sprinkler as f64 / num_samples as f64,
    );
}
```

### Weighted sampling — `weighted_sample_iter`

Valid for **any model**, including those with continuous observations.  Each call to `next()`
draws from the prior and returns a `WeightedSample { log_weight, sample }` pair where
`log_weight` is the sum of the log-likelihoods of all observations given the draw.

Use `ferric::weighted_mean` and `ferric::weighted_std` to compute posterior summaries from the
weighted samples.

```rust
use ferric::make_model;

make_model! {
    name signal_estimation;
    use ferric::distributions::Normal;

    // prior: true signal unknown
    let true_signal     : f64 ~ Normal::new(0.0, 2.0);
    // likelihood: noisy sensor reading
    let sensor_reading  : f64 ~ Normal::new(true_signal, 1.0);

    observe sensor_reading;
    query  true_signal;
}

fn main() {
    let model = signal_estimation::Model { sensor_reading: 2.5 };
    let num_samples = 100_000;

    let mut signal_vals  = Vec::with_capacity(num_samples);
    let mut log_weights  = Vec::with_capacity(num_samples);

    for ws in model.weighted_sample_iter().take(num_samples) {
        signal_vals.push(ws.sample.true_signal);
        log_weights.push(ws.log_weight);
    }

    let post_mean = ferric::weighted_mean(&signal_vals, &log_weights);
    let post_std  = ferric::weighted_std(&signal_vals,  &log_weights);

    println!("posterior: true_signal = {:.3} ± {:.3}", post_mean, post_std);
    // Analytical answer: mean ≈ 2.0, std ≈ 0.894
}
```

The `WeightedSample` type nests query variables under `.sample.*` and exposes the metadata
separately at `.log_weight`, so there is no naming conflict even if a query variable is
named `log_weight`.  Use `ferric::effective_sample_size(&log_weights)` to compute ESS
from collected weighted samples.

### User-proposal importance sampling — `importance_sampler`

For continuous models where drawing latents from the prior is inefficient, Ferric also
generates a small proposer API.  Each model module includes:

- `ObservedData`: a generated struct containing the model constants and observations.
- `Proposal`: a generated struct whose fields correspond to latent stochastic variables.
- `Proposer<R>`: a trait whose `new` method receives `ObservedData`, and whose
  `propose` method returns one `Proposal`.

The proposal's `log_prob` must be the joint log probability of every value supplied in the
proposal.  A field left as `None` means the proposer leaves that value unknown, so it is
drawn from the model prior.  Whenever Ferric evaluates a proposed variable, it uses the
proposed value instead of sampling, so a proposal can give values to a count and to the
cells it sizes without any ordering concerns.  Ferric computes the sample
weight as `log p_model(proposed values) - log q(proposed values) + log p(observations | world)`.
For diagnostics, `importance_sampler_debug::<P>(n)` traces the first `n` worlds, printing
the proposal, model-prior terms for proposed values, observed likelihood terms, sampled
stochastic values, and final log weight before continuing as a normal iterator.
As with `weighted_sample_iter`, collect the returned `log_weight` values and pass them to
`ferric::effective_sample_size` to monitor weight degeneracy.
The rats example also exposes this through `FERRIC_DEBUG_IMPORTANCE`; for example,
`FERRIC_DEBUG_IMPORTANCE=1 cargo run -p ferric --example rats` traces the first
importance sample in each rats experiment.

```rust
use ferric::distributions::{Distribution, Normal};
use ferric::make_model;

make_model! {
    name signal_is;
    use ferric::distributions::Normal;

    let signal : f64 ~ Normal::new(0.0, 2.0);
    let reading : f64 ~ Normal::new(signal, 1.0);

    observe reading;
    query signal;
}

struct SignalProposer {
    dist: Normal,
}

impl signal_is::Proposer<ferric::SampleRng> for SignalProposer {
    fn new(data: &signal_is::ObservedData) -> Self {
        Self {
            dist: Normal::new(data.reading, 1.0).unwrap(),
        }
    }

    fn propose(&self, rng: &mut ferric::SampleRng) -> signal_is::Proposal {
        let signal = self.dist.sample(rng);
        let log_prob =
            <Normal as Distribution<ferric::SampleRng>>::log_prob(&self.dist, &signal);
        let mut proposal = signal_is::Proposal::new(log_prob);
        proposal.signal = Some(signal);
        proposal
    }
}
```

### Parallel sampling

Rejection sampling, likelihood weighting and importance sampling each draw
independent samples, so they can draw them on several threads.  By default
each `next()` draws one sample on the calling thread; call `.parallelism(n)` on
the iterator, before taking any samples, to draw them on worker threads
instead: `0` uses one thread per core and `n > 0` uses `n` threads.

```rust
model.sample_iter().parallelism(0)
model.weighted_sample_iter().parallelism(4)
model.importance_sampler::<P>().parallelism(0)
```

With worker threads, the iterator works like a semaphore of samples.  Each
`next()` lets the workers draw one more sample, and they start one sample
ahead per thread, so a free thread draws the next sample while slower ones are
still working.  No more than one sample per thread is ever drawn beyond those
taken, and dropping the iterator stops the threads once their current sample is
done.  Unless the sampler is seeded (below), samples come in the order they are
finished.

Each worker thread has its own world and random number generator.  The
constants and observations are copied out of the model once, as on the calling
thread, and every worker reads that one copy, so a large data set is never
duplicated per thread.  For importance sampling, the sampler builds one
proposer with `Proposer::new` and every worker draws from it.  A proposer is a
fixed proposal distribution: `propose` takes `&self`, so it cannot keep any
history, and the proposer must be `Send + Sync` to be shared.

```rust
use ferric::make_model;

make_model! {
    name coin;
    use ferric::distributions::Bernoulli;
    use ferric::distributions::Uniform;

    let fair : bool ~ Bernoulli::new(0.5);
    let bias : f64 ~ Uniform::new(0.0, 1.0);
    let flip : bool ~ Bernoulli::new(if fair { 0.5 } else { bias });

    observe flip;
    query fair;
    query bias;
}

let model = coin::Model { flip: true };
let mut fair = Vec::new();
let mut unfair_bias = Vec::new();
let mut log_weights = Vec::new();
for ws in model.weighted_sample_iter().parallelism(0).take(10_000) {
    fair.push(ws.sample.fair as u8 as f64);
    unfair_bias.push(if ws.sample.fair { 0.0 } else { ws.sample.bias });
    log_weights.push(ws.log_weight);
}
let prob_fair = ferric::weighted_mean(&fair, &log_weights);
let bias_if_unfair = ferric::weighted_mean(&unfair_bias, &log_weights) / (1.0 - prob_fair);
```

An unfair coin has an unknown `bias`, a continuous variable with a uniform
prior.  `bias` is drawn in every sample, but the flip only depends on it when
the coin is unfair.  One head cannot tell the two hypotheses apart: averaged
over its uniform bias, an unfair coin also lands heads half the time, so
`prob_fair` is close to 1/2.  The head does teach us about the bias, though:
given that the coin is unfair, the posterior of `bias` is Beta(2, 1), and
`bias_if_unfair` is close to its mean of 2/3.

On a 2,000-item Dawid-Skene model, importance sampling and likelihood weighting
run about 2x faster on 2 threads and 3.5x faster on 4; `cargo eval` runs the
timing in `ferric/tests/eval_parallel_scaling.rs`.  Handing each sample from a
worker to the caller costs a few microseconds, so models whose samples are much
cheaper than that are faster on the calling thread.

### Seeding

Call `.seed(n)` on a sampler, before taking any samples, to make a run
reproducible:

```rust
model.weighted_sample_iter().seed(42).parallelism(4).take(10_000)
```

Every sampler draws from `ferric::SampleRng`, which is reseeded from the seed
and the sample's index before each sample, so sample `i` is the same whichever
thread draws it.  A seeded parallel sampler returns samples in index order,
letting each thread draw up to four samples ahead so that one slow sample does
not stall the rest; with the same seed, any `parallelism` gives the same
samples as the calling thread alone.  Without `.seed`, the sampler picks a
random seed.  A proposer implements `Proposer<ferric::SampleRng>`.

`Model::info()` describes a model's constants, observed variables and queries:
their names, Rust types, index bounds and ranges.  `importance_sample_iter_debug_to`
writes the importance sampling debug trace to any `std::io::Write`.

## Indexed random variables

Ferric can declare arrays of random variables by adding one or more index
ranges after the variable name:

```rust
use ferric::make_model;

make_model! {
    name indexed_survival;
    use ferric::distributions::Beta;
    use ferric::distributions::Bernoulli;

    const n : u64;
    const t : u64;

    let survival : f64 ~ Beta::new(99.0, 1.0);
    let alive[person of n, time of t] : bool ~ if time == 0 {
        Bernoulli::new(1.0)
    } else if alive[person, time - 1] {
        Bernoulli::new(survival)
    } else {
        Bernoulli::new(0.0)
    };
    let age[person of n] : u64 = {
        let mut last = t;
        for time in 0..t {
            if !alive[person, time] {
                last = time;
                break;
            }
        }
        last
    };

    observe age;
    query survival;
}
```

Each index range has the form `index_name of upper_bound`. The upper bound
must be a constant or an earlier variable in the model. The index takes values
from `0` through `upper_bound - 1`; if the upper bound is zero, the indexed
variable has no values. The generated query type is a nested `Vec`, so `alive`
is `Vec<Vec<bool>>` and `age` is `Vec<u64>`.

Constants are supplied when the generated `Model` is constructed:

```rust
let model = indexed_survival::Model {
    n: 3,
    t: 10,
    age: vec![4, 7, 10],
};
```

Observed indexed stochastic variables use nested vectors with `Option<T>` at
the leaves. `Some(value)` is an observed value and `None` means the entry's
value is unknown (not observed). An observed array's index bound may be latent. Cells past the
bound do not exist in that world: unknown ones may be missing, but an observed one rejects the
world, so observing `x[2]` implies the bound is at least 3.

An index upper bound may also be stochastic:

```rust
make_model! {
    name random_length;
    use ferric::distributions::Bernoulli;
    use ferric::distributions::Poisson;

    const max_n : u64;

    let n : u64 ~ Poisson::new(4.0) max max_n;
    let flips[flip of n] : bool ~ Bernoulli::new(0.5);
    let num_heads : u64 = flips.iter().filter(|&&flip| flip).count() as u64;

    observe num_heads;
    query n;
}

let model = random_length::Model {
    max_n: 10,
    num_heads: 4,
};
```

When a stochastic variable is used as an index bound, Ferric requires an
explicit `max ...` annotation on that variable. The max value must be a
literal or a previously declared constant of the same type as the variable.
The annotation bounds the random variable's domain. For example,
`n ~ Poisson::new(3.0) max 100` means `n` may take values `0..=100`, and
likelihoods are normalized over that bounded domain using
`Distribution::log_cum_prob`.

Distribution and deterministic expressions inside indexed variables can refer
to the explicitly named indices. Deterministic variables can depend on indexed
variables, including arrays whose size depends on a stochastic bound. This
supports observed aggregates such as counts or summaries when the raw array
cardinality is latent. See `examples/urn_unknown_marbles.rs` for a complete
unknown-urn-size example.

### Array constants

A constant can be an array. It must declare its size, which is an earlier
constant or an integer literal, and the type after the `:` is the type of one
entry:

```rust
const num_classes : u64;
const num_items : u64;
const num_labels : u64;
const prior[num_classes] : f64;
const label_item[num_labels] : 0..num_items;

let prevalence : Vec<f64> ~ Dirichlet::new(prior);
let true_label[item of num_items] : 0..num_classes ~ Categorical::new(prevalence);
let label_class[l of num_labels] : 0..num_classes = true_label[label_item[l]];
```

`const grid[rows, cols] : f64;` declares an array of `rows` rows with `cols`
entries each. In the generated `Model` an array constant is a `Vec`, or a
nested `Vec`, and creating a sampler panics unless it has exactly the declared
number of entries. A type such as `const prior : Vec<f64>;`, which leaves the
size out, is a compile error.

### Ranges and index checking

A constant or random variable declared with the range `0..n` in place of a type
holds a `u64` that is less than `n`. A named `n`, like the size of an array
constant, must be declared `u64` (or itself have a range):

```rust
const label_item[num_labels] : 0..num_items;
let true_label[item of num_items] : 0..num_classes ~ Categorical::new(prevalence);
```

Ferric uses ranges to check, when the model is compiled, that every index into
an array constant or an indexed variable is in range.
`true_label[label_item[l]]` compiles because `true_label` has `num_items`
entries and every `label_item` is in `0..num_items`. It would not compile if
`label_item` were declared as `u64` or as `0..num_labels`. Sizes are compared by
name, so two constants that happen to be equal are still different sizes.

An index of an array of size `n` can be:

- an index `i of n`, or `i` in a loop or closure over `0..n`;
- a constant or variable declared as `0..n`, or an entry of such an array;
- `i - k` where `i` is one of these, `n - 1` (or `n` minus another positive
  literal), or `k % n`;
- a literal, if the size is a literal or a constant. The size must be large
  enough, which is checked when a sampler is created;
- a local variable set to any of these with `let`, if it is not `mut`.

If `n` is a random variable with `max m`, then anything in `0..n` is also in
`0..m`. To use any other expression as an index, give it a name and a range,
as in `let next : 0..n = ...;`.

The values themselves are checked when the program runs. Creating a sampler
panics if a constant or an observed value is outside its range, and sampling
panics if a distribution, a dependency or a proposal produces such a value.
`i - k` still has to be at least zero, as in any Rust code that subtracts
unsigned numbers.

Some rules for ranges:

- A range starts at `0` and excludes its upper bound.
- The upper bound of a constant is a literal or an earlier constant. That of a
  random variable can also be an earlier random variable, as in
  `let draw : 0..n ~ ...;`, unless the variable is observed.
- The distribution can be over any integer type, such as `Categorical`
  (`usize`) or `DiscreteUniform` (`i64`). The variable's value is a `u64`.
- A range does not truncate the distribution. For that, use `u64` and `max`.

An index that is in range needs no `as usize` or `as u64` cast. Indexing a local
`Vec`, or the value of a variable as in `(theta)[0]`, is ordinary Rust and is not
checked by Ferric.

### Copying

A dependency never needs `.clone()` to use a constant or a random variable:

- Constants are shared and never modified. `label_item[l]` reads one entry
  without copying the array.
- Using a whole array constant by value, as in `Dirichlet::new(prior)`, copies
  it, because the distribution keeps its own `Vec`. To pass one to your own
  function without a copy, have the function take a slice and write `&prior`.
- Reading a random variable gives the dependency its own copy of the value,
  so an extra `.clone()` only makes a second copy.

### Gelfand Rats Model

The rats example in `examples/rats.rs` writes the classic Gelfand hierarchical
growth model with the full observed 30-rat weight table. It is included as a
language example for indexed continuous observations and hierarchical
dependencies. The current inference methods are not intended to solve this
model well; later samplers will make this kind of posterior practical.

### Dawid-Skene Annotator Model

The example in `examples/dawid_skene.rs` is the annotator model of Dawid and
Skene (1979), "Maximum Likelihood Estimation of Observer Error-Rates Using the
EM Algorithm", *Journal of the Royal Statistical Society, Series C (Applied
Statistics)* 28(1), 20–28, <https://doi.org/10.2307/2346806>, in its Bayesian
form with Dirichlet priors. Each crowd label is an (item, annotator, class)
triple, and each annotator has a confusion matrix over the labels they give.
Its priors and default hyperparameters follow the crowdsourced annotation
model of PPL Bench (Kulkarni et al. 2020, arXiv:2010.08886).

The example's importance sampling proposer runs Dawid-Skene EM once, then
sweeps over the items, drawing each item's true class given the classes
already drawn and EM's estimates for the rest, and finally draws prevalence and
confusion from their exact conditionals. On a small simulated data set it is
checked against the exact posterior, and its average importance weight against
the exact probability of the labels, which tests the proposal's log
probability. The evaluation suite (`cargo eval`) then simulates 100 data sets
from the prior and scores it, likelihood weighting, Dawid-Skene EM and majority
vote by the log probability each gives every item's true class, a proper
scoring rule, and by accuracy. It reports effective sample size and runtime,
and writes a plot to `target/eval/dawid_skene.svg`.

### Radar Simulation Sketch

The radar example in `examples/radar.rs` shows a richer simulation-only model.
The number of aircraft is Poisson-bounded. Each aircraft has a 3D latent path:
the first timestep is drawn from a broad Gaussian, and later timesteps move
with a narrow Gaussian transition around the previous location. Real blips are
small-Gaussian measurements around their aircraft. False blips have their own
bounded count at each timestep and broad-Gaussian locations. A deterministic
query collects the set of all real and false blip locations for every timestep.
This example is meant for forward simulation; later inference methods will make
conditioning on the generated blip sets practical.

```rust
make_model! {
    name radar;
    use ferric::distributions::MultivariateNormal;
    use ferric::distributions::Poisson;
    use nalgebra::DVector;
    use std::collections::HashSet;
    use super::BlipLocation;
    use super::{blip_covariance, origin_3d, transition_covariance, wide_covariance};

    const max_aircraft : u64;
    const max_real_blips_per_aircraft : u64;
    const max_false_blips_per_timestep : u64;
    const time_steps : u64;

    let n : u64 ~ Poisson::new(2.0) max max_aircraft;
    let aircraft_location[aircraft of n, time of time_steps] : DVector<f64> ~ if time == 0 {
        MultivariateNormal::new(origin_3d(), wide_covariance())
    } else {
        MultivariateNormal::new(
            aircraft_location[aircraft, time - 1],
            transition_covariance(),
        )
    };
    let num_real_blip[aircraft of n, time of time_steps] : u64 ~
        Poisson::new(1.2) max max_real_blips_per_aircraft;
    let real_blip_location[aircraft of n, blip of max_real_blips_per_aircraft, time of time_steps] : DVector<f64> ~
        MultivariateNormal::new(
            aircraft_location[aircraft, time],
            blip_covariance(),
        );

    let num_false_blip[time of time_steps] : u64 ~
        Poisson::new(1.0) max max_false_blips_per_timestep;
    let false_blip_location[false_blip of max_false_blips_per_timestep, time of time_steps] : DVector<f64> ~
        MultivariateNormal::new(origin_3d(), wide_covariance());

    let all_blip_locations[time of time_steps] : HashSet<BlipLocation> = {
        let mut locations = HashSet::new();
        // collect real blips and false blips for this timestep
        locations
    };

    query n;
    query all_blip_locations;
}
```

## Undefined variables

Some variables have no value in some worlds. In an urn with no marbles there
is nothing to draw, so the identity of a drawn marble, and its colour, are
undefined. To say so, end the dependency, or one of its branches, with `None`:

```rust
make_model! {
    name urn;
    use ferric::distributions::Bernoulli;
    use ferric::distributions::DiscreteUniform;
    use ferric::distributions::Poisson;

    const max_marbles : u64;
    const draws : u64;

    let n : u64 ~ Poisson::new(2.0) max max_marbles;
    let true_blue[marble of n] : bool ~ Bernoulli::new(0.5);
    let draw[d of draws] : 0..n ~ if n == 0 { None } else { DiscreteUniform::new(0, n - 1) };
    let observed_blue[d of draws] : bool ~ Bernoulli::new(if true_blue[draw[d]] { 0.9 } else { 0.1 });

    observe observed_blue;
    query n;
}
```

The rules:

- A Ferric variable never has the value `None`, so a variable cannot have an
  `Option` type. `None` therefore means two different things depending on
  where it appears, and never a value:
  - In a dependency, `None` means the variable is undefined in this world.
  - In an observation or a proposal, `None` means the value is unknown.
- `None` makes a variable undefined only where the dependency produces its
  value: the whole expression, or the last expression of an if/else branch,
  a match arm or a block. A `None` anywhere else, such as a function argument,
  is ordinary Rust.
- A dependency is an expression, not a function, so it cannot `return`.
- As in BLOG, anything that reads an undefined variable is undefined too.
  Above, `observed_blue` reads `draw`, so no `n == 0` check is needed there.
  A whole-array read such as `draw.iter()` is undefined if any cell is.
  Reads happen lazily, so a branch that is not taken does not count.
- An undefined variable can never be observed. A world in which an observed
  variable is undefined is rejected: rejection sampling draws again, and
  weighted and importance sampling give it a log weight of `-inf`.
- An array is undefined as a whole when one of its index bounds is undefined.
  Observing such an array rejects every world where it is undefined, even
  when none of its cells are known.
- A queried variable that can be undefined is returned as an `Option`:
  `Option<T>` for a scalar, `Vec<Option<T>>` for an array whose cells can be
  undefined, and `Option<Vec<T>>` for an array whose bound can be undefined
  (`Option<Vec<Option<T>>>` when both can happen). Variables that are always
  defined keep their plain types.
- A proposer must leave a variable as `None` wherever it is undefined
  (including every cell of an undefined array), and must not propose cells
  past an index bound. Doing either panics with a message naming the
  variable.
- A `None` inside a closure does not make a variable undefined, and a closure
  cannot read a variable that can be undefined.

## Available distributions

| Distribution | Domain | Parameters |
|---|---|---|
| `Bernoulli` | `bool` | `p ∈ [0, 1]` |
| `Dirac<T>` | `T` | deterministic `value` |
| `Empirical<T>` | `T` | finite weighted support |
| `Categorical` | `usize` | non-negative category weights |
| `Binomial` | `u64` | `n ≥ 1`, `p ∈ (0, 1)` |
| `BetaBinomial` | `u64` | `n ≥ 1`, `alpha > 0`, `beta > 0` |
| `DiscreteUniform` | `i64` | `a ≤ b` |
| `Geometric` | `u64` | `p ∈ (0, 1]` |
| `Hypergeometric` | `u64` | population, successes, draws |
| `NegativeBinomial` | `u64` | `r > 0`, `p ∈ (0, 1]` |
| `Poisson` | `u64` | `rate > 0` |
| `Uniform` | `f64` | `low < high` |
| `Exponential` | `f64` | `rate > 0` |
| `Normal` | `f64` | `mean`, `std_dev > 0` |
| `LogNormal` | `f64` | `mu`, `sigma > 0` |
| `Beta` | `f64` | `alpha > 0`, `beta > 0` |
| `Cauchy` | `f64` | `median`, `scale > 0` |
| `Chi` | `f64` | `k > 0` |
| `ChiSquared` | `f64` | `k > 0` |
| `Erlang` | `f64` | integer `k ≥ 1`, `lambda > 0` |
| `FisherF` | `f64` | `d1 > 0`, `d2 > 0` |
| `Frechet` | `f64` | `location`, `scale > 0`, `shape > 0` |
| `Gamma` | `f64` | `shape > 0`, `scale > 0` |
| `Gumbel` | `f64` | `mu`, `beta > 0` |
| `HalfNormal` | `f64` | `sigma > 0` |
| `InverseGamma` | `f64` | `alpha > 0`, `beta > 0` |
| `InverseGaussian` | `f64` | `mu > 0`, `lambda > 0` |
| `Laplace` | `f64` | `mu`, `b > 0` |
| `Logistic` | `f64` | `mu`, `s > 0` |
| `Pareto` | `f64` | `x_m > 0`, `alpha > 0` |
| `Rayleigh` | `f64` | `sigma > 0` |
| `StudentT` | `f64` | `df > 0` |
| `Triangular` | `f64` | `a ≤ c ≤ b`, `a < b` |
| `Weibull` | `f64` | `lambda > 0`, `k > 0` |
| `Dirichlet` | `Vec<f64>` | concentration vector, each `alpha_i > 0` |
| `Multinomial` | `Vec<u64>` | `n ≥ 1`, probability vector |
| `MultivariateNormal` | `nalgebra::DVector<f64>` | mean vector, SPD covariance matrix |
| `MultivariateStudentT` | `nalgebra::DVector<f64>` | mean vector, SPD scale matrix, `df > 0` |
| `MatrixNormal` | `nalgebra::DMatrix<f64>` | mean matrix, SPD row and column covariance matrices |
| `Wishart` | `nalgebra::DMatrix<f64>` | `df > p - 1`, SPD scale matrix |

## Documentation

Ferric's API documentation is published automatically by [docs.rs](https://docs.rs/ferric)
when a new crate version is published to crates.io. There is no separate official Rust
documentation host to push to manually; the canonical Rust crate docs live on docs.rs.

For project docs beyond API reference, keep them in this repository unless they grow into
a distinct website. A separate `Ferric-AI/docs` repo would add coordination overhead right
now, while docs.rs plus this README gives users the normal Rust discovery path.

## License

Licensed under either of

- [Apache License, Version 2.0](http://www.apache.org/licenses/LICENSE-2.0)
- [MIT license](http://opensource.org/licenses/MIT)

at your option.

### Contribution

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion
in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above,
without any additional terms or conditions.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, coverage tools, macro
expansion, and publishing instructions.
