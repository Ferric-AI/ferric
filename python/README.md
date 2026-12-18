# ferric-ppl

Python bindings for [Ferric](https://github.com/Ferric-AI/ferric), a
probabilistic programming language embedded in Rust. Write a model in
Ferric's model language, compile it from Python, and get samples back as
pandas DataFrames.

```sh
pip install ferric-ppl            # or ferric-ppl[arviz] for ArviZ conversion
```

Compiling a model needs Rust. Install it from [https://rustup.rs](https://rustup.rs).

## A first model

```python
import ferric

Grass = ferric.compile_model("""
    name grass;
    use ferric::distributions::Bernoulli;

    let rain : bool ~ Bernoulli::new(0.2);
    let sprinkler : bool ~ if rain { Bernoulli::new(0.01) } else { Bernoulli::new(0.4) };
    let grass_wet : bool ~ Bernoulli::new(
        if sprinkler && rain { 0.99 } else if sprinkler { 0.9 } else if rain { 0.8 } else { 0.0 }
    );

    observe grass_wet;
    query rain;
    query sprinkler;
""")

model = Grass(grass_wet=True)                        # constants and observations
df = model.weighted_sample(100_000, parallelism=8, seed=1)

ferric.weighted_mean(df["rain"], df["log_weight"])   # P(rain | grass is wet)
ferric.effective_sample_size(df["log_weight"])
```

Using a model takes three steps:

1. **Compile.** `ferric.compile_model(code, helpers=None, dependencies=None)`
   returns a class. `code` is the body of a `make_model! { ... }` block.
   `helpers` is Rust code placed before it, such as functions that build
   distribution parameters. `dependencies` adds crates, in `Cargo.toml`
   format: `{"statrs": "0.17"}`. The first compile on a machine builds
   ferric's dependencies and takes about half a minute. Later models take
   seconds, and a model compiled before loads from the cache at once.
2. **Instantiate** the class with the model's constants and observed values as
   keyword arguments. numpy arrays, masked arrays and pandas Series work.
   `None`, `NaN` or a masked entry in an observed array means "not observed".
3. **Sample.** Each method returns a DataFrame with one row per sample and one
   column per query (`x[0]`, `x[1]`, ... for arrays):
   - `sample(n, parallelism=None, seed=None)`: rejection sampling, for models
     whose observations are all discrete;
   - `weighted_sample(n, parallelism=None, seed=None)`: likelihood weighting,
     with a `log_weight` column;
   - `importance_sample(n, proposer, parallelism=None, seed=None)`: importance
     sampling with a proposer from `ferric.compile_proposer(Model, code)`;
   - `importance_sample_debug(n, proposer, samples_to_trace, seed=None)`: the
     same, printing the terms of the first weights.

`parallelism` is the number of threads (`0` for one per core). With a `seed`,
the same call returns the same samples whatever the parallelism.

## Helpers: Rust code before the model

A model's expressions are Rust, so anything too long to write inline can go in
`helpers`, which is placed before the model. The model imports it with
`use super::name;`, one name per `use` line.

```python
Skill = ferric.compile_model(
    helpers="""
        /// The chance that a player of skill `skill` beats an opponent of skill `opponent`.
        pub fn win_probability(skill: f64, opponent: f64) -> f64 {
            1.0 / (1.0 + (opponent - skill).exp())
        }
    """,
    code="""
        name skill;
        use ferric::distributions::Bernoulli;
        use ferric::distributions::Normal;
        use super::win_probability;

        const num_games : u64;
        const opponent[num_games] : f64;

        let skill : f64 ~ Normal::new(0.0, 1.0);
        let won[g of num_games] : bool ~ Bernoulli::new(win_probability(skill, opponent[g]));

        observe won;
        query skill;
    """,
)

model = Skill(num_games=5, opponent=[-1.0, 0.0, 0.5, 1.0, 2.0],
              won=[True, True, True, False, False])
df = model.weighted_sample(100_000, seed=1)
ferric.weighted_mean(df["skill"], df["log_weight"])   # about 0.50
ferric.weighted_std(df["skill"], df["log_weight"])    # about 0.71
```

Helpers can also define types and constants, and use crates added with
`dependencies`.

## Importance sampling with a proposer

Likelihood weighting draws the latent variables from their prior. When the
observations sit far out in the prior, few samples land near them and the
weights degenerate. A proposer draws the latent variables from a better
distribution instead. It is Rust code implementing the model's `Proposer`
trait; the model's types (`ObservedData`, `Proposal`) and `SampleRng` are
already in scope.

```python
Signal = ferric.compile_model("""
    name signal;
    use ferric::distributions::Normal;

    let signal : f64 ~ Normal::new(0.0, 10.0);
    let reading : f64 ~ Normal::new(signal, 1.0);

    observe reading;
    query signal;
""")

NearReading = ferric.compile_proposer(Signal, """
    use ferric::distributions::{Distribution, Normal};

    /// Proposes the signal from a normal centred on the reading.
    struct NearReading {
        dist: Normal,
    }

    impl Proposer<SampleRng> for NearReading {
        fn new(data: &ObservedData) -> Self {
            NearReading { dist: Normal::new(data.reading, 1.5).unwrap() }
        }

        fn propose(&self, rng: &mut SampleRng) -> Proposal {
            let signal = self.dist.sample(rng);
            let log_prob = <Normal as Distribution<SampleRng>>::log_prob(&self.dist, &signal);
            let mut proposal = Proposal::new(log_prob);
            proposal.signal = Some(signal);
            proposal
        }
    }
""")

model = Signal(reading=25.0)
lw = model.weighted_sample(10_000, seed=1)
imp = model.importance_sample(10_000, NearReading, seed=1)

ferric.effective_sample_size(lw["log_weight"])        # about 63
ferric.effective_sample_size(imp["log_weight"])       # about 8,100
ferric.weighted_mean(imp["signal"], imp["log_weight"])  # about 24.76 (exact: 24.75)
```

`propose` returns the proposed values and `log_prob`, their joint log
probability under the proposal. A field left as `None` is drawn from the prior.
To see how each weight is made up, trace the first few samples:

```python
model.importance_sample_debug(1_000, NearReading, samples_to_trace=1, seed=1)
```

```
Ferric importance sample trace #0
proposal:
  log_prob = -1.580664015310
  signal = Some(23.92614168393255)
model prior terms for proposed values:
  prior signal value 23.92614168393255: log_prob = -6.083824905597
...
final log_weight = -5.998685264985
```

## Results

- `ferric.weighted_mean`, `ferric.weighted_std` and
  `ferric.effective_sample_size` work on the `log_weight` column.
- `df.attrs["ferric"]` records the model, the sampling method and the seed.

### ArviZ

With `pip install ferric-ppl[arviz]`, `ferric.to_arviz(df)` converts samples
for ArviZ's summaries and plots. Those assume equally weighted draws, so
weighted samples are resampled in proportion to their weights first.

```python
import arviz as az

data = ferric.to_arviz(df, seed=0)        # df from the skill model above
az.summary(data)
az.plot_dist(data, var_names=["skill"])   # az.plot_posterior with ArviZ 0.x
data["posterior"].attrs["effective_sample_size"]   # ESS of the original weights
```

With ArviZ 1.x (Python 3.12 and later) `to_arviz` returns an xarray
`DataTree`; with ArviZ 0.x an `InferenceData`.

Resampling repeats heavily weighted samples, so ArviZ's own ESS estimates are
too optimistic for weighted samples; the `effective_sample_size` attribute is
the one to trust. Array-valued queries keep their shape, with one dimension
per index.

## Offline use

`python -m ferric prefetch` downloads and compiles ferric's crates ahead of
time, for example in a Docker image. `pip install ferric-ppl[offline]`
installs the sources of those crates, so nothing is downloaded from
crates.io.

## License

MIT or Apache-2.0, at your option.
