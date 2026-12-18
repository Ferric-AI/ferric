# ferric-ppl

Python bindings for [Ferric](https://github.com/Ferric-AI/ferric), a
probabilistic programming language embedded in Rust. Write a model in
Ferric's model language, compile it from Python, and get samples back as
pandas DataFrames.

```sh
pip install ferric-ppl            # or ferric-ppl[arviz] for ArviZ conversion
```

Compiling a model needs Rust. Install it from <https://rustup.rs>.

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
   ferric's dependencies and takes about a minute. Later models take seconds,
   and a model compiled before loads from the cache at once.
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

## Results

- `ferric.weighted_mean`, `ferric.weighted_std` and
  `ferric.effective_sample_size` work on the `log_weight` column.
- `ferric.to_arviz(df)` returns an ArviZ `DataTree` (with
  `pip install ferric-ppl[arviz]`). It resamples weighted samples so that
  ArviZ's summaries and plots, which assume equally weighted draws, are
  correct.

## Offline use

`python -m ferric prefetch` downloads and compiles ferric's crates ahead of
time, for example in a Docker image. `pip install ferric-ppl[offline]`
installs the sources of those crates, so nothing is downloaded from
crates.io.

## License

MIT or Apache-2.0, at your option.
