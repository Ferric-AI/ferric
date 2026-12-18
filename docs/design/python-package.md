# Design: the `ferric-ppl` Python package

Status: implemented (milestones 1–7; the first PyPI release is pending). Last
updated 2026-12-17.

## Summary

The `ferric-ppl` package (imported as `import ferric`) lets Python users write a
ferric model as Rust source in a Python string, compile it, and sample from it.
Results come back as pandas DataFrames. The workflow follows PyStan 3:
compilation happens on the user's machine with their Rust toolchain, and the
result is cached by a hash of the source.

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

model = Grass(grass_wet=True)
df = model.weighted_sample(100_000, parallelism=8)

ferric.weighted_mean(df["rain"], df["log_weight"])
ferric.effective_sample_size(df["log_weight"])
```

## Goals

- Write, compile and sample a ferric model entirely from Python, with no Rust
  project for the user to set up.
- Keep the Rust side unaware of Python. `make_model!`, the generated model code
  and user proposers behave exactly as they do in a Rust program. Everything
  Python-specific lives in a separate interface layer, the **bindings**.
- Return results as standard Python data: pandas DataFrames, with optional
  conversion to ArviZ.
- Publish to PyPI as `ferric-ppl`. The name `ferric` on PyPI belongs to an
  unrelated project; the import name is still `ferric`.

## Non-goals

- Running models without a Rust toolchain. Users must have `cargo`, as PyStan
  and CmdStanPy users must have a C++ compiler.
- An interpreter for the model language. Model expressions are Rust, so the
  model is always compiled.
- Proposers written in Python. A proposer runs once per sample, often on
  several threads; calling into Python for each one would cost more than the
  sampling and would serialize the threads on the GIL.

## Python API

Using a model takes three steps: compile, instantiate, sample.

### 1. Compile

```python
Grass = ferric.compile_model(code: str, helpers: str | None = None,
                             dependencies: dict | None = None) -> type
```

`code` is the body of a `make_model! { ... }` invocation, exactly as it would
appear in Rust, including its `name` and `use` lines. The result is a Python
class for the model. On a cache hit `compile_model` returns at once; on a miss
it runs the two-pass build described below.

`helpers` is Rust code placed before the `make_model!` invocation, at the root
of the model crate. It holds the functions, types and constants a model uses
to build its distributions, as `prevalence_prior` and `confusion_prior` do in
`ferric/examples/dawid_skene.rs`. The model reaches them the same way as in
Rust, with `use super::name;`:

```python
DawidSkene = ferric.compile_model(
    helpers="""
        pub fn prevalence_prior(num_classes: u64) -> Vec<f64> {
            vec![1.0 / num_classes as f64; num_classes as usize]
        }
        pub fn confusion_prior(num_classes: u64, expected_correctness: f64,
                               concentration: f64, true_class: u64) -> Vec<f64> { ... }
    """,
    code="""
        name dawid_skene;
        use ferric::distributions::Categorical;
        use ferric::distributions::Dirichlet;
        use super::confusion_prior;
        use super::prevalence_prior;
        ...
    """,
)
```

(The model language takes one path per `use` line; it has no `{...}` lists.)

`dependencies` adds crates to the model crate. It uses the format of a
`Cargo.toml` `[dependencies]` table: crate names map to a version string or to
a dict of Cargo keys.

```python
dependencies={"statrs": "0.17", "itertools": {"version": "0.13", "default-features": False}}
```

Both `helpers` and the model code may use these crates. The crates `ferric`
already depends on (`rand`, `rand_distr`, `rand_xoshiro`, `nalgebra`, `libm`)
are always available and need no entry. Listing one of them with an
incompatible version makes Cargo build a second copy, and values passed
between the two copies fail to type check. `ferric.rust_dependencies()` returns
the versions ferric uses, so users can match them. Path dependencies must be
absolute paths.

The class exposes the model's schema for inspection:

```python
Grass.fields        # tuple of ferric.Field(name, role, type, index_bounds, range)
Grass.fields[0].rust_type()   # 'bool'
```

`Field.type`, `index_bounds` and `range` are the JSON form of
`Model::info()` (see [Field descriptions](#field-descriptions)).

A field whose type Python cannot hold, such as a `BTreeSet`, makes
`compile_model` raise `TypeError` naming the field and its Rust type. The model
itself compiled; only the bindings refuse it.

```python
GrassProposer = ferric.compile_proposer(Grass, code: str,
                                        dependencies: dict | None = None) -> ferric.Proposer
```

`code` is Rust source that defines a type implementing the model's
`Proposer<SampleRng>` trait, as in `ferric/examples/dawid_skene.rs`. The source
is placed in a module of the model crate, `proposer`, that already has these
imports:

```rust
use super::*;                  // the helpers and everything they import
use super::__ferric_names::*;  // SampleRng
use super::grass::*;           // the model's types: Model, World, Proposal, Proposer, ...
```

Below the user's code the module gets two generated functions that return the
proposer's samplers as boxed iterators (`Box<dyn Iterator<Item =
WeightedSample>>`). The bindings crate calls those, so it never names the
proposer's type, which may be private to the module.

The proposer may use the model's helpers, its dependencies, and its own
`dependencies`, given in the same format as for `compile_model`. A crate listed
by both the model and the proposer must have the same specification;
otherwise `compile_proposer` raises `ValueError`. The proposer's type name is
found from its `impl ... Proposer<...> for Name` line. Exactly one such line
must be present; otherwise `compile_proposer` raises `ferric.CompileError`.

### 2. Instantiate

```python
model = Grass(grass_wet=True)
```

The keyword arguments are the model's constants and observed variables, the
same fields as the generated Rust `Model` struct. Each one is required, and
unknown names are an error. Values are converted as follows:

| Model type | Python value accepted |
|---|---|
| `bool` | `bool`, `numpy.bool_` |
| integer types, range types `0..n` | `int`, numpy integer, a float with a whole value |
| `f64`, `f32` | `float`, `int`, numpy float |
| `String` | `str` |
| nalgebra vector | flat sequence or 1-d array |
| nalgebra matrix | sequence of rows or 2-d array |
| sized array constant `[T; K]` | sequence or array of length `K` |
| observed indexed variable (`Vec<Option<T>>`) | sequence, array, pandas Series; `None`, `NaN`, `pd.NA` or a masked entry means "not observed" |

A value of the wrong type raises `TypeError` (or `OverflowError` for an integer
out of the type's range) naming the field. The constructor then builds a
sampler once, which runs the model's own checks of sizes and ranges (for
example a value outside `0..n`); a failure there raises `RuntimeError` with the
model's message. Instances are immutable; to change the data, create a new
instance.

### 3. Sample

Each method draws `num_samples` samples and returns a `pandas.DataFrame` with
one row per sample. The names mirror the Rust methods.

```python
model.sample(num_samples, parallelism=None, seed=None)                       # Model::sample_iter
model.weighted_sample(num_samples, parallelism=None, seed=None)              # Model::weighted_sample_iter
model.importance_sample(num_samples, proposer, parallelism=None, seed=None)  # Model::importance_sample_iter
model.importance_sample_debug(num_samples, proposer, samples_to_trace, seed=None)
                                                    # Model::importance_sample_iter_debug
```

- `parallelism` is passed to `Samples::parallelism`. `None` means sampling
  happens on the calling thread.
- `seed` is an integer passed to `Samples::seed`. With a seed, the same call
  returns the same DataFrame every time, whatever the `parallelism`. With
  `None`, the sampler seeds itself from the operating system. See
  [Seeding](#seeding).
- `importance_sample_debug` prints a trace of the first `samples_to_trace`
  samples (proposal, prior terms, likelihood terms, final weight), then
  continues without tracing. The trace is written to Python's `sys.stdout`, so
  it appears in a notebook cell, not in the terminal that started Jupyter. Like
  the Rust method it samples on the calling thread only, so it takes no
  `parallelism`. See [Debug traces](#debug-traces).
- `sample` is rejection sampling. It is only valid when every observed variable
  is discrete; with a continuous observation it would loop forever. The schema
  says which observed fields are continuous, so `sample` raises `ValueError`
  for such models instead of hanging.
- `weighted_sample` is likelihood weighting. A model that observes a
  deterministic variable has no `weighted_sample_iter` in Rust, so for such a
  model `weighted_sample` raises `TypeError`.
- `importance_sample` requires a proposer compiled for this model's class. A
  proposer from a different model raises `TypeError`.
- `seed` must be an integer in `[0, 2**64)`.
- The GIL is released while sampling. The sampler runs on a worker thread; the
  calling thread waits for it in 100 ms steps, checking for signals between
  them, so Ctrl-C interrupts a long run with `KeyboardInterrupt`. The worker is
  told to stop and is given two seconds to finish.

#### DataFrame layout

- One column per `query` variable, in declaration order. `weighted_sample` and
  `importance_sample` add a final `float64` column, `log_weight`.
- Scalar columns use plain numpy dtypes. Integer types widen to `int64` (signed)
  or `uint64` (unsigned) and `f32` to `float64`, so the bindings need only
  five column kinds. `String` columns use pandas' string dtype.
- Indexed variables and nalgebra values are flattened into one column per
  element: `true_blue[0]`, `true_blue[1]`, …, and `sigma[0,1]` for two
  dimensions. Every column then holds one plain type, which pandas handles
  well.
- The number of columns for an indexed variable is fixed once the model is
  instantiated, so every sample has the same columns. An index bounded by a
  constant or literal has exactly that many columns. An index bounded by a
  random variable must declare a maximum (`let n : u64 ~ ... max max_marbles;`,
  required by the model language), and it gets `max_marbles` columns. In a
  sample where `n` is smaller, the columns past `n` are missing values. Only
  these columns use pandas nullable dtypes (`boolean`, `Int64`, `UInt64`,
  `Float64`).
- A query variable that may be undefined in a world (its Rust type is
  `Option<T>`) is missing in the rows where it is undefined, again with a
  nullable dtype.
- `df.attrs["ferric"]` records the model name, the sampling method, the seed,
  the proposer (for importance sampling) and each query field's shape.
  `to_arviz` uses it to rebuild array shapes.

### Helpers

These are plain functions in `ferric`. They accept pandas Series or numpy
arrays and match the Rust functions in `ferric/src/lib.rs`:

```python
ferric.effective_sample_size(log_weights) -> float
ferric.weighted_mean(values, log_weights) -> float
ferric.weighted_std(values, log_weights) -> float
```

They are written in numpy; they do not call into Rust.

```python
ferric.to_arviz(df, num_draws=None, seed=None)
```

ArviZ is an optional dependency (`pip install ferric-ppl[arviz]`). ArviZ
summaries and plots assume equally weighted draws, so `to_arviz` uses
importance resampling: it draws `num_draws` rows (default: the number of rows)
with probability proportional to `exp(log_weight)`, using systematic
resampling seeded with `seed`. A DataFrame without `log_weight`, from rejection
sampling, is converted as is. Array-valued variables get their shapes back from
`df.attrs["ferric"]`. String columns are left out, with a warning. The result
has a `posterior` group with one chain, and the effective sample size of the
weights is stored in that group's attributes. If that ESS is below a tenth of
`num_draws`, `to_arviz` warns that the draws are highly duplicated.

With ArviZ 1.x the result is an xarray `DataTree`; with ArviZ 0.x it is an
`InferenceData`.

### Errors

- `ferric.ToolchainError`: `cargo` is missing or older than the version ferric
  requires (`rust-version` in `ferric/Cargo.toml`). The message says how to
  install Rust.
- `ferric.CompileError`: the user's model or proposer did not compile. The
  message is cargo's rendered diagnostic, with file paths and line numbers
  rewritten to point into the user's string (`--> code, line 4, column 22`).
  It is also raised for a model with no `name` line, a proposer without
  exactly one `impl ... Proposer<...> for` line, and, with
  `ferric-ppl-offline` installed, for dependencies its vendored crates lack.
- `TypeError` and `ValueError` for bad arguments, before anything is compiled.
- Rust panics during sampling (for example a range check failing) become
  `RuntimeError` with the panic message. A panic must not abort the Python
  process.

## Architecture

There are three layers, and only the last knows about Python:

1. **`ferric` and `ferric-macros`.** They gain three language-neutral
   additions, each useful to Rust programs on its own: field descriptions,
   seeding, and a destination for debug traces (see
   [Changes to the Rust crates](#changes-to-the-rust-crates)).
2. **The user's code.** The model and optional proposer, compiled as an
   ordinary Rust library crate. It is the same code a Rust program would
   compile.
3. **The bindings.** These make up the interface layer:
   - `ferric-pyo3`, a hand-written Rust support crate built on PyO3. It
     converts Python values to Rust (`FromPy`), flattens samples into columns
     (`ToCells`, `Rows`), runs samplers with the GIL released while checking
     for signals, and turns panics into Python exceptions. Columns go to
     Python as raw bytes plus a missing-value mask; `_model.py` wraps them in
     numpy arrays and assembles the DataFrame, so the Rust side needs no
     `numpy` crate.
   - A small bindings crate generated for each model. It converts each field
     with concrete types and registers the Python module.

## Changes to the Rust crates

### Field descriptions

The bindings must know each field's name, role and concrete type. Only the
macro knows which names are constants, observations and queries, and only the
compiler knows concrete types such as the `K` in `[f64; K]`. So the macro
emits, alongside the structs it already generates, functions that list the
fields and let the compiler fill in the types. Model authors write nothing new.

In the `ferric` crate (`ferric/src/core/describe.rs`):

```rust
pub struct ModelInfo {
    pub name: &'static str,
    pub fields: Vec<FieldInfo>,     // constants, observed, then queries, in struct order
    pub weighted: bool,             // whether weighted_sample_iter exists
}

pub struct FieldInfo {
    pub name: &'static str,
    pub role: FieldRole,            // Constant, Observed or Query
    pub ty: TypeDesc,               // the Rust type of the struct field
    pub index_bounds: Vec<IndexBound>, // one per index of an indexed variable
    pub range: Option<Size>,        // the `n` of a range type `0..n`
}

pub enum TypeDesc {
    Scalar(ScalarKind),             // bool, i8..i64, isize, u8..u64, usize, f32, f64, String
    Option(Box<TypeDesc>),          // undefined, or not observed
    List(Box<TypeDesc>),            // Vec<T>
    Array(Box<TypeDesc>, usize),    // [T; N]
    Matrix { elem: Box<TypeDesc>, rows: Option<usize>, cols: Option<usize> }, // nalgebra; None = dynamic
    Opaque(&'static str),           // anything else, by std::any::type_name
}

pub enum IndexBound {
    Exactly(Size),                  // a literal or constant bound
    AtMost(Size),                   // a random bound; its `max` gives the limit
    Variable(&'static str),         // a deterministic bound: known only per sample
}

pub enum Size { Literal(u64), Constant(&'static str) }

pub trait Describe { fn describe() -> TypeDesc; }

impl ModelInfo { pub fn to_json(&self) -> String; }   // no serde dependency
```

`Describe` is implemented for the scalar types, `String`, `Option`, `Vec`,
arrays and nalgebra matrices. The macro does not require it: it describes each
field through an autoref-specialization probe, so a field of any other type is
described as `Opaque` instead of failing to compile. Models with such fields
keep working in Rust; only the Python bindings refuse them.

Generated by `make_model!`, for the grass model:

```rust
impl Model {
    pub fn info() -> ferric::ModelInfo {
        ferric::ModelInfo {
            name: "grass",
            weighted: true,
            fields: vec![
                ferric::FieldInfo { name: "grass_wet", role: ferric::FieldRole::Observed,
                                    ty: /* describe bool */, index_bounds: vec![], range: None },
                /* rain and sprinkler, role Query */
            ],
        }
    }
}
```

This is useful to Rust users too, for example to write CSV headers or build a
command-line front end. Nothing in it mentions Python.

Sizes the compiler resolves, such as a sized array's length, are recorded as
numbers. Index bounds name the literal or constant that gives the length or
the maximum. The macro already has this information, because the model
language requires a `max` on every random index bound. Once a model is
instantiated and its constants are known, the bindings know the exact columns
of every query field bounded by `Exactly` or `AtMost`. A field indexed by a
deterministic variable (`Variable`) gets the columns that occur in the
samples, with missing values where a sample is shorter.

### Seeding

Before this change the generated samplers drew from `rand::thread_rng()`, and
parallel samples arrived in the order threads finished them. Neither could be
reproduced. The changes:

- **One random number generator type.** `ferric::SampleRng` is a newtype
  around Xoshiro256++ (from `rand_xoshiro`) that implements `RngCore`.
  Generated samplers use it in place of `ThreadRng`. This is a breaking change
  for proposers: they implement `Proposer<SampleRng>` (or stay generic over
  `R: Rng`), and the `dawid_skene` example changed accordingly.
- **A seed on the sampler.** `Samples::seed(seed: u64)` is a builder like
  `Samples::parallelism`. Calling it after the first sample panics:

  ```rust
  model.weighted_sample_iter().seed(42).parallelism(8).take(10_000)
  ```

  Without it, the sampler picks a seed with `rand::random()`.
- **One stream per sample.** Before drawing sample `i`, the generator is
  reseeded from `splitmix64(splitmix64(seed) ^ i)`. That covers every retry of
  a rejection sample and every call to `Proposer::propose`. A worker thread
  takes the next sample index from a shared atomic counter, so sample `i` is
  the same whichever thread draws it. Reseeding Xoshiro is cheap: with it the
  release grass example runs faster than it did with `ThreadRng`, while a first
  version that repositioned a ChaCha12 stream per sample made weighted
  sampling five times slower.
- **Index order when seeded.** A seeded parallel sampler returns samples in
  index order, holding early ones in a reorder buffer (a `BTreeMap`). With the
  same seed, `parallelism=None` and `parallelism=8` return the same samples in
  the same order. Each thread may draw up to four samples ahead, so one slow
  rejection sample does not stall the others. Unseeded parallel samplers keep
  returning samples as they finish.
- **Samplers start lazily.** `Samples::lazy` defers building the iterator until
  the first `next()`, so `seed` and `parallelism` can still be applied.
  `Samples::lazy_sequential` does the same for samplers that cannot run in
  parallel, such as the debug sampler; calling `parallelism` on it panics.

### Debug traces

`importance_sample_iter_debug` prints its trace with `println!`. From Python,
that goes to the process's standard output, which a notebook does not show.
The change is a variant that takes the destination:

```rust
pub fn importance_sample_iter_debug_to<P, W: std::io::Write + Send + 'static>(
    &self, samples_to_trace: usize, out: W,
) -> ferric::Samples<ImportanceWorld<SampleRng, P>>
```

`importance_sample_iter_debug` becomes a call to it with `std::io::stdout()`.
The generated trace code writes to the world's writer instead of calling
`println!`. Rust users can now send a trace to a file or a buffer as well.

In the bindings, the writer buffers one traced sample at a time, then takes
the GIL and writes the text to `sys.stdout`. The debug sampler runs on the
calling thread only, so this adds no contention. Nothing else in the design
changes.

## Build pipeline

### Cache

Each compiled model lives in a cache directory:

- Location: `$FERRIC_CACHE_DIR` if set, otherwise the platform user cache
  directory (`~/.cache/ferric` on Linux, `~/Library/Caches/ferric` on macOS,
  `%LOCALAPPDATA%\ferric\cache` on Windows). `python -m ferric cache-dir`
  prints it.
- Key: the first 16 hex digits of a SHA-256 over the model source, the
  helpers, the dependencies, the proposer source and its dependencies (if
  any), the `ferric-ppl` version, a fingerprint of the vendored ferric crates'
  sources, the `rustc -vV` output, the Python interpreter's tag (version, ABI
  and platform), and whether `ferric-ppl-offline` is installed. Changing any of
  these gives a new entry. A path dependency's contents are not in the key, so
  an entry with path dependencies always runs `cargo build`; when nothing
  changed, Cargo finishes at once.
- A Cargo target directory per interpreter, `<cache>/target/<python tag>`, is
  shared by every model built for that interpreter. It holds the compiled
  dependencies (`rand`, `nalgebra`, `pyo3`, the ferric crates). The first model
  compiled takes about half a minute; later models reuse those builds and
  compile only their own crates, in a few seconds.
- Cargo already serializes builds that share a target directory. A lock file
  per entry, `<cache>/locks/<key>.lock`, taken with the `filelock` package,
  keeps concurrent processes (for example parallel test workers) from writing
  the same workspace or extension file at once. The finished extension is
  written under a temporary name and renamed into place, so a reader never sees
  a partial file.
- `ferric.clear_cache()` (or `python -m ferric clear-cache`) deletes the cache
  and returns the files it could not remove.

### Workspace layout

```
<cache>/models/<key>/
  Cargo.toml          workspace: model and describe; bindings added in pass 2
  Cargo.lock          copied from the wheel, so dependency versions are pinned
  .cargo/config.toml  only with ferric-ppl-offline: crates.io -> vendored sources
  model/              lib ferric_model_<key>:
    src/helpers.rs      the helpers
    src/lib.rs          include!("helpers.rs"); make_model! { <code> }
    src/proposer.rs     with a proposer: imports, <proposer code>, entry points
  describe/           bin: prints Model::info().to_json()
  bindings/           cdylib _ferric_<key>, generated in pass 2
  schema.json         output of pass 1
  _ferric_<key>.<ext> the built extension, named with the interpreter's suffix
```

The module is named `_ferric_<key>`, so several models can be loaded in one
interpreter. Generated crates depend on the vendored ferric crates by absolute
path, and on ferric's third-party crates at the same versions, so the helpers
can name them.

### Pass 1: compile the user's code and read its schema

1. Write `model/` and `describe/`.
2. Run `cargo build --release --message-format=json -p describe-<key>`, then
   run the binary and save its output to `schema.json`.
3. Refuse fields whose type contains an `Opaque` part with `TypeError`.

Errors in the user's code appear here, before any generated Python code is
involved, so every diagnostic points at the user's own source. The helpers,
the model code and the proposer are each placed at a known line offset in
`model/src`, so the Python side rewrites the `-->` lines and gutter line
numbers in cargo's rendered diagnostics to name the argument and the line in
it, for example `--> helpers, line 3, column 9`.

### Pass 2: generate and compile the bindings

1. From `schema.json`, generate `bindings/src/lib.rs`: a
   `#[pyclass(frozen)]` for the model whose `#[new]` converts each input field
   with its concrete type, and sampling methods that call the model's Rust
   iterators through `ferric-pyo3::run`, which fills one column per query
   cell. `weighted_sample` is generated only for weighted models, and
   `importance_sample` only when a proposer is compiled in.
2. Run `cargo build --release -p _ferric_<key>`. The `model` crate is already
   built, so only the bindings compile.
3. Copy the cdylib to `_ferric_<key><suffix>` and import it with
   `importlib.util.spec_from_file_location`.

The bindings crate uses PyO3's `extension-module` feature and
`pyo3-build-config` in `build.rs` to get the right link arguments for the
platform (on macOS, `-undefined dynamic_lookup`). `PYO3_PYTHON` is set to
`sys.executable`, so the extension targets the running interpreter.

### Proposers

`compile_proposer(Grass, code)` creates a new cache entry keyed on both
sources. It adds the proposer as the `proposer` module of the `model` crate
(it needs the model's types) and runs both passes. The generated bindings
then include `importance_sample` and `importance_sample_debug`, which call the
entry points generated in `proposer.rs`. The shared target directory keeps
this fast.

The returned `ferric.Proposer` holds the combined module and the key of the
model it was built for. `model.importance_sample(n, proposer)` checks that
key, then builds the combined module's model from the instance's inputs (once
per proposer, then cached on the instance) and samples from it.

## Prefetching and offline use

The first `compile_model` on a machine downloads ferric's third-party crates
(`rand`, `nalgebra`, `pyo3`, …) from crates.io and compiles them, which takes
about half a minute. Two features move that work earlier,
for example into a Docker image build, a CI setup step, or onto a machine
before it goes offline.

### `ferric.prefetch()`

```python
ferric.prefetch(dependencies: dict | None = None)
```

`prefetch` downloads ferric's crates and compiles them into the shared target
directory. It does this by building a small built-in model through both passes,
so every crate a real model needs is ready afterwards. `dependencies`, in the
same format as for `compile_model`, adds the user's own crates to the download
and build. The same thing is available from the command line, which suits
Dockerfiles:

```sh
python -m ferric prefetch
python -m ferric prefetch --dependency statrs=0.17
```

Downloaded crates go to Cargo's own registry cache (`$CARGO_HOME`, by default
`~/.cargo`), and compiled ones to ferric's cache directory. An image that
prefetches should keep both, so it should set `CARGO_HOME` and
`FERRIC_CACHE_DIR` to directories inside the image.

After a prefetch, compiling a model needs no network as long as it adds no new
crates. Setting Cargo's own `CARGO_NET_OFFLINE=true` makes Cargo fail at once,
instead of waiting for a network timeout, when something is missing.

### `pip install ferric-ppl[offline]`

pip cannot run code when it installs a wheel, so installation cannot prefetch.
The `offline` extra does the download half instead. It installs a companion
package, `ferric-ppl-offline`, that holds the source of every third-party crate
in ferric's `Cargo.lock`, produced with `cargo vendor`. When that package is
installed, generated workspaces point Cargo's crates.io source at it, so
ferric's own crates never come from the network:

```toml
# written into <cache>/<hash>/.cargo/config.toml when ferric-ppl-offline is installed
[source.crates-io]
replace-with = "ferric-vendored"

[source.ferric-vendored]
directory = "<site-packages>/ferric_offline/vendor"
```

- The first model still compiles ferric's crates; only the download is gone.
  `python -m ferric prefetch` after installing does both.
- Crates in a model's `dependencies` are not in the companion package. With the
  vendored source in use, Cargo cannot fetch them, so `compile_model` checks
  the vendor directory first and raises `CompileError` naming the missing
  crates. Path and git dependencies are not checked. A user who needs extra crates offline runs
  `prefetch(dependencies=...)` while online instead of using the extra.
- The companion package is large (a 7.6 MB wheel, 33 MB installed, 45
  crates, mostly `nalgebra`, `pyo3` and their dependencies), which is why it is
  an extra and not part of the main wheel.
- `ferric-ppl-offline` has the same version as `ferric-ppl`, and the extra pins
  it exactly (`ferric-ppl-offline==X.Y.Z`), so the vendored crates always match
  the lock file in the wheel.

## Packaging

- PyPI distribution `ferric-ppl`, import package `ferric`.
- The wheel is pure Python (`py3-none-any`). It contains no compiled code and
  is about 190 KB.
- The wheel includes the sources of `ferric`, `ferric-macros` and
  `ferric-pyo3` under `ferric/_vendor/`, plus a `Cargo.lock`. Generated
  workspaces depend on these by path, so a given `ferric-ppl` release always
  builds against the Rust code from the same commit. Third-party crates are
  fetched from crates.io on the first build, at the versions in the lock file.
- Required dependencies: `numpy`, `pandas`, `filelock`. Optional extras:
  `arviz` installs `arviz` (and with it `xarray`); `offline` installs
  `ferric-ppl-offline`, the vendored crate sources described above.
- `ferric-ppl-offline` is a second pure-Python distribution, built and
  published from the same tag as `ferric-ppl`.
- Supported Python versions: 3.11 and later (for `tomllib`, and because
  pandas 3 needs it).
- Versions move in lockstep: `ferric-ppl` X.Y.Z is released from the same tag
  as the `ferric` and `ferric-macros` crates X.Y.Z.

## Repository layout

The package lives in this repository, so the vendored crate sources and the
Python package always come from the same commit.

```
ferric/                Rust core; ModelInfo, Describe, SampleRng, Samples::seed
ferric-macros/         also emits info(); seeded RNG; trace writer
python/
  pyproject.toml       name = "ferric-ppl"; hatchling build backend
  hatch_build.py       build hook: stages the Rust crates into the wheel and sdist
  tools/rust_stage.py  copies the crates and writes Cargo.lock; runs cargo vendor
  ferric-pyo3/         Rust support crate for the bindings (PyO3)
  src/ferric/
    __init__.py        public API
    _compile.py        compile_model, compile_proposer, the two passes
    _codegen.py        generates the workspace, describe and bindings crates
    _cargo.py          runs cargo, rewrites diagnostics
    _cache.py          cache location, keys, locking
    _sources.py        finds the ferric crates: _vendor/ or the checkout
    _toolchain.py      finds cargo and checks its version
    _model.py          model classes, input conversion, DataFrame assembly
    _stats.py          effective_sample_size, weighted_mean, weighted_std
    _arviz.py          to_arviz
    _prefetch.py       prefetch, rust_dependencies
    __main__.py        python -m ferric prefetch | cache-dir | clear-cache
    _vendor/           filled in at build time, not checked in
  offline/
    pyproject.toml     name = "ferric-ppl-offline"
    hatch_build.py     runs cargo vendor at build time
    src/ferric_offline/vendor/   the vendored crates, not checked in
  tests/
```

`python/ferric-pyo3` is its own Cargo workspace, not a member of the root one,
so building and testing the Rust crates does not need a Python installation.
The Python CI job runs its tests (`cargo test --lib`). It is not published to
crates.io.

In an editable install (`pip install -e python`) the package uses the crates
in the checkout directly, so Rust changes take effect on the next compile.

## Testing

- **Rust:** unit tests for `Describe`, `TypeDesc` and the JSON writer
  (`ferric/src/core/describe.rs`); `ferric/tests/model_info.rs` checks that
  `info()` lists the right names, roles, types, bounds and ranges for scalar,
  range, sized array, nalgebra, indexed, undefined and opaque fields. Seeding
  tests in `ferric/tests/parallel.rs` and `ferric/src/core/parallel.rs` check
  that the same seed gives identical samples for every sampler, sequentially
  and with several thread counts, that unseeded runs differ, and that the debug
  sampler writes its trace to the given writer.
- **Python (pytest, `python/tests`):** the grass model end to end (estimates,
  layout, seeds, parallelism, cache hits); every value type in both directions
  (`test_kinds.py`), including indexed variables bounded by a `max`, undefined
  values, numpy, masked and pandas inputs; proposers with helpers and a path
  dependency, and debug traces captured from `sys.stdout`
  (`test_proposer.py`); compile error rewriting for each source argument and
  argument checks (`test_errors.py`); Ctrl-C, concurrent compiles, the
  statistics helpers, `to_arviz`, prefetch with `CARGO_NET_OFFLINE`, the
  command line and the offline package's missing-crate error
  (`test_runtime.py`). Tests that compile models share one cache directory per
  session, or `$FERRIC_CACHE_DIR` if set.
- **CI (`.github/workflows/python.yml`):** a matrix over Linux and macOS and
  Python 3.11 and 3.13. It tests `ferric-pyo3`, installs the package from
  source (which runs the build hook) and runs pytest against the installed
  copy, from outside the checkout. A separate job builds both wheels, installs
  them, and compiles and samples a model with an empty `CARGO_HOME` and
  `CARGO_NET_OFFLINE=true`.
- **Release (`.github/workflows/python-release.yml`):** on a `v*` tag, checks
  that every version number matches the tag, builds sdists and wheels for both
  packages, and publishes them with PyPI trusted publishing.

## Milestones

Milestones 1–7 are done. Milestone 8 has its workflows; the first release
needs the PyPI projects and their trusted publishers set up.

1. **Field descriptions.** `Describe`, `TypeDesc`, `FieldInfo` and
   `ModelInfo` in `ferric`, plus `info()` generated by the macro, with tests. Rust only;
   useful on its own.
2. **Seeding and trace output.** `SampleRng`, `Samples::seed`, a stream per
   sample, ordered seeded output, and `importance_sample_iter_debug_to`.
   Rust only; a breaking change for proposers, released as a new minor
   version of the crates.
3. **End to end for scalars.** `ferric-pyo3`, the two-pass pipeline, the
   cache and `compile_model` (with `helpers` and `dependencies`) for the
   `grass` example, with `sample` and `weighted_sample`.
4. **All value types.** Indexed (fixed and `max`-bounded), range, nalgebra and
   nullable fields, in both directions.
5. **Proposers.** `compile_proposer`, `importance_sample` and
   `importance_sample_debug`, porting the `dawid_skene` model, helpers and
   proposer.
6. **Helpers.** `effective_sample_size`, `weighted_mean`, `weighted_std`,
   `to_arviz`.
7. **Prefetch and offline.** `ferric.prefetch()`, `python -m ferric prefetch`,
   and the `ferric-ppl-offline` package with the `offline` extra.
8. **Release.** Vendoring, wheel builds, CI matrix, first `ferric-ppl` and
   `ferric-ppl-offline` releases on PyPI.

## Platform notes

### Windows

Windows is untested and not part of CI. PyO3 and Cargo support it, and nothing
in the design is specific to Linux or macOS, so it should work. If Windows
support becomes a goal, three behaviors need handling and testing. None
changes the design:

- Windows keeps a loaded `.pyd` locked, so it cannot be deleted or replaced
  while any Python process has the model imported. `ferric.clear_cache()`
  must skip such files and report them instead of failing partway. Rebuilds
  are not affected, because a changed source gets a new hash and a new file
  name.
- Renaming a finished build onto a file that is in use fails. Each name is
  written at most once, because names come from the hash, so `compile_model`
  checks for an existing file before building.
- Cargo's build paths under the cache directory can pass Windows's
  260-character path limit. Short entry names (a truncated hash) keep the
  paths within it.
