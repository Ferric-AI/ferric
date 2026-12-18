# Contributing to Ferric

## 1. Install Rust

If you haven't installed Rust yet, follow the official installation instructions:
[Install Rust and Cargo](https://doc.rust-lang.org/cargo/getting-started/installation.html)

Once installed, keep your toolchain up to date:

```bash
rustup update stable
```

## 2. Install Coverage Tools

We use `cargo-llvm-cov` for accurate, source-based code coverage.

```bash
rustup component add llvm-tools-preview
cargo install cargo-llvm-cov --locked
```

## 3. Running Tests

```bash
cargo test
```

Runs that are too slow for CI, such as comparing samplers on larger data sets,
belong in the evaluation suite: integration tests in `ferric/tests/eval_*.rs`
marked `#[ignore = "evaluation suite; run with `cargo eval`"]`. `cargo test`
compiles them but skips them, and CI runs only `cargo test`. Run the suite,
in release mode and with its output shown, with:

```bash
cargo eval
```

`cargo eval` is an alias defined in `.cargo/config.toml`.

### The Python package

The `ferric-ppl` package lives in `python/`. Its support crate,
`python/ferric-pyo3`, is a separate Cargo workspace, so the root `cargo test`
neither builds it nor needs Python. To work on the package, use a virtual
environment with an editable install, which compiles models against the crates
in this checkout:

```bash
cd python
python3 -m venv .venv            # Python 3.11 or later
.venv/bin/pip install -e ".[arviz]" pytest
.venv/bin/pytest -q
cargo test --lib --manifest-path ferric-pyo3/Cargo.toml
```

The tests compile models, which takes about half a minute the first time.
Set `FERRIC_CACHE_DIR` to a fixed directory to keep the compiled crates between
runs. To check the packages as users get them, build the wheels with
`python -m build python` and `python -m build python/offline`, install them in
a fresh environment, and run pytest from outside the checkout. CI does both;
see `.github/workflows/python.yml`.

## 4. Generating Coverage Reports

View in browser (HTML):

```bash
cargo +nightly llvm-cov --workspace --doctests --html --open
```

Generate LCOV (for Coveralls/IDEs):

```bash
cargo +nightly llvm-cov --workspace --doctests --lcov --output-path lcov.info
```

Console summary:

```bash
cargo +nightly llvm-cov --workspace --doctests
```

## 5. IDE Integration

If you use VS Code, install the **Coverage Gutters** extension. After generating an `lcov.info` file, click **Watch** in the bottom status bar to see line-by-line coverage (green/red highlights) directly in your editor.

## 6. Expanding Macros

To expand the `make_model!` macro for debugging, install:

```bash
rustup component add rust-src
cargo install --locked cargo-expand
```

Then expand any example:

```bash
cargo expand --example grass --package ferric
cargo expand --example grass --package ferric > expanded_grass.rs
```

## 7. Crate Structure

Ferric uses two crates:

- **`ferric-macros`** — the `make_model!` procedural macro. Rust requires procedural
  macros to live in their own dedicated crate (`proc-macro = true`); a proc-macro crate
  can only export proc macros, so this crate cannot be merged into `ferric`.
- **`ferric`** — the runtime library: distributions, sampling utilities, and the
  re-exported `make_model!` macro.

The Python package adds a third crate, **`python/ferric-pyo3`**, which holds
the PyO3 code the generated bindings use. It is not published to crates.io;
the `ferric-ppl` wheel carries its source along with `ferric` and
`ferric-macros`.

## 8. Publishing to crates.io

Follow this sequence to publish both crates:

**1. Run tests and build locally:**

```bash
cargo test --workspace
cargo build --release
```

**2. Sync versions.** In both `ferric-macros/Cargo.toml` and `ferric/Cargo.toml`, set
the same release version (e.g. `0.1.4`). Ensure the path dependency in `ferric/Cargo.toml`
also pins the version:

```toml
ferric-macros = { path = "../ferric-macros", version = "0.1.4" }
```

Set the same version for the Python packages: `__version__` in
`python/src/ferric/__init__.py` and `python/offline/src/ferric_offline/__init__.py`,
`version` in `python/offline/pyproject.toml`, and the `ferric-ppl-offline==`
pin in `python/pyproject.toml`. The Python release workflow refuses a tag that
does not match all of them.

**3. Authenticate with crates.io:**

```bash
cargo login <CRATES_IO_TOKEN>
# or for CI
export CARGO_REGISTRY_TOKEN=<CRATES_IO_TOKEN>
```

**4. Publish `ferric-macros` first** (proc-macro dependency must be published before the
crate that depends on it):

```bash
cargo package --manifest-path ferric-macros/Cargo.toml
cargo publish --manifest-path ferric-macros/Cargo.toml --dry-run
cargo publish --manifest-path ferric-macros/Cargo.toml
```

Wait 30–60 s for the crates.io index to update.

**5. Publish `ferric`:**

```bash
cargo package --manifest-path ferric/Cargo.toml
cargo publish --manifest-path ferric/Cargo.toml --dry-run
cargo publish --manifest-path ferric/Cargo.toml
```

**6. Tag the release:**

```bash
git tag -a v0.1.4 -m "Release v0.1.4"
git push origin HEAD
git push origin --tags
```

Pushing the tag runs `.github/workflows/python-release.yml`, which builds
`ferric-ppl` and `ferric-ppl-offline` and publishes them to PyPI with trusted
publishing. Before the first release, add this repository and workflow as a
trusted publisher for both PyPI projects, with the environment `pypi` for
`ferric-ppl` and `pypi-offline` for `ferric-ppl-offline` (PyPI accepts each
repository, workflow and environment for only one pending project), and
create both environments in the repository settings.

**7. Post-release housekeeping:**

- Move `Unreleased` changes into the released section of `CHANGELOG.md` and add a new
  `Unreleased` heading.
- Bump the next development version if you follow a `X.Y.Z-dev` workflow.

### Notes on crates.io and docs.rs

crates.io renders the `readme` field (the `README.md`). docs.rs renders the crate-level
`//!` documentation from `lib.rs`. Keep these distinct:

- **README** — installation, quick-start example, user-facing API guide.
- **`lib.rs` `//!`** — brief module overview, cross-links to key types and functions.

Duplicating large blocks between the two causes the crates.io and docs.rs pages to look
redundant when a user navigates between them.

docs.rs builds and publishes the official Rust API documentation automatically after each
successful `cargo publish`. You do not manually upload generated HTML to docs.rs. To check
the docs before publishing, run:

```bash
cargo doc --workspace --no-deps
```

If the project later needs narrative docs beyond API reference and README material, prefer
adding them under this repository first (for example `docs/`). Use a separate
`Ferric-AI/docs` repository only if the docs become an independent website or need their
own deployment pipeline.
