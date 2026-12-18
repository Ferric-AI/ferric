# ferric-ppl-offline

The sources of every third-party Rust crate that
[ferric-ppl](https://pypi.org/project/ferric-ppl/) compiles models with, as
produced by `cargo vendor`. With this package installed, ferric-ppl builds
models without downloading anything from crates.io.

Install it through ferric-ppl's extra, which pins the matching version:

```sh
pip install "ferric-ppl[offline]"
```

Crates that a model lists in its own `dependencies` are not included. For
those, run `ferric.prefetch(dependencies=...)` while online, without this
package.
