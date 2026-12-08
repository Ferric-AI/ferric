// Copyright 2022 The Ferric AI Project Developers
// A dependency is an expression, not a function, so it cannot `return`.
use ferric::make_model;

make_model! {
    name early;
    use ferric::distributions::Poisson;

    let n : u64 ~ Poisson::new(2.0);
    let half : u64 = { if n == 0 { return None; } n / 2 };

    query half;
}

fn main() {}
