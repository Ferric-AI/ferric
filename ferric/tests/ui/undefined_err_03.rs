// Copyright 2022 The Ferric AI Project Developers
// An index bound sizes an array, so it must be defined in every world.
use ferric::make_model;

make_model! {
    name bound;
    use ferric::distributions::Bernoulli;
    use ferric::distributions::Poisson;

    let n : u64 ~ Poisson::new(2.0) max 5;
    let size : u64 = if n == 0 { None } else { n };
    let cells[i of size] : bool ~ Bernoulli::new(0.5);

    query cells;
}

fn main() {}
