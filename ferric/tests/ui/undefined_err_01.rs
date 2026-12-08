// Copyright 2022 The Ferric AI Project Developers
// A Ferric variable never has the value `None`, so it cannot have an `Option` type.
use ferric::make_model;

make_model! {
    name maybe;
    use ferric::distributions::Bernoulli;

    let rain : bool ~ Bernoulli::new(0.2);
    let note : Option<u64> = if rain { Some(1) } else { None };

    query note;
}

fn main() {}
