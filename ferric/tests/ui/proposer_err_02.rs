// Copyright 2022 The Ferric AI Project Developers
//
// Negative test: an importance sampler shares its one proposer with every
// worker thread, so the proposer must be `Sync`, and cannot hide a history
// in a `Cell`.
use ferric::make_model;
use std::cell::Cell;

make_model! {
    name coin;
    use ferric::distributions::Bernoulli;

    let fair : bool ~ Bernoulli::new(0.5);
    let flip : bool ~ Bernoulli::new(if fair { 0.5 } else { 0.9 });

    observe flip;
    query fair;
}

struct Alternating {
    last: Cell<bool>,
}

impl coin::Proposer<rand::rngs::ThreadRng> for Alternating {
    fn new(_data: &coin::ObservedData) -> Self {
        Alternating {
            last: Cell::new(false),
        }
    }

    fn propose(&self, _rng: &mut rand::rngs::ThreadRng) -> coin::Proposal {
        self.last.set(!self.last.get());
        let mut proposal = coin::Proposal::new(0.5f64.ln());
        proposal.fair = Some(self.last.get());
        proposal
    }
}

fn main() {
    let model = coin::Model { flip: true };
    let _ = model.importance_sampler::<Alternating>().next();
}
