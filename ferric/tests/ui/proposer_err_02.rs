// Copyright 2022 The Ferric AI Project Developers
//
// Negative test: an importance sampler shares its one proposer with every
// worker thread, so the proposer must be `Sync`, and cannot hide a history
// in a `Cell`.  The proposer is the `Cell` itself, and the model is kept
// short, so that every compiler version reports the error alike.
use ferric::make_model;
use std::cell::Cell;

make_model! {
    name coin; use ferric::distributions::Bernoulli;
    let fair : bool ~ Bernoulli::new(0.5); let flip : bool ~ Bernoulli::new(0.5);
    observe flip; query fair;
}

impl coin::Proposer<rand::rngs::ThreadRng> for Cell<bool> {
    fn new(_data: &coin::ObservedData) -> Self {
        Cell::new(false)
    }

    fn propose(&self, _rng: &mut rand::rngs::ThreadRng) -> coin::Proposal {
        self.set(!self.get());
        let mut proposal = coin::Proposal::new(0.5f64.ln());
        proposal.fair = Some(self.get());
        proposal
    }
}

fn main() {
    let model = coin::Model { flip: true };
    let _ = model.importance_sampler::<Cell<bool>>().next();
}
