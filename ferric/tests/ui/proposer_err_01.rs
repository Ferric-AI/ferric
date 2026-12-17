// Copyright 2022 The Ferric AI Project Developers
//
// Negative test: an importance proposer is a fixed proposal distribution, so
// `propose` takes `&self` and cannot keep a history of earlier proposals.
use ferric::make_model;

make_model! {
    name coin;
    use ferric::distributions::Bernoulli;

    let fair : bool ~ Bernoulli::new(0.5);
    let flip : bool ~ Bernoulli::new(if fair { 0.5 } else { 0.9 });

    observe flip;
    query fair;
}

struct Alternating {
    last: bool,
}

impl coin::Proposer<rand::rngs::ThreadRng> for Alternating {
    fn new(_data: &coin::ObservedData) -> Self {
        Alternating { last: false }
    }

    fn propose(&self, _rng: &mut rand::rngs::ThreadRng) -> coin::Proposal {
        self.last = !self.last;
        let mut proposal = coin::Proposal::new(0.5f64.ln());
        proposal.fair = Some(self.last);
        proposal
    }
}

fn main() {
    let model = coin::Model { flip: true };
    let _ = model.importance_sampler::<Alternating>().next();
}
