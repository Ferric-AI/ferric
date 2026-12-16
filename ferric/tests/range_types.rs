// Copyright 2022 The Ferric AI Project Developers
//! Constants and random variables declared with a range type, `x : 0..n`.
use ferric::make_model;

make_model! {
    name clusters;
    use ferric::distributions::Categorical;
    use ferric::distributions::Normal;

    const num_clusters : u64;
    const num_points : u64;
    const default_cluster : 0..num_clusters;
    const group[num_points, 2] : 0..num_clusters;

    let centre[c of num_clusters] : f64 ~ Normal::new(c as f64 * 10.0, 1.0);
    let cluster[p of num_points] : 0..num_clusters ~
        Categorical::new(vec![1.0; num_clusters as usize]);
    let next[p of num_points] : 0..num_clusters =
        if cluster[p] + 1 < num_clusters { cluster[p] + 1 } else { default_cluster };
    let point[p of num_points] : f64 ~ Normal::new(centre[cluster[p]], 1.0);
    let spread[p of num_points] : f64 =
        centre[next[p]] - centre[group[p, 0]] + centre[default_cluster] - centre[0];

    observe cluster;
    query cluster;
    query next;
    query point;
    query spread;
}

fn clusters_model() -> clusters::Model {
    clusters::Model {
        num_clusters: 3,
        num_points: 2,
        default_cluster: 1,
        group: vec![vec![0, 1], vec![2, 2]],
        cluster: vec![Some(2), None],
    }
}

#[test]
fn ranged_values_index_arrays() {
    let mut log_weights = Vec::new();
    for ws in clusters_model().weighted_sample_iter().take(200) {
        let cluster: &Vec<u64> = &ws.sample.cluster;
        assert_eq!(cluster[0], 2);
        assert!(cluster[1] < 3);
        assert_eq!(ws.sample.next[0], 1);
        assert!(ws.sample.next[1] == 1 || ws.sample.next[1] == 2);
        log_weights.push(ws.log_weight);
    }
    for log_weight in log_weights {
        assert!((log_weight - (1.0f64 / 3.0).ln()).abs() < 1e-12);
    }
    let sample = clusters_model().sample_iter().next().unwrap();
    assert_eq!(sample.cluster[0], 2);
}

#[test]
#[should_panic(
    expected = "`default_cluster` is 3, which is outside its declared range `0..num_clusters` (0..3 here)"
)]
fn a_constant_outside_its_range_is_rejected() {
    let mut model = clusters_model();
    model.default_cluster = 3;
    let _ = model.sample_iter();
}

#[test]
#[should_panic(
    expected = "`group`[1][0] is 5, which is outside its declared range `0..num_clusters` (0..3 here)"
)]
fn an_array_constant_with_an_entry_outside_its_range_is_rejected() {
    let mut model = clusters_model();
    model.group[1][0] = 5;
    let _ = model.sample_iter();
}

#[test]
#[should_panic(
    expected = "`cluster`[1] is 4, which is outside its declared range `0..num_clusters` (0..3 here)"
)]
fn an_observation_outside_its_range_is_rejected() {
    let mut model = clusters_model();
    model.cluster[1] = Some(4);
    let _ = model.sample_iter();
}

make_model! {
    name literal_index;

    const k : u64;
    const xs[k] : f64;
    let second : f64 = xs[1];

    query second;
}

#[test]
fn a_literal_can_index_a_large_enough_array() {
    let xs = vec![1.0, 2.0];
    let model = literal_index::Model { k: 2, xs };
    assert_eq!(model.sample_iter().next().unwrap().second, 2.0);
}

#[test]
#[should_panic(
    expected = "the dependency of `second` uses the index 1 of `xs`, so `k` must be at least 2, but it is 1"
)]
fn a_literal_index_needs_a_large_enough_constant() {
    let _ = literal_index::Model {
        k: 1,
        xs: vec![1.0],
    }
    .sample_iter();
}

make_model! {
    name ranged;
    use ferric::distributions::Categorical;
    use ferric::distributions::Poisson;

    const n : u64;
    const offset : u64;

    let size : u64 ~ Poisson::new(3.0) max 5;
    let class : 0..n ~ Categorical::new(vec![1.0, 1.0]);
    // The range is a random variable, and is undefined when it is empty.
    let some_size : u64 = if size == 0 { None } else { size };
    let first : 0..some_size ~ Categorical::new(vec![1.0]);
    let last : 0..some_size = some_size - 1;
    let shifted : 0..n = class + offset;
    let seen : 0..3 ~ Categorical::new(vec![0.5, 0.25, 0.25]);

    observe seen;
    query size;
    query class;
    query first;
    query last;
    query shifted;
}

struct ProposesClass<const CLASS: u64>;

impl<R: rand::Rng, const CLASS: u64> ranged::Proposer<R> for ProposesClass<CLASS> {
    fn new(_data: &ranged::ObservedData) -> Self {
        ProposesClass
    }
    fn propose(&mut self, _rng: &mut R) -> ranged::Proposal {
        let mut proposal = ranged::Proposal::new(0.0);
        proposal.class = Some(CLASS);
        proposal
    }
}

fn ranged_model(n: u64, offset: u64) -> ranged::Model {
    ranged::Model { n, offset, seen: 1 }
}

#[test]
fn ranges_can_be_random() {
    for sample in ranged_model(2, 0).sample_iter().take(200) {
        assert!(sample.class < 2);
        assert_eq!(sample.first, (sample.size > 0).then_some(0));
        assert_eq!(sample.last, sample.size.checked_sub(1));
    }
    let model = ranged_model(2, 0);
    let mut proposed = model.importance_sampler::<ProposesClass<1>>();
    let sample = proposed.next().unwrap();
    assert_eq!(sample.sample.class, 1);
    assert!((sample.log_weight - (0.5f64 * 0.25).ln()).abs() < 1e-12);
}

#[test]
#[should_panic(expected = "which is outside its declared range `0..n` (0..1 here)")]
fn sampling_outside_the_range_panics() {
    for sample in ranged_model(1, 0).sample_iter().take(200) {
        let _ = sample.class;
    }
}

#[test]
#[should_panic(expected = "`shifted` has the value")]
fn computing_a_value_outside_the_range_panics() {
    let _ = ranged_model(2, 2).sample_iter().next();
}

#[test]
#[should_panic(expected = "`class` has the value 7, which is outside its declared range `0..n`")]
fn proposing_a_value_outside_the_range_panics() {
    let model = ranged_model(2, 0);
    let _ = model.importance_sampler::<ProposesClass<7>>().next();
}

// A dependency may read several indices and end in `None`.
make_model! {
    name undefined_grid;

    const n : u64;
    const grid[n, n] : f64;

    let sum[i of n, j of n] : f64 = grid[i, j] + grid[j, i];
    let diagonal[i of n] : f64 = if i == 0 { None } else { sum[i, i] };

    query diagonal;
}

#[test]
fn several_indices_and_none_in_one_dependency() {
    let model = undefined_grid::Model {
        n: 2,
        grid: vec![vec![1.0, 2.0], vec![3.0, 4.0]],
    };
    let sample = model.sample_iter().next().unwrap();
    assert_eq!(sample.diagonal, vec![None, Some(8.0)]);
}
