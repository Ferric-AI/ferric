// Copyright 2022 The Ferric AI Project Developers
//! Array constants with a declared size, and constants and random variables
//! that are read without `.clone()` or index casts.
use ferric::make_model;

pub fn confusion_prior(num_classes: u64, true_class: u64) -> Vec<f64> {
    (0..num_classes)
        .map(|label| if label == true_class { 8.0 } else { 1.0 })
        .collect()
}

// The Dawid-Skene annotator model: each label is one annotator's noisy
// reading of one item's true class.
make_model! {
    name dawid_skene;
    use ferric::distributions::Categorical;
    use ferric::distributions::Dirichlet;
    use super::confusion_prior;

    const num_classes : u64;
    const num_annotators : u64;
    const num_items : u64;
    const num_labels : u64;
    const prevalence_prior[num_classes] : f64;
    const label_item[num_labels] : 0..num_items;
    const label_annotator[num_labels] : 0..num_annotators;

    let prevalence : Vec<f64> ~ Dirichlet::new(prevalence_prior);
    let confusion[annotator of num_annotators, true_class of num_classes] : Vec<f64> ~
        Dirichlet::new(confusion_prior(num_classes, true_class));
    let true_label[item of num_items] : 0..num_classes ~ Categorical::new(prevalence);
    let label[l of num_labels] : 0..num_classes ~ Categorical::new(
        confusion[label_annotator[l], true_label[label_item[l]]]
    );

    observe label;
    query prevalence;
    query confusion;
    query true_label;
}

fn dawid_skene_model(label_annotator: Vec<u64>) -> dawid_skene::Model {
    // Three annotators label each of two items; they agree that item 0 is
    // class 0 and item 1 is class 1.
    dawid_skene::Model {
        num_classes: 2,
        num_annotators: 3,
        num_items: 2,
        num_labels: 6,
        prevalence_prior: vec![1.0, 1.0],
        label_item: vec![0, 0, 0, 1, 1, 1],
        label_annotator,
        label: [0, 0, 0, 1, 1, 1].into_iter().map(Some).collect(),
    }
}

#[test]
fn dawid_skene_reads_array_constants() {
    let model = dawid_skene_model(vec![0, 1, 2, 0, 1, 2]);
    let mut total = 0.0;
    let mut agree = [0.0, 0.0];
    for ws in model.weighted_sample_iter().take(20_000) {
        assert_eq!(ws.sample.prevalence.len(), 2);
        assert_eq!(ws.sample.confusion.len(), 3);
        assert_eq!(ws.sample.confusion[0].len(), 2);
        assert_eq!(ws.sample.true_label.len(), 2);
        let weight = ws.log_weight.exp();
        total += weight;
        for (item, agree) in agree.iter_mut().enumerate() {
            if ws.sample.true_label[item] == item as u64 {
                *agree += weight;
            }
        }
    }
    // Annotators are right most of the time under the prior, so unanimous
    // labels identify each item's class.
    assert!(agree[0] / total > 0.9, "item 0: {}", agree[0] / total);
    assert!(agree[1] / total > 0.9, "item 1: {}", agree[1] / total);
}

#[test]
#[should_panic(
    expected = "array constant `label_annotator` must have exactly 6 entries (its declared size `num_labels`), but it has 5"
)]
fn array_constant_of_the_wrong_length_is_rejected() {
    let model = dawid_skene_model(vec![0, 1, 2, 0, 1]);
    let _ = model.weighted_sample_iter();
}

pub fn total(xs: &[f64]) -> f64 {
    xs.iter().sum()
}

make_model! {
    name grid_model;
    use ferric::distributions::Dirichlet;
    use ferric::distributions::Normal;
    use super::total;

    const rows : u64;
    const offsets[rows, 2] : f64;
    const alpha[3] : f64;
    const name : String;

    // Constants are copied where a dependency takes them by value...
    let theta : Vec<f64> ~ Dirichlet::new(alpha);
    let also_theta : Vec<f64> ~ Dirichlet::new(alpha.clone());
    let label : String = name;
    // ...and only borrowed by `&`, method calls and indexing.
    let alpha_total : f64 = total(&alpha) + alpha.len() as f64 + alpha[0];
    // Indices may have any integer type, and index every dimension or a prefix.
    let cell[row of rows, col of rows] : f64 = offsets[row, col as usize % 2] + offsets[row][0];
    let row_total[row of rows] : f64 = total(&offsets[row]) + offsets[row].len() as f64;
    let last_row : Vec<f64> = offsets[rows - 1];
    let everything : Vec<Vec<f64>> = offsets;
    let noisy[row of rows] : f64 ~ Normal::new(offsets[row, 1], 1.0);
    // A borrowed constant can sit next to a read of a random variable.
    let mixed : f64 = total(&alpha) + total(&theta) + noisy[0] * 0.0;

    query theta;
    query also_theta;
    query label;
    query alpha_total;
    query cell;
    query row_total;
    query last_row;
    query everything;
    query noisy;
    query mixed;
}

fn grid(offsets: Vec<Vec<f64>>) -> grid_model::Model {
    grid_model::Model {
        rows: 2,
        offsets,
        alpha: vec![1.0, 2.0, 3.0],
        name: String::from("grid"),
    }
}

#[test]
fn constants_are_read_by_value_or_borrowed() {
    let offsets = vec![vec![1.0, 2.0], vec![10.0, 20.0]];
    let sample = grid(offsets.clone()).sample_iter().next().unwrap();
    assert_eq!(sample.theta.len(), 3);
    assert_eq!(sample.also_theta.len(), 3);
    assert_eq!(sample.label, "grid");
    assert_eq!(sample.alpha_total, 6.0 + 3.0 + 1.0);
    assert_eq!(sample.cell, vec![vec![2.0, 3.0], vec![20.0, 30.0]]);
    assert_eq!(sample.row_total, vec![5.0, 32.0]);
    assert_eq!(sample.last_row, vec![10.0, 20.0]);
    assert_eq!(sample.everything, offsets);
    assert_eq!(sample.noisy.len(), 2);
    assert!((sample.mixed - 7.0).abs() < 1e-9);
}

#[test]
#[should_panic(
    expected = "array constant `offsets`[1] must have exactly 2 entries (its declared size `2`), but it has 3"
)]
fn nested_array_constant_of_the_wrong_length_is_rejected() {
    let _ = grid(vec![vec![1.0, 2.0], vec![1.0, 2.0, 3.0]]).sample_iter();
}

#[test]
#[should_panic(
    expected = "array constant `offsets` must have exactly 2 entries (its declared size `rows`), but it has 1"
)]
fn outer_array_constant_of_the_wrong_length_is_rejected() {
    let _ = grid(vec![vec![1.0, 2.0]]).sample_iter();
}

pub fn dot(xs: &[f64], ys: &[f64]) -> f64 {
    xs.iter().zip(ys).map(|(x, y)| x * y).sum()
}

// A dependency may use an array constant and a random variable in the same
// expression, in either order.
make_model! {
    name mixed_reads;
    use ferric::distributions::Categorical;
    use ferric::distributions::Dirichlet;
    use super::dot;

    const k : u64;
    const alpha[k] : f64;
    const grid[k, k] : f64;

    let theta : Vec<f64> ~ Dirichlet::new(alpha);
    let class : 0..k ~ Categorical::new(theta);
    let offset : f64 = alpha[class];
    let cell : f64 = grid[class, class];
    let row_sum : f64 = grid[class].iter().sum::<f64>();
    let weighted : f64 = dot(&alpha, &theta);
    let weighted_row : f64 = dot(&grid[class], &theta);
    let bound : f64 = {
        let weights = &alpha;
        let t = theta;
        dot(weights, &t)
    };
    let some_class[i of k] : f64 = if class == 0 { None } else { alpha[class] + alpha[i] };

    query theta;
    query class;
    query offset;
    query cell;
    query row_sum;
    query weighted;
    query weighted_row;
    query bound;
    query some_class;
}

#[test]
fn array_constants_mix_with_random_variables() {
    let alpha = vec![1.0, 2.0];
    let grid = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let model = mixed_reads::Model {
        k: 2,
        alpha: alpha.clone(),
        grid: grid.clone(),
    };
    for sample in model.sample_iter().take(50) {
        let class = sample.class as usize;
        assert_eq!(sample.offset, alpha[class]);
        assert_eq!(sample.cell, grid[class][class]);
        assert_eq!(sample.row_sum, grid[class].iter().sum::<f64>());
        assert_eq!(sample.weighted, dot(&alpha, &sample.theta));
        assert_eq!(sample.weighted_row, dot(&grid[class], &sample.theta));
        assert_eq!(sample.bound, sample.weighted);
        let expected = (class == 1).then_some([3.0, 4.0]);
        for i in 0..2 {
            assert_eq!(sample.some_class[i], expected.map(|e| e[i]));
        }
    }
}
