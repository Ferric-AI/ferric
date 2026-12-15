use ferric::make_model;

make_model! {
    name dawid_skene;
    use ferric::distributions::Categorical;

    const num_annotators : u64;
    const num_items : u64;
    const num_labels : u64;
    const label_item[num_labels] : 0..num_annotators;

    let true_label[item of num_items] : 0..2 ~ Categorical::new(vec![0.5, 0.5]);
    let label[l of num_labels] : 0..2 = true_label[label_item[l]];

    query label;
}

fn main() {}
