use ferric::make_model;

make_model! {
    name sizes;
    use ferric::distributions::Normal;

    const n : usize;
    const means[n] : f64;

    let x : f64 ~ Normal::new(means[0], 1.0);

    query x;
}

fn main() {}
