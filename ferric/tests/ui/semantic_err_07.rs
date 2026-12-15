use ferric::make_model;

make_model! {
    name arrays;
    use ferric::distributions::Normal;

    const offsets[n] : f64;
    const n : u64;

    let x[i of n] : f64 ~ Normal::new(offsets[i], 1.0);

    query x;
}

fn main() {}
