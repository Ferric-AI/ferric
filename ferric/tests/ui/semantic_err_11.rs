use ferric::make_model;

make_model! {
    name urn;
    use ferric::distributions::Categorical;
    use ferric::distributions::Poisson;

    let n : i64 ~ Poisson::new(5.0) max 10;
    let draw : 0..n ~ Categorical::new(vec![0.5, 0.5]);

    query draw;
}

fn main() {}
