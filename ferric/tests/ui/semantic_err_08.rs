use ferric::make_model;

make_model! {
    name arrays;
    use ferric::distributions::Dirichlet;

    const alpha : Vec<f64>;

    let theta : Vec<f64> ~ Dirichlet::new(alpha);

    query theta;
}

fn main() {}
