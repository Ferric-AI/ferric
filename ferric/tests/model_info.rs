// Copyright 2022 The Ferric AI Project Developers
//! `Model::info()` describes each model's fields.
use ferric::make_model;
use ferric::{FieldInfo, FieldRole, IndexBound, ScalarKind, Size, TypeDesc};

make_model! {
    name described;
    use ferric::distributions::Bernoulli;
    use ferric::distributions::Poisson;
    use ferric::distributions::Normal;
    use ferric::distributions::MultivariateNormal;
    use nalgebra::DMatrix;
    use nalgebra::DVector;

    const max_count : u64;
    const draws : u64;
    const weights[draws] : f64;
    const pick[2] : 0..draws;

    let count : u64 ~ Poisson::new(3.0) max max_count;
    let small : u64 ~ Poisson::new(1.0) max 4;
    let doubled : u64 = count * 2;
    let coin[c of count] : bool ~ Bernoulli::new(0.5);
    let tiny[t of small] : f64 ~ Normal::new(0.0, 1.0);
    let wide[w of doubled] : bool = w % 2 == 0;
    let draw[d of draws] : 0..3 ~ Poisson::new(1.0);
    let level : f64 ~ Normal::new(0.0, 1.0);
    let point : DVector<f64> ~ MultivariateNormal::new(
        DVector::from_vec(vec![0.0, 0.0]),
        DMatrix::identity(2, 2),
    );
    let maybe : u64 = if level > 0.0 { 1 } else { None };
    let label : String = format!("{}", level);
    let seen : std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
    let reading : f64 ~ Normal::new(level, 1.0);

    observe reading;
    observe draw;
    query count;
    query coin;
    query tiny;
    query wide;
    query draw;
    query point;
    query maybe;
    query label;
    query seen;
}

make_model! {
    name deterministic_observation;
    use ferric::distributions::Bernoulli;

    let a : bool ~ Bernoulli::new(0.5);
    let b : bool = !a;

    observe b;
    query a;
}

fn field<'a>(fields: &'a [FieldInfo], name: &str, role: FieldRole) -> &'a FieldInfo {
    fields
        .iter()
        .find(|f| f.name == name && f.role == role)
        .unwrap_or_else(|| panic!("no {role:?} field `{name}`"))
}

fn scalar(kind: ScalarKind) -> TypeDesc {
    TypeDesc::Scalar(kind)
}

fn list(inner: TypeDesc) -> TypeDesc {
    TypeDesc::List(Box::new(inner))
}

#[test]
fn info_names_the_model_and_its_samplers() {
    let info = described::Model::info();
    assert_eq!(info.name, "described");
    assert!(info.weighted);
    assert!(!deterministic_observation::Model::info().weighted);
}

#[test]
fn fields_come_in_struct_order() {
    let info = described::Model::info();
    let names: Vec<_> = info.fields.iter().map(|f| (f.role, f.name)).collect();
    use FieldRole::*;
    assert_eq!(
        names,
        vec![
            (Constant, "max_count"),
            (Constant, "draws"),
            (Constant, "weights"),
            (Constant, "pick"),
            (Observed, "draw"),
            (Observed, "reading"),
            (Query, "count"),
            (Query, "coin"),
            (Query, "tiny"),
            (Query, "wide"),
            (Query, "draw"),
            (Query, "point"),
            (Query, "maybe"),
            (Query, "label"),
            (Query, "seen"),
        ]
    );
}

#[test]
fn constants_are_described() {
    let fields = described::Model::info().fields;
    let weights = field(&fields, "weights", FieldRole::Constant);
    assert_eq!(weights.ty, list(scalar(ScalarKind::F64)));
    assert_eq!(
        weights.index_bounds,
        vec![IndexBound::Exactly(Size::Constant("draws"))]
    );
    let pick = field(&fields, "pick", FieldRole::Constant);
    assert_eq!(
        pick.index_bounds,
        vec![IndexBound::Exactly(Size::Literal(2))]
    );
    assert_eq!(pick.range, Some(Size::Constant("draws")));
}

#[test]
fn observations_are_described() {
    let fields = described::Model::info().fields;
    let draw = field(&fields, "draw", FieldRole::Observed);
    assert_eq!(
        draw.ty,
        list(TypeDesc::Option(Box::new(scalar(ScalarKind::U64))))
    );
    assert_eq!(
        draw.index_bounds,
        vec![IndexBound::Exactly(Size::Constant("draws"))]
    );
    assert_eq!(draw.range, Some(Size::Literal(3)));
    assert_eq!(
        field(&fields, "reading", FieldRole::Observed).ty,
        scalar(ScalarKind::F64)
    );
}

#[test]
fn index_bounds_say_how_long_each_index_runs() {
    let fields = described::Model::info().fields;
    let bounds = |name| field(&fields, name, FieldRole::Query).index_bounds.clone();
    assert_eq!(
        bounds("coin"),
        vec![IndexBound::AtMost(Size::Constant("max_count"))]
    );
    assert_eq!(bounds("tiny"), vec![IndexBound::AtMost(Size::Literal(4))]);
    assert_eq!(bounds("wide"), vec![IndexBound::Variable("doubled")]);
    assert_eq!(
        bounds("draw"),
        vec![IndexBound::Exactly(Size::Constant("draws"))]
    );
    assert_eq!(bounds("count"), vec![]);
}

#[test]
fn query_types_are_described() {
    let fields = described::Model::info().fields;
    let ty = |name| field(&fields, name, FieldRole::Query).ty.clone();
    assert_eq!(ty("count"), scalar(ScalarKind::U64));
    assert_eq!(ty("coin"), list(scalar(ScalarKind::Bool)));
    assert_eq!(
        ty("point"),
        TypeDesc::Matrix {
            elem: Box::new(scalar(ScalarKind::F64)),
            rows: None,
            cols: Some(1),
        }
    );
    assert_eq!(
        ty("maybe"),
        TypeDesc::Option(Box::new(scalar(ScalarKind::U64)))
    );
    assert_eq!(ty("label"), scalar(ScalarKind::String));
    assert!(matches!(ty("seen"), TypeDesc::Opaque(name) if name.contains("BTreeSet")));
}

#[test]
fn info_is_written_as_json() {
    let json = deterministic_observation::Model::info().to_json();
    assert_eq!(
        json,
        concat!(
            r#"{"name":"deterministic_observation","weighted":false,"fields":["#,
            r#"{"name":"b","role":"observed","type":{"scalar":"bool"},"index_bounds":[],"range":null},"#,
            r#"{"name":"a","role":"query","type":{"scalar":"bool"},"index_bounds":[],"range":null}]}"#,
        )
    );
}
