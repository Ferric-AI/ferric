// Copyright 2022 The Ferric AI Project Developers
use proc_macro2::{TokenStream, TokenTree};
use std::collections::{HashMap, HashSet};
use syn::{Error, Expr, Ident, Type};

use crate::parse::{Bound, ModelAst};
use crate::ranges::{check_indices, first_span, tuple_indices};

/// ConstantIR is the Intermediate Representation of a model constant.
pub struct ConstantIR {
    pub const_ident: Ident,
    /// The declared sizes of an array constant; empty for a plain constant.
    pub dims: Vec<Bound>,
    pub type_ident: Type,
    /// The `n` of a constant declared as `0..n`.
    pub range: Option<Bound>,
    pub order: usize,
}

/// Indexed random-variable dimension.
#[derive(Clone)]
pub struct IndexRangeIR {
    pub index_ident: Ident,
    pub upper_ident: Ident,
}

/// VariableIR is the Intermediate Representation of a random variable.
pub struct VariableIR {
    pub var_ident: Ident,
    pub indices: Vec<IndexRangeIR>,
    pub type_ident: Type,
    /// The `n` of a variable declared as `0..n`.
    pub range: Option<Bound>,
    pub dependency: TokenStream,
    pub max_expr: Option<Expr>,
    pub max_const_ident: Option<Ident>,
    /// `true` if defined with `~` (distribution), `false` if defined with `=` (deterministic expr).
    pub is_stochastic: bool,
    pub is_queried: bool,
    pub is_observed: bool,
    /// `true` if the variable can be undefined in some world: its dependency
    /// ends in `None` on some branch, or it reads a variable that can be
    /// undefined.  For an indexed variable this is about its cells.
    pub is_nullable: bool,
    /// `true` if the whole array can be undefined in some world, because one
    /// of its index bounds can be.  Always `false` for a scalar.
    pub bound_nullable: bool,
    pub order: usize,
}

/// ModelIR is the Intermediate Representation of the model before code generation.
/// This represents the output of the analyze phase in a proc_macro pipeline.
pub struct ModelIR {
    pub model_ident: Ident,
    pub use_exprs: Vec<Expr>,
    pub consts: HashMap<String, ConstantIR>,
    pub variables: HashMap<String, VariableIR>,
    pub size_requirements: Vec<SizeRequirement>,
}

/// A constant that must be at least `min`, because the dependency of
/// `variable` uses a literal to index a dimension of `array` of that size.
pub struct SizeRequirement {
    pub const_ident: Ident,
    pub min: u64,
    pub array: String,
    pub variable: String,
}

pub fn analyze(ast: ModelAst) -> Result<ModelIR, Error> {
    let mut consts = HashMap::<String, ConstantIR>::new();
    for konst in ast.consts.into_iter() {
        let const_name = konst.const_ident.to_string();
        if consts.contains_key(&const_name) {
            return Err(Error::new(
                konst.const_ident.span(),
                format!("duplicate declaration of constant `{}`", const_name),
            ));
        }
        validate_const_type(&konst.const_ident, &konst.type_ident)?;
        for dim in konst.dims.iter() {
            validate_const_bound(dim, &consts, &format!("the size of `{}`", const_name))?;
        }
        if let Some(range) = &konst.range {
            validate_const_bound(range, &consts, &format!("the range of `{}`", const_name))?;
        }
        consts.insert(
            const_name,
            ConstantIR {
                const_ident: konst.const_ident,
                dims: konst.dims,
                type_ident: konst.type_ident,
                range: konst.range,
                order: konst.order,
            },
        );
    }

    let names: HashSet<String> = ast
        .stmts
        .iter()
        .map(|stmt| stmt.var_ident.to_string())
        .collect();
    let mut variables = HashMap::<String, VariableIR>::new();
    // analyze all the statements
    for stmt in ast.stmts.into_iter() {
        let var_name = stmt.var_ident.to_string();
        // the variable shouldn't have been previously defined
        if variables.contains_key(&var_name) {
            return Err(Error::new(
                stmt.var_ident.span(),
                format!("duplicate declaration of variable `{}`", var_name),
            ));
        }
        // Make `x[i, j]` an ordinary Rust expression before parsing it.
        let dependency = tuple_indices(stmt.dependency, &|ident| {
            let name = ident.to_string();
            !stmt.indices.iter().any(|index| index.index_ident == *ident)
                && (names.contains(&name)
                    || consts
                        .get(&name)
                        .is_some_and(|konst| !konst.dims.is_empty()))
        });
        reject_return(&dependency)?;
        let variable = VariableIR {
            var_ident: stmt.var_ident,
            indices: stmt
                .indices
                .into_iter()
                .map(|idx| IndexRangeIR {
                    index_ident: idx.index_ident,
                    upper_ident: idx.upper_ident,
                })
                .collect(),
            dependency: rewrite_tail_none(dependency),
            max_expr: stmt.max_expr,
            max_const_ident: stmt.max_const_ident,
            type_ident: stmt.type_ident,
            range: stmt.range,
            is_stochastic: stmt.is_stochastic,
            is_queried: false,
            is_observed: false,
            is_nullable: false,
            bound_nullable: false,
            order: stmt.order,
        };
        variables.insert(var_name, variable);
    }
    // analyze the query statements
    for query in ast.queries.into_iter() {
        let var_name = query.to_string();
        match variables.get_mut(&var_name) {
            None => {
                return Err(Error::new(
                    query.span(),
                    format!("undefined query variable `{}`", var_name),
                ));
            }
            Some(variable) => {
                if variable.is_queried {
                    return Err(Error::new(
                        query.span(),
                        format!("duplicate query of variable `{}`", var_name),
                    ));
                } else {
                    variable.is_queried = true;
                }
            }
        }
    }
    // analyze the observe statements
    for obs in ast.observes.into_iter() {
        let var_name = obs.to_string();
        match variables.get_mut(&var_name) {
            None => {
                return Err(Error::new(
                    obs.span(),
                    format!("undefined observed variable `{}`", var_name),
                ));
            }
            Some(variable) => {
                if variable.is_observed {
                    return Err(Error::new(
                        obs.span(),
                        format!("duplicate observe of variable `{}`", var_name),
                    ));
                } else {
                    variable.is_observed = true;
                }
            }
        }
    }

    validate_indices_and_mark_max_bounds(&mut variables, &consts)?;
    validate_no_option_types(&variables)?;
    validate_variable_ranges(&variables, &consts)?;
    let size_requirements = check_indices(&variables, &consts)?;
    mark_nullable_variables(&mut variables);

    Ok(ModelIR {
        model_ident: ast.model_ident,
        use_exprs: ast.use_exprs,
        consts,
        variables,
        size_requirements,
    })
}

/// The size or range of a constant is fixed when the model is built, so it is
/// a literal or an earlier constant.  `what` names it in errors.
fn validate_const_bound(
    bound: &Bound,
    consts: &HashMap<String, ConstantIR>,
    what: &str,
) -> Result<(), Error> {
    let Bound::Name(ident) = bound else {
        return Ok(());
    };
    match consts.get(&ident.to_string()) {
        None => Err(Error::new(
            ident.span(),
            format!(
                "{what} is `{ident}`, which must be an integer literal or a previously declared constant"
            ),
        )),
        Some(konst) if !konst.dims.is_empty() => Err(Error::new(
            ident.span(),
            format!("{what} is `{ident}`, which is an array constant; it must be a single number"),
        )),
        Some(konst) => require_u64(ident, &konst.type_ident, what),
    }
}

/// A size or range bound counts things, so the constant or variable it names
/// must be declared `u64` (or `0..m`, whose values are `u64`).
fn require_u64(ident: &Ident, ty: &Type, what: &str) -> Result<(), Error> {
    let is_u64 =
        matches!(ty, Type::Path(path) if path.qself.is_none() && path.path.is_ident("u64"));
    if is_u64 {
        Ok(())
    } else {
        Err(Error::new(
            ident.span(),
            format!(
                "{what} is `{ident}`, which must be declared `u64`, but it is declared `{}`",
                quote::quote!(#ty)
            ),
        ))
    }
}

/// The range `0..n` of a random variable follows the same rules as an index
/// `i of n`, so that the variable can index arrays of size `n`.
fn validate_variable_ranges(
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> Result<(), Error> {
    for variable in variables.values() {
        let Some(range) = &variable.range else {
            continue;
        };
        let name = &variable.var_ident;
        if variable.max_expr.is_some() {
            return Err(Error::new(
                name.span(),
                format!(
                    "`{name}` cannot have both a range type and `max ...`. A range type promises that the distribution never goes past it; to truncate a distribution, use `u64` with `max ...`"
                ),
            ));
        }
        let Bound::Name(upper) = range else {
            continue;
        };
        let what = format!("the range of `{name}`");
        if let Some(bound) = variables.get(&upper.to_string()) {
            let message = if bound.order >= variable.order {
                format!("{what} is `{upper}`, which must be declared before it")
            } else if !bound.indices.is_empty() {
                format!("{what} is `{upper}`, which is an array; it must be a single number")
            } else if let Err(err) = require_u64(upper, &bound.type_ident, &what) {
                return Err(err);
            } else if variable.is_observed {
                format!(
                    "{what} is the random variable `{upper}`, but `{name}` is observed. The range of an observed variable must be a constant or a literal, so that its observed values can be checked"
                )
            } else {
                continue;
            };
            return Err(Error::new(upper.span(), message));
        }
        validate_const_bound(range, consts, &what)?;
        if consts[&upper.to_string()].order >= variable.order {
            return Err(Error::new(
                upper.span(),
                format!("{what} is `{upper}`, which must be declared before it"),
            ));
        }
    }
    Ok(())
}

/// Every array constant declares its size, so a constant's type is the type
/// of one entry and can never itself be a `Vec`, an array or a slice.
fn validate_const_type(const_ident: &Ident, ty: &Type) -> Result<(), Error> {
    let is_array = match ty {
        Type::Paren(inner) => return validate_const_type(const_ident, &inner.elem),
        Type::Group(inner) => return validate_const_type(const_ident, &inner.elem),
        Type::Reference(inner) => return validate_const_type(const_ident, &inner.elem),
        Type::Array(_) | Type::Slice(_) => true,
        Type::Path(path) => path
            .path
            .segments
            .last()
            .map(|segment| segment.ident == "Vec")
            .unwrap_or(false),
        _ => false,
    };
    if is_array {
        return Err(Error::new(
            first_span(ty),
            format!(
                "constant `{0}` cannot have an array type: declare its size and the type of one entry, as in `const {0}[n] : f64;` (or `const {0}[n, m] : f64;` for an array of arrays)",
                const_ident
            ),
        ));
    }
    Ok(())
}

/// A Ferric variable never has the value `None`: `None` in a dependency means
/// the variable is undefined, and `None` in an observation or proposal means
/// its value is unknown.  An `Option` type would make that ambiguous.
fn validate_no_option_types(variables: &HashMap<String, VariableIR>) -> Result<(), Error> {
    for variable in variables.values() {
        if let Type::Path(path) = &variable.type_ident
            && path
                .path
                .segments
                .last()
                .map(|segment| segment.ident == "Option")
                .unwrap_or(false)
        {
            return Err(Error::new(
                variable.var_ident.span(),
                format!(
                    "variable `{}` cannot have an `Option` type: a Ferric variable never has the value `None`. To make it undefined in some worlds, end its dependency (or one of its branches) with `None`",
                    variable.var_ident
                ),
            ));
        }
    }
    Ok(())
}

/// A dependency is an expression, not a function body, so it has nothing to
/// return from.  `return` inside a closure is left alone.
fn reject_return(tokens: &TokenStream) -> Result<(), Error> {
    struct FindReturn(Option<proc_macro2::Span>);
    impl<'ast> syn::visit::Visit<'ast> for FindReturn {
        fn visit_expr_return(&mut self, node: &'ast syn::ExprReturn) {
            if self.0.is_none() {
                self.0 = Some(node.return_token.span);
            }
        }
        fn visit_expr_closure(&mut self, _node: &'ast syn::ExprClosure) {}
        fn visit_item(&mut self, _node: &'ast syn::Item) {}
    }
    if let Ok(expr) = syn::parse2::<Expr>(tokens.clone()) {
        let mut finder = FindReturn(None);
        syn::visit::Visit::visit_expr(&mut finder, &expr);
        if let Some(span) = finder.0 {
            return Err(Error::new(
                span,
                "a dependency is an expression, not a function, so it cannot `return`. To make a variable undefined in some worlds, end the dependency (or one of its branches) with `None`",
            ));
        }
    }
    Ok(())
}

/// Rewrite each bare `None` that a dependency ends with into `return None`.
///
/// A Ferric variable never has the value `None`, so a `None` where the
/// dependency produces its value can only mean "undefined".  Plain Rust would
/// reject `if c { None } else { Dist::new(..) }` because the branches differ
/// in type; `return None` has the never type and fits any branch.  The tail
/// positions are the whole expression and, recursively, the last expression
/// of a block, an if/else branch or a match arm.  A `None` anywhere else (an
/// argument, inside a closure) is ordinary Rust and is left alone.
fn rewrite_tail_none(tokens: TokenStream) -> TokenStream {
    match syn::parse2::<Expr>(tokens.clone()) {
        Ok(mut expr) => {
            if rewrite_tail_none_in(&mut expr) {
                quote::ToTokens::into_token_stream(expr)
            } else {
                tokens
            }
        }
        Err(_) => tokens,
    }
}

fn rewrite_tail_none_in(expr: &mut Expr) -> bool {
    match expr {
        Expr::Path(path)
            if path.qself.is_none()
                && path.attrs.is_empty()
                && path.path.leading_colon.is_none()
                && path.path.segments.len() == 1
                && path.path.segments[0].ident == "None"
                && path.path.segments[0].arguments.is_empty() =>
        {
            let span = path.path.segments[0].ident.span();
            *expr = Expr::Verbatim(quote::quote_spanned!(span=> return None));
            true
        }
        Expr::Paren(inner) => rewrite_tail_none_in(&mut inner.expr),
        Expr::Group(inner) => rewrite_tail_none_in(&mut inner.expr),
        Expr::Block(block) => rewrite_tail_none_in_block(&mut block.block),
        Expr::Unsafe(block) => rewrite_tail_none_in_block(&mut block.block),
        Expr::If(if_expr) => {
            let then_changed = rewrite_tail_none_in_block(&mut if_expr.then_branch);
            let else_changed = match &mut if_expr.else_branch {
                Some((_, else_expr)) => rewrite_tail_none_in(else_expr),
                None => false,
            };
            then_changed || else_changed
        }
        Expr::Match(match_expr) => {
            let mut changed = false;
            for arm in match_expr.arms.iter_mut() {
                changed |= rewrite_tail_none_in(&mut arm.body);
            }
            changed
        }
        _ => false,
    }
}

fn rewrite_tail_none_in_block(block: &mut syn::Block) -> bool {
    match block.stmts.last_mut() {
        Some(syn::Stmt::Expr(expr)) => rewrite_tail_none_in(expr),
        _ => false,
    }
}

/// Returns `true` if `tokens` contain `return None` at any depth.  Users cannot
/// write `return`, so this finds the `None`s that `rewrite_tail_none` turned
/// into early exits of the generated dependency method.
fn says_return_none(tokens: &TokenStream) -> bool {
    let mut prev_is_return = false;
    for tt in tokens.clone() {
        match &tt {
            TokenTree::Ident(ident) if prev_is_return && ident == "None" => return true,
            TokenTree::Group(group) if says_return_none(&group.stream()) => return true,
            _ => {}
        }
        prev_is_return = matches!(&tt, TokenTree::Ident(ident) if ident == "return");
    }
    false
}

/// Names of model variables that `tokens` read, at any depth.  This uses the
/// same rule as code generation, which rewrites every identifier that names a
/// variable, except the statement's own index names.
pub fn referenced_variables(
    tokens: &TokenStream,
    variables: &HashMap<String, VariableIR>,
    scoped: &[Ident],
    out: &mut HashSet<String>,
) {
    for tt in tokens.clone() {
        match &tt {
            TokenTree::Ident(ident) => {
                let name = ident.to_string();
                if variables.contains_key(&name) && !scoped.iter().any(|s| s == ident) {
                    out.insert(name);
                }
            }
            TokenTree::Group(group) => {
                referenced_variables(&group.stream(), variables, scoped, out)
            }
            _ => {}
        }
    }
}

/// Mark every variable that can be undefined.  A variable's cells can be
/// undefined when its dependency ends in `None` or, as in BLOG, reads a
/// variable that can be undefined.  A whole array is undefined when one of
/// its index bounds is.
fn mark_nullable_variables(variables: &mut HashMap<String, VariableIR>) {
    let mut reads = HashMap::<String, HashSet<String>>::new();
    let mut bounds = HashMap::<String, Vec<String>>::new();
    let mut nullable = HashSet::<String>::new();
    let mut bound_nullable = HashSet::<String>::new();
    for (name, variable) in variables.iter() {
        let scoped: Vec<Ident> = variable
            .indices
            .iter()
            .map(|idx| idx.index_ident.clone())
            .collect();
        let mut refs = HashSet::new();
        referenced_variables(&variable.dependency, variables, &scoped, &mut refs);
        // A value is checked against its range, so the range is read too.
        if let Some(Bound::Name(upper)) = &variable.range
            && variables.contains_key(&upper.to_string())
        {
            refs.insert(upper.to_string());
        }
        reads.insert(name.clone(), refs);
        bounds.insert(
            name.clone(),
            variable
                .indices
                .iter()
                .map(|idx| idx.upper_ident.to_string())
                .collect(),
        );
        if says_return_none(&variable.dependency) {
            nullable.insert(name.clone());
        }
    }
    loop {
        let undefinable = |name: &String| nullable.contains(name) || bound_nullable.contains(name);
        let newly_nullable: Vec<String> = reads
            .iter()
            .filter(|(name, refs)| !nullable.contains(*name) && refs.iter().any(undefinable))
            .map(|(name, _)| name.clone())
            .collect();
        let newly_bound_nullable: Vec<String> = bounds
            .iter()
            .filter(|(name, upper)| {
                !bound_nullable.contains(*name) && upper.iter().any(undefinable)
            })
            .map(|(name, _)| name.clone())
            .collect();
        if newly_nullable.is_empty() && newly_bound_nullable.is_empty() {
            break;
        }
        nullable.extend(newly_nullable);
        bound_nullable.extend(newly_bound_nullable);
    }
    for (name, variable) in variables.iter_mut() {
        variable.is_nullable = nullable.contains(name);
        variable.bound_nullable = bound_nullable.contains(name);
    }
}

fn validate_indices_and_mark_max_bounds(
    variables: &mut HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> Result<(), Error> {
    let mut stochastic_bounds = HashSet::<String>::new();

    for variable in variables.values() {
        validate_max_annotation(variable, consts)?;
        validate_index_names(variable)?;

        for index in variable.indices.iter() {
            let upper_name = index.upper_ident.to_string();
            if let Some(konst) = consts.get(&upper_name) {
                if !konst.dims.is_empty() {
                    return Err(Error::new(
                        index.upper_ident.span(),
                        format!(
                            "index upper bound `{}` is an array constant; a bound must be a single number",
                            upper_name
                        ),
                    ));
                }
                if konst.order >= variable.order {
                    return Err(Error::new(
                        index.upper_ident.span(),
                        format!(
                            "index upper bound `{}` must be declared before `{}`",
                            upper_name, variable.var_ident
                        ),
                    ));
                }
                continue;
            }

            match variables.get(&upper_name) {
                None => {
                    return Err(Error::new(
                        index.upper_ident.span(),
                        format!("undefined index upper bound `{}`", upper_name),
                    ));
                }
                Some(bound_var) => {
                    if bound_var.order >= variable.order {
                        return Err(Error::new(
                            index.upper_ident.span(),
                            format!(
                                "index upper bound `{}` must be declared before `{}`",
                                upper_name, variable.var_ident
                            ),
                        ));
                    }
                    if bound_var.is_stochastic {
                        stochastic_bounds.insert(upper_name.clone());
                        if bound_var.max_expr.is_none() {
                            return Err(Error::new(
                                bound_var.var_ident.span(),
                                format!(
                                    "stochastic index upper bound `{}` requires an explicit `max ...` annotation",
                                    upper_name
                                ),
                            ));
                        }
                    }
                }
            }
        }
    }

    if stochastic_bounds.len() > 2 {
        let span = variables
            .values()
            .flat_map(|v| v.indices.iter())
            .find(|idx| {
                variables
                    .get(&idx.upper_ident.to_string())
                    .map(|v| v.is_stochastic)
                    .unwrap_or(false)
            })
            .map(|idx| idx.upper_ident.span())
            .unwrap_or_else(proc_macro2::Span::call_site);
        return Err(Error::new(
            span,
            "at most two stochastic index-bound variables are currently supported",
        ));
    }

    Ok(())
}

fn validate_index_names(variable: &VariableIR) -> Result<(), Error> {
    let mut names = HashMap::<String, Ident>::new();
    for index in variable.indices.iter() {
        let index_ident = &index.index_ident;
        let name = index_ident.to_string();
        if names.contains_key(&name) {
            return Err(Error::new(
                index_ident.span(),
                format!("duplicate index name `{}`", name),
            ));
        }
        names.insert(name, index_ident.clone());
    }
    Ok(())
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn validate_max_annotation(
    variable: &VariableIR,
    consts: &HashMap<String, ConstantIR>,
) -> Result<(), Error> {
    if variable.max_expr.is_none() {
        return Ok(());
    }
    if !variable.is_stochastic {
        return Err(Error::new(
            variable.var_ident.span(),
            "`max ...` can only be used on stochastic variables",
        ));
    }
    if variable.max_const_ident.is_none() {
        return Ok(());
    }
    let max_ident = variable
        .max_const_ident
        .as_ref()
        .expect("checked max identifier exists");

    if !consts.contains_key(&max_ident.to_string()) {
        return Err(Error::new(
            max_ident.span(),
            "`max ...` must be a literal or a previously declared constant",
        ));
    }

    let konst = consts
        .get(&max_ident.to_string())
        .expect("checked max constant exists");
    if !konst.dims.is_empty() {
        return Err(Error::new(
            max_ident.span(),
            format!(
                "max constant `{}` is an array constant; a maximum must be a single number",
                max_ident
            ),
        ));
    }
    if konst.order >= variable.order {
        return Err(Error::new(
            max_ident.span(),
            format!(
                "max constant `{}` must be declared before `{}`",
                max_ident, variable.var_ident
            ),
        ));
    }
    Ok(())
}

#[test]
fn test_analyze_errors() {
    use quote::quote;
    use syn::parse2;

    // duplicate definition of variable
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name grass;
                use ferric::distributions::Bernoulli;
                let rain : bool ~ Bernoulli::new( 0.2 );
                let rain : bool ~ Bernoulli::new( 0.2 );
            ))
            .unwrap()
        )
        .is_err()
    );

    // undefined query variable
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name grass;
                use ferric::distributions::Bernoulli;
                let rain : bool ~ Bernoulli::new( 0.2 );
                query sprinkler;
            ))
            .unwrap()
        )
        .is_err()
    );

    // duplicate query
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name grass;
                use ferric::distributions::Bernoulli;
                let rain : bool ~ Bernoulli::new( 0.2 );
                query rain;
                query rain;
            ))
            .unwrap()
        )
        .is_err()
    );

    // undefined observe
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name grass;
                use ferric::distributions::Bernoulli;
                let rain : bool ~ Bernoulli::new( 0.2 );
                observe sprinkler;
            ))
            .unwrap()
        )
        .is_err()
    );

    // duplicate observe
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name grass;
                use ferric::distributions::Bernoulli;
                let rain : bool ~ Bernoulli::new( 0.2 );
                observe rain;
                observe rain;
            ))
            .unwrap()
        )
        .is_err()
    );

    // duplicate const
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                const n: u64;
                const n: u64;
            ))
            .unwrap()
        )
        .is_err()
    );

    // the size of an array constant must be declared before it
    for bad in [
        quote!(name arrays; const xs[n] : u64; const n : u64;),
        // ...and be a constant, not a random variable
        quote!(name arrays; let n : u64 = 3; const xs[n] : u64;),
        // ...and be a single number
        quote!(name arrays; const n : u64; const xs[n] : u64; const ys[xs] : u64;),
        // an array constant cannot bound an index
        quote!(name arrays; const xs[2] : u64; let x[i of xs] : bool ~ Bernoulli::new(0.5);),
        // ...or a stochastic variable
        quote!(name arrays; const xs[2] : u64; let n : u64 ~ Poisson::new(3.0) max xs;),
    ] {
        assert!(analyze(parse2::<ModelAst>(bad).unwrap()).is_err());
    }
    // a constant's type is the type of one entry, never an array
    for bad in [
        quote!(name arrays; const xs : Vec<u64>;),
        quote!(name arrays; const xs : std::vec::Vec<u64>;),
        quote!(name arrays; const xs : [u64; 3];),
        quote!(name arrays; const xs : &'static [u64];),
        quote!(name arrays; const xs : (Vec<u64>);),
        quote!(name arrays; const n : u64; const xs[n] : Vec<u64>;),
    ] {
        let err = analyze(parse2::<ModelAst>(bad).unwrap()).err().unwrap();
        assert!(err.to_string().contains("cannot have an array type"));
    }
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(name ok; const s : String; const p : (f64, f64);)).unwrap()
        )
        .is_ok()
    );
    let ir = analyze(
        parse2::<ModelAst>(quote!(name arrays; const n : u64; const grid[n, 2] : f64;)).unwrap(),
    )
    .unwrap();
    assert_eq!(ir.consts["grid"].dims.len(), 2);
    assert!(ir.consts["n"].dims.is_empty());

    // range types
    for (bad, expected) in [
        (
            quote!(name r; const x : 0..n; const n : u64;),
            "previously declared constant",
        ),
        (
            quote!(name r; let n : u64 = 1; const x : 0..n;),
            "previously declared constant",
        ),
        (
            quote!(name r; const xs[2] : u64; const x : 0..xs;),
            "is an array constant",
        ),
        (
            quote!(name r; let x : 0..n = 0; const n : u64;),
            "must be declared before it",
        ),
        (
            quote!(name r; let x : 0..n = 0; let n : u64 = 1;),
            "must be declared before it",
        ),
        (
            quote!(name r; let x : 0..nowhere = 0;),
            "previously declared constant",
        ),
        (
            quote!(name r; const n : u64; let a[i of n] : u64 = 1; let x : 0..a = 0;),
            "is an array",
        ),
        (
            quote!(name r; let x : 0..9 ~ Poisson::new(1.0) max 8;),
            "both a range type and `max",
        ),
        (
            quote!(name r; let n : u64 = 1; let x : 0..n ~ D::new(); observe x;),
            "is observed",
        ),
    ] {
        let err = analyze(parse2::<ModelAst>(bad).unwrap()).err().unwrap();
        assert!(err.to_string().contains(expected), "{err}");
    }
    // A variable whose range can be undefined can be undefined.
    let ir = analyze(
        parse2::<ModelAst>(quote!(
            name r;
            const flag : bool;
            let n : u64 = if flag { None } else { 3 };
            let x : 0..n = 0;
        ))
        .unwrap(),
    )
    .unwrap();
    assert!(ir.variables["x"].is_nullable);

    // undefined index bound
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                let x[i of n] : bool ~ Bernoulli::new(0.5);
            ))
            .unwrap()
        )
        .is_err()
    );

    // const index bound must be declared first
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                let x[i of n] : bool ~ Bernoulli::new(0.5);
                const n : u64;
            ))
            .unwrap()
        )
        .is_err()
    );

    // variable index bound must be declared first
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                let x[i of n] : bool ~ Bernoulli::new(0.5);
                let n : u64 ~ Poisson::new(3.0);
            ))
            .unwrap()
        )
        .is_err()
    );

    // an observed array's index bound may be latent: observed cells past the
    // bound reject the world, and unknown ones may be missing
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                let n : u64 ~ Poisson::new(3.0) max 3;
                let x[i of n] : bool ~ Bernoulli::new(0.5);
                observe x;
            ))
            .unwrap()
        )
        .is_ok()
    );

    // at most two stochastic index bounds are currently supported
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                let a : u64 ~ Poisson::new(3.0) max 3;
                let b : u64 ~ Poisson::new(3.0) max 3;
                let c : u64 ~ Poisson::new(3.0) max 3;
                let x[i of a, j of b, k of c] : bool ~ Bernoulli::new(0.5);
            ))
            .unwrap()
        )
        .is_err()
    );

    // stochastic index bounds require an explicit max annotation
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                let n : u64 ~ Poisson::new(3.0);
                let x[i of n] : bool ~ Bernoulli::new(0.5);
            ))
            .unwrap()
        )
        .is_err()
    );

    // named indices cannot be duplicated in the same variable
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                const n : u64;
                const m : u64;
                let x[idx of n, idx of m] : bool ~ Bernoulli::new(0.5);
            ))
            .unwrap()
        )
        .is_err()
    );

    // max annotations must be literals or constants, not random variables
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                let limit : u64 ~ Poisson::new(3.0);
                let n : u64 ~ Poisson::new(3.0) max limit;
            ))
            .unwrap()
        )
        .is_err()
    );

    // max constants must be declared before the variable that uses them
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                let n : u64 ~ Poisson::new(3.0) max limit;
                const limit : u64;
            ))
            .unwrap()
        )
        .is_err()
    );

    // deterministic variables cannot have max annotations
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name indexed;
                let n : u64 = 3 max 4;
            ))
            .unwrap()
        )
        .is_err()
    );
}

#[test]
fn test_analyze_output() {
    use quote::quote;
    use syn::{parse_quote, parse2};

    let model_ast = parse2::<ModelAst>(quote!(
        name grass;
        use ferric::distributions::Bernoulli;

        let rain : bool ~ Bernoulli::new( 0.2 );

        let sprinkler : bool ~
            if rain {
                Bernoulli::new( 0.01 )
            } else {
                Bernoulli::new( 0.4 )
            };

        let grass_wet : bool ~ Bernoulli::new(
            if sprinkler && rain { 0.99 }
            else if sprinkler && !rain { 0.9 }
            else if !sprinkler && rain { 0.8 }
            else { 0.0 }
        );

        observe grass_wet;
        query rain;
        query sprinkler;
    ))
    .unwrap();

    let model_ir = analyze(model_ast).unwrap();

    let exp_model_name: Ident = parse_quote!(grass);
    assert_eq!(model_ir.model_ident, exp_model_name);

    let exp_use_exprs: &Expr = &parse_quote!(ferric::distributions::Bernoulli);
    assert_eq!(model_ir.use_exprs[0], *exp_use_exprs);
    assert_eq!(model_ir.use_exprs.len(), 1);

    let var = model_ir.variables.get(&String::from("rain")).unwrap();
    let exp_var_name: Ident = parse_quote!(rain);
    let exp_type_name: Type = parse_quote!(bool);
    let exp_dependency: TokenStream = parse_quote!(Bernoulli::new(0.2));
    assert_eq!(var.var_ident, exp_var_name);
    assert_eq!(var.type_ident, exp_type_name);
    assert_eq!(var.dependency.to_string(), exp_dependency.to_string());
    assert!(var.is_stochastic);
    assert!(var.is_queried);
    assert!(!var.is_observed);
}

#[test]
fn test_analyze_indexed_variables() {
    use quote::quote;
    use syn::parse2;

    let model_ir = analyze(
        parse2::<ModelAst>(quote!(
            name indexed;
            const m : u64;
            let n : u64 ~ Poisson::new(3.0) max 3;
            let d : u64 = 2;
            let x[row of n, col of m] : bool ~ Bernoulli::new(0.5);
            let y[item of d] : bool ~ Bernoulli::new(0.5);
            observe n;
            query x;
            query y;
        ))
        .unwrap(),
    )
    .unwrap();

    assert_eq!(model_ir.consts.len(), 1);
    let n_var = model_ir.variables.get("n").unwrap();
    assert!(n_var.is_observed);
    assert!(n_var.max_expr.is_some());
    let x_var = model_ir.variables.get("x").unwrap();
    assert_eq!(x_var.indices.len(), 2);
    assert_eq!(x_var.indices[0].index_ident.to_string(), "row");
    assert!(x_var.is_queried);
    let d_var = model_ir.variables.get("d").unwrap();
    assert!(!d_var.is_stochastic);
    assert!(d_var.max_expr.is_none());
    assert_eq!(model_ir.variables.get("y").unwrap().indices.len(), 1);
}

#[test]
fn test_analyze_deterministic_var() {
    use quote::quote;
    use syn::{parse_quote, parse2};

    let model_ast = parse2::<ModelAst>(quote!(
        name det;
        use ferric::distributions::Bernoulli;

        let x : bool ~ Bernoulli::new(0.5);
        let two_x : u8 = 2u8 * x as u8;

        observe two_x;
        query x;
    ))
    .unwrap();

    let model_ir = analyze(model_ast).unwrap();

    let x_var = model_ir.variables.get(&String::from("x")).unwrap();
    assert!(x_var.is_stochastic);
    assert!(!x_var.is_observed);
    assert!(x_var.is_queried);

    let two_x_var = model_ir.variables.get(&String::from("two_x")).unwrap();
    assert!(!two_x_var.is_stochastic);
    assert!(two_x_var.is_observed);
    assert!(!two_x_var.is_queried);

    let exp_dep: TokenStream = parse_quote!(2u8 * x as u8);
    assert_eq!(two_x_var.dependency.to_string(), exp_dep.to_string());
}

#[test]
fn test_analyze_undefined_variables() {
    use quote::quote;
    use syn::parse2;

    let ir = analyze(
        parse2::<ModelAst>(quote!(
            name urn;
            use ferric::distributions::Bernoulli;
            use ferric::distributions::DiscreteUniform;
            use ferric::distributions::Poisson;
            let n : u64 ~ Poisson::new(2.0) max 4;
            let draw : i64 ~ if n == 0 { None } else { DiscreteUniform::new(0, n - 1) };
            let colour : bool ~ Bernoulli::new(if draw > 0 { 0.9 } else { 0.1 });
            let nested : i64 = match n { 0 => None, 1 => { None }, _ => if n > 2 { None } else { (2) } };
            let plain : u64 = n + 1;
            let arg_none : u64 = Some(n).or(None).unwrap();
        ))
        .unwrap(),
    )
    .unwrap();
    let nullable = |name: &str| ir.variables[name].is_nullable;
    assert!(!nullable("n"));
    assert!(nullable("draw"));
    // Reading an undefined variable makes the reader undefined too.
    assert!(nullable("colour"));
    assert!(nullable("nested"));
    assert!(!nullable("plain"));
    // A `None` that is not where the dependency ends is ordinary Rust.
    assert!(!nullable("arg_none"));
    let nested = ir.variables["nested"].dependency.to_string();
    assert_eq!(nested.matches("return None").count(), 3, "{nested}");

    // A dependency is not a function, so it cannot `return`.
    let err = analyze(
        parse2::<ModelAst>(quote!(
            name bad;
            const n : u64;
            let early : u64 = { if n > 3 { return None; } 1 };
        ))
        .unwrap(),
    )
    .err()
    .expect("`return` in a dependency must be rejected");
    assert!(err.to_string().contains("cannot `return`"));
    // ...but a closure inside a dependency may.
    assert!(
        analyze(
            parse2::<ModelAst>(quote!(
                name ok;
                const n : u64;
                let fine : u64 = (|| { if n > 3 { return 1; } 2 })();
            ))
            .unwrap(),
        )
        .is_ok()
    );

    // A Ferric variable can never have an `Option` type.
    let err = analyze(
        parse2::<ModelAst>(quote!(
            name bad;
            let x : Option<u64> = Some(1);
        ))
        .unwrap(),
    )
    .err()
    .expect("Option-typed variable must be rejected");
    assert!(err.to_string().contains("cannot have an `Option` type"));

    // An array is undefined when its index bound is; its cells can still be
    // defined whenever the array is.
    let ir = analyze(
        parse2::<ModelAst>(quote!(
            name bounds;
            use ferric::distributions::Bernoulli;
            const flag : bool;
            let count : u64 = if flag { None } else { 3 };
            let cells[i of count] : bool ~ Bernoulli::new(0.5);
            let flipped[i of count] : bool = !cells[i];
            let total : u64 = cells.iter().filter(|&&c| c).count() as u64;
        ))
        .unwrap(),
    )
    .unwrap();
    let cells = &ir.variables["cells"];
    assert!(cells.bound_nullable && !cells.is_nullable);
    let flipped = &ir.variables["flipped"];
    assert!(flipped.bound_nullable && flipped.is_nullable);
    let total = &ir.variables["total"];
    assert!(!total.bound_nullable && total.is_nullable);
}
