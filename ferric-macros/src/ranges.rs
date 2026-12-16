// Copyright 2022 The Ferric AI Project Developers
//! Compile-time check that every index into a model array is in range.
//!
//! In `a[i]`, where `a` is an array constant or an indexed random variable
//! whose dimension has size `n`, the index must be known to lie in `0..n`.
//! Sizes are compared by name: two constants that happen to be equal are
//! still different sizes.  What is known about an index comes from
//!
//! - the variable's own indices (`i of n`), and loops and closures over `0..n`;
//! - constants and variables declared with a range type (`x : 0..n`);
//! - `i - k` and `j % n`, which cannot exceed `i` and `n - 1`;
//! - literals.
use proc_macro2::{Delimiter, Group, Span, TokenStream, TokenTree};
use quote::ToTokens;
use std::collections::HashMap;
use syn::parse::Parser;
use syn::visit::{self, Visit};
use syn::{BinOp, Error, Expr, Ident, Lit, Pat, RangeLimits, Token, UnOp};

use crate::analyze::{ConstantIR, SizeRequirement, VariableIR};
use crate::parse::Bound;

/// A size, as far as the check is concerned.
#[derive(Clone, PartialEq)]
enum Size {
    Name(String),
    Literal(u64),
}

impl Size {
    fn of(bound: &Bound) -> Size {
        match bound {
            Bound::Name(ident) => Size::Name(ident.to_string()),
            Bound::Literal(lit) => Size::Literal(lit.base10_parse().expect("checked by parser")),
        }
    }
}

impl std::fmt::Display for Size {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Size::Name(name) => write!(f, "{name}"),
            Size::Literal(value) => write!(f, "{value}"),
        }
    }
}

/// What is known about a whole number: it is below every size in `below`
/// and no more than every size in `at_most`.
#[derive(Clone, Default)]
struct Fact {
    below: Vec<Size>,
    at_most: Vec<Size>,
}

impl Fact {
    fn below(sizes: Vec<Size>) -> Fact {
        Fact {
            at_most: sizes.clone(),
            below: sizes,
        }
    }
}

/// The span of the first token.  Stable and nightly compilers disagree on
/// the span of several tokens, so errors always point at a single one.
pub fn first_span(tokens: &impl ToTokens) -> Span {
    tokens
        .to_token_stream()
        .into_iter()
        .next()
        .map(|tt| tt.span())
        .unwrap_or_else(Span::call_site)
}

/// Rewrite `a[i, j]` to `a[(i, j)]` for every name in `arrays`, so that the
/// dependency is an ordinary Rust expression that `syn` can parse.
pub fn tuple_indices(tokens: TokenStream, arrays: &dyn Fn(&Ident) -> bool) -> TokenStream {
    let mut out = TokenStream::new();
    let mut after_array = false;
    for tt in tokens {
        let is_array = matches!(&tt, TokenTree::Ident(ident) if arrays(ident));
        let tt = match tt {
            TokenTree::Group(group) => {
                let mut stream = tuple_indices(group.stream(), arrays);
                if after_array && group.delimiter() == Delimiter::Bracket && has_comma(&stream) {
                    let mut tuple = Group::new(Delimiter::Parenthesis, stream);
                    tuple.set_span(group.span());
                    stream = TokenTree::Group(tuple).into();
                }
                let mut rewritten = Group::new(group.delimiter(), stream);
                rewritten.set_span(group.span());
                TokenTree::Group(rewritten)
            }
            other => other,
        };
        after_array = is_array;
        out.extend([tt]);
    }
    out
}

pub fn has_comma(tokens: &TokenStream) -> bool {
    tokens
        .clone()
        .into_iter()
        .any(|tt| matches!(&tt, TokenTree::Punct(p) if p.as_char() == ','))
}

/// Check every array reference in the dependencies.  Returns the constants
/// that must have a minimum value because a literal indexes their dimension.
pub fn check_indices(
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> Result<Vec<SizeRequirement>, Error> {
    let mut ordered: Vec<&VariableIR> = variables.values().collect();
    ordered.sort_by_key(|variable| variable.order);
    let mut requirements = Vec::new();
    for variable in ordered {
        let mut checker = Checker {
            variables,
            consts,
            variable,
            locals: HashMap::new(),
            requirements: &mut requirements,
            error: None,
        };
        for index in &variable.indices {
            let fact = Fact::below(checker.sizes_from(Size::Name(index.upper_ident.to_string())));
            checker
                .locals
                .insert(index.index_ident.to_string(), Some(fact));
        }
        checker.check_tokens(variable.dependency.clone());
        if let Some(error) = checker.error {
            return Err(error);
        }
    }
    Ok(requirements)
}

struct Checker<'a> {
    variables: &'a HashMap<String, VariableIR>,
    consts: &'a HashMap<String, ConstantIR>,
    variable: &'a VariableIR,
    /// Index names and local variables in scope; `None` means nothing is
    /// known about the local's value.
    locals: HashMap<String, Option<Fact>>,
    requirements: &'a mut Vec<SizeRequirement>,
    error: Option<Error>,
}

impl Checker<'_> {
    /// `size` and every size known to be at least as large.
    fn sizes_from(&self, size: Size) -> Vec<Size> {
        let mut sizes = vec![size];
        // Ranges and maxima name earlier declarations, so this ends.
        while let Some(Size::Name(name)) = sizes.last() {
            let next = if let Some(konst) = self.consts.get(name) {
                konst.range.as_ref().map(Size::of)
            } else if let Some(variable) = self.variables.get(name) {
                upper_size(variable)
            } else {
                None
            };
            match next {
                Some(next) => sizes.push(next),
                None => break,
            }
        }
        sizes
    }

    /// What is known about a value of the constant or variable `name`.
    fn declared_fact(&self, name: &str) -> Option<Fact> {
        if let Some(konst) = self.consts.get(name) {
            let range = konst.range.as_ref()?;
            return Some(Fact::below(self.sizes_from(Size::of(range))));
        }
        let variable = self.variables.get(name)?;
        let upper = self.sizes_from(upper_size(variable)?);
        Some(if variable.range.is_some() {
            Fact::below(upper)
        } else {
            Fact {
                below: Vec::new(),
                at_most: upper,
            }
        })
    }

    fn fact(&self, expr: &Expr) -> Option<Fact> {
        match expr {
            Expr::Paren(inner) => self.fact(&inner.expr),
            Expr::Group(inner) => self.fact(&inner.expr),
            Expr::Reference(inner) => self.fact(&inner.expr),
            Expr::Unary(inner) if matches!(inner.op, UnOp::Deref(_)) => self.fact(&inner.expr),
            Expr::Cast(cast) => {
                let ty = cast.ty.to_token_stream().to_string();
                (ty == "u64" || ty == "usize").then(|| self.fact(&cast.expr))?
            }
            Expr::Lit(lit) => match &lit.lit {
                Lit::Int(int) => {
                    let value = int.base10_parse::<u64>().ok()?;
                    Some(Fact {
                        below: vec![Size::Literal(value.checked_add(1)?)],
                        at_most: vec![Size::Literal(value)],
                    })
                }
                _ => None,
            },
            Expr::Path(path) => {
                let name = path.path.get_ident()?.to_string();
                if let Some(local) = self.locals.get(&name) {
                    return local.clone();
                }
                let is_scalar = match (self.consts.get(&name), self.variables.get(&name)) {
                    (Some(konst), _) => konst.dims.is_empty(),
                    (None, Some(variable)) => variable.indices.is_empty(),
                    (None, None) => return None,
                };
                if !is_scalar {
                    return None;
                }
                let mut fact = self.declared_fact(&name).unwrap_or_default();
                fact.at_most.push(Size::Name(name));
                Some(fact)
            }
            Expr::Index(_) => {
                let (root, groups) = index_chain(expr);
                let name = self.model_array(root)?.to_string();
                let complete = match self.consts.get(&name) {
                    Some(konst) => {
                        groups.iter().map(|g| index_args(g).len()).sum::<usize>()
                            == konst.dims.len()
                    }
                    None => groups.len() == 1,
                };
                complete.then(|| self.declared_fact(&name))?
            }
            Expr::Binary(binary) => match &binary.op {
                // Model indices are unsigned, so subtracting never increases
                // them, and subtracting a positive literal from a number that
                // is at most `n` leaves it below `n`.
                BinOp::Sub(_) if !matches!(&*binary.left, Expr::Lit(_)) => {
                    let mut fact = self.fact(&binary.left)?;
                    if let Expr::Lit(lit) = &*binary.right
                        && let Lit::Int(int) = &lit.lit
                        && int.base10_parse::<u64>().is_ok_and(|value| value > 0)
                    {
                        fact.below.extend(fact.at_most.clone());
                    }
                    Some(fact)
                }
                BinOp::Rem(_) => Some(Fact::below(self.fact(&binary.right)?.at_most)),
                _ => None,
            },
            _ => None,
        }
    }

    /// What is known about the items of an iterator such as `0..n` or
    /// `(0..n).rev()`.
    fn item_fact(&self, expr: &Expr) -> Option<Fact> {
        match expr {
            Expr::Paren(inner) => self.item_fact(&inner.expr),
            Expr::Group(inner) => self.item_fact(&inner.expr),
            Expr::Range(range) if matches!(range.limits, RangeLimits::HalfOpen(_)) => {
                Some(Fact::below(self.fact(range.to.as_ref()?)?.at_most))
            }
            Expr::MethodCall(call)
                if [
                    "rev",
                    "filter",
                    "take",
                    "skip",
                    "step_by",
                    "take_while",
                    "skip_while",
                ]
                .iter()
                .any(|method| call.method == method) =>
            {
                self.item_fact(&call.receiver)
            }
            _ => None,
        }
    }

    /// The name of the model array that `expr` is, if it is one.
    fn model_array<'e>(&self, expr: &'e Expr) -> Option<&'e Ident> {
        let Expr::Path(path) = expr else {
            return None;
        };
        let ident = path.path.get_ident()?;
        self.is_model_array(ident).then_some(ident)
    }

    fn is_model_array(&self, ident: &Ident) -> bool {
        let is_own_index = self
            .variable
            .indices
            .iter()
            .any(|index| index.index_ident == *ident);
        let name = ident.to_string();
        !is_own_index
            && (self.variables.contains_key(&name)
                || self
                    .consts
                    .get(&name)
                    .is_some_and(|konst| !konst.dims.is_empty()))
    }

    fn fail(&mut self, span: Span, message: String) {
        if self.error.is_none() {
            self.error = Some(Error::new(span, message));
        }
    }

    fn check_reference(&mut self, array: &Ident, groups: &[&Expr]) {
        let name = array.to_string();
        let (sizes, args): (Vec<Size>, Vec<&Expr>) = if let Some(konst) = self.consts.get(&name) {
            // `grid[i][j]` means the same as `grid[i, j]`.
            let args: Vec<&Expr> = groups.iter().flat_map(|group| index_args(group)).collect();
            if args.len() > konst.dims.len() {
                let message = format!(
                    "`{name}` has {} but is given {}",
                    count(konst.dims.len(), "dimension"),
                    count(args.len(), "index")
                );
                return self.fail(array.span(), message);
            }
            (konst.dims.iter().map(Size::of).collect(), args)
        } else {
            // Anything after `x[i]` indexes the value of that cell, which is
            // ordinary Rust.
            let variable = &self.variables[&name];
            let args = index_args(groups[0]);
            if variable.indices.is_empty() {
                let message = format!(
                    "`{name}` is not declared with indices, so Ferric does not know its size. Declare it as `let {name}[i of n] : ...`, or index its value in plain Rust with `({name})[...]`"
                );
                return self.fail(array.span(), message);
            }
            if args.len() != variable.indices.len() {
                let message = format!(
                    "`{name}` has {} but is given {}",
                    count(variable.indices.len(), "dimension"),
                    count(args.len(), "index")
                );
                return self.fail(array.span(), message);
            }
            let sizes = variable
                .indices
                .iter()
                .map(|index| Size::Name(index.upper_ident.to_string()))
                .collect();
            (sizes, args)
        };
        for (size, arg) in sizes.into_iter().zip(args) {
            self.check_index(&name, size, arg);
        }
    }

    fn check_index(&mut self, array: &str, size: Size, arg: &Expr) {
        let known = self.fact(arg).map(|fact| fact.below).unwrap_or_default();
        let mut literal = None;
        for below in &known {
            match (below, &size) {
                (Size::Literal(value), Size::Literal(size)) if value <= size => return,
                (below, size) if below == size => return,
                (Size::Literal(value), Size::Name(_)) => {
                    literal = Some(literal.map_or(*value, |other: u64| other.min(*value)));
                }
                _ => {}
            }
        }
        // A literal fits a constant size if that constant is large enough,
        // which is checked once, when a sampler is created.
        if let (Some(min), Size::Name(size_name)) = (literal, &size)
            && let Some(konst) = self.consts.get(size_name)
        {
            self.requirements.push(SizeRequirement {
                const_ident: konst.const_ident.clone(),
                min,
                array: array.to_string(),
                variable: self.variable.var_ident.to_string(),
            });
            return;
        }
        let found = match known.first() {
            Some(known) => format!("this index is in `0..{known}`"),
            None => "the range of this index is not known".to_string(),
        };
        self.fail(
            first_span(arg),
            format!(
                "an index of `{array}` must be in `0..{size}`, but {found}. Declare the index with the range `0..{size}`, or store it in a variable that is"
            ),
        );
    }

    /// Check tokens that may not be a Rust expression, such as the arguments
    /// of a macro.
    fn check_tokens(&mut self, tokens: TokenStream) {
        if let Ok(expr) = syn::parse2::<Expr>(tokens.clone()) {
            return self.visit_expr(&expr);
        }
        let arguments = syn::punctuated::Punctuated::<Expr, Token![,]>::parse_terminated;
        if let Ok(arguments) = arguments.parse2(tokens.clone()) {
            return arguments.iter().for_each(|arg| self.visit_expr(arg));
        }
        // Find the array references by hand.
        let mut tokens = tokens.into_iter().peekable();
        while let Some(tt) = tokens.next() {
            match tt {
                TokenTree::Ident(ident) if self.is_model_array(&ident) => {
                    let mut reference = ident.to_token_stream();
                    while let Some(TokenTree::Group(group)) = tokens.peek()
                        && group.delimiter() == Delimiter::Bracket
                    {
                        reference.extend(tokens.next());
                    }
                    match syn::parse2::<Expr>(reference) {
                        Ok(expr) => self.visit_expr(&expr),
                        Err(error) => self.fail(ident.span(), error.to_string()),
                    }
                }
                TokenTree::Group(group) => self.check_tokens(group.stream()),
                _ => {}
            }
        }
    }

    /// Bring the names in `pat` into scope.
    fn bind(&mut self, pat: &Pat, fact: Option<Fact>) {
        match pat {
            Pat::Ident(ident) if ident.mutability.is_none() && ident.subpat.is_none() => {
                self.locals.insert(ident.ident.to_string(), fact);
            }
            Pat::Type(typed) => self.bind(&typed.pat, fact),
            Pat::Reference(reference) => self.bind(&reference.pat, fact),
            _ => {
                struct Names<'b>(&'b mut HashMap<String, Option<Fact>>);
                impl<'ast> Visit<'ast> for Names<'_> {
                    fn visit_pat_ident(&mut self, node: &'ast syn::PatIdent) {
                        self.0.insert(node.ident.to_string(), None);
                        visit::visit_pat_ident(self, node);
                    }
                }
                Names(&mut self.locals).visit_pat(pat);
            }
        }
    }

    fn scoped(&mut self, body: impl FnOnce(&mut Self)) {
        let saved = self.locals.clone();
        body(self);
        self.locals = saved;
    }

    fn check_closure(&mut self, closure: &syn::ExprClosure, fact: Option<Fact>) {
        self.scoped(|this| {
            let mut fact = fact.filter(|_| closure.inputs.len() == 1);
            for input in &closure.inputs {
                this.bind(input, fact.take());
            }
            this.visit_expr(&closure.body);
        });
    }
}

impl<'ast> Visit<'ast> for Checker<'_> {
    fn visit_expr_index(&mut self, node: &'ast syn::ExprIndex) {
        let expr = Expr::Index(node.clone());
        let (root, groups) = index_chain(&expr);
        if let Some(array) = self.model_array(root) {
            self.check_reference(array, &groups);
        } else {
            self.visit_expr(root);
        }
        for group in groups {
            self.visit_expr(group);
        }
    }

    fn visit_block(&mut self, node: &'ast syn::Block) {
        self.scoped(|this| visit::visit_block(this, node));
    }

    fn visit_local(&mut self, node: &'ast syn::Local) {
        let mut fact = None;
        if let Some((_, init)) = &node.init {
            self.visit_expr(init);
            fact = self.fact(init);
        }
        self.bind(&node.pat, fact);
    }

    fn visit_expr_let(&mut self, node: &'ast syn::ExprLet) {
        self.visit_expr(&node.expr);
        self.bind(&node.pat, None);
    }

    fn visit_expr_if(&mut self, node: &'ast syn::ExprIf) {
        self.scoped(|this| {
            this.visit_expr(&node.cond);
            this.visit_block(&node.then_branch);
        });
        if let Some((_, otherwise)) = &node.else_branch {
            self.visit_expr(otherwise);
        }
    }

    fn visit_expr_while(&mut self, node: &'ast syn::ExprWhile) {
        self.scoped(|this| visit::visit_expr_while(this, node));
    }

    fn visit_arm(&mut self, node: &'ast syn::Arm) {
        self.scoped(|this| {
            this.bind(&node.pat, None);
            visit::visit_arm(this, node);
        });
    }

    fn visit_expr_for_loop(&mut self, node: &'ast syn::ExprForLoop) {
        self.visit_expr(&node.expr);
        let fact = self.item_fact(&node.expr);
        self.scoped(|this| {
            this.bind(&node.pat, fact);
            this.visit_block(&node.body);
        });
    }

    fn visit_expr_closure(&mut self, node: &'ast syn::ExprClosure) {
        self.check_closure(node, None);
    }

    fn visit_expr_method_call(&mut self, node: &'ast syn::ExprMethodCall) {
        self.visit_expr(&node.receiver);
        // The closure of `(0..n).map(|i| ...)` is called with the items.
        // Where a closure is called with something else (`scan`, `fold`), it
        // takes more than one argument.
        let fact = self.item_fact(&node.receiver);
        for arg in &node.args {
            match arg {
                Expr::Closure(closure) => self.check_closure(closure, fact.clone()),
                other => self.visit_expr(other),
            }
        }
    }

    fn visit_macro(&mut self, node: &'ast syn::Macro) {
        self.check_tokens(node.tokens.clone());
    }

    // A nested function cannot read model variables.
    fn visit_item(&mut self, _node: &'ast syn::Item) {}
}

/// The largest value of a variable, or the size its values are below.
fn upper_size(variable: &VariableIR) -> Option<Size> {
    if let Some(range) = &variable.range {
        return Some(Size::of(range));
    }
    match variable.max_expr.as_ref()? {
        Expr::Path(path) => Some(Size::Name(path.path.get_ident()?.to_string())),
        Expr::Lit(lit) => match &lit.lit {
            Lit::Int(int) => Some(Size::Literal(int.base10_parse().ok()?)),
            _ => None,
        },
        _ => None,
    }
}

/// Split `a[i][j]` into `a` and `[i, j]`.
fn index_chain(expr: &Expr) -> (&Expr, Vec<&Expr>) {
    let mut groups = Vec::new();
    let mut root = expr;
    while let Expr::Index(index) = root {
        groups.push(&*index.index);
        root = &index.expr;
    }
    groups.reverse();
    (root, groups)
}

/// The indices in one pair of brackets, which `tuple_indices` made a tuple
/// if there are several.
fn index_args(group: &Expr) -> Vec<&Expr> {
    match group {
        Expr::Tuple(tuple) => tuple.elems.iter().collect(),
        other => vec![other],
    }
}

fn count(n: usize, noun: &str) -> String {
    match (n, noun) {
        (1, _) => format!("1 {noun}"),
        (_, "index") => format!("{n} indices"),
        _ => format!("{n} {noun}s"),
    }
}

#[cfg(test)]
mod tests {
    use crate::analyze::{ModelIR, analyze};
    use crate::parse::ModelAst;
    use proc_macro2::TokenStream;
    use quote::quote;

    /// Analyze a model in which `probe` has the given dependency.
    fn analyze_probe(dependency: TokenStream) -> Result<ModelIR, syn::Error> {
        analyze(
            syn::parse2::<ModelAst>(quote! {
                name probes;
                const n : u64;
                const m : u64;
                const limit : u64;
                const to_m[n] : 0..m;
                const to_three[n] : 0..3;
                const plain[n] : u64;
                const grid[n, m] : f64;
                const pair[2] : f64;
                const some_n : 0..n;
                let size : u64 ~ Poisson::new(1.0) max limit;
                let x[a of n] : f64 ~ Normal::new(0.0, 1.0);
                let xy[a of n, b of m] : f64 ~ Normal::new(0.0, 1.0);
                let within[a of limit] : f64 = 0.0;
                let random[a of size] : f64 = 0.0;
                let counts[a of n] : u64 ~ Poisson::new(1.0) max limit;
                let pick : 0..size = 0;
                let vector : Vec<f64> = vec![1.0];
                let probe[i of n, j of m, s of size] : f64 = #dependency;
            })
            .unwrap(),
        )
    }

    #[test]
    fn indices_known_to_be_in_range_are_accepted() {
        for dependency in [
            quote!(x[i] + xy[i, j] + grid[i, j] + grid[i][j]),
            quote!(grid[i].iter().sum::<f64>()),
            quote!(xy[i, to_m[i]] + x[some_n] + grid[some_n, to_m[some_n]]),
            quote!(x[(i) as usize] + x[*&i]),
            quote!(if i == 0 { 0.0 } else { x[i - 1] + x[i - j] }),
            quote!(x[n - 1] + x[plain[i] % n]),
            quote!(pair[0] + pair[1] + pair[to_three[i] % 2]),
            // A bound with a `max` is no larger than that maximum.
            quote!(random[s] + random[pick] + within[s] + within[pick]),
            quote!({
                let mut total = 0.0;
                for k in 0..n {
                    total += x[k];
                }
                let last = i;
                let count = counts[last];
                for k in (0..count).rev() {
                    total += within[k];
                }
                total
            }),
            quote!((0..n).filter(|&k| x[k] > 0.0).map(|k| xy[k, j]).sum::<f64>()),
            quote!(vec![x[i], x[some_n]].len() as f64),
            quote!(vec![x[i]; 3].len() as f64),
            quote!((vector)[0]),
            quote!(match i {
                0 => 0.0,
                k if x[i] > 0.0 => k as f64,
                _ => x[i],
            }),
            // Indexing a local is ordinary Rust.
            quote!({
                let v = vector;
                v[i as usize]
            }),
        ] {
            let text = dependency.to_string();
            if let Err(error) = analyze_probe(dependency) {
                panic!("{text}: {error}");
            }
        }
    }

    #[test]
    fn indices_not_known_to_be_in_range_are_rejected() {
        let unknown = "the range of this index is not known";
        for (dependency, expected) in [
            (
                quote!(x[j]),
                "must be in `0..n`, but this index is in `0..m`",
            ),
            (quote!(xy[j, i]), "must be in `0..n`"),
            (quote!(grid[i][i]), "must be in `0..m`"),
            (quote!(x[to_m[i]]), "this index is in `0..m`"),
            (quote!(x[plain[i]]), unknown),
            (quote!(x[i + 1]), unknown),
            (quote!(x[i as i64 - 1]), unknown),
            (quote!(x[n]), unknown),
            (quote!(within[counts[i]]), unknown),
            (quote!(pair[2]), "must be in `0..2`"),
            (quote!(pair[to_three[i]]), "this index is in `0..3`"),
            // The size of `random` can be zero.
            (quote!(random[0]), "must be in `0..size`"),
            (quote!(x[grid[i]]), unknown),
            (quote!(x[i, j]), "has 1 dimension but is given 2 indices"),
            (quote!(xy[i]), "has 2 dimensions but is given 1 index"),
            (quote!(pair[0][0]), "has 1 dimension but is given 2 indices"),
            (quote!(vector[0]), "is not declared with indices"),
            // A local hides an index of the same name, and a mutable one can
            // change after it is set.
            (
                quote!({
                    let i = j;
                    x[i]
                }),
                "this index is in `0..m`",
            ),
            (
                quote!({
                    let mut k = i;
                    k += 1;
                    x[k]
                }),
                unknown,
            ),
            (
                quote!({
                    let mut t = 0.0;
                    for k in 0..m {
                        t += x[k];
                    }
                    t
                }),
                "`0..m`",
            ),
            (
                quote!({
                    let mut t = 0.0;
                    for k in 0..=n {
                        t += x[k];
                    }
                    t
                }),
                unknown,
            ),
            (quote!((0..m).map(|i| x[i]).sum::<f64>()), "`0..m`"),
            (quote!((0..n).fold(0.0, |i, k| x[k])), unknown),
            (
                quote!(if let Some(i) = Some(7) { x[i] } else { 0.0 }),
                unknown,
            ),
            (
                quote!({
                    while let Some(i) = Some(7) {
                        x[i];
                    }
                    0.0
                }),
                unknown,
            ),
            (
                quote!(match 7 {
                    i => x[i],
                }),
                unknown,
            ),
            // Macros are checked too.
            (quote!(vec![x[j]].len() as f64), "`0..m`"),
            (quote!(vec![x[j]; 3].len() as f64), "`0..m`"),
            (quote!(matches!(x[j], 0.0 | 1.0) as u8 as f64), "`0..m`"),
            (quote!(f(x[i], (1, x[j]))), "`0..m`"),
        ] {
            let text = dependency.to_string();
            match analyze_probe(dependency) {
                Ok(_) => panic!("{text}: accepted"),
                Err(error) => assert!(error.to_string().contains(expected), "{text}: {error}"),
            }
        }
    }

    #[test]
    fn literal_indices_require_a_large_enough_constant() {
        let ir = analyze_probe(quote!({
            let mut total = x[4];
            for k in 0..2 {
                total += grid[0, k];
            }
            total
        }))
        .unwrap();
        let found: Vec<_> = ir
            .size_requirements
            .iter()
            .map(|r| (r.const_ident.to_string(), r.min))
            .collect();
        assert_eq!(
            found,
            [
                ("n".to_string(), 5),
                ("n".to_string(), 1),
                ("m".to_string(), 2)
            ]
        );
    }
}
