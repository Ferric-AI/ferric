// Copyright 2022 The Ferric AI Project Developers
use proc_macro2::{Delimiter, Group, Spacing, TokenStream, TokenTree};
use quote::{format_ident, quote};
use std::collections::HashMap;
use syn::{Ident, Type, parse_quote};

use crate::analyze::{ConstantIR, ModelIR, VariableIR};
use crate::parse::Bound;
use crate::ranges::has_comma;

pub fn codegen(ir: ModelIR) -> TokenStream {
    let model_ident = ir.model_ident;

    // process all the use statements;
    let mut use_stmts = Vec::<TokenStream>::new();
    for use_expr in ir.use_exprs.iter() {
        let use_stmt = quote! {use #use_expr};
        use_stmts.push(use_stmt);
    }
    // additional use statements needed for code generation
    use_stmts.push(quote! {use ferric::FeOption});

    let mut const_model_fields = Vec::<TokenStream>::new();
    let mut observed_data_fields = Vec::<TokenStream>::new();
    let mut observed_data_inits = Vec::<TokenStream>::new();
    let mut const_world_fields = Vec::<TokenStream>::new();
    let mut const_new_params = Vec::<TokenStream>::new();
    let mut const_new_inits = Vec::<TokenStream>::new();
    let mut const_model_args = Vec::<TokenStream>::new();
    let mut shared_fork_inits = Vec::<TokenStream>::new();
    let mut new_checks = Vec::<TokenStream>::new();
    // Field descriptions for `Model::info()`: constants, then observed
    // variables, then queries, matching the order of the generated structs.
    let mut const_infos = Vec::<TokenStream>::new();
    let mut obs_infos = Vec::<TokenStream>::new();
    let mut query_infos = Vec::<TokenStream>::new();

    // Iterate constants and variables in declaration order, never HashMap
    // order, so generated code is the same on every build.  For variables it
    // also matters for correctness: observed values are pinned up front, and
    // an observed index bound must be pinned before the observed cells it
    // sizes.  Analysis guarantees bounds are declared first.
    let mut ordered_consts: Vec<&ConstantIR> = ir.consts.values().collect();
    ordered_consts.sort_by_key(|konst| konst.order);
    let ordered_variables = variables_in_declaration_order(&ir.variables);

    for konst in ordered_consts {
        let const_ident = &konst.const_ident;
        let field_ident = const_field_ident(konst);
        let ty = value_type(&konst.type_ident, konst.dims.len());
        if !konst.dims.is_empty() {
            new_checks.push(const_size_check(konst, 0, quote! { #const_ident }));
        }
        if let Some(range) = &konst.range {
            new_checks.push(given_values_check(
                const_ident,
                konst.dims.len(),
                false,
                range,
            ));
        }
        const_model_fields.push(quote! { pub #const_ident: #ty, });
        let const_bounds: Vec<TokenStream> = konst
            .dims
            .iter()
            .map(|dim| {
                let size = size_tokens(dim);
                quote! { ferric::IndexBound::Exactly(#size) }
            })
            .collect();
        const_infos.push(field_info_tokens(
            const_ident,
            quote! { Constant },
            &ty,
            const_bounds,
            konst.range.as_ref(),
        ));
        observed_data_fields.push(quote! { pub #const_ident: #ty, });
        observed_data_inits.push(quote! { #const_ident: self.#const_ident.clone(), });
        const_new_params.push(quote! { #const_ident: #ty, });
        let shared_ty = shared_array_type(&ty);
        let shared_new = shared_array_new(quote! { #const_ident });
        if konst.dims.is_empty() {
            // A constant may be used only as a size or a range.
            const_world_fields.push(quote! { #[allow(dead_code)] #field_ident: #ty, });
            const_new_inits.push(quote! { #field_ident: #const_ident, });
        } else {
            // Shared and never modified, so a dependency can hold on to the
            // array while it evaluates random variables, without copying it.
            const_world_fields.push(quote! { #field_ident: #shared_ty, });
            const_new_inits.push(quote! { #field_ident: #shared_new, });
        }
        const_model_args.push(quote! { self.#const_ident.clone(), });
        if konst.dims.is_empty() {
            shared_fork_inits.push(quote! { #field_ident: self.#field_ident.clone(), });
        } else {
            shared_fork_inits.push(shared_array_fork(&field_ident));
        }
    }

    for requirement in &ir.size_requirements {
        let size = &requirement.const_ident;
        let min = requirement.min;
        let message = format!(
            "the dependency of `{}` uses the index {} of `{}`, so `{}` must be at least {}, but it is {{}}",
            requirement.variable,
            min - 1,
            requirement.array,
            size,
            min
        );
        new_checks.push(quote! {
            if (#size as u64) < #min {
                panic!(#message, #size);
            }
        });
    }

    let mut var_fields = Vec::<TokenStream>::new();
    let mut var_inits = Vec::<TokenStream>::new();
    let mut reset_stmts = Vec::<TokenStream>::new();
    let mut bound_log_cum_fields = Vec::<TokenStream>::new();
    let mut bound_log_cum_inits = Vec::<TokenStream>::new();
    let mut bound_log_cum_reset_stmts = Vec::<TokenStream>::new();
    let mut observed_value_methods = Vec::<TokenStream>::new();
    let mut eval_methods = Vec::<TokenStream>::new();
    let mut query_fields = Vec::<TokenStream>::new();
    let mut query_sample_fields = Vec::<TokenStream>::new();
    let mut obs_model_fields = Vec::<TokenStream>::new();
    let mut obs_world_fields = Vec::<TokenStream>::new();
    let mut obs_new_params = Vec::<TokenStream>::new();
    let mut obs_new_inits = Vec::<TokenStream>::new();
    let mut obs_model_args = Vec::<TokenStream>::new();
    let mut rejection_checks = Vec::<TokenStream>::new();
    let mut weighted_log_terms = Vec::<TokenStream>::new();
    let mut importance_det_observation_checks = Vec::<TokenStream>::new();
    let mut proposal_fields = Vec::<TokenStream>::new();
    let mut proposal_inits = Vec::<TokenStream>::new();
    let mut proposed_value_methods = Vec::<TokenStream>::new();
    let mut proposal_prior_log_terms = Vec::<TokenStream>::new();
    let mut trace_proposal_fields = Vec::<TokenStream>::new();
    let mut trace_sample_fields = Vec::<TokenStream>::new();
    let mut trace_proposal_prior_log_terms = Vec::<TokenStream>::new();
    let mut trace_observed_log_terms = Vec::<TokenStream>::new();
    let mut trace_det_observation_checks = Vec::<TokenStream>::new();

    // process all the variables in the model
    for variable in ordered_variables {
        let var_ident = format_ident!("var_{}", &variable.var_ident);
        let eval_var = format_ident!("eval_{}", &variable.var_ident);
        let value_type = value_type(&variable.type_ident, variable.indices.len());
        if variable.indices.is_empty() {
            var_fields.push(quote! { #var_ident: FeOption<#value_type>, });
        } else {
            let cache_type = cache_type(&variable.type_ident, variable.indices.len());
            var_fields.push(quote! { #var_ident: FeOption<#cache_type>, });
        }
        var_inits.push(quote! { #var_ident: FeOption::Unknown, });
        reset_stmts.push(quote! { self.#var_ident = FeOption::Unknown; });

        if variable.is_stochastic && variable.max_expr.is_some() {
            let field_ident = bound_log_cum_field_ident(variable);
            let field_type = crate::codegen::value_type(&parse_quote!(f64), variable.indices.len());
            bound_log_cum_fields.push(quote! { #field_ident: FeOption<#field_type>, });
            bound_log_cum_inits.push(quote! { #field_ident: FeOption::Unknown, });
            bound_log_cum_reset_stmts.push(quote! { self.#field_ident = FeOption::Unknown; });
        }

        eval_methods.push(eval_methods_for(variable, &ir.variables, &ir.consts));
        eval_methods.push(bound_log_cum_method_for(
            variable,
            &ir.variables,
            &ir.consts,
        ));

        if variable.is_stochastic {
            trace_sample_fields.push(trace_sample_field(variable));
        }

        if variable.is_queried {
            let query_ident = &variable.var_ident;
            let query_type = eval_value_type(variable);
            query_fields.push(quote! { pub #query_ident: #query_type, });
            query_infos.push(field_info_tokens(
                query_ident,
                quote! { Query },
                &query_type,
                index_bound_tokens(variable, &ir.variables, &ir.consts),
                variable.range.as_ref(),
            ));
            query_sample_fields.push(quote! { #query_ident: self.#eval_var(), });
        }

        if variable.is_stochastic && !variable.is_observed {
            let proposal_ident = &variable.var_ident;
            let proposal_type = proposal_type(&variable.type_ident, variable.indices.len());
            proposal_fields.push(quote! { pub #proposal_ident: #proposal_type, });
            if variable.indices.is_empty() {
                proposal_inits.push(quote! { #proposal_ident: None, });
            } else {
                proposal_inits.push(quote! { #proposal_ident: Vec::new(), });
            }
            proposed_value_methods.push(proposed_value_method(variable));
            proposal_prior_log_terms.push(proposal_prior_log_term(
                variable,
                &ir.variables,
                &ir.consts,
            ));
            trace_proposal_fields.push(trace_proposal_field(variable));
            trace_proposal_prior_log_terms.push(trace_proposal_prior_log_term(
                variable,
                &ir.variables,
                &ir.consts,
            ));
        }

        if variable.is_observed {
            let obs_ident = &variable.var_ident;
            let obs_field = format_ident!("obs_{}", &variable.var_ident);
            if variable.is_stochastic {
                observed_value_methods.push(observed_value_method(variable));
            }
            if let Some(range) = &variable.range {
                let dims = variable.indices.len();
                new_checks.push(given_values_check(obs_ident, dims, dims > 0, range));
            }
            let obs_type = observed_type(&variable.type_ident, variable.indices.len());
            obs_model_fields.push(quote! { pub #obs_ident: #obs_type, });
            obs_infos.push(field_info_tokens(
                obs_ident,
                quote! { Observed },
                &obs_type,
                index_bound_tokens(variable, &ir.variables, &ir.consts),
                variable.range.as_ref(),
            ));
            observed_data_fields.push(quote! { pub #obs_ident: #obs_type, });
            observed_data_inits.push(quote! { #obs_ident: self.#obs_ident.clone(), });
            obs_new_params.push(quote! { #obs_ident: #obs_type, });
            obs_model_args.push(quote! { self.#obs_ident.clone(), });
            if variable.indices.is_empty() {
                obs_world_fields.push(quote! { #obs_field: #obs_type, });
                obs_new_inits.push(quote! { #obs_field: #obs_ident, });
                shared_fork_inits.push(quote! { #obs_field: self.#obs_field.clone(), });
            } else {
                // Shared and never modified, like an array constant: a world
                // reads an observed array without copying it, and the worlds
                // of a parallel run share one copy.
                let shared_ty = shared_array_type(&obs_type);
                let shared_new = shared_array_new(quote! { #obs_ident });
                obs_world_fields.push(quote! { #obs_field: #shared_ty, });
                obs_new_inits.push(quote! { #obs_field: #shared_new, });
                shared_fork_inits.push(shared_array_fork(&obs_field));
            }
            let matched =
                observation_matches(variable, observed_value(variable), quote! { sampled });
            rejection_checks.push(quote! {
                {
                    let sampled = self.#eval_var();
                    if !(#matched) {
                        continue;
                    }
                }
            });

            if variable.is_stochastic && variable.indices.is_empty() {
                let eval_dist_var = format_ident!("evaldist_{}", &variable.var_ident);
                let log_prob_expr = weighted_log_prob_expr(
                    quote! { dist },
                    quote! { &self.#obs_field },
                    variable,
                    &ir.variables,
                    &ir.consts,
                    Some(quote! { bound_log_cum }),
                );
                let bound_log_cum = if variable.max_expr.is_some() {
                    let eval_bound = bound_log_cum_eval_ident(variable);
                    quote! { let bound_log_cum = self.#eval_bound(); }
                } else {
                    quote! {}
                };
                let dist = bind_dist(
                    variable,
                    quote! { self.#eval_dist_var() },
                    quote! {
                        log_weight += f64::NEG_INFINITY;
                        break '__ferric_term;
                    },
                );
                weighted_log_terms.push(scalar_term_block(
                    variable,
                    quote! {
                        #dist
                        #bound_log_cum
                        log_weight += #log_prob_expr;
                    },
                ));
                trace_observed_log_terms.push(trace_scalar_observed_log_term(
                    variable,
                    &ir.variables,
                    &ir.consts,
                ));
            } else if variable.is_stochastic {
                weighted_log_terms.push(array_weighted_log_term(
                    variable,
                    &ir.variables,
                    &ir.consts,
                ));
                trace_observed_log_terms.push(trace_array_observed_log_term(
                    variable,
                    &ir.variables,
                    &ir.consts,
                ));
            } else {
                importance_det_observation_checks.push(quote! {
                    {
                        let sampled = self.#eval_var();
                        if !(#matched) {
                            log_weight = f64::NEG_INFINITY;
                        }
                    }
                });
                trace_det_observation_checks.push(trace_det_observation_check(variable));
            }
        }
    }

    // Weighted sampling is only valid when every observed variable is stochastic.
    // When a deterministic variable is observed we cannot evaluate its log-likelihood,
    // so we omit the weighted-sampling infrastructure entirely.
    let has_det_observed = ir
        .variables
        .values()
        .any(|v| v.is_observed && !v.is_stochastic);
    let weighted = !has_det_observed;
    let model_name = model_ident.to_string();

    let weighted_world_structs = if !has_det_observed {
        quote! {
            /// Iterator adaptor over [`World`] that yields [`WeightedSample`]s
            /// from self-normalised importance sampling.
            ///
            /// Obtain one via [`Model::weighted_sample_iter`].
            pub struct WeightedWorld<R>(World<R>);

            impl<R: rand::Rng> Iterator for WeightedWorld<R> {
                type Item = WeightedSample;

                fn next(&mut self) -> Option<Self::Item> {
                    Some(self.0.weighted_sample())
                }
            }
        }
    } else {
        quote! {}
    };

    let weighted_structs = quote! {
            /// A sample returned by self-normalised importance sampling via
            /// [`Model::weighted_sample_iter`].
            ///
            /// The queried variables live in the nested `sample` field so
            /// that `log_weight` can never collide with a user-defined
            /// random variable name.  Use [`ferric::weighted_mean`],
            /// [`ferric::weighted_std`], and
            /// [`ferric::effective_sample_size`] to compute posterior
            /// statistics.
            ///
            /// # Example access pattern
            ///
            /// ```text
            /// for ws in model.weighted_sample_iter(-1).take(n) {
            ///     vals.push(ws.sample.my_var as u8 as f64);
            ///     log_weights.push(ws.log_weight);
            /// }
            /// ```
            pub struct WeightedSample {
                /// Sum of log-likelihoods of all observations under the
                /// latent variables drawn in this sample.  Produced by
                /// $\sum_i \log p(\text{obs}_i \mid \text{latents})$.
                pub log_weight: f64,
                /// The queried variable values for this sample.
                pub sample: Sample,
            }

            /// Constants and observed values available to an importance
            /// proposer during initialization.
            ///
            /// This generated struct lets proposal code depend on the model
            /// inputs without carrying an ad hoc copy of the observations.
            pub struct ObservedData {
                #(#observed_data_fields)*
            }

            #weighted_world_structs

            /// A user-supplied proposal for latent stochastic variables.
            ///
            /// `log_prob` is the proposal log-density/log-probability for all
            /// values supplied in this proposal.  A field left as `None` (or
            /// omitted from an indexed vector) means the value is unknown, so
            /// it is drawn from the model prior.  Whenever the world evaluates a
            /// proposed variable it uses the proposed value instead of
            /// sampling, so the order of evaluation does not matter.  A Ferric
            /// variable never has the value `None`.  Leave a variable as `None`
            /// wherever it is undefined, and propose no cells past an index
            /// bound.
            pub struct Proposal {
                pub log_prob: f64,
                #(#proposal_fields)*
            }

            impl Proposal {
                pub fn new(log_prob: f64) -> Proposal {
                    Proposal {
                        log_prob,
                        #(#proposal_inits)*
                    }
                }
            }

            /// Trait implemented by model-specific importance proposers.
            ///
            /// An importance proposer is a fixed proposal distribution: every
            /// proposal is drawn independently of the ones before it.  A
            /// sampler builds exactly one proposer with [`Proposer::new`] and
            /// never clones it; every proposal, on every worker thread, is
            /// drawn from that one object.  So [`Proposer::propose`] takes
            /// `&self`, and a proposer must keep no history: do not change
            /// it through interior mutability (a `Mutex`, atomics and the
            /// like).  Parallel samplers share it between threads, so they
            /// also need it to be `Send + Sync`, which rules out `Cell` and
            /// `RefCell`.
            pub trait Proposer<R: rand::Rng> {
                /// Construct the proposer from model constants and observations.
                fn new(data: &ObservedData) -> Self;

                /// Draw one proposal, independently of any earlier one.  The
                /// returned `log_prob` must be the joint log probability of
                /// all proposed values under the proposal distribution.
                fn propose(&self, rng: &mut R) -> Proposal;
            }

            /// Iterator adaptor over [`World`] that yields [`WeightedSample`]s
            /// from user-proposal importance sampling.
            pub struct ImportanceWorld<R, P> {
                world: World<R>,
                proposer: std::sync::Arc<P>,
                trace_remaining: usize,
                trace_index: usize,
                /// Where traced samples are written.
                trace_out: Option<Box<dyn std::io::Write + Send>>,
            }

            impl<R: rand::Rng, P: Proposer<R>> Iterator for ImportanceWorld<R, P> {
                type Item = WeightedSample;

                fn next(&mut self) -> Option<Self::Item> {
                    if self.trace_remaining > 0 {
                        let mut stdout;
                        let out: &mut dyn std::io::Write = match &mut self.trace_out {
                            Some(out) => &mut **out,
                            None => {
                                stdout = std::io::stdout();
                                &mut stdout
                            }
                        };
                        let sample = self.world.importance_sample_debug_to(
                            &*self.proposer,
                            self.trace_index,
                            out,
                        );
                        let _ = out.flush();
                        self.trace_remaining -= 1;
                        self.trace_index += 1;
                        Some(sample)
                    } else {
                        Some(self.world.importance_sample(&*self.proposer))
                    }
                }
            }
    };

    let weighted_sample_iter_method = if !has_det_observed {
        quote! {
            /// Returns an iterator of importance-weighted samples using
            /// self-normalised importance sampling (SNIS).
            ///
            /// Each call to [`Iterator::next`] draws the latent variables
            /// from their priors and sets
            ///
            /// ```text
            /// log_weight = Σ log p(obs_i | latent variables)
            /// ```
            ///
            /// Collect the `log_weight` values alongside the queried
            /// fields and pass them to [`ferric::weighted_mean`],
            /// [`ferric::weighted_std`], or
            /// [`ferric::effective_sample_size`] to obtain posterior
            /// estimates.
            ///
            /// # When to use
            ///
            /// Valid for **all** models where every observed variable is
            /// stochastic (has a distribution).  Also correct (though less
            /// sample-efficient than rejection sampling) for purely discrete
            /// models.
            ///
            /// Samples are drawn on the calling thread; call
            /// [`ferric::Samples::parallelism`] on the iterator to draw them on
            /// worker threads, which share the model's constants and observations.
            pub fn weighted_sample_iter(
                &self,
            ) -> ferric::Samples<WeightedWorld<ferric::SampleRng>> {
                let shared = self.__ferric_shared_world();
                ferric::Samples::lazy(move |start| match start.threads {
                    None => ferric::Samples::sequential_streams(
                        WeightedWorld(shared.__ferric_fork(ferric::sample_rng(start.seed))),
                        |weighted, index| weighted.0.__ferric_start_sample(index),
                    ),
                    Some(num_threads) => ferric::Samples::parallel(
                        num_threads,
                        || shared.__ferric_fork(()),
                        move |world| world.__ferric_fork(ferric::sample_rng(start.seed)),
                        |world, index| {
                            world.__ferric_start_sample(index);
                            world.weighted_sample()
                        },
                    ),
                })
            }
        }
    } else {
        quote! {}
    };

    let importance_sample_iter_method = quote! {
        /// Returns an iterator of importance-weighted samples using a
        /// user-supplied proposal distribution.
        ///
        /// Samples are drawn on the calling thread; call
        /// [`ferric::Samples::parallelism`] on the iterator to draw them on
        /// worker threads, which share the model's constants and observations.
        /// The sampler builds one proposer with [`Proposer::new`], and every
        /// thread draws its proposals from that one proposer.
        pub fn importance_sample_iter<P>(
            &self,
        ) -> ferric::Samples<ImportanceWorld<ferric::SampleRng, P>>
        where
            P: Proposer<ferric::SampleRng> + Send + Sync + 'static,
        {
            let shared = self.__ferric_shared_world();
            let proposer = std::sync::Arc::new(P::new(&self.observed_data()));
            ferric::Samples::lazy(move |start| match start.threads {
                None => ferric::Samples::sequential_streams(
                    ImportanceWorld {
                        world: shared.__ferric_fork(ferric::sample_rng(start.seed)),
                        proposer,
                        trace_remaining: 0,
                        trace_index: 0,
                        trace_out: None,
                    },
                    |importance, index| importance.world.__ferric_start_sample(index),
                ),
                Some(num_threads) => ferric::Samples::parallel(
                    num_threads,
                    || (shared.__ferric_fork(()), std::sync::Arc::clone(&proposer)),
                    move |(world, proposer)| {
                        (world.__ferric_fork(ferric::sample_rng(start.seed)), proposer)
                    },
                    |(world, proposer), index| {
                        world.__ferric_start_sample(index);
                        world.importance_sample(&**proposer)
                    },
                ),
            })
        }

        /// Alias for [`Model::importance_sample_iter`].
        pub fn importance_sampler<P>(
            &self,
        ) -> ferric::Samples<ImportanceWorld<ferric::SampleRng, P>>
        where
            P: Proposer<ferric::SampleRng> + Send + Sync + 'static,
        {
            self.importance_sample_iter::<P>()
        }

        /// Returns an importance-sampling iterator that prints a detailed
        /// trace for the first `samples_to_trace` worlds to standard output.
        ///
        /// The trace includes the full proposal object, the model-prior
        /// log-probability terms for proposed values, observed likelihood
        /// terms, sampled stochastic values, and final log weight.  After the
        /// traced prefix, the iterator continues without printing.  It
        /// samples on the calling thread only, so the traces come in order.
        /// [`Model::importance_sample_iter_debug_to`] writes the trace
        /// somewhere else.
        pub fn importance_sample_iter_debug<P>(
            &self,
            samples_to_trace: usize,
        ) -> ferric::Samples<ImportanceWorld<ferric::SampleRng, P>>
        where
            P: Proposer<ferric::SampleRng> + 'static,
        {
            self.importance_sample_iter_debug_to::<P, _>(samples_to_trace, std::io::stdout())
        }

        /// Like [`Model::importance_sample_iter_debug`], but writes the trace
        /// to `out`.
        pub fn importance_sample_iter_debug_to<P, W>(
            &self,
            samples_to_trace: usize,
            out: W,
        ) -> ferric::Samples<ImportanceWorld<ferric::SampleRng, P>>
        where
            P: Proposer<ferric::SampleRng> + 'static,
            W: std::io::Write + Send + 'static,
        {
            let world = World::new(
                (),
                #(#const_model_args)*
                #(#obs_model_args)*
            );
            let proposer = std::sync::Arc::new(P::new(&self.observed_data()));
            ferric::Samples::lazy_sequential(move |start| {
                ferric::Samples::sequential_streams(
                    ImportanceWorld {
                        world: world.__ferric_fork(ferric::sample_rng(start.seed)),
                        proposer,
                        trace_remaining: samples_to_trace,
                        trace_index: 0,
                        trace_out: Some(Box::new(out)),
                    },
                    |importance, index| importance.world.__ferric_start_sample(index),
                )
            })
        }

        /// Alias for [`Model::importance_sample_iter_debug`].
        pub fn importance_sampler_debug<P>(
            &self,
            samples_to_trace: usize,
        ) -> ferric::Samples<ImportanceWorld<ferric::SampleRng, P>>
        where
            P: Proposer<ferric::SampleRng> + 'static,
        {
            self.importance_sample_iter_debug::<P>(samples_to_trace)
        }
    };

    let weighted_sample_method = if !has_det_observed {
        quote! {
            /// Draw one importance-weighted sample via self-normalised
            /// importance sampling.
            ///
            /// Latent variables are sampled from their priors; the
            /// `log_weight` field is set to
            ///
            /// ```text
            /// log_weight = Σ log p(obs_i | latent variables)
            /// ```
            ///
            /// Valid for discrete and continuous observations alike.
            pub fn weighted_sample(&mut self) -> WeightedSample {
                self.reset_for_weighted();
                let mut log_weight = 0.0f64;
                #(#weighted_log_terms)*
                WeightedSample {
                    log_weight,
                    sample: Sample {
                        #(#query_sample_fields)*
                    },
                }
            }
        }
    } else {
        quote! {}
    };

    let importance_sample_method = quote! {
        /// Draw one importance-weighted sample from a user-supplied
        /// proposal distribution.
        pub fn importance_sample<P>(&mut self, proposer: &P) -> WeightedSample
        where
            P: Proposer<R>,
        {
            self.reset_for_importance();
            let proposal = std::sync::Arc::new(proposer.propose(&mut self.rng));
            self.__ferric_proposal = Some(proposal.clone());

            let mut log_weight = -proposal.log_prob;
            #(#proposal_prior_log_terms)*
            #(#weighted_log_terms)*
            #(#importance_det_observation_checks)*
            WeightedSample {
                log_weight,
                sample: Sample {
                    #(#query_sample_fields)*
                },
            }
        }

        /// Draw one importance-weighted sample and print the terms that form
        /// its importance weight.  This is intended for diagnostics; prefer
        /// [`World::importance_sample`] for normal sampling.
        pub fn importance_sample_debug<P>(
            &mut self,
            proposer: &P,
            trace_index: usize,
        ) -> WeightedSample
        where
            P: Proposer<R>,
        {
            self.importance_sample_debug_to(proposer, trace_index, &mut std::io::stdout())
        }

        /// Like [`World::importance_sample_debug`], but writes the trace to
        /// `__ferric_out`.
        pub fn importance_sample_debug_to<P>(
            &mut self,
            proposer: &P,
            trace_index: usize,
            __ferric_out: &mut dyn std::io::Write,
        ) -> WeightedSample
        where
            P: Proposer<R>,
        {
            self.reset_for_importance();
            let proposal = std::sync::Arc::new(proposer.propose(&mut self.rng));
            self.__ferric_proposal = Some(proposal.clone());
            ferric::__trace!(__ferric_out, "Ferric importance sample trace #{}", trace_index);
            ferric::__trace!(__ferric_out, "proposal:");
            ferric::__trace!(__ferric_out, "  log_prob = {:.12}", proposal.log_prob);
            #(#trace_proposal_fields)*

            let mut log_weight = -proposal.log_prob;
            let mut model_prior_log_prob = 0.0f64;
            let mut observed_log_prob = 0.0f64;
            ferric::__trace!(__ferric_out, "model prior terms for proposed values:");
            #(#trace_proposal_prior_log_terms)*
            ferric::__trace!(__ferric_out, "model prior log_prob total = {:.12}", model_prior_log_prob);
            ferric::__trace!(__ferric_out, "observed likelihood terms:");
            #(#trace_observed_log_terms)*
            #(#trace_det_observation_checks)*
            ferric::__trace!(__ferric_out, "observed likelihood log_prob total = {:.12}", observed_log_prob);
            ferric::__trace!(__ferric_out, "sampled stochastic values:");
            #(#trace_sample_fields)*
            ferric::__trace!(__ferric_out, "proposal correction -log q = {:.12}", -proposal.log_prob);
            ferric::__trace!(__ferric_out, "final log_weight = {:.12}", log_weight);
            ferric::__trace!(__ferric_out);
            WeightedSample {
                log_weight,
                sample: Sample {
                    #(#query_sample_fields)*
                },
            }
        }
    };

    let active_eval_method = active_eval_method_for(&ir.variables);

    quote! {
        pub mod #model_ident {
            #(
                #use_stmts;
            )*

            /// A sample returned by rejection sampling via [`Model::sample_iter`].
            ///
            /// Every observed variable matched its observed value exactly, so
            /// all queried fields are drawn from the exact posterior.
            pub struct Sample {
                #(#query_fields)*
            }

            #weighted_structs

            /// The observed data for the model.
            pub struct Model {
                #(#const_model_fields)*
                #(#obs_model_fields)*
            }

            impl Model {
                /// Describes the model: its name, the name, role and type
                /// of each constant, observed variable and query, and the
                /// samplers it has.
                pub fn info() -> ferric::ModelInfo {
                    #[allow(unused_imports)]
                    use ferric::{DescribeKnown as _, DescribeOpaque as _};
                    ferric::ModelInfo {
                        name: #model_name,
                        weighted: #weighted,
                        fields: vec![
                            #(#const_infos)*
                            #(#obs_infos)*
                            #(#query_infos)*
                        ],
                    }
                }

                /// Returns an iterator of exact posterior samples via
                /// rejection sampling.
                ///
                /// Each call to [`Iterator::next`] loops internally until a
                /// prior sample is consistent with every observation, then
                /// returns that sample.
                ///
                /// # When to use
                ///
                /// Only valid when **all** observed variables are discrete.
                /// Conditioning on a continuous observed value has probability
                /// zero and this iterator will loop forever.  Use
                /// [`Model::weighted_sample_iter`] for models with continuous
                /// observations.
                ///
                /// Samples are drawn on the calling thread; call
                /// [`ferric::Samples::parallelism`] on the iterator to draw them on
                /// worker threads, which share the model's constants and observations.
                pub fn sample_iter(&self) -> ferric::Samples<World<ferric::SampleRng>> {
                    let shared = self.__ferric_shared_world();
                    ferric::Samples::lazy(move |start| match start.threads {
                        None => ferric::Samples::sequential_streams(
                            shared.__ferric_fork(ferric::sample_rng(start.seed)),
                            World::__ferric_start_sample,
                        ),
                        Some(num_threads) => ferric::Samples::parallel(
                            num_threads,
                            || shared.__ferric_fork(()),
                            move |world| world.__ferric_fork(ferric::sample_rng(start.seed)),
                            |world, index| {
                                world.__ferric_start_sample(index);
                                world.sample()
                            },
                        ),
                    })
                }

                /// A world without a random number generator that holds the
                /// model's constants and observations, for parallel runs to
                /// fork.
                fn __ferric_shared_world(&self) -> World<()> {
                    World::new(
                        (),
                        #(#const_model_args)*
                        #(#obs_model_args)*
                    )
                }

                /// Returns the generated constants-and-observations struct
                /// passed to user-defined importance proposers.
                pub fn observed_data(&self) -> ObservedData {
                    ObservedData {
                        #(#observed_data_inits)*
                    }
                }

                #weighted_sample_iter_method
                #importance_sample_iter_method
            }

            pub struct World<R> {
                rng: R,
                /// The proposal being used by the current importance sample.
                /// Evaluating a proposed variable reads its value from here
                /// instead of sampling it, so variables can be evaluated in
                /// any order.
                __ferric_proposal: Option<std::sync::Arc<Proposal>>,
                /// `true` while weighting samples by their observations:
                /// evaluating a stochastic observed variable then reads its
                /// observed value instead of sampling it.  Rejection sampling
                /// leaves it `false` and compares sampled values instead.
                __ferric_use_observations: bool,
                #(#const_world_fields)*
                #(#var_fields)*
                #(#bound_log_cum_fields)*
                #(#obs_world_fields)*
            }

            impl World<ferric::SampleRng> {
                /// Moves the random number generator to the stream of the
                /// sample with this index.
                #[doc(hidden)]
                pub fn __ferric_start_sample(&mut self, index: u64) {
                    ferric::start_sample(&mut self.rng, index);
                }
            }

            impl<R: rand::Rng> Iterator for World<R> {
                type Item = Sample;

                fn next(&mut self) -> Option<Self::Item> {
                    Some(self.sample())
                }
            }

            impl<R> World<R> {
                #[allow(clippy::too_many_arguments)]
                pub fn new(rng: R, #(#const_new_params)* #(#obs_new_params)*) -> World<R> {
                    #(#new_checks)*
                    World {
                        rng: rng,
                        __ferric_proposal: None,
                        __ferric_use_observations: false,
                        #(#const_new_inits)*
                        #(#var_inits)*
                        #(#bound_log_cum_inits)*
                        #(#obs_new_inits)*
                    }
                }

                /// A fresh world with random number generator `rng` that
                /// shares this world's constants and observations: array
                /// constants and observed arrays are shared, not copied.
                #[doc(hidden)]
                pub fn __ferric_fork<R2>(&self, rng: R2) -> World<R2> {
                    World {
                        rng,
                        __ferric_proposal: None,
                        __ferric_use_observations: false,
                        #(#shared_fork_inits)*
                        #(#var_inits)*
                        #(#bound_log_cum_inits)*
                    }
                }
            }

            #[allow(unused_parens)]
            impl<R: rand::Rng> World<R> {

                pub fn reset(&mut self) {
                    self.__ferric_proposal = None;
                    self.__ferric_use_observations = false;
                    #(#reset_stmts)*
                    #(#bound_log_cum_reset_stmts)*
                }

                /// Like `reset`, but evaluating a stochastic observed variable
                /// then reads its observed value instead of sampling it.
                ///
                /// Used by likelihood weighting.
                fn reset_for_weighted(&mut self) {
                    self.reset();
                    self.__ferric_use_observations = true;
                }

                /// Resets the world before user-proposal importance sampling.
                /// As in likelihood weighting, observed values are read
                /// instead of sampled.
                fn reset_for_importance(&mut self) {
                    self.reset();
                    self.__ferric_use_observations = true;
                }

                /// Draw one exact posterior sample via rejection sampling.
                ///
                /// Loops until a prior draw matches every observed value, then
                /// returns the queried variable values.  Only valid for
                /// discrete observations.
                pub fn sample(&mut self) -> Sample {
                    loop {
                        self.reset();
                        #(#rejection_checks)*
                        return Sample {
                            #(#query_sample_fields)*
                        };
                    }
                }

                #weighted_sample_method
                #importance_sample_method

                #(#proposed_value_methods)*
                #(#observed_value_methods)*

                #active_eval_method

                #(#eval_methods)*
            }
        }
    }
}

/// A `ferric::FieldInfo` expression for one field of `Model` or `Sample`.
fn field_info_tokens(
    name: &Ident,
    role: TokenStream,
    ty: &TokenStream,
    index_bounds: Vec<TokenStream>,
    range: Option<&Bound>,
) -> TokenStream {
    let name = name.to_string();
    let range = match range {
        Some(bound) => {
            let size = size_tokens(bound);
            quote! { Some(#size) }
        }
        None => quote! { None },
    };
    quote! {
        ferric::FieldInfo {
            name: #name,
            role: ferric::FieldRole::#role,
            ty: (&&ferric::DescribeProbe::<#ty>::new()).describe_type(),
            index_bounds: vec![#(#index_bounds),*],
            range: #range,
        },
    }
}

/// A `ferric::Size` expression for a literal or a constant's name.
fn size_tokens(bound: &Bound) -> TokenStream {
    match bound {
        Bound::Name(ident) => {
            let name = ident.to_string();
            quote! { ferric::Size::Constant(#name) }
        }
        Bound::Literal(lit) => {
            let value: u64 = lit.base10_parse().unwrap_or(0);
            quote! { ferric::Size::Literal(#value) }
        }
    }
}

/// `ferric::IndexBound` expressions for each index of `variable`.
fn index_bound_tokens(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> Vec<TokenStream> {
    variable
        .indices
        .iter()
        .map(|index| {
            let upper = &index.upper_ident;
            let name = upper.to_string();
            if consts.contains_key(&name) {
                return quote! { ferric::IndexBound::Exactly(ferric::Size::Constant(#name)) };
            }
            match variables.get(&name) {
                Some(bound) if bound.is_stochastic => {
                    if let Some(max_const) = &bound.max_const_ident {
                        let max_name = max_const.to_string();
                        quote! { ferric::IndexBound::AtMost(ferric::Size::Constant(#max_name)) }
                    } else if let Some(max) = max_literal(bound.max_expr.as_ref()) {
                        quote! { ferric::IndexBound::AtMost(ferric::Size::Literal(#max)) }
                    } else {
                        quote! { ferric::IndexBound::Variable(#name) }
                    }
                }
                _ => quote! { ferric::IndexBound::Variable(#name) },
            }
        })
        .collect()
}

/// The value of a `max` annotation that is an integer literal.
fn max_literal(max: Option<&syn::Expr>) -> Option<u64> {
    match max? {
        syn::Expr::Lit(syn::ExprLit {
            lit: syn::Lit::Int(lit),
            ..
        }) => lit.base10_parse().ok(),
        _ => None,
    }
}

fn value_type(base: &Type, dims: usize) -> TokenStream {
    let mut ty = quote! { #base };
    for _ in 0..dims {
        ty = quote! { Vec<#ty> };
    }
    ty
}

fn observed_type(base: &Type, dims: usize) -> TokenStream {
    if dims == 0 {
        quote! { #base }
    } else {
        let mut ty = quote! { Option<#base> };
        for _ in 0..dims {
            ty = quote! { Vec<#ty> };
        }
        ty
    }
}

fn proposal_type(base: &Type, dims: usize) -> TokenStream {
    if dims == 0 {
        quote! { Option<#base> }
    } else {
        observed_type(base, dims)
    }
}

fn cache_type(base: &Type, dims: usize) -> TokenStream {
    let mut ty = quote! { FeOption<#base> };
    for _ in 0..dims {
        ty = quote! { Vec<#ty> };
    }
    ty
}

/// The type of a world's handle on an array constant or observed array.
///
/// The array is shared by every world of a parallel run, but each world has
/// its own outer `Arc`.  A dependency clones the handle every time it reads
/// the array, and cloning an `Arc` bumps its count, so with one shared
/// count every read on every thread would bump the same cache line.
fn shared_array_type(ty: &TokenStream) -> TokenStream {
    quote! { std::sync::Arc<std::sync::Arc<#ty>> }
}

/// A new world's handle on the array `value`.
fn shared_array_new(value: TokenStream) -> TokenStream {
    quote! { std::sync::Arc::new(std::sync::Arc::new(#value)) }
}

/// A forked world's handle on the same array as this world's `field`.
fn shared_array_fork(field: &Ident) -> TokenStream {
    quote! { #field: std::sync::Arc::new(std::sync::Arc::clone(&self.#field)), }
}

fn const_field_ident(konst: &ConstantIR) -> Ident {
    format_ident!("const_{}", konst.const_ident)
}

/// The local variable through which a dependency reads an array constant.
fn array_handle_ident(konst: &ConstantIR) -> Ident {
    format_ident!("__ferric_array_{}", konst.const_ident)
}

/// Statements that bind a shared handle to each array constant `tokens`
/// read.  Reading through a local rather than through `self` leaves `self`
/// free to evaluate random variables in the same expression, as in
/// `xs[class]`.  Only the handle is cloned, never the array.
fn array_handles(
    tokens: &TokenStream,
    consts: &HashMap<String, ConstantIR>,
    scoped_idents: &[Ident],
) -> TokenStream {
    fn collect<'a>(
        tokens: &TokenStream,
        consts: &'a HashMap<String, ConstantIR>,
        scoped_idents: &[Ident],
        out: &mut Vec<&'a ConstantIR>,
    ) {
        for tt in tokens.clone() {
            match &tt {
                TokenTree::Ident(ident) if !scoped_idents.contains(ident) => {
                    if let Some(konst) = consts.get(&ident.to_string())
                        && !konst.dims.is_empty()
                        && !out.iter().any(|seen| seen.const_ident == konst.const_ident)
                    {
                        out.push(konst);
                    }
                }
                TokenTree::Group(group) => collect(&group.stream(), consts, scoped_idents, out),
                _ => {}
            }
        }
    }
    let mut arrays = Vec::new();
    collect(tokens, consts, scoped_idents, &mut arrays);
    let bindings = arrays.into_iter().map(|konst| {
        let handle = array_handle_ident(konst);
        let field = const_field_ident(konst);
        quote! { let #handle = std::sync::Arc::clone(&self.#field); }
    });
    quote! { #(#bindings)* }
}

/// Check, when a world is built, that every value given for a constant or an
/// observed variable is in its declared range.  `optional` says whether the
/// values are `Option`s.
fn given_values_check(ident: &Ident, dims: usize, optional: bool, range: &Bound) -> TokenStream {
    let levels: Vec<Ident> = (0..dims)
        .map(|level| format_ident!("__ferric_index_{}", level))
        .collect();
    let range_text = quote! { #range }.to_string();
    let message = format!(
        "`{}`{} is {{}}, which is outside its declared range `0..{}` (0..{{}} here)",
        ident,
        "[{}]".repeat(dims),
        range_text
    );
    let pattern = if optional {
        quote! { Some(__ferric_value) }
    } else {
        quote! { __ferric_value }
    };
    let mut check = quote! {
        if *__ferric_value >= (#range) as u64 {
            panic!(#message, #(#levels,)* __ferric_value, (#range) as u64);
        }
    };
    if optional {
        check = quote! { if let #pattern = __ferric_values { #check } };
    } else {
        check = quote! { let #pattern = __ferric_values; #check };
    }
    for level in levels.iter().rev() {
        check = quote! {
            for (#level, __ferric_values) in __ferric_values.iter().enumerate() {
                #check
            }
        };
    }
    quote! {
        {
            let __ferric_values = &#ident;
            #check
        }
    }
}

/// Wrap `value`, the new value of a variable declared with a range type, in
/// a check that it is in range.  `upper` is the value of the range's bound.
fn checked_value(variable: &VariableIR, value: TokenStream, upper: TokenStream) -> TokenStream {
    let (name, range) = range_labels(variable);
    quote! { ferric::check_range(#value, (#upper) as u64, #name, #range) }
}

/// The variable's name and the bound of its range, for messages.
fn range_labels(variable: &VariableIR) -> (String, String) {
    let range = &variable.range;
    (
        variable.var_ident.to_string(),
        quote! { #range }.to_string(),
    )
}

/// Check, when a world is built, that an array constant has exactly its
/// declared number of entries at `level` and below.  `target` is the array
/// (or, below the top level, one of its rows).
fn const_size_check(konst: &ConstantIR, level: usize, target: TokenStream) -> TokenStream {
    let dim = &konst.dims[level];
    let name = konst.const_ident.to_string();
    let size = quote! { #dim }.to_string();
    let rows: Vec<Ident> = (0..level)
        .map(|l| format_ident!("__ferric_row_{}", l))
        .collect();
    let message = format!(
        "array constant `{}`{} must have exactly {{}} entries (its declared size `{}`), but it has {{}}",
        name,
        "[{}]".repeat(level),
        size
    );
    let inner = if level + 1 < konst.dims.len() {
        let row = format_ident!("__ferric_row_{}", level);
        let cells = format_ident!("__ferric_cells_{}", level);
        let inner = const_size_check(konst, level + 1, quote! { #cells });
        quote! {
            for (#row, #cells) in #target.iter().enumerate() {
                #inner
            }
        }
    } else {
        quote! {}
    };
    quote! {
        {
            let __ferric_expected = (#dim) as usize;
            if #target.len() != __ferric_expected {
                panic!(#message, #(#rows,)* __ferric_expected, #target.len());
            }
        }
        #inner
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn index_ident(variable: &VariableIR, level: usize) -> Ident {
    variable.indices[level].index_ident.clone()
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn index_idents(variable: &VariableIR) -> Vec<Ident> {
    (0..variable.indices.len())
        .map(|level| index_ident(variable, level))
        .collect()
}

fn loop_ident(level: usize) -> Ident {
    format_ident!("__ferric_idx_{}", level)
}

fn obs_item_ident(level: usize) -> Ident {
    format_ident!("__ferric_obs_{}", level)
}

fn bound_log_cum_field_ident(variable: &VariableIR) -> Ident {
    format_ident!("bound_log_cum_{}", variable.var_ident)
}

#[cfg_attr(coverage_nightly, coverage(off))]
/// A method returning the value the current proposal gives one cell of a
/// proposed variable, or `None` when there is no proposal or it leaves that
/// cell unknown.  Evaluation calls it before sampling, so a proposed value is
/// used whenever the variable is first evaluated, whatever the order.
fn proposed_value_method(variable: &VariableIR) -> TokenStream {
    let method = proposed_value_ident(variable);
    let field = &variable.var_ident;
    let base = &variable.type_ident;
    let indices = index_idents(variable);
    let params: Vec<_> = indices.iter().map(|ident| quote! { #ident: u64 }).collect();
    let mut lookup = quote! { self.__ferric_proposal.as_ref().map(|proposal| &proposal.#field) };
    for idx in &indices {
        lookup = quote! { #lookup.and_then(|cells| cells.get(#idx as usize)) };
    }
    quote! {
        fn #method(&self, #(#params),*) -> Option<#base> {
            #lookup.and_then(|value| value.clone())
        }
    }
}

fn proposed_value_ident(variable: &VariableIR) -> Ident {
    format_ident!("__ferric_proposed_{}", variable.var_ident)
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn trace_proposal_field(variable: &VariableIR) -> TokenStream {
    let proposal_ident = &variable.var_ident;
    let label = variable.var_ident.to_string();
    quote! {
        ferric::__trace!(__ferric_out, "  {} = {:?}", #label, &proposal.#proposal_ident);
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn trace_sample_field(variable: &VariableIR) -> TokenStream {
    let eval_var = format_ident!("eval_{}", variable.var_ident);
    let label = variable.var_ident.to_string();
    quote! {
        ferric::__trace!(__ferric_out, "  {} = {:?}", #label, self.#eval_var());
    }
}

/// A method returning the observed value of one cell of a stochastic
/// observed variable while samples are weighted by their observations, or
/// `None` when rejection sampling is running or that cell is not observed.
/// Evaluation calls it before sampling, so the observed value is used
/// whenever the variable is first evaluated, whatever the order.
fn observed_value_method(variable: &VariableIR) -> TokenStream {
    let method = observed_value_ident(variable);
    let obs_field = format_ident!("obs_{}", variable.var_ident);
    let base = &variable.type_ident;
    let indices = index_idents(variable);
    let params: Vec<_> = indices.iter().map(|ident| quote! { #ident: u64 }).collect();
    let lookup = if indices.is_empty() {
        quote! { Some(self.#obs_field.clone()) }
    } else {
        let mut lookup = quote! { Some(&self.#obs_field) };
        for idx in &indices {
            lookup = quote! { #lookup.and_then(|cells| cells.get(#idx as usize)) };
        }
        quote! { #lookup.and_then(|value| value.clone()) }
    };
    quote! {
        fn #method(&self, #(#params),*) -> Option<#base> {
            if !self.__ferric_use_observations {
                return None;
            }
            #lookup
        }
    }
}

fn observed_value_ident(variable: &VariableIR) -> Ident {
    format_ident!("__ferric_observed_{}", variable.var_ident)
}

/// For an array whose index bounds can be undefined, an expression that is
/// `true` when every bound is defined in this world, so the array exists.
/// `None` for every other variable.
fn array_defined_expr(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
) -> Option<TokenStream> {
    if !variable.bound_nullable {
        return None;
    }
    let checks = variable.indices.iter().filter_map(|index| {
        let name = index.upper_ident.to_string();
        match variables.get(&name) {
            Some(bound) if bound.is_nullable => {
                let eval = format_ident!("eval_{}", index.upper_ident);
                Some(quote! { self.#eval().is_some() })
            }
            _ => None,
        }
    });
    Some(quote! { (true #(&& #checks)*) })
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn trace_scalar_observed_log_term(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    let eval_dist_var = format_ident!("evaldist_{}", &variable.var_ident);
    let obs_field = format_ident!("obs_{}", &variable.var_ident);
    let label = variable.var_ident.to_string();
    let bound_log_cum = if variable.max_expr.is_some() {
        let eval_bound = bound_log_cum_eval_ident(variable);
        quote! { let bound_log_cum = self.#eval_bound(); }
    } else {
        quote! {}
    };
    let log_prob_expr = weighted_log_prob_expr(
        quote! { dist },
        quote! { &self.#obs_field },
        variable,
        variables,
        consts,
        Some(quote! { bound_log_cum }),
    );
    let dist = bind_dist(
        variable,
        quote! { self.#eval_dist_var() },
        quote! {
            log_weight += f64::NEG_INFINITY;
            observed_log_prob += f64::NEG_INFINITY;
            ferric::__trace!(__ferric_out,
                "  likelihood {} observed {:?}: undefined in this world, log_prob = -inf",
                #label,
                &self.#obs_field
            );
            break '__ferric_term;
        },
    );
    scalar_term_block(
        variable,
        quote! {
            #dist
            #bound_log_cum
            let __ferric_term = #log_prob_expr;
            log_weight += __ferric_term;
            observed_log_prob += __ferric_term;
            ferric::__trace!(__ferric_out,
                "  likelihood {} observed {:?}: log_prob = {:.12}",
                #label,
                &self.#obs_field,
                __ferric_term
            );
        },
    )
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn trace_array_observed_log_term(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    let obs_field = format_ident!("obs_{}", variable.var_ident);
    let obs_local = format_ident!("__ferric_trace_obs_{}", variable.var_ident);
    let bound_log_cum_local = format_ident!("__ferric_trace_bound_log_cum_{}", variable.var_ident);
    let bound_log_cum_prelude = if variable.max_expr.is_some() {
        let eval_bound = bound_log_cum_eval_ident(variable);
        quote! { let #bound_log_cum_local = self.#eval_bound(); }
    } else {
        quote! {}
    };
    let bound_log_cum_ref = variable
        .max_expr
        .as_ref()
        .map(|_| quote! { #bound_log_cum_local });
    let body = trace_array_observed_log_loop(
        0,
        variable,
        variables,
        consts,
        quote! { &#obs_local },
        bound_log_cum_ref,
    );
    let term = quote! {
        {
            let #obs_local = self.#obs_field.clone();
            #bound_log_cum_prelude
            #body
        }
    };
    let label = variable.var_ident.to_string();
    match array_defined_expr(variable, variables) {
        Some(defined) => quote! {
            if #defined {
                #term
            } else {
                log_weight += f64::NEG_INFINITY;
                observed_log_prob += f64::NEG_INFINITY;
                ferric::__trace!(__ferric_out, "  likelihood {}: undefined in this world, log_prob = -inf", #label);
            }
        },
        None => term,
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn trace_array_observed_log_loop(
    level: usize,
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
    obs_ref: TokenStream,
    bound_log_cum_ref: Option<TokenStream>,
) -> TokenStream {
    if level == variable.indices.len() {
        let eval_dist = format_ident!("evaldist_{}", variable.var_ident);
        let idx_args = index_idents(variable);
        let label = variable.var_ident.to_string();
        let bound_log_cum = bound_log_cum_ref
            .map(|log_cum| indexed_access(log_cum, variable))
            .or_else(|| Some(quote! { 0.0 }));
        let log_prob_expr = weighted_log_prob_expr(
            quote! { dist },
            quote! { __ferric_observed_value },
            variable,
            variables,
            consts,
            bound_log_cum,
        );
        let dist = bind_dist(
            variable,
            quote! { self.#eval_dist(#(#idx_args),*) },
            quote! {
                log_weight += f64::NEG_INFINITY;
                observed_log_prob += f64::NEG_INFINITY;
                let __ferric_indices = vec![#(#idx_args.to_string()),*].join(", ");
                ferric::__trace!(__ferric_out,
                    "  likelihood {}[{}] observed {:?}: undefined in this world, log_prob = -inf",
                    #label,
                    __ferric_indices,
                    __ferric_observed_value
                );
                continue;
            },
        );
        return quote! {
            if let Some(__ferric_observed_value) = (#obs_ref).as_ref() {
                #dist
                let __ferric_term = #log_prob_expr;
                log_weight += __ferric_term;
                observed_log_prob += __ferric_term;
                let __ferric_indices = vec![#(#idx_args.to_string()),*].join(", ");
                ferric::__trace!(__ferric_out,
                    "  likelihood {}[{}] observed {:?}: log_prob = {:.12}",
                    #label,
                    __ferric_indices,
                    __ferric_observed_value,
                    __ferric_term
                );
            }
        };
    }

    let zero_idx = loop_ident(level);
    let idx = index_ident(variable, level);
    let item = obs_item_ident(level);
    let bound = bound_expr(&variable.indices[level].upper_ident, variables, consts);
    let label = variable.var_ident.to_string();
    let bound_name = variable.indices[level].upper_ident.to_string();
    let inner = trace_array_observed_log_loop(
        level + 1,
        variable,
        variables,
        consts,
        quote! { #item },
        bound_log_cum_ref,
    );
    quote! {
        for (#zero_idx, #item) in (#obs_ref).iter().enumerate() {
            let #idx = #zero_idx as u64;
            let _ = #idx;
            if #idx >= #bound {
                // Cells past the bound do not exist in this world.  Unknown
                // ones may be missing, but an observed one rejects the world.
                if !ferric::ObservesNothing::observes_nothing(#item) {
                    log_weight += f64::NEG_INFINITY;
                    observed_log_prob += f64::NEG_INFINITY;
                    ferric::__trace!(__ferric_out,
                        "  likelihood {} observes a cell past index bound `{}`: log_prob = -inf",
                        #label,
                        #bound_name
                    );
                }
                continue;
            }
            #inner
        }
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn trace_det_observation_check(variable: &VariableIR) -> TokenStream {
    let eval_var = format_ident!("eval_{}", variable.var_ident);
    let obs_field = format_ident!("obs_{}", variable.var_ident);
    let label = variable.var_ident.to_string();
    let matched = observation_matches(variable, observed_value(variable), quote! { sampled });
    quote! {
        {
            let sampled = self.#eval_var();
            let matched = #matched;
            ferric::__trace!(__ferric_out,
                "  deterministic {} observed {:?}, evaluated {:?}: matched = {}",
                #label,
                &self.#obs_field,
                &sampled,
                matched
            );
            if !matched {
                log_weight = f64::NEG_INFINITY;
            }
        }
    }
}

/// The observed value of `variable` in a world: indexed observations are held
/// behind two `Arc`s (see `shared_array_type`), which `ferric::MaskedEq` and
/// its kin do not see through.
fn observed_value(variable: &VariableIR) -> TokenStream {
    let obs_field = format_ident!("obs_{}", variable.var_ident);
    if variable.indices.is_empty() {
        quote! { self.#obs_field }
    } else {
        quote! { (**self.#obs_field) }
    }
}

// A `bool` expression: does the evaluated value match the observation?  An
// indexed observation's `None` cells are unknown and match anything.  An
// undefined value matches no observation, since undefined values can never be
// observed.
fn observation_matches(
    variable: &VariableIR,
    observed: TokenStream,
    sampled: TokenStream,
) -> TokenStream {
    if variable.bound_nullable {
        // The whole array can be undefined, and then it matches nothing.
        let inner = match variable.is_nullable {
            false => quote! { ferric::MaskedEq::masked_eq(&#observed, __ferric_array) },
            true => {
                quote! { ferric::MaskedEqNullable::masked_eq_nullable(&#observed, __ferric_array) }
            }
        };
        return quote! {
            match &#sampled {
                Some(__ferric_array) => #inner,
                None => false,
            }
        };
    }
    match (variable.indices.is_empty(), variable.is_nullable) {
        (true, false) => quote! { #observed == #sampled },
        (true, true) => quote! { #sampled.as_ref() == Some(&#observed) },
        (false, false) => quote! { ferric::MaskedEq::masked_eq(&#observed, &#sampled) },
        (false, true) => {
            quote! { ferric::MaskedEqNullable::masked_eq_nullable(&#observed, &#sampled) }
        }
    }
}

// Checks, at one proposed cell, that every index is below its bound in this
// world, so a proposal cannot give a value to a cell that does not exist.
// Index names are in scope where these checks are generated.
#[cfg_attr(coverage_nightly, coverage(off))]
fn proposal_cell_bound_checks(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    let label = cell_label(variable);
    let array_check = array_defined_expr(variable, variables).map(|defined| {
        let undefined = proposal_undefined_panic(variable);
        quote! {
            if !#defined {
                #undefined
            }
        }
    });
    let checks = variable.indices.iter().enumerate().map(|(lvl, index)| {
        let idx = index_ident(variable, lvl);
        let index_name = idx.to_string();
        let bound_name = index.upper_ident.to_string();
        let bound = bound_expr(&index.upper_ident, variables, consts);
        quote! {
            {
                let __ferric_bound = #bound;
                if #idx >= (__ferric_bound as u64) {
                    panic!(
                        "Ferric proposal gives `{}` a value, but that cell does not exist in this world: index `{}` must be below `{}` = {}. Leave cells past the bound out of the proposal.",
                        #label,
                        #index_name,
                        #bound_name,
                        __ferric_bound
                    );
                }
            }
        }
    });
    quote! { #array_check #(#checks)* }
}

// A proposer may only give values to variables that exist in the world it
// builds.  Index names are in scope where this panic is generated.
#[cfg_attr(coverage_nightly, coverage(off))]
fn proposal_undefined_panic(variable: &VariableIR) -> TokenStream {
    let label = cell_label(variable);
    quote! {
        panic!(
            "Ferric proposal gives `{}` a value, but it is undefined in this world (its dependency gave None). Leave it as None in the proposal wherever it can be undefined.",
            #label
        )
    }
}

// An expression for the `String` naming a variable's cell, such as
// `true_blue[2]`.  Index names must be in scope.
#[cfg_attr(coverage_nightly, coverage(off))]
fn cell_label(variable: &VariableIR) -> TokenStream {
    let name = variable.var_ident.to_string();
    let idx = index_idents(variable);
    if idx.is_empty() {
        quote! { #name.to_string() }
    } else {
        quote! { format!("{}[{}]", #name, vec![#(#idx.to_string()),*].join(", ")) }
    }
}

// Wrap one scalar likelihood term in a block.  For a variable that can be
// undefined the block is labelled so the term can stop early.
fn scalar_term_block(variable: &VariableIR, body: TokenStream) -> TokenStream {
    if variable.is_nullable {
        quote! { '__ferric_term: { #body } }
    } else {
        quote! { { #body } }
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn proposal_prior_log_term(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    let proposal_ident = &variable.var_ident;
    if variable.indices.is_empty() {
        let eval_dist = format_ident!("evaldist_{}", variable.var_ident);
        let dist = bind_dist(
            variable,
            quote! { self.#eval_dist() },
            proposal_undefined_panic(variable),
        );
        let bound_log_cum = if variable.max_expr.is_some() {
            let eval_bound = bound_log_cum_eval_ident(variable);
            quote! { let bound_log_cum = self.#eval_bound(); }
        } else {
            quote! {}
        };
        let bound_ref = variable.max_expr.as_ref().map(|_| quote! { bound_log_cum });
        let log_prob_expr = weighted_log_prob_expr_with_scoped(
            quote! { dist },
            quote! { __ferric_proposed_value },
            variable,
            variables,
            consts,
            &[],
            bound_ref,
        );
        return quote! {
            if let Some(__ferric_proposed_value) = proposal.#proposal_ident.as_ref() {
                #dist
                #bound_log_cum
                log_weight += #log_prob_expr;
            }
        };
    }

    let bound_log_cum_local = format_ident!("__ferric_bound_log_cum_{}", variable.var_ident);
    let bound_log_cum_prelude = if variable.max_expr.is_some() {
        let eval_bound = bound_log_cum_eval_ident(variable);
        quote! { let #bound_log_cum_local = self.#eval_bound(); }
    } else {
        quote! {}
    };
    let bound_log_cum_ref = variable
        .max_expr
        .as_ref()
        .map(|_| quote! { #bound_log_cum_local });
    let body = proposal_prior_log_loop(
        0,
        variable,
        variables,
        consts,
        quote! { &proposal.#proposal_ident },
        bound_log_cum_ref,
    );
    quote! {
        {
            #bound_log_cum_prelude
            #body
        }
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn proposal_prior_log_loop(
    level: usize,
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
    proposal_ref: TokenStream,
    bound_log_cum_ref: Option<TokenStream>,
) -> TokenStream {
    if level == variable.indices.len() {
        let eval_dist = format_ident!("evaldist_{}", variable.var_ident);
        let idx_args = index_idents(variable);
        let bound_checks = proposal_cell_bound_checks(variable, variables, consts);
        let dist = bind_dist(
            variable,
            quote! { self.#eval_dist(#(#idx_args),*) },
            proposal_undefined_panic(variable),
        );
        let bound_log_cum = bound_log_cum_ref
            .map(|log_cum| indexed_access(log_cum, variable))
            .or_else(|| Some(quote! { 0.0 }));
        let log_prob_expr = weighted_log_prob_expr_with_scoped(
            quote! { dist },
            quote! { __ferric_proposed_value },
            variable,
            variables,
            consts,
            &idx_args,
            bound_log_cum,
        );
        return quote! {
            if let Some(__ferric_proposed_value) = (#proposal_ref).as_ref() {
                #bound_checks
                #dist
                log_weight += #log_prob_expr;
            }
        };
    }

    let zero_idx = loop_ident(level);
    let idx = index_ident(variable, level);
    let item = format_ident!("__ferric_proposal_log_item_{}", level);
    let inner = proposal_prior_log_loop(
        level + 1,
        variable,
        variables,
        consts,
        quote! { #item },
        bound_log_cum_ref,
    );
    quote! {
        for (#zero_idx, #item) in (#proposal_ref).iter().enumerate() {
            let #idx = #zero_idx as u64;
            let _ = #idx;
            #inner
        }
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn trace_proposal_prior_log_term(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    let proposal_ident = &variable.var_ident;
    if variable.indices.is_empty() {
        let eval_dist = format_ident!("evaldist_{}", variable.var_ident);
        let dist = bind_dist(
            variable,
            quote! { self.#eval_dist() },
            proposal_undefined_panic(variable),
        );
        let label = variable.var_ident.to_string();
        let bound_log_cum = if variable.max_expr.is_some() {
            let eval_bound = bound_log_cum_eval_ident(variable);
            quote! { let bound_log_cum = self.#eval_bound(); }
        } else {
            quote! {}
        };
        let bound_ref = variable.max_expr.as_ref().map(|_| quote! { bound_log_cum });
        let log_prob_expr = weighted_log_prob_expr_with_scoped(
            quote! { dist },
            quote! { __ferric_proposed_value },
            variable,
            variables,
            consts,
            &[],
            bound_ref,
        );
        return quote! {
            if let Some(__ferric_proposed_value) = proposal.#proposal_ident.as_ref() {
                #dist
                #bound_log_cum
                let __ferric_term = #log_prob_expr;
                log_weight += __ferric_term;
                model_prior_log_prob += __ferric_term;
                ferric::__trace!(__ferric_out,
                    "  prior {} value {:?}: log_prob = {:.12}",
                    #label,
                    __ferric_proposed_value,
                    __ferric_term
                );
            }
        };
    }

    let bound_log_cum_local = format_ident!("__ferric_trace_bound_log_cum_{}", variable.var_ident);
    let bound_log_cum_prelude = if variable.max_expr.is_some() {
        let eval_bound = bound_log_cum_eval_ident(variable);
        quote! { let #bound_log_cum_local = self.#eval_bound(); }
    } else {
        quote! {}
    };
    let bound_log_cum_ref = variable
        .max_expr
        .as_ref()
        .map(|_| quote! { #bound_log_cum_local });
    let body = trace_proposal_prior_log_loop(
        0,
        variable,
        variables,
        consts,
        quote! { &proposal.#proposal_ident },
        bound_log_cum_ref,
    );
    quote! {
        {
            #bound_log_cum_prelude
            #body
        }
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn trace_proposal_prior_log_loop(
    level: usize,
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
    proposal_ref: TokenStream,
    bound_log_cum_ref: Option<TokenStream>,
) -> TokenStream {
    if level == variable.indices.len() {
        let eval_dist = format_ident!("evaldist_{}", variable.var_ident);
        let idx_args = index_idents(variable);
        let bound_checks = proposal_cell_bound_checks(variable, variables, consts);
        let dist = bind_dist(
            variable,
            quote! { self.#eval_dist(#(#idx_args),*) },
            proposal_undefined_panic(variable),
        );
        let label = variable.var_ident.to_string();
        let bound_log_cum = bound_log_cum_ref
            .map(|log_cum| indexed_access(log_cum, variable))
            .or_else(|| Some(quote! { 0.0 }));
        let log_prob_expr = weighted_log_prob_expr_with_scoped(
            quote! { dist },
            quote! { __ferric_proposed_value },
            variable,
            variables,
            consts,
            &idx_args,
            bound_log_cum,
        );
        return quote! {
            if let Some(__ferric_proposed_value) = (#proposal_ref).as_ref() {
                #bound_checks
                #dist
                let __ferric_term = #log_prob_expr;
                log_weight += __ferric_term;
                model_prior_log_prob += __ferric_term;
                let __ferric_indices = vec![#(#idx_args.to_string()),*].join(", ");
                ferric::__trace!(__ferric_out,
                    "  prior {}[{}] value {:?}: log_prob = {:.12}",
                    #label,
                    __ferric_indices,
                    __ferric_proposed_value,
                    __ferric_term
                );
            }
        };
    }

    let zero_idx = loop_ident(level);
    let idx = index_ident(variable, level);
    let item = format_ident!("__ferric_trace_proposal_log_item_{}", level);
    let inner = trace_proposal_prior_log_loop(
        level + 1,
        variable,
        variables,
        consts,
        quote! { #item },
        bound_log_cum_ref,
    );
    quote! {
        for (#zero_idx, #item) in (#proposal_ref).iter().enumerate() {
            let #idx = #zero_idx as u64;
            let _ = #idx;
            #inner
        }
    }
}

fn bound_log_cum_eval_ident(variable: &VariableIR) -> Ident {
    format_ident!("eval_bound_log_cum_{}", variable.var_ident)
}

fn eval_at_ident(variable: &VariableIR) -> Ident {
    format_ident!("eval_at_{}", variable.var_ident)
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn bound_expr(
    upper: &Ident,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    let name = upper.to_string();
    if let Some(konst) = consts.get(&name) {
        let field = const_field_ident(konst);
        quote! { self.#field }
    } else if let Some(bound) = variables.get(&name) {
        let eval = format_ident!("eval_{}", upper);
        if bound.is_nullable {
            // Only used where the array was checked to exist.
            quote! { self.#eval().expect("index bound is defined where its array exists") }
        } else {
            quote! { self.#eval() }
        }
    } else {
        quote! { #upper }
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn bound_log_cum_method_for(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    if !variable.is_stochastic || variable.max_expr.is_none() {
        return quote! {};
    }

    let eval_ident = bound_log_cum_eval_ident(variable);
    let field_ident = bound_log_cum_field_ident(variable);
    let value_ty = value_type(&parse_quote!(f64), variable.indices.len());
    let eval_dist_ident = format_ident!("evaldist_{}", variable.var_ident);
    let max_expr = variable
        .max_expr
        .as_ref()
        .expect("checked max expression exists");
    let scoped_indices = index_idents(variable);
    let max_expr = replace(quote! { #max_expr }, variables, consts, &scoped_indices);

    if variable.indices.is_empty() {
        let scalar_dist = bind_dist(
            variable,
            quote! { self.#eval_dist_ident() },
            quote! { return 0.0 },
        );
        quote! {
            pub fn #eval_ident(&mut self) -> #value_ty {
                if self.#field_ident.is_unknown() {
                    #scalar_dist
                    let max_value = #max_expr;
                    let log_cum_prob = dist.log_cum_prob(&max_value);
                    self.#field_ident = FeOption::Known(log_cum_prob);
                }
                self.#field_ident.unwrap_clone()
            }
        }
    } else {
        let idx_args = index_idents(variable);
        // An undefined cell is never scored, so any finite placeholder works.
        let cell_dist = bind_dist(
            variable,
            quote! { self.#eval_dist_ident(#(#idx_args),*) },
            quote! { return 0.0 },
        );
        let body = quote! {
            #cell_dist
            let max_value = #max_expr;
            dist.log_cum_prob(&max_value)
        };
        let normalizer_array = nested_array_expr(0, variable, variables, consts, body);
        // An array that does not exist has no cells to normalize.
        let array_guard = match array_defined_expr(variable, variables) {
            Some(defined) => quote! {
                if !#defined {
                    return Vec::new();
                }
            },
            None => quote! {},
        };
        quote! {
            pub fn #eval_ident(&mut self) -> #value_ty {
                #array_guard
                if self.#field_ident.is_unknown() {
                    let log_cum_probs = #normalizer_array;
                    self.#field_ident = FeOption::Known(log_cum_probs);
                }
                self.#field_ident.unwrap_clone()
            }
        }
    }
}

// `let dist = <call>;`, where `call` is an `evaldist_*` call.  For a variable
// that can be undefined the call returns an `Option`, and `on_undefined`
// (which must diverge) runs when it is `None`.
fn bind_dist(variable: &VariableIR, call: TokenStream, on_undefined: TokenStream) -> TokenStream {
    if variable.is_nullable {
        quote! {
            let dist = match #call {
                Some(dist) => dist,
                None => { #on_undefined }
            };
        }
    } else {
        quote! { let dist = #call; }
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn eval_methods_for(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    let eval_ident = format_ident!("eval_{}", variable.var_ident);
    let var_ident = format_ident!("var_{}", variable.var_ident);
    let value_ty = eval_value_type(variable);
    let cell_ty = eval_at_type(variable);
    let base_ty = &variable.type_ident;
    let dep = &variable.dependency;
    let scoped_indices = index_idents(variable);
    let handles = array_handles(dep, consts, &scoped_indices);
    let dep_expr = replace(quote! { #dep }, variables, consts, &scoped_indices);
    let index_params: Vec<_> = scoped_indices
        .iter()
        .map(|ident| quote! { #ident: u64 })
        .collect();
    // The distribution or value of a variable declared with a range type is
    // checked against the range.
    let range_upper = variable
        .range
        .as_ref()
        .map(|range| replace(quote! { #range }, variables, consts, &[]));
    let dist_expr = match &range_upper {
        Some(upper) => {
            let (name, range) = range_labels(variable);
            quote! { ferric::InRange::new(dist.unwrap(), (#upper) as u64, #name, #range) }
        }
        None => quote! { dist.unwrap() },
    };
    let dep_expr = match &range_upper {
        Some(upper) if !variable.is_stochastic => {
            checked_value(variable, quote! { #dep_expr }, upper.clone())
        }
        _ => dep_expr,
    };

    // A helper method holds the dependency so that, for a variable that can
    // be undefined, an early `return None` (from a `None` the dependency ends
    // with, which analysis rewrote, or from reading
    // another undefined variable with `?`) leaves the helper rather than the
    // caller that is updating the cache.
    let helper_method = if variable.is_stochastic {
        let eval_dist_ident = eval_dist_ident(variable);
        if variable.is_nullable {
            quote! {
                pub fn #eval_dist_ident(&mut self, #(#index_params),*) -> Option<Box<dyn ferric::distributions::Distribution<R, Domain=#base_ty>>> {
                    #(let _ = #scoped_indices;)*
                    #handles
                    let dist = #dep_expr;
                    Some(Box::new(#dist_expr))
                }
            }
        } else {
            quote! {
                pub fn #eval_dist_ident(&mut self, #(#index_params),*) -> Box<dyn ferric::distributions::Distribution<R, Domain=#base_ty>> {
                    #(let _ = #scoped_indices;)*
                    #handles
                    let dist = #dep_expr;
                    Box::new(#dist_expr)
                }
            }
        }
    } else if variable.is_nullable {
        let compute_ident = format_ident!("compute_{}", variable.var_ident);
        quote! {
            fn #compute_ident(&mut self, #(#index_params),*) -> Option<#base_ty> {
                #(let _ = #scoped_indices;)*
                #handles
                let __ferric_value = #dep_expr;
                Some(__ferric_value)
            }
        }
    } else {
        quote! {}
    };

    // The expression that computes a fresh value: `Option<T>` when the
    // variable can be undefined, otherwise `T`.
    let compute_expr = if variable.is_stochastic {
        let eval_dist_ident = eval_dist_ident(variable);
        let sample_expr = if let Some(max_expr) = &variable.max_expr {
            let max_expr = replace(quote! { #max_expr }, variables, consts, &scoped_indices);
            quote! {
                let max_value = #max_expr;
                loop {
                    let sampled = dist.sample(&mut self.rng);
                    if sampled <= max_value {
                        break sampled;
                    }
                }
            }
        } else {
            quote! { dist.sample(&mut self.rng) }
        };
        // A stochastic variable takes a pinned value when it has one, and is
        // sampled otherwise: a latent variable's proposed value during
        // importance sampling, or an observed variable's observed value while
        // samples are weighted.  A variable that can be undefined still runs
        // its dependency first, since a pinned value never makes it defined.
        let pinned_ident = if variable.is_observed {
            observed_value_ident(variable)
        } else {
            proposed_value_ident(variable)
        };
        // Observed values were checked when the world was built.
        let pinned_value = match &variable.range {
            Some(range) if !variable.is_observed => {
                let upper = match range {
                    Bound::Name(upper) => bound_expr(upper, variables, consts),
                    Bound::Literal(upper) => quote! { #upper },
                };
                checked_value(variable, quote! { value }, upper)
            }
            _ => quote! { value },
        };
        if variable.is_nullable {
            quote! {
                {
                    let __ferric_pinned = self.#pinned_ident(#(#scoped_indices),*);
                    match self.#eval_dist_ident(#(#scoped_indices),*) {
                        Some(dist) => Some(match __ferric_pinned {
                            Some(value) => #pinned_value,
                            None => { #sample_expr }
                        }),
                        None => None,
                    }
                }
            }
        } else {
            quote! {
                match self.#pinned_ident(#(#scoped_indices),*) {
                    Some(value) => #pinned_value,
                    None => {
                        let dist = self.#eval_dist_ident(#(#scoped_indices),*);
                        #sample_expr
                    }
                }
            }
        }
    } else if variable.is_nullable {
        let compute_ident = format_ident!("compute_{}", variable.var_ident);
        quote! { self.#compute_ident(#(#scoped_indices),*) }
    } else if handles.is_empty() {
        quote! { #dep_expr }
    } else {
        quote! {
            {
                #handles
                let __ferric_value = #dep_expr;
                __ferric_value
            }
        }
    };

    let active_label = active_label_for(variable);
    let (known_ret, undefined_arm, store) = if variable.is_nullable {
        (
            quote! { Some(value.clone()) },
            quote! { FeOption::Null => return None, },
            quote! {
                match &computed {
                    Some(value) => FeOption::Known(value.clone()),
                    None => FeOption::Null,
                }
            },
        )
    } else {
        (
            quote! { value.clone() },
            quote! { FeOption::Null => unreachable!("only variables that can be undefined are cached as undefined"), },
            quote! { FeOption::Known(computed.clone()) },
        )
    };
    let loop_panic = quote! {
        panic!(
            "Ferric dependency loop while evaluating `{}`. Active evaluations: {:?}",
            #active_label,
            self.__ferric_active_evaluations()
        )
    };

    if variable.indices.is_empty() {
        return quote! {
            pub fn #eval_ident(&mut self) -> #value_ty {
                match &self.#var_ident {
                    FeOption::Known(value) => return #known_ret,
                    #undefined_arm
                    FeOption::Evaluating => #loop_panic,
                    FeOption::Unknown => {}
                }
                self.#var_ident = FeOption::Evaluating;
                let computed = #compute_expr;
                self.#var_ident = #store;
                computed
            }

            #helper_method
        };
    }

    let eval_at_ident = eval_at_ident(variable);
    let cache_initializer = cache_initializer_for_variable(variable, variables, consts);
    let access = indexed_access(quote! { cache }, variable);
    // When an index bound can be undefined, so can the whole array: both
    // methods return `None` first, and `eval_at` returns an `Option` even if
    // the cells are always defined when the array is.
    let (array_guard, wrap_array, cell_read, at_known_ret, at_return) = match array_defined_expr(
        variable, variables,
    ) {
        Some(defined) => (
            quote! {
                if !#defined {
                    return None;
                }
            },
            true,
            if variable.is_nullable {
                quote! { self.#eval_at_ident(#(#scoped_indices),*) }
            } else {
                quote! { self.#eval_at_ident(#(#scoped_indices),*).expect("the array exists, so its cells are defined") }
            },
            quote! { Some(value.clone()) },
            if variable.is_nullable {
                quote! { computed }
            } else {
                quote! { Some(computed) }
            },
        ),
        None => (
            quote! {},
            false,
            quote! { self.#eval_at_ident(#(#scoped_indices),*) },
            known_ret.clone(),
            quote! { computed },
        ),
    };
    let sample_array = nested_array_expr(0, variable, variables, consts, cell_read);
    let sample_array = if wrap_array {
        quote! { Some(#sample_array) }
    } else {
        sample_array
    };
    quote! {
        pub fn #eval_ident(&mut self) -> #value_ty {
            #array_guard
            if self.#var_ident.is_unknown() {
                let cache = #cache_initializer;
                self.#var_ident = FeOption::Known(cache);
            }
            #sample_array
        }

        pub fn #eval_at_ident(&mut self, #(#index_params),*) -> #cell_ty {
            #array_guard
            if self.#var_ident.is_unknown() {
                let cache = #cache_initializer;
                self.#var_ident = FeOption::Known(cache);
            }
            {
                let cache = match &self.#var_ident {
                    FeOption::Known(cache) => cache,
                    _ => unreachable!("indexed cache was initialized above"),
                };
                match &#access {
                    FeOption::Known(value) => return #at_known_ret,
                    #undefined_arm
                    FeOption::Evaluating => #loop_panic,
                    FeOption::Unknown => {}
                }
            }
            {
                let cache = match &mut self.#var_ident {
                    FeOption::Known(cache) => cache,
                    _ => unreachable!("indexed cache was initialized above"),
                };
                #access = FeOption::Evaluating;
            }

            let computed = #compute_expr;

            {
                let cache = match &mut self.#var_ident {
                    FeOption::Known(cache) => cache,
                    _ => unreachable!("indexed cache was initialized above"),
                };
                #access = #store;
            }
            #at_return
        }

        #helper_method
    }
}

fn eval_dist_ident(variable: &VariableIR) -> Ident {
    format_ident!("evaldist_{}", variable.var_ident)
}

/// The type of one cell's value inside an array, or of a scalar: `T`, or
/// `Option<T>` when the cells can be undefined.
fn eval_cell_type(variable: &VariableIR) -> TokenStream {
    let base = &variable.type_ident;
    if variable.is_nullable {
        quote! { Option<#base> }
    } else {
        quote! { #base }
    }
}

/// The type `eval_at_x` returns: `Option<T>` when the cell or its whole
/// array can be undefined.
fn eval_at_type(variable: &VariableIR) -> TokenStream {
    let base = &variable.type_ident;
    if variable.is_nullable || variable.bound_nullable {
        quote! { Option<#base> }
    } else {
        quote! { #base }
    }
}

/// The type `eval_x` returns and queries expose: the cell type nested in one
/// `Vec` per index, inside an `Option` when the whole array can be undefined.
fn eval_value_type(variable: &VariableIR) -> TokenStream {
    let mut ty = eval_cell_type(variable);
    for _ in 0..variable.indices.len() {
        ty = quote! { Vec<#ty> };
    }
    if variable.bound_nullable {
        ty = quote! { Option<#ty> };
    }
    ty
}
fn nested_array_expr(
    level: usize,
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
    body: TokenStream,
) -> TokenStream {
    if level == variable.indices.len() {
        return quote! { { #body } };
    }
    let loop_idx = loop_ident(level);
    let idx = index_ident(variable, level);
    let bound = bound_expr(&variable.indices[level].upper_ident, variables, consts);
    let inner = nested_array_expr(level + 1, variable, variables, consts, body);
    quote! {
        (0..(#bound as usize))
            .map(|#loop_idx| {
                let #idx = #loop_idx as u64;
                let _ = #idx;
                #inner
            })
            .collect::<Vec<_>>()
    }
}

fn cache_initializer_for_variable(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    nested_cache_expr(0, variable, variables, consts)
}

fn nested_cache_expr(
    level: usize,
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    if level == variable.indices.len() {
        return quote! { FeOption::Unknown };
    }
    let bound = bound_expr(&variable.indices[level].upper_ident, variables, consts);
    let inner = nested_cache_expr(level + 1, variable, variables, consts);
    quote! {
        (0..(#bound as usize))
            .map(|_| #inner)
            .collect::<Vec<_>>()
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn array_weighted_log_term(
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
) -> TokenStream {
    let obs_field = format_ident!("obs_{}", variable.var_ident);
    let obs_local = format_ident!("__ferric_obs_{}", variable.var_ident);
    let bound_log_cum_local = format_ident!("__ferric_bound_log_cum_{}", variable.var_ident);
    let bound_log_cum_prelude = if variable.max_expr.is_some() {
        let eval_bound = bound_log_cum_eval_ident(variable);
        quote! { let #bound_log_cum_local = self.#eval_bound(); }
    } else {
        quote! {}
    };
    let bound_log_cum_ref = variable
        .max_expr
        .as_ref()
        .map(|_| quote! { #bound_log_cum_local });
    let start_ref = quote! { &#obs_local };
    let body =
        array_weighted_log_loop(0, variable, variables, consts, start_ref, bound_log_cum_ref);
    let term = quote! {
        {
            let #obs_local = self.#obs_field.clone();
            #bound_log_cum_prelude
            #body
        }
    };
    // An observed array that does not exist in this world rejects it, even
    // when none of its cells are observed.
    match array_defined_expr(variable, variables) {
        Some(defined) => quote! {
            if #defined {
                #term
            } else {
                log_weight += f64::NEG_INFINITY;
            }
        },
        None => term,
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn array_weighted_log_loop(
    level: usize,
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
    obs_ref: TokenStream,
    bound_log_cum_ref: Option<TokenStream>,
) -> TokenStream {
    if level == variable.indices.len() {
        let eval_dist = format_ident!("evaldist_{}", variable.var_ident);
        let idx_args = index_idents(variable);
        let bound_log_cum = bound_log_cum_ref
            .map(|log_cum| indexed_access(log_cum, variable))
            .or_else(|| Some(quote! { 0.0 }));
        let log_prob_expr = weighted_log_prob_expr(
            quote! { dist },
            quote! { __ferric_observed_value },
            variable,
            variables,
            consts,
            bound_log_cum,
        );
        let dist = bind_dist(
            variable,
            quote! { self.#eval_dist(#(#idx_args),*) },
            quote! {
                log_weight += f64::NEG_INFINITY;
                continue;
            },
        );
        return quote! {
            if let Some(__ferric_observed_value) = (#obs_ref).as_ref() {
                #dist
                log_weight += #log_prob_expr;
            }
        };
    }

    let zero_idx = loop_ident(level);
    let idx = index_ident(variable, level);
    let item = obs_item_ident(level);
    let bound = bound_expr(&variable.indices[level].upper_ident, variables, consts);
    let inner = array_weighted_log_loop(
        level + 1,
        variable,
        variables,
        consts,
        quote! { #item },
        bound_log_cum_ref,
    );
    quote! {
        for (#zero_idx, #item) in (#obs_ref).iter().enumerate() {
            let #idx = #zero_idx as u64;
            let _ = #idx;
            if #idx >= #bound {
                // Cells past the bound do not exist in this world.  Unknown
                // ones may be missing, but an observed one rejects the world.
                if !ferric::ObservesNothing::observes_nothing(#item) {
                    log_weight += f64::NEG_INFINITY;
                }
                continue;
            }
            #inner
        }
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn indexed_access(base: TokenStream, variable: &VariableIR) -> TokenStream {
    let mut expr = base;
    for idx in index_idents(variable) {
        expr = quote! { #expr[#idx as usize] };
    }
    expr
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn active_label_for(variable: &VariableIR) -> String {
    if variable.indices.is_empty() {
        variable.var_ident.to_string()
    } else {
        let indices = index_idents(variable)
            .into_iter()
            .map(|idx| idx.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        format!("{}[{}]", variable.var_ident, indices)
    }
}

fn variables_in_declaration_order(variables: &HashMap<String, VariableIR>) -> Vec<&VariableIR> {
    let mut ordered: Vec<&VariableIR> = variables.values().collect();
    ordered.sort_by_key(|variable| variable.order);
    ordered
}

fn active_eval_method_for(variables: &HashMap<String, VariableIR>) -> TokenStream {
    let mut checks = Vec::<TokenStream>::new();
    for variable in variables_in_declaration_order(variables) {
        let var_ident = format_ident!("var_{}", variable.var_ident);
        let label = variable.var_ident.to_string();
        if variable.indices.is_empty() {
            checks.push(quote! {
                if self.#var_ident.is_evaluating() {
                    active.push(#label.to_string());
                }
            });
        } else {
            let collect = active_eval_collect_expr(0, variable, quote! { cache }, Vec::new());
            checks.push(quote! {
                if let FeOption::Known(cache) = &self.#var_ident {
                    let __ferric_active_label = #label;
                    #collect
                }
            });
        }
    }
    quote! {
        fn __ferric_active_evaluations(&self) -> Vec<String> {
            let mut active = Vec::<String>::new();
            #(#checks)*
            active
        }
    }
}

fn active_eval_collect_expr(
    level: usize,
    variable: &VariableIR,
    cursor: TokenStream,
    indices: Vec<Ident>,
) -> TokenStream {
    if level == variable.indices.len() {
        let index_values = indices.iter();
        return quote! {
            if #cursor.is_evaluating() {
                active.push(format!("{}{:?}", __ferric_active_label, vec![#(#index_values),*]));
            }
        };
    }
    let idx = format_ident!("__ferric_active_idx_{}", level);
    let item = format_ident!("__ferric_active_item_{}", level);
    let mut next_indices = indices;
    next_indices.push(idx.clone());
    let inner = active_eval_collect_expr(level + 1, variable, quote! { #item }, next_indices);
    quote! {
        for (#idx, #item) in #cursor.iter().enumerate() {
            #inner
        }
    }
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn weighted_log_prob_expr(
    dist: TokenStream,
    observed: TokenStream,
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
    bound_log_cum: Option<TokenStream>,
) -> TokenStream {
    weighted_log_prob_expr_with_scoped(
        dist,
        observed,
        variable,
        variables,
        consts,
        &[],
        bound_log_cum,
    )
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn weighted_log_prob_expr_with_scoped(
    dist: TokenStream,
    observed: TokenStream,
    variable: &VariableIR,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
    scoped_indices: &[Ident],
    bound_log_cum: Option<TokenStream>,
) -> TokenStream {
    if let Some(max_expr) = &variable.max_expr {
        let max_expr = replace(quote! { #max_expr }, variables, consts, scoped_indices);
        let bound_log_cum = bound_log_cum.expect("bounded variables need cached log CDF");
        quote! {
            {
                let __ferric_max_value = #max_expr;
                if *#observed <= __ferric_max_value {
                    #dist.log_prob(#observed) - #bound_log_cum
                } else {
                    f64::NEG_INFINITY
                }
            }
        }
    } else {
        quote! { #dist.log_prob(#observed) }
    }
}

// Reading a variable that can be undefined makes the reader undefined too:
// `?` returns `None` from the reader's dependency method.
//
// A whole-array read of an indexed variable is undefined if any of its cells
// is: `AllDefined` turns `Vec<Option<T>>` into `Option<Vec<T>>`.
//
// An array whose index bound can be undefined is undefined as a whole, so
// both its cell reads and its whole-array reads return an `Option`.
fn propagate_undefined(read: TokenStream, variable: &VariableIR, whole_array: bool) -> TokenStream {
    if !whole_array {
        if variable.is_nullable || variable.bound_nullable {
            quote! { #read? }
        } else {
            read
        }
    } else {
        let array = if variable.bound_nullable {
            quote! { #read? }
        } else {
            read
        };
        if variable.is_nullable {
            quote! { ferric::AllDefined::all_defined(#array)? }
        } else {
            array
        }
    }
}

// replace all occurrences of `var_name` in the dependency expression with `self.eval_var_name()`
#[cfg_attr(coverage_nightly, coverage(off))]
fn replace(
    dep_tokens: TokenStream,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
    scoped_idents: &[Ident],
) -> TokenStream {
    let mut dep_it = dep_tokens.into_iter().peekable();
    let mut out = TokenStream::new();
    let mut after_ref = false;

    while let Some(tt) = dep_it.next() {
        let this_after_ref = after_ref;
        after_ref = matches!(&tt, TokenTree::Punct(p) if p.as_char() == '&');
        let replaced = match tt {
            TokenTree::Ident(ref i) => {
                let i_name = &i.to_string();
                if scoped_idents.iter().any(|scoped| scoped == i) {
                    TokenStream::from(tt)
                } else if variables.contains_key(i_name) {
                    if let Some(TokenTree::Group(group)) = dep_it.peek()
                        && group.delimiter() == Delimiter::Bracket
                    {
                        let group = match dep_it.next().expect("peeked group") {
                            TokenTree::Group(group) => group,
                            _ => unreachable!("peeked group"),
                        };
                        let var_ident = Ident::new(&format!("eval_at_{}", i_name), i.span());
                        let (arg_lets, args) =
                            indexed_call_args(group.stream(), variables, consts, scoped_idents);
                        // In parentheses, so that `x[i] + 1` can start a
                        // statement.
                        let read = quote! {({
                            #(#arg_lets)*
                            self.#var_ident(#(#args),*)
                        })};
                        propagate_undefined(read, &variables[i_name], false)
                    } else {
                        let var_ident = Ident::new(&format!("eval_{}", i_name), i.span());
                        let variable = &variables[i_name];
                        propagate_undefined(
                            quote! { self.#var_ident() },
                            variable,
                            !variable.indices.is_empty(),
                        )
                    }
                } else if let Some(konst) = consts.get(i_name) {
                    let mut read = if konst.dims.is_empty() {
                        let const_ident = const_field_ident(konst);
                        quote! { self.#const_ident }
                    } else {
                        let handle = array_handle_ident(konst);
                        quote! { (**#handle) }
                    };
                    // An array constant is indexed like a random variable:
                    // `xs[i, j]`, with indices of any integer type.
                    if !konst.dims.is_empty()
                        && let Some(TokenTree::Group(group)) = dep_it.peek()
                        && group.delimiter() == Delimiter::Bracket
                    {
                        let group = match dep_it.next().expect("peeked group") {
                            TokenTree::Group(group) => group,
                            _ => unreachable!("peeked group"),
                        };
                        for arg in split_on_commas(group.stream()) {
                            let arg = replace(arg, variables, consts, scoped_idents);
                            read = quote! { #read[(#arg) as usize] };
                        }
                    }
                    // A constant is read by value, so the dependency gets its
                    // own copy.  No copy is needed where the constant is only
                    // borrowed: `&xs`, `xs.len()` or `xs[i]`.
                    let borrowed = this_after_ref
                        || match dep_it.peek() {
                            Some(TokenTree::Punct(p)) => {
                                p.as_char() == '.' && p.spacing() == Spacing::Alone
                            }
                            Some(TokenTree::Group(group)) => {
                                group.delimiter() == Delimiter::Bracket
                            }
                            _ => false,
                        };
                    if borrowed {
                        read
                    } else {
                        quote! { #read.clone() }
                    }
                } else {
                    TokenStream::from(tt)
                }
            }
            TokenTree::Group(ref g) => {
                let stream = replace(g.stream(), variables, consts, scoped_idents);
                let mut group = Group::new(g.delimiter(), stream);
                group.set_span(g.span());
                TokenStream::from(TokenTree::Group(group))
            }
            other => TokenStream::from(other),
        };
        out.extend(replaced);
    }

    out
}

#[cfg_attr(coverage_nightly, coverage(off))]
fn indexed_call_args(
    tokens: TokenStream,
    variables: &HashMap<String, VariableIR>,
    consts: &HashMap<String, ConstantIR>,
    scoped_idents: &[Ident],
) -> (Vec<TokenStream>, Vec<Ident>) {
    let mut arg_lets = Vec::<TokenStream>::new();
    let mut args = Vec::<Ident>::new();
    for (arg_index, arg) in split_on_commas(tokens).into_iter().enumerate() {
        let replaced = replace(arg, variables, consts, scoped_idents);
        let arg_ident = format_ident!("__ferric_index_arg_{}", arg_index);
        arg_lets.push(quote! { let #arg_ident = (#replaced) as u64; });
        args.push(arg_ident);
    }
    (arg_lets, args)
}

/// Split the contents of `[...]` into its comma-separated index expressions.
/// Analysis rewrites several indices as a tuple, `[(i, j)]`.
fn split_on_commas(tokens: TokenStream) -> Vec<TokenStream> {
    let mut only = tokens.clone().into_iter();
    if let (Some(TokenTree::Group(group)), None) = (only.next(), only.next())
        && group.delimiter() == Delimiter::Parenthesis
        && has_comma(&group.stream())
    {
        return split_on_commas(group.stream());
    }
    let mut parts = Vec::<TokenStream>::new();
    let mut current = TokenStream::new();
    for tt in tokens {
        match &tt {
            TokenTree::Punct(p) if p.as_char() == ',' => {
                parts.push(std::mem::take(&mut current));
            }
            _ => current.extend(TokenStream::from(tt)),
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }
    parts
}

#[test]
fn output_is_module_item() {
    use proc_macro2::Span;
    use syn::{ItemMod, parse_quote, parse2};
    let ir = ModelIR {
        model_ident: Ident::new(&String::from("grass"), Span::call_site()),
        use_exprs: vec![parse_quote!(ferric::distributions::Bernoulli)],
        consts: HashMap::new(),
        size_requirements: Vec::new(),
        variables: HashMap::from([
            (
                String::from("rain"),
                VariableIR {
                    var_ident: Ident::new(&String::from("rain"), Span::call_site()),
                    indices: Vec::new(),
                    type_ident: parse_quote!(bool),
                    range: None,
                    dependency: parse_quote!(Bernoulli::new(0.2)),
                    max_expr: None,
                    max_const_ident: None,
                    is_stochastic: true,
                    is_queried: true,
                    is_observed: false,
                    is_nullable: false,
                    bound_nullable: false,
                    order: 0,
                },
            ),
            (
                String::from("sprinkler"),
                VariableIR {
                    var_ident: Ident::new(&String::from("sprinkler"), Span::call_site()),
                    indices: Vec::new(),
                    type_ident: parse_quote!(bool),
                    range: None,
                    dependency: parse_quote!(if rain {
                        Bernoulli::new(0.01)
                    } else {
                        Bernoulli::new(0.4)
                    }),
                    max_expr: None,
                    max_const_ident: None,
                    is_stochastic: true,
                    is_queried: false,
                    is_observed: true,
                    is_nullable: false,
                    bound_nullable: false,
                    order: 1,
                },
            ),
        ]),
    };
    let rust = codegen(ir);

    assert!(parse2::<ItemMod>(rust).is_ok());
}

#[test]
fn output_with_deterministic_var_is_module_item() {
    use proc_macro2::Span;
    use syn::{ItemMod, parse_quote, parse2};
    let ir = ModelIR {
        model_ident: Ident::new(&String::from("det"), Span::call_site()),
        use_exprs: vec![parse_quote!(ferric::distributions::Bernoulli)],
        consts: HashMap::new(),
        size_requirements: Vec::new(),
        variables: HashMap::from([
            (
                String::from("x"),
                VariableIR {
                    var_ident: Ident::new(&String::from("x"), Span::call_site()),
                    indices: Vec::new(),
                    type_ident: parse_quote!(bool),
                    range: None,
                    dependency: parse_quote!(Bernoulli::new(0.5)),
                    max_expr: None,
                    max_const_ident: None,
                    is_stochastic: true,
                    is_queried: true,
                    is_observed: false,
                    is_nullable: false,
                    bound_nullable: false,
                    order: 0,
                },
            ),
            (
                String::from("two_x"),
                VariableIR {
                    var_ident: Ident::new(&String::from("two_x"), Span::call_site()),
                    indices: Vec::new(),
                    type_ident: parse_quote!(u8),
                    range: None,
                    dependency: parse_quote!(2u8 * x as u8),
                    max_expr: None,
                    max_const_ident: None,
                    is_stochastic: false,
                    is_queried: false,
                    is_observed: true,
                    is_nullable: false,
                    bound_nullable: false,
                    order: 1,
                },
            ),
        ]),
    };
    let rust = codegen(ir);

    // weighted_sample_iter method must NOT be generated since two_x (deterministic) is observed
    let rust_str = rust.to_string();
    assert!(
        !rust_str.contains("fn weighted_sample_iter"),
        "weighted_sample_iter should not be generated when a deterministic variable is observed"
    );
    assert!(parse2::<ItemMod>(rust).is_ok());
}

#[test]
fn output_with_indexed_deterministic_var_is_module_item() {
    use proc_macro2::Span;
    use syn::{ItemMod, parse_quote, parse2};
    let ir = ModelIR {
        model_ident: Ident::new(&String::from("indexed_det"), Span::call_site()),
        use_exprs: vec![],
        consts: HashMap::from([(
            String::from("n"),
            ConstantIR {
                const_ident: Ident::new(&String::from("n"), Span::call_site()),
                dims: Vec::new(),
                type_ident: parse_quote!(u64),
                range: None,
                order: 0,
            },
        )]),
        size_requirements: Vec::new(),
        variables: HashMap::from([(
            String::from("x"),
            VariableIR {
                var_ident: Ident::new(&String::from("x"), Span::call_site()),
                indices: vec![crate::analyze::IndexRangeIR {
                    index_ident: Ident::new(&String::from("row"), Span::call_site()),
                    upper_ident: Ident::new(&String::from("n"), Span::call_site()),
                }],
                type_ident: parse_quote!(u64),
                range: None,
                dependency: parse_quote!(row),
                max_expr: None,
                max_const_ident: None,
                is_stochastic: false,
                is_queried: true,
                is_observed: false,
                is_nullable: false,
                bound_nullable: false,
                order: 1,
            },
        )]),
    };
    let rust = codegen(ir);

    assert!(parse2::<ItemMod>(rust).is_ok());
}

#[test]
fn output_with_indexed_stochastic_observation_and_max_is_module_item() {
    use crate::analyze::IndexRangeIR;
    use proc_macro2::Span;
    use syn::{ItemMod, parse_quote, parse2};

    let n_ident = Ident::new(&String::from("n"), Span::call_site());
    let flips_ident = Ident::new(&String::from("flips"), Span::call_site());
    let ir = ModelIR {
        model_ident: Ident::new(&String::from("indexed_obs"), Span::call_site()),
        use_exprs: vec![
            parse_quote!(ferric::distributions::Bernoulli),
            parse_quote!(ferric::distributions::Poisson),
        ],
        consts: HashMap::from([(
            String::from("bias"),
            ConstantIR {
                const_ident: Ident::new(&String::from("bias"), Span::call_site()),
                dims: Vec::new(),
                type_ident: parse_quote!(f64),
                range: None,
                order: 0,
            },
        )]),
        size_requirements: Vec::new(),
        variables: HashMap::from([
            (
                String::from("n"),
                VariableIR {
                    var_ident: n_ident.clone(),
                    indices: Vec::new(),
                    type_ident: parse_quote!(u64),
                    range: None,
                    dependency: parse_quote!(Poisson::new(4.0)),
                    max_expr: Some(parse_quote!(5)),
                    max_const_ident: None,
                    is_stochastic: true,
                    is_queried: true,
                    is_observed: true,
                    is_nullable: false,
                    bound_nullable: false,
                    order: 1,
                },
            ),
            (
                String::from("flips"),
                VariableIR {
                    var_ident: flips_ident,
                    indices: vec![IndexRangeIR {
                        index_ident: Ident::new(&String::from("flip"), Span::call_site()),
                        upper_ident: n_ident,
                    }],
                    type_ident: parse_quote!(u64),
                    range: None,
                    dependency: parse_quote!(Poisson::new(bias)),
                    max_expr: Some(parse_quote!(5)),
                    max_const_ident: None,
                    is_stochastic: true,
                    is_queried: true,
                    is_observed: true,
                    is_nullable: false,
                    bound_nullable: false,
                    order: 2,
                },
            ),
        ]),
    };
    let rust = codegen(ir);
    let rust_str = rust.to_string();

    assert!(rust_str.contains("log_cum_prob"));
    assert!(rust_str.contains("__ferric_bound_log_cum_flips"));
    assert!(rust_str.contains("MaskedEq"));
    assert!(parse2::<ItemMod>(rust).is_ok());
}

#[test]
fn helper_functions_cover_higher_indices_and_unknown_bounds() {
    use proc_macro2::Span;
    use syn::parse_quote;

    let unknown = Ident::new("unknown", Span::call_site());
    assert_eq!(
        bound_expr(&unknown, &HashMap::new(), &HashMap::new()).to_string(),
        "unknown"
    );

    assert_eq!(
        value_type(&parse_quote!(bool), 2).to_string(),
        "Vec < Vec < bool > >"
    );
    assert_eq!(
        observed_type(&parse_quote!(bool), 1).to_string(),
        "Vec < Option < bool > >"
    );

    let scalar = VariableIR {
        var_ident: Ident::new("scalar", Span::call_site()),
        indices: Vec::new(),
        type_ident: parse_quote!(bool),
        range: None,
        dependency: parse_quote!(true),
        max_expr: None,
        max_const_ident: None,
        is_stochastic: false,
        is_queried: false,
        is_observed: false,
        is_nullable: false,
        bound_nullable: false,
        order: 0,
    };
    assert_eq!(active_label_for(&scalar), "scalar");
}
