// Copyright 2022 The Ferric AI Project Developers
// Dawid-Skene annotator model, with likelihood weighting and importance
// sampling evaluated the way PPL Bench evaluates its crowdsourced annotation
// model.
//
// References:
//   A. P. Dawid and A. M. Skene (1979).  Maximum Likelihood Estimation of
//   Observer Error-Rates Using the EM Algorithm.  Journal of the Royal
//   Statistical Society, Series C (Applied Statistics), 28(1), 20-28.
//   https://doi.org/10.2307/2346806
//
//   S. Kulkarni, K. D. Shah, N. Arora, X. Wang, Y. L. Li, N. K. Tehrani,
//   M. Tingley, D. Noursi, N. Torabi, S. A. Masouleh, E. Lippert and
//   E. Meijer (2020).  PPL Bench: Evaluation Framework For Probabilistic
//   Programming Languages.  arXiv:2010.08886.
//
// Dawid and Skene fit the model by maximum likelihood with EM.  This example
// uses the Bayesian form of PPL Bench's crowdsourced annotation model
// (pplbench/models/crowd_sourced_annotation.py), with the same priors and the
// same default hyperparameters.
//
// Model overview:
// - prevalence ~ Dirichlet(1/K, ..., 1/K) is the share of items in each of
//   the K classes.
// - confusion[annotator, true_class] is the annotator's distribution over the
//   labels they give an item whose true class is `true_class`.  Its prior is
//   Dirichlet(concentration * a) where a puts expected_correctness on the
//   correct label and spreads the rest evenly over the other labels.
// - true_label[item] ~ Categorical(prevalence).
// - label[l] ~ Categorical(confusion[label_annotator[l], true_label[label_item[l]]]).
//   Each label is one (item, annotator, class) triple, so annotators can label
//   any subset of items.
//
// Data, as in PPL Bench: prevalence and confusion are drawn from the prior,
// every item gets labels from `labels_per_item` distinct annotators chosen
// uniformly, and the items are split into a training half, which the model
// observes, and a held-out test half.
//
// Inference:
// - Likelihood weighting draws every latent variable from its prior and
//   weights by the probability of all the training labels.  Its effective
//   sample size (ESS) collapses as the number of labels grows.
// - Importance sampling uses DawidSkeneProposer.  new() runs the Dawid-Skene
//   EM algorithm once on the observed labels, giving each item a soft
//   assignment over its true class.  propose() then visits the items in order
//   and draws each true_label from its collapsed conditional, with prevalence
//   and confusion integrated out, given the classes already proposed for
//   earlier items and the EM soft assignments of later items.  Finally it
//   draws prevalence and each confusion row from their exact Dirichlet
//   conditionals given the proposed true labels.  Because those conditionals
//   are exact, the importance weight reduces to
//   p(true_label, labels) / q(true_label).
// - Collapsed Gibbs sampling, written in plain Rust here, is the reference:
//   each sweep resamples every true label from its exact conditional given the
//   others, then draws prevalence and confusion given the true labels.
//
// Evaluation, as in PPL Bench: the predictive log likelihood (PLL) of the
// held-out labels after n samples,
//   PLL(n) = log( sum_i w_i p(test labels | prevalence_i, confusion_i) / sum_i w_i ),
// where each test item's true label is summed out and w_i are the importance
// weights (all equal for Gibbs).  A sampler that targets the posterior well
// reaches the same PLL as the reference, and the number of samples it needs
// to get there measures its efficiency.  PPL Bench runs several trials and
// reports their min, mean and max.
//
// A small run also enumerates every assignment of true labels to get the
// exact posterior, and checks both weighted samplers against it.
//
//   cargo run --release -p ferric --example dawid_skene

// Clippy flags the generated model constructor, which takes one argument per
// constant and observed variable.
#![allow(clippy::too_many_arguments)]

use ferric::distributions::{Categorical, Dirichlet, Distribution};
use ferric::make_model;
use rand::rngs::{StdRng, ThreadRng};
use rand::{Rng, SeedableRng};
use std::time::Instant;

/// Dirichlet prior on prevalence: 1/K for every class, as in PPL Bench.
pub fn prevalence_prior(num_classes: u64) -> Vec<f64> {
    vec![1.0 / num_classes as f64; num_classes as usize]
}

/// Dirichlet prior on one confusion row: `concentration` times a vector with
/// `expected_correctness` on the correct label and the rest spread evenly
/// over the other labels, as in PPL Bench.
pub fn confusion_prior(
    num_classes: u64,
    expected_correctness: f64,
    concentration: f64,
    true_class: u64,
) -> Vec<f64> {
    let wrong = (1.0 - expected_correctness) / (num_classes - 1) as f64;
    (0..num_classes)
        .map(|label| {
            concentration
                * if label == true_class {
                    expected_correctness
                } else {
                    wrong
                }
        })
        .collect()
}

make_model! {
    name dawid_skene;
    use ferric::distributions::Categorical;
    use ferric::distributions::Dirichlet;
    use super::confusion_prior;
    use super::prevalence_prior;

    const num_classes : u64;
    const expected_correctness : f64;
    const concentration : f64;
    const num_annotators : u64;
    const num_items : u64;
    const num_labels : u64;
    const label_item : Vec<u64>;
    const label_annotator : Vec<u64>;

    let prevalence : Vec<f64> ~ Dirichlet::new(prevalence_prior(num_classes));
    let confusion[annotator of num_annotators, true_class of num_classes] : Vec<f64> ~
        Dirichlet::new(confusion_prior(num_classes, expected_correctness, concentration, true_class));
    let true_label[item of num_items] : usize ~ Categorical::new(prevalence.clone());
    let label[l of num_labels] : usize ~ Categorical::new(
        confusion[label_annotator[l as usize], true_label[label_item[l as usize]] as u64].clone()
    );

    observe label;
    query prevalence;
    query confusion;
    query true_label;
}

/// Hyperparameters of the prior.  The defaults are PPL Bench's.
#[derive(Clone, Copy, Debug)]
pub struct Hyperparameters {
    pub num_classes: usize,
    pub expected_correctness: f64,
    pub concentration: f64,
}

impl Default for Hyperparameters {
    fn default() -> Self {
        Self {
            num_classes: 3,
            expected_correctness: 0.8,
            concentration: 10.0,
        }
    }
}

impl Hyperparameters {
    fn confusion_prior(&self, true_class: usize) -> Vec<f64> {
        confusion_prior(
            self.num_classes as u64,
            self.expected_correctness,
            self.concentration,
            true_class as u64,
        )
    }
}

/// Training labels for the model, held-out test items, and the parameters
/// they were simulated from.
pub struct Dataset {
    pub hyper: Hyperparameters,
    pub num_annotators: usize,
    pub num_items: usize,
    pub label_item: Vec<u64>,
    pub label_annotator: Vec<u64>,
    pub label: Vec<usize>,
    /// Each held-out item's (annotator, label) pairs.
    pub test_items: Vec<Vec<(usize, usize)>>,
    pub true_prevalence: Vec<f64>,
    /// `true_confusion[annotator][true_class][label]`.
    pub true_confusion: Vec<Vec<Vec<f64>>>,
}

impl Dataset {
    pub fn model(&self) -> dawid_skene::Model {
        dawid_skene::Model {
            num_classes: self.hyper.num_classes as u64,
            expected_correctness: self.hyper.expected_correctness,
            concentration: self.hyper.concentration,
            num_annotators: self.num_annotators as u64,
            num_items: self.num_items as u64,
            num_labels: self.label.len() as u64,
            label_item: self.label_item.clone(),
            label_annotator: self.label_annotator.clone(),
            label: self.label.iter().map(|&label| Some(label)).collect(),
        }
    }

    /// The training labels as (item, annotator, label) triples.
    pub fn triples(&self) -> Vec<(usize, usize, usize)> {
        self.label_item
            .iter()
            .zip(&self.label_annotator)
            .zip(&self.label)
            .map(|((&item, &annotator), &label)| (item as usize, annotator as usize, label))
            .collect()
    }
}

/// Simulates a data set as PPL Bench does: prevalence and confusion from the
/// prior, a true class for every item, and labels from `labels_per_item`
/// distinct annotators per item.  The first `num_train_items` items are the
/// training set and the remaining `num_test_items` are held out.
pub fn simulate(
    seed: u64,
    hyper: Hyperparameters,
    num_annotators: usize,
    num_train_items: usize,
    num_test_items: usize,
    labels_per_item: usize,
) -> Dataset {
    assert!(labels_per_item <= num_annotators);
    let k = hyper.num_classes;
    let mut rng = StdRng::seed_from_u64(seed);
    let prevalence = Dirichlet::new(prevalence_prior(k as u64))
        .unwrap()
        .sample(&mut rng);
    let confusion: Vec<Vec<Vec<f64>>> = (0..num_annotators)
        .map(|_| {
            (0..k)
                .map(|class| {
                    Dirichlet::new(hyper.confusion_prior(class))
                        .unwrap()
                        .sample(&mut rng)
                })
                .collect()
        })
        .collect();
    let prevalence_dist = Categorical::new(prevalence.clone()).unwrap();

    let mut items = Vec::with_capacity(num_train_items + num_test_items);
    for _ in 0..num_train_items + num_test_items {
        let truth = prevalence_dist.sample(&mut rng);
        let mut annotators: Vec<usize> = (0..num_annotators).collect();
        let mut item_labels = Vec::with_capacity(labels_per_item);
        for slot in 0..labels_per_item {
            let pick = rng.gen_range(slot..num_annotators);
            annotators.swap(slot, pick);
            let annotator = annotators[slot];
            let label = Categorical::new(confusion[annotator][truth].clone())
                .unwrap()
                .sample(&mut rng);
            item_labels.push((annotator, label));
        }
        items.push(item_labels);
    }
    let test_items = items.split_off(num_train_items);

    let mut label_item = Vec::new();
    let mut label_annotator = Vec::new();
    let mut label = Vec::new();
    for (item, item_labels) in items.iter().enumerate() {
        for &(annotator, given) in item_labels {
            label_item.push(item as u64);
            label_annotator.push(annotator as u64);
            label.push(given);
        }
    }

    Dataset {
        hyper,
        num_annotators,
        num_items: num_train_items,
        label_item,
        label_annotator,
        label,
        test_items,
        true_prevalence: prevalence,
        true_confusion: confusion,
    }
}

fn normalize(mut xs: Vec<f64>) -> Vec<f64> {
    let total: f64 = xs.iter().sum();
    for x in xs.iter_mut() {
        *x /= total;
    }
    xs
}

fn log_sum_exp(xs: &[f64]) -> f64 {
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        return max;
    }
    max + xs.iter().map(|x| (x - max).exp()).sum::<f64>().ln()
}

fn softmax(log_probs: Vec<f64>) -> Vec<f64> {
    let max = log_probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    normalize(log_probs.into_iter().map(|lp| (lp - max).exp()).collect())
}

/// Runs the Dawid-Skene EM algorithm and returns, for each item, the
/// posterior over its true class at the final parameter estimate.
///
/// The algorithm starts from majority votes with add-one smoothing.  The M
/// step uses the posterior mean of the Dirichlet priors given the expected
/// counts, so no probability is ever exactly zero.
pub fn dawid_skene_em(
    hyper: Hyperparameters,
    num_annotators: usize,
    num_items: usize,
    labels: &[(usize, usize, usize)],
    iterations: usize,
) -> Vec<Vec<f64>> {
    let k = hyper.num_classes;
    let mut responsibilities = vec![vec![1.0; k]; num_items];
    for &(item, _, label) in labels {
        responsibilities[item][label] += 1.0;
    }
    let mut responsibilities: Vec<Vec<f64>> = responsibilities.into_iter().map(normalize).collect();

    for _ in 0..iterations {
        let mut counts = Counts::prior(hyper, num_annotators);
        for weights in &responsibilities {
            for (class, w) in weights.iter().enumerate() {
                counts.prevalence[class] += w;
            }
        }
        for &(item, annotator, label) in labels {
            for (class, w) in responsibilities[item].iter().enumerate() {
                counts.confusion[annotator][class][label] += w;
            }
        }
        let log_prevalence: Vec<f64> = normalize(counts.prevalence)
            .into_iter()
            .map(f64::ln)
            .collect();
        let log_confusion: Vec<Vec<Vec<f64>>> = counts
            .confusion
            .into_iter()
            .map(|rows| {
                rows.into_iter()
                    .map(|row| normalize(row).into_iter().map(f64::ln).collect())
                    .collect()
            })
            .collect();

        let mut log_probs = vec![log_prevalence; num_items];
        for &(item, annotator, label) in labels {
            for class in 0..k {
                log_probs[item][class] += log_confusion[annotator][class][label];
            }
        }
        responsibilities = log_probs.into_iter().map(softmax).collect();
    }
    responsibilities
}

/// Dirichlet pseudo-counts for the prevalence vector and every confusion row.
#[derive(Clone)]
struct Counts {
    prevalence: Vec<f64>,
    confusion: Vec<Vec<Vec<f64>>>,
}

impl Counts {
    fn prior(hyper: Hyperparameters, num_annotators: usize) -> Self {
        let k = hyper.num_classes;
        Self {
            prevalence: prevalence_prior(k as u64),
            confusion: (0..num_annotators)
                .map(|_| (0..k).map(|class| hyper.confusion_prior(class)).collect())
                .collect(),
        }
    }

    /// Adds `scale * weights[class]` for one item's class and its labels.
    fn add_item(&mut self, weights: &[f64], item_labels: &[(usize, usize)], scale: f64) {
        for (class, w) in weights.iter().enumerate() {
            self.prevalence[class] += scale * w;
            for &(annotator, label) in item_labels {
                self.confusion[annotator][class][label] += scale * w;
            }
        }
    }

    /// Log of the collapsed (Dirichlet-multinomial predictive) probability of
    /// each class for an item with the given labels, up to a constant.  The
    /// labels are added one at a time, so an annotator who labels the item
    /// more than once is counted exactly.
    fn item_log_probs(&self, item_labels: &[(usize, usize)]) -> Vec<f64> {
        let total: f64 = self.prevalence.iter().sum();
        (0..self.prevalence.len())
            .map(|class| {
                let mut lp = (self.prevalence[class] / total).ln();
                for (position, &(annotator, label)) in item_labels.iter().enumerate() {
                    let earlier = &item_labels[..position];
                    let same_annotator = earlier.iter().filter(|(a, _)| *a == annotator).count();
                    let same_label = earlier
                        .iter()
                        .filter(|&&(a, l)| a == annotator && l == label)
                        .count();
                    let row = &self.confusion[annotator][class];
                    lp += ((row[label] + same_label as f64)
                        / (row.iter().sum::<f64>() + same_annotator as f64))
                        .ln();
                }
                lp
            })
            .collect()
    }
}

fn one_hot(num_classes: usize, class: usize) -> Vec<f64> {
    let mut v = vec![0.0; num_classes];
    v[class] = 1.0;
    v
}

fn labels_by_item(num_items: usize, labels: &[(usize, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let mut by_item = vec![Vec::new(); num_items];
    for &(item, annotator, label) in labels {
        by_item[item].push((annotator, label));
    }
    by_item
}

/// Draws prevalence and every confusion row from their Dirichlet conditionals
/// given the true labels, and returns them with the log density of the draw.
fn sample_parameters<R: Rng>(
    rng: &mut R,
    hyper: Hyperparameters,
    num_annotators: usize,
    true_label: &[usize],
    labels_by_item: &[Vec<(usize, usize)>],
) -> (Vec<f64>, Vec<Vec<Vec<f64>>>, f64) {
    let k = hyper.num_classes;
    let mut counts = Counts::prior(hyper, num_annotators);
    for (class, item_labels) in true_label.iter().zip(labels_by_item) {
        counts.add_item(&one_hot(k, *class), item_labels, 1.0);
    }
    let prevalence_dist = Dirichlet::new(counts.prevalence).unwrap();
    let prevalence = prevalence_dist.sample(rng);
    let mut log_prob = <Dirichlet as Distribution<R>>::log_prob(&prevalence_dist, &prevalence);
    let confusion = counts
        .confusion
        .into_iter()
        .map(|rows| {
            rows.into_iter()
                .map(|row_counts| {
                    let dist = Dirichlet::new(row_counts).unwrap();
                    let row = dist.sample(rng);
                    log_prob += <Dirichlet as Distribution<R>>::log_prob(&dist, &row);
                    row
                })
                .collect()
        })
        .collect();
    (prevalence, confusion, log_prob)
}

/// Importance sampling proposal built from one run of Dawid-Skene EM.
///
/// propose() is one sequential sweep over the items.  While item `i` is being
/// proposed, the pseudo-counts hold the prior, the proposed classes of items
/// before `i` and the EM soft assignments of items after `i`.  The item's
/// class is drawn from its collapsed predictive under those counts, and its
/// soft counts are then replaced by the proposed class.  Every class keeps a
/// positive proposal probability, because the prior pseudo-counts are
/// positive.
pub struct DawidSkeneProposer {
    hyper: Hyperparameters,
    num_annotators: usize,
    labels_by_item: Vec<Vec<(usize, usize)>>,
    em_assignments: Vec<Vec<f64>>,
    /// Prior plus the EM soft counts of every item: the counts at the start
    /// of each sweep.
    initial_counts: Counts,
}

impl dawid_skene::Proposer<ThreadRng> for DawidSkeneProposer {
    fn new(data: &dawid_skene::ObservedData) -> Self {
        let hyper = Hyperparameters {
            num_classes: data.num_classes as usize,
            expected_correctness: data.expected_correctness,
            concentration: data.concentration,
        };
        let num_annotators = data.num_annotators as usize;
        let num_items = data.num_items as usize;
        let labels: Vec<(usize, usize, usize)> = data
            .label
            .iter()
            .enumerate()
            .filter_map(|(l, label)| {
                label.map(|label| {
                    (
                        data.label_item[l] as usize,
                        data.label_annotator[l] as usize,
                        label,
                    )
                })
            })
            .collect();
        let em_assignments = dawid_skene_em(hyper, num_annotators, num_items, &labels, 50);
        let labels_by_item = labels_by_item(num_items, &labels);
        let mut initial_counts = Counts::prior(hyper, num_annotators);
        for (weights, item_labels) in em_assignments.iter().zip(&labels_by_item) {
            initial_counts.add_item(weights, item_labels, 1.0);
        }
        Self {
            hyper,
            num_annotators,
            labels_by_item,
            em_assignments,
            initial_counts,
        }
    }

    fn propose(&mut self, rng: &mut ThreadRng) -> dawid_skene::Proposal {
        let k = self.hyper.num_classes;
        let mut log_prob = 0.0;

        let mut counts = self.initial_counts.clone();
        let mut true_label = Vec::with_capacity(self.labels_by_item.len());
        for (weights, item_labels) in self.em_assignments.iter().zip(&self.labels_by_item) {
            counts.add_item(weights, item_labels, -1.0);
            let dist = Categorical::new(softmax(counts.item_log_probs(item_labels))).unwrap();
            let class = dist.sample(rng);
            log_prob += <Categorical as Distribution<ThreadRng>>::log_prob(&dist, &class);
            counts.add_item(&one_hot(k, class), item_labels, 1.0);
            true_label.push(class);
        }

        let (prevalence, confusion, parameter_log_prob) = sample_parameters(
            rng,
            self.hyper,
            self.num_annotators,
            &true_label,
            &self.labels_by_item,
        );
        log_prob += parameter_log_prob;

        let mut proposal = dawid_skene::Proposal::new(log_prob);
        proposal.prevalence = Some(prevalence);
        proposal.confusion = confusion
            .into_iter()
            .map(|rows| rows.into_iter().map(Some).collect())
            .collect();
        proposal.true_label = true_label.into_iter().map(Some).collect();
        proposal
    }
}

/// Log likelihood of the held-out items given prevalence and confusion, with
/// each item's true label summed out.
pub fn test_log_likelihood(
    test_items: &[Vec<(usize, usize)>],
    prevalence: &[f64],
    confusion: &[Vec<Vec<f64>>],
) -> f64 {
    let log_prevalence: Vec<f64> = prevalence.iter().map(|p| p.ln()).collect();
    test_items
        .iter()
        .map(|item_labels| {
            let per_class: Vec<f64> = log_prevalence
                .iter()
                .enumerate()
                .map(|(class, lp)| {
                    lp + item_labels
                        .iter()
                        .map(|&(annotator, label)| confusion[annotator][class][label].ln())
                        .sum::<f64>()
                })
                .collect();
            log_sum_exp(&per_class)
        })
        .sum()
}

/// One sampler run: each sample's log weight (0 for Gibbs) and the log
/// likelihood of the held-out items under its parameters.
pub struct Trace {
    pub log_weights: Vec<f64>,
    pub test_log_likelihoods: Vec<f64>,
    pub seconds: f64,
    /// True for a Markov chain, whose samples are correlated.
    pub is_chain: bool,
}

impl Trace {
    /// Predictive log likelihood of the held-out items using the first
    /// `n` samples.
    pub fn pll(&self, n: usize) -> f64 {
        let n = n.min(self.log_weights.len());
        let joint: Vec<f64> = self.log_weights[..n]
            .iter()
            .zip(&self.test_log_likelihoods[..n])
            .map(|(w, ll)| w + ll)
            .collect();
        log_sum_exp(&joint) - log_sum_exp(&self.log_weights[..n])
    }

    /// Effective sample size: from the importance weights for a weighted
    /// sampler, and from the autocorrelation of the held-out log likelihood
    /// for a Markov chain.
    pub fn ess(&self) -> f64 {
        if self.is_chain {
            autocorrelation_ess(&self.test_log_likelihoods)
        } else {
            ferric::effective_sample_size(&self.log_weights)
        }
    }
}

/// Effective sample size of a correlated series, n / (1 + 2 sum rho_t), with
/// the sum truncated by Geyer's initial positive sequence: autocorrelations
/// are summed in adjacent pairs until a pair's sum is negative.
pub fn autocorrelation_ess(xs: &[f64]) -> f64 {
    let n = xs.len();
    let mean = xs.iter().sum::<f64>() / n as f64;
    let variance = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    if variance == 0.0 {
        return n as f64;
    }
    let rho = |lag: usize| {
        xs[..n - lag]
            .iter()
            .zip(&xs[lag..])
            .map(|(a, b)| (a - mean) * (b - mean))
            .sum::<f64>()
            / (n as f64 * variance)
    };
    let mut sum = 0.0;
    let mut lag = 1;
    while lag + 1 < n {
        let pair = rho(lag) + rho(lag + 1);
        if pair < 0.0 {
            break;
        }
        sum += pair;
        lag += 2;
    }
    n as f64 / (1.0 + 2.0 * sum)
}

fn trace_from(
    test_items: &[Vec<(usize, usize)>],
    samples: impl Iterator<Item = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>, f64)>,
    started: Instant,
) -> Trace {
    let mut log_weights = Vec::new();
    let mut test_log_likelihoods = Vec::new();
    for (prevalence, _, confusion, log_weight) in samples {
        log_weights.push(log_weight);
        test_log_likelihoods.push(test_log_likelihood(test_items, &prevalence, &confusion));
    }
    Trace {
        log_weights,
        test_log_likelihoods,
        seconds: started.elapsed().as_secs_f64(),
        is_chain: false,
    }
}

/// Likelihood weighting: latent variables from the prior, weighted by the
/// probability of the training labels.
pub fn run_likelihood_weighting(dataset: &Dataset, num_samples: usize) -> Trace {
    let started = Instant::now();
    let samples = dataset
        .model()
        .weighted_sample_iter()
        .take(num_samples)
        .map(|ws| {
            (
                ws.sample.prevalence,
                Vec::new(),
                ws.sample.confusion,
                ws.log_weight,
            )
        });
    trace_from(&dataset.test_items, samples, started)
}

/// Importance sampling with [`DawidSkeneProposer`].
pub fn run_importance_sampling(dataset: &Dataset, num_samples: usize) -> Trace {
    let started = Instant::now();
    let samples = dataset
        .model()
        .importance_sampler::<DawidSkeneProposer>()
        .take(num_samples)
        .map(|ws| {
            (
                ws.sample.prevalence,
                Vec::new(),
                ws.sample.confusion,
                ws.log_weight,
            )
        });
    trace_from(&dataset.test_items, samples, started)
}

/// Collapsed Gibbs sampling over the true labels, started from the EM
/// assignments.  Each sweep resamples every item's class from its exact
/// conditional given the other items, with prevalence and confusion
/// integrated out, and then draws prevalence and confusion given the true
/// labels for the held-out likelihood.  Returns the sweeps after `burn_in`.
pub fn run_collapsed_gibbs(
    dataset: &Dataset,
    burn_in: usize,
    num_sweeps: usize,
    seed: u64,
) -> Trace {
    let started = Instant::now();
    let mut rng = StdRng::seed_from_u64(seed);
    let hyper = dataset.hyper;
    let k = hyper.num_classes;
    let triples = dataset.triples();
    let by_item = labels_by_item(dataset.num_items, &triples);

    let mut z: Vec<usize> = dawid_skene_em(
        hyper,
        dataset.num_annotators,
        dataset.num_items,
        &triples,
        50,
    )
    .iter()
    .map(|probs| {
        probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(class, _)| class)
            .unwrap()
    })
    .collect();
    let mut counts = Counts::prior(hyper, dataset.num_annotators);
    for (class, item_labels) in z.iter().zip(&by_item) {
        counts.add_item(&one_hot(k, *class), item_labels, 1.0);
    }

    let mut log_weights = Vec::with_capacity(num_sweeps);
    let mut test_log_likelihoods = Vec::with_capacity(num_sweeps);
    for sweep in 0..burn_in + num_sweeps {
        for (item, item_labels) in by_item.iter().enumerate() {
            counts.add_item(&one_hot(k, z[item]), item_labels, -1.0);
            let probs = softmax(counts.item_log_probs(item_labels));
            z[item] = Categorical::new(probs).unwrap().sample(&mut rng);
            counts.add_item(&one_hot(k, z[item]), item_labels, 1.0);
        }
        if sweep >= burn_in {
            let (prevalence, confusion, _) =
                sample_parameters(&mut rng, hyper, dataset.num_annotators, &z, &by_item);
            log_weights.push(0.0);
            test_log_likelihoods.push(test_log_likelihood(
                &dataset.test_items,
                &prevalence,
                &confusion,
            ));
        }
    }
    Trace {
        log_weights,
        test_log_likelihoods,
        seconds: started.elapsed().as_secs_f64(),
        is_chain: true,
    }
}

/// Posterior summaries for checking a sampler against the exact posterior.
pub struct Posterior {
    /// `item_probs[item][class]` is P(true_label[item] = class | labels).
    pub item_probs: Vec<Vec<f64>>,
    /// Posterior mean of the prevalence vector.
    pub prevalence: Vec<f64>,
}

impl Posterior {
    /// Largest absolute difference from `other` over item class
    /// probabilities and prevalence means.
    pub fn max_abs_error(&self, other: &Posterior) -> f64 {
        let items = self
            .item_probs
            .iter()
            .flatten()
            .zip(other.item_probs.iter().flatten());
        let prevalence = self.prevalence.iter().zip(&other.prevalence);
        items
            .chain(prevalence)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }
}

fn summarize(
    num_classes: usize,
    samples: impl Iterator<Item = (Vec<usize>, Vec<f64>, f64)>,
) -> (Posterior, f64) {
    let mut labels = Vec::new();
    let mut prevalences = Vec::new();
    let mut log_weights = Vec::new();
    for (true_label, prevalence, log_weight) in samples {
        labels.push(true_label);
        prevalences.push(prevalence);
        log_weights.push(log_weight);
    }
    let num_items = labels.first().map_or(0, Vec::len);
    let item_probs = (0..num_items)
        .map(|item| {
            (0..num_classes)
                .map(|class| {
                    let indicator: Vec<f64> = labels
                        .iter()
                        .map(|z| if z[item] == class { 1.0 } else { 0.0 })
                        .collect();
                    ferric::weighted_mean(&indicator, &log_weights)
                })
                .collect()
        })
        .collect();
    let prevalence = (0..num_classes)
        .map(|class| {
            let values: Vec<f64> = prevalences.iter().map(|p| p[class]).collect();
            ferric::weighted_mean(&values, &log_weights)
        })
        .collect();
    (
        Posterior {
            item_probs,
            prevalence,
        },
        ferric::effective_sample_size(&log_weights),
    )
}

/// Posterior summaries and ESS from likelihood weighting.
pub fn likelihood_weighting_posterior(dataset: &Dataset, num_samples: usize) -> (Posterior, f64) {
    let samples = dataset
        .model()
        .weighted_sample_iter()
        .take(num_samples)
        .map(|ws| (ws.sample.true_label, ws.sample.prevalence, ws.log_weight));
    summarize(dataset.hyper.num_classes, samples)
}

/// Posterior summaries and ESS from importance sampling.
pub fn importance_sampling_posterior(dataset: &Dataset, num_samples: usize) -> (Posterior, f64) {
    let samples = dataset
        .model()
        .importance_sampler::<DawidSkeneProposer>()
        .take(num_samples)
        .map(|ws| (ws.sample.true_label, ws.sample.prevalence, ws.log_weight));
    summarize(dataset.hyper.num_classes, samples)
}

fn log_dirichlet_multinomial(alpha: &[f64], counts: &[f64]) -> f64 {
    let alpha_sum: f64 = alpha.iter().sum();
    let count_sum: f64 = counts.iter().sum();
    let mut result = libm::lgamma(alpha_sum) - libm::lgamma(alpha_sum + count_sum);
    for (a, n) in alpha.iter().zip(counts) {
        result += libm::lgamma(a + n) - libm::lgamma(*a);
    }
    result
}

/// Exact posterior by enumerating all K^I assignments of true labels.
///
/// With prevalence and the confusion rows integrated out, p(true_label,
/// labels) is a product of Dirichlet-multinomial terms, and
/// E[prevalence | true_label] is the Dirichlet posterior mean.
pub fn exact_posterior(dataset: &Dataset) -> Posterior {
    let hyper = dataset.hyper;
    let k = hyper.num_classes;
    let n = dataset.num_items;
    let total = (k as u64)
        .checked_pow(n as u32)
        .filter(|&total| total <= 20_000_000)
        .expect("too many assignments to enumerate");
    let prevalence_prior = prevalence_prior(k as u64);
    let prior_total: f64 = prevalence_prior.iter().sum();
    let confusion_priors: Vec<Vec<f64>> =
        (0..k).map(|class| hyper.confusion_prior(class)).collect();
    let triples = dataset.triples();

    let mut samples = Vec::with_capacity(total as usize);
    for index in 0..total {
        let mut rest = index;
        let z: Vec<usize> = (0..n)
            .map(|_| {
                let class = (rest % k as u64) as usize;
                rest /= k as u64;
                class
            })
            .collect();
        let mut class_counts = vec![0.0; k];
        for &class in &z {
            class_counts[class] += 1.0;
        }
        let mut log_joint = log_dirichlet_multinomial(&prevalence_prior, &class_counts);
        let mut confusion_counts = vec![vec![vec![0.0; k]; k]; dataset.num_annotators];
        for &(item, annotator, label) in &triples {
            confusion_counts[annotator][z[item]][label] += 1.0;
        }
        for rows in &confusion_counts {
            for (class, counts) in rows.iter().enumerate() {
                log_joint += log_dirichlet_multinomial(&confusion_priors[class], counts);
            }
        }
        let posterior_mean = prevalence_prior
            .iter()
            .zip(&class_counts)
            .map(|(a, c)| (a + c) / (prior_total + n as f64))
            .collect();
        samples.push((z, posterior_mean, log_joint));
    }
    summarize(k, samples.into_iter()).0
}

/// Number of samples at which [`compare_pll`] reports the PLL.
pub const CHECKPOINTS: [usize; 5] = [10, 100, 1_000, 10_000, 100_000];

/// PLL at each checkpoint, and ESS and seconds, for every trial of one
/// sampler.
pub struct SamplerReport {
    pub name: &'static str,
    /// `pll[trial][checkpoint]`.
    pub pll: Vec<Vec<f64>>,
    pub ess: Vec<f64>,
    pub seconds: Vec<f64>,
}

impl SamplerReport {
    fn from_traces(name: &'static str, traces: Vec<Trace>, checkpoints: &[usize]) -> Self {
        Self {
            name,
            pll: traces
                .iter()
                .map(|t| checkpoints.iter().map(|&n| t.pll(n)).collect())
                .collect(),
            ess: traces.iter().map(Trace::ess).collect(),
            seconds: traces.iter().map(|t| t.seconds).collect(),
        }
    }

    /// Mean over trials of the PLL at checkpoint `index`.
    pub fn mean_pll(&self, index: usize) -> f64 {
        self.pll.iter().map(|p| p[index]).sum::<f64>() / self.pll.len() as f64
    }
}

/// Runs `trials` trials each of likelihood weighting, importance sampling and
/// collapsed Gibbs on one data set and reports the held-out PLL at each
/// checkpoint up to `num_samples`, as PPL Bench does.
pub fn compare_pll(
    dataset: &Dataset,
    trials: usize,
    num_samples: usize,
) -> (Vec<usize>, Vec<SamplerReport>) {
    let checkpoints: Vec<usize> = CHECKPOINTS
        .iter()
        .copied()
        .filter(|&n| n < num_samples)
        .chain(std::iter::once(num_samples))
        .collect();
    let lw = (0..trials)
        .map(|_| run_likelihood_weighting(dataset, num_samples))
        .collect();
    let is = (0..trials)
        .map(|_| run_importance_sampling(dataset, num_samples))
        .collect();
    let gibbs = (0..trials)
        .map(|trial| run_collapsed_gibbs(dataset, 200, num_samples, 1000 + trial as u64))
        .collect();
    let reports = vec![
        SamplerReport::from_traces("likelihood weighting", lw, &checkpoints),
        SamplerReport::from_traces("importance sampling", is, &checkpoints),
        SamplerReport::from_traces("collapsed Gibbs", gibbs, &checkpoints),
    ];
    (checkpoints, reports)
}

/// Prints min / mean / max PLL over trials at every checkpoint, then ESS and
/// time.
pub fn print_pll_report(checkpoints: &[usize], reports: &[SamplerReport]) {
    print!("  {:22}", "PLL (min / mean / max)");
    for n in checkpoints {
        print!(" {:>28}", format!("n = {n}"));
    }
    println!();
    for report in reports {
        print!("  {:22}", report.name);
        for index in 0..checkpoints.len() {
            let values: Vec<f64> = report.pll.iter().map(|p| p[index]).collect();
            let min = values.iter().copied().fold(f64::INFINITY, f64::min);
            let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            print!(
                " {:>28}",
                format!("{min:.1} / {:.1} / {max:.1}", report.mean_pll(index))
            );
        }
        println!();
    }
    for report in reports {
        let ess = report
            .ess
            .iter()
            .map(|e| format!("{e:.1}"))
            .collect::<Vec<_>>()
            .join(", ");
        let seconds = report.seconds.iter().sum::<f64>() / report.seconds.len() as f64;
        println!(
            "  {:22} ESS per trial [{ess}], {seconds:.1}s per trial",
            report.name
        );
    }
}

fn main() {
    let hyper = Hyperparameters::default();

    // Small enough to enumerate: check both weighted samplers against the
    // exact posterior.
    let small = simulate(7, hyper, 4, 10, 0, 3);
    let num_samples = 100_000;
    let exact = exact_posterior(&small);
    println!(
        "Exact check: {} training items, {} labels, {num_samples} samples",
        small.num_items,
        small.label.len()
    );
    for (name, (posterior, ess)) in [
        (
            "likelihood weighting",
            likelihood_weighting_posterior(&small, num_samples),
        ),
        (
            "importance sampling",
            importance_sampling_posterior(&small, num_samples),
        ),
    ] {
        println!(
            "  {name:22} ESS {ess:9.1}   largest error in item class probabilities and prevalence means {:.4}",
            posterior.max_abs_error(&exact)
        );
    }

    // PPL Bench style: held-out predictive log likelihood.  PPL Bench's
    // default is 2,000 items split in half; this smaller run keeps the
    // example quick, and the evaluation suite runs the default size.
    println!();
    let dataset = simulate(11, hyper, 10, 200, 200, 3);
    println!(
        "Held-out PLL: {} annotators, {} training items ({} labels), {} test items",
        dataset.num_annotators,
        dataset.num_items,
        dataset.label.len(),
        dataset.test_items.len()
    );
    let (checkpoints, reports) = compare_pll(&dataset, 2, 10_000);
    print_pll_report(&checkpoints, &reports);
}
