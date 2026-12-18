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
// Data: prevalence and confusion are drawn from the prior, and every item
// gets labels from `labels_per_item` distinct annotators chosen uniformly.
// The default hyperparameters (3 classes, expected correctness 0.8,
// concentration 10) are those of PPL Bench's crowdsourced annotation model
// (Kulkarni et al. 2020, arXiv:2010.08886).
//
// Inference:
// - Likelihood weighting draws every latent variable from its prior and
//   weights by the probability of all the labels.  Its effective sample size
//   (ESS) collapses as the number of labels grows.
// - Importance sampling with DawidSkeneProposer, the EM sweep.  new() runs
//   the Dawid-Skene EM algorithm once on the observed labels, giving each
//   item a soft
//   assignment over its true class.  propose() then visits the items in order
//   and draws each true_label from its collapsed conditional, with prevalence
//   and confusion integrated out, given the classes already proposed for
//   earlier items and the EM soft assignments of later items.  Finally it
//   draws prevalence and each confusion row from their exact Dirichlet
//   conditionals given the proposed true labels.  Because those conditionals
//   are exact, the importance weight reduces to
//   p(true_label, labels) / q(true_label).
//
// Evaluation: simulate many data sets from the prior, and score each method
// by the mean, over items, of the log probability it gives the item's true
// label.  Because the data come from the prior, the exact posterior gets the
// best expected score of any method (the log score is a proper scoring
// rule), so a higher score means a closer posterior.  The samplers' estimate
// of P(true_label[item] = c | labels) averages, over the weighted samples,
// the exact conditional of the item's class given that sample's prevalence
// and confusion, which is never zero.  Each method's accuracy, the share of
// items whose most probable class is the true one, is reported too.  Majority
// vote, with every annotator taken to be right with the prior's expected
// correctness, and the Dawid-Skene EM posterior are the baselines.
//
// A small run also enumerates every assignment of true labels to get the
// exact posterior and the exact probability of the labels, p(labels), and
// checks both samplers against them.  The average importance weight is an
// unbiased estimate of p(labels) only if the proposal's log probability is
// right, so comparing the two checks the proposal itself.
//
//   cargo run --release -p ferric --example dawid_skene

// Clippy flags the generated model constructor, which takes one argument per
// constant and observed variable.
#![allow(clippy::too_many_arguments)]

use ferric::SampleRng;
use ferric::distributions::{Categorical, Dirichlet, Distribution};
use ferric::make_model;
use rand::rngs::StdRng;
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
    const label_item[num_labels] : 0..num_items;
    const label_annotator[num_labels] : 0..num_annotators;

    let prevalence : Vec<f64> ~ Dirichlet::new(prevalence_prior(num_classes));
    let confusion[annotator of num_annotators, true_class of num_classes] : Vec<f64> ~
        Dirichlet::new(confusion_prior(num_classes, expected_correctness, concentration, true_class));
    let true_label[item of num_items] : 0..num_classes ~ Categorical::new(prevalence);
    let label[l of num_labels] : 0..num_classes ~ Categorical::new(
        confusion[label_annotator[l], true_label[label_item[l]]]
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

/// Labels for the model, and the true classes and parameters they were
/// simulated from.
pub struct Dataset {
    pub hyper: Hyperparameters,
    pub num_annotators: usize,
    pub num_items: usize,
    pub label_item: Vec<u64>,
    pub label_annotator: Vec<u64>,
    pub label: Vec<usize>,
    pub true_label: Vec<usize>,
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
            label: self.label.iter().map(|&label| Some(label as u64)).collect(),
        }
    }

    /// The labels as (item, annotator, label) triples.
    pub fn triples(&self) -> Vec<(usize, usize, usize)> {
        self.label_item
            .iter()
            .zip(&self.label_annotator)
            .zip(&self.label)
            .map(|((&item, &annotator), &label)| (item as usize, annotator as usize, label))
            .collect()
    }
}

/// Simulates a data set from the prior: prevalence and confusion, a true
/// class for every item, and labels from `labels_per_item` distinct
/// annotators per item.
pub fn simulate(
    seed: u64,
    hyper: Hyperparameters,
    num_annotators: usize,
    num_items: usize,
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

    let mut items = Vec::with_capacity(num_items);
    let mut true_label = Vec::with_capacity(num_items);
    for _ in 0..num_items {
        let truth = prevalence_dist.sample(&mut rng);
        true_label.push(truth);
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
        num_items,
        label_item,
        label_annotator,
        label,
        true_label,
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

fn softmax(log_probs: Vec<f64>) -> Vec<f64> {
    let max = log_probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    normalize(log_probs.into_iter().map(|lp| (lp - max).exp()).collect())
}

/// Runs the Dawid-Skene EM algorithm and returns, for each item, the
/// posterior over its true class at the final parameter estimate.
///
/// The algorithm starts from majority votes with add-one smoothing.  The E
/// step is Dawid and Skene's.  Their M step sets each probability to its
/// expected count divided by the row total (maximum likelihood), which is zero
/// for any label an annotator never gave.  Here the M step adds the prior's
/// pseudo-counts to the expected counts before dividing, so no probability is
/// ever zero and the model's priors are respected.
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

impl dawid_skene::Proposer<SampleRng> for DawidSkeneProposer {
    fn new(data: &dawid_skene::ObservedData) -> Self {
        let hyper = Hyperparameters {
            num_classes: data.num_classes as usize,
            expected_correctness: data.expected_correctness,
            concentration: data.concentration,
        };
        let num_annotators = data.num_annotators as usize;
        let num_items = data.num_items as usize;
        let labels = observed_triples(data);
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

    fn propose(&self, rng: &mut SampleRng) -> dawid_skene::Proposal {
        let k = self.hyper.num_classes;
        let mut log_prob = 0.0;

        let mut counts = self.initial_counts.clone();
        let mut true_label = Vec::with_capacity(self.labels_by_item.len());
        for (weights, item_labels) in self.em_assignments.iter().zip(&self.labels_by_item) {
            counts.add_item(weights, item_labels, -1.0);
            let dist = Categorical::new(softmax(counts.item_log_probs(item_labels))).unwrap();
            let class = dist.sample(rng);
            log_prob += <Categorical as Distribution<SampleRng>>::log_prob(&dist, &class);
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
        proposal.true_label = true_label
            .into_iter()
            .map(|class| Some(class as u64))
            .collect();
        proposal
    }
}

/// The observed labels as (item, annotator, label) triples.
fn observed_triples(data: &dawid_skene::ObservedData) -> Vec<(usize, usize, usize)> {
    data.label
        .iter()
        .enumerate()
        .filter_map(|(l, label)| {
            label.map(|label| {
                (
                    data.label_item[l] as usize,
                    data.label_annotator[l] as usize,
                    label as usize,
                )
            })
        })
        .collect()
}

/// P(true_label[item] = class | prevalence, confusion, the item's labels) for
/// every class.
pub fn item_class_probs(
    item_labels: &[(usize, usize)],
    prevalence: &[f64],
    confusion: &[Vec<Vec<f64>>],
) -> Vec<f64> {
    softmax(
        prevalence
            .iter()
            .enumerate()
            .map(|(class, p)| {
                p.ln()
                    + item_labels
                        .iter()
                        .map(|&(annotator, label)| confusion[annotator][class][label].ln())
                        .sum::<f64>()
            })
            .collect(),
    )
}

/// One sampler run on one data set.
pub struct Run {
    /// Log importance weight of each sample.
    pub log_weights: Vec<f64>,
    /// `class_probs[sample][item][class]` is P(true_label[item] = class)
    /// given that sample's prevalence and confusion.
    pub class_probs: Vec<Vec<Vec<f64>>>,
    pub seconds: f64,
}

impl Run {
    /// Estimate of P(true_label[item] = class | labels) for every item and
    /// class, from the first `n` samples.
    pub fn probs_at(&self, n: usize) -> Vec<Vec<f64>> {
        let n = n.min(self.log_weights.len());
        let log_weights = &self.log_weights[..n];
        let max = log_weights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = log_weights.iter().map(|lw| (lw - max).exp()).collect();
        let total: f64 = weights.iter().sum();
        let mut estimate = self.class_probs[0]
            .iter()
            .map(|probs| vec![0.0; probs.len()])
            .collect::<Vec<_>>();
        for (w, sample) in weights.iter().zip(&self.class_probs[..n]) {
            for (item_estimate, probs) in estimate.iter_mut().zip(sample) {
                for (e, p) in item_estimate.iter_mut().zip(probs) {
                    *e += w * p / total;
                }
            }
        }
        estimate
    }

    pub fn ess(&self) -> f64 {
        ferric::effective_sample_size(&self.log_weights)
    }
}

fn run_from(
    dataset: &Dataset,
    samples: impl Iterator<Item = (Vec<f64>, Vec<Vec<Vec<f64>>>, f64)>,
    started: Instant,
) -> Run {
    let by_item = labels_by_item(dataset.num_items, &dataset.triples());
    let mut log_weights = Vec::new();
    let mut class_probs = Vec::new();
    for (prevalence, confusion, log_weight) in samples {
        log_weights.push(log_weight);
        class_probs.push(
            by_item
                .iter()
                .map(|item_labels| item_class_probs(item_labels, &prevalence, &confusion))
                .collect(),
        );
    }
    Run {
        log_weights,
        class_probs,
        seconds: started.elapsed().as_secs_f64(),
    }
}

/// Likelihood weighting: latent variables from the prior, weighted by the
/// probability of the labels.
pub fn run_likelihood_weighting(dataset: &Dataset, num_samples: usize) -> Run {
    let started = Instant::now();
    let samples = dataset
        .model()
        .weighted_sample_iter()
        .take(num_samples)
        .map(|ws| (ws.sample.prevalence, ws.sample.confusion, ws.log_weight));
    run_from(dataset, samples, started)
}

/// Importance sampling with proposer `P`.
pub fn run_importance_sampling<P: dawid_skene::Proposer<SampleRng> + Send + Sync + 'static>(
    dataset: &Dataset,
    num_samples: usize,
) -> Run {
    let started = Instant::now();
    let samples = dataset
        .model()
        .importance_sampler::<P>()
        .take(num_samples)
        .map(|ws| (ws.sample.prevalence, ws.sample.confusion, ws.log_weight));
    run_from(dataset, samples, started)
}

/// Majority vote, made into probabilities by treating every annotator as
/// equally reliable at the prior's expected correctness: with a uniform prior
/// over classes, P(class) is proportional to expected_correctness for each
/// label that matches the class, and to the rest spread evenly over the other
/// classes for each label that doesn't.  The most probable class is the
/// majority vote.
pub fn majority_vote_probs(dataset: &Dataset) -> Vec<Vec<f64>> {
    let hyper = dataset.hyper;
    let k = hyper.num_classes;
    let log_right = hyper.expected_correctness.ln();
    let log_wrong = ((1.0 - hyper.expected_correctness) / (k - 1) as f64).ln();
    labels_by_item(dataset.num_items, &dataset.triples())
        .iter()
        .map(|item_labels| {
            softmax(
                (0..k)
                    .map(|class| {
                        item_labels
                            .iter()
                            .map(|&(_, label)| if label == class { log_right } else { log_wrong })
                            .sum()
                    })
                    .collect(),
            )
        })
        .collect()
}

/// The Dawid-Skene EM posterior over each item's true class.
pub fn em_probs(dataset: &Dataset) -> Vec<Vec<f64>> {
    dawid_skene_em(
        dataset.hyper,
        dataset.num_annotators,
        dataset.num_items,
        &dataset.triples(),
        50,
    )
}

/// How well one method's class probabilities fit the true classes,
/// averaged over items.
#[derive(Clone, Copy)]
pub struct Score {
    /// Mean log probability of the true class.
    pub log_score: f64,
    /// Mean probability of the true class.
    pub prob: f64,
    /// Share of items whose most probable class is the true class (ties
    /// count as wrong).
    pub accuracy: f64,
}

impl Score {
    pub fn new(class_probs: &[Vec<f64>], true_label: &[usize]) -> Self {
        let n = true_label.len() as f64;
        let mut score = Score {
            log_score: 0.0,
            prob: 0.0,
            accuracy: 0.0,
        };
        for (probs, &truth) in class_probs.iter().zip(true_label) {
            score.log_score += probs[truth].ln() / n;
            score.prob += probs[truth] / n;
            if probs
                .iter()
                .enumerate()
                .all(|(class, &p)| class == truth || p < probs[truth])
            {
                score.accuracy += 1.0 / n;
            }
        }
        score
    }
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// Mean and standard error of the mean.
fn mean_and_se(xs: &[f64]) -> (f64, f64) {
    let m = mean(xs);
    let n = xs.len() as f64;
    if xs.len() < 2 {
        return (m, 0.0);
    }
    let variance = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    (m, (variance / n).sqrt())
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

/// What a sampler's weighted samples say about the posterior and about
/// p(labels).
pub struct SamplerCheck {
    pub posterior: Posterior,
    pub ess: f64,
    /// Log of the average importance weight.  The average weight is an
    /// unbiased estimate of p(labels) when the proposal's log probability
    /// is right.
    pub log_mean_weight: f64,
    /// Standard error of the average weight, relative to the average.
    pub relative_se: f64,
}

impl SamplerCheck {
    /// The average importance weight divided by the exact p(labels), which
    /// should be 1 within a few `relative_se`.
    pub fn weight_ratio(&self, exact_log_evidence: f64) -> f64 {
        (self.log_mean_weight - exact_log_evidence).exp()
    }
}

fn summarize(
    num_classes: usize,
    samples: impl Iterator<Item = (Vec<u64>, Vec<f64>, f64)>,
) -> SamplerCheck {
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
                        .map(|z| if z[item] as usize == class { 1.0 } else { 0.0 })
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
    let n = log_weights.len() as f64;
    let max = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let log_mean_weight =
        max + (log_weights.iter().map(|lw| (lw - max).exp()).sum::<f64>() / n).ln();
    let ess = ferric::effective_sample_size(&log_weights);
    // The weights' variance over their squared mean is n / ESS - 1.
    let relative_se = ((n / ess - 1.0).max(0.0) / n).sqrt();
    SamplerCheck {
        posterior: Posterior {
            item_probs,
            prevalence,
        },
        ess,
        log_mean_weight,
        relative_se,
    }
}

/// Posterior summaries, ESS and average weight from likelihood weighting,
/// drawn on every core.
pub fn likelihood_weighting_posterior(dataset: &Dataset, num_samples: usize) -> SamplerCheck {
    let samples = dataset
        .model()
        .weighted_sample_iter()
        .parallelism(0)
        .take(num_samples)
        .map(|ws| (ws.sample.true_label, ws.sample.prevalence, ws.log_weight));
    summarize(dataset.hyper.num_classes, samples)
}

/// Posterior summaries, ESS and average weight from importance sampling with
/// proposer `P`, drawn on every core.
pub fn importance_sampling_posterior<
    P: dawid_skene::Proposer<SampleRng> + Send + Sync + 'static,
>(
    dataset: &Dataset,
    num_samples: usize,
) -> SamplerCheck {
    let samples = dataset
        .model()
        .importance_sampler::<P>()
        .parallelism(0)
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

/// The exact posterior and the exact log p(labels).
pub struct Exact {
    pub posterior: Posterior,
    pub log_evidence: f64,
}

/// Exact posterior and p(labels) by enumerating all K^I assignments of true
/// labels.
///
/// With prevalence and the confusion rows integrated out, p(true_label,
/// labels) is a product of Dirichlet-multinomial terms, and
/// E[prevalence | true_label] is the Dirichlet posterior mean.  p(labels) is
/// the sum of p(true_label, labels) over the assignments.
pub fn exact_posterior(dataset: &Dataset) -> Exact {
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
        let z: Vec<u64> = (0..n)
            .map(|_| {
                let class = rest % k as u64;
                rest /= k as u64;
                class
            })
            .collect();
        let mut class_counts = vec![0.0; k];
        for &class in &z {
            class_counts[class as usize] += 1.0;
        }
        let mut log_joint = log_dirichlet_multinomial(&prevalence_prior, &class_counts);
        let mut confusion_counts = vec![vec![vec![0.0; k]; k]; dataset.num_annotators];
        for &(item, annotator, label) in &triples {
            confusion_counts[annotator][z[item] as usize][label] += 1.0;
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
    // Every assignment has weight p(true_label, labels), so the average
    // weight times the number of assignments is p(labels).
    let summary = summarize(k, samples.into_iter());
    Exact {
        posterior: summary.posterior,
        log_evidence: summary.log_mean_weight + (total as f64).ln(),
    }
}

/// Sample counts at which the samplers are scored.
pub const CHECKPOINTS: [usize; 7] = [10, 30, 100, 300, 1_000, 3_000, 10_000];

/// Scores of one method on every simulated data set.
pub struct MethodScores {
    pub name: &'static str,
    /// `scores[seed][checkpoint]`.  Baselines have one checkpoint.
    pub scores: Vec<Vec<Score>>,
    /// ESS per data set (samplers only).
    pub ess: Vec<f64>,
    /// Seconds per data set.
    pub seconds: Vec<f64>,
}

impl MethodScores {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            scores: Vec::new(),
            ess: Vec::new(),
            seconds: Vec::new(),
        }
    }

    fn add_run(&mut self, run: &Run, checkpoints: &[usize], true_label: &[usize]) {
        self.scores.push(
            checkpoints
                .iter()
                .map(|&n| Score::new(&run.probs_at(n), true_label))
                .collect(),
        );
        self.ess.push(run.ess());
        self.seconds.push(run.seconds);
    }

    fn add_baseline(&mut self, probs: &[Vec<f64>], true_label: &[usize], started: Instant) {
        self.seconds.push(started.elapsed().as_secs_f64());
        self.scores.push(vec![Score::new(probs, true_label)]);
    }

    /// The index of the last checkpoint: the scores with every sample.
    pub fn last(&self) -> usize {
        self.scores[0].len() - 1
    }

    /// Mean and standard error over data sets of `stat` at checkpoint
    /// `index`.
    pub fn stat_at(&self, index: usize, stat: impl Fn(&Score) -> f64) -> (f64, f64) {
        let values: Vec<f64> = self.scores.iter().map(|s| stat(&s[index])).collect();
        mean_and_se(&values)
    }

    pub fn log_score_at(&self, index: usize) -> (f64, f64) {
        self.stat_at(index, |s| s.log_score)
    }
}

/// Results of [`evaluate`].
pub struct Evaluation {
    pub checkpoints: Vec<usize>,
    pub em_sweep: MethodScores,
    pub likelihood_weighting: MethodScores,
    pub em: MethodScores,
    pub majority_vote: MethodScores,
    pub num_labels: usize,
}

/// Simulates `num_seeds` data sets from the prior, runs importance sampling
/// with the EM sweep proposer and likelihood weighting for `num_samples`
/// samples on each, and scores them, Dawid-Skene EM and majority vote by the
/// probability they give each item's true class.
pub fn evaluate(
    num_seeds: u64,
    num_samples: usize,
    hyper: Hyperparameters,
    num_annotators: usize,
    num_items: usize,
    labels_per_item: usize,
) -> Evaluation {
    let checkpoints: Vec<usize> = CHECKPOINTS
        .iter()
        .copied()
        .filter(|&n| n < num_samples)
        .chain(std::iter::once(num_samples))
        .collect();
    let mut evaluation = Evaluation {
        checkpoints,
        em_sweep: MethodScores::new("IS, EM sweep"),
        likelihood_weighting: MethodScores::new("likelihood weighting"),
        em: MethodScores::new("Dawid-Skene EM"),
        majority_vote: MethodScores::new("majority vote"),
        num_labels: 0,
    };
    for seed in 0..num_seeds {
        let dataset = simulate(seed, hyper, num_annotators, num_items, labels_per_item);
        let truth = &dataset.true_label;
        evaluation.num_labels = dataset.label.len();
        evaluation.em_sweep.add_run(
            &run_importance_sampling::<DawidSkeneProposer>(&dataset, num_samples),
            &evaluation.checkpoints,
            truth,
        );
        evaluation.likelihood_weighting.add_run(
            &run_likelihood_weighting(&dataset, num_samples),
            &evaluation.checkpoints,
            truth,
        );
        let started = Instant::now();
        evaluation
            .em
            .add_baseline(&em_probs(&dataset), truth, started);
        let started = Instant::now();
        evaluation
            .majority_vote
            .add_baseline(&majority_vote_probs(&dataset), truth, started);
    }
    evaluation
}

impl Evaluation {
    /// Every method, the EM sweep first.
    pub fn methods(&self) -> [&MethodScores; 4] {
        [
            &self.em_sweep,
            &self.likelihood_weighting,
            &self.em,
            &self.majority_vote,
        ]
    }

    fn samplers(&self) -> [&MethodScores; 2] {
        [&self.em_sweep, &self.likelihood_weighting]
    }

    fn baselines(&self) -> [&MethodScores; 2] {
        [&self.em, &self.majority_vote]
    }

    /// Prints the scores, mean ± standard error over data sets.
    pub fn print(&self) {
        let num_seeds = self.em_sweep.scores.len();
        println!(
            "Mean log probability of the true class, averaged over items, mean ± standard error over {num_seeds} data sets ({} labels each)",
            self.num_labels
        );
        print!("  {:22}", "samples");
        for n in &self.checkpoints {
            print!(" {:>16}", n);
        }
        println!();
        for sampler in self.samplers() {
            print!("  {:22}", sampler.name);
            for index in 0..self.checkpoints.len() {
                let (m, se) = sampler.log_score_at(index);
                print!(" {:>16}", format!("{m:.4} ± {se:.4}"));
            }
            println!();
        }
        for baseline in self.baselines() {
            let (m, se) = baseline.log_score_at(0);
            println!("  {:22} {:>16}", baseline.name, format!("{m:.4} ± {se:.4}"));
        }

        println!();
        println!(
            "  {:22} {:>16} {:>16} {:>16} {:>10} {:>10} {:>9}",
            "", "log score", "P(true class)", "accuracy", "mean ESS", "min ESS", "seconds"
        );
        for method in self.methods() {
            let last = method.last();
            let cell = |stat: fn(&Score) -> f64| {
                let (m, se) = method.stat_at(last, stat);
                format!("{m:.4} ± {se:.4}")
            };
            let (mean_ess, min_ess) = if method.ess.is_empty() {
                (String::new(), String::new())
            } else {
                (
                    format!("{:.1}", mean(&method.ess)),
                    format!(
                        "{:.1}",
                        method.ess.iter().copied().fold(f64::INFINITY, f64::min)
                    ),
                )
            };
            println!(
                "  {:22} {:>16} {:>16} {:>16} {:>10} {:>10} {:>9.4}",
                method.name,
                cell(|s| s.log_score),
                cell(|s| s.prob),
                cell(|s| s.accuracy),
                mean_ess,
                min_ess,
                mean(&method.seconds)
            );
        }

        println!();
        for other in &self.methods()[1..] {
            let (log_score, log_se) = self.paired_difference(other, |s| s.log_score);
            let (accuracy, accuracy_se) = self.paired_difference(other, |s| s.accuracy);
            println!(
                "  IS, EM sweep minus {:22} log score {log_score:+.4} ± {log_se:.4}, accuracy {accuracy:+.4} ± {accuracy_se:.4} (paired over data sets)",
                other.name
            );
        }
    }

    /// Mean and standard error over data sets of the EM sweep's final `stat`
    /// minus `other`'s final `stat`.
    pub fn paired_difference(
        &self,
        other: &MethodScores,
        stat: impl Fn(&Score) -> f64,
    ) -> (f64, f64) {
        let (a, b) = (self.em_sweep.last(), other.last());
        let differences: Vec<f64> = self
            .em_sweep
            .scores
            .iter()
            .zip(&other.scores)
            .map(|(x, y)| stat(&x[a]) - stat(&y[b]))
            .collect();
        mean_and_se(&differences)
    }

    /// Writes the scores as CSV: method, samples, and the mean and standard
    /// error of the log score, the probability of the true class and the
    /// accuracy.  Baselines have samples 0.
    pub fn write_csv(&self, path: &std::path::Path) -> std::io::Result<()> {
        let mut out = String::from(
            "method,samples,log_score,log_score_se,prob,prob_se,accuracy,accuracy_se\n",
        );
        for method in self.methods() {
            for index in 0..=method.last() {
                let samples = if method.ess.is_empty() {
                    0
                } else {
                    self.checkpoints[index]
                };
                let (l, lse) = method.stat_at(index, |s| s.log_score);
                let (p, pse) = method.stat_at(index, |s| s.prob);
                let (a, ase) = method.stat_at(index, |s| s.accuracy);
                out += &format!("{},{samples},{l},{lse},{p},{pse},{a},{ase}\n", method.name);
            }
        }
        std::fs::write(path, out)
    }

    /// Writes an SVG plot with two panels, mean log probability of the true
    /// class and accuracy against the number of samples (log scale), with the
    /// baselines as dashed lines.
    pub fn write_svg(&self, path: &std::path::Path) -> std::io::Result<()> {
        let width = 1000.0;
        let height = 420.0;
        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" font-family=\"sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n"
        );
        svg += &format!(
            "<text x=\"{}\" y=\"20\" text-anchor=\"middle\" font-size=\"14\">Dawid-Skene: mean over {} simulated data sets ({} labels each)</text>\n",
            width / 2.0,
            self.em_sweep.scores.len(),
            self.num_labels
        );
        svg += &self.panel(20.0, "mean log probability of true class", |s| s.log_score);
        svg += &self.panel(width / 2.0 + 10.0, "accuracy", |s| s.accuracy);
        for (index, (method, color, dash)) in self.styled_methods().iter().enumerate() {
            let x = 20.0 + 200.0 * index as f64;
            svg += &format!(
                "<line x1=\"{x}\" y1=\"405\" x2=\"{}\" y2=\"405\" stroke=\"{color}\" stroke-width=\"2\" stroke-dasharray=\"{dash}\"/><text x=\"{}\" y=\"409\">{}</text>\n",
                x + 25.0,
                x + 30.0,
                method.name
            );
        }
        svg += "</svg>\n";
        std::fs::write(path, svg)
    }

    /// Every method with its line color and dash pattern.
    fn styled_methods(&self) -> [(&MethodScores, &'static str, &'static str); 4] {
        [
            (&self.em_sweep, "#1f77b4", ""),
            (&self.likelihood_weighting, "#d62728", ""),
            (&self.em, "#2ca02c", "6,4"),
            (&self.majority_vote, "#7f7f7f", "6,4"),
        ]
    }

    fn panel(&self, left: f64, title: &str, stat: fn(&Score) -> f64) -> String {
        let (plot_left, plot_top, plot_width, plot_height) = (left + 60.0, 50.0, 400.0, 290.0);
        let mut values = Vec::new();
        for method in self.methods() {
            for index in 0..=method.last() {
                let (m, se) = method.stat_at(index, stat);
                values.push(m - se);
                values.push(m + se);
            }
        }
        let mut low = values.iter().copied().fold(f64::INFINITY, f64::min);
        let mut high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pad = 0.05 * (high - low).max(1e-6);
        low -= pad;
        high += pad;
        let log_first = (*self.checkpoints.first().unwrap() as f64).log10();
        let log_last = (*self.checkpoints.last().unwrap() as f64).log10();
        let x = |n: usize| {
            plot_left
                + plot_width * ((n as f64).log10() - log_first) / (log_last - log_first).max(1e-9)
        };
        let y = |v: f64| plot_top + plot_height * (high - v) / (high - low);

        let mut svg = format!(
            "<rect x=\"{plot_left}\" y=\"{plot_top}\" width=\"{plot_width}\" height=\"{plot_height}\" fill=\"none\" stroke=\"#444\"/>\n<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">{title}</text>\n<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">samples</text>\n",
            plot_left + plot_width / 2.0,
            plot_top - 8.0,
            plot_left + plot_width / 2.0,
            plot_top + plot_height + 32.0
        );
        for &n in &self.checkpoints {
            svg += &format!(
                "<line x1=\"{0}\" y1=\"{1}\" x2=\"{0}\" y2=\"{2}\" stroke=\"#444\"/><text x=\"{0}\" y=\"{3}\" text-anchor=\"middle\">{n}</text>\n",
                x(n),
                plot_top + plot_height,
                plot_top + plot_height + 5.0,
                plot_top + plot_height + 17.0
            );
        }
        for tick in 0..=5 {
            let v = low + (high - low) * tick as f64 / 5.0;
            svg += &format!(
                "<line x1=\"{tick_x}\" y1=\"{tick_y}\" x2=\"{plot_left}\" y2=\"{tick_y}\" stroke=\"#444\"/><text x=\"{text_x}\" y=\"{text_y}\" text-anchor=\"end\">{v:.3}</text>\n",
                tick_x = plot_left - 5.0,
                tick_y = y(v),
                text_x = plot_left - 8.0,
                text_y = y(v) + 4.0
            );
        }
        for (method, color, dash) in self.styled_methods() {
            if method.ess.is_empty() {
                // A baseline: one dashed line across the plot.
                let v = y(method.stat_at(0, stat).0);
                svg += &format!(
                    "<line x1=\"{plot_left}\" y1=\"{v}\" x2=\"{}\" y2=\"{v}\" stroke=\"{color}\" stroke-width=\"2\" stroke-dasharray=\"{dash}\"/>\n",
                    plot_left + plot_width
                );
                continue;
            }
            let point = |i: usize, offset: f64| {
                let (m, se) = method.stat_at(i, stat);
                format!("{:.1},{:.1}", x(self.checkpoints[i]), y(m + offset * se))
            };
            let n = self.checkpoints.len();
            let band: Vec<String> = (0..n)
                .map(|i| point(i, 1.0))
                .chain((0..n).rev().map(|i| point(i, -1.0)))
                .collect();
            svg += &format!(
                "<polygon points=\"{}\" fill=\"{color}\" fill-opacity=\"0.2\" stroke=\"none\"/>\n",
                band.join(" ")
            );
            let line: Vec<String> = (0..n).map(|i| point(i, 0.0)).collect();
            svg += &format!(
                "<polyline points=\"{}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"2\"/>\n",
                line.join(" ")
            );
        }
        svg
    }
}

/// Runs the evaluation and writes its CSV and SVG files to `dir`.
pub fn evaluate_and_write(
    dir: &std::path::Path,
    num_seeds: u64,
    num_samples: usize,
    num_annotators: usize,
    num_items: usize,
    labels_per_item: usize,
) -> Evaluation {
    let evaluation = evaluate(
        num_seeds,
        num_samples,
        Hyperparameters::default(),
        num_annotators,
        num_items,
        labels_per_item,
    );
    evaluation.print();
    std::fs::create_dir_all(dir).unwrap();
    evaluation.write_csv(&dir.join("dawid_skene.csv")).unwrap();
    evaluation.write_svg(&dir.join("dawid_skene.svg")).unwrap();
    println!("\nWrote {}", dir.join("dawid_skene.svg").display());
    evaluation
}

fn main() {
    let hyper = Hyperparameters::default();
    // `cargo test` runs every example unoptimized to check that it works.
    // Unoptimized, the full run below takes minutes, so that check gets a
    // much smaller one.  Run with --release for the numbers.
    let smoke_test = cfg!(debug_assertions);

    // Small enough to enumerate: check both samplers, on every core, against
    // the exact posterior, and their average weight against the exact
    // p(labels).
    let small = simulate(7, hyper, 4, 10, 3);
    let num_samples = if smoke_test { 2_000 } else { 100_000 };
    let exact = exact_posterior(&small);
    println!(
        "Exact check: {} items, {} labels, {num_samples} samples",
        small.num_items,
        small.label.len()
    );
    for (name, check) in [
        (
            "likelihood weighting",
            likelihood_weighting_posterior(&small, num_samples),
        ),
        (
            "IS, EM sweep",
            importance_sampling_posterior::<DawidSkeneProposer>(&small, num_samples),
        ),
    ] {
        println!(
            "  {name:22} ESS {:9.1}   largest error in item class probabilities and prevalence means {:.4}   average weight / p(labels) {:.4} ± {:.4}",
            check.ess,
            check.posterior.max_abs_error(&exact.posterior),
            check.weight_ratio(exact.log_evidence),
            check.relative_se * check.weight_ratio(exact.log_evidence),
        );
    }

    // A quick version of the evaluation suite's run (which uses 100 data
    // sets): 10 simulated data sets of 100 items with 3 labels each.  It
    // samples on one thread, so its timings compare with Dawid-Skene EM's.
    println!();
    let (num_seeds, num_samples) = if smoke_test { (2, 300) } else { (10, 10_000) };
    evaluate_and_write(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/eval"),
        num_seeds,
        num_samples,
        10,
        100,
        3,
    );
}
