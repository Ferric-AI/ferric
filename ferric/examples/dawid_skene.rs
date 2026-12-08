// Copyright 2022 The Ferric AI Project Developers
// Dawid-Skene annotator model, with likelihood weighting and importance
// sampling compared on simulated crowd labels.
//
// Reference:
//   A. P. Dawid and A. M. Skene (1979).  Maximum Likelihood Estimation of
//   Observer Error-Rates Using the EM Algorithm.  Journal of the Royal
//   Statistical Society, Series C (Applied Statistics), 28(1), 20-28.
//   https://doi.org/10.2307/2346806
//
// Dawid and Skene fit the model by maximum likelihood with EM.  This example
// uses the Bayesian form with Dirichlet priors and the weakly informative
// hyperparameters suggested in the data coding models chapter of the Stan
// User's Guide:
//   https://mc-stan.org/docs/2_33/stan-users-guide/data-coding-models.html
//
// Model overview:
// - prevalence ~ Dirichlet(3, ..., 3) is the share of items in each class.
// - confusion[annotator, true_class] is the annotator's distribution over the
//   labels they give an item whose true class is `true_class`.  Its prior is
//   Dirichlet with 2.5 * K on the correct label and 1 elsewhere, so annotators
//   are a priori better than chance.
// - true_label[item] ~ Categorical(prevalence).
// - label[l] ~ Categorical(confusion[label_annotator[l], true_label[label_item[l]]]).
//   Each label is one (item, annotator, class) triple, so annotators can label
//   any subset of items, and an annotator may label an item more than once.
//
// Inference:
// - Likelihood weighting draws every latent variable from its prior and
//   weights by the probability of all the labels.  Its effective sample size
//   (ESS) collapses as the number of labels grows.
// - Importance sampling uses DawidSkeneProposer.  new() runs the Dawid-Skene
//   EM algorithm once on the observed labels, giving each item a soft
//   assignment r[item] over its true class.  propose() then visits the items
//   in order and draws each true_label from its collapsed conditional, with
//   prevalence and confusion integrated out, given the classes already
//   proposed for earlier items and the EM soft assignments of later items.
//   Finally it draws prevalence and each confusion row from their exact
//   Dirichlet conditionals given the proposed true labels.  Because those
//   conditionals are exact, the importance weight reduces to
//   p(true_label, labels) / q(true_label), so only how well the sweep over
//   items matches the posterior over true labels limits the ESS.
//
// The small run enumerates every assignment of true labels to compute the
// exact posterior, so both samplers can be checked against it.  The larger run
// is too big to enumerate and is compared with the simulated truth.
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

/// Prior pseudo-counts on the prevalence vector.
pub const PREVALENCE_PRIOR: f64 = 3.0;

/// Dirichlet prior on one confusion row: 2.5 * K on the correct label and 1
/// on every other label.
pub fn confusion_prior(num_classes: u64, true_class: u64) -> Vec<f64> {
    let k = num_classes as usize;
    (0..k)
        .map(|label| {
            if label as u64 == true_class {
                2.5 * k as f64
            } else {
                1.0
            }
        })
        .collect()
}

make_model! {
    name dawid_skene;
    use ferric::distributions::Categorical;
    use ferric::distributions::Dirichlet;
    use super::confusion_prior;
    use super::PREVALENCE_PRIOR;

    const num_classes : u64;
    const num_annotators : u64;
    const num_items : u64;
    const num_labels : u64;
    const label_item : Vec<u64>;
    const label_annotator : Vec<u64>;

    let prevalence : Vec<f64> ~ Dirichlet::new(vec![PREVALENCE_PRIOR; num_classes as usize]);
    let confusion[annotator of num_annotators, true_class of num_classes] : Vec<f64> ~
        Dirichlet::new(confusion_prior(num_classes, true_class));
    let true_label[item of num_items] : usize ~ Categorical::new(prevalence.clone());
    let label[l of num_labels] : usize ~ Categorical::new(
        confusion[label_annotator[l as usize], true_label[label_item[l as usize]] as u64].clone()
    );

    observe label;
    query prevalence;
    query true_label;
}

/// A set of crowd labels together with the simulated truth.
pub struct Dataset {
    pub num_classes: usize,
    pub num_annotators: usize,
    pub num_items: usize,
    pub label_item: Vec<u64>,
    pub label_annotator: Vec<u64>,
    pub label: Vec<usize>,
    pub true_label: Vec<usize>,
    pub true_prevalence: Vec<f64>,
}

impl Dataset {
    pub fn model(&self) -> dawid_skene::Model {
        dawid_skene::Model {
            num_classes: self.num_classes as u64,
            num_annotators: self.num_annotators as u64,
            num_items: self.num_items as u64,
            num_labels: self.label.len() as u64,
            label_item: self.label_item.clone(),
            label_annotator: self.label_annotator.clone(),
            label: self.label.iter().map(|&label| Some(label)).collect(),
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

    /// Share of items in each class under the simulated truth.
    pub fn true_class_shares(&self) -> Vec<f64> {
        let mut shares = vec![0.0; self.num_classes];
        for &class in &self.true_label {
            shares[class] += 1.0 / self.num_items as f64;
        }
        shares
    }

    /// Accuracy of the smoothed majority vote (ties go to the lowest class).
    pub fn majority_vote_accuracy(&self) -> f64 {
        let probs = vote_probabilities(self.num_classes, self.num_items, &self.triples());
        point_accuracy(&probs, &self.true_label)
    }

    /// Accuracy of the Dawid-Skene EM point estimate.
    pub fn em_accuracy(&self) -> f64 {
        let probs = dawid_skene_em(
            self.num_classes,
            self.num_annotators,
            self.num_items,
            &self.triples(),
            50,
        );
        point_accuracy(&probs, &self.true_label)
    }
}

/// Fraction of items whose most probable class is the truth.
pub fn point_accuracy(item_probs: &[Vec<f64>], truth: &[usize]) -> f64 {
    let correct = item_probs
        .iter()
        .zip(truth)
        .filter(|(probs, truth)| argmax(probs) == **truth)
        .count();
    correct as f64 / truth.len() as f64
}

/// Simulates `labels_per_item` labels for every item, each from a distinct
/// annotator chosen uniformly.  Annotator accuracies are spread evenly over
/// `accuracy_range`; an annotator's errors are uniform over the wrong labels.
pub fn simulate(
    seed: u64,
    num_classes: usize,
    num_annotators: usize,
    num_items: usize,
    labels_per_item: usize,
    accuracy_range: (f64, f64),
) -> Dataset {
    assert!(labels_per_item <= num_annotators);
    let mut rng = StdRng::seed_from_u64(seed);
    let true_prevalence = Dirichlet::new(vec![PREVALENCE_PRIOR; num_classes])
        .unwrap()
        .sample(&mut rng);
    let prevalence_dist = Categorical::new(true_prevalence.clone()).unwrap();
    let accuracy: Vec<f64> = (0..num_annotators)
        .map(|annotator| {
            let t = if num_annotators > 1 {
                annotator as f64 / (num_annotators - 1) as f64
            } else {
                0.5
            };
            accuracy_range.0 + t * (accuracy_range.1 - accuracy_range.0)
        })
        .collect();

    let mut label_item = Vec::new();
    let mut label_annotator = Vec::new();
    let mut label = Vec::new();
    let mut true_label = Vec::with_capacity(num_items);
    for item in 0..num_items {
        let truth = prevalence_dist.sample(&mut rng);
        true_label.push(truth);
        let mut annotators: Vec<usize> = (0..num_annotators).collect();
        for slot in 0..labels_per_item {
            let pick = rng.gen_range(slot..num_annotators);
            annotators.swap(slot, pick);
            let annotator = annotators[slot];
            let given = if rng.r#gen::<f64>() < accuracy[annotator] {
                truth
            } else {
                let wrong = rng.gen_range(0..num_classes - 1);
                if wrong >= truth { wrong + 1 } else { wrong }
            };
            label_item.push(item as u64);
            label_annotator.push(annotator as u64);
            label.push(given);
        }
    }

    Dataset {
        num_classes,
        num_annotators,
        num_items,
        label_item,
        label_annotator,
        label,
        true_label,
        true_prevalence,
    }
}

/// Per-item class probabilities from a majority vote with add-one smoothing.
fn vote_probabilities(
    num_classes: usize,
    num_items: usize,
    labels: &[(usize, usize, usize)],
) -> Vec<Vec<f64>> {
    let mut votes = vec![vec![1.0; num_classes]; num_items];
    for &(item, _, label) in labels {
        votes[item][label] += 1.0;
    }
    votes.into_iter().map(normalize).collect()
}

fn normalize(mut xs: Vec<f64>) -> Vec<f64> {
    let total: f64 = xs.iter().sum();
    for x in xs.iter_mut() {
        *x /= total;
    }
    xs
}

/// Runs the Dawid-Skene EM algorithm and returns, for each item, the
/// posterior over its true class at the final parameter estimate.
///
/// The algorithm starts from smoothed majority votes.  The M step uses the
/// posterior mean of the Dirichlet priors given the expected counts, so no
/// probability is ever exactly zero.
pub fn dawid_skene_em(
    num_classes: usize,
    num_annotators: usize,
    num_items: usize,
    labels: &[(usize, usize, usize)],
    iterations: usize,
) -> Vec<Vec<f64>> {
    let mut responsibilities = vote_probabilities(num_classes, num_items, labels);
    for _ in 0..iterations {
        let mut prevalence = vec![PREVALENCE_PRIOR; num_classes];
        for item_probs in &responsibilities {
            for (class, p) in item_probs.iter().enumerate() {
                prevalence[class] += p;
            }
        }
        let prevalence = normalize(prevalence);

        let mut confusion: Vec<Vec<Vec<f64>>> = (0..num_annotators)
            .map(|_| {
                (0..num_classes)
                    .map(|class| confusion_prior(num_classes as u64, class as u64))
                    .collect()
            })
            .collect();
        for &(item, annotator, label) in labels {
            for class in 0..num_classes {
                confusion[annotator][class][label] += responsibilities[item][class];
            }
        }
        let confusion: Vec<Vec<Vec<f64>>> = confusion
            .into_iter()
            .map(|rows| rows.into_iter().map(normalize).collect())
            .collect();

        let mut log_probs: Vec<Vec<f64>> = (0..num_items)
            .map(|_| prevalence.iter().map(|p| p.ln()).collect())
            .collect();
        for &(item, annotator, label) in labels {
            for class in 0..num_classes {
                log_probs[item][class] += confusion[annotator][class][label].ln();
            }
        }
        responsibilities = log_probs.into_iter().map(softmax).collect();
    }
    responsibilities
}

fn softmax(log_probs: Vec<f64>) -> Vec<f64> {
    let max = log_probs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    normalize(log_probs.into_iter().map(|lp| (lp - max).exp()).collect())
}

/// Collects the observed labels as (item, annotator, label) triples.
fn observed_triples(data: &dawid_skene::ObservedData) -> Vec<(usize, usize, usize)> {
    data.label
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
        .collect()
}

/// Dirichlet pseudo-counts for the prevalence vector and every confusion row.
#[derive(Clone)]
struct Counts {
    prevalence: Vec<f64>,
    confusion: Vec<Vec<Vec<f64>>>,
}

impl Counts {
    fn prior(num_classes: usize, num_annotators: usize) -> Self {
        Self {
            prevalence: vec![PREVALENCE_PRIOR; num_classes],
            confusion: (0..num_annotators)
                .map(|_| {
                    (0..num_classes)
                        .map(|class| confusion_prior(num_classes as u64, class as u64))
                        .collect()
                })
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
    /// each class for an item with the given labels.
    fn item_log_probs(&self, item_labels: &[(usize, usize)]) -> Vec<f64> {
        let total: f64 = self.prevalence.iter().sum();
        (0..self.prevalence.len())
            .map(|class| {
                let mut lp = (self.prevalence[class] / total).ln();
                for &(annotator, label) in item_labels {
                    let row = &self.confusion[annotator][class];
                    lp += (row[label] / row.iter().sum::<f64>()).ln();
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
    num_classes: usize,
    labels_by_item: Vec<Vec<(usize, usize)>>,
    em_assignments: Vec<Vec<f64>>,
    /// Prior plus the EM soft counts of every item: the counts at the start
    /// of each sweep.
    initial_counts: Counts,
}

impl dawid_skene::Proposer<ThreadRng> for DawidSkeneProposer {
    fn new(data: &dawid_skene::ObservedData) -> Self {
        let num_classes = data.num_classes as usize;
        let num_annotators = data.num_annotators as usize;
        let num_items = data.num_items as usize;
        let labels = observed_triples(data);
        let em_assignments = dawid_skene_em(num_classes, num_annotators, num_items, &labels, 50);
        let mut labels_by_item = vec![Vec::new(); num_items];
        for &(item, annotator, label) in &labels {
            labels_by_item[item].push((annotator, label));
        }
        let mut initial_counts = Counts::prior(num_classes, num_annotators);
        for (weights, item_labels) in em_assignments.iter().zip(&labels_by_item) {
            initial_counts.add_item(weights, item_labels, 1.0);
        }
        Self {
            num_classes,
            labels_by_item,
            em_assignments,
            initial_counts,
        }
    }

    fn propose(&mut self, rng: &mut ThreadRng) -> dawid_skene::Proposal {
        let k = self.num_classes;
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

        // After the sweep the counts are exactly the Dirichlet posterior
        // parameters given the proposed true labels, up to rounding from
        // adding and removing the soft counts, so rebuild them exactly.
        let mut exact = Counts::prior(k, counts.confusion.len());
        for (class, item_labels) in true_label.iter().zip(&self.labels_by_item) {
            exact.add_item(&one_hot(k, *class), item_labels, 1.0);
        }

        let prevalence_dist = Dirichlet::new(exact.prevalence).unwrap();
        let prevalence = prevalence_dist.sample(rng);
        log_prob += <Dirichlet as Distribution<ThreadRng>>::log_prob(&prevalence_dist, &prevalence);

        let mut confusion = Vec::with_capacity(exact.confusion.len());
        for rows in exact.confusion {
            let mut annotator_rows = Vec::with_capacity(k);
            for row_counts in rows {
                let dist = Dirichlet::new(row_counts).unwrap();
                let row = dist.sample(rng);
                log_prob += <Dirichlet as Distribution<ThreadRng>>::log_prob(&dist, &row);
                annotator_rows.push(Some(row));
            }
            confusion.push(annotator_rows);
        }

        let mut proposal = dawid_skene::Proposal::new(log_prob);
        proposal.prevalence = Some(prevalence);
        proposal.confusion = confusion;
        proposal.true_label = true_label.into_iter().map(Some).collect();
        proposal
    }
}

/// Posterior summaries from one sampler run or from exact enumeration.
pub struct Posterior {
    /// `item_probs[item][class]` is P(true_label[item] = class | labels).
    pub item_probs: Vec<Vec<f64>>,
    /// Posterior mean of the prevalence vector.
    pub prevalence: Vec<f64>,
    /// Effective sample size and number of samples (equal for exact).
    pub ess: f64,
    pub num_samples: usize,
    pub seconds: f64,
}

impl Posterior {
    /// Fraction of items whose most probable class is the simulated truth.
    pub fn accuracy(&self, truth: &[usize]) -> f64 {
        point_accuracy(&self.item_probs, truth)
    }

    /// Largest absolute difference from `other` over item probabilities and
    /// prevalence means.
    pub fn max_abs_error(&self, other: &Posterior) -> f64 {
        let items = self
            .item_probs
            .iter()
            .flatten()
            .zip(other.item_probs.iter().flatten())
            .map(|(a, b)| (a - b).abs());
        let prevalence = self
            .prevalence
            .iter()
            .zip(&other.prevalence)
            .map(|(a, b)| (a - b).abs());
        items.chain(prevalence).fold(0.0, f64::max)
    }
}

fn argmax(xs: &[f64]) -> usize {
    xs.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

fn summarize(
    num_classes: usize,
    samples: impl Iterator<Item = (Vec<usize>, Vec<f64>, f64)>,
    started: Instant,
) -> Posterior {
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
    Posterior {
        item_probs,
        prevalence,
        ess: ferric::effective_sample_size(&log_weights),
        num_samples: log_weights.len(),
        seconds: started.elapsed().as_secs_f64(),
    }
}

/// Likelihood weighting: latent variables from the prior, weighted by the
/// probability of the labels.
pub fn run_likelihood_weighting(dataset: &Dataset, num_samples: usize) -> Posterior {
    let started = Instant::now();
    let model = dataset.model();
    let samples = model
        .weighted_sample_iter()
        .take(num_samples)
        .map(|ws| (ws.sample.true_label, ws.sample.prevalence, ws.log_weight));
    summarize(dataset.num_classes, samples, started)
}

/// Importance sampling with [`DawidSkeneProposer`].
pub fn run_importance_sampling(dataset: &Dataset, num_samples: usize) -> Posterior {
    let started = Instant::now();
    let model = dataset.model();
    let samples = model
        .importance_sampler::<DawidSkeneProposer>()
        .take(num_samples)
        .map(|ws| (ws.sample.true_label, ws.sample.prevalence, ws.log_weight));
    summarize(dataset.num_classes, samples, started)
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
    let started = Instant::now();
    let k = dataset.num_classes;
    let n = dataset.num_items;
    let total = (k as u64)
        .checked_pow(n as u32)
        .filter(|&total| total <= 20_000_000)
        .expect("too many assignments to enumerate");
    let prevalence_prior = vec![PREVALENCE_PRIOR; k];
    let confusion_priors: Vec<Vec<f64>> = (0..k)
        .map(|class| confusion_prior(k as u64, class as u64))
        .collect();

    let mut z = vec![0usize; n];
    let mut log_joint = Vec::with_capacity(total as usize);
    let mut assignments = Vec::with_capacity(total as usize);
    for index in 0..total {
        let mut rest = index;
        for slot in z.iter_mut() {
            *slot = (rest % k as u64) as usize;
            rest /= k as u64;
        }
        let mut class_counts = vec![0.0; k];
        for &class in &z {
            class_counts[class] += 1.0;
        }
        let mut lp = log_dirichlet_multinomial(&prevalence_prior, &class_counts);
        let mut confusion_counts = vec![vec![vec![0.0; k]; k]; dataset.num_annotators];
        for ((&item, &annotator), &label) in dataset
            .label_item
            .iter()
            .zip(&dataset.label_annotator)
            .zip(&dataset.label)
        {
            confusion_counts[annotator as usize][z[item as usize]][label] += 1.0;
        }
        for rows in &confusion_counts {
            for (class, counts) in rows.iter().enumerate() {
                lp += log_dirichlet_multinomial(&confusion_priors[class], counts);
            }
        }
        log_joint.push(lp);
        assignments.push(z.clone());
    }

    let samples = assignments.into_iter().zip(log_joint).map(|(z, lp)| {
        let mut posterior_mean = vec![PREVALENCE_PRIOR; k];
        for &class in &z {
            posterior_mean[class] += 1.0;
        }
        (z, normalize(posterior_mean), lp)
    });
    let mut posterior = summarize(k, samples, started);
    posterior.ess = total as f64;
    posterior
}

fn print_row(name: &str, posterior: &Posterior, truth: &Dataset, exact: Option<&Posterior>) {
    let prevalence = format_vec(&posterior.prevalence);
    let error = exact.map_or(String::from("      -"), |exact| {
        format!("{:7.4}", posterior.max_abs_error(exact))
    });
    println!(
        "  {name:22} ESS {:>9.1} / {:<8} accuracy {:5.3}  max error {error}  prevalence [{prevalence}]  {:6.2}s",
        posterior.ess,
        posterior.num_samples,
        posterior.accuracy(&truth.true_label),
        posterior.seconds,
    );
}

fn format_vec(xs: &[f64]) -> String {
    xs.iter()
        .map(|x| format!("{x:.3}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn print_dataset(name: &str, dataset: &Dataset) {
    println!(
        "{name}: {} classes, {} annotators, {} items, {} labels",
        dataset.num_classes,
        dataset.num_annotators,
        dataset.num_items,
        dataset.label.len()
    );
    println!(
        "  simulated prevalence [{}], class shares of the items [{}]",
        format_vec(&dataset.true_prevalence),
        format_vec(&dataset.true_class_shares())
    );
    println!(
        "  accuracy of majority vote {:.3}, of the Dawid-Skene EM point estimate {:.3}",
        dataset.majority_vote_accuracy(),
        dataset.em_accuracy()
    );
}

fn main() {
    let num_samples = 100_000;

    let small = simulate(7, 3, 4, 10, 3, (0.55, 0.85));
    print_dataset("Small run (exact posterior by enumeration)", &small);
    let exact = exact_posterior(&small);
    print_row("exact", &exact, &small, None);
    print_row(
        "likelihood weighting",
        &run_likelihood_weighting(&small, num_samples),
        &small,
        Some(&exact),
    );
    print_row(
        "importance sampling",
        &run_importance_sampling(&small, num_samples),
        &small,
        Some(&exact),
    );

    println!();
    let large = simulate(11, 3, 10, 200, 3, (0.55, 0.85));
    print_dataset("Larger run (compared with the simulated truth)", &large);
    print_row(
        "likelihood weighting",
        &run_likelihood_weighting(&large, num_samples),
        &large,
        None,
    );
    print_row(
        "importance sampling",
        &run_importance_sampling(&large, num_samples),
        &large,
        None,
    );
}
