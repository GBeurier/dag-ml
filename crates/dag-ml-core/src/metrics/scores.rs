//! The scores that a run computes only when its selection names one, and that a reader computes
//! from the stored predictions. Each value follows scikit-learn; `bias`, `sep`, `rpd` and the
//! errors divided by a spread follow their definition. A score without a value, for example the
//! correlation of a constant, is not a number.

use std::collections::BTreeMap;

use super::{probability_score, total_sum_of_squares};

pub(crate) type Scores = BTreeMap<&'static str, f64>;

/// The rows of one prediction, target after target in each row.
#[derive(Clone, Copy, Debug)]
pub struct ScoredRows<'a> {
    pub truth: &'a [f64],
    /// The cells of `truth` that have a value; all of them when absent.
    pub mask: Option<&'a [bool]>,
    pub predicted: &'a [f64],
    pub width: usize,
    /// The classes of a classification, in the order of the probability columns.
    pub class_labels: Option<&'a [f64]>,
    /// The class probabilities of each row. One column is the probability of the second class.
    pub probabilities: &'a [f64],
}

impl ScoredRows<'_> {
    /// The scores beside `mse`, `rmse`, `mae`, `r2`, `accuracy`, `balanced_accuracy` and `f1`,
    /// which every run stores. The score of several targets is the mean of theirs. A score
    /// without a value is absent.
    pub fn further_scores(&self) -> BTreeMap<String, f64> {
        let width = self.width.max(1);
        let mut sums = Scores::new();
        for target in 0..width {
            let cells = (target..self.truth.len().min(self.predicted.len())).step_by(width);
            let cells = cells.filter(|cell| self.mask.is_none_or(|mask| mask[*cell]));
            let (truth, predicted): (Vec<_>, Vec<_>) = cells
                .map(|cell| (self.truth[cell], self.predicted[cell]))
                .unzip();
            let scores = match self.class_labels {
                Some(labels) => class_scores(&truth, &predicted, labels),
                None => regression_scores(&truth, &predicted),
            };
            for (name, score) in scores {
                *sums.entry(name).or_default() += score / width as f64;
            }
        }
        if width == 1 {
            sums.extend(self.probability_scores());
        }
        let defined = sums.into_iter().filter(|(_, score)| score.is_finite());
        defined.map(|(name, score)| (name.into(), score)).collect()
    }

    fn probability_scores(&self) -> Scores {
        let labels = self.class_labels.unwrap_or_default();
        let rows = self.truth.len();
        if rows == 0 || self.probabilities.is_empty() {
            return Scores::new();
        }
        let columns = self.probabilities.len() / rows;
        let full = self
            .probabilities
            .chunks(columns.max(1))
            .map(|row| match row {
                [second] if labels.len() == 2 => vec![1.0 - second, *second],
                _ => row.to_vec(),
            });
        let full = full.collect::<Vec<_>>();
        let known = |row: &usize| self.mask.is_none_or(|mask| mask[*row]);
        let paired = (0..rows.min(full.len())).filter(known);
        let paired = paired.map(|row| (full[row].as_slice(), self.truth[row]));
        let paired = paired.collect::<Vec<_>>();
        let score = |name| Some((name, probability_score(name, labels, &paired)?));
        ["roc_auc", "log_loss"]
            .into_iter()
            .filter_map(score)
            .collect()
    }
}

/// The scores of one numeric target.
pub(super) fn regression_scores(truth: &[f64], predicted: &[f64]) -> Scores {
    let count = truth.len() as f64;
    let errors: Vec<f64> = predicted.iter().zip(truth).map(|(p, t)| p - t).collect();
    let mean = |values: &mut dyn Iterator<Item = f64>| values.sum::<f64>() / count;
    let mse = mean(&mut errors.iter().map(|error| error * error));
    let mae = mean(&mut errors.iter().map(|error| error.abs()));
    let ratios = errors.iter().zip(truth);
    let mape = mean(&mut ratios.map(|(error, t)| error.abs() / t.abs().max(f64::EPSILON)));
    let deviation = (total_sum_of_squares(truth) / count).sqrt();
    let sep = (total_sum_of_squares(&errors) / count).sqrt();
    let mut sizes: Vec<f64> = errors.iter().map(|error| error.abs()).collect();
    sizes.sort_by(f64::total_cmp);
    let middle = |at: usize| sizes.get(at).copied().unwrap_or(f64::NAN);
    let range = truth.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - truth.iter().copied().fold(f64::INFINITY, f64::min);
    Scores::from([
        ("mape", mape),
        (
            "median_ae",
            (middle(sizes.len().saturating_sub(1) / 2) + middle(sizes.len() / 2)) / 2.0,
        ),
        ("max_error", middle(sizes.len().saturating_sub(1))),
        (
            "explained_variance",
            match (deviation == 0.0, sep == 0.0) {
                (true, exact) => f64::from(u8::from(exact)),
                _ => 1.0 - (sep / deviation).powi(2),
            },
        ),
        ("bias", mean(&mut errors.iter().copied())),
        ("sep", sep),
        ("rpd", deviation / sep),
        ("pearson_r", correlation(truth, predicted)),
        ("spearman_r", correlation(&ranks(truth), &ranks(predicted))),
        ("nrmse", mse.sqrt() / range),
        ("nmse", mse / deviation.powi(2)),
        ("nmae", mae / range),
        ("consistency", 1.0 - mse.sqrt() / deviation),
    ])
}

fn correlation(left: &[f64], right: &[f64]) -> f64 {
    let count = left.len() as f64;
    let means = [left, right].map(|values| values.iter().sum::<f64>() / count);
    let shared = left.iter().zip(right);
    let shared: f64 = shared.map(|(l, r)| (l - means[0]) * (r - means[1])).sum();
    let spread = total_sum_of_squares(left).sqrt() * total_sum_of_squares(right).sqrt();
    match spread == 0.0 {
        true => f64::NAN,
        false => (shared / spread).clamp(-1.0, 1.0),
    }
}

/// The rank of each value; equal values share the mean of their ranks.
fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|left, right| values[*left].total_cmp(&values[*right]));
    let mut ranks = vec![0.0; values.len()];
    let mut below = 0;
    for tied in order.chunk_by(|left, right| values[*left] == values[*right]) {
        let rank = below as f64 + (tied.len() + 1) as f64 / 2.0;
        tied.iter().for_each(|at| ranks[*at] = rank);
        below += tied.len();
    }
    ranks
}

#[derive(Default)]
struct ClassCount {
    hits: f64,
    support: f64,
    predicted: f64,
}

/// Scores use the observed and predicted classes. For specificity the model's
/// class order also says which class is negative, or whether to use the mean.
pub(super) fn class_scores(truth: &[f64], predicted: &[f64], labels: &[f64]) -> Scores {
    let mut classes = BTreeMap::<i64, ClassCount>::new();
    for (truth, predicted) in truth.iter().zip(predicted) {
        let (truth, predicted) = (truth.round() as i64, predicted.round() as i64);
        let class = classes.entry(truth).or_default();
        class.support += 1.0;
        class.hits += f64::from(u8::from(truth == predicted));
        classes.entry(predicted).or_default().predicted += 1.0;
    }
    let count = truth.len() as f64;
    let ratio = |part: f64, whole: f64| if whole == 0.0 { 0.0 } else { part / whole };
    let mean = |score: &dyn Fn(&ClassCount) -> f64| {
        classes.values().map(score).sum::<f64>() / classes.len() as f64
    };
    let weighted = |score: &dyn Fn(&ClassCount) -> f64| {
        let scores = classes.values().map(|class| class.support * score(class));
        scores.sum::<f64>() / count
    };
    let precision = |class: &ClassCount| ratio(class.hits, class.predicted);
    let recall = |class: &ClassCount| ratio(class.hits, class.support);
    let f1 = |class: &ClassCount| ratio(2.0 * class.hits, class.support + class.predicted);
    let jaccard =
        |class: &ClassCount| ratio(class.hits, class.support + class.predicted - class.hits);
    let specificity = |class: &ClassCount| {
        let others = count - class.support;
        ratio(others - (class.predicted - class.hits), others)
    };
    let hits: f64 = classes.values().map(|class| class.hits).sum();
    let accuracy = hits / count;
    let products = |left: fn(&ClassCount) -> f64, right: fn(&ClassCount) -> f64| {
        classes
            .values()
            .map(|class| left(class) * right(class))
            .sum::<f64>()
    };
    let chance = products(|class| class.support, |class| class.predicted);
    let spread = |of: fn(&ClassCount) -> f64| count * count - products(of, of);
    let spread = (spread(|class| class.support) * spread(|class| class.predicted)).sqrt();
    let specificity = match labels {
        [first, _] => classes.get(&(first.round() as i64)).map_or(0., recall),
        [] | [_] if classes.len() == 2 => recall(classes.first_key_value().unwrap().1),
        _ => mean(&specificity),
    };
    Scores::from([
        ("precision", weighted(&precision)),
        ("precision_micro", accuracy),
        ("precision_macro", mean(&precision)),
        ("recall", accuracy),
        ("recall_micro", accuracy),
        ("recall_macro", mean(&recall)),
        ("f1_micro", accuracy),
        ("f1_macro", mean(&f1)),
        ("specificity", specificity),
        ("matthews_corrcoef", ratio(hits * count - chance, spread)),
        (
            "cohen_kappa",
            (hits * count - chance) / (count * count - chance),
        ),
        ("jaccard", weighted(&jaccard)),
        ("hamming_loss", 1.0 - accuracy),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows<'a>(truth: &'a [f64], predicted: &'a [f64], width: usize) -> ScoredRows<'a> {
        ScoredRows {
            truth,
            mask: None,
            predicted,
            width,
            class_labels: None,
            probabilities: &[],
        }
    }

    #[test]
    fn several_targets_have_the_mean_of_their_scores_over_their_observed_cells() {
        // Errors: 1 and 3 for the first target, 2 for the only known cell of the second one.
        let all = ScoredRows {
            mask: Some(&[true, true, true, false]),
            ..rows(&[1.0, 10.0, 2.0, 0.0], &[2.0, 12.0, 5.0, 7.0], 2)
        };
        let scores = all.further_scores();
        assert_eq!(scores["bias"], (2.0 + 2.0) / 2.0);
        assert_eq!(scores["max_error"], (3.0 + 2.0) / 2.0);
        // One cell has no correlation, so the two targets have no mean of it.
        assert!(!scores.contains_key("pearson_r"));
    }

    #[test]
    fn a_score_without_a_value_is_absent() {
        let scores = rows(&[1.0, 2.0], &[2.0, 3.0], 1).further_scores();
        // The errors are equal, so they have no dispersion to divide by.
        assert_eq!(scores["sep"], 0.0);
        assert!(!scores.contains_key("rpd"));
        let constant = rows(&[0.1, 0.1, 0.1], &[1.0, 2.0, 3.0], 1).further_scores();
        for name in ["pearson_r", "spearman_r", "nrmse", "nmse", "consistency"] {
            assert!(!constant.contains_key(name), "{name}");
        }
        assert_eq!(constant["rpd"], 0.0);
    }

    #[test]
    fn probabilities_give_their_scores_and_labels_alone_do_not() {
        let labels = ScoredRows {
            class_labels: Some(&[0.0, 1.0]),
            ..rows(&[0.0, 0.0, 1.0], &[0.0, 1.0, 1.0], 1)
        };
        assert!(!labels.further_scores().contains_key("roc_auc"));
        // The row of class 1 ranks above one of the two others and ties with the second.
        let one_column = ScoredRows {
            probabilities: &[0.2, 0.7, 0.7],
            ..labels
        };
        assert_eq!(one_column.further_scores()["roc_auc"], 0.75);
        let both = ScoredRows {
            probabilities: &[0.8, 0.2, 0.3, 0.7, 0.3, 0.7],
            ..labels
        };
        assert_eq!(both.further_scores()["roc_auc"], 0.75);
        let loss = -(0.8_f64.ln() + 0.3_f64.ln() + 0.7_f64.ln()) / 3.0;
        assert!((both.further_scores()["log_loss"] - loss).abs() < 1e-15);
    }

    #[test]
    fn specificity_follows_the_declared_negative_class() {
        let mut stored = rows(&[10., 10.], &[10., 10.], 1);
        stored.class_labels = Some(&[10., 2.]);
        assert_eq!(stored.further_scores()["specificity"], 1.);
        stored.class_labels = Some(&[2., 10.]);
        assert_eq!(stored.further_scores()["specificity"], 0.);
    }

    #[test]
    fn a_declared_third_class_makes_the_specificity_a_mean() {
        // Class 0 keeps 1 of its 2 rows. Class 1 keeps both of its rows.
        let (truth, predicted) = ([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(class_scores(&truth, &predicted, &[])["specificity"], 0.5);
        assert_eq!(
            class_scores(&truth, &predicted, &[0., 1., 2.])["specificity"],
            0.75
        );
    }
}
