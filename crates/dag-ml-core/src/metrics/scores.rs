//! The scorer: one definition of each metric, for the selection, the stored scores, the predictions
//! of a user, the reports and the charts. Each value follows scikit-learn where it has the metric;
//! `bias`, `sep`, the ratios and the errors divided by a spread follow their definition.

use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::BTreeMap;

use super::{probability_score, HostMetric, RegressionMetricKind};

/// Why a score has no value. The text is for people.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Undefined(pub String);

/// Every reason that this crate gives for a score without a value. A class that the model never
/// predicts has a precision of 0 in the means over the classes, as in scikit-learn.
pub mod reason {
    pub const NO_ROW: &str = "no row has a measured value";
    pub const CONSTANT_TRUTH: &str = "all the measured values are equal";
    pub const CONSTANT_COLUMN: &str = "all the measured values or all the predictions are equal";
    pub const EQUAL_ERRORS: &str = "all the errors are equal, so they have no dispersion";
    pub const NO_ERROR: &str = "the predictions are exact, so there is no error to divide by";
    pub const NO_SCALE: &str =
        "the training samples have no standard deviation of this target to divide by";
    pub const ONE_CLASS: &str = "only one class is measured, or predicted";
    pub const NO_NEGATIVE: &str = "no row has the negative class";
    pub const NO_PROBABILITIES: &str = "the model gives no probabilities of the classes";
    pub const UNKNOWN_CLASS: &str = "a measured class has no probability";
    pub const TOO_LARGE: &str = "its value is too large for a number";
}

fn undefined<T>(reason: &str) -> Result<T, Undefined> {
    Err(Undefined(reason.into()))
}

/// The rows of one prediction, target after target in each row.
#[derive(Clone, Copy, Debug)]
pub struct ScoredRows<'a> {
    pub truth: &'a [f64],
    /// The cells of `truth` that have a value; all of them when absent.
    pub mask: Option<&'a [bool]>,
    pub predicted: &'a [f64],
    pub width: usize,
    /// The classes of each target in the training rows, in order. With two of them, the first one
    /// is the negative class. Without this list, `class_labels` has them.
    pub classes: Option<&'a [Vec<f64>]>,
    /// The classes of a classification, in the order of the probability columns.
    pub class_labels: Option<&'a [f64]>,
    /// The class probabilities of each row. One column is the probability of the second class.
    pub probabilities: &'a [f64],
    /// The divisor of each target for `rmse_scaled`, from [`target_scales`].
    pub scales: Option<&'a [f64]>,
}

impl ScoredRows<'_> {
    /// The score of one target (`Some`) or of all of them together (`None`), which is the mean of
    /// theirs. A target without a score leaves the mean without a value: the targets that count
    /// never change silently.
    pub fn score(
        &self,
        metric: RegressionMetricKind,
        target: Option<usize>,
    ) -> Result<f64, Undefined> {
        Scorer::new(*self).score(metric, target)
    }

    /// [`Self::score`] for several metrics and targets, in one reading of the rows.
    pub fn scores(
        &self,
        asked: &[(RegressionMetricKind, Option<usize>)],
    ) -> Vec<Result<f64, Undefined>> {
        let scorer = Scorer::new(*self);
        let scores = asked.iter();
        let scores = scores.map(|(metric, target)| scorer.score(*metric, *target));
        scores.collect()
    }

    /// The score of a metric of the host. All the targets together give it the rows in which each
    /// target has a measured value.
    pub fn score_by(
        &self,
        metric: &dyn HostMetric,
        target: Option<usize>,
    ) -> Result<f64, Undefined> {
        Scorer::new(*self).score_by(metric, target)
    }
}

/// The population standard deviation of the measured values of each target: the divisors of
/// `rmse_scaled`. They come from the training samples that the run declares, before any candidate.
/// A target with fewer than two values, or with equal ones, has 0, and then no scaled score.
pub fn target_scales(truth: &[f64], mask: Option<&[bool]>, width: usize) -> Vec<f64> {
    let column = |target| Column::new(truth, truth, mask, width, target);
    let scales = (0..width).map(|target| {
        let values = column(target).truth;
        match values.is_empty() {
            true => 0.0,
            false => (Sums::of(values.iter().copied()).spread / values.len() as f64).sqrt(),
        }
    });
    scales.collect()
}

/// The classes of each target among these measured values, in order.
pub(crate) fn target_classes(truth: &[f64], mask: Option<&[bool]>, width: usize) -> Vec<Vec<f64>> {
    let classes = (0..width).map(|target| {
        let mut values = Column::new(truth, truth, mask, width, target)
            .truth
            .into_owned();
        values.sort_by(f64::total_cmp);
        values.dedup();
        values
    });
    classes.collect()
}

/// The mean of the scores of the targets.
pub(crate) fn mean_of_targets(scores: &[Result<f64, Undefined>]) -> Result<f64, Undefined> {
    let mut sum = 0.0;
    for (target, score) in scores.iter().enumerate() {
        match score {
            Ok(score) => sum += score,
            Err(reason) if scores.len() == 1 => return Err(reason.clone()),
            Err(Undefined(reason)) => {
                return Err(Undefined(format!("target {}: {reason}", target + 1)))
            }
        }
    }
    finite(sum / scores.len() as f64)
}

fn finite(score: f64) -> Result<f64, Undefined> {
    match score.is_finite() {
        true => Ok(score),
        false => undefined(reason::TOO_LARGE),
    }
}

/// The rows of one target that have a measured value.
struct Column<'a> {
    truth: Cow<'a, [f64]>,
    predicted: Cow<'a, [f64]>,
    /// What several metrics need is computed once, when the first one asks for it.
    measured: OnceCell<Sums>,
    errors: OnceCell<Sums>,
    classes: OnceCell<Classes>,
}

impl<'a> Column<'a> {
    fn new(
        truth: &'a [f64],
        predicted: &'a [f64],
        mask: Option<&[bool]>,
        width: usize,
        target: usize,
    ) -> Self {
        let known = |cell: &usize| mask.is_none_or(|mask| mask[*cell]);
        let read = |values: &'a [f64]| match (width, mask) {
            (1, None) => Cow::Borrowed(values),
            _ => {
                let cells = (target..values.len()).step_by(width).filter(known);
                Cow::Owned(cells.map(|cell| values[cell]).collect())
            }
        };
        Self {
            truth: read(truth),
            predicted: read(predicted),
            measured: OnceCell::new(),
            errors: OnceCell::new(),
            classes: OnceCell::new(),
        }
    }
}

/// The rows of each target, read once for all the scores of a report.
pub(crate) struct Scorer<'a> {
    rows: ScoredRows<'a>,
    columns: Vec<Column<'a>>,
}

impl<'a> Scorer<'a> {
    pub(crate) fn new(rows: ScoredRows<'a>) -> Self {
        let column =
            |target| Column::new(rows.truth, rows.predicted, rows.mask, rows.width, target);
        Self {
            rows,
            columns: (0..rows.width).map(column).collect(),
        }
    }

    pub(crate) fn each_target(&self, metric: RegressionMetricKind) -> Vec<Result<f64, Undefined>> {
        let targets = 0..self.columns.len();
        targets
            .map(|target| self.of_target(metric, target))
            .collect()
    }

    fn score(&self, metric: RegressionMetricKind, target: Option<usize>) -> Result<f64, Undefined> {
        match target {
            Some(target) => self.of_target(metric, target),
            None => mean_of_targets(&self.each_target(metric)),
        }
    }

    fn of_target(&self, metric: RegressionMetricKind, target: usize) -> Result<f64, Undefined> {
        let column = &self.columns[target];
        if column.truth.is_empty() {
            return undefined(reason::NO_ROW);
        }
        if metric.needs_probabilities() {
            return self.probability(metric);
        }
        if metric.is_regression() {
            let scale = self
                .rows
                .scales
                .and_then(|scales| scales.get(target).copied());
            return column.score(metric, scale).and_then(finite);
        }
        let classes = column
            .classes
            .get_or_init(|| Classes::count(&column.truth, &column.predicted));
        let learned = self.rows.classes.map(|classes| &classes[target][..]);
        let learned = learned.or(self.rows.class_labels);
        classes.score(metric, learned.unwrap_or_default())
    }

    pub(crate) fn score_by(
        &self,
        metric: &dyn HostMetric,
        target: Option<usize>,
    ) -> Result<f64, Undefined> {
        let ScoredRows {
            truth,
            mask,
            predicted,
            width,
            ..
        } = self.rows;
        let (truth, predicted, width) = match (target, mask) {
            (Some(target), _) => {
                let column = &self.columns[target];
                (column.truth.clone(), column.predicted.clone(), 1)
            }
            (None, None) => (Cow::Borrowed(truth), Cow::Borrowed(predicted), width),
            (None, Some(mask)) => {
                let rows = truth.chunks(width).zip(predicted.chunks(width));
                let rows = rows.zip(mask.chunks(width));
                let known = rows.filter(|(_, mask)| mask.iter().all(|known| *known));
                let (truth, predicted): (Vec<_>, Vec<_>) = known.map(|(row, _)| row).unzip();
                (truth.concat().into(), predicted.concat().into(), width)
            }
        };
        if truth.is_empty() {
            return undefined(reason::NO_ROW);
        }
        match metric.score(&truth, &predicted, width) {
            Ok(score) if score.is_finite() => Ok(score),
            Ok(score) => Err(Undefined(format!("`{}` gives {score}", metric.name()))),
            Err(message) => Err(Undefined(message)),
        }
    }

    fn probability(&self, metric: RegressionMetricKind) -> Result<f64, Undefined> {
        let ScoredRows {
            truth,
            mask,
            probabilities,
            ..
        } = self.rows;
        let labels = self.rows.class_labels.unwrap_or_default();
        let columns = probabilities.len() / truth.len();
        if columns == 0 || self.rows.width != 1 {
            return undefined(reason::NO_PROBABILITIES);
        }
        let both;
        let (cells, columns) = if columns == 1 && labels.len() == 2 {
            let pairs = probabilities
                .iter()
                .flat_map(|second| [1.0 - second, *second]);
            both = pairs.collect::<Vec<_>>();
            (both.as_slice(), 2)
        } else {
            (probabilities, columns)
        };
        let rows = cells.chunks(columns).zip(truth).enumerate();
        let rows = rows.filter(|(row, _)| mask.is_none_or(|mask| mask[*row]));
        let rows = rows
            .map(|(_, (row, class))| (row, *class))
            .collect::<Vec<_>>();
        probability_score(metric.name(), labels, &rows).ok_or_else(|| {
            let one_class = rows.iter().all(|row| row.1 == rows[0].1);
            let reason = match one_class && metric == RegressionMetricKind::RocAuc {
                true => reason::ONE_CLASS,
                false => reason::UNKNOWN_CLASS,
            };
            Undefined(reason.into())
        })
    }
}

/// The sums over the measured values of a target, or over its errors.
struct Sums {
    sum: f64,
    squares: f64,
    absolute: f64,
    smallest: f64,
    largest: f64,
    /// The sum of squares around the mean. It is exactly zero for equal values, whose rounded
    /// mean can differ from them, as with 0.1.
    spread: f64,
}

impl Sums {
    fn of(values: impl Iterator<Item = f64> + Clone) -> Self {
        let mut all = Self {
            sum: 0.0,
            squares: 0.0,
            absolute: 0.0,
            smallest: f64::INFINITY,
            largest: f64::NEG_INFINITY,
            spread: 0.0,
        };
        let first = values.clone().next();
        let (mut count, mut equal) = (0.0, true);
        for value in values.clone() {
            count += 1.0;
            equal &= Some(value) == first;
            all.sum += value;
            all.squares += value * value;
            all.absolute += value.abs();
            all.smallest = all.smallest.min(value);
            all.largest = all.largest.max(value);
        }
        if !equal {
            let mean = all.sum / count;
            let squares = values.map(|value| (value - mean) * (value - mean));
            all.spread = squares.sum();
        }
        all
    }
}

impl Column<'_> {
    /// The score of a numeric target, over at least one row.
    fn score(&self, metric: RegressionMetricKind, scale: Option<f64>) -> Result<f64, Undefined> {
        use RegressionMetricKind::*;
        let (truth, predicted) = (&self.truth[..], &self.predicted[..]);
        let count = truth.len() as f64;
        let each_error = || predicted.iter().zip(truth).map(|(p, t)| p - t);
        let errors = || self.errors.get_or_init(|| Sums::of(each_error()));
        let measured = || {
            let values = truth.iter().copied();
            self.measured.get_or_init(|| Sums::of(values))
        };
        let mse = || errors().squares / count;
        let rmse = || mse().sqrt();
        let mae = || errors().absolute / count;
        let deviation = || (measured().spread / count).sqrt();
        let sep = || (errors().spread / count).sqrt();
        let range = || measured().largest - measured().smallest;
        let over = |value: f64, divisor: f64, reason: &str| match divisor == 0.0 {
            true => undefined(reason),
            false => Ok(value / divisor),
        };
        let constant = reason::CONSTANT_TRUTH;
        Ok(match metric {
            Mse => mse(),
            Rmse => rmse(),
            RmseScaled => over(rmse(), scale.unwrap_or(0.0), reason::NO_SCALE)?,
            Mae => mae(),
            R2 => 1.0 - over(errors().squares, measured().spread, constant)?,
            Mape => {
                let ratios = each_error().zip(truth);
                let ratios = ratios.map(|(error, t)| error.abs() / t.abs().max(f64::EPSILON));
                ratios.sum::<f64>() / count
            }
            MedianAe => quantile(&sorted(each_error().map(f64::abs)), 0.5),
            MaxError => errors().largest.max(-errors().smallest),
            ExplainedVariance => 1.0 - over(sep(), deviation(), constant)?.powi(2),
            Bias => errors().sum / count,
            Sep => sep(),
            Rpd => over(deviation(), sep(), reason::EQUAL_ERRORS)?,
            RpdRmse => over(deviation(), rmse(), reason::NO_ERROR)?,
            Rpiq => {
                let truth = sorted(truth.iter().copied());
                let spread = quantile(&truth, 0.75) - quantile(&truth, 0.25);
                over(spread, rmse(), reason::NO_ERROR)?
            }
            PearsonR => correlation(truth, predicted, measured())?,
            SpearmanR => {
                let (truth, predicted) = (ranks(truth), ranks(predicted));
                correlation(&truth, &predicted, &Sums::of(truth.iter().copied()))?
            }
            Nrmse => over(rmse(), range(), constant)?,
            Nmse => over(mse(), deviation().powi(2), constant)?,
            Nmae => over(mae(), range(), constant)?,
            Consistency => 1.0 - over(rmse(), deviation(), constant)?,
            _ => unreachable!("`{}` scores classes", metric.name()),
        })
    }
}

fn sorted(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut values = values.collect::<Vec<_>>();
    values.sort_by(f64::total_cmp);
    values
}

/// Linear interpolation at the place `(n - 1) * part` of sorted values.
fn quantile(sorted: &[f64], part: f64) -> f64 {
    let place = (sorted.len() - 1) as f64 * part;
    let (low, high) = (
        sorted[place.floor() as usize],
        sorted[place.ceil() as usize],
    );
    low + (high - low) * place.fract()
}

fn correlation(left: &[f64], right: &[f64], of_left: &Sums) -> Result<f64, Undefined> {
    let of_right = Sums::of(right.iter().copied());
    let spread = of_left.spread.sqrt() * of_right.spread.sqrt();
    if spread == 0.0 {
        return undefined(reason::CONSTANT_COLUMN);
    }
    let count = left.len() as f64;
    let means = [of_left.sum / count, of_right.sum / count];
    let shared = left.iter().zip(right);
    let shared: f64 = shared.map(|(l, r)| (l - means[0]) * (r - means[1])).sum();
    Ok((shared / spread).clamp(-1.0, 1.0))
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

/// The observed and predicted classes of one target.
struct Classes {
    counts: BTreeMap<i64, ClassCount>,
    rows: f64,
}

impl Classes {
    fn count(truth: &[f64], predicted: &[f64]) -> Self {
        let mut counts = BTreeMap::<i64, ClassCount>::new();
        for (truth, predicted) in truth.iter().zip(predicted) {
            let (truth, predicted) = (truth.round() as i64, predicted.round() as i64);
            let class = counts.entry(truth).or_default();
            class.support += 1.0;
            class.hits += f64::from(u8::from(truth == predicted));
            counts.entry(predicted).or_default().predicted += 1.0;
        }
        Self {
            counts,
            rows: truth.len() as f64,
        }
    }

    /// `labels` are the classes of the training rows: with two of them, the first one is the negative class.
    fn score(&self, metric: RegressionMetricKind, labels: &[f64]) -> Result<f64, Undefined> {
        use RegressionMetricKind::*;
        let classes = || self.counts.values();
        // The convention of scikit-learn for one class of a mean: it has no case, so no success.
        let ratio = |part: f64, whole: f64| if whole == 0.0 { 0.0 } else { part / whole };
        let mean = |score: &dyn Fn(&ClassCount) -> f64| {
            classes().map(score).sum::<f64>() / self.counts.len() as f64
        };
        let weighted = |score: &dyn Fn(&ClassCount) -> f64| {
            let scores = classes().map(|class| class.support * score(class));
            scores.sum::<f64>() / self.rows
        };
        let precision = |class: &ClassCount| ratio(class.hits, class.predicted);
        let recall = |class: &ClassCount| ratio(class.hits, class.support);
        let f1 = |class: &ClassCount| ratio(2.0 * class.hits, class.support + class.predicted);
        let jaccard =
            |class: &ClassCount| ratio(class.hits, class.support + class.predicted - class.hits);
        let products = |left: fn(&ClassCount) -> f64, right: fn(&ClassCount) -> f64| {
            classes()
                .map(|class| left(class) * right(class))
                .sum::<f64>()
        };
        let hits: f64 = classes().map(|class| class.hits).sum();
        let accuracy = hits / self.rows;
        let squared = self.rows * self.rows;
        let chance = || products(|class| class.support, |class| class.predicted);
        let agreement = |divisor: f64| match divisor == 0.0 {
            true => undefined(reason::ONE_CLASS),
            false => Ok((hits * self.rows - chance()) / divisor),
        };
        Ok(match metric {
            Accuracy | PrecisionMicro | Recall | RecallMicro | F1Micro => accuracy,
            HammingLoss => 1.0 - accuracy,
            BalancedAccuracy => {
                let observed = classes().filter(|class| class.support > 0.0);
                let recalls = observed.map(recall).collect::<Vec<_>>();
                recalls.iter().sum::<f64>() / recalls.len() as f64
            }
            F1 => weighted(&f1),
            Precision => weighted(&precision),
            PrecisionMacro => mean(&precision),
            RecallMacro => mean(&recall),
            F1Macro => mean(&f1),
            Jaccard => weighted(&jaccard),
            Specificity => self.specificity(labels)?,
            MatthewsCorrcoef => {
                let spread = |of: fn(&ClassCount) -> f64| squared - products(of, of);
                let spread = spread(|class| class.support) * spread(|class| class.predicted);
                agreement(spread.sqrt())?
            }
            CohenKappa => agreement(squared - chance())?,
            _ => unreachable!("`{}` scores numbers", metric.name()),
        })
    }

    /// The recall of the negative class. Three classes or more have the mean of each class against
    /// the others.
    fn specificity(&self, labels: &[f64]) -> Result<f64, Undefined> {
        let negative = match labels {
            [first, _] => Some(first.round() as i64),
            [] | [_] if self.counts.len() == 2 => self.counts.keys().next().copied(),
            _ => None,
        };
        if let Some(negative) = negative {
            let class = self.counts.get(&negative);
            return match class.filter(|class| class.support > 0.0) {
                Some(class) => Ok(class.hits / class.support),
                None => undefined(reason::NO_NEGATIVE),
            };
        }
        let mut sum = 0.0;
        for class in self.counts.values() {
            let others = self.rows - class.support;
            if others == 0.0 {
                return undefined(reason::ONE_CLASS);
            }
            sum += (others - (class.predicted - class.hits)) / others;
        }
        Ok(sum / self.counts.len() as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::selection::MetricObjective;
    use RegressionMetricKind::*;

    fn rows<'a>(truth: &'a [f64], predicted: &'a [f64], width: usize) -> ScoredRows<'a> {
        ScoredRows {
            truth,
            mask: None,
            predicted,
            width,
            classes: None,
            class_labels: None,
            probabilities: &[],
            scales: None,
        }
    }

    fn close(score: Result<f64, Undefined>, expected: f64) {
        let score = score.unwrap();
        assert!((score - expected).abs() < 1e-12, "{score} {expected}");
    }

    fn absent(score: Result<f64, Undefined>, reason: &str) {
        assert_eq!(score, Err(Undefined(reason.into())));
    }

    #[test]
    fn several_targets_have_the_mean_of_their_scores_over_their_observed_cells() {
        // Errors: 1 and 3 for the first target, 2 for the only known cell of the second one.
        let all = ScoredRows {
            mask: Some(&[true, true, true, false]),
            ..rows(&[1.0, 10.0, 2.0, 0.0], &[2.0, 12.0, 5.0, 7.0], 2)
        };
        close(all.score(Bias, None), (2.0 + 2.0) / 2.0);
        close(all.score(MaxError, None), (3.0 + 2.0) / 2.0);
        close(all.score(MaxError, Some(0)), 3.0);
        // One cell has no correlation, so the two targets have no mean of it.
        close(all.score(PearsonR, Some(0)), 1.0);
        let reason = format!("target 2: {}", reason::CONSTANT_COLUMN);
        absent(all.score(PearsonR, None), &reason);
        // A target that no row measures has no score, and no mean leaves it out.
        let first = ScoredRows {
            mask: Some(&[true, false, true, false]),
            ..all
        };
        close(first.score(Mae, Some(0)), 2.0);
        absent(first.score(Mae, Some(1)), reason::NO_ROW);
        assert!(first.score(Mae, None).is_err());
    }

    #[test]
    fn several_scores_of_the_same_rows_are_those_of_each_question() {
        // Errors 1, 3 and -1 for the first target, 2 and 0 for the second one.
        let all = ScoredRows {
            mask: Some(&[true, true, true, false, true, true]),
            scales: Some(&[2.0, 4.0]),
            ..rows(
                &[1.0, 10.0, 2.0, 0.0, 6.0, 14.0],
                &[2.0, 12.0, 5.0, 7.0, 5.0, 14.0],
                2,
            )
        };
        let asked = [
            (Bias, Some(0)),
            (Mse, Some(1)),
            (Mae, None),
            (Rmse, Some(1)),
        ];
        let scores = all.scores(&asked);
        let expected = [1.0, 2.0, (5.0 / 3.0 + 1.0) / 2.0, 2.0_f64.sqrt()];
        for (score, expected) in scores.into_iter().zip(expected) {
            close(score, expected);
        }
        let numbers = RegressionMetricKind::for_task(false);
        let asked =
            numbers.flat_map(|metric| [None, Some(0), Some(1)].map(|target| (metric, target)));
        let asked = asked.collect::<Vec<_>>();
        for ((metric, target), score) in asked.iter().zip(all.scores(&asked)) {
            assert_eq!(score, all.score(*metric, *target), "{metric:?} {target:?}");
        }
    }

    #[test]
    fn the_ratios_of_an_error_follow_their_definition() {
        // Errors 1, -1, 1, -1: no bias, and RMSE = SEP = 1. The quartiles of 1, 2, 3, 4 are at the
        // places 0.75 and 2.25: 1.75 and 3.25.
        let even = rows(&[1.0, 2.0, 3.0, 4.0], &[2.0, 1.0, 4.0, 3.0], 1);
        close(even.score(Bias, None), 0.0);
        close(even.score(Rpiq, None), 1.5);
        close(even.score(Rpd, None), 1.25_f64.sqrt());
        close(even.score(RpdRmse, None), 1.25_f64.sqrt());
        // Errors 3, 1, 3, 1: the bias is 2, the SEP 1 and the RMSE the root of 5.
        let biased = rows(&[1.0, 2.0, 3.0, 4.0], &[4.0, 3.0, 6.0, 5.0], 1);
        close(biased.score(Bias, None), 2.0);
        close(biased.score(Sep, None), 1.0);
        close(biased.score(Rpd, None), 1.25_f64.sqrt());
        close(biased.score(RpdRmse, None), 0.5);
        close(biased.score(Rpiq, None), 1.5 / 5.0_f64.sqrt());
    }

    #[test]
    fn the_scale_of_each_target_decides_which_model_is_the_best() {
        let truth = [0.0, 0.0];
        let scaled = |errors: &[f64], scales: &[f64]| {
            let rows = ScoredRows {
                scales: Some(scales),
                ..rows(&truth, errors, 2)
            };
            rows.score(RmseScaled, None)
        };
        let (first, second) = ([0.0, 10.0], [6.0, 6.0]);
        close(scaled(&first, &[1.0, 10.0]), 0.5);
        close(scaled(&second, &[1.0, 10.0]), 3.3);
        close(scaled(&first, &[10.0, 1.0]), 5.0);
        close(scaled(&second, &[10.0, 1.0]), 3.3);
        // Without the scale of a target, the targets together have no score. The others stay.
        let partial = ScoredRows {
            scales: Some(&[2.0, 0.0]),
            ..rows(&truth, &second, 2)
        };
        close(partial.score(RmseScaled, Some(0)), 3.0);
        absent(partial.score(RmseScaled, Some(1)), reason::NO_SCALE);
        assert!(partial.score(RmseScaled, None).is_err());
        close(partial.score(Rmse, None), 6.0);
        absent(
            rows(&[1.0], &[2.0], 1).score(RmseScaled, None),
            reason::NO_SCALE,
        );
    }

    #[test]
    fn the_scales_are_the_deviations_of_the_measured_values() {
        // 2, 4, 6 have the variance 8 / 3. The second target has one value, the third equal ones.
        let truth = [2.0, 5.0, 7.0, 4.0, 0.0, 7.0, 6.0, 0.0, 7.0];
        let mask = [true, true, true, true, false, true, true, false, true];
        let scales = target_scales(&truth, Some(&mask), 3);
        assert!((scales[0] - (8.0_f64 / 3.0).sqrt()).abs() < 1e-12);
        assert_eq!(scales[1..], [0.0, 0.0]);
        assert_eq!(target_scales(&[], None, 1), [0.0]);
    }

    #[test]
    fn the_error_of_all_the_rows_is_not_the_mean_of_the_errors_of_the_folds() {
        // A fold of 90 rows with errors of 1, and one of 10 rows with errors of 5.
        let truth = vec![0.0; 100];
        let predicted = [vec![1.0; 90], vec![5.0; 10]].concat();
        let pooled = rows(&truth, &predicted, 1).score(Rmse, None);
        close(pooled, 3.4_f64.sqrt());
        let fold = |range: std::ops::Range<usize>| {
            let fold = rows(&truth[range.clone()], &predicted[range], 1);
            fold.score(Rmse, None).unwrap()
        };
        let folds = [fold(0..90), fold(90..100)];
        assert_eq!((folds[0] + folds[1]) / 2.0, 3.0);
        assert!((folds[0] * 0.9 + folds[1] * 0.1 - 1.4).abs() < 1e-12);
    }

    #[test]
    fn a_score_without_a_value_says_why() {
        // The errors are equal, so they have no dispersion to divide by.
        let equal = rows(&[1.0, 2.0], &[2.0, 3.0], 1);
        close(equal.score(Sep, None), 0.0);
        absent(equal.score(Rpd, None), reason::EQUAL_ERRORS);
        close(equal.score(RpdRmse, None), 0.5);
        let constant = rows(&[0.1, 0.1, 0.1], &[1.0, 2.0, 3.0], 1);
        for metric in [R2, ExplainedVariance, Nrmse, Nmse, Nmae, Consistency] {
            absent(constant.score(metric, None), reason::CONSTANT_TRUTH);
        }
        for metric in [PearsonR, SpearmanR] {
            absent(constant.score(metric, None), reason::CONSTANT_COLUMN);
        }
        close(constant.score(Rpd, None), 0.0);
        // Exact predictions of a constant have no R2 of 1 by convention.
        let exact = rows(&[2.0, 2.0], &[2.0, 2.0], 1);
        absent(exact.score(R2, None), reason::CONSTANT_TRUTH);
        absent(exact.score(ExplainedVariance, None), reason::CONSTANT_TRUTH);
        for metric in [RpdRmse, Rpiq] {
            absent(exact.score(metric, None), reason::NO_ERROR);
        }
        close(exact.score(Rmse, None), 0.0);
        let huge = rows(&[0.0], &[1e300], 1);
        absent(huge.score(Mse, None), reason::TOO_LARGE);
        absent(rows(&[], &[], 1).score(Rmse, None), reason::NO_ROW);
    }

    #[test]
    fn one_observed_class_has_an_accuracy_and_no_agreement_beyond_chance() {
        let one = ScoredRows {
            class_labels: Some(&[0.0, 1.0]),
            probabilities: &[0.7, 0.8],
            ..rows(&[1.0, 1.0], &[1.0, 1.0], 1)
        };
        for metric in [Accuracy, BalancedAccuracy, F1, F1Macro, PrecisionMacro] {
            close(one.score(metric, None), 1.0);
        }
        for metric in [MatthewsCorrcoef, CohenKappa, RocAuc] {
            absent(one.score(metric, None), reason::ONE_CLASS);
        }
        absent(one.score(Specificity, None), reason::NO_NEGATIVE);
        close(one.score(LogLoss, None), -(0.7_f64 * 0.8).ln() / 2.0);
    }

    #[test]
    fn probabilities_give_their_scores_and_labels_alone_do_not() {
        let labels = ScoredRows {
            class_labels: Some(&[0.0, 1.0]),
            ..rows(&[0.0, 0.0, 1.0], &[0.0, 1.0, 1.0], 1)
        };
        absent(labels.score(RocAuc, None), reason::NO_PROBABILITIES);
        // The row of class 1 ranks above one of the two others and ties with the second.
        let one_column = ScoredRows {
            probabilities: &[0.2, 0.7, 0.7],
            ..labels
        };
        close(one_column.score(RocAuc, None), 0.75);
        let both = ScoredRows {
            probabilities: &[0.8, 0.2, 0.3, 0.7, 0.3, 0.7],
            ..labels
        };
        close(both.score(RocAuc, None), 0.75);
        let loss = -(0.8_f64.ln() + 0.3_f64.ln() + 0.7_f64.ln()) / 3.0;
        close(both.score(LogLoss, None), loss);
        // A row without a measured class has no part in it.
        let masked = ScoredRows {
            mask: Some(&[true, false, true]),
            ..both
        };
        close(masked.score(RocAuc, None), 1.0);
        let unknown = ScoredRows {
            class_labels: Some(&[0.0, 2.0]),
            ..both
        };
        absent(unknown.score(LogLoss, None), reason::UNKNOWN_CLASS);
    }

    #[test]
    fn specificity_follows_the_declared_negative_class() {
        let mut stored = rows(&[10., 10.], &[10., 10.], 1);
        stored.class_labels = Some(&[10., 2.]);
        close(stored.score(Specificity, None), 1.0);
        stored.class_labels = Some(&[2., 10.]);
        absent(stored.score(Specificity, None), reason::NO_NEGATIVE);
    }

    #[test]
    fn a_declared_third_class_makes_the_specificity_a_mean() {
        // Class 0 keeps 1 of its 2 rows. Class 1 keeps both of its rows.
        let mut stored = rows(&[0.0, 0.0, 1.0, 1.0], &[0.0, 1.0, 1.0, 1.0], 1);
        close(stored.score(Specificity, None), 0.5);
        stored.class_labels = Some(&[0., 1., 2.]);
        close(stored.score(Specificity, None), 0.75);
    }

    /// A class that only the test has is a declared one, and no score of the cross-validation reads
    /// it: the negative class is the first of the two classes of the training rows.
    #[test]
    fn a_class_that_no_training_row_has_does_not_choose_the_model() {
        let truth = [0.0, 0.0, 1.0, 1.0];
        for (answers, among_three, alone) in
            [([0.0; 4], 0.5, 1.0), ([0.0, 1.0, 1.0, 1.0], 0.75, 0.5)]
        {
            let declared = ScoredRows {
                class_labels: Some(&[0.0, 1.0, 2.0]),
                ..rows(&truth, &answers, 1)
            };
            close(declared.score(Specificity, None), among_three);
            let learned = ScoredRows {
                classes: Some(&[vec![0.0, 1.0]]),
                ..declared
            };
            close(learned.score(Specificity, None), alone);
        }
        // The same class is the negative one in a fold without the other class.
        let one = ScoredRows {
            classes: Some(&[vec![0.0, 1.0]]),
            ..rows(&[0.0, 0.0], &[0.0, 0.0], 1)
        };
        close(one.score(Specificity, None), 1.0);
    }

    /// The model learned the classes 0 and 1. The row of the class 2 is a mistake for each
    /// decision, as scikit-learn counts it with the classes of both lists.
    #[test]
    fn a_class_that_the_model_never_saw_is_wrong_and_has_no_probability() {
        let test = ScoredRows {
            classes: Some(&[vec![0.0, 1.0]]),
            class_labels: Some(&[0.0, 1.0]),
            probabilities: &[0.9, 0.1, 0.2, 0.8, 0.4, 0.6],
            ..rows(&[0.0, 1.0, 2.0], &[0.0, 1.0, 1.0], 1)
        };
        // The precisions of the classes are 1, 1/2 and 0, their recalls 1, 1 and 0.
        for (metric, expected) in [
            (Accuracy, 2.0 / 3.0),
            (BalancedAccuracy, 2.0 / 3.0),
            (Recall, 2.0 / 3.0),
            (RecallMacro, 2.0 / 3.0),
            (Precision, 0.5),
            (PrecisionMacro, 0.5),
            (F1, 5.0 / 9.0),
            (F1Macro, 5.0 / 9.0),
            (Jaccard, 0.5),
            // The agreement by chance is (1 * 1 + 1 * 2 + 1 * 0) / 9.
            (CohenKappa, 0.5),
            (MatthewsCorrcoef, 3.0 / (4.0_f64 * 6.0).sqrt()),
            (Specificity, 1.0),
        ] {
            close(test.score(metric, None), expected);
        }
        absent(test.score(LogLoss, None), reason::UNKNOWN_CLASS);
        absent(test.score(RocAuc, None), reason::UNKNOWN_CLASS);
    }

    #[test]
    fn the_classes_of_the_training_rows_are_those_with_a_measured_value() {
        let truth = [3.0, 1.0, 1.0, 9.0, 3.0, 0.0];
        let mask = [true, true, true, false, true, true];
        let classes = target_classes(&truth, Some(&mask), 2);
        assert_eq!(classes, [vec![1.0, 3.0], vec![0.0, 1.0]]);
    }

    /// The error of the worst row, over all the targets that it receives.
    struct Worst;

    impl HostMetric for Worst {
        fn name(&self) -> &str {
            "worst"
        }
        fn objective(&self) -> MetricObjective {
            MetricObjective::Minimize
        }
        fn score(&self, truth: &[f64], predicted: &[f64], width: usize) -> Result<f64, String> {
            if truth.len() / width == 1 {
                return Err("one row is not enough".into());
            }
            let errors = predicted.iter().zip(truth).map(|(p, t)| (p - t).abs());
            let worst = errors.fold(0.0, f64::max);
            Ok(if worst > 100.0 { f64::NAN } else { worst })
        }
    }

    #[test]
    fn a_metric_of_the_host_receives_the_measured_rows_only() {
        let all = ScoredRows {
            mask: Some(&[true, true, true, false, true, true]),
            ..rows(&[0.0; 6], &[1.0, 2.0, 50.0, 60.0, 3.0, 4.0], 2)
        };
        // The second row has no value of the second target: the targets together leave it out.
        assert_eq!(all.score_by(&Worst, None), Ok(4.0));
        assert_eq!(all.score_by(&Worst, Some(0)), Ok(50.0));
        assert_eq!(all.score_by(&Worst, Some(1)), Ok(4.0));
        let single = rows(&[0.0], &[1.0], 1);
        absent(single.score_by(&Worst, None), "one row is not enough");
        let nan = rows(&[0.0, 0.0], &[101.0, 0.0], 1);
        absent(nan.score_by(&Worst, None), "`worst` gives NaN");
    }
}
