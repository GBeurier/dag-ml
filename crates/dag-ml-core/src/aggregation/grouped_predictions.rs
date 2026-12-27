//! Reporting reduction of row-aligned predictions by dense group ordinal.
//!
//! The caller owns the group identities and the class vocabulary. This module
//! sees ordinals `0..n` and class positions only.

use super::SampleAccumulator;
use crate::error::{DagMlError, Result};
use crate::metrics::probability_class;

/// Most distinct values accepted by [`discrete_predictions_imply_classification`].
const MAX_INFERRED_CLASSES: usize = 20;
/// A smaller median absolute deviation gives no usable spread.
const MIN_MEDIAN_ABSOLUTE_DEVIATION: f64 = 1e-10;

/// One entry per group in each vector, in ordinal order.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupedPredictions {
    /// Reduced predictions. With class probabilities, these are zero-based
    /// column positions.
    pub predictions: Vec<f64>,
    /// Reduced truth, in its original coding.
    pub truth: Option<Vec<f64>>,
    /// Mean class probabilities.
    pub probabilities: Option<Vec<Vec<f64>>>,
    /// Rows kept in each group, after outlier exclusion.
    pub group_sizes: Vec<usize>,
    /// The places of these rows.
    pub rows: Vec<Vec<usize>>,
    /// Rows excluded from each group. All zero without a threshold.
    pub outliers_excluded: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq)]
enum Reduction<'a> {
    Mean,
    Median,
    Vote,
    WeightedMean(&'a [f64]),
}

/// Reduce aligned predictions, truth and class probabilities within each group.
///
/// `groups` holds one ordinal per row and must cover `0..n` without gaps.
/// `y_proba` holds row-major cells and their column count, at least two.
/// `method` is `mean`, `median`, `vote` or `weighted_mean`. Only the latter
/// takes weights. Each group needs positive total weight. With probabilities
/// it weights the probability rows and votes on truth among positive-weight
/// rows. A vote tie resolves to the lowest value.
///
/// A classification votes on truth. It takes predictions from the mean
/// probabilities when supplied. Explicit classification without probability
/// columns uses votes and rejects medians of nominal labels.
/// A regression reduces truth by `median` when that is the
/// method and by `mean` otherwise, including for `vote`. Probabilities imply a
/// classification and are refused with `classification = Some(false)`. With
/// neither, `None` applies the `discrete_predictions_imply_classification`
/// policy. The retained predictions take at most 20 distinct values, all close
/// to an integer. Inference preserves an explicitly requested numeric median.
///
/// `outlier_threshold` enables the modified z-score exclusion, computed from
/// `y_pred` alone for regression. Class ordinals have no numeric distance, so the
/// option excludes no row of a classification.
/// Empty inputs give empty outputs.
#[allow(clippy::too_many_arguments)]
pub fn aggregate_prediction_groups(
    y_pred: &[f64],
    groups: &[usize],
    y_true: Option<&[f64]>,
    y_proba: Option<(&[f64], usize)>,
    method: &str,
    classification: Option<bool>,
    outlier_threshold: Option<f64>,
    weights: Option<&[f64]>,
) -> Result<GroupedPredictions> {
    if weights.is_some() && method != "weighted_mean" {
        return refuse("weights require weighted_mean aggregation".to_string());
    }
    let method = match method {
        "mean" => Reduction::Mean,
        "median" => Reduction::Median,
        "vote" => Reduction::Vote,
        "weighted_mean" => {
            let Some(weights) = weights else {
                return refuse("weighted_mean requires per-row weights".to_string());
            };
            validate_column("weights", weights, y_pred.len())?;
            if weights.iter().any(|w| *w < 0.0) {
                return refuse("weights must be non-negative".to_string());
            }
            if classification == Some(true) && y_proba.is_none() {
                return refuse("weighted classification requires class probabilities".to_string());
            }
            Reduction::WeightedMean(weights)
        }
        _ => {
            return refuse(format!(
                "unsupported method `{method}`; expected mean, median, vote or weighted_mean"
            ))
        }
    };
    // The distance between two class numbers has no meaning, so class labels have no outliers.
    let cutoff = outlier_threshold
        .map(modified_z_cutoff)
        .transpose()?
        .filter(|_| classification != Some(true) && y_proba.is_none());
    validate_finite("y_pred", y_pred)?;
    if let Some(truth) = y_true {
        validate_column("y_true", truth, y_pred.len())?;
    }
    if let Some((cells, width)) = y_proba {
        if classification == Some(false) {
            return refuse("y_proba contradicts classification=false".to_string());
        }
        validate_probabilities(cells, width, y_pred.len())?;
    } else if classification == Some(true) && method == Reduction::Median {
        return refuse("median is undefined for declared class labels".to_string());
    }

    let mut members = group_members(groups, y_pred.len())?;
    if let Some(weights) = weights {
        for rows in &mut members {
            rows.retain(|&row| weights[row] > 0.0);
            if rows.is_empty()
                || !rows
                    .iter()
                    .map(|&row| weights[row])
                    .sum::<f64>()
                    .is_finite()
            {
                return refuse("each group requires positive finite total weight".to_string());
            }
        }
    }
    let outliers_excluded = members
        .iter_mut()
        .map(|rows| {
            let before = rows.len();
            if let Some(cutoff) = cutoff {
                exclude_modified_z_outliers(y_pred, rows, cutoff);
            }
            before - rows.len()
        })
        .collect();

    let classification = match (classification, y_proba) {
        (_, Some(_)) => true,
        (Some(declared), None) => declared,
        (None, None) if weights.is_some() => false,
        (None, None) => discrete_predictions_imply_classification(
            members.iter().flatten().map(|&row| y_pred[row]),
        ),
    };
    let truth_reduction = match (classification, method) {
        (true, _) => Reduction::Vote,
        (false, Reduction::Median) => Reduction::Median,
        (false, Reduction::WeightedMean(_)) => method,
        (false, _) => Reduction::Mean,
    };
    let prediction_reduction = if classification && method == Reduction::Mean {
        Reduction::Vote
    } else {
        method
    };

    let probability_reduction = weights.map_or(Reduction::Mean, Reduction::WeightedMean);
    let probabilities = y_proba
        .map(|(cells, width)| reduce_rows(cells, width, &members, probability_reduction))
        .transpose()?;
    let predictions = match &probabilities {
        Some(rows) => rows
            .iter()
            .map(|row| probability_class(row.iter().copied()).map(|position| position as f64))
            .collect::<Result<Vec<_>>>()?,
        None => reduce_scalars(y_pred, &members, prediction_reduction)?,
    };
    let truth = y_true
        .map(|truth| reduce_scalars(truth, &members, truth_reduction))
        .transpose()?;
    Ok(GroupedPredictions {
        predictions,
        truth,
        probabilities,
        group_sizes: members.iter().map(Vec::len).collect(),
        rows: members,
        outliers_excluded,
    })
}

fn refuse<T>(defect: String) -> Result<T> {
    Err(DagMlError::OofValidation(format!(
        "grouped prediction aggregation: {defect}"
    )))
}

fn validate_column(name: &str, values: &[f64], rows: usize) -> Result<()> {
    if values.len() != rows {
        return refuse(format!(
            "{name} has length {}, expected {rows}",
            values.len()
        ));
    }
    validate_finite(name, values)
}

fn validate_finite(name: &str, values: &[f64]) -> Result<()> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        refuse(format!("{name} contains non-finite values"))
    }
}

/// A matrix without rows has no column requirement.
fn validate_probabilities(cells: &[f64], width: usize, rows: usize) -> Result<()> {
    if rows > 0 && width < 2 {
        return refuse(format!(
            "y_proba has {width} columns, expected at least two"
        ));
    }
    if rows.checked_mul(width) != Some(cells.len()) {
        return refuse(format!(
            "y_proba has {} cells, expected {rows} rows of {width} columns",
            cells.len()
        ));
    }
    if rows > 0
        && cells
            .chunks_exact(width)
            .any(|row| !crate::class_vocabulary::valid_probability_row(row, width))
    {
        return refuse("each y_proba row must be a finite distribution summing to one".to_string());
    }
    Ok(())
}

/// Row indices of each group, in row order. Bounding every ordinal by the row
/// count first also bounds the allocation.
fn group_members(groups: &[usize], rows: usize) -> Result<Vec<Vec<usize>>> {
    if groups.len() != rows {
        return refuse(format!(
            "groups has length {}, expected {rows}",
            groups.len()
        ));
    }
    if let Some(ordinal) = groups.iter().find(|&&group| group >= rows) {
        return refuse(format!(
            "group ordinal {ordinal} is not below the row count {rows}"
        ));
    }
    let group_count = groups.iter().max().map_or(0, |last| last + 1);
    let mut members = vec![Vec::new(); group_count];
    for (row, &group) in groups.iter().enumerate() {
        members[group].push(row);
    }
    match members.iter().position(Vec::is_empty) {
        Some(missing) => refuse(format!("group ordinals skip {missing}")),
        None => Ok(members),
    }
}

/// Confidence bands of the modified z-score policy.
fn modified_z_cutoff(threshold: f64) -> Result<f64> {
    if !(0.0..=1.0).contains(&threshold) {
        return refuse(format!(
            "outlier_threshold must be within [0, 1], got {threshold}"
        ));
    }
    Ok(if threshold >= 0.99 {
        4.5
    } else if threshold >= 0.95 {
        3.5
    } else if threshold >= 0.90 {
        3.0
    } else {
        2.5
    })
}

/// Drop the rows whose modified z-score exceeds `cutoff`. Groups of at most two
/// rows, or without a usable spread, are kept whole. At least half of the rows
/// lie within one deviation of the median, so a group never becomes empty.
fn exclude_modified_z_outliers(values: &[f64], rows: &mut Vec<usize>, cutoff: f64) {
    if rows.len() <= 2 {
        return;
    }
    let center = median(rows.iter().map(|&row| values[row]));
    let deviation = median(rows.iter().map(|&row| (values[row] - center).abs()));
    if !(MIN_MEDIAN_ABSOLUTE_DEVIATION..f64::INFINITY).contains(&deviation) {
        return;
    }
    rows.retain(|&row| (0.6745 * (values[row] - center) / deviation).abs() <= cutoff);
}

fn median(values: impl Iterator<Item = f64>) -> f64 {
    let mut accumulator = SampleAccumulator::new(1, true);
    for value in values {
        accumulator.push(&[value], 1.0);
    }
    accumulator.median()[0]
}

/// Task inference when the caller declares none: at most
/// [`MAX_INFERRED_CLASSES`] distinct predictions, all close to an integer
/// (absolute tolerance `1e-8`, relative tolerance `1e-5`). A regression whose
/// predictions happen to be discrete must be declared.
fn discrete_predictions_imply_classification(values: impl Iterator<Item = f64>) -> bool {
    let mut distinct = Vec::with_capacity(MAX_INFERRED_CLASSES);
    for value in values {
        let nearest = value.round_ties_even();
        if (value - nearest).abs() > 1e-8 + 1e-5 * nearest.abs() {
            return false;
        }
        if !distinct.contains(&value) {
            if distinct.len() == MAX_INFERRED_CLASSES {
                return false;
            }
            distinct.push(value);
        }
    }
    true
}

fn reduce_scalars(
    values: &[f64],
    members: &[Vec<usize>],
    reduction: Reduction<'_>,
) -> Result<Vec<f64>> {
    Ok(reduce_rows(values, 1, members, reduction)?.concat())
}

fn reduce_rows(
    cells: &[f64],
    width: usize,
    members: &[Vec<usize>],
    reduction: Reduction<'_>,
) -> Result<Vec<Vec<f64>>> {
    members
        .iter()
        .map(|rows| {
            let mut accumulator = SampleAccumulator::new(
                width,
                matches!(reduction, Reduction::Median | Reduction::Vote),
            );
            for &row in rows {
                let weight = match reduction {
                    Reduction::WeightedMean(weights) => weights[row],
                    _ => 1.0,
                };
                accumulator.push(&cells[row * width..(row + 1) * width], weight);
            }
            let reduced = match reduction {
                Reduction::Mean => accumulator.mean(),
                Reduction::Median => accumulator.median(),
                Reduction::Vote => accumulator.vote(),
                Reduction::WeightedMean(_) => accumulator.weighted_mean("prediction group")?,
            };
            // Finite rows can still overflow a sum.
            validate_finite("reduced group", &reduced)?;
            Ok(reduced)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reduce(
        y_pred: &[f64],
        groups: &[usize],
        y_true: Option<&[f64]>,
        method: &str,
        classification: Option<bool>,
        outlier_threshold: Option<f64>,
    ) -> GroupedPredictions {
        aggregate_prediction_groups(
            y_pred,
            groups,
            y_true,
            None,
            method,
            classification,
            outlier_threshold,
            None,
        )
        .unwrap()
    }

    #[test]
    fn rows_have_unit_weight_and_groups_follow_their_ordinals() {
        let result = reduce(
            &[8.5, 1.0, 2.0, 6.0],
            &[1, 0, 0, 0],
            Some(&[9.0, 1.0, 2.0, 3.0]),
            "mean",
            None,
            None,
        );
        assert_eq!(result.predictions, [3.0, 8.5]);
        assert_eq!(result.truth.unwrap(), [2.0, 9.0]);
        assert_eq!(result.probabilities, None);
        assert_eq!(result.group_sizes, [3, 1]);
        assert_eq!(result.outliers_excluded, [0, 0]);
    }

    #[test]
    fn a_declared_regression_with_discrete_predictions_is_never_voted() {
        let y_pred = [4.0, 1.0, 2.0, 8.0];
        let y_true = [1.0, 2.0, 3.0, 4.0];
        let run = |classification| {
            let result = reduce(
                &y_pred,
                &[1, 0, 1, 0],
                Some(&y_true),
                "mean",
                classification,
                None,
            );
            (result.predictions, result.truth.unwrap())
        };
        assert_eq!(run(Some(false)), (vec![4.5, 3.0], vec![3.0, 2.0]));
        // Inference votes on the same rows, and ties resolve to the lowest value.
        let voted = (vec![1.0, 2.0], vec![2.0, 1.0]);
        assert_eq!(run(None), voted);
        assert_eq!(run(Some(true)), voted);
    }

    #[test]
    fn inference_is_bounded_by_distinct_values_and_integer_tolerance() {
        let integers = (0..21).map(f64::from).collect::<Vec<_>>();
        let predict = |values: &[f64]| {
            reduce(values, &vec![0; values.len()], None, "mean", None, None).predictions[0]
        };
        assert_eq!(predict(&integers[..20]), 0.0);
        assert_eq!(predict(&integers), 10.0);
        assert_eq!(predict(&[1.0, 1.000_009]), 1.0);
        assert!(predict(&[1.0, 1.000_02]) > 1.0);
    }

    #[test]
    fn median_and_vote_keep_the_reference_truth_reductions() {
        let y_pred = [0.0, 0.0, 1.0, 1.0];
        let y_true = [0.0, 0.0, 1.0, 7.0];
        let run = |method, classification| {
            let result = reduce(
                &y_pred,
                &[0; 4],
                Some(&y_true),
                method,
                Some(classification),
                None,
            );
            (result.predictions[0], result.truth.unwrap()[0])
        };
        assert!(aggregate_prediction_groups(
            &y_pred,
            &[0; 4],
            Some(&y_true),
            None,
            "median",
            Some(true),
            None,
            None
        )
        .is_err());
        assert_eq!(run("median", false), (0.5, 0.5));
        assert_eq!(run("vote", false), (0.0, 2.0));
    }

    #[test]
    fn votes_accept_nonconsecutive_labels_and_break_ties_low() {
        let result = reduce(
            &[7.0, 3.0, 3.0, 7.0, -2.0],
            &[0, 0, 0, 0, 1],
            Some(&[7.0, 7.0, 3.0, 7.0, 9.0]),
            "vote",
            Some(true),
            None,
        );
        assert_eq!(result.predictions, [3.0, -2.0]);
        assert_eq!(result.truth.unwrap(), [7.0, 9.0]);
    }

    #[test]
    fn multiclass_probabilities_choose_positions_and_truth_keeps_its_coding() {
        let cells = [
            0.5, 0.25, 0.25, // group 1
            0.0, 0.0, 1.0, // group 0
            0.0, 0.75, 0.25, // group 1
            0.5, 0.5, 0.0, // group 2, tied
        ];
        let result = aggregate_prediction_groups(
            &[0.0, 2.0, 1.0, 1.0],
            &[1, 0, 1, 2],
            Some(&[30.0, 10.0, 30.0, 20.0]),
            Some((&cells, 3)),
            "mean",
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(result.predictions, [2.0, 1.0, 0.0]);
        assert_eq!(result.truth.unwrap(), [10.0, 30.0, 20.0]);
        assert_eq!(
            result.probabilities.unwrap(),
            [[0.0, 0.0, 1.0], [0.25, 0.5, 0.25], [0.5, 0.5, 0.0]]
        );
        assert_eq!(result.group_sizes, [1, 2, 1]);
    }

    #[test]
    fn means_of_single_precision_distributions_are_reduced() {
        let first = [0.3_f32, 0.700_002_f32].map(f64::from);
        let mean = [(first[0] + 0.1) / 2.0, (first[1] + 0.900_002) / 2.0];
        let rows = [first[0], first[1], mean[0], mean[1]];
        let result = aggregate_prediction_groups(
            &[1.0, 1.0],
            &[0, 0],
            None,
            Some((&rows, 2)),
            "mean",
            Some(true),
            None,
            None,
        )
        .unwrap();
        let reduced = result.probabilities.unwrap();
        for class in 0..2 {
            let expected = (rows[class] + rows[class + 2]) / 2.0;
            assert!((reduced[0][class] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn modified_z_exclusion_uses_predictions_and_filters_every_column() {
        // Median 0, deviation 1: the last row scores 0.6745 * 7.5.
        let y_pred = [-2.0, -1.0, -1.0, 0.0, 1.0, 1.0, 7.5];
        let y_true = [100.0, 1.0, 1.0, 2.0, 2.0, 2.0, 5.0];
        let groups = [0; 7];
        let regression = |threshold| {
            reduce(
                &y_pred,
                &groups,
                Some(&y_true),
                "mean",
                Some(false),
                threshold,
            )
        };
        let filtered = regression(Some(0.95));
        assert_eq!(filtered.predictions, [-2.0 / 6.0]);
        assert_eq!(filtered.truth.unwrap(), [18.0]);
        assert_eq!(filtered.group_sizes, [6]);
        assert_eq!(filtered.outliers_excluded, [1]);
        let unfiltered = regression(None);
        assert_eq!(unfiltered.predictions, [5.5 / 7.0]);
        assert_eq!(unfiltered.group_sizes, [7]);
        assert_eq!(unfiltered.outliers_excluded, [0]);

        // Only the retained predictions are discrete, so only they are voted.
        let inferred = |threshold| reduce(&y_pred, &groups, None, "mean", None, threshold);
        assert_eq!(inferred(Some(0.95)).predictions, [-1.0]);
        assert_eq!(inferred(None).predictions, [5.5 / 7.0]);
    }

    #[test]
    fn outlier_exclusion_cannot_depend_on_class_numbering() {
        for class in [4.0, 10.0] {
            for probabilities in [None, Some((&[0.4, 0.6].repeat(5)[..], 2))] {
                let result = aggregate_prediction_groups(
                    &[1.0, 2.0, 3.0, 2.0, class],
                    &[0; 5],
                    None,
                    probabilities,
                    "mean",
                    probabilities.is_none().then_some(true),
                    Some(0.95),
                    None,
                )
                .unwrap();
                assert_eq!(result.outliers_excluded, [0]);
                assert_eq!(result.group_sizes, [5]);
            }
        }
    }

    #[test]
    fn weighted_evidence_requires_a_positive_total_in_every_group() {
        let run = |weights: &[f64]| {
            aggregate_prediction_groups(
                &[0.0, 8.0, 12.0],
                &[1, 0, 1],
                Some(&[5.0, 9.0, 13.0]),
                None,
                "weighted_mean",
                Some(false),
                None,
                Some(weights),
            )
        };
        let reduced = run(&[3.0, 4.0, 1.0]).unwrap();
        assert_eq!(reduced.predictions, [8.0, 3.0]);
        assert_eq!(reduced.truth.unwrap(), [9.0, 7.0]);
        for weights in [[1.0, 0.0, 2.0], [-1.0, 2.0, 3.0], [1.0, 2.0, f64::NAN]] {
            assert!(run(&weights).is_err());
        }
    }

    #[test]
    fn outlier_thresholds_select_the_reference_cutoffs() {
        let excluded = |last: f64| {
            [0.0, 0.89, 0.90, 0.95, 0.99, 1.0].map(|threshold| {
                let y_pred = [-2.0, -1.0, -1.0, 0.0, 1.0, 1.0, last];
                let result = reduce(&y_pred, &[0; 7], None, "mean", None, Some(threshold));
                result.outliers_excluded[0]
            })
        };
        assert_eq!(excluded(4.0), [1, 1, 0, 0, 0, 0]);
        assert_eq!(excluded(5.0), [1, 1, 1, 0, 0, 0]);
        assert_eq!(excluded(6.0), [1, 1, 1, 1, 0, 0]);
        assert_eq!(excluded(7.0), [1, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn pairs_and_groups_without_spread_are_kept_whole() {
        let result = reduce(
            &[0.0, 100.0, 1.0, 1.0, 1.0, 50.0],
            &[0, 0, 1, 1, 1, 1],
            None,
            "mean",
            Some(false),
            Some(0.0),
        );
        assert_eq!(result.predictions, [50.0, 13.25]);
        assert_eq!(result.outliers_excluded, [0, 0]);
    }

    #[test]
    fn empty_inputs_give_empty_outputs() {
        let result = aggregate_prediction_groups(
            &[],
            &[],
            Some(&[]),
            Some((&[], 3)),
            "mean",
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            result,
            GroupedPredictions {
                predictions: vec![],
                truth: Some(vec![]),
                probabilities: Some(vec![]),
                group_sizes: vec![],
                rows: vec![],
                outliers_excluded: vec![],
            }
        );
    }

    #[test]
    fn incompatible_inputs_are_refused() {
        struct Input {
            y_pred: &'static [f64],
            groups: &'static [usize],
            y_true: Option<&'static [f64]>,
            y_proba: Option<(&'static [f64], usize)>,
            method: &'static str,
            classification: Option<bool>,
            outlier_threshold: Option<f64>,
        }
        const VALID: Input = Input {
            y_pred: &[0.0, 1.0],
            groups: &[0, 1],
            y_true: None,
            y_proba: None,
            method: "mean",
            classification: None,
            outlier_threshold: None,
        };
        let proba = |cells: &'static [f64], width: usize| Input {
            y_proba: Some((cells, width)),
            ..VALID
        };
        let cases = [
            (
                "weighted_mean requires per-row weights",
                Input {
                    method: "weighted_mean",
                    ..VALID
                },
            ),
            (
                "y_pred contains non-finite values",
                Input {
                    y_pred: &[0.0, f64::NAN],
                    ..VALID
                },
            ),
            (
                "groups has length 1, expected 2",
                Input {
                    groups: &[0],
                    ..VALID
                },
            ),
            (
                "group ordinal 2 is not below the row count 2",
                Input {
                    groups: &[0, 2],
                    ..VALID
                },
            ),
            (
                "group ordinals skip 0",
                Input {
                    groups: &[1, 1],
                    ..VALID
                },
            ),
            (
                "y_true has length 1, expected 2",
                Input {
                    y_true: Some(&[0.0]),
                    ..VALID
                },
            ),
            (
                "y_true contains non-finite values",
                Input {
                    y_true: Some(&[0.0, f64::INFINITY]),
                    ..VALID
                },
            ),
            ("expected at least two", proba(&[0.5, 0.5], 1)),
            ("expected 2 rows of 2 columns", proba(&[0.5, 0.5], 2)),
            (
                "finite distribution summing to one",
                proba(&[0.5, 0.5, f64::NAN, 1.0], 2),
            ),
            (
                "finite distribution summing to one",
                Input {
                    groups: &[0, 0],
                    ..proba(&[0.25, 0.25, 0.75, 0.75], 2)
                },
            ),
            (
                "distribution summing to one",
                proba(&[0.5, 0.5, 0.75, 0.75], 2),
            ),
            (
                "y_proba contradicts classification=false",
                Input {
                    classification: Some(false),
                    ..proba(&[0.5, 0.5, 0.5, 0.5], 2)
                },
            ),
            (
                "outlier_threshold must be within [0, 1]",
                Input {
                    outlier_threshold: Some(1.5),
                    ..VALID
                },
            ),
            (
                "outlier_threshold must be within [0, 1]",
                Input {
                    outlier_threshold: Some(f64::NAN),
                    ..VALID
                },
            ),
            (
                "reduced group contains non-finite values",
                Input {
                    y_pred: &[f64::MAX, f64::MAX],
                    groups: &[0, 0],
                    classification: Some(false),
                    ..VALID
                },
            ),
        ];
        for (expected, input) in cases {
            let error = aggregate_prediction_groups(
                input.y_pred,
                input.groups,
                input.y_true,
                input.y_proba,
                input.method,
                input.classification,
                input.outlier_threshold,
                None,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "`{error}` lacks `{expected}`");
        }
    }
}
