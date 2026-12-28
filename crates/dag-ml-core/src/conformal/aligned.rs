//! Split-conformal arithmetic over already aligned physical-sample rows.
//!
//! The caller guarantees that rows share one immutable physical-sample order
//! and that calibration samples are disjoint from fitting and selection. These
//! functions do arithmetic only: a result is not evidence that a predictor or
//! package is calibrated.
//!
//! Group keys are opaque and compared byte for byte. Residuals and interval
//! endpoints use binary64 arithmetic, unlike the decimal endpoints of
//! [`super::apply_split_absolute_residual`].

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::{
    calibrated_radius, checked_finite, conformal_order_statistic, conformal_sample_count,
    normalized_zero, validate_conformal_coverages, validate_finite_matrix, ConformalError,
    ConformalMultiTargetPolicy, ConformalRadius, RegressionConformalInterval,
    RegressionIntervalCell,
};

/// Nonconformity scores in calibration row order, with one radius per coverage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationScores {
    pub scores: Vec<f64>,
    pub radii: Vec<ConformalRadius>,
}

/// Calibration over all rows and, when group keys are supplied, within each group.
#[derive(Clone, Debug, PartialEq)]
pub struct AlignedCalibration {
    pub all: CalibrationScores,
    /// Empty when no group keys were supplied.
    pub groups: BTreeMap<String, CalibrationScores>,
}

/// Calibrate absolute-residual radii, with one score per physical sample.
///
/// [`ConformalMultiTargetPolicy::Marginal`] requires exactly one target column.
/// [`ConformalMultiTargetPolicy::JointMax`] scores each row by its largest
/// residual. Radii follow the order of `coverages`, which must be strictly
/// increasing. A rank beyond the global or group size gives an unbounded radius.
pub fn calibrate(
    truth: &[Vec<f64>],
    points: &[Vec<f64>],
    coverages: &[f64],
    policy: ConformalMultiTargetPolicy,
    group_keys: Option<&[String]>,
) -> Result<AlignedCalibration, ConformalError> {
    calibrate_rows(truth, points, coverages, policy, group_keys, None)
}

/// Calibrate like [`calibrate`], with one score per independent unit.
///
/// Rows with the same unit key measure one specimen, for example its repeated
/// scans. They are not independent, so a unit has a single score: its largest
/// row score. The rank then counts units. Scores follow the first row of each
/// unit, over all rows and within each group. A unit whose rows are in two
/// groups has one score in each, from its rows in that group.
pub fn calibrate_units(
    truth: &[Vec<f64>],
    points: &[Vec<f64>],
    coverages: &[f64],
    policy: ConformalMultiTargetPolicy,
    group_keys: Option<&[String]>,
    unit_keys: &[String],
) -> Result<AlignedCalibration, ConformalError> {
    calibrate_rows(
        truth,
        points,
        coverages,
        policy,
        group_keys,
        Some(unit_keys),
    )
}

fn calibrate_rows(
    truth: &[Vec<f64>],
    points: &[Vec<f64>],
    coverages: &[f64],
    policy: ConformalMultiTargetPolicy,
    group_keys: Option<&[String]>,
    unit_keys: Option<&[String]>,
) -> Result<AlignedCalibration, ConformalError> {
    const TRUTH: &str = "truth";
    const POINTS: &str = "point predictions";
    let target_count = validate_finite_matrix(truth, TRUTH, false)?;
    let point_target_count = validate_finite_matrix(points, POINTS, false)?;
    if truth.len() != points.len() {
        return Err(ConformalError::MatrixRowCountMismatch {
            left: TRUTH,
            right: POINTS,
        });
    }
    if target_count != point_target_count {
        return Err(ConformalError::MatrixTargetCountMismatch {
            left: TRUTH,
            right: POINTS,
        });
    }
    if policy == ConformalMultiTargetPolicy::Marginal && target_count != 1 {
        return Err(ConformalError::MarginalTargetCount {
            actual: target_count,
        });
    }
    let scores = truth
        .iter()
        .zip(points)
        .map(|(truth, points)| row_score(truth, points))
        .collect::<Result<Vec<_>, _>>()?;
    calibrate_scores(&scores, coverages, group_keys, unit_keys)
}

/// Calibrate like [`calibrate_units`] from one non-negative score per row, such
/// as the [`class_scores`] of the observed classes.
pub fn calibrate_scores(
    scores: &[f64],
    coverages: &[f64],
    group_keys: Option<&[String]>,
    unit_keys: Option<&[String]>,
) -> Result<AlignedCalibration, ConformalError> {
    validate_scores(scores)?;
    validate_conformal_coverages(coverages)?;
    if let Some(keys) = group_keys {
        validate_group_keys(keys, scores.len())?;
    }
    if let Some(keys) = unit_keys {
        validate_unit_keys(keys, scores.len())?;
    }

    let mut group_rows = BTreeMap::<&str, Vec<usize>>::new();
    for (row, key) in group_keys.unwrap_or_default().iter().enumerate() {
        group_rows.entry(key).or_default().push(row);
    }
    let calibrated = |rows: &mut dyn Iterator<Item = usize>| {
        let scores = match unit_keys {
            Some(keys) => unit_scores(rows.map(|row| (keys[row].as_str(), scores[row]))),
            None => rows.map(|row| scores[row]).collect(),
        };
        calibration_scores(scores, coverages)
    };
    let groups = group_rows
        .into_iter()
        .map(|(key, rows)| Ok((key.to_owned(), calibrated(&mut rows.into_iter())?)))
        .collect::<Result<BTreeMap<_, _>, ConformalError>>()?;
    Ok(AlignedCalibration {
        all: calibrated(&mut (0..scores.len()))?,
        groups,
    })
}

/// Total probability of the classes that are strictly more probable than each class.
///
/// This is the score of the adaptive prediction sets of Romano, Sesia and Candes
/// (2020), without their random draw at the last class. It depends only on the row
/// and the class, so split calibration keeps its coverage. Classes of equal
/// probability share one score, and the most probable class has score 0: a set is
/// never empty and does not depend on the order of the classes.
pub fn class_scores(probabilities: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, ConformalError> {
    validate_finite_matrix(probabilities, "class probabilities", false)?;
    let mut scores = Vec::with_capacity(probabilities.len());
    for (row, values) in probabilities.iter().enumerate() {
        if let Some(class) = values.iter().position(|p| !(0.0..=1.0).contains(p)) {
            return Err(ConformalError::InvalidProbability { row, class });
        }
        // A tie leaves both classes out of each other's sum.
        let mass = |class: &f64| {
            let above = values.iter().filter(|p| *p > class);
            above.fold(0.0, |total, p| total + p)
        };
        scores.push(values.iter().map(mass).collect());
    }
    Ok(scores)
}

/// Classes of each row whose [`class_scores`] are at most its radius.
///
/// `radius` and `groups` have the rules of [`apply`]. An unbounded radius gives
/// every class.
pub fn class_sets(
    probabilities: &[Vec<f64>],
    radius: ConformalRadius,
    groups: Option<(&[String], &BTreeMap<String, ConformalRadius>)>,
) -> Result<Vec<Vec<bool>>, ConformalError> {
    let radii = row_radii(probabilities.len(), radius, groups)?;
    let set = |(scores, radius): (&Vec<f64>, _)| match radius {
        ConformalRadius::Finite(radius) => scores.iter().map(|s| *s <= radius).collect(),
        ConformalRadius::Unbounded => vec![true; scores.len()],
    };
    let scores = class_scores(probabilities)?;
    Ok(scores.iter().zip(radii).map(set).collect())
}

/// Largest score of each unit, in the order of its first row.
fn unit_scores<'a>(rows: impl Iterator<Item = (&'a str, f64)>) -> Vec<f64> {
    let mut positions = BTreeMap::<&str, usize>::new();
    let mut scores = Vec::<f64>::new();
    for (key, score) in rows {
        let position = *positions.entry(key).or_insert(scores.len());
        match scores.get_mut(position) {
            Some(largest) => *largest = largest.max(score),
            None => scores.push(score),
        }
    }
    scores
}

/// Return order statistics of finite, possibly signed nonconformity scores.
///
/// A rank above the sample count produces `None`. Only absolute-residual
/// calibration interprets these statistics as non-negative radii.
///
/// Rank and ordering match [`super::split_absolute_residual_quantiles`] with
/// [`super::ConformalSmallSamplePolicy::Unbounded`]. Scores are sorted once.
pub fn score_quantiles(
    scores: &[f64],
    coverages: &[f64],
) -> Result<Vec<Option<f64>>, ConformalError> {
    validate_scores(scores)?;
    validate_conformal_coverages(coverages)?;
    validated_score_quantiles(scores, coverages)
}

fn validate_scores(scores: &[f64]) -> Result<(), ConformalError> {
    const SCORES: &str = "scores";
    if scores.is_empty() {
        return Err(ConformalError::EmptyMatrix { matrix: SCORES });
    }
    for (row, score) in scores.iter().copied().enumerate() {
        if !score.is_finite() {
            return Err(ConformalError::NonFiniteMatrixValue {
                matrix: SCORES,
                row,
                target: 0,
            });
        }
    }
    Ok(())
}

/// Apply binary64 `point - radius` and `point + radius` at one coverage.
///
/// Without `groups`, `radius` applies to every row. With `groups`, given as the
/// row keys and the radius of each group, every row uses its own group radius.
/// `radius` is then validated but never applied: an unknown key is refused.
/// Unbounded radii give unbounded cells. An endpoint beyond the binary64 range
/// is infinite, so that the interval still contains the exact one. No row gives
/// no cell. A radius below the resolution of its point may be absorbed.
pub fn apply(
    points: &[Vec<f64>],
    coverage: f64,
    radius: ConformalRadius,
    groups: Option<(&[String], &BTreeMap<String, ConformalRadius>)>,
) -> Result<RegressionConformalInterval, ConformalError> {
    if !points.is_empty() {
        validate_finite_matrix(points, "point predictions", false)?;
    }
    validate_conformal_coverages(&[coverage])?;
    let cells = points
        .iter()
        .zip(row_radii(points.len(), radius, groups)?)
        .map(|(points, radius)| {
            points
                .iter()
                .map(|point| interval_cell(*point, radius))
                .collect()
        })
        .collect();
    Ok(RegressionConformalInterval { coverage, cells })
}

/// Radius of each row: the shared one, or the one of its group.
fn row_radii(
    row_count: usize,
    radius: ConformalRadius,
    groups: Option<(&[String], &BTreeMap<String, ConformalRadius>)>,
) -> Result<Vec<ConformalRadius>, ConformalError> {
    if !is_valid_radius(radius) {
        return Err(ConformalError::InvalidRadius {
            coverage_index: 0,
            radius_index: 0,
        });
    }
    let Some((keys, radii)) = groups else {
        return Ok(vec![radius; row_count]);
    };
    validate_group_keys(keys, row_count)?;
    if let Some((group, _)) = radii.iter().find(|(_, radius)| !is_valid_radius(**radius)) {
        return Err(ConformalError::InvalidGroupRadius {
            group: group.clone(),
        });
    }
    keys.iter()
        .enumerate()
        .map(|(row, group)| {
            let unknown = || ConformalError::UnknownGroup {
                row,
                group: group.clone(),
            };
            radii.get(group).copied().ok_or_else(unknown)
        })
        .collect()
}

/// Row coverage and cell diagnostics of one physical-sample interval.
/// A missing width or score denotes an unbounded statistic.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AlignedMetrics {
    pub observed_coverage: f64,
    pub coverage_gap: f64,
    pub mean_width: Option<f64>,
    pub median_width: Option<f64>,
    pub mean_interval_score: Option<f64>,
    pub n_samples: usize,
    pub n_covered: usize,
    pub n_missed_below: usize,
    pub n_missed_above: usize,
}

/// Count each row once. A miss below takes precedence over a simultaneous
/// miss above. A mixture of bounded and unbounded rows can have a finite
/// median width, even though its mean width and score are unbounded. One
/// infinite endpoint, or a width or penalty beyond the binary64 range, counts
/// as infinite.
pub fn evaluate(
    truth: &[Vec<f64>],
    interval: &RegressionConformalInterval,
) -> Result<AlignedMetrics, ConformalError> {
    for (row, cells) in interval.cells.iter().enumerate() {
        let ordered = |cell: &RegressionIntervalCell| match *cell {
            RegressionIntervalCell::Finite { lower, upper } => {
                lower <= upper && lower < f64::INFINITY && upper > f64::NEG_INFINITY
            }
            RegressionIntervalCell::Unbounded => true,
        };
        if let Some(target) = cells.iter().position(|cell| !ordered(cell)) {
            return Err(ConformalError::InvalidIntervalCell { row, target });
        }
    }
    let mut rows = super::interval_measurements(
        truth,
        interval,
        ConformalMultiTargetPolicy::JointMax,
        |value, _| Ok(value),
    )?;
    let evidence = &mut rows[0];
    let summary = evidence.summarize(interval.coverage, None, true)?;
    Ok(AlignedMetrics {
        observed_coverage: summary.empirical_coverage,
        coverage_gap: summary.coverage_gap,
        mean_width: summary.mean_width,
        median_width: summary.median_width,
        mean_interval_score: summary.interval_score,
        n_samples: evidence.n_samples,
        n_covered: evidence.n_samples - evidence.below - evidence.above,
        n_missed_below: evidence.below,
        n_missed_above: evidence.above,
    })
}

/// Whether every target of each row is inside its cell, for shapes that [`evaluate`] accepts.
pub fn covered_rows(truth: &[Vec<f64>], interval: &RegressionConformalInterval) -> Vec<bool> {
    let inside = |(value, cell): (&f64, &RegressionIntervalCell)| match cell {
        RegressionIntervalCell::Finite { lower, upper } => (lower..=upper).contains(&value),
        RegressionIntervalCell::Unbounded => true,
    };
    let row = |(values, cells): (&Vec<f64>, &Vec<_>)| values.iter().zip(cells).all(inside);
    truth.iter().zip(&interval.cells).map(row).collect()
}

/// Number of units whose rows are all covered, and number of units.
///
/// This is what [`calibrate_units`] promises: repeated scans of one specimen
/// count once.
pub fn covered_units(
    covered: &[bool],
    unit_keys: &[String],
) -> Result<(usize, usize), ConformalError> {
    validate_unit_keys(unit_keys, covered.len())?;
    let mut units = BTreeMap::<&str, bool>::new();
    for (key, covered) in unit_keys.iter().zip(covered) {
        *units.entry(key).or_insert(true) &= covered;
    }
    Ok((units.values().filter(|kept| **kept).count(), units.len()))
}

/// Largest absolute residual of one row, or its only residual for one target.
fn row_score(truth: &[f64], points: &[f64]) -> Result<f64, ConformalError> {
    let mut maximum = 0.0_f64;
    for (truth, point) in truth.iter().zip(points) {
        maximum = maximum.max(checked_finite((truth - point).abs(), "absolute residual")?);
    }
    Ok(maximum)
}

fn calibration_scores(
    scores: Vec<f64>,
    coverages: &[f64],
) -> Result<CalibrationScores, ConformalError> {
    let radii = validated_score_quantiles(&scores, coverages)?
        .into_iter()
        .map(calibrated_radius)
        .collect();
    Ok(CalibrationScores { scores, radii })
}

fn validated_score_quantiles(
    scores: &[f64],
    coverages: &[f64],
) -> Result<Vec<Option<f64>>, ConformalError> {
    let sample_count = conformal_sample_count(scores.len())?;
    let mut ordered = scores
        .iter()
        .copied()
        .map(normalized_zero)
        .collect::<Vec<_>>();
    ordered.sort_by(f64::total_cmp);
    coverages
        .iter()
        .map(|coverage| {
            let (_, index) = conformal_order_statistic(sample_count, *coverage)?;
            Ok(index.map(|i| ordered[i]))
        })
        .collect()
}

fn validate_group_keys(keys: &[String], row_count: usize) -> Result<(), ConformalError> {
    if keys.len() != row_count {
        return Err(ConformalError::GroupKeyCount {
            expected: row_count,
            actual: keys.len(),
        });
    }
    match keys.iter().position(String::is_empty) {
        Some(row) => Err(ConformalError::EmptyGroupKey { row }),
        None => Ok(()),
    }
}

fn validate_unit_keys(keys: &[String], row_count: usize) -> Result<(), ConformalError> {
    if keys.len() != row_count {
        return Err(ConformalError::UnitKeyCount {
            expected: row_count,
            actual: keys.len(),
        });
    }
    match keys.iter().position(String::is_empty) {
        Some(row) => Err(ConformalError::EmptyUnitKey { row }),
        None => Ok(()),
    }
}

fn is_valid_radius(radius: ConformalRadius) -> bool {
    match radius {
        ConformalRadius::Finite(value) => value.is_finite() && value >= 0.0,
        ConformalRadius::Unbounded => true,
    }
}

fn interval_cell(point: f64, radius: ConformalRadius) -> RegressionIntervalCell {
    let ConformalRadius::Finite(radius) = radius else {
        return RegressionIntervalCell::Unbounded;
    };
    let radius = normalized_zero(radius);
    RegressionIntervalCell::Finite {
        lower: point - radius,
        upper: point + radius,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{split_absolute_residual_quantiles, ConformalSmallSamplePolicy};
    use super::ConformalMultiTargetPolicy::{JointMax, Marginal};
    use super::ConformalRadius::{Finite, Unbounded};
    use super::*;

    fn column(values: &[f64]) -> Vec<Vec<f64>> {
        values.iter().map(|value| vec![*value]).collect()
    }

    fn keys(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn cell(point: f64, radius: f64) -> RegressionIntervalCell {
        RegressionIntervalCell::Finite {
            lower: point - radius,
            upper: point + radius,
        }
    }

    #[test]
    fn mixed_widths_keep_the_finite_median_and_count_each_row_once() {
        let truth = vec![vec![3.0, -3.0], vec![100.0, 0.0], vec![2.0, 4.0]];
        let interval = RegressionConformalInterval {
            coverage: 0.8,
            cells: vec![
                vec![cell(0.0, 1.0); 2],
                vec![RegressionIntervalCell::Unbounded; 2],
                vec![cell(0.0, 2.0); 2],
            ],
        };
        let metrics = evaluate(&truth, &interval).unwrap();
        assert_eq!(
            (
                metrics.n_covered,
                metrics.n_missed_below,
                metrics.n_missed_above
            ),
            (1, 1, 1)
        );
        assert_eq!(metrics.observed_coverage, 1.0 / 3.0);
        assert_eq!(metrics.mean_width, None);
        assert_eq!(metrics.median_width, Some(4.0));
        assert_eq!(metrics.mean_interval_score, None);
        let w0 = super::super::regression_conformal_metrics(&truth, &interval, JointMax).unwrap();
        assert_eq!(w0[0].median_width, None);
    }

    #[test]
    fn noncontiguous_groups_keep_row_order_and_their_own_ranks() {
        let result = calibrate(
            &column(&[5.0, -1.0, 3.0, 2.0, -4.0]),
            &column(&[0.0; 5]),
            &[0.5, 0.75],
            Marginal,
            Some(&keys(&["b", "a", "b", "a", "b"])),
        )
        .unwrap();
        let expected = |scores: &[f64], radii: [ConformalRadius; 2]| CalibrationScores {
            scores: scores.to_vec(),
            radii: radii.to_vec(),
        };
        assert_eq!(
            result.all,
            expected(&[5.0, 1.0, 3.0, 2.0, 4.0], [Finite(3.0), Finite(5.0)])
        );
        assert_eq!(
            result.groups,
            BTreeMap::from([
                (
                    "a".to_owned(),
                    expected(&[1.0, 2.0], [Finite(2.0), Unbounded])
                ),
                (
                    "b".to_owned(),
                    expected(&[5.0, 3.0, 4.0], [Finite(4.0), Finite(5.0)])
                ),
            ])
        );
    }

    #[test]
    fn repeated_scans_give_one_score_per_unit() {
        // Row scores 1, 5, 2, 3, 4, 0.5. The largest of each specimen: 5, 3, 4. For n scores the
        // rank is ceil((n + 1) * coverage): 2, 3 and 4 of 3 for these coverages.
        let truth = column(&[1.0, -5.0, 2.0, 3.0, 4.0, -0.5]);
        let points = column(&[0.0; 6]);
        let coverages = [0.5, 0.75, 0.9];
        let units = keys(&["a", "a", "b", "b", "c", "c"]);
        let expected = |scores: &[f64], radii: [ConformalRadius; 3]| CalibrationScores {
            scores: scores.to_vec(),
            radii: radii.to_vec(),
        };
        let by_unit = |groups: Option<&[String]>, units: &[String]| {
            calibrate_units(&truth, &points, &coverages, Marginal, groups, units).unwrap()
        };
        let result = by_unit(None, &units);
        assert_eq!(
            result.all,
            expected(&[5.0, 3.0, 4.0], [Finite(4.0), Finite(5.0), Unbounded])
        );
        assert!(result.groups.is_empty());

        // The rows of a unit need not be adjacent. Unit `b` is in both groups: 2 in `x`, 3 in `y`.
        let groups = keys(&["x", "x", "x", "y", "y", "y"]);
        let result = by_unit(Some(&groups), &units);
        assert_eq!(
            result.groups,
            BTreeMap::from([
                (
                    "x".to_owned(),
                    expected(&[5.0, 2.0], [Finite(5.0), Unbounded, Unbounded])
                ),
                (
                    "y".to_owned(),
                    expected(&[3.0, 4.0], [Finite(4.0), Unbounded, Unbounded])
                ),
            ])
        );
        let result = by_unit(None, &keys(&["a", "b", "c", "a", "b", "c"]));
        assert_eq!(result.all.scores, [3.0, 5.0, 2.0]);

        // One row per unit is the calibration without units.
        let rows = keys(&["1", "2", "3", "4", "5", "6"]);
        assert_eq!(
            by_unit(Some(&groups), &rows),
            calibrate(&truth, &points, &coverages, Marginal, Some(&groups)).unwrap()
        );

        let refused = |units: &[String]| {
            calibrate_units(&truth, &points, &coverages, Marginal, None, units).unwrap_err()
        };
        assert_eq!(
            refused(&units[..5]),
            ConformalError::UnitKeyCount {
                expected: 6,
                actual: 5
            }
        );
        assert_eq!(
            refused(&keys(&["a", "a", "", "b", "c", "c"])),
            ConformalError::EmptyUnitKey { row: 2 }
        );
    }

    #[test]
    fn class_sets_keep_the_classes_before_the_calibrated_mass() {
        // Sorted masses before each class: 0, 0.5, 0.75 in row 0. Rows 1 and 2 hold ties.
        let probabilities = [
            vec![0.25, 0.5, 0.25],
            vec![0.125, 0.4375, 0.4375],
            vec![0.0, 1.0, 0.0],
        ];
        let scores = class_scores(&probabilities).unwrap();
        assert_eq!(
            scores,
            [
                vec![0.5, 0.0, 0.5],
                vec![0.875, 0.0, 0.0],
                vec![1.0, 0.0, 1.0]
            ]
        );
        // Scores of the observed classes: 0.5, 0.875 and 0. Rank 2 of 3 at 0.5, 3 at 0.75, 4 at 0.9.
        let observed = [scores[0][2], scores[1][0], scores[2][1]];
        let result = calibrate_scores(&observed, &[0.5, 0.75, 0.9], None, None).unwrap();
        assert_eq!(result.all.radii, [Finite(0.5), Finite(0.875), Unbounded]);

        let set = |radius| class_sets(&probabilities, radius, None).unwrap();
        assert_eq!(
            set(Finite(0.5)),
            [
                [true, true, true],
                [false, true, true],
                [false, true, false]
            ]
        );
        assert_eq!(
            set(Finite(0.0)),
            [
                [false, true, false],
                [false, true, true],
                [false, true, false]
            ]
        );
        assert_eq!(set(Unbounded), [[true; 3]; 3]);
        assert_eq!(
            class_scores(&[vec![0.5, 1.5]]),
            Err(ConformalError::InvalidProbability { row: 0, class: 1 })
        );
        let radii = BTreeMap::from([("a".to_owned(), Finite(0.0))]);
        assert!(matches!(
            class_sets(
                &probabilities,
                Unbounded,
                Some((&keys(&["a", "a", "b"]), &radii))
            ),
            Err(ConformalError::UnknownGroup { row: 2, .. })
        ));
    }

    #[test]
    fn a_unit_is_covered_when_all_its_rows_are() {
        let truth = [vec![0.0, 1.0], vec![0.0, 1.5], vec![-1.0, 0.0]];
        let interval = apply(&vec![vec![0.0; 2]; 3], 0.5, Finite(1.0), None).unwrap();
        let covered = covered_rows(&truth, &interval);
        assert_eq!(covered, [true, false, true]);
        let units = |names: &[&str]| covered_units(&covered, &keys(names));
        assert_eq!(units(&["a", "a", "b"]), Ok((1, 2)));
        assert_eq!(units(&["a", "b", "a"]), Ok((1, 2)));
        assert_eq!(units(&["a", "b", "c"]), Ok((2, 3)));
        assert!(units(&["a"]).is_err());
    }

    #[test]
    fn the_smallest_calibration_size_has_a_finite_radius() {
        use super::super::minimum_conformal_sample_count as minimum;
        // A binary64 quotient 0.9 / (1 - 0.9) would give 10.
        for (coverage, count) in [
            (0.1, 1),
            (0.5, 1),
            (0.8, 4),
            (0.9, 9),
            (0.95, 19),
            (0.999, 999),
        ] {
            assert_eq!(minimum(coverage), Ok(count), "{coverage}");
            let radii = |n| score_quantiles(&vec![1.0; n], &[coverage]).unwrap();
            assert_eq!(radii(count as usize), [Some(1.0)]);
            assert!(count == 1 || radii(count as usize - 1) == [None]);
        }
        assert!(minimum(1.0).is_err());
    }

    #[test]
    fn score_quantiles_share_the_exact_rank_kernel() {
        let scores = (1_u8..=24).rev().map(f64::from).collect::<Vec<_>>();
        // A binary64 product would select rank 8 for coverage 0.28.
        let coverages = [0.28, 0.96, 0.99];
        let radii = score_quantiles(&scores, &coverages).unwrap();
        assert_eq!(radii, [Some(7.0), Some(24.0), None]);

        let owner = split_absolute_residual_quantiles(
            &column(&scores),
            &coverages,
            Marginal,
            ConformalSmallSamplePolicy::Unbounded,
        )
        .unwrap();
        assert!(owner
            .iter()
            .zip(&radii)
            .all(|(quantile, radius)| quantile.radii == [calibrated_radius(*radius)]));

        let zero = score_quantiles(&[-0.0], &[0.5]).unwrap();
        assert!(matches!(zero[..], [Some(value)] if value.is_sign_positive()));
    }

    #[test]
    fn joint_max_scores_each_row_and_marginal_requires_one_target() {
        let truth = [vec![1.0, -4.0], vec![3.0, 0.0]];
        let points = [vec![0.0, 0.0], vec![0.5, 1.0]];
        let result = calibrate(&truth, &points, &[0.3, 0.5], JointMax, None).unwrap();
        assert_eq!(result.all.scores, [4.0, 2.5]);
        assert_eq!(result.all.radii, [Finite(2.5), Finite(4.0)]);
        assert!(result.groups.is_empty());
        assert_eq!(
            calibrate(&truth, &points, &[0.5], Marginal, None),
            Err(ConformalError::MarginalTargetCount { actual: 2 })
        );
    }

    #[test]
    fn apply_uses_binary64_endpoints_and_row_group_radii() {
        let points = [vec![0.1, 1.0], vec![2.0, 3.0], vec![-0.5, 0.0]];
        let shared = apply(&points, 0.9, Finite(0.2), None).unwrap();
        assert_eq!(shared.coverage, 0.9);
        assert_eq!(shared.cells[0], [cell(0.1, 0.2), cell(1.0, 0.2)]);
        // W0 decimal arithmetic gives 0.3 here.
        assert_eq!(shared.cells[0][0].endpoints().1, Some(0.1 + 0.2));
        assert_ne!(shared.cells[0][0].endpoints().1, Some(0.3));

        let radii = BTreeMap::from([
            ("a".to_owned(), Finite(0.2)),
            ("b".to_owned(), Unbounded),
            ("unused".to_owned(), Finite(7.0)),
        ]);
        let row_keys = keys(&["a", "b", "a"]);
        let grouped = apply(&points, 0.9, Finite(9.0), Some((&row_keys, &radii))).unwrap();
        assert_eq!(
            grouped.cells,
            [
                vec![cell(0.1, 0.2), cell(1.0, 0.2)],
                vec![RegressionIntervalCell::Unbounded; 2],
                vec![cell(-0.5, 0.2), cell(0.0, 0.2)],
            ]
        );
    }

    #[test]
    fn endpoints_beyond_binary64_are_infinite_on_one_side() {
        let bounds = |points: &[f64]| {
            let interval = apply(&column(points), 0.5, Finite(1e308), None).unwrap();
            let metrics = evaluate(&column(points), &interval).unwrap();
            let cells = interval.cells.iter().map(|row| row[0]).collect::<Vec<_>>();
            (cells, metrics)
        };
        let finite = |lower, upper| RegressionIntervalCell::Finite { lower, upper };
        let (cells, metrics) = bounds(&[1e308, -1e308]);
        assert_eq!(
            cells,
            [finite(0.0, f64::INFINITY), finite(f64::NEG_INFINITY, 0.0)]
        );
        assert_eq!(metrics.observed_coverage, 1.0);
        assert_eq!(metrics.mean_width, Some(f64::INFINITY));
        assert_eq!(metrics.median_width, Some(f64::INFINITY));
        assert_eq!(metrics.mean_interval_score, Some(f64::INFINITY));

        // Finite endpoints, width 2e308.
        let (cells, metrics) = bounds(&[0.0]);
        assert_eq!(cells, [finite(-1e308, 1e308)]);
        assert_eq!(metrics.mean_width, Some(f64::INFINITY));

        // Only the miss penalty exceeds the range: the widths stay finite.
        let narrow = apply(&column(&[0.0, 0.0]), 0.5, Finite(1.0), None).unwrap();
        let metrics = evaluate(&column(&[1e308, 1.0]), &narrow).unwrap();
        assert_eq!(metrics.mean_width, Some(2.0));
        assert_eq!(metrics.mean_interval_score, Some(f64::INFINITY));
        assert_eq!((metrics.n_missed_above, metrics.n_covered), (1, 1));
        let row = serde_json::to_value(metrics).unwrap();
        assert_eq!(row["mean_width"], 2.0);
        assert_eq!(
            row.get("mean_interval_score"),
            Some(&serde_json::Value::Null)
        );

        assert!(apply(&[], 0.5, Finite(1.0), None).unwrap().cells.is_empty());
    }

    #[test]
    fn calibration_refuses_invalid_inputs() {
        let one = column(&[1.0]);
        let two = column(&[1.0, 2.0]);
        let run = |truth: &[Vec<f64>], points: &[Vec<f64>], group_keys: Option<&[String]>| {
            calibrate(truth, points, &[0.5], JointMax, group_keys).unwrap_err()
        };
        assert!(matches!(
            run(&[], &[], None),
            ConformalError::EmptyMatrix { .. }
        ));
        assert!(matches!(
            run(&two, &one, None),
            ConformalError::MatrixRowCountMismatch { .. }
        ));
        assert!(matches!(
            run(&one, &[vec![1.0, 2.0]], None),
            ConformalError::MatrixTargetCountMismatch { .. }
        ));
        assert!(matches!(
            run(&one, &column(&[f64::NAN]), None),
            ConformalError::NonFiniteMatrixValue { .. }
        ));
        assert!(matches!(
            run(&column(&[f64::MAX]), &column(&[-f64::MAX]), None),
            ConformalError::ArithmeticOverflow { .. }
        ));
        assert_eq!(
            run(&two, &two, Some(&keys(&["a"]))),
            ConformalError::GroupKeyCount {
                expected: 2,
                actual: 1
            }
        );
        assert_eq!(
            run(&two, &two, Some(&keys(&["a", ""]))),
            ConformalError::EmptyGroupKey { row: 1 }
        );

        assert!(matches!(
            score_quantiles(&[], &[0.5]),
            Err(ConformalError::EmptyMatrix { .. })
        ));
        assert_eq!(
            score_quantiles(&[1.0, -1.0], &[0.25, 0.5, 0.75]).unwrap(),
            [Some(-1.0), Some(1.0), None]
        );
        assert!(matches!(
            score_quantiles(&[f64::INFINITY], &[0.5]),
            Err(ConformalError::NonFiniteMatrixValue { .. })
        ));
        assert_eq!(
            score_quantiles(&[1.0], &[0.5, 0.5]),
            Err(ConformalError::NonIncreasingCoverage { index: 1 })
        );
    }

    #[test]
    fn application_refuses_invalid_inputs_without_group_fallback() {
        let points = column(&[1.0, 2.0]);
        let radii = BTreeMap::from([("a".to_owned(), Finite(1.0))]);
        assert_eq!(
            apply(
                &points,
                0.9,
                Finite(1.0),
                Some((&keys(&["a", "A"]), &radii))
            ),
            Err(ConformalError::UnknownGroup {
                row: 1,
                group: "A".to_owned()
            })
        );
        assert_eq!(
            apply(&points, 0.9, Finite(1.0), Some((&keys(&["a"]), &radii))),
            Err(ConformalError::GroupKeyCount {
                expected: 2,
                actual: 1
            })
        );
        let invalid = BTreeMap::from([("a".to_owned(), Finite(f64::INFINITY))]);
        assert_eq!(
            apply(
                &points,
                0.9,
                Unbounded,
                Some((&keys(&["a", "a"]), &invalid))
            ),
            Err(ConformalError::InvalidGroupRadius {
                group: "a".to_owned()
            })
        );
        for radius in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                apply(&points, 0.9, Finite(radius), None),
                Err(ConformalError::InvalidRadius { .. })
            ));
        }
        assert!(matches!(
            apply(&column(&[f64::NAN]), 0.9, Unbounded, None),
            Err(ConformalError::NonFiniteMatrixValue { .. })
        ));
        assert_eq!(
            apply(&points, 1.0, Unbounded, None),
            Err(ConformalError::InvalidCoverage { index: 0 })
        );
    }
}
