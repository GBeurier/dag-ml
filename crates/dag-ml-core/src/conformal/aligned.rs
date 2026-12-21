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

use super::{
    calibrated_radius, checked_finite, conformal_order_statistic, conformal_sample_count,
    normalized_zero, validate_conformal_coverages, validate_finite_matrix, ConformalError,
    ConformalMultiTargetPolicy, ConformalRadius, RegressionConformalInterval,
    RegressionIntervalCell,
};

/// Nonconformity scores in calibration row order, with one radius per coverage.
#[derive(Clone, Debug, PartialEq)]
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
    validate_conformal_coverages(coverages)?;
    if let Some(keys) = group_keys {
        validate_group_keys(keys, truth.len())?;
    }

    let scores = truth
        .iter()
        .zip(points)
        .map(|(truth, points)| row_score(truth, points))
        .collect::<Result<Vec<_>, _>>()?;

    let mut group_scores = BTreeMap::<&str, Vec<f64>>::new();
    for (key, score) in group_keys.unwrap_or_default().iter().zip(&scores) {
        group_scores.entry(key).or_default().push(*score);
    }
    let groups = group_scores
        .into_iter()
        .map(|(key, scores)| Ok((key.to_owned(), calibration_scores(scores, coverages)?)))
        .collect::<Result<BTreeMap<_, _>, ConformalError>>()?;
    Ok(AlignedCalibration {
        all: calibration_scores(scores, coverages)?,
        groups,
    })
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
    validate_conformal_coverages(coverages)?;
    validated_score_quantiles(scores, coverages)
}

/// Apply binary64 `point - radius` and `point + radius` at one coverage.
///
/// Without `groups`, `radius` applies to every row. With `groups`, given as the
/// row keys and the radius of each group, every row uses its own group radius.
/// `radius` is then validated but never applied: an unknown key is refused.
/// Unbounded radii give unbounded cells; a finite endpoint that overflows is
/// refused. A radius below the resolution of its point may be absorbed.
pub fn apply(
    points: &[Vec<f64>],
    coverage: f64,
    radius: ConformalRadius,
    groups: Option<(&[String], &BTreeMap<String, ConformalRadius>)>,
) -> Result<RegressionConformalInterval, ConformalError> {
    validate_finite_matrix(points, "point predictions", false)?;
    validate_conformal_coverages(&[coverage])?;
    if !is_valid_radius(radius) {
        return Err(ConformalError::InvalidRadius {
            coverage_index: 0,
            radius_index: 0,
        });
    }
    if let Some((keys, radii)) = groups {
        validate_group_keys(keys, points.len())?;
        if let Some((group, _)) = radii.iter().find(|(_, radius)| !is_valid_radius(**radius)) {
            return Err(ConformalError::InvalidGroupRadius {
                group: group.clone(),
            });
        }
    }

    let cells = points
        .iter()
        .enumerate()
        .map(|(row, points)| {
            let radius = match groups {
                None => radius,
                Some((keys, radii)) => {
                    *radii
                        .get(&keys[row])
                        .ok_or_else(|| ConformalError::UnknownGroup {
                            row,
                            group: keys[row].clone(),
                        })?
                }
            };
            points
                .iter()
                .map(|point| interval_cell(*point, radius))
                .collect::<Result<Vec<_>, ConformalError>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(RegressionConformalInterval { coverage, cells })
}

/// Row coverage and cell diagnostics of one physical-sample interval.
/// A missing width or score denotes an unbounded statistic.
#[derive(Clone, Debug, PartialEq)]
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
/// median width, even though its mean width and score are unbounded.
pub fn evaluate(
    truth: &[Vec<f64>],
    interval: &RegressionConformalInterval,
) -> Result<AlignedMetrics, ConformalError> {
    let mut rows =
        super::interval_measurements(truth, interval, ConformalMultiTargetPolicy::JointMax)?;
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

fn is_valid_radius(radius: ConformalRadius) -> bool {
    match radius {
        ConformalRadius::Finite(value) => value.is_finite() && value >= 0.0,
        ConformalRadius::Unbounded => true,
    }
}

fn interval_cell(
    point: f64,
    radius: ConformalRadius,
) -> Result<RegressionIntervalCell, ConformalError> {
    let ConformalRadius::Finite(radius) = radius else {
        return Ok(RegressionIntervalCell::Unbounded);
    };
    let radius = normalized_zero(radius);
    Ok(RegressionIntervalCell::Finite {
        lower: checked_finite(point - radius, "finite conformal lower endpoint")?,
        upper: checked_finite(point + radius, "finite conformal upper endpoint")?,
    })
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
            apply(&column(&[f64::MAX]), 0.9, Finite(f64::MAX), None),
            Err(ConformalError::ArithmeticOverflow { .. })
        ));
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
