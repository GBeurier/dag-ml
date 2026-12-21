//! Standalone, host-declared regression prediction result (version 1).
//!
//! This contract lets a reader inspect real predictions, and optionally their
//! split-conformal intervals, without a training environment, a predictor
//! package or a replay. It is independent of
//! [`crate::conformal_runtime::ConformalPresentationV2`], which stays bound to
//! an owner-validated package. Calibration facts recorded here are declared by
//! the host: DAG-ML checks their consistency, not their origin.
//!
//! Ranks and bounds are never stored. The rank follows from the calibration
//! sample count and the coverage. Bounds are derived on read with binary64
//! arithmetic, `lower = point - radius` and `upper = point + radius`, each
//! rounded once to nearest even. This matches Python `float64` arrays and
//! differs from the decimal arithmetic of
//! [`crate::conformal::apply_split_absolute_residual`]: `0.1 + 0.2` is
//! `0.30000000000000004` here and `0.3` there. A radius below the resolution
//! of its point may be absorbed on one or both sides.

use std::collections::BTreeSet;

use serde::{Deserialize, Deserializer, Serialize};

use crate::conformal::{
    finite_sample_conformal_rank, validate_conformal_coverages, validate_finite_matrix,
    validate_quantiles, ConformalError, ConformalMultiTargetPolicy, ConformalRadius,
    ConformalSmallSamplePolicy, SplitConformalQuantile,
};
use crate::error::{DagMlError, Result};
use crate::training::tcv1_fingerprint_without;

#[path = "standalone_classification.rs"]
mod classification;

pub use classification::{
    StandaloneClassificationPredictionBlockV1, StandaloneClassificationPredictionV1,
    StandaloneClassificationProbabilitiesV1, STANDALONE_CLASSIFICATION_PREDICTION_PROFILE,
    STANDALONE_CLASSIFICATION_PREDICTION_SCHEMA_VERSION,
};

pub const STANDALONE_REGRESSION_PREDICTION_SCHEMA_VERSION: u32 = 1;

const RESULT_FINGERPRINT_FIELD: &str = "result_fingerprint";
const RESULT_LABEL: &str = "standalone regression prediction";

/// Who vouches for the calibration. Owner verification is not expressible.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandaloneCalibrationAuthority {
    HostDeclared,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandaloneCalibrationMethod {
    SplitAbsoluteResidual,
}

/// Calibration unit. Grouped calibration is outside version 1.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandaloneCalibrationUnit {
    PhysicalSample,
}

/// Arithmetic that defines the interval endpoints.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StandaloneIntervalArithmetic {
    /// One binary64 subtraction and one binary64 addition per cell.
    Binary64PointMinusPlusRadius,
}

/// Host evidence behind the declared calibration.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneCalibrationSource {
    /// Host-defined name of the format or procedure that was fingerprinted.
    pub profile: String,
    /// Lowercase SHA-256 of that source.
    pub fingerprint: String,
}

/// Calibrated radii for one coverage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneQuantileV1 {
    pub coverage: f64,
    /// One radius per target for [`ConformalMultiTargetPolicy::Marginal`], or
    /// one shared radius for [`ConformalMultiTargetPolicy::JointMax`]. `None`
    /// means unbounded, exactly when the finite-sample rank exceeds the
    /// calibration sample count. The member is required, even when null.
    #[serde(deserialize_with = "required_nullable")]
    pub radii: Option<Vec<f64>>,
}

/// Interval bounds for every prediction cell at one coverage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneIntervalV1 {
    pub coverage: f64,
    /// `None` means unbounded. The member is required, even when null.
    #[serde(deserialize_with = "required_nullable")]
    pub bounds: Option<StandaloneBoundsV1>,
}

/// Finite endpoints, each matrix shaped like the point predictions.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneBoundsV1 {
    pub lower: Vec<Vec<f64>>,
    pub upper: Vec<Vec<f64>>,
}

/// Host-declared split-conformal calibration summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneSplitConformalCalibrationV1 {
    pub authority: StandaloneCalibrationAuthority,
    pub source: StandaloneCalibrationSource,
    pub method: StandaloneCalibrationMethod,
    pub unit: StandaloneCalibrationUnit,
    pub interval_arithmetic: StandaloneIntervalArithmetic,
    /// Number of physical samples in the calibration set.
    pub calibration_sample_count: u64,
    pub multi_target_policy: ConformalMultiTargetPolicy,
    pub small_sample_policy: ConformalSmallSamplePolicy,
    /// One record per coverage, in strictly increasing coverage order.
    pub quantiles: Vec<StandaloneQuantileV1>,
}

/// Prediction content submitted by a host.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneRegressionPredictionBlockV1 {
    pub schema_version: u32,
    /// Target names in column order, under the same rule as `sample_labels`.
    pub target_names: Option<Vec<String>>,
    /// User labels in row order: non-empty, trimmed, without NUL and unique
    /// byte for byte. They are not DAG-ML sample identities.
    pub sample_labels: Option<Vec<String>>,
    /// Point predictions, one row per sample and one column per target.
    pub points: Vec<Vec<f64>>,
    pub calibration: Option<StandaloneSplitConformalCalibrationV1>,
}

impl StandaloneRegressionPredictionBlockV1 {
    /// Validate the block, including that every finite bound is representable.
    pub fn validate(&self) -> Result<()> {
        self.validate_with(None)
    }

    fn validate_with(&self, supplied: Option<&[StandaloneIntervalV1]>) -> Result<()> {
        if self.schema_version != STANDALONE_REGRESSION_PREDICTION_SCHEMA_VERSION {
            return refuse(format!(
                "unsupported schema version {}, expected {STANDALONE_REGRESSION_PREDICTION_SCHEMA_VERSION}",
                self.schema_version
            ));
        }
        let target_count =
            validate_finite_matrix(&self.points, "point predictions", false).or_else(refuse)?;
        validate_labels("target names", self.target_names.as_deref(), target_count)
            .or_else(refuse)?;
        validate_labels(
            "sample labels",
            self.sample_labels.as_deref(),
            self.points.len(),
        )
        .or_else(refuse)?;

        let Some(calibration) = &self.calibration else {
            if supplied.is_some() {
                return refuse("materialized bounds require a calibration summary");
            }
            return Ok(());
        };
        calibration.validate(target_count)?;
        if let Some(supplied) = supplied {
            if supplied.len() != calibration.quantiles.len() {
                return refuse(format!(
                    "materialized bounds have {} coverages, expected {}",
                    supplied.len(),
                    calibration.quantiles.len()
                ));
            }
        }
        for (index, quantile) in calibration.quantiles.iter().enumerate() {
            let supplied = supplied.map(|intervals| &intervals[index]);
            self.validate_interval(calibration, quantile, supplied)?;
        }
        Ok(())
    }

    /// Check one coverage, and compare supplied bounds bit for bit.
    fn validate_interval(
        &self,
        calibration: &StandaloneSplitConformalCalibrationV1,
        quantile: &StandaloneQuantileV1,
        supplied: Option<&StandaloneIntervalV1>,
    ) -> Result<()> {
        let coverage = quantile.coverage;
        if let Some(supplied) = supplied {
            if supplied.coverage.to_bits() != coverage.to_bits() {
                return refuse(format!(
                    "materialized bounds have coverage {} where {coverage} is expected",
                    supplied.coverage
                ));
            }
            if supplied.bounds.is_some() != quantile.radii.is_some() {
                return refuse(format!(
                    "materialized bounds at coverage {coverage} must be null exactly when the radii are null"
                ));
            }
        }
        let Some(radii) = &quantile.radii else {
            return Ok(());
        };
        let supplied = supplied.and_then(|interval| interval.bounds.as_ref());
        if supplied
            .is_some_and(|bounds| !self.has_shape(&bounds.lower) || !self.has_shape(&bounds.upper))
        {
            return refuse(format!(
                "materialized bounds at coverage {coverage} do not match the prediction shape"
            ));
        }
        for (row, points) in self.points.iter().enumerate() {
            for (target, point) in points.iter().copied().enumerate() {
                let (lower, upper) = calibration.endpoints(radii, target, point);
                if !lower.is_finite() || !upper.is_finite() {
                    return refuse(format!(
                        "interval at coverage {coverage}, row {row}, target {target} overflows binary64"
                    ));
                }
                let Some(bounds) = supplied else { continue };
                let actual = (bounds.lower[row][target], bounds.upper[row][target]);
                if actual.0.to_bits() != lower.to_bits() || actual.1.to_bits() != upper.to_bits() {
                    return refuse(format!(
                        "materialized bounds at coverage {coverage}, row {row}, target {target} are {actual:?}, expected {:?}",
                        (lower, upper)
                    ));
                }
            }
        }
        Ok(())
    }

    fn has_shape(&self, matrix: &[Vec<f64>]) -> bool {
        matrix.len() == self.points.len()
            && matrix
                .iter()
                .zip(&self.points)
                .all(|(actual, points)| actual.len() == points.len())
    }
}

impl StandaloneSplitConformalCalibrationV1 {
    fn validate(&self, target_count: usize) -> Result<()> {
        if self.source.profile.trim().is_empty() {
            return refuse("calibration source profile must be non-empty");
        }
        if self.source.fingerprint.len() != 64
            || !self
                .source
                .fingerprint
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        {
            return refuse("calibration source fingerprint must be lowercase SHA-256");
        }
        let coverages: Vec<f64> = self.quantiles.iter().map(|q| q.coverage).collect();
        validate_conformal_coverages(&coverages).or_else(refuse)?;

        let sample_count = self.calibration_sample_count;
        let radius_count = match self.multi_target_policy {
            ConformalMultiTargetPolicy::Marginal => target_count,
            ConformalMultiTargetPolicy::JointMax => 1,
        };
        let mut ranked = Vec::with_capacity(self.quantiles.len());
        for StandaloneQuantileV1 { coverage, radii } in &self.quantiles {
            let rank = finite_sample_conformal_rank(sample_count, *coverage).or_else(refuse)?;
            let unbounded = rank > sample_count;
            if unbounded && self.small_sample_policy == ConformalSmallSamplePolicy::Error {
                return refuse(ConformalError::SmallSampleRank { rank, sample_count });
            }
            if radii.is_none() != unbounded {
                return refuse(format!(
                    "radii at coverage {coverage} must be null exactly when rank {rank} exceeds the {sample_count} calibration samples"
                ));
            }
            // Absolute residuals have no negative zero, and its sign would
            // change the sign of a derived zero endpoint.
            if radii
                .iter()
                .flatten()
                .any(|radius| radius.to_bits() == (-0.0_f64).to_bits())
            {
                return refuse(format!("radius at coverage {coverage} is negative zero"));
            }
            ranked.push(SplitConformalQuantile {
                coverage: *coverage,
                rank,
                radii: match radii {
                    Some(radii) => radii.iter().copied().map(ConformalRadius::Finite).collect(),
                    None => vec![ConformalRadius::Unbounded; radius_count],
                },
            });
        }
        // Radius counts, values and nesting.
        validate_quantiles(&ranked, target_count, self.multi_target_policy).or_else(refuse)?;
        // Equal ranks select the same order statistic.
        for pair in ranked.windows(2) {
            if pair[0].rank == pair[1].rank && pair[0].radii != pair[1].radii {
                return refuse(format!(
                    "radii at coverage {} differ from the preceding coverage at the same rank",
                    pair[1].coverage
                ));
            }
        }
        Ok(())
    }

    /// Bounds of one cell, for radii whose count matches the target policy.
    fn endpoints(&self, radii: &[f64], target: usize, point: f64) -> (f64, f64) {
        let radius = match self.multi_target_policy {
            ConformalMultiTargetPolicy::Marginal => radii[target],
            ConformalMultiTargetPolicy::JointMax => radii[0],
        };
        (point - radius, point + radius)
    }
}

/// Admitted standalone result.
///
/// Values come only from [`Self::admit`] or deserialization, which verifies the
/// content and its fingerprint, so the content is always validated.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ResultWire")]
pub struct StandaloneRegressionPredictionV1 {
    prediction: StandaloneRegressionPredictionBlockV1,
    result_fingerprint: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResultWire {
    prediction: StandaloneRegressionPredictionBlockV1,
    result_fingerprint: String,
}

impl TryFrom<ResultWire> for StandaloneRegressionPredictionV1 {
    type Error = DagMlError;

    fn try_from(wire: ResultWire) -> Result<Self> {
        let result = Self::admit(wire.prediction, None)?;
        if wire.result_fingerprint != result.result_fingerprint {
            return refuse("result fingerprint does not match its content");
        }
        Ok(result)
    }
}

impl StandaloneRegressionPredictionV1 {
    /// Validate a block and seal it with its result fingerprint.
    ///
    /// When the host supplies already materialized `bounds`, they must equal
    /// the derived intervals for every coverage and cell, bit for bit and
    /// including the sign of zero. They are compared and not retained.
    pub fn admit(
        prediction: StandaloneRegressionPredictionBlockV1,
        bounds: Option<&[StandaloneIntervalV1]>,
    ) -> Result<Self> {
        prediction.validate_with(bounds)?;
        let mut result = Self {
            prediction,
            result_fingerprint: String::new(),
        };
        result.result_fingerprint =
            tcv1_fingerprint_without(&result, RESULT_FINGERPRINT_FIELD, RESULT_LABEL)?;
        Ok(result)
    }

    pub fn prediction(&self) -> &StandaloneRegressionPredictionBlockV1 {
        &self.prediction
    }

    /// TCV1 fingerprint of the serialized result without this field.
    ///
    /// It covers the schema version, names, labels, points and calibration.
    /// This is a TCV1 value identity, not a byte identity. `-0.0` and `0.0` are
    /// encoded identically, although the sign of a zero point can change the
    /// sign of a derived zero bound. Text is encoded in Unicode NFC, although
    /// labels are compared byte for byte. A store must bind the actual bytes
    /// separately.
    pub fn result_fingerprint(&self) -> &str {
        &self.result_fingerprint
    }

    /// Derive the intervals in coverage order, or an empty list when the
    /// result has no calibration.
    pub fn intervals(&self) -> Vec<StandaloneIntervalV1> {
        let Some(calibration) = &self.prediction.calibration else {
            return Vec::new();
        };
        calibration
            .quantiles
            .iter()
            .map(|quantile| StandaloneIntervalV1 {
                coverage: quantile.coverage,
                bounds: quantile.radii.as_deref().map(|radii| {
                    let (lower, upper) = self
                        .prediction
                        .points
                        .iter()
                        .map(|points| {
                            points
                                .iter()
                                .enumerate()
                                .map(|(target, point)| calibration.endpoints(radii, target, *point))
                                .unzip::<f64, f64, Vec<f64>, Vec<f64>>()
                        })
                        .unzip();
                    StandaloneBoundsV1 { lower, upper }
                }),
            })
            .collect()
    }
}

/// Require a nullable member to be present; serde otherwise reads a missing
/// `Option` member as `None`.
fn required_nullable<'de, D, T>(deserializer: D) -> std::result::Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::deserialize(deserializer)
}

fn validate_labels(
    what: &str,
    labels: Option<&[String]>,
    expected: usize,
) -> std::result::Result<(), String> {
    let Some(labels) = labels else {
        return Ok(());
    };
    if labels.len() != expected {
        return Err(format!(
            "{} {what} do not match the prediction shape, expected {expected}",
            labels.len()
        ));
    }
    let mut seen = BTreeSet::new();
    for label in labels {
        if label.is_empty() || label.trim() != label || label.contains('\0') {
            return Err(format!(
                "{what} must be non-empty, trimmed and without NUL, got {label:?}"
            ));
        }
        if !seen.insert(label) {
            return Err(format!("{what} must be unique, got {label:?} twice"));
        }
    }
    Ok(())
}

fn refuse<T>(reason: impl std::fmt::Display) -> Result<T> {
    Err(DagMlError::RuntimeValidation(format!(
        "{RESULT_LABEL}: {reason}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conformal::apply_split_absolute_residual;

    type Block = StandaloneRegressionPredictionBlockV1;
    type Admitted = StandaloneRegressionPredictionV1;

    fn quantile(coverage: f64, radii: Option<&[f64]>) -> StandaloneQuantileV1 {
        StandaloneQuantileV1 {
            coverage,
            radii: radii.map(<[f64]>::to_vec),
        }
    }

    fn interval(coverage: f64, lower: &[[f64; 2]], upper: &[[f64; 2]]) -> StandaloneIntervalV1 {
        let matrix = |rows: &[[f64; 2]]| rows.iter().map(|row| row.to_vec()).collect();
        StandaloneIntervalV1 {
            coverage,
            bounds: Some(StandaloneBoundsV1 {
                lower: matrix(lower),
                upper: matrix(upper),
            }),
        }
    }

    /// Two targets, four calibration samples, ranks 3, 4 and 5.
    fn block() -> Block {
        Block {
            schema_version: 1,
            target_names: Some(vec!["protein".into(), "moisture".into()]),
            sample_labels: Some(vec!["Thé vert n° 12".into(), "s1".into()]),
            points: vec![vec![0.1, 10.0], vec![-0.0, -3.0]],
            calibration: Some(StandaloneSplitConformalCalibrationV1 {
                authority: StandaloneCalibrationAuthority::HostDeclared,
                source: StandaloneCalibrationSource {
                    profile: "example.calibration.v1".into(),
                    fingerprint: "a".repeat(64),
                },
                method: StandaloneCalibrationMethod::SplitAbsoluteResidual,
                unit: StandaloneCalibrationUnit::PhysicalSample,
                interval_arithmetic: StandaloneIntervalArithmetic::Binary64PointMinusPlusRadius,
                calibration_sample_count: 4,
                multi_target_policy: ConformalMultiTargetPolicy::Marginal,
                small_sample_policy: ConformalSmallSamplePolicy::Unbounded,
                quantiles: vec![
                    quantile(0.5, Some(&[0.0, 1.0])),
                    quantile(0.8, Some(&[0.2, 1.5])),
                    quantile(0.95, None),
                ],
            }),
        }
    }

    fn calibration(block: &mut Block) -> &mut StandaloneSplitConformalCalibrationV1 {
        block.calibration.as_mut().unwrap()
    }

    fn assert_refused(edit: impl FnOnce(&mut Block), reason: &str) {
        let mut block = block();
        edit(&mut block);
        let error = block.validate().unwrap_err().to_string();
        assert!(error.contains(reason), "expected `{reason}` in `{error}`");
    }

    #[test]
    fn admits_ordered_multi_target_bounds_and_round_trips() {
        let bounds = vec![
            interval(
                0.5,
                &[[0.1, 9.0], [-0.0, -4.0]],
                &[[0.1, 11.0], [0.0, -2.0]],
            ),
            interval(
                0.8,
                &[[-0.1, 8.5], [-0.2, -4.5]],
                &[[0.30000000000000004, 11.5], [0.2, -1.5]],
            ),
            StandaloneIntervalV1 {
                coverage: 0.95,
                bounds: None,
            },
        ];
        let result = Admitted::admit(block(), Some(&bounds)).unwrap();
        assert_eq!(result.intervals(), bounds);
        // Admission compares bits, so this also covers the sign of zero.
        Admitted::admit(block(), Some(&result.intervals())).unwrap();

        let json = serde_json::to_string(&result).unwrap();
        assert!(!json.contains("lower") && !json.contains("rank"));
        let restored: Admitted = serde_json::from_str(&json).unwrap();
        assert_eq!(restored, result);
        Admitted::admit(block(), Some(&restored.intervals())).unwrap();
    }

    #[test]
    fn refuses_bounds_that_differ_in_any_bit_order_or_shape() {
        fn finite(interval: &mut StandaloneIntervalV1) -> &mut StandaloneBoundsV1 {
            interval.bounds.as_mut().unwrap()
        }
        let derived = Admitted::admit(block(), None).unwrap().intervals();
        let edits: [fn(&mut Vec<StandaloneIntervalV1>); 8] = [
            // Signed zero: the derived lower endpoint is -0.0.
            |bounds| finite(&mut bounds[0]).lower[1][0] = 0.0,
            |bounds| bounds[0].bounds = None,
            |bounds| bounds[2].bounds = bounds[1].bounds.clone(),
            |bounds| finite(&mut bounds[1]).upper.swap(0, 1),
            |bounds| finite(&mut bounds[1]).lower[1].truncate(1),
            |bounds| finite(&mut bounds[1]).upper.truncate(1),
            |bounds| bounds.swap(0, 1),
            |bounds| bounds.truncate(2),
        ];
        for (index, edit) in edits.into_iter().enumerate() {
            let mut bounds = derived.clone();
            edit(&mut bounds);
            assert!(
                Admitted::admit(block(), Some(&bounds)).is_err(),
                "edit {index}"
            );
        }

        let mut uncalibrated = block();
        uncalibrated.calibration = None;
        assert!(Admitted::admit(uncalibrated, Some(&[])).is_err());
    }

    #[test]
    fn package_decimal_bounds_are_a_different_profile() {
        let decimal = apply_split_absolute_residual(
            &[vec![0.1]],
            &[SplitConformalQuantile {
                coverage: 0.8,
                rank: 4,
                radii: vec![ConformalRadius::Finite(0.2)],
            }],
            ConformalMultiTargetPolicy::Marginal,
        )
        .unwrap();
        let upper = decimal[0].cells[0][0].endpoints().1.unwrap();
        assert_eq!(upper, 0.3);
        let mut bounds = Admitted::admit(block(), None).unwrap().intervals();
        bounds[1].bounds.as_mut().unwrap().upper[0][0] = upper;
        let error = Admitted::admit(block(), Some(&bounds)).unwrap_err();
        assert!(error.to_string().contains("coverage 0.8, row 0, target 0"));
    }

    #[test]
    fn radius_below_point_resolution_is_absorbed() {
        let mut block = block();
        block.points = vec![vec![1000.0, 1.0]];
        block.sample_labels = None;
        calibration(&mut block).quantiles = vec![quantile(0.8, Some(&[5e-14, 6e-17]))];
        let bounds = [interval(
            0.8,
            &[[1000.0, 0.9999999999999999]],
            &[[1000.0, 1.0]],
        )];
        let result = Admitted::admit(block, Some(&bounds)).unwrap();
        assert_eq!(result.intervals(), bounds);
    }

    #[test]
    fn refuses_inconsistent_calibration() {
        assert_refused(
            |b| calibration(b).small_sample_policy = ConformalSmallSamplePolicy::Error,
            "exceeds calibration size",
        );
        assert_refused(
            |b| calibration(b).quantiles[2].radii = Some(vec![2.0; 2]),
            "must be null exactly when",
        );
        assert_refused(
            |b| calibration(b).quantiles[1].radii = None,
            "must be null exactly when",
        );
        assert_refused(
            |b| calibration(b).quantiles[1].radii = Some(vec![0.2, 0.5]),
            "not nested",
        );
        // ceil(5 * 0.55) is also rank 3, so the radii must not grow.
        assert_refused(
            |b| {
                calibration(b)
                    .quantiles
                    .insert(1, quantile(0.55, Some(&[0.1, 1.0])))
            },
            "at the same rank",
        );
        assert_refused(
            |b| calibration(b).quantiles[0].radii = Some(vec![-0.0, 1.0]),
            "negative zero",
        );
        assert_refused(
            |b| calibration(b).quantiles[0].radii = Some(vec![f64::NAN, 1.0]),
            "finite and non-negative",
        );
        assert_refused(|b| calibration(b).quantiles.swap(0, 1), "strictly greater");
        assert_refused(|b| calibration(b).quantiles.clear(), "non-empty");
        assert_refused(
            |b| calibration(b).calibration_sample_count = 0,
            "sample_count must be",
        );
        assert_refused(
            |b| calibration(b).multi_target_policy = ConformalMultiTargetPolicy::JointMax,
            "expected 1",
        );
        assert_refused(
            |b| calibration(b).source.fingerprint = "A".repeat(64),
            "lowercase SHA-256",
        );
    }

    #[test]
    fn refuses_invalid_points_and_overflow() {
        assert_refused(|b| b.schema_version = 2, "unsupported schema version");
        assert_refused(|b| b.points[1].truncate(1), "rectangular");
        assert_refused(|b| b.points[0][0] = f64::NAN, "must be finite");
        assert_refused(
            |b| {
                b.points[0][1] = f64::MAX;
                calibration(b).quantiles[1].radii = Some(vec![0.2, f64::MAX]);
            },
            "coverage 0.8, row 0, target 1 overflows",
        );
    }

    #[test]
    fn labels_and_target_names_share_one_exact_rule() {
        let setters: [fn(&mut Block, Vec<String>); 2] = [
            |block, labels| block.sample_labels = Some(labels),
            |block, labels| block.target_names = Some(labels),
        ];
        for set in setters {
            for invalid in ["", " ", "protein ", "\tprotein", "pro\0tein"] {
                assert_refused(
                    |b| set(b, vec!["a".into(), invalid.into()]),
                    "must be non-empty, trimmed and without NUL",
                );
            }
            assert_refused(|b| set(b, vec!["é".into(); 2]), "must be unique");
            assert_refused(|b| set(b, vec!["a".into()]), "prediction shape");

            // Composed and decomposed spellings stay distinct, without a cap.
            let labels = vec!["\u{e9}".repeat(1000), "e\u{301}".repeat(1000)];
            let mut block = block();
            set(&mut block, labels);
            block.validate().unwrap();
        }
    }

    #[test]
    fn joint_max_shares_one_radius_and_calibration_is_optional() {
        let mut joint = block();
        let summary = calibration(&mut joint);
        summary.multi_target_policy = ConformalMultiTargetPolicy::JointMax;
        summary.quantiles = vec![quantile(0.8, Some(&[2.0])), quantile(0.95, None)];
        let intervals = Admitted::admit(joint, None).unwrap().intervals();
        let bounds = intervals[0].bounds.as_ref().unwrap();
        assert_eq!(bounds.lower[1], [-2.0, -5.0]);
        assert_eq!(bounds.upper[1], [2.0, -1.0]);
        assert_eq!(intervals[1].bounds, None);

        let points = serde_json::from_str(r#"{"schema_version":1,"points":[[1,2.5]]}"#).unwrap();
        let points = Admitted::admit(points, None).unwrap();
        assert_eq!(points.prediction().points, [[1.0, 2.5]]);
        assert!(points.intervals().is_empty());
    }

    #[test]
    fn fingerprint_binds_numeric_content_and_detects_tampering() {
        let result = Admitted::admit(block(), None).unwrap();
        let edits: [fn(&mut Block); 5] = [
            |b| b.points[0][1] = 12.0,
            |b| b.sample_labels.as_mut().unwrap().swap(0, 1),
            |b| b.target_names = None,
            |b| calibration(b).source.fingerprint = "b".repeat(64),
            |b| {
                calibration(b).quantiles.pop();
                calibration(b).small_sample_policy = ConformalSmallSamplePolicy::Error;
            },
        ];
        for edit in edits {
            let mut changed = block();
            edit(&mut changed);
            let changed = Admitted::admit(changed, None).unwrap();
            assert_ne!(changed.result_fingerprint(), result.result_fingerprint());
        }

        let json = serde_json::to_string(&result).unwrap();
        let read = |from: &str, to: &str| {
            let changed = json.replace(from, to);
            assert_ne!(changed, json);
            serde_json::from_str::<Admitted>(&changed)
        };
        assert!(read("10.0", "12.0").is_err());
        assert!(read("\"s1\"", "\"s3\"").is_err());

        // Equal numbers keep the identity, but a zero sign can reach a bound.
        assert_eq!(read("10.0", "10").unwrap(), result);
        let unsigned = read("-0.0", "0.0").unwrap();
        assert_eq!(unsigned.result_fingerprint(), result.result_fingerprint());
        let lower_zero = |result: &Admitted| {
            let bounds = result.intervals().swap_remove(0).bounds.unwrap();
            bounds.lower[1][0].to_bits()
        };
        assert_eq!(lower_zero(&result), (-0.0_f64).to_bits());
        assert_eq!(lower_zero(&unsigned), 0.0_f64.to_bits());
    }

    #[test]
    fn json_schema_is_closed() {
        fn assert_closed<T: serde::de::DeserializeOwned>(json: &str, edits: &[(&str, &str)]) {
            assert!(serde_json::from_str::<T>(json).is_ok());
            for (from, to) in edits {
                let changed = json.replacen(from, to, 1);
                assert_ne!(changed, json);
                assert!(
                    serde_json::from_str::<T>(&changed).is_err(),
                    "{from} -> {to}"
                );
            }
        }
        let result = Admitted::admit(block(), None).unwrap();
        assert_closed::<Block>(
            &serde_json::to_string(&block()).unwrap(),
            &[
                ("host_declared", "owner_verified"),
                ("physical_sample", "group"),
                ("binary64_point_minus_plus_radius", "decimal"),
                ("{", r#"{"model":"pls","#),
                (r#""coverage":0.95"#, r#""coverage":0.95,"rank":5"#),
                (r#","radii":null"#, ""),
            ],
        );
        assert_closed::<Admitted>(
            &serde_json::to_string(&result).unwrap(),
            &[("{", r#"{"model":"pls","#)],
        );
        assert_closed::<Vec<StandaloneIntervalV1>>(
            &serde_json::to_string(&result.intervals()).unwrap(),
            &[
                (r#","bounds":null"#, ""),
                (r#""bounds":null"#, r#""bounds":null,"lower":[[1.0]]"#),
                (r#"{"lower""#, r#"{"status":"finite","lower""#),
            ],
        );
    }
}
