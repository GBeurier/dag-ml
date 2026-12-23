//! Python adapter for [`dag_ml_core::conformal::aligned`].
//!
//! Unbounded radii and interval cells stay tagged in Rust. In Python they are
//! positive infinity for a radius and `-inf`/`+inf` for a pair of bounds.

use std::collections::BTreeMap;

use dag_ml_core::conformal::{
    aligned, ConformalError, ConformalMultiTargetPolicy, ConformalRadius,
    RegressionConformalInterval, RegressionIntervalCell,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::DagMlValidationError;

type Matrix = Vec<Vec<f64>>;
type ScoresAndRadii = (Vec<f64>, Vec<f64>);

/// Return order statistics of finite, possibly signed scores. Unbounded ranks yield positive infinity.
#[pyfunction]
pub(crate) fn conformal_score_quantiles(
    scores: &Bound<'_, PyAny>,
    coverages: Vec<f64>,
) -> PyResult<Vec<f64>> {
    let scores = match pyo3::buffer::PyBuffer::<f64>::get(scores) {
        Ok(buffer) if buffer.dimensions() == 1 => buffer.to_vec(scores.py())?,
        Ok(_) => {
            return Err(DagMlValidationError::new_err(
                "scores must be a one-dimensional array",
            ))
        }
        Err(_) => scores.extract::<Vec<f64>>()?,
    };
    aligned::score_quantiles(&scores, &coverages)
        .map(|quantiles| {
            quantiles
                .into_iter()
                .map(|q| q.unwrap_or(f64::INFINITY))
                .collect()
        })
        .map_err(refusal)
}

/// Return the scores and radii over all rows, then those of each group.
///
/// `unit_keys` names the specimen of each row. Its rows, for example repeated
/// scans, then give one score: the largest. The rank counts specimens.
#[pyfunction(signature = (truth, points, coverages, *, multi_target="marginal", group_keys=None, unit_keys=None))]
pub(crate) fn calibrate_aligned_conformal(
    truth: &Bound<'_, PyAny>,
    points: &Bound<'_, PyAny>,
    coverages: Vec<f64>,
    multi_target: &str,
    group_keys: Option<Vec<String>>,
    unit_keys: Option<Vec<String>>,
) -> PyResult<(ScoresAndRadii, BTreeMap<String, ScoresAndRadii>)> {
    let policy = match multi_target {
        "marginal" => ConformalMultiTargetPolicy::Marginal,
        "joint_max" => ConformalMultiTargetPolicy::JointMax,
        _ => {
            return Err(DagMlValidationError::new_err(format!(
                "multi_target must be `marginal` or `joint_max`, got `{multi_target}`"
            )))
        }
    };
    let truth = matrix(truth, "truth")?;
    let points = matrix(points, "points")?;
    let groups = group_keys.as_deref();
    let calibration = match &unit_keys {
        Some(units) => aligned::calibrate_units(&truth, &points, &coverages, policy, groups, units),
        None => aligned::calibrate(&truth, &points, &coverages, policy, groups),
    }
    .map_err(refusal)?;
    let to_python = |part: aligned::CalibrationScores| (part.scores, radii_to_python(part.radii));
    Ok((
        to_python(calibration.all),
        calibration
            .groups
            .into_iter()
            .map(|(key, part)| (key, to_python(part)))
            .collect(),
    ))
}

/// Return the lower and upper bounds at one coverage.
///
/// With groups, every row uses the radius of its own group and `radius` is
/// validated but never applied.
#[pyfunction(signature = (points, coverage, radius, *, group_keys=None, group_radii=None))]
pub(crate) fn apply_aligned_conformal(
    points: &Bound<'_, PyAny>,
    coverage: f64,
    radius: f64,
    group_keys: Option<Vec<String>>,
    group_radii: Option<BTreeMap<String, f64>>,
) -> PyResult<(Matrix, Matrix)> {
    let group_radii = group_radii.map(|radii| {
        radii
            .into_iter()
            .map(|(key, radius)| (key, radius_from_python(radius)))
            .collect::<BTreeMap<_, _>>()
    });
    let groups = match (&group_keys, &group_radii) {
        (Some(keys), Some(radii)) => Some((keys.as_slice(), radii)),
        (None, None) => None,
        _ => {
            return Err(DagMlValidationError::new_err(
                "group_keys and group_radii must be supplied together",
            ))
        }
    };
    let interval = aligned::apply(
        &matrix(points, "points")?,
        coverage,
        radius_from_python(radius),
        groups,
    )
    .map_err(refusal)?;
    Ok(interval
        .cells
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|cell| {
                    let (lower, upper) = cell.endpoints();
                    (
                        lower.unwrap_or(f64::NEG_INFINITY),
                        upper.unwrap_or(f64::INFINITY),
                    )
                })
                .unzip::<f64, f64, Vec<f64>, Vec<f64>>()
        })
        .unzip())
}

/// Return row coverage, width and interval-score metrics at one coverage.
#[pyfunction]
pub(crate) fn evaluate_aligned_conformal<'py>(
    py: Python<'py>,
    truth: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    coverage: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let truth = matrix(truth, "truth")?;
    let cells =
        interval_cells(matrix(lower, "lower")?, matrix(upper, "upper")?).map_err(refusal)?;
    let metrics = aligned::evaluate(&truth, &RegressionConformalInterval { coverage, cells })
        .map_err(refusal)?;
    let report = PyDict::new(py);
    for (key, value) in [
        ("observed_coverage", Some(metrics.observed_coverage)),
        ("coverage_gap", Some(metrics.coverage_gap)),
        ("mean_width", metrics.mean_width),
        ("median_width", metrics.median_width),
        ("mean_interval_score", metrics.mean_interval_score),
    ] {
        report.set_item(key, value.unwrap_or(f64::INFINITY))?;
    }
    for (key, count) in [
        ("n_samples", metrics.n_samples),
        ("n_covered", metrics.n_covered),
        ("n_missed_below", metrics.n_missed_below),
        ("n_missed_above", metrics.n_missed_above),
    ] {
        report.set_item(key, count)?;
    }
    Ok(report)
}

fn refusal(error: ConformalError) -> PyErr {
    DagMlValidationError::new_err(error.to_string())
}

/// Copy a 2-D input, refusing other shapes and cell types as contract errors.
fn matrix(values: &Bound<'_, PyAny>, name: &str) -> PyResult<Matrix> {
    let invalid = || DagMlValidationError::new_err(format!("{name} must be a 2-D numeric matrix"));
    crate::numeric_matrix(values, invalid).map_err(|error| {
        let py = values.py();
        if !error.is_instance_of::<PyTypeError>(py) {
            return error;
        }
        let refusal = invalid();
        refusal.set_cause(py, Some(error));
        refusal
    })
}

/// Pair bounds of equal shape. Only `-inf`/`+inf` is unbounded: the owner
/// refuses every other non-finite pair.
fn interval_cells(
    lower: Matrix,
    upper: Matrix,
) -> Result<Vec<Vec<RegressionIntervalCell>>, ConformalError> {
    const LOWER: &str = "lower";
    const UPPER: &str = "upper";
    if lower.len() != upper.len() {
        return Err(ConformalError::MatrixRowCountMismatch {
            left: LOWER,
            right: UPPER,
        });
    }
    lower
        .into_iter()
        .zip(upper)
        .map(|(lower, upper)| {
            if lower.len() != upper.len() {
                return Err(ConformalError::MatrixTargetCountMismatch {
                    left: LOWER,
                    right: UPPER,
                });
            }
            Ok(lower
                .into_iter()
                .zip(upper)
                .map(|(lower, upper)| {
                    if lower == f64::NEG_INFINITY && upper == f64::INFINITY {
                        RegressionIntervalCell::Unbounded
                    } else {
                        RegressionIntervalCell::Finite { lower, upper }
                    }
                })
                .collect())
        })
        .collect()
}

/// Negative and NaN radii stay finite-tagged so that the owner refuses them.
fn radius_from_python(radius: f64) -> ConformalRadius {
    if radius == f64::INFINITY {
        ConformalRadius::Unbounded
    } else {
        ConformalRadius::Finite(radius)
    }
}

fn radii_to_python(radii: Vec<ConformalRadius>) -> Vec<f64> {
    radii
        .into_iter()
        .map(|radius| match radius {
            ConformalRadius::Finite(value) => value,
            ConformalRadius::Unbounded => f64::INFINITY,
        })
        .collect()
}
