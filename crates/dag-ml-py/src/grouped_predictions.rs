//! Python adapter for [`dag_ml_core::aggregation::aggregate_prediction_groups`].
//!
//! Float64 values and int64 group buffers are copied in one call. Other arrays and sequences
//! are converted cell by cell.

use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyException;
use pyo3::prelude::*;

use crate::DagMlValidationError;

/// Predictions, truth, mean probabilities, group sizes and excluded rows.
type GroupedColumns = (
    Vec<f64>,
    Option<Vec<f64>>,
    Option<Vec<Vec<f64>>>,
    Vec<usize>,
    Vec<usize>,
);

/// Reduce aligned prediction columns within dense group ordinals.
///
/// Returns predictions, truth, mean class probabilities, retained rows per
/// group and excluded rows per group, in ordinal order. With `y_proba`, the
/// predictions are zero-based probability columns. `classification=None`
/// infers the task from the predictions when there are no probabilities.
#[pyfunction(signature = (y_pred, groups, *, y_true=None, y_proba=None, method="mean", classification=None, outlier_threshold=None, weights=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn aggregate_prediction_groups(
    y_pred: &Bound<'_, PyAny>,
    groups: &Bound<'_, PyAny>,
    y_true: Option<&Bound<'_, PyAny>>,
    y_proba: Option<&Bound<'_, PyAny>>,
    method: &str,
    classification: Option<bool>,
    outlier_threshold: Option<f64>,
    weights: Option<&Bound<'_, PyAny>>,
) -> PyResult<GroupedColumns> {
    let y_pred = numbers(y_pred, "y_pred")?;
    let groups = ordinals(groups)?;
    let y_true = y_true.map(|values| numbers(values, "y_true")).transpose()?;
    let y_proba = y_proba.map(probability_cells).transpose()?;
    let weights = weights
        .map(|values| numbers(values, "weights"))
        .transpose()?;
    let reduced = dag_ml_core::aggregation::aggregate_prediction_groups(
        &y_pred,
        &groups,
        y_true.as_deref(),
        y_proba
            .as_ref()
            .map(|(cells, width)| (cells.as_slice(), *width)),
        method,
        classification,
        outlier_threshold,
        weights.as_deref(),
    )
    .map_err(crate::py_core_error)?;
    Ok((
        reduced.predictions,
        reduced.truth,
        reduced.probabilities,
        reduced.group_sizes,
        reduced.outliers_excluded,
    ))
}

fn numbers(values: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<f64>> {
    let expected = format!("{name} must be a one-dimensional numeric array");
    if let Some(cells) = buffer_column(values, &expected)? {
        return Ok(cells);
    }
    values
        .extract::<Vec<f64>>()
        .map_err(|error| refusal(values.py(), &expected, error))
}

fn ordinals(values: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    let expected = "groups must be a one-dimensional array of non-negative integers";
    let cells = match buffer_column::<i64>(values, expected)? {
        Some(cells) => cells,
        None => values
            .extract::<Vec<i64>>()
            .map_err(|error| refusal(values.py(), expected, error))?,
    };
    cells
        .into_iter()
        .map(|cell| usize::try_from(cell).map_err(|_| DagMlValidationError::new_err(expected)))
        .collect()
}

/// Copy a one-dimensional buffer of exactly `T`. Return `None` for any other
/// input that does not declare another number of dimensions.
fn buffer_column<T: Element>(
    values: &Bound<'_, PyAny>,
    expected: &str,
) -> PyResult<Option<Vec<T>>> {
    let invalid = || DagMlValidationError::new_err(expected.to_string());
    if let Ok(buffer) = PyBuffer::<T>::get(values) {
        if buffer.dimensions() != 1 {
            return Err(invalid());
        }
        return buffer.to_vec(values.py()).map(Some);
    }
    if let Some(dimensions) = values.getattr_opt("ndim")? {
        if dimensions.extract::<usize>()? != 1 {
            return Err(invalid());
        }
    }
    Ok(None)
}

/// Copy a matrix into row-major cells and return its column count.
fn probability_cells(values: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, usize)> {
    let expected = "y_proba must be a 2-D numeric matrix with equal, non-empty rows";
    let invalid = || DagMlValidationError::new_err(expected);
    if let Ok(buffer) = PyBuffer::<f64>::get(values) {
        let &[rows, width] = buffer.shape() else {
            return Err(invalid());
        };
        if rows > 0 && width == 0 {
            return Err(invalid());
        }
        return Ok((buffer.to_vec(values.py())?, width));
    }
    let rows = crate::numeric_matrix(values, invalid)
        .map_err(|error| refusal(values.py(), expected, error))?;
    let width = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|row| row.is_empty() || row.len() != width) {
        return Err(invalid());
    }
    Ok((rows.concat(), width))
}

/// Report a failed conversion as a contract error that keeps its cause.
/// Interrupts and existing contract errors pass through unchanged.
fn refusal(py: Python<'_>, expected: &str, error: PyErr) -> PyErr {
    if !error.is_instance_of::<PyException>(py) || error.is_instance_of::<DagMlValidationError>(py)
    {
        return error;
    }
    let refusal = DagMlValidationError::new_err(expected.to_string());
    refusal.set_cause(py, Some(error));
    refusal
}
