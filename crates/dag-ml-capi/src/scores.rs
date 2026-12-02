//! C ABI selection, scoring and prediction block export.

use super::*;

#[derive(Serialize)]
struct SelectionPolicyContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct SelectionDecisionContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

/// Returns the public C ABI contract for canonical `SelectionPolicy` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_selection_policy_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = SelectionPolicyContractInfo {
            schema_version: DAG_ML_SELECTION_POLICY_SCHEMA_VERSION,
            schema_id: SELECTION_POLICY_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a canonical JSON `SelectionPolicy`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_selection_policy_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        validate_json::<SelectionPolicy>(
            json_ptr,
            json_len,
            error_out,
            "selection policy",
            SelectionPolicy::validate,
        )
    })
}

/// Returns the public C ABI contract for canonical `SelectionDecision` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_selection_decision_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = SelectionDecisionContractInfo {
            schema_version: DAG_ML_SELECTION_DECISION_SCHEMA_VERSION,
            schema_id: SELECTION_DECISION_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a canonical JSON `SelectionDecision`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_selection_decision_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        validate_json::<SelectionDecision>(
            json_ptr,
            json_len,
            error_out,
            "selection decision",
            SelectionDecision::validate,
        )
    })
}

/// Selects one candidate from JSON `SelectionPolicy` and `CandidateScore[]`.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_select_candidate_json(
    policy_ptr: *const u8,
    policy_len: usize,
    candidates_ptr: *const u8,
    candidates_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let policy = match parse_json_ptr::<SelectionPolicy>(
            policy_ptr,
            policy_len,
            error_out,
            "selection policy",
        ) {
            Ok(policy) => policy,
            Err(status) => return status,
        };
        let candidates = match parse_json_ptr::<Vec<CandidateScore>>(
            candidates_ptr,
            candidates_len,
            error_out,
            "candidate scores",
        ) {
            Ok(candidates) => candidates,
            Err(status) => return status,
        };
        match select_candidate(&policy, &candidates) {
            Ok(decision) => write_owned_json(out_json, error_out, &decision),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Resolve one explicitly named output of a signed portable package.
///
/// # Safety
///
/// All input pointers must address their declared byte lengths. The caller
/// releases `out_json` with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_select_portable_output_json(
    package_ptr: *const u8,
    package_len: usize,
    binding_id: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let package = match parse_external_contract_ptr(
            package_ptr,
            package_len,
            error_out,
            "portable predictor package",
            PortablePredictorPackage::from_json,
        ) {
            Ok(package) => package,
            Err(status) => return status,
        };
        let binding_id = match parse_utf8_view(binding_id, error_out, "output binding id") {
            Ok(binding_id) => binding_id,
            Err(status) => return status,
        };
        match package.select_output(&binding_id) {
            Ok(selected) => write_owned_json(out_json, error_out, &selected),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Select stacking producers from validation score evidence in the native core.
///
/// # Safety
/// `request_ptr` addresses `request_len` bytes; release outputs with
/// `dagml_owned_bytes_free` and errors with `dagml_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_select_stacking_producers_json(
    request_ptr: *const u8,
    request_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let request: StackingProducerSelectionRequest = match parse_json_ptr(
            request_ptr,
            request_len,
            error_out,
            "stacking producer selection",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        match request.selected_producer_nodes() {
            Ok(selected) => write_owned_json(out_json, error_out, &selected),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Select one CV fold from validation evidence for a stacking test feature.
///
/// # Safety
/// `request_ptr` addresses `request_len` bytes; release outputs with
/// `dagml_owned_bytes_free` and errors with `dagml_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_select_stacking_fold_json(
    request_ptr: *const u8,
    request_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let request: StackingFoldSelectionRequest = match parse_json_ptr(
            request_ptr,
            request_len,
            error_out,
            "stacking fold selection",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        match request.selected_fold_id() {
            Ok(selected) => write_owned_json(out_json, error_out, &selected),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Objective-aware normalized CV-fold weights for stacking test predictions.
///
/// # Safety
/// `request_ptr` addresses `request_len` bytes; release outputs with
/// `dagml_owned_bytes_free` and errors with `dagml_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_stacking_fold_weights_json(
    request_ptr: *const u8,
    request_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let request: StackingFoldSelectionRequest =
            match parse_json_ptr(request_ptr, request_len, error_out, "stacking fold weights") {
                Ok(request) => request,
                Err(status) => return status,
            };
        match request.normalized_weights() {
            Ok(weights) => write_owned_json(out_json, error_out, &weights),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Validate named source/sample coverage and return identity-only row indices.
///
/// # Safety
///
/// `request_ptr` addresses `request_len` bytes; release `out_json` with
/// `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_align_named_source_rows_json(
    request_ptr: *const u8,
    request_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let request: dag_ml_core::NamedSourceAlignmentRequest = match parse_json_ptr(
            request_ptr,
            request_len,
            error_out,
            "named source alignment",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        match dag_ml_core::align_named_source_rows(&request) {
            Ok(alignment) => write_owned_json(out_json, error_out, &alignment),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Selects candidates per group from JSON policy, candidates and group map.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_select_candidate_groups_json(
    policy_ptr: *const u8,
    policy_len: usize,
    candidates_ptr: *const u8,
    candidates_len: usize,
    groups_ptr: *const u8,
    groups_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let policy = match parse_json_ptr::<SelectionPolicy>(
            policy_ptr,
            policy_len,
            error_out,
            "selection policy",
        ) {
            Ok(policy) => policy,
            Err(status) => return status,
        };
        let candidates = match parse_json_ptr::<Vec<CandidateScore>>(
            candidates_ptr,
            candidates_len,
            error_out,
            "candidate scores",
        ) {
            Ok(candidates) => candidates,
            Err(status) => return status,
        };
        let groups = match parse_json_ptr::<BTreeMap<String, Vec<String>>>(
            groups_ptr,
            groups_len,
            error_out,
            "candidate groups",
        ) {
            Ok(groups) => groups,
            Err(status) => return status,
        };
        match select_candidate_groups(&policy, &candidates, &groups) {
            Ok(decisions) => write_owned_json(out_json, error_out, &decisions),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Scores a sample-level `PredictionBlock` against a `RegressionTargetBlock`.
///
/// `metrics_json` must be a JSON array of metric names, for example
/// `["rmse","mae","r2"]`.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_score_regression_prediction_block_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    targets_ptr: *const u8,
    targets_len: usize,
    metrics_ptr: *const u8,
    metrics_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let predictions = match parse_json_ptr::<PredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "sample prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let targets = match parse_json_ptr::<RegressionTargetBlock>(
            targets_ptr,
            targets_len,
            error_out,
            "regression target block",
        ) {
            Ok(targets) => targets,
            Err(status) => return status,
        };
        let metrics = match parse_json_ptr::<Vec<RegressionMetricKind>>(
            metrics_ptr,
            metrics_len,
            error_out,
            "regression metric list",
        ) {
            Ok(metrics) => metrics,
            Err(status) => return status,
        };
        match score_regression_prediction_block(&predictions, &targets, &metrics) {
            Ok(report) => write_owned_json(out_json, error_out, &report),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Scores an `AggregatedPredictionBlock` against a `RegressionTargetBlock`.
///
/// `metrics_json` must be a JSON array of metric names, for example
/// `["rmse","mae","r2"]`.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_score_regression_aggregated_block_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    targets_ptr: *const u8,
    targets_len: usize,
    metrics_ptr: *const u8,
    metrics_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let predictions = match parse_json_ptr::<AggregatedPredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "aggregated prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let targets = match parse_json_ptr::<RegressionTargetBlock>(
            targets_ptr,
            targets_len,
            error_out,
            "regression target block",
        ) {
            Ok(targets) => targets,
            Err(status) => return status,
        };
        let metrics = match parse_json_ptr::<Vec<RegressionMetricKind>>(
            metrics_ptr,
            metrics_len,
            error_out,
            "regression metric list",
        ) {
            Ok(metrics) => metrics,
            Err(status) => return status,
        };
        match score_regression_aggregated_block(&predictions, &targets, &metrics) {
            Ok(report) => write_owned_json(out_json, error_out, &report),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Converts a sample-level prediction block JSON into an owned row-major F64 tensor.
///
/// The tensor has `rows == sample_ids.len()`, `cols == prediction width`, and
/// `len == rows * cols`. The returned data must be released with
/// `dagml_f64_tensor_free`.
///
/// # Safety
///
/// `predictions_ptr` must point to `predictions_len` readable bytes.
/// `out_tensor` must point to writable memory for one `DagMlF64Tensor`.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_block_f64_tensor_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    out_tensor: *mut DagMlF64Tensor,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f64_tensor(out_tensor);
        let predictions = match parse_json_ptr::<PredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "sample prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let width = match predictions.validate_shape() {
            Ok(width) => width,
            Err(error) => return validation_error(error_out, error),
        };
        let values = match flatten_f64_rows(
            "sample prediction block",
            predictions.producer_node.as_str(),
            &predictions.values,
            width,
        ) {
            Ok(values) => values,
            Err(error) => return validation_error(error_out, error),
        };
        write_f64_tensor(
            out_tensor,
            error_out,
            values,
            predictions.sample_ids.len(),
            width,
        )
    })
}

/// Converts an aggregated target/group prediction block JSON into an owned
/// row-major F64 tensor.
///
/// The tensor has `rows == unit_ids.len()`, `cols == prediction width`, and
/// `len == rows * cols`. The returned data must be released with
/// `dagml_f64_tensor_free`.
///
/// # Safety
///
/// `predictions_ptr` must point to `predictions_len` readable bytes.
/// `out_tensor` must point to writable memory for one `DagMlF64Tensor`.
#[no_mangle]
pub unsafe extern "C" fn dagml_aggregated_prediction_block_f64_tensor_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    out_tensor: *mut DagMlF64Tensor,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f64_tensor(out_tensor);
        let predictions = match parse_json_ptr::<AggregatedPredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "aggregated prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let width = match predictions.validate_shape() {
            Ok(width) => width,
            Err(error) => return validation_error(error_out, error),
        };
        let values = match flatten_f64_rows(
            "aggregated prediction block",
            predictions.producer_node.as_str(),
            &predictions.values,
            width,
        ) {
            Ok(values) => values,
            Err(error) => return validation_error(error_out, error),
        };
        write_f64_tensor(
            out_tensor,
            error_out,
            values,
            predictions.unit_ids.len(),
            width,
        )
    })
}

/// Converts a sample-level prediction block JSON into an owned row-major F32
/// tensor.
///
/// The kernel still validates and flattens in f64 to preserve canonical
/// numeric semantics; each value is cast to f32 at the ABI boundary and the
/// call returns `VALIDATION_ERROR` if any value does not round-trip into a
/// finite f32. The returned data must be released with
/// `dagml_f32_tensor_free`.
///
/// # Safety
///
/// `predictions_ptr` must point to `predictions_len` readable bytes.
/// `out_tensor` must point to writable memory for one `DagMlF32Tensor`.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_block_f32_tensor_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    out_tensor: *mut DagMlF32Tensor,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f32_tensor(out_tensor);
        let predictions = match parse_json_ptr::<PredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "sample prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let width = match predictions.validate_shape() {
            Ok(width) => width,
            Err(error) => return validation_error(error_out, error),
        };
        let values = match flatten_f64_rows(
            "sample prediction block",
            predictions.producer_node.as_str(),
            &predictions.values,
            width,
        )
        .and_then(|values| {
            cast_f64_to_f32(
                "sample prediction block",
                predictions.producer_node.as_str(),
                values,
            )
        }) {
            Ok(values) => values,
            Err(error) => return validation_error(error_out, error),
        };
        write_f32_tensor(
            out_tensor,
            error_out,
            values,
            predictions.sample_ids.len(),
            width,
        )
    })
}

/// Converts an aggregated target/group prediction block JSON into an owned
/// row-major F32 tensor with the same cast-and-reject contract as
/// `dagml_prediction_block_f32_tensor_json`.
///
/// # Safety
///
/// `predictions_ptr` must point to `predictions_len` readable bytes.
/// `out_tensor` must point to writable memory for one `DagMlF32Tensor`.
#[no_mangle]
pub unsafe extern "C" fn dagml_aggregated_prediction_block_f32_tensor_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    out_tensor: *mut DagMlF32Tensor,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f32_tensor(out_tensor);
        let predictions = match parse_json_ptr::<AggregatedPredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "aggregated prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let width = match predictions.validate_shape() {
            Ok(width) => width,
            Err(error) => return validation_error(error_out, error),
        };
        let values = match flatten_f64_rows(
            "aggregated prediction block",
            predictions.producer_node.as_str(),
            &predictions.values,
            width,
        )
        .and_then(|values| {
            cast_f64_to_f32(
                "aggregated prediction block",
                predictions.producer_node.as_str(),
                values,
            )
        }) {
            Ok(values) => values,
            Err(error) => return validation_error(error_out, error),
        };
        write_f32_tensor(
            out_tensor,
            error_out,
            values,
            predictions.unit_ids.len(),
            width,
        )
    })
}

/// Converts a `RegressionMetricReport` to a selection `CandidateScore`.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `candidate_id` must point to UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn dagml_regression_report_candidate_score_json(
    report_ptr: *const u8,
    report_len: usize,
    candidate_id: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let report = match parse_json_ptr::<RegressionMetricReport>(
            report_ptr,
            report_len,
            error_out,
            "regression metric report",
        ) {
            Ok(report) => report,
            Err(status) => return status,
        };
        let candidate_id = match parse_utf8_view(candidate_id, error_out, "candidate id") {
            Ok(candidate_id) => candidate_id,
            Err(status) => return status,
        };
        match regression_report_to_candidate_score(candidate_id, report) {
            Ok(score) => write_owned_json(out_json, error_out, &score),
            Err(error) => validation_error(error_out, error),
        }
    })
}
