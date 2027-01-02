//! C ABI bundle validation, provenance export and replay execution.

use super::*;

/// Validates a canonical JSON `ExecutionBundle`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_execution_bundle_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        match parse_external_contract_ptr(
            json_ptr,
            json_len,
            error_out,
            "execution bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(_) => DagMlStatusCode::OK,
            Err(status) => status,
        }
    })
}

/// Validates replay data envelopes against an `ExecutionBundle`.
///
/// `envelopes_json` must be a JSON object keyed by bundle data requirement key,
/// for example `{ "model:base.x": { ... ExternalDataPlanEnvelope ... } }`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_execution_bundle_validate_replay_envelopes_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let envelopes = match parse_json_ptr::<BTreeMap<String, ExternalDataPlanEnvelope>>(
            envelopes_ptr,
            envelopes_len,
            error_out,
            "replay envelopes",
        ) {
            Ok(envelopes) => envelopes,
            Err(status) => return status,
        };
        match bundle.validate_replay_envelopes(&envelopes) {
            Ok(()) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Validates a replay request against an `ExecutionBundle`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_replay_request_validate_for_bundle_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    request_ptr: *const u8,
    request_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let request = match parse_json_ptr::<ReplayPhaseRequest>(
            request_ptr,
            request_len,
            error_out,
            "replay request",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        match request.validate_for_bundle(&bundle) {
            Ok(()) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Validates a prediction-cache payload set against an `ExecutionBundle`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_cache_payload_validate_for_bundle_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let payload = match parse_json_ptr::<BundlePredictionCachePayloadSet>(
            payload_ptr,
            payload_len,
            error_out,
            "prediction cache payload set",
        ) {
            Ok(payload) => payload,
            Err(status) => return status,
        };
        match payload.validate_against_bundle(&bundle) {
            Ok(()) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Exports one validated prediction-cache payload requirement as an owned
/// row-major F64 tensor plus JSON metadata.
///
/// The payload set is first validated against the bundle, then the requested
/// requirement's blocks are concatenated in payload order. The tensor contains
/// only prediction values; `out_metadata_json` carries block offsets, fold ids,
/// sample/unit ids and target names needed to interpret each row. Returned
/// values must be released with `dagml_f64_tensor_free` and
/// `dagml_owned_bytes_free`.
///
/// # Safety
///
/// Same pointer ownership rules as `dagml_graph_validate_json`.
/// `requirement_key` must point to UTF-8 bytes. `out_tensor` and
/// `out_metadata_json` must point to writable output structs.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_cache_payload_f64_tensor_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    requirement_key: DagMlBytesView,
    out_tensor: *mut DagMlF64Tensor,
    out_metadata_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f64_tensor(out_tensor);
        clear_owned_bytes(out_metadata_json);
        if out_tensor.is_null() {
            set_error(error_out, "output F64 tensor pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        if out_metadata_json.is_null() {
            set_error(error_out, "output metadata JSON pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let (payload_set, payload_index) = match select_validated_prediction_cache_payload(
            bundle_ptr,
            bundle_len,
            payload_ptr,
            payload_len,
            requirement_key,
            error_out,
        ) {
            Ok(selection) => selection,
            Err(status) => return status,
        };
        let payload = &payload_set.caches[payload_index];
        let (values, metadata) = match prediction_cache_payload_to_f64_tensor(payload) {
            Ok(output) => output,
            Err(error) => return validation_error(error_out, error),
        };
        let metadata_json = match serde_json::to_vec(&metadata) {
            Ok(metadata_json) => metadata_json,
            Err(error) => {
                set_error(
                    error_out,
                    format!("failed to serialize output metadata JSON: {error}"),
                );
                return DagMlStatusCode::VALIDATION_ERROR;
            }
        };
        let status = write_f64_tensor(out_tensor, error_out, values, metadata.rows, metadata.cols);
        if status != DagMlStatusCode::OK {
            return status;
        }
        write_owned_vec(out_metadata_json, metadata_json);
        DagMlStatusCode::OK
    })
}

/// Exports one validated prediction-cache payload requirement as an owned
/// column-major F64 tensor plus JSON metadata.
///
/// The payload set is first validated against the bundle, then the requested
/// requirement's blocks are concatenated in payload order and transposed into
/// column-major order. Column `c` starts at `column_offsets[c]` in the returned
/// buffer and contains all rows for that target. Returned values must be
/// released with `dagml_f64_columnar_tensor_free` and
/// `dagml_owned_bytes_free`.
///
/// # Safety
///
/// Same pointer ownership rules as `dagml_graph_validate_json`.
/// `requirement_key` must point to UTF-8 bytes. `out_tensor` and
/// `out_metadata_json` must point to writable output structs.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_cache_payload_f64_columnar_tensor_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    requirement_key: DagMlBytesView,
    out_tensor: *mut DagMlF64ColumnarTensor,
    out_metadata_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f64_columnar_tensor(out_tensor);
        clear_owned_bytes(out_metadata_json);
        if out_tensor.is_null() {
            set_error(error_out, "output columnar F64 tensor pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        if out_metadata_json.is_null() {
            set_error(error_out, "output metadata JSON pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let (payload_set, payload_index) = match select_validated_prediction_cache_payload(
            bundle_ptr,
            bundle_len,
            payload_ptr,
            payload_len,
            requirement_key,
            error_out,
        ) {
            Ok(selection) => selection,
            Err(status) => return status,
        };
        let payload = &payload_set.caches[payload_index];
        let (values, metadata) = match prediction_cache_payload_to_f64_columnar_tensor(payload) {
            Ok(output) => output,
            Err(error) => return validation_error(error_out, error),
        };
        let metadata_json = match serde_json::to_vec(&metadata) {
            Ok(metadata_json) => metadata_json,
            Err(error) => {
                set_error(
                    error_out,
                    format!("failed to serialize output metadata JSON: {error}"),
                );
                return DagMlStatusCode::VALIDATION_ERROR;
            }
        };
        let status =
            write_f64_columnar_tensor(out_tensor, error_out, values, metadata.rows, metadata.cols);
        if status != DagMlStatusCode::OK {
            return status;
        }
        write_owned_vec(out_metadata_json, metadata_json);
        DagMlStatusCode::OK
    })
}

/// Exports one validated prediction-cache payload requirement as an owned
/// row-major F32 tensor plus JSON metadata. Mirrors the f64 row-major path
/// with cast-to-f32 at the ABI boundary; the call returns `VALIDATION_ERROR`
/// if any value does not round-trip into a finite f32. Returned values must
/// be released with `dagml_f32_tensor_free` and `dagml_owned_bytes_free`.
///
/// # Safety
///
/// Same pointer ownership rules as `dagml_graph_validate_json`.
/// `requirement_key` must point to UTF-8 bytes. `out_tensor` and
/// `out_metadata_json` must point to writable output structs.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_cache_payload_f32_tensor_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    requirement_key: DagMlBytesView,
    out_tensor: *mut DagMlF32Tensor,
    out_metadata_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f32_tensor(out_tensor);
        clear_owned_bytes(out_metadata_json);
        if out_tensor.is_null() {
            set_error(error_out, "output F32 tensor pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        if out_metadata_json.is_null() {
            set_error(error_out, "output metadata JSON pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let (payload_set, payload_index) = match select_validated_prediction_cache_payload(
            bundle_ptr,
            bundle_len,
            payload_ptr,
            payload_len,
            requirement_key,
            error_out,
        ) {
            Ok(selection) => selection,
            Err(status) => return status,
        };
        let payload = &payload_set.caches[payload_index];
        let (values, metadata) =
            match prediction_cache_payload_to_f64_tensor(payload).and_then(|(values, metadata)| {
                let cache_id = metadata.cache_id.clone();
                cast_f64_to_f32("prediction cache payload", cache_id.as_str(), values)
                    .map(|values| (values, metadata))
            }) {
                Ok(output) => output,
                Err(error) => return validation_error(error_out, error),
            };
        let metadata_json = match serde_json::to_vec(&metadata) {
            Ok(metadata_json) => metadata_json,
            Err(error) => {
                set_error(
                    error_out,
                    format!("failed to serialize output metadata JSON: {error}"),
                );
                return DagMlStatusCode::VALIDATION_ERROR;
            }
        };
        let status = write_f32_tensor(out_tensor, error_out, values, metadata.rows, metadata.cols);
        if status != DagMlStatusCode::OK {
            return status;
        }
        write_owned_vec(out_metadata_json, metadata_json);
        DagMlStatusCode::OK
    })
}

/// Exports one validated prediction-cache payload requirement as an owned
/// column-major F32 tensor plus JSON metadata. Mirrors the f64 column-major
/// path with cast-to-f32 at the ABI boundary. Returned values must be
/// released with `dagml_f32_columnar_tensor_free` and
/// `dagml_owned_bytes_free`.
///
/// # Safety
///
/// Same pointer ownership rules as `dagml_graph_validate_json`.
/// `requirement_key` must point to UTF-8 bytes. `out_tensor` and
/// `out_metadata_json` must point to writable output structs.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_cache_payload_f32_columnar_tensor_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    requirement_key: DagMlBytesView,
    out_tensor: *mut DagMlF32ColumnarTensor,
    out_metadata_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f32_columnar_tensor(out_tensor);
        clear_owned_bytes(out_metadata_json);
        if out_tensor.is_null() {
            set_error(error_out, "output columnar F32 tensor pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        if out_metadata_json.is_null() {
            set_error(error_out, "output metadata JSON pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let (payload_set, payload_index) = match select_validated_prediction_cache_payload(
            bundle_ptr,
            bundle_len,
            payload_ptr,
            payload_len,
            requirement_key,
            error_out,
        ) {
            Ok(selection) => selection,
            Err(status) => return status,
        };
        let payload = &payload_set.caches[payload_index];
        let (values, metadata) = match prediction_cache_payload_to_f64_columnar_tensor(payload)
            .and_then(|(values, metadata)| {
                let cache_id = metadata.cache_id.clone();
                cast_f64_to_f32("prediction cache payload", cache_id.as_str(), values)
                    .map(|values| (values, metadata))
            }) {
            Ok(output) => output,
            Err(error) => return validation_error(error_out, error),
        };
        let metadata_json = match serde_json::to_vec(&metadata) {
            Ok(metadata_json) => metadata_json,
            Err(error) => {
                set_error(
                    error_out,
                    format!("failed to serialize output metadata JSON: {error}"),
                );
                return DagMlStatusCode::VALIDATION_ERROR;
            }
        };
        let status =
            write_f32_columnar_tensor(out_tensor, error_out, values, metadata.rows, metadata.cols);
        if status != DagMlStatusCode::OK {
            return status;
        }
        write_owned_vec(out_metadata_json, metadata_json);
        DagMlStatusCode::OK
    })
}

/// Validates a replay request against an `ExecutionBundle` plus OOF cache payloads.
///
/// This variant is required for OOF-dependent `REFIT` replay; the manifest-only
/// validator keeps refusing that case.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_replay_request_validate_for_bundle_with_prediction_cache_payload_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    request_ptr: *const u8,
    request_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let request = match parse_json_ptr::<ReplayPhaseRequest>(
            request_ptr,
            request_len,
            error_out,
            "replay request",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        let payload = match parse_json_ptr::<BundlePredictionCachePayloadSet>(
            payload_ptr,
            payload_len,
            error_out,
            "prediction cache payload set",
        ) {
            Ok(payload) => payload,
            Err(status) => return status,
        };
        match request.validate_for_bundle_with_prediction_cache_payloads(&bundle, Some(&payload)) {
            Ok(()) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Builds a standards-facing research provenance export from validated DAG-ML
/// contracts.
///
/// The returned JSON is a serialized `ResearchProvenanceExport` containing
/// `lineage.prov.jsonld` and `ro-crate-metadata.json` payloads. `lineage`,
/// `envelopes`, `prediction_cache_manifest` and `artifact_manifest` are
/// optional: pass a null pointer with length 0 to omit them. When present,
/// `lineage` must be a JSON array of `LineageRecord`, `envelopes` a JSON object
/// keyed by bundle data requirement key, and the manifest inputs must match the
/// bundle.
///
/// # Safety
///
/// Non-null input pointers must point to readable bytes for the duration of the
/// call. `out_json` must point to writable memory for one `DagMlOwnedBytes`;
/// returned bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_research_provenance_export_json(
    plan_ptr: *const u8,
    plan_len: usize,
    bundle_ptr: *const u8,
    bundle_len: usize,
    lineage_ptr: *const u8,
    lineage_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    prediction_cache_manifest_ptr: *const u8,
    prediction_cache_manifest_len: usize,
    artifact_manifest_ptr: *const u8,
    artifact_manifest_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let plan = match parse_external_contract_ptr(
            plan_ptr,
            plan_len,
            error_out,
            "execution plan",
            ExecutionPlan::from_json,
        ) {
            Ok(plan) => plan,
            Err(status) => return status,
        };
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let lineage = match parse_optional_json_ptr::<Vec<LineageRecord>>(
            lineage_ptr,
            lineage_len,
            error_out,
            "lineage records",
        ) {
            Ok(Some(lineage)) => lineage,
            Ok(None) => Vec::new(),
            Err(status) => return status,
        };
        let envelopes = match parse_optional_json_ptr::<BTreeMap<String, ExternalDataPlanEnvelope>>(
            envelopes_ptr,
            envelopes_len,
            error_out,
            "replay envelopes",
        ) {
            Ok(Some(envelopes)) => envelopes,
            Ok(None) => BTreeMap::new(),
            Err(status) => return status,
        };
        let prediction_cache_manifest = match parse_optional_json_ptr::<FilePredictionCacheManifest>(
            prediction_cache_manifest_ptr,
            prediction_cache_manifest_len,
            error_out,
            "prediction cache manifest",
        ) {
            Ok(manifest) => manifest,
            Err(status) => return status,
        };
        let artifact_manifest = match parse_optional_json_ptr::<FileArtifactManifest>(
            artifact_manifest_ptr,
            artifact_manifest_len,
            error_out,
            "artifact manifest",
        ) {
            Ok(manifest) => manifest,
            Err(status) => return status,
        };

        match build_research_provenance_export(
            &plan,
            &bundle,
            &lineage,
            &envelopes,
            prediction_cache_manifest.as_ref(),
            artifact_manifest.as_ref(),
        ) {
            Ok(export) => write_owned_json(out_json, error_out, &export),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Builds an OpenLineage RunEvent from validated DAG-ML provenance contracts.
///
/// This function mirrors `dagml_research_provenance_export_json` inputs, but
/// returns a single OpenLineage-compatible JSON event. The event is a
/// publication view only: DAG-ML fingerprints and OOF evidence remain available
/// through custom `dagml_*` facets.
///
/// # Safety
///
/// Non-null input pointers must point to readable bytes for the duration of the
/// call. `namespace` and `event_time` must be valid UTF-8 byte views.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_openlineage_run_event_json(
    plan_ptr: *const u8,
    plan_len: usize,
    bundle_ptr: *const u8,
    bundle_len: usize,
    lineage_ptr: *const u8,
    lineage_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    prediction_cache_manifest_ptr: *const u8,
    prediction_cache_manifest_len: usize,
    artifact_manifest_ptr: *const u8,
    artifact_manifest_len: usize,
    namespace: DagMlBytesView,
    event_time: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let plan = match parse_external_contract_ptr(
            plan_ptr,
            plan_len,
            error_out,
            "execution plan",
            ExecutionPlan::from_json,
        ) {
            Ok(plan) => plan,
            Err(status) => return status,
        };
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let lineage = match parse_optional_json_ptr::<Vec<LineageRecord>>(
            lineage_ptr,
            lineage_len,
            error_out,
            "lineage records",
        ) {
            Ok(Some(lineage)) => lineage,
            Ok(None) => Vec::new(),
            Err(status) => return status,
        };
        let envelopes = match parse_optional_json_ptr::<BTreeMap<String, ExternalDataPlanEnvelope>>(
            envelopes_ptr,
            envelopes_len,
            error_out,
            "replay envelopes",
        ) {
            Ok(Some(envelopes)) => envelopes,
            Ok(None) => BTreeMap::new(),
            Err(status) => return status,
        };
        let prediction_cache_manifest = match parse_optional_json_ptr::<FilePredictionCacheManifest>(
            prediction_cache_manifest_ptr,
            prediction_cache_manifest_len,
            error_out,
            "prediction cache manifest",
        ) {
            Ok(manifest) => manifest,
            Err(status) => return status,
        };
        let artifact_manifest = match parse_optional_json_ptr::<FileArtifactManifest>(
            artifact_manifest_ptr,
            artifact_manifest_len,
            error_out,
            "artifact manifest",
        ) {
            Ok(manifest) => manifest,
            Err(status) => return status,
        };
        let namespace = match parse_utf8_view(namespace, error_out, "OpenLineage namespace") {
            Ok(namespace) => namespace,
            Err(status) => return status,
        };
        let event_time = match parse_utf8_view(event_time, error_out, "OpenLineage event_time") {
            Ok(event_time) => event_time,
            Err(status) => return status,
        };
        let options = OpenLineageRunEventOptions {
            namespace,
            event_time,
        };

        match build_openlineage_run_event(
            &plan,
            &bundle,
            &lineage,
            &envelopes,
            prediction_cache_manifest.as_ref(),
            artifact_manifest.as_ref(),
            &options,
        ) {
            Ok(event) => write_owned_json(out_json, error_out, &event),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Executes a deterministic Rust-side mock replay from JSON contracts.
///
/// This is a conformance smoke for bindings: it validates the replay bundle,
/// materializes data and refit artifact handles, invokes mock controllers, and
/// returns a small JSON summary. Real host controller execution is handled by
/// the vtable roadmap and is intentionally not implemented by this helper.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_mock_replay_execute_json(
    plan_ptr: *const u8,
    plan_len: usize,
    bundle_ptr: *const u8,
    bundle_len: usize,
    request_ptr: *const u8,
    request_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let plan = match parse_external_contract_ptr(
            plan_ptr,
            plan_len,
            error_out,
            "execution plan",
            ExecutionPlan::from_json,
        ) {
            Ok(plan) => plan,
            Err(status) => return status,
        };
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let request = match parse_json_ptr::<ReplayPhaseRequest>(
            request_ptr,
            request_len,
            error_out,
            "replay request",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        let envelopes = match parse_json_ptr::<BTreeMap<String, ExternalDataPlanEnvelope>>(
            envelopes_ptr,
            envelopes_len,
            error_out,
            "replay envelopes",
        ) {
            Ok(envelopes) => envelopes,
            Err(status) => return status,
        };

        match execute_mock_replay(&plan, &bundle, &request, &envelopes) {
            Ok(summary) => write_owned_json(out_json, error_out, &summary),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Executes replay from JSON contracts through host-provided runtime vtables.
///
/// Rust keeps control over bundle/replay validation, data-view construction,
/// OOF cache preloading, artifact handle materialization, scheduler ordering
/// and `NodeResult` conformance. Host bindings provide the operator,
/// data-provider, artifact-store and optional prediction-cache implementations.
///
/// # Safety
///
/// Input JSON pointers follow the same rules as `dagml_graph_validate_json`.
/// `controller_bindings` must point to `controller_binding_count` readable
/// entries when the count is non-zero. `prediction_cache_store` may be null
/// when the bundle does not require OOF cache replay. Returned bytes must be
/// released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_replay_execute_json(
    plan_ptr: *const u8,
    plan_len: usize,
    bundle_ptr: *const u8,
    bundle_len: usize,
    request_ptr: *const u8,
    request_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    data_owner_controller_id: DagMlBytesView,
    dataset: DagMlHandle,
    data_provider: DagMlDataVTable,
    artifact_store: DagMlArtifactStoreVTable,
    prediction_cache_store: *const DagMlPredictionCacheVTable,
    controller_bindings: *const DagMlControllerBinding,
    controller_binding_count: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dagml_replay_execute_json_impl(CAbiReplayExecuteArgs {
            plan_ptr,
            plan_len,
            bundle_ptr,
            bundle_len,
            request_ptr,
            request_len,
            envelopes_ptr,
            envelopes_len,
            data_owner_controller_id,
            dataset,
            data_provider,
            artifact_store,
            prediction_cache_store,
            controller_bindings,
            controller_binding_count,
            out_json,
            error_out,
        })
    })) {
        Ok(status) => status,
        Err(_) => {
            clear_error(error_out);
            clear_owned_bytes(out_json);
            set_error(error_out, "panic while executing replay through C ABI");
            DagMlStatusCode::PANIC
        }
    }
}

struct CAbiReplayExecuteArgs {
    plan_ptr: *const u8,
    plan_len: usize,
    bundle_ptr: *const u8,
    bundle_len: usize,
    request_ptr: *const u8,
    request_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    data_owner_controller_id: DagMlBytesView,
    dataset: DagMlHandle,
    data_provider: DagMlDataVTable,
    artifact_store: DagMlArtifactStoreVTable,
    prediction_cache_store: *const DagMlPredictionCacheVTable,
    controller_bindings: *const DagMlControllerBinding,
    controller_binding_count: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
}

unsafe fn dagml_replay_execute_json_impl(args: CAbiReplayExecuteArgs) -> DagMlStatusCode {
    let CAbiReplayExecuteArgs {
        plan_ptr,
        plan_len,
        bundle_ptr,
        bundle_len,
        request_ptr,
        request_len,
        envelopes_ptr,
        envelopes_len,
        data_owner_controller_id,
        dataset,
        data_provider,
        artifact_store,
        prediction_cache_store,
        controller_bindings,
        controller_binding_count,
        out_json,
        error_out,
    } = args;
    clear_error(error_out);
    clear_owned_bytes(out_json);
    if (artifact_store.abi_version >= DAG_ML_ARTIFACT_STORE_VTABLE_OWNED_ABI_VERSION
        && artifact_store.destroy.is_some())
        || (!prediction_cache_store.is_null()
            && (*prediction_cache_store).abi_version
                >= DAG_ML_PREDICTION_CACHE_VTABLE_OWNED_ABI_VERSION
            && (*prediction_cache_store).destroy.is_some())
    {
        set_error(error_out, "replay requires borrowed artifact and prediction-cache vtables; caller retains ownership");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let plan = match parse_external_contract_ptr(
        plan_ptr,
        plan_len,
        error_out,
        "execution plan",
        ExecutionPlan::from_json,
    ) {
        Ok(plan) => plan,
        Err(status) => return status,
    };
    let bundle = match parse_external_contract_ptr(
        bundle_ptr,
        bundle_len,
        error_out,
        "bundle",
        ExecutionBundle::from_json,
    ) {
        Ok(bundle) => bundle,
        Err(status) => return status,
    };
    let request = match parse_json_ptr::<ReplayPhaseRequest>(
        request_ptr,
        request_len,
        error_out,
        "replay request",
    ) {
        Ok(request) => request,
        Err(status) => return status,
    };
    let envelopes = match parse_json_ptr::<BTreeMap<String, ExternalDataPlanEnvelope>>(
        envelopes_ptr,
        envelopes_len,
        error_out,
        "replay envelopes",
    ) {
        Ok(envelopes) => envelopes,
        Err(status) => return status,
    };
    let data_owner = match parse_controller_id_view(
        data_owner_controller_id,
        error_out,
        "data owner controller id",
    ) {
        Ok(controller_id) => controller_id,
        Err(status) => return status,
    };
    let data_provider = match CAbiRuntimeDataProvider::new(data_owner, dataset, data_provider) {
        Ok(provider) => provider,
        Err(error) => return validation_error(error_out, error),
    };
    let artifact_store = match CAbiRuntimeArtifactStore::new(artifact_store) {
        Ok(store) => store,
        Err(error) => return validation_error(error_out, error),
    };
    let prediction_cache = if prediction_cache_store.is_null() {
        None
    } else {
        match CAbiRuntimePredictionCacheStore::new(*prediction_cache_store) {
            Ok(store) => Some(store),
            Err(error) => return validation_error(error_out, error),
        }
    };
    let controllers =
        match build_controller_registry(controller_bindings, controller_binding_count, error_out) {
            Ok(controllers) => controllers,
            Err(status) => return status,
        };
    let prediction_cache_ref = prediction_cache
        .as_ref()
        .map(|store| store as &dyn RuntimePredictionCacheStore);
    match execute_vtable_replay(
        &plan,
        &bundle,
        &request,
        &envelopes,
        VtableReplayRuntime {
            data_provider: &data_provider,
            artifact_store: &artifact_store,
            prediction_cache_store: prediction_cache_ref,
            controllers: &controllers,
        },
    ) {
        Ok(summary) => write_owned_json(out_json, error_out, &summary),
        Err(error) => validation_error(error_out, error),
    }
}

unsafe fn select_validated_prediction_cache_payload(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    requirement_key: DagMlBytesView,
    error_out: *mut DagMlString,
) -> Result<(BundlePredictionCachePayloadSet, usize), DagMlStatusCode> {
    let bundle = parse_external_contract_ptr(
        bundle_ptr,
        bundle_len,
        error_out,
        "bundle",
        ExecutionBundle::from_json,
    )?;
    let payload_set = parse_json_ptr::<BundlePredictionCachePayloadSet>(
        payload_ptr,
        payload_len,
        error_out,
        "prediction cache payload set",
    )?;
    if let Err(error) = payload_set.validate_against_bundle(&bundle) {
        return Err(validation_error(error_out, error));
    }
    let requirement_key = parse_utf8_view(requirement_key, error_out, "requirement key")?;
    if requirement_key.trim().is_empty() {
        set_error(error_out, "requirement key is empty");
        return Err(DagMlStatusCode::VALIDATION_ERROR);
    }
    let payload_index = match payload_set
        .caches
        .iter()
        .position(|payload| payload.requirement_key == requirement_key)
    {
        Some(payload_index) => payload_index,
        None => {
            set_error(
                error_out,
                format!(
                    "prediction cache payload set for bundle `{}` has no requirement `{}`",
                    payload_set.bundle_id, requirement_key
                ),
            );
            return Err(DagMlStatusCode::VALIDATION_ERROR);
        }
    };
    Ok((payload_set, payload_index))
}

#[derive(Debug, Serialize)]
struct MockReplaySummary {
    bundle_id: String,
    phase: Phase,
    result_count: usize,
    lineage_record_count: usize,
    prediction_block_count: usize,
    data_handle_count: usize,
    data_view_count: usize,
    artifact_handle_count: usize,
}

#[derive(Debug, Serialize)]
struct ReplayExecutionSummary {
    bundle_id: String,
    phase: Phase,
    result_count: usize,
    lineage_record_count: usize,
    prediction_block_count: usize,
    controller_count: usize,
    prediction_cache_store: bool,
}

struct VtableReplayRuntime<'a> {
    data_provider: &'a dyn RuntimeDataProvider,
    artifact_store: &'a dyn RuntimeArtifactStore,
    prediction_cache_store: Option<&'a dyn RuntimePredictionCacheStore>,
    controllers: &'a RuntimeControllerRegistry,
}

fn execute_vtable_replay(
    plan: &ExecutionPlan,
    bundle: &ExecutionBundle,
    request: &ReplayPhaseRequest,
    envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
    runtime: VtableReplayRuntime<'_>,
) -> dag_ml_core::Result<ReplayExecutionSummary> {
    let prediction_cache_store = runtime.prediction_cache_store;
    let mut ctx = RunContext::new(RunId::new("run:capi.replay")?, None);
    let results = SequentialScheduler.execute_bundle_replay(
        BundleReplayExecution {
            plan,
            bundle,
            replay_request: request,
            prediction_cache_store,
            controllers: runtime.controllers,
            data_provider: runtime.data_provider,
            artifact_store: runtime.artifact_store,
            data_envelopes: envelopes,
        },
        &mut ctx,
    )?;
    Ok(ReplayExecutionSummary {
        bundle_id: bundle.bundle_id.to_string(),
        phase: request.phase,
        result_count: results.len(),
        lineage_record_count: ctx.lineage.len(),
        prediction_block_count: ctx.prediction_store.blocks().len(),
        controller_count: plan.controller_manifests.len(),
        prediction_cache_store: prediction_cache_store.is_some(),
    })
}

fn execute_mock_replay(
    plan: &ExecutionPlan,
    bundle: &ExecutionBundle,
    request: &ReplayPhaseRequest,
    envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
) -> dag_ml_core::Result<MockReplaySummary> {
    if envelopes.is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "mock replay requires at least one replay envelope".to_string(),
        ));
    }
    let mut data_provider =
        InMemoryDataProvider::new(ControllerId::new("controller:data.provider")?);
    for envelope in envelopes.values() {
        data_provider.register_envelope(envelope.clone())?;
    }
    let artifact_store = mock_artifact_store(plan, bundle)?;
    let controllers = mock_runtime_controllers(plan)?;
    let mut ctx = RunContext::new(RunId::new("run:capi.mock.replay")?, None);
    let results = SequentialScheduler.execute_bundle_replay(
        BundleReplayExecution {
            plan,
            bundle,
            replay_request: request,
            prediction_cache_store: None,
            controllers: &controllers,
            data_provider: &data_provider,
            artifact_store: &artifact_store,
            data_envelopes: envelopes,
        },
        &mut ctx,
    )?;
    Ok(MockReplaySummary {
        bundle_id: bundle.bundle_id.to_string(),
        phase: request.phase,
        result_count: results.len(),
        lineage_record_count: ctx.lineage.len(),
        prediction_block_count: ctx.prediction_store.blocks().len(),
        data_handle_count: data_provider.handle_records().len(),
        data_view_count: data_provider.view_records().len(),
        artifact_handle_count: artifact_store.len(),
    })
}

fn mock_artifact_store(
    plan: &ExecutionPlan,
    bundle: &ExecutionBundle,
) -> dag_ml_core::Result<InMemoryArtifactStore> {
    bundle.validate_against_plan(plan)?;
    let mut store = InMemoryArtifactStore::new();
    for artifact in &bundle.refit_artifacts {
        let node_plan = plan.node_plans.get(&artifact.node_id).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "bundle artifact `{}` references unknown node `{}`",
                artifact.artifact.id, artifact.node_id
            ))
        })?;
        let kind = if matches!(node_plan.kind, dag_ml_core::NodeKind::Model) {
            HandleKind::Model
        } else {
            HandleKind::Artifact
        };
        store.register(
            artifact,
            HandleRef {
                handle: stable_handle(artifact.artifact.id.as_str()),
                kind,
                owner_controller: artifact.controller_id.clone(),
            },
        )?;
    }
    Ok(store)
}

fn mock_runtime_controllers(
    plan: &ExecutionPlan,
) -> dag_ml_core::Result<RuntimeControllerRegistry> {
    let mut registry = RuntimeControllerRegistry::new();
    for controller_id in plan.controller_manifests.keys() {
        registry.register(Box::new(CapiMockController {
            id: controller_id.clone(),
        }))?;
    }
    Ok(registry)
}

struct CapiMockController {
    id: ControllerId,
}

impl RuntimeController for CapiMockController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> dag_ml_core::Result<NodeResult> {
        for binding in &task.node_plan.data_bindings {
            let key = format!("data:{}", binding.input_name);
            let handle = task.input_handles.get(&key).ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "node `{}` did not receive data handle `{key}`",
                    task.node_plan.node_id
                ))
            })?;
            if !matches!(handle.kind, HandleKind::Data | HandleKind::DataView) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` received non-data/data-view handle for `{key}`",
                    task.node_plan.node_id
                )));
            }
            if !task.data_views.contains_key(&key) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` did not receive data view spec for `{key}`",
                    task.node_plan.node_id
                )));
            }
            if task.phase == Phase::FitCv && task.fold_id.is_some() {
                let validation_key = format!("{key}:validation");
                let validation_view = task.data_views.get(&validation_key).ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "node `{}` did not receive validation data view spec for `{validation_key}`",
                        task.node_plan.node_id
                    ))
                })?;
                if validation_view.partition != DataRequestPartition::FoldValidation {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received non-validation data view for `{validation_key}`",
                        task.node_plan.node_id
                    )));
                }
            }
        }

        if task.phase == Phase::Predict
            && matches!(task.node_plan.kind, dag_ml_core::NodeKind::Model)
        {
            let artifact_handles = task
                .input_handles
                .iter()
                .filter(|(key, _)| key.starts_with("artifact:"))
                .collect::<Vec<_>>();
            if artifact_handles.is_empty() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` did not receive a replay artifact handle",
                    task.node_plan.node_id
                )));
            }
            for (key, handle) in artifact_handles {
                if !matches!(handle.kind, HandleKind::Model | HandleKind::Artifact) {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received invalid replay artifact handle `{key}`",
                        task.node_plan.node_id
                    )));
                }
            }
        }

        let predictions = if matches!(task.node_plan.kind, dag_ml_core::NodeKind::Model) {
            let sample_ids = task.mock_prediction_sample_ids()?;
            vec![PredictionBlock {
                prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: None,
                partition: prediction_partition_for_phase(task.phase),
                fold_id: if task.phase == Phase::FitCv {
                    task.fold_id.clone()
                } else {
                    None
                },
                sample_ids: sample_ids.clone(),
                values: vec![
                    vec![stable_handle(task.node_plan.node_id.as_str()) as f64];
                    sample_ids.len()
                ]
                .into(),
                target_names: vec!["y".to_string()],
            }]
        } else {
            Vec::new()
        };
        Ok(NodeResult {
            schema_version: None,
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([(
                "out".to_string(),
                HandleRef {
                    handle: stable_handle(task.node_plan.node_id.as_str()),
                    kind: HandleKind::Data,
                    owner_controller: self.id.clone(),
                },
            )]),
            predictions,
            classification_probabilities: Vec::new(),
            consumed_data_views: std::collections::BTreeMap::new(),
            observation_predictions: Vec::new(),
            aggregated_predictions: Vec::new(),
            explanations: Vec::new(),
            shape_deltas: Vec::new(),
            artifacts: Vec::new(),
            artifact_handles: BTreeMap::new(),
            fit_influence_diagnostics: Vec::new(),
            regression_targets: Vec::new(),
            procedure_results: Vec::new(),
            operator_elapsed_ns: None,
            rows_without_prediction: Default::default(),
            lineage: LineageRecord {
                record_id: LineageId::new(format!(
                    "lineage:{}:{:?}:{}:{}",
                    task.node_plan.node_id,
                    task.phase,
                    task.variant_id
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "base".to_string()),
                    task.fold_id
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "nofold".to_string())
                ))?,
                run_id: task.run_id.clone(),
                node_id: task.node_plan.node_id.clone(),
                phase: task.phase,
                controller_id: self.id.clone(),
                controller_version: task.node_plan.controller_version.clone(),
                variant_id: task.variant_id.clone(),
                fold_id: task.fold_id.clone(),
                branch_path: task.branch_path.clone(),
                input_lineage: Vec::new(),
                artifact_refs: Vec::new(),
                params_fingerprint: task.node_plan.params_fingerprint.clone(),
                data_model_shape_fingerprint: None,
                aggregation_policy_fingerprint: None,
                seed: task.seed,
                unsafe_flags: BTreeSet::new(),
                metrics: BTreeMap::new(),
                loss_attestations: Vec::new(),
                early_stopping_records: Vec::new(),
                fit_observation: None,
                target_domain: None,
            },
        })
    }
}

fn prediction_partition_for_phase(phase: Phase) -> PredictionPartition {
    match phase {
        Phase::FitCv => PredictionPartition::Validation,
        Phase::Refit | Phase::Predict | Phase::Explain => PredictionPartition::Final,
        Phase::Compile | Phase::Plan | Phase::Select => PredictionPartition::Test,
    }
}

pub(super) fn stable_handle(value: &str) -> u64 {
    value.bytes().fold(17u64, |acc, byte| {
        acc.wrapping_mul(31).wrapping_add(byte as u64)
    })
}
