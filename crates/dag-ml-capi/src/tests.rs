use super::*;

#[test]
fn status_boundary_converts_a_rust_panic_to_a_foreign_error() {
    let mut error = DagMlString::default();
    let status = ffi_status_boundary(&mut error, || panic!("audit boundary probe"));
    assert_eq!(status, DagMlStatusCode::PANIC);
    assert!(!error.ptr.is_null());
    unsafe { dagml_string_free(error) };
}
use dag_ml_core::Relations;
use dag_ml_core::{
    build_aggregated_prediction_cache_record, build_prediction_cache_payload,
    build_prediction_cache_record, ArtifactId, ArtifactPolicy, ArtifactRef, BundleId,
    BundlePredictionRequirement, ControllerCapability, ControllerFitScope, DataBinding,
    DataProviderViewSpec, DataRequestPartition, DataViewPolicy, FoldId, NodeId, NodeKind, NodePlan,
    PredictionLevel, PredictionUnitId, RngPolicy, TargetId, VariantId,
};
use std::ffi::CStr;

#[derive(Default)]
struct DataProviderStub {
    materialize_dataset: DagMlHandle,
    materialize_json: Vec<u8>,
    make_view_parent: DagMlHandle,
    make_view_json: Vec<u8>,
    release_handles: Vec<DagMlHandle>,
}

#[derive(Default)]
struct ControllerStub {
    task_json: Vec<u8>,
    task_node_ids: Vec<String>,
    result_json: Vec<u8>,
    release_count: usize,
    release_handles: Vec<DagMlHandle>,
    invocation_count: usize,
    destroy_count: usize,
}

#[derive(Default)]
struct ArtifactStoreStub {
    materialize_json: Vec<u8>,
    handle: DagMlHandleRef,
    status: DagMlStatusCode,
    release_handles: Vec<DagMlHandle>,
    destroy_count: usize,
}

#[derive(Default)]
struct PredictionCacheStub {
    load_key: Vec<u8>,
    load_keys: Vec<String>,
    blocks_json: Vec<u8>,
    blocks_by_key: BTreeMap<String, Vec<u8>>,
    release_count: usize,
    release_handles: Vec<DagMlHandle>,
    materialize_json: Vec<u8>,
    materialize_count: usize,
    destroy_count: usize,
}

fn error_message(error: &DagMlString) -> String {
    if error.ptr.is_null() {
        return "<no error>".to_string();
    }
    unsafe { CStr::from_ptr(error.ptr) }
        .to_string_lossy()
        .into_owned()
}

unsafe extern "C" fn materialize_stub(
    user_data: *mut c_void,
    dataset: DagMlHandle,
    request_json: DagMlBytesView,
    out_handle: *mut DagMlHandle,
) -> DagMlStatusCode {
    if user_data.is_null() || request_json.ptr.is_null() || out_handle.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<DataProviderStub>());
    state.materialize_dataset = dataset;
    state.materialize_json = slice::from_raw_parts(request_json.ptr, request_json.len).to_vec();
    *out_handle = 41;
    DagMlStatusCode::OK
}

unsafe extern "C" fn make_view_stub(
    user_data: *mut c_void,
    data: DagMlHandle,
    selector_json: DagMlBytesView,
    out_view: *mut DagMlHandle,
) -> DagMlStatusCode {
    if user_data.is_null() || selector_json.ptr.is_null() || out_view.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<DataProviderStub>());
    state.make_view_parent = data;
    state.make_view_json = slice::from_raw_parts(selector_json.ptr, selector_json.len).to_vec();
    *out_view = 42;
    DagMlStatusCode::OK
}

unsafe extern "C" fn data_release_stub(user_data: *mut c_void, handle: DagMlHandle) {
    if user_data.is_null() {
        return;
    }
    let state = &mut *(user_data.cast::<DataProviderStub>());
    state.release_handles.push(handle);
}

unsafe extern "C" fn feature_arrow_stub(
    _user_data: *mut c_void,
    _view: DagMlHandle,
    _feature_set_name: DagMlBytesView,
    out_arrow_array: *mut *mut ArrowArray,
    out_arrow_schema: *mut *mut ArrowSchema,
) -> DagMlStatusCode {
    if !out_arrow_array.is_null() {
        *out_arrow_array = std::ptr::null_mut();
    }
    if !out_arrow_schema.is_null() {
        *out_arrow_schema = std::ptr::null_mut();
    }
    DagMlStatusCode::OK
}

unsafe extern "C" fn controller_invoke_stub(
    user_data: *mut c_void,
    task_json: DagMlBytesView,
    out_result_json: *mut DagMlOwnedBytes,
) -> DagMlStatusCode {
    if user_data.is_null() || task_json.ptr.is_null() || out_result_json.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<ControllerStub>());
    state.task_json = slice::from_raw_parts(task_json.ptr, task_json.len).to_vec();
    state.invocation_count += 1;
    let mut data = state.result_json.clone();
    *out_result_json = DagMlOwnedBytes {
        ptr: data.as_mut_ptr(),
        len: data.len(),
        capacity: data.capacity(),
    };
    std::mem::forget(data);
    DagMlStatusCode::OK
}

unsafe extern "C" fn replay_controller_invoke_stub(
    user_data: *mut c_void,
    task_json: DagMlBytesView,
    out_result_json: *mut DagMlOwnedBytes,
) -> DagMlStatusCode {
    if user_data.is_null() || task_json.ptr.is_null() || out_result_json.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<ControllerStub>());
    state.task_json = slice::from_raw_parts(task_json.ptr, task_json.len).to_vec();
    let task = match serde_json::from_slice::<NodeTask>(&state.task_json) {
        Ok(task) => task,
        Err(_) => return DagMlStatusCode::VALIDATION_ERROR,
    };
    state.task_node_ids.push(task.node_plan.node_id.to_string());
    state.invocation_count += 1;
    let sample_ids = task
        .data_views
        .values()
        .find_map(|view| view.sample_ids.clone())
        .unwrap_or_else(|| vec![SampleId::new("sample:cabi.replay").unwrap()]);
    let predictions = if matches!(task.node_plan.kind, NodeKind::Model) {
        vec![PredictionBlock {
            prediction_id: Some(format!("prediction:{}", task.node_plan.node_id)),
            producer_node: task.node_plan.node_id.clone(),
            producer_port: None,
            partition: PredictionPartition::Final,
            fold_id: None,
            sample_ids: sample_ids.clone(),
            values: vec![vec![0.7]; sample_ids.len()].into(),
            target_names: vec!["y".to_string()],
        }]
    } else {
        Vec::new()
    };
    let result = NodeResult {
        schema_version: None,
        node_id: task.node_plan.node_id.clone(),
        outputs: BTreeMap::from([(
            "out".to_string(),
            HandleRef {
                handle: stable_handle(task.node_plan.node_id.as_str()),
                kind: HandleKind::Data,
                owner_controller: task.node_plan.controller_id.clone(),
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
            record_id: LineageId::new(format!("lineage:cabi.replay:{}", task.node_plan.node_id))
                .unwrap(),
            run_id: task.run_id.clone(),
            node_id: task.node_plan.node_id.clone(),
            phase: task.phase,
            controller_id: task.node_plan.controller_id.clone(),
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
    };
    if result.validate_for_task(&task).is_err() {
        return DagMlStatusCode::VALIDATION_ERROR;
    }
    let mut data = match serde_json::to_vec(&result) {
        Ok(data) => data,
        Err(_) => return DagMlStatusCode::VALIDATION_ERROR,
    };
    *out_result_json = DagMlOwnedBytes {
        ptr: data.as_mut_ptr(),
        len: data.len(),
        capacity: data.capacity(),
    };
    std::mem::forget(data);
    DagMlStatusCode::OK
}

unsafe extern "C" fn phase_controller_invoke_stub(
    user_data: *mut c_void,
    task_json: DagMlBytesView,
    out_result_json: *mut DagMlOwnedBytes,
) -> DagMlStatusCode {
    if user_data.is_null() || task_json.ptr.is_null() || out_result_json.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<ControllerStub>());
    state.task_json = slice::from_raw_parts(task_json.ptr, task_json.len).to_vec();
    let task = match serde_json::from_slice::<NodeTask>(&state.task_json) {
        Ok(task) => task,
        Err(_) => return DagMlStatusCode::VALIDATION_ERROR,
    };
    state
        .task_node_ids
        .push(task.node_plan.node_id.as_str().to_string());
    state.invocation_count += 1;

    let (output_port, handle_kind) = match task.node_plan.kind {
        NodeKind::Model | NodeKind::Tuner => ("oof", HandleKind::Prediction),
        _ => ("x_out", HandleKind::Data),
    };
    let sample_ids = match task.fold_id.as_ref().map(FoldId::as_str) {
        Some("fold:0") => vec![SampleId::new("sample:1").unwrap()],
        Some("fold:1") => vec![SampleId::new("sample:2").unwrap()],
        _ => vec![SampleId::new("sample:full").unwrap()],
    };
    let predictions = if handle_kind == HandleKind::Prediction {
        vec![PredictionBlock {
            prediction_id: Some(format!(
                "prediction:{}:{}:{}",
                task.node_plan.node_id,
                task.phase.as_str(),
                task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
            )),
            producer_node: task.node_plan.node_id.clone(),
            producer_port: Some(output_port.to_string()),
            partition: if task.phase == Phase::FitCv {
                PredictionPartition::Validation
            } else {
                PredictionPartition::Final
            },
            fold_id: if task.phase == Phase::FitCv {
                task.fold_id.clone()
            } else {
                None
            },
            sample_ids,
            values: vec![vec![state.invocation_count as f64]].into(),
            target_names: vec!["y".to_string()],
        }]
    } else {
        Vec::new()
    };
    let result = NodeResult {
        schema_version: None,
        node_id: task.node_plan.node_id.clone(),
        outputs: BTreeMap::from([(
            output_port.to_string(),
            HandleRef {
                handle: state.invocation_count as DagMlHandle,
                kind: handle_kind,
                owner_controller: task.node_plan.controller_id.clone(),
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
                "lineage:{}:{}:{}:{}",
                task.node_plan.node_id,
                task.phase.as_str(),
                task.variant_id
                    .as_ref()
                    .map(VariantId::as_str)
                    .unwrap_or("base"),
                task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
            ))
            .unwrap(),
            run_id: task.run_id.clone(),
            node_id: task.node_plan.node_id.clone(),
            phase: task.phase,
            controller_id: task.node_plan.controller_id.clone(),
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
            loss_attestations: task.required_loss_attestations.clone(),
            early_stopping_records: Vec::new(),
            fit_observation: None,
            target_domain: None,
        },
    };
    if result.validate_for_task(&task).is_err() {
        return DagMlStatusCode::VALIDATION_ERROR;
    }
    let mut data = match serde_json::to_vec(&result) {
        Ok(data) => data,
        Err(_) => return DagMlStatusCode::VALIDATION_ERROR,
    };
    *out_result_json = DagMlOwnedBytes {
        ptr: data.as_mut_ptr(),
        len: data.len(),
        capacity: data.capacity(),
    };
    std::mem::forget(data);
    DagMlStatusCode::OK
}

unsafe extern "C" fn controller_invoke_error_stub(
    user_data: *mut c_void,
    task_json: DagMlBytesView,
    out_result_json: *mut DagMlOwnedBytes,
) -> DagMlStatusCode {
    if user_data.is_null() || task_json.ptr.is_null() || out_result_json.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<ControllerStub>());
    state.task_json = slice::from_raw_parts(task_json.ptr, task_json.len).to_vec();
    let mut data = b"{}".to_vec();
    *out_result_json = DagMlOwnedBytes {
        ptr: data.as_mut_ptr(),
        len: data.len(),
        capacity: data.capacity(),
    };
    std::mem::forget(data);
    DagMlStatusCode::VALIDATION_ERROR
}

unsafe extern "C" fn controller_invoke_unknown_status_stub(
    user_data: *mut c_void,
    task_json: DagMlBytesView,
    out_result_json: *mut DagMlOwnedBytes,
) -> DagMlStatusCode {
    if user_data.is_null() || task_json.ptr.is_null() || out_result_json.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<ControllerStub>());
    state.task_json = slice::from_raw_parts(task_json.ptr, task_json.len).to_vec();
    DagMlStatusCode(998)
}

unsafe extern "C" fn controller_release_bytes_stub(user_data: *mut c_void, bytes: DagMlOwnedBytes) {
    if user_data.is_null() || bytes.ptr.is_null() {
        return;
    }
    let state = &mut *(user_data.cast::<ControllerStub>());
    state.release_count += 1;
    drop(Vec::from_raw_parts(bytes.ptr, bytes.len, bytes.capacity));
}

unsafe extern "C" fn controller_release_stub(user_data: *mut c_void, handle: DagMlHandle) {
    if user_data.is_null() {
        return;
    }
    let state = &mut *(user_data.cast::<ControllerStub>());
    state.release_handles.push(handle);
}

unsafe extern "C" fn controller_destroy_stub(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    let state = &mut *(user_data.cast::<ControllerStub>());
    state.destroy_count += 1;
}

unsafe extern "C" fn artifact_store_materialize_stub(
    user_data: *mut c_void,
    request_json: DagMlBytesView,
    out_handle: *mut DagMlHandleRef,
) -> DagMlStatusCode {
    if user_data.is_null() || request_json.ptr.is_null() || out_handle.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<ArtifactStoreStub>());
    state.materialize_json = slice::from_raw_parts(request_json.ptr, request_json.len).to_vec();
    *out_handle = state.handle;
    state.status
}

unsafe extern "C" fn artifact_store_release_stub(user_data: *mut c_void, handle: DagMlHandle) {
    if user_data.is_null() {
        return;
    }
    let state = &mut *(user_data.cast::<ArtifactStoreStub>());
    state.release_handles.push(handle);
}

unsafe extern "C" fn artifact_store_destroy_stub(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    let state = &mut *(user_data.cast::<ArtifactStoreStub>());
    state.destroy_count += 1;
}

unsafe extern "C" fn prediction_cache_load_blocks_stub(
    user_data: *mut c_void,
    requirement_key: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
) -> DagMlStatusCode {
    if user_data.is_null() || requirement_key.ptr.is_null() || out_json.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<PredictionCacheStub>());
    state.load_key = slice::from_raw_parts(requirement_key.ptr, requirement_key.len).to_vec();
    let key = String::from_utf8_lossy(&state.load_key).to_string();
    state.load_keys.push(key.clone());
    let mut data = state
        .blocks_by_key
        .get(&key)
        .cloned()
        .unwrap_or_else(|| state.blocks_json.clone());
    *out_json = DagMlOwnedBytes {
        ptr: data.as_mut_ptr(),
        len: data.len(),
        capacity: data.capacity(),
    };
    std::mem::forget(data);
    DagMlStatusCode::OK
}

unsafe extern "C" fn prediction_cache_load_blocks_error_stub(
    user_data: *mut c_void,
    requirement_key: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
) -> DagMlStatusCode {
    if user_data.is_null() || requirement_key.ptr.is_null() || out_json.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<PredictionCacheStub>());
    state.load_key = slice::from_raw_parts(requirement_key.ptr, requirement_key.len).to_vec();
    let mut data = b"[]".to_vec();
    *out_json = DagMlOwnedBytes {
        ptr: data.as_mut_ptr(),
        len: data.len(),
        capacity: data.capacity(),
    };
    std::mem::forget(data);
    DagMlStatusCode::VALIDATION_ERROR
}

unsafe extern "C" fn prediction_cache_load_blocks_unknown_status_stub(
    user_data: *mut c_void,
    requirement_key: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
) -> DagMlStatusCode {
    if user_data.is_null() || requirement_key.ptr.is_null() || out_json.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<PredictionCacheStub>());
    state.load_key = slice::from_raw_parts(requirement_key.ptr, requirement_key.len).to_vec();
    DagMlStatusCode(999)
}

unsafe extern "C" fn prediction_cache_materialize_stub(
    user_data: *mut c_void,
    request_json: DagMlBytesView,
    out_handle: *mut DagMlHandle,
) -> DagMlStatusCode {
    if user_data.is_null() || request_json.ptr.is_null() || out_handle.is_null() {
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let state = &mut *(user_data.cast::<PredictionCacheStub>());
    state.materialize_json = slice::from_raw_parts(request_json.ptr, request_json.len).to_vec();
    state.materialize_count += 1;
    *out_handle = 77;
    DagMlStatusCode::OK
}

unsafe extern "C" fn prediction_cache_release_bytes_stub(
    user_data: *mut c_void,
    bytes: DagMlOwnedBytes,
) {
    if user_data.is_null() || bytes.ptr.is_null() {
        return;
    }
    let state = &mut *(user_data.cast::<PredictionCacheStub>());
    state.release_count += 1;
    drop(Vec::from_raw_parts(bytes.ptr, bytes.len, bytes.capacity));
}

unsafe extern "C" fn prediction_cache_release_stub(user_data: *mut c_void, handle: DagMlHandle) {
    if user_data.is_null() {
        return;
    }
    let state = &mut *(user_data.cast::<PredictionCacheStub>());
    state.release_handles.push(handle);
}

unsafe extern "C" fn prediction_cache_destroy_stub(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    let state = &mut *(user_data.cast::<PredictionCacheStub>());
    state.destroy_count += 1;
}

fn controller_task_result_fixture() -> (ControllerId, NodeTask, NodeResult) {
    let controller_id = ControllerId::new("controller:transform").unwrap();
    let node_id = NodeId::new("transform:scale").unwrap();
    let task = NodeTask {
        inner_fold_set: None,
        residual_targets: None,
        run_id: RunId::new("run:cabi.controller").unwrap(),
        node_plan: NodePlan {
            inner_cv: None,
            node_id: node_id.clone(),
            kind: NodeKind::Transform,
            controller_id: controller_id.clone(),
            controller_version: "0.1.0".to_string(),
            supported_phases: BTreeSet::from([Phase::FitCv]),
            controller_capabilities: BTreeSet::from([
                ControllerCapability::Deterministic,
                ControllerCapability::ThreadSafe,
            ]),
            training_losses: Vec::new(),
            fit_scope: ControllerFitScope::FoldTrain,
            rng_policy: RngPolicy::UsesCoreSeed,
            artifact_policy: ArtifactPolicy::Serializable,
            input_nodes: Vec::new(),
            output_nodes: Vec::new(),
            shape_plan: None,
            data_bindings: Vec::new(),
            params: BTreeMap::new(),
            params_fingerprint: "params:controller-fixture".to_string(),
        },
        phase: Phase::FitCv,
        resources: None,
        variant_id: Some(VariantId::new("variant:controller").unwrap()),
        variant: None,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        branch_path: Vec::new(),
        input_handles: BTreeMap::new(),
        data_views: BTreeMap::new(),
        data_view_receipts: BTreeMap::new(),
        prediction_inputs: BTreeMap::new(),
        prediction_feature_matrix: None,
        stacking_features: Default::default(),
        prediction_feature_off_fold_matrix: None,
        artifact_inputs: BTreeMap::new(),
        required_loss_attestations: Vec::new(),
        fit_influence: dag_ml_core::FitInfluenceTask::default(),
        seed: Some(42),
        terminal_data_outputs: Vec::new(),
        terminal_procedures: Vec::new(),
        warm_start_fold: None,
        keep_fold_model: false,
    };
    let result = NodeResult {
        schema_version: None,
        node_id: node_id.clone(),
        outputs: BTreeMap::from([(
            "out".to_string(),
            HandleRef {
                handle: 88,
                kind: HandleKind::Data,
                owner_controller: controller_id.clone(),
            },
        )]),
        predictions: Vec::new(),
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
            record_id: LineageId::new("lineage:cabi.controller").unwrap(),
            run_id: task.run_id.clone(),
            node_id,
            phase: task.phase,
            controller_id: controller_id.clone(),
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
    };
    result.validate_for_task(&task).unwrap();
    (controller_id, task, result)
}

fn aggregation_controller_task_result_fixture() -> (
    ControllerId,
    AggregationControllerTask,
    AggregationControllerResult,
) {
    let controller_id = ControllerId::new("controller:agg.trimmed").unwrap();
    let task: AggregationControllerTask = serde_json::from_value(serde_json::json!({
        "schema_version": DAG_ML_AGGREGATION_CONTROLLER_TASK_SCHEMA_VERSION,
        "task_id": "agg-task:cabi",
        "controller_id": "controller:agg.trimmed",
        "policy": {
            "aggregation_level": "sample",
            "method": "custom_controller",
            "custom_controller": {
                "controller_id": "controller:agg.trimmed",
                "params": {"trim": 0.1}
            }
        },
        "input": {
            "input_kind": "observation_to_sample",
            "block": {
                "prediction_id": "pred:obs",
                "producer_node": "model:base",
                "partition": "validation",
                "fold_id": "fold:0",
                "observation_ids": ["obs:1", "obs:2"],
                "values": [[2.0], [6.0]],
                "target_names": ["y"]
            },
            "relations": {
                "records": [
                    {
                        "observation_id": "obs:1",
                        "sample_id": "sample:1",
                        "target_id": "target:1",
                        "group_id": "group:1",
                        "is_augmented": false
                    },
                    {
                        "observation_id": "obs:2",
                        "sample_id": "sample:1",
                        "target_id": "target:1",
                        "group_id": "group:1",
                        "is_augmented": false
                    }
                ]
            },
            "requested_sample_order": ["sample:1"]
        }
    }))
    .unwrap();
    let result: AggregationControllerResult = serde_json::from_value(serde_json::json!({
        "schema_version": DAG_ML_AGGREGATION_CONTROLLER_RESULT_SCHEMA_VERSION,
        "task_id": "agg-task:cabi",
        "output": {
            "output_kind": "sample",
            "block": {
                "prediction_id": "pred:obs:sample_agg",
                "producer_node": "model:base",
                "partition": "validation",
                "fold_id": "fold:0",
                "sample_ids": ["sample:1"],
                "values": [[4.0]],
                "target_names": ["y"]
            }
        }
    }))
    .unwrap();
    task.validate().unwrap();
    result.validate_for_task(&task).unwrap();
    (controller_id, task, result)
}

fn artifact_materialization_request_fixture() -> ArtifactMaterializationRequest {
    ArtifactMaterializationRequest {
        run_id: RunId::new("run:cabi.artifact").unwrap(),
        bundle_id: BundleId::new("bundle:cabi.artifact").unwrap(),
        node_id: NodeId::new("model:base").unwrap(),
        phase: Phase::Predict,
        variant_id: Some(VariantId::new("variant:selected").unwrap()),
        controller_id: ControllerId::new("controller:model").unwrap(),
        artifact: ArtifactRef {
            id: ArtifactId::new("artifact:model.base").unwrap(),
            kind: "sklearn_pickle".to_string(),
            controller_id: ControllerId::new("controller:model").unwrap(),
            backend: None,
            uri: None,
            content_fingerprint: None,
            size_bytes: Some(1024),
            plugin: None,
            plugin_version: None,
            abi_major: None,
            abi_min_minor: None,
            native_predictor_descriptor: None,
            native_estimator_descriptor: None,
        },
        params_fingerprint: "params:artifact-fixture".to_string(),
        training_loss_fingerprint: None,
    }
}

#[test]
fn data_vtable_exposes_feature_arrow_slot() {
    let table = DagMlDataVTable {
        abi_version: DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION,
        user_data: std::ptr::null_mut(),
        materialize: Some(materialize_stub),
        make_view: None,
        view_identity: None,
        target_arrow: None,
        feature_arrow: Some(feature_arrow_stub),
        release: None,
        destroy: None,
    };

    assert_eq!(table.abi_version, DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION);
    assert!(table.materialize.is_some());
    assert!(table.feature_arrow.is_some());
}

#[test]
fn c_abi_runtime_data_provider_rejects_unknown_payload_versions() {
    for abi_version in [1, DAG_ML_DATA_PROVIDER_VIEW_REQUEST_ABI_VERSION + 1] {
        let table = DagMlDataVTable {
            abi_version,
            user_data: std::ptr::null_mut(),
            materialize: Some(materialize_stub),
            make_view: Some(make_view_stub),
            view_identity: None,
            target_arrow: None,
            feature_arrow: None,
            release: None,
            destroy: None,
        };
        let error = CAbiRuntimeDataProvider::new(
            ControllerId::new("controller:data.provider").unwrap(),
            7,
            table,
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("ABI version"));
    }
}

#[test]
fn c_abi_runtime_data_provider_routes_materialize_and_view_requests() {
    for abi_version in [
        DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION,
        DAG_ML_DATA_PROVIDER_VIEW_REQUEST_ABI_VERSION,
    ] {
        assert_data_provider_view_payload(abi_version);
    }
}

fn assert_data_provider_view_payload(abi_version: u32) {
    let mut state = DataProviderStub::default();
    let table = DagMlDataVTable {
        abi_version,
        user_data: (&mut state as *mut DataProviderStub).cast::<c_void>(),
        materialize: Some(materialize_stub),
        make_view: Some(make_view_stub),
        view_identity: None,
        target_arrow: None,
        feature_arrow: None,
        release: Some(data_release_stub),
        destroy: None,
    };
    let binding = DataBinding {
        node_id: NodeId::new("model:base").unwrap(),
        input_name: "x".to_string(),
        request_id: "nir-to-tabular".to_string(),
        schema_fingerprint: "f97b37872fa22134b508f98fd8e207e5b776b52594fb8f6f5c3e15bee212246b"
            .to_string(),
        plan_fingerprint: "7c5431d85574b3f337022fa5d25971d5b5cf445b90331b49938f573ff6901e4d"
            .to_string(),
        relation_fingerprint: Some(
            "a3a7e329df35db9f2883a17b8611b7fae6dcaa031875e3ec2c9be1b9e29cbe10".to_string(),
        ),
        output_representation: "tabular_numeric".to_string(),
        feature_set_id: Some("x".to_string()),
        source_ids: vec!["nir".to_string()],
        require_relations: true,
        view_policy: DataViewPolicy::default(),
        metadata: BTreeMap::new(),
    };
    {
        let provider = CAbiRuntimeDataProvider::new(
            ControllerId::new("controller:data.provider").unwrap(),
            7,
            table,
        )
        .unwrap();
        let data = provider
            .materialize(&DataMaterializationRequest {
                run_id: RunId::new("run:cabi.data").unwrap(),
                node_id: binding.node_id.clone(),
                input_name: binding.input_name.clone(),
                phase: Phase::FitCv,
                variant_id: Some(VariantId::new("variant:base").unwrap()),
                fold_id: Some(FoldId::new("fold:0").unwrap()),
                binding: binding.clone(),
                predict_cohort: None,
            })
            .unwrap();

        assert_eq!(data.handle, 41);
        assert_eq!(data.kind, HandleKind::Data);
        assert_eq!(state.materialize_dataset, 7);
        let materialize_json: serde_json::Value =
            serde_json::from_slice(&state.materialize_json).unwrap();
        assert_eq!(materialize_json["phase"], "FIT_CV");
        assert_eq!(materialize_json["request_id"], "nir-to-tabular");
        assert_eq!(materialize_json["source_ids"][0], "nir");

        let view = provider
            .make_view(&DataViewRequest {
                run_id: RunId::new("run:cabi.data").unwrap(),
                node_id: binding.node_id.clone(),
                input_name: binding.input_name.clone(),
                phase: Phase::FitCv,
                variant_id: Some(VariantId::new("variant:base").unwrap()),
                fold_id: Some(FoldId::new("fold:0").unwrap()),
                binding,
                data_handle: data,
                view: DataProviderViewSpec {
                    sample_ids: Some(vec![SampleId::new("s1").unwrap()]),
                    partition: DataRequestPartition::FoldTrain,
                    fold_id: Some(FoldId::new("fold:0").unwrap()),
                    source_ids: Some(vec!["nir".to_string()]),
                    columns: Some(vec!["abs_1000".to_string()]),
                    include_augmented: true,
                    include_excluded: false,
                    branch_view: None,
                    extra: BTreeMap::new(),
                },
                view_key: "view:v1:attested-selector".to_string(),
                view_seed: Some(29),
                predict_cohort: None,
            })
            .unwrap();

        assert_eq!(view.handle, 42);
        assert_eq!(view.kind, HandleKind::DataView);
        assert_eq!(state.make_view_parent, 41);
        let view_json: serde_json::Value = serde_json::from_slice(&state.make_view_json).unwrap();
        let selector = if abi_version == DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION {
            assert!(view_json.get("view_key").is_none());
            &view_json
        } else {
            let fixture: serde_json::Value = serde_json::from_str(include_str!(
                "../../../examples/fixtures/data/data_view_request_v3.json"
            ))
            .unwrap();
            assert_eq!(view_json, fixture);
            assert_eq!(view_json["run_id"], "run:cabi.data");
            assert_eq!(view_json["node_id"], "model:base");
            assert_eq!(view_json["input_name"], "x");
            assert_eq!(view_json["view_key"], "view:v1:attested-selector");
            assert_eq!(view_json["view_seed"], 29);
            assert_eq!(view_json["binding"]["request_id"], "nir-to-tabular");
            assert_eq!(view_json["phase"], "FIT_CV");
            assert_eq!(view_json["variant_id"], "variant:base");
            assert_eq!(view_json["fold_id"], "fold:0");
            assert_eq!(view_json["data_handle"]["handle"], 41);
            assert_eq!(view_json["data_handle"]["kind"], "data");
            assert!(view_json.get("predict_cohort").is_none());
            assert_eq!(
                view_json
                    .as_object()
                    .unwrap()
                    .keys()
                    .map(String::as_str)
                    .collect::<BTreeSet<_>>(),
                BTreeSet::from([
                    "run_id",
                    "node_id",
                    "input_name",
                    "phase",
                    "variant_id",
                    "fold_id",
                    "binding",
                    "data_handle",
                    "view",
                    "view_key",
                    "view_seed",
                ]),
            );
            &view_json["view"]
        };
        assert_eq!(selector["partition"], "fold_train");
        assert_eq!(selector["fold_id"], "fold:0");
        assert_eq!(selector["sample_ids"][0], "s1");
        assert_eq!(selector["columns"][0], "abs_1000");
    }
    assert_eq!(state.release_handles, vec![42, 41]);
}

#[test]
fn c_abi_materialization_preserves_optional_cohort_authority() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../examples/fixtures/data/data_view_request_v3.json"
    ))
    .unwrap();
    let binding: DataBinding = serde_json::from_value(fixture["binding"].clone()).unwrap();
    let relations: Relations = serde_json::from_value(serde_json::json!({
        "records":[{"observation_id":"obs.H001","sample_id":"H001","source_id":"nir"}]
    }))
    .unwrap();
    let cohort = dag_ml_core::PredictCohort::from_relations(
        dag_ml_core::PredictCohortRole::ExternalTest,
        relations,
        vec!["y".into()],
        "a".repeat(64),
        Some("b".repeat(64)),
    )
    .unwrap();
    let mut state = DataProviderStub::default();
    let table = DagMlDataVTable {
        abi_version: DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION,
        user_data: (&mut state as *mut DataProviderStub).cast::<c_void>(),
        materialize: Some(materialize_stub),
        make_view: Some(make_view_stub),
        view_identity: None,
        target_arrow: None,
        feature_arrow: None,
        release: Some(data_release_stub),
        destroy: None,
    };
    let provider = CAbiRuntimeDataProvider::new(
        ControllerId::new("controller:data.provider").unwrap(),
        0,
        table,
    )
    .unwrap();
    let mut request = DataMaterializationRequest {
        run_id: RunId::new("run:cohort-transport").unwrap(),
        node_id: binding.node_id.clone(),
        input_name: binding.input_name.clone(),
        phase: Phase::FitCv,
        variant_id: None,
        fold_id: None,
        binding,
        predict_cohort: None,
    };
    provider.materialize(&request).unwrap();
    let training: serde_json::Value = serde_json::from_slice(&state.materialize_json).unwrap();
    assert!(training.get("predict_cohort").is_none());
    request.predict_cohort = Some(cohort.clone());
    provider.materialize(&request).unwrap();
    let external_test: serde_json::Value = serde_json::from_slice(&state.materialize_json).unwrap();
    assert_eq!(external_test["phase"], training["phase"]);
    assert_eq!(
        external_test["predict_cohort"],
        serde_json::to_value(cohort).unwrap()
    );
}

#[test]
fn c_abi_v3_view_request_preserves_nullable_scope_and_predict_cohort() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../examples/fixtures/data/data_view_request_v3.json"
    ))
    .unwrap();
    let binding: DataBinding = serde_json::from_value(fixture["binding"].clone()).unwrap();
    let relations: Relations = serde_json::from_value(serde_json::json!({
        "records": [{
            "observation_id": "obs.H001", "sample_id": "sample:heldout:1",
            "target_id": "target:heldout:1", "group_id": "group:heldout",
            "origin_sample_id": null, "source_id": "nir", "is_augmented": false
        }]
    }))
    .unwrap();
    let cohort = dag_ml_core::PredictCohort::from_relations(
        dag_ml_core::PredictCohortRole::ExternalTest,
        relations,
        vec!["y".into()],
        "a".repeat(64),
        Some("b".repeat(64)),
    )
    .unwrap();
    let mut state = DataProviderStub::default();
    let table = DagMlDataVTable {
        abi_version: DAG_ML_DATA_PROVIDER_VIEW_REQUEST_ABI_VERSION,
        user_data: (&mut state as *mut DataProviderStub).cast::<c_void>(),
        materialize: Some(materialize_stub),
        make_view: Some(make_view_stub),
        view_identity: None,
        target_arrow: None,
        feature_arrow: None,
        release: Some(data_release_stub),
        destroy: None,
    };
    let provider = CAbiRuntimeDataProvider::new(
        ControllerId::new("controller:data.provider").unwrap(),
        7,
        table,
    )
    .unwrap();
    provider
        .make_view(&DataViewRequest {
            run_id: RunId::new("run:cabi.predict").unwrap(),
            node_id: binding.node_id.clone(),
            input_name: binding.input_name.clone(),
            phase: Phase::Predict,
            variant_id: None,
            fold_id: None,
            binding,
            data_handle: HandleRef {
                handle: 41,
                kind: HandleKind::Data,
                owner_controller: ControllerId::new("controller:data.provider").unwrap(),
            },
            view: DataProviderViewSpec {
                sample_ids: None,
                partition: DataRequestPartition::Predict,
                fold_id: None,
                source_ids: None,
                columns: None,
                include_augmented: false,
                include_excluded: false,
                branch_view: None,
                extra: BTreeMap::new(),
            },
            view_key: "view:v1:predict".to_string(),
            view_seed: None,
            predict_cohort: Some(cohort),
        })
        .unwrap();
    let request: serde_json::Value = serde_json::from_slice(&state.make_view_json).unwrap();
    assert!(request.as_object().unwrap().contains_key("variant_id"));
    assert!(request.as_object().unwrap().contains_key("fold_id"));
    assert!(request["view"]
        .as_object()
        .unwrap()
        .contains_key("sample_ids"));
    assert!(request["variant_id"].is_null());
    assert!(request["fold_id"].is_null());
    assert!(request["view"]["sample_ids"].is_null());
    assert!(request.get("view_seed").is_none());
    assert_eq!(request["predict_cohort"]["role"], "external_test");
}

#[test]
fn c_abi_runtime_controller_routes_node_task_and_result_json() {
    let (controller_id, task, expected) = controller_task_result_fixture();
    let mut state = ControllerStub {
        result_json: serde_json::to_vec(&expected).unwrap(),
        ..Default::default()
    };
    let table = DagMlControllerVTable {
        abi_version: 2,
        user_data: (&mut state as *mut ControllerStub).cast::<c_void>(),
        clone_with: None,
        describe: None,
        fit: None,
        predict: None,
        invoke: Some(controller_invoke_stub),
        release_bytes: Some(controller_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let controller = CAbiRuntimeController::new(controller_id.clone(), table).unwrap();
    let actual = controller.invoke(&task).unwrap();
    assert_eq!(controller.controller_id(), &controller_id);
    assert_eq!(actual, expected);
    assert_eq!(state.release_count, 1);

    let task_json: serde_json::Value = serde_json::from_slice(&state.task_json).unwrap();
    assert_eq!(task_json["node_plan"]["node_id"], "transform:scale");
    assert_eq!(task_json["phase"], "FIT_CV");
    assert_eq!(task_json["seed"], 42);
}

#[test]
fn c_abi_runtime_controller_routes_aggregation_task_and_result_json() {
    let (controller_id, task, expected) = aggregation_controller_task_result_fixture();
    let mut state = ControllerStub {
        result_json: serde_json::to_vec(&expected).unwrap(),
        ..Default::default()
    };
    let table = DagMlControllerVTable {
        abi_version: 2,
        user_data: (&mut state as *mut ControllerStub).cast::<c_void>(),
        clone_with: None,
        describe: None,
        fit: None,
        predict: None,
        invoke: Some(controller_invoke_stub),
        release_bytes: Some(controller_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let controller = CAbiRuntimeController::new(controller_id.clone(), table).unwrap();
    let actual = controller.invoke_aggregation(&task).unwrap();
    assert_eq!(controller.controller_id(), &controller_id);
    assert_eq!(actual, expected);
    assert_eq!(state.release_count, 1);

    let task_json: serde_json::Value = serde_json::from_slice(&state.task_json).unwrap();
    assert_eq!(task_json["task_id"], "agg-task:cabi");
    assert_eq!(task_json["controller_id"], "controller:agg.trimmed");
    assert_eq!(task_json["input"]["input_kind"], "observation_to_sample");
}

#[test]
fn c_abi_runtime_controller_releases_result_handles_on_drop() {
    let (controller_id, task, expected) = controller_task_result_fixture();
    let mut state = ControllerStub {
        result_json: serde_json::to_vec(&expected).unwrap(),
        ..Default::default()
    };
    {
        let table = DagMlControllerVTable {
            abi_version: 2,
            user_data: (&mut state as *mut ControllerStub).cast::<c_void>(),
            clone_with: None,
            describe: None,
            fit: None,
            predict: None,
            invoke: Some(controller_invoke_stub),
            release_bytes: Some(controller_release_bytes_stub),
            release: Some(controller_release_stub),
            destroy: Some(controller_destroy_stub),
        };
        let controller = CAbiRuntimeController::new(controller_id, table).unwrap();
        let actual = controller.invoke(&task).unwrap();
        assert_eq!(actual.outputs["out"].handle, 88);
        assert!(state.release_handles.is_empty());
    }
    assert_eq!(state.release_handles, vec![88]);
    assert_eq!(state.destroy_count, 0);
}

#[test]
fn c_abi_runtime_controller_owned_vtable_destroys_user_data_after_handles() {
    let (controller_id, task, expected) = controller_task_result_fixture();
    let mut state = ControllerStub {
        result_json: serde_json::to_vec(&expected).unwrap(),
        ..Default::default()
    };
    {
        let table = DagMlControllerVTable {
            abi_version: DAG_ML_CONTROLLER_VTABLE_OWNED_ABI_VERSION,
            user_data: (&mut state as *mut ControllerStub).cast::<c_void>(),
            clone_with: None,
            describe: None,
            fit: None,
            predict: None,
            invoke: Some(controller_invoke_stub),
            release_bytes: Some(controller_release_bytes_stub),
            release: Some(controller_release_stub),
            destroy: Some(controller_destroy_stub),
        };
        let controller = CAbiRuntimeController::new(controller_id, table).unwrap();
        let actual = controller.invoke(&task).unwrap();
        assert_eq!(actual.outputs["out"].handle, 88);
        assert!(state.release_handles.is_empty());
        assert_eq!(state.destroy_count, 0);
    }
    assert_eq!(state.release_handles, vec![88]);
    assert_eq!(state.destroy_count, 1);
}

#[test]
fn c_abi_runtime_controller_releases_invalid_result_handles_immediately() {
    let (controller_id, task, mut result) = controller_task_result_fixture();
    result.lineage.seed = Some(999);
    let mut state = ControllerStub {
        result_json: serde_json::to_vec(&result).unwrap(),
        ..Default::default()
    };
    {
        let table = DagMlControllerVTable {
            abi_version: 2,
            user_data: (&mut state as *mut ControllerStub).cast::<c_void>(),
            clone_with: None,
            describe: None,
            fit: None,
            predict: None,
            invoke: Some(controller_invoke_stub),
            release_bytes: Some(controller_release_bytes_stub),
            release: Some(controller_release_stub),
            destroy: None,
        };
        let controller = CAbiRuntimeController::new(controller_id, table).unwrap();
        let error = controller.invoke(&task).unwrap_err();
        assert!(format!("{error}").contains("has seed"));
        assert_eq!(state.release_handles, vec![88]);
    }
    assert_eq!(state.release_handles, vec![88]);
}

#[test]
fn c_abi_runtime_controller_releases_error_buffers() {
    let (controller_id, task, _) = controller_task_result_fixture();
    let mut state = ControllerStub::default();
    let table = DagMlControllerVTable {
        abi_version: 2,
        user_data: (&mut state as *mut ControllerStub).cast::<c_void>(),
        clone_with: None,
        describe: None,
        fit: None,
        predict: None,
        invoke: Some(controller_invoke_error_stub),
        release_bytes: Some(controller_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let controller = CAbiRuntimeController::new(controller_id, table).unwrap();
    let error = controller.invoke(&task).unwrap_err();
    assert!(format!("{error}").contains("controller invoke rejected request"));
    assert_eq!(state.release_count, 1);

    let task_json: serde_json::Value = serde_json::from_slice(&state.task_json).unwrap();
    assert_eq!(task_json["node_plan"]["node_id"], "transform:scale");
}

unsafe extern "C" fn controller_invoke_operator_failure_stub(
    _user_data: *mut c_void,
    _task_json: DagMlBytesView,
    out_result_json: *mut DagMlOwnedBytes,
) -> DagMlStatusCode {
    let mut data = b"ValueError: no fit\n  at line 3".to_vec();
    *out_result_json = DagMlOwnedBytes {
        ptr: data.as_mut_ptr(),
        len: data.len(),
        capacity: data.capacity(),
    };
    std::mem::forget(data);
    DagMlStatusCode::OPERATOR_FAILURE
}

#[test]
fn c_abi_runtime_controller_reports_an_operator_failure() {
    let (controller_id, task, _) = controller_task_result_fixture();
    let mut state = ControllerStub::default();
    let table = DagMlControllerVTable {
        abi_version: 2,
        user_data: (&mut state as *mut ControllerStub).cast::<c_void>(),
        clone_with: None,
        describe: None,
        fit: None,
        predict: None,
        invoke: Some(controller_invoke_operator_failure_stub),
        release_bytes: Some(controller_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let controller = CAbiRuntimeController::new(controller_id, table).unwrap();
    let error = controller.invoke(&task).unwrap_err();
    assert_eq!(error.code(), "operator_failure");
    assert_eq!(error.context()["error"], "ValueError: no fit");
    assert!(error
        .to_string()
        .ends_with("ValueError: no fit\n  at line 3"));
    assert_eq!(state.release_count, 1);
}

#[test]
fn c_abi_runtime_controller_reads_null_predictions_as_a_failed_operator() {
    let (controller_id, task, result) = controller_task_result_fixture();
    let mut result = serde_json::to_value(&result).unwrap();
    result["predictions"] = serde_json::json!([{"values": [[1.0], [null], [2.0]]}]);
    let mut state = ControllerStub {
        result_json: serde_json::to_vec(&result).unwrap(),
        ..Default::default()
    };
    let table = DagMlControllerVTable {
        abi_version: 2,
        user_data: (&mut state as *mut ControllerStub).cast::<c_void>(),
        clone_with: None,
        describe: None,
        fit: None,
        predict: None,
        invoke: Some(controller_invoke_stub),
        release_bytes: Some(controller_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let controller = CAbiRuntimeController::new(controller_id, table).unwrap();
    let error = controller.invoke(&task).unwrap_err();
    assert_eq!(error.code(), "operator_failure");
    assert_eq!(
        error.context()["error"],
        "non-finite predictions in 1 of 3 rows"
    );
}

#[test]
fn c_abi_runtime_controller_rejects_unknown_status_codes() {
    let (controller_id, task, _) = controller_task_result_fixture();
    let mut state = ControllerStub::default();
    let table = DagMlControllerVTable {
        abi_version: 2,
        user_data: (&mut state as *mut ControllerStub).cast::<c_void>(),
        clone_with: None,
        describe: None,
        fit: None,
        predict: None,
        invoke: Some(controller_invoke_unknown_status_stub),
        release_bytes: Some(controller_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let controller = CAbiRuntimeController::new(controller_id, table).unwrap();
    let error = controller.invoke(&task).unwrap_err();
    assert!(format!("{error}").contains("unknown status code 998"));
    assert_eq!(state.release_count, 0);

    let task_json: serde_json::Value = serde_json::from_slice(&state.task_json).unwrap();
    assert_eq!(task_json["node_plan"]["node_id"], "transform:scale");
}

#[test]
fn c_abi_artifact_store_materializes_typed_handles() {
    let request = artifact_materialization_request_fixture();
    let mut state = ArtifactStoreStub {
        handle: DagMlHandleRef {
            handle: 99,
            kind: DAG_ML_HANDLE_KIND_MODEL,
        },
        ..Default::default()
    };
    let table = DagMlArtifactStoreVTable {
        abi_version: 1,
        user_data: (&mut state as *mut ArtifactStoreStub).cast::<c_void>(),
        materialize: Some(artifact_store_materialize_stub),
        release: None,
        destroy: None,
    };
    let store = CAbiRuntimeArtifactStore::new(table).unwrap();
    let handle = store.materialize(&request).unwrap();
    assert_eq!(handle.handle, 99);
    assert_eq!(handle.kind, HandleKind::Model);
    assert_eq!(handle.owner_controller, request.controller_id);

    let request_json: serde_json::Value = serde_json::from_slice(&state.materialize_json).unwrap();
    assert_eq!(request_json["artifact"]["id"], "artifact:model.base");
    assert_eq!(request_json["controller_id"], "controller:model");
    assert_eq!(request_json["phase"], "PREDICT");
}

#[test]
fn c_abi_artifact_store_rejects_unknown_handle_kind() {
    let request = artifact_materialization_request_fixture();
    let mut state = ArtifactStoreStub {
        handle: DagMlHandleRef {
            handle: 99,
            kind: 999,
        },
        ..Default::default()
    };
    let table = DagMlArtifactStoreVTable {
        abi_version: 1,
        user_data: (&mut state as *mut ArtifactStoreStub).cast::<c_void>(),
        materialize: Some(artifact_store_materialize_stub),
        release: None,
        destroy: None,
    };
    let store = CAbiRuntimeArtifactStore::new(table).unwrap();
    let error = store.materialize(&request).unwrap_err();
    assert!(format!("{error}").contains("unknown ABI handle kind 999"));
}

#[test]
fn c_abi_artifact_store_releases_materialized_handles_on_drop() {
    let request = artifact_materialization_request_fixture();
    let mut state = ArtifactStoreStub {
        handle: DagMlHandleRef {
            handle: 99,
            kind: DAG_ML_HANDLE_KIND_MODEL,
        },
        ..Default::default()
    };
    {
        let table = DagMlArtifactStoreVTable {
            abi_version: 1,
            user_data: (&mut state as *mut ArtifactStoreStub).cast::<c_void>(),
            materialize: Some(artifact_store_materialize_stub),
            release: Some(artifact_store_release_stub),
            destroy: Some(artifact_store_destroy_stub),
        };
        let store = CAbiRuntimeArtifactStore::new(table).unwrap();
        let handle = store.materialize(&request).unwrap();
        assert_eq!(handle.handle, 99);
        assert!(state.release_handles.is_empty());
    }
    assert_eq!(state.release_handles, vec![99]);
    assert_eq!(state.destroy_count, 0);
}

#[test]
fn c_abi_artifact_store_owned_vtable_destroys_user_data_after_handles() {
    let request = artifact_materialization_request_fixture();
    let mut state = ArtifactStoreStub {
        handle: DagMlHandleRef {
            handle: 99,
            kind: DAG_ML_HANDLE_KIND_MODEL,
        },
        ..Default::default()
    };
    {
        let table = DagMlArtifactStoreVTable {
            abi_version: DAG_ML_ARTIFACT_STORE_VTABLE_OWNED_ABI_VERSION,
            user_data: (&mut state as *mut ArtifactStoreStub).cast::<c_void>(),
            materialize: Some(artifact_store_materialize_stub),
            release: Some(artifact_store_release_stub),
            destroy: Some(artifact_store_destroy_stub),
        };
        let store = CAbiRuntimeArtifactStore::new(table).unwrap();
        let handle = store.materialize(&request).unwrap();
        assert_eq!(handle.handle, 99);
        assert!(state.release_handles.is_empty());
        assert_eq!(state.destroy_count, 0);
    }
    assert_eq!(state.release_handles, vec![99]);
    assert_eq!(state.destroy_count, 1);
}

#[test]
fn c_abi_artifact_store_releases_unknown_kind_handles_immediately() {
    let request = artifact_materialization_request_fixture();
    let mut state = ArtifactStoreStub {
        handle: DagMlHandleRef {
            handle: 99,
            kind: 999,
        },
        ..Default::default()
    };
    {
        let table = DagMlArtifactStoreVTable {
            abi_version: 1,
            user_data: (&mut state as *mut ArtifactStoreStub).cast::<c_void>(),
            materialize: Some(artifact_store_materialize_stub),
            release: Some(artifact_store_release_stub),
            destroy: None,
        };
        let store = CAbiRuntimeArtifactStore::new(table).unwrap();
        let error = store.materialize(&request).unwrap_err();
        assert!(format!("{error}").contains("unknown ABI handle kind 999"));
    }
    assert_eq!(state.release_handles, vec![99]);
}

#[test]
fn c_abi_artifact_store_rejects_unknown_status_codes() {
    let request = artifact_materialization_request_fixture();
    let mut state = ArtifactStoreStub {
        status: DagMlStatusCode(997),
        ..Default::default()
    };
    let table = DagMlArtifactStoreVTable {
        abi_version: 1,
        user_data: (&mut state as *mut ArtifactStoreStub).cast::<c_void>(),
        materialize: Some(artifact_store_materialize_stub),
        release: None,
        destroy: None,
    };
    let store = CAbiRuntimeArtifactStore::new(table).unwrap();
    let error = store.materialize(&request).unwrap_err();
    assert!(format!("{error}").contains("unknown status code 997"));
}

#[test]
fn c_abi_prediction_cache_store_loads_blocks_and_materializes_handles() {
    let requirement = BundlePredictionRequirement {
        producer_node: NodeId::new("model:base").unwrap(),
        source_port: "pred".to_string(),
        consumer_node: NodeId::new("model:meta").unwrap(),
        target_port: "pred".to_string(),
        partition: PredictionPartition::Validation,
        prediction_level: dag_ml_core::PredictionLevel::Sample,
        fold_ids: vec![FoldId::new("fold:0").unwrap()],
        unit_ids: Vec::new(),
        sample_ids: vec![SampleId::new("sample:1").unwrap()],
        prediction_width: 1,
        target_names: vec!["y".to_string()],
    };
    let blocks = vec![PredictionBlock {
        prediction_id: Some("prediction:model:base.fold0".to_string()),
        producer_node: requirement.producer_node.clone(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        sample_ids: requirement.sample_ids.clone(),
        values: vec![vec![0.42]].into(),
        target_names: vec!["y".to_string()],
    }];
    let cache = build_prediction_cache_record(&requirement, &blocks).unwrap();
    let mut state = PredictionCacheStub {
        blocks_json: serde_json::to_vec(&blocks).unwrap(),
        ..Default::default()
    };
    let table = DagMlPredictionCacheVTable {
        abi_version: 1,
        user_data: (&mut state as *mut PredictionCacheStub).cast::<c_void>(),
        load_blocks: Some(prediction_cache_load_blocks_stub),
        materialize: Some(prediction_cache_materialize_stub),
        release_bytes: Some(prediction_cache_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let store = CAbiRuntimePredictionCacheStore::new(table).unwrap();
    let loaded = store.load_blocks(&requirement.key()).unwrap();
    assert_eq!(loaded, blocks);
    assert_eq!(
        String::from_utf8(state.load_key.clone()).unwrap(),
        requirement.key()
    );
    assert_eq!(state.release_count, 1);

    let handle = store
        .materialize(&PredictionCacheMaterializationRequest {
            run_id: RunId::new("run:prediction.cache.abi").unwrap(),
            bundle_id: BundleId::new("bundle:prediction.cache.abi").unwrap(),
            phase: Phase::Refit,
            variant_id: None,
            requirement: requirement.clone(),
            cache,
            producer_controller_id: ControllerId::new("controller:model").unwrap(),
        })
        .unwrap();
    assert_eq!(handle.handle, 77);
    assert_eq!(handle.kind, HandleKind::Prediction);
    assert_eq!(
        handle.owner_controller,
        ControllerId::new("controller:model").unwrap()
    );
    let request_json: serde_json::Value = serde_json::from_slice(&state.materialize_json).unwrap();
    assert_eq!(request_json["requirement"]["producer_node"], "model:base");
    assert_eq!(request_json["cache"]["requirement_key"], requirement.key());
}

#[test]
fn c_abi_prediction_cache_store_loads_aggregated_blocks() {
    let requirement = BundlePredictionRequirement {
        producer_node: NodeId::new("model:base").unwrap(),
        source_port: "pred".to_string(),
        consumer_node: NodeId::new("model:meta").unwrap(),
        target_port: "pred".to_string(),
        partition: PredictionPartition::Validation,
        prediction_level: PredictionLevel::Target,
        fold_ids: vec![FoldId::new("fold:0").unwrap()],
        unit_ids: vec![PredictionUnitId::Target(TargetId::new("target:1").unwrap())],
        sample_ids: Vec::new(),
        prediction_width: 1,
        target_names: vec!["y".to_string()],
    };
    let blocks = vec![AggregatedPredictionBlock {
        prediction_id: Some("prediction:model:base.target.fold0".to_string()),
        producer_node: requirement.producer_node.clone(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        level: PredictionLevel::Target,
        unit_ids: requirement.unit_ids.clone(),
        values: vec![vec![0.42]].into(),
        target_names: vec!["y".to_string()],
    }];
    let cache = build_aggregated_prediction_cache_record(&requirement, &blocks).unwrap();
    let mut state = PredictionCacheStub {
        blocks_json: serde_json::to_vec(&blocks).unwrap(),
        ..Default::default()
    };
    let table = DagMlPredictionCacheVTable {
        abi_version: 1,
        user_data: (&mut state as *mut PredictionCacheStub).cast::<c_void>(),
        load_blocks: Some(prediction_cache_load_blocks_stub),
        materialize: Some(prediction_cache_materialize_stub),
        release_bytes: Some(prediction_cache_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let store = CAbiRuntimePredictionCacheStore::new(table).unwrap();

    let loaded = store.load_aggregated_blocks(&requirement.key()).unwrap();
    assert_eq!(loaded, blocks);
    assert_eq!(
        String::from_utf8(state.load_key.clone()).unwrap(),
        requirement.key()
    );
    assert_eq!(state.release_count, 1);

    let handle = store
        .materialize(&PredictionCacheMaterializationRequest {
            run_id: RunId::new("run:prediction.cache.abi").unwrap(),
            bundle_id: BundleId::new("bundle:prediction.cache.abi").unwrap(),
            phase: Phase::Refit,
            variant_id: None,
            requirement: requirement.clone(),
            cache,
            producer_controller_id: ControllerId::new("controller:model").unwrap(),
        })
        .unwrap();
    assert_eq!(handle.handle, 77);
    let request_json: serde_json::Value = serde_json::from_slice(&state.materialize_json).unwrap();
    assert_eq!(request_json["requirement"]["prediction_level"], "target");
    assert_eq!(
        request_json["requirement"]["unit_ids"][0]["level"],
        "target"
    );
    assert_eq!(request_json["requirement"]["unit_ids"][0]["id"], "target:1");
    assert_eq!(request_json["cache"]["unit_ids"][0]["level"], "target");
}

#[test]
fn c_abi_prediction_cache_store_releases_materialized_handles_on_drop() {
    let requirement = BundlePredictionRequirement {
        producer_node: NodeId::new("model:base").unwrap(),
        source_port: "pred".to_string(),
        consumer_node: NodeId::new("model:meta").unwrap(),
        target_port: "pred".to_string(),
        partition: PredictionPartition::Validation,
        prediction_level: PredictionLevel::Sample,
        fold_ids: vec![FoldId::new("fold:0").unwrap()],
        unit_ids: Vec::new(),
        sample_ids: vec![SampleId::new("sample:1").unwrap()],
        prediction_width: 1,
        target_names: vec!["y".to_string()],
    };
    let blocks = vec![PredictionBlock {
        prediction_id: Some("prediction:model:base.fold0".to_string()),
        producer_node: requirement.producer_node.clone(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        sample_ids: requirement.sample_ids.clone(),
        values: vec![vec![0.42]].into(),
        target_names: vec!["y".to_string()],
    }];
    let cache = build_prediction_cache_record(&requirement, &blocks).unwrap();
    let mut state = PredictionCacheStub {
        blocks_json: serde_json::to_vec(&blocks).unwrap(),
        ..Default::default()
    };
    {
        let table = DagMlPredictionCacheVTable {
            abi_version: 1,
            user_data: (&mut state as *mut PredictionCacheStub).cast::<c_void>(),
            load_blocks: Some(prediction_cache_load_blocks_stub),
            materialize: Some(prediction_cache_materialize_stub),
            release_bytes: Some(prediction_cache_release_bytes_stub),
            release: Some(prediction_cache_release_stub),
            destroy: Some(prediction_cache_destroy_stub),
        };
        let store = CAbiRuntimePredictionCacheStore::new(table).unwrap();
        let handle = store
            .materialize(&PredictionCacheMaterializationRequest {
                run_id: RunId::new("run:prediction.cache.abi.release").unwrap(),
                bundle_id: BundleId::new("bundle:prediction.cache.abi.release").unwrap(),
                phase: Phase::Refit,
                variant_id: None,
                requirement: requirement.clone(),
                cache,
                producer_controller_id: ControllerId::new("controller:model").unwrap(),
            })
            .unwrap();
        assert_eq!(handle.handle, 77);
        assert!(state.release_handles.is_empty());
    }
    assert_eq!(state.release_handles, vec![77]);
    assert_eq!(state.destroy_count, 0);
}

#[test]
fn c_abi_prediction_cache_store_owned_vtable_destroys_user_data_after_handles() {
    let requirement = BundlePredictionRequirement {
        producer_node: NodeId::new("model:base").unwrap(),
        source_port: "pred".to_string(),
        consumer_node: NodeId::new("model:meta").unwrap(),
        target_port: "pred".to_string(),
        partition: PredictionPartition::Validation,
        prediction_level: PredictionLevel::Sample,
        fold_ids: vec![FoldId::new("fold:0").unwrap()],
        unit_ids: Vec::new(),
        sample_ids: vec![SampleId::new("sample:1").unwrap()],
        prediction_width: 1,
        target_names: vec!["y".to_string()],
    };
    let blocks = vec![PredictionBlock {
        prediction_id: Some("prediction:model:base.fold0".to_string()),
        producer_node: requirement.producer_node.clone(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        sample_ids: requirement.sample_ids.clone(),
        values: vec![vec![0.42]].into(),
        target_names: vec!["y".to_string()],
    }];
    let cache = build_prediction_cache_record(&requirement, &blocks).unwrap();
    let mut state = PredictionCacheStub {
        blocks_json: serde_json::to_vec(&blocks).unwrap(),
        ..Default::default()
    };
    {
        let table = DagMlPredictionCacheVTable {
            abi_version: DAG_ML_PREDICTION_CACHE_VTABLE_OWNED_ABI_VERSION,
            user_data: (&mut state as *mut PredictionCacheStub).cast::<c_void>(),
            load_blocks: Some(prediction_cache_load_blocks_stub),
            materialize: Some(prediction_cache_materialize_stub),
            release_bytes: Some(prediction_cache_release_bytes_stub),
            release: Some(prediction_cache_release_stub),
            destroy: Some(prediction_cache_destroy_stub),
        };
        let store = CAbiRuntimePredictionCacheStore::new(table).unwrap();
        let handle = store
            .materialize(&PredictionCacheMaterializationRequest {
                run_id: RunId::new("run:prediction.cache.abi.owned").unwrap(),
                bundle_id: BundleId::new("bundle:prediction.cache.abi.owned").unwrap(),
                phase: Phase::Refit,
                variant_id: None,
                requirement: requirement.clone(),
                cache,
                producer_controller_id: ControllerId::new("controller:model").unwrap(),
            })
            .unwrap();
        assert_eq!(handle.handle, 77);
        assert!(state.release_handles.is_empty());
        assert_eq!(state.destroy_count, 0);
    }
    assert_eq!(state.release_handles, vec![77]);
    assert_eq!(state.destroy_count, 1);
}

#[test]
fn c_abi_prediction_cache_store_releases_error_buffers() {
    let mut state = PredictionCacheStub::default();
    let table = DagMlPredictionCacheVTable {
        abi_version: 1,
        user_data: (&mut state as *mut PredictionCacheStub).cast::<c_void>(),
        load_blocks: Some(prediction_cache_load_blocks_error_stub),
        materialize: Some(prediction_cache_materialize_stub),
        release_bytes: Some(prediction_cache_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let store = CAbiRuntimePredictionCacheStore::new(table).unwrap();
    let error = store.load_blocks("requirement:error").unwrap_err();
    assert!(format!("{error}").contains("prediction cache load_blocks rejected request"));
    assert_eq!(
        String::from_utf8(state.load_key.clone()).unwrap(),
        "requirement:error"
    );
    assert_eq!(state.release_count, 1);
}

#[test]
fn c_abi_prediction_cache_store_rejects_unknown_status_codes() {
    let mut state = PredictionCacheStub::default();
    let table = DagMlPredictionCacheVTable {
        abi_version: 1,
        user_data: (&mut state as *mut PredictionCacheStub).cast::<c_void>(),
        load_blocks: Some(prediction_cache_load_blocks_unknown_status_stub),
        materialize: Some(prediction_cache_materialize_stub),
        release_bytes: Some(prediction_cache_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let store = CAbiRuntimePredictionCacheStore::new(table).unwrap();
    let error = store.load_blocks("requirement:unknown").unwrap_err();
    assert!(format!("{error}").contains("unknown status code 999"));
    assert_eq!(
        String::from_utf8(state.load_key.clone()).unwrap(),
        "requirement:unknown"
    );
    assert_eq!(state.release_count, 0);
}

#[test]
fn validates_graph_json_over_abi() {
    let graph = include_bytes!("../../../examples/minimal_graph.json");
    let mut error = DagMlString::default();

    let status = unsafe { dagml_graph_validate_json(graph.as_ptr(), graph.len(), &mut error) };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
}

#[test]
fn c_abi_rejects_d9_invalid_unit_join_plan() {
    let graph =
        include_bytes!("../../../examples/fixtures/runtime/d9_invalid_unit_join_graph.json");
    let mut error = DagMlString::default();

    let status = unsafe { dagml_graph_validate_json(graph.as_ptr(), graph.len(), &mut error) };

    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    let message = error_message(&error);
    assert!(
        message.contains("incompatible unit levels"),
        "unexpected D9 C ABI invalid unit join error: {message}"
    );
    unsafe {
        dagml_string_free(error);
    }
}

#[test]
fn last_error_accessors_expose_structured_taxonomy() {
    let invalid = br#"{"id":"","interface":{},"nodes":[],"edges":[]}"#;
    let mut error = DagMlString::default();
    let status = unsafe { dagml_graph_validate_json(invalid.as_ptr(), invalid.len(), &mut error) };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);

    // validation (0) << 16 | graph_validation (2) == 0x0000_0002 (code ids are 1-based).
    assert_eq!(dagml_last_error_code(), 0x0000_0002);

    let mut last = DagMlString::default();
    let last_status = unsafe { dagml_last_error_json(&mut last) };
    assert_eq!(last_status, DagMlStatusCode::OK);
    assert!(!last.ptr.is_null());
    let json = error_message(&last);
    let descriptor: serde_json::Value =
        serde_json::from_str(&json).expect("last error descriptor json");
    assert_eq!(descriptor["category"], "validation");
    assert_eq!(descriptor["code"], "graph_validation");
    // The thread-local payload matches the failing call's out-parameter.
    assert_eq!(json, error_message(&error));

    unsafe {
        dagml_string_free(error);
        dagml_string_free(last);
    }
}

#[test]
fn pipeline_dsl_parse_error_preserves_real_taxonomy() {
    // An invalid DSL surfaces a real `DagMlError` descriptor, not the generic
    // c_abi_argument boundary code.
    let invalid = br#"{ not valid dsl"#;
    let mut error = DagMlString::default();
    let status =
        unsafe { dagml_pipeline_dsl_validate_json(invalid.as_ptr(), invalid.len(), &mut error) };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    let code = dagml_last_error_code();
    assert_ne!(code, 0, "a failing call must record a non-zero code");
    assert_ne!(
        code, C_ABI_ARGUMENT_ERROR_CODE,
        "a real DagMlError must not be downgraded to c_abi_argument"
    );
    let mut last = DagMlString::default();
    let _ = unsafe { dagml_last_error_json(&mut last) };
    let descriptor: serde_json::Value =
        serde_json::from_str(&error_message(&last)).expect("descriptor json");
    assert_ne!(descriptor["code"], "c_abi_argument");
    unsafe {
        dagml_string_free(error);
        dagml_string_free(last);
    }
}

#[test]
fn init_tracing_refuses_second_install() {
    // The first call may succeed or find a subscriber already installed by
    // another test; either way a subscriber is installed afterwards, so the
    // next call must refuse rather than panic.
    let _ = dagml_init_tracing(0);
    assert_eq!(dagml_init_tracing(1), DagMlStatusCode::VALIDATION_ERROR);
    // The refusal is a failing call, so it must update the thread-local.
    assert_eq!(dagml_last_error_code(), C_ABI_ARGUMENT_ERROR_CODE);
}

#[test]
fn last_error_records_boundary_argument_errors() {
    // A null-pointer (INVALID_ARGUMENT) failure must still update the
    // thread-local so it is never stale relative to the returned error.
    let mut error = DagMlString::default();
    let status = unsafe { dagml_graph_validate_json(std::ptr::null(), 0, &mut error) };
    assert_eq!(status, DagMlStatusCode::INVALID_ARGUMENT);
    assert_eq!(dagml_last_error_code(), C_ABI_ARGUMENT_ERROR_CODE);

    let mut last = DagMlString::default();
    let last_status = unsafe { dagml_last_error_json(&mut last) };
    assert_eq!(last_status, DagMlStatusCode::OK);
    let descriptor: serde_json::Value =
        serde_json::from_str(&error_message(&last)).expect("boundary descriptor json");
    assert_eq!(descriptor["category"], "validation");
    assert_eq!(descriptor["code"], "c_abi_argument");

    unsafe {
        dagml_string_free(error);
        dagml_string_free(last);
    }
}

#[test]
fn exposes_graph_spec_contract_over_abi() {
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_graph_spec_contract_json(&mut out, &mut error) };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let contract: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(contract["schema_id"], dag_ml_core::GRAPH_SPEC_SCHEMA_ID);
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn validates_campaign_contract_over_abi() {
    let campaign = include_bytes!("../../../examples/campaign_oof_generation.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_campaign_spec_contract_json(&mut out, &mut error) };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let contract: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(contract["schema_id"], dag_ml_core::CAMPAIGN_SPEC_SCHEMA_ID);
    unsafe { dagml_owned_bytes_free(out) };

    let status =
        unsafe { dagml_campaign_validate_json(campaign.as_ptr(), campaign.len(), &mut error) };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
}

#[test]
fn exposes_execution_plan_contract_over_abi() {
    let plan = include_bytes!(
        "../../../examples/fixtures/runtime/execution_plan_branch_merge_executable.json"
    );
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_execution_plan_contract_json(&mut out, &mut error) };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let contract: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(contract["schema_id"], dag_ml_core::EXECUTION_PLAN_SCHEMA_ID);
    unsafe { dagml_owned_bytes_free(out) };

    let status =
        unsafe { dagml_execution_plan_validate_json(plan.as_ptr(), plan.len(), &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
}

#[test]
fn validates_model_input_and_data_plan_contracts_over_abi() {
    let model_input =
        include_bytes!("../../../examples/fixtures/data/model_input_spec_tabular_regressor.json");
    let data_plan = include_bytes!("../../../examples/fixtures/data/data_plan_tabular_fusion.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_model_input_spec_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(
        contract["schema_id"],
        dag_ml_core::MODEL_INPUT_SPEC_SCHEMA_ID
    );
    unsafe { dagml_owned_bytes_free(out) };

    let status = unsafe {
        dagml_model_input_spec_validate_json(model_input.as_ptr(), model_input.len(), &mut error)
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));

    let mut out = DagMlOwnedBytes::default();
    let status = unsafe { dagml_data_plan_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(contract["schema_id"], dag_ml_core::DATA_PLAN_SCHEMA_ID);
    unsafe { dagml_owned_bytes_free(out) };

    let status =
        unsafe { dagml_data_plan_validate_json(data_plan.as_ptr(), data_plan.len(), &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
}

#[test]
fn validates_controller_manifests_over_abi() {
    let manifests = include_bytes!("../../../examples/controller_manifests.json");
    let manifest = include_bytes!(
        "../../../examples/fixtures/runtime/controller_manifest_data_aware_model.json"
    );
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_controller_manifest_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(
        contract["schema_id"],
        dag_ml_core::CONTROLLER_MANIFEST_SCHEMA_ID
    );
    unsafe { dagml_owned_bytes_free(out) };

    let status = unsafe {
        dagml_controller_manifest_validate_json(manifest.as_ptr(), manifest.len(), &mut error)
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());

    let status = unsafe {
        dagml_controller_manifest_list_validate_json(
            manifests.as_ptr(),
            manifests.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());

    let selector_manifest = br#"{
  "controller_id": "controller:transform.snv",
  "controller_version": "0.1.0",
  "operator_kind": "transform",
  "priority": 0,
  "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
  "operator_selectors": [{
    "aliases": ["SNV"],
    "class_prefixes": ["nirs4all.operators.transforms."]
  }],
  "fit_scope": "fold_train",
  "rng_policy": "uses_core_seed",
  "artifact_policy": "serializable"
}"#;
    let status = unsafe {
        dagml_controller_manifest_validate_json(
            selector_manifest.as_ptr(),
            selector_manifest.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());

    let invalid_selector = br#"{
  "controller_id": "controller:bad.selector",
  "controller_version": "0.1.0",
  "operator_kind": "transform",
  "supported_phases": ["FIT_CV"],
  "operator_selectors": [{}],
  "fit_scope": "fold_train",
  "rng_policy": "uses_core_seed",
  "artifact_policy": "serializable"
}"#;
    let status = unsafe {
        dagml_controller_manifest_validate_json(
            invalid_selector.as_ptr(),
            invalid_selector.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(error_message(&error).contains("empty operator selector"));
    unsafe { dagml_string_free(error) };

    let invalid = br#"{
  "controller_id": "controller:bad",
  "controller_version": "0.1.0",
  "operator_kind": "model",
  "supported_phases": ["FIT_CV"],
  "data_requirements": {
    "schema_version": 1,
    "ports": [{
      "name": "x",
      "accepted_representations": [],
      "accepted_types": ["f64"]
    }]
  },
  "fit_scope": "fold_train",
  "rng_policy": "uses_core_seed",
  "artifact_policy": "serializable"
}"#;
    let status = unsafe {
        dagml_controller_manifest_validate_json(invalid.as_ptr(), invalid.len(), &mut error)
    };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(error_message(&error).contains("data_requirements"));
    unsafe { dagml_string_free(error) };
}

#[test]
fn exposes_data_output_provenance_contract_over_abi() {
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_data_output_provenance_contract_json(&mut out, &mut error) };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let contract: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(contract["extra_key"], "dag_ml_output");
    assert_eq!(
        contract["schema_id"],
        dag_ml_core::DATA_OUTPUT_PROVENANCE_SCHEMA_ID
    );
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn validates_data_output_provenance_over_abi() {
    let provenance = include_bytes!(
        "../../../examples/fixtures/runtime/data_output_provenance_augmented_view.json"
    );
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_data_output_provenance_validate_json(
            provenance.as_ptr(),
            provenance.len(),
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());

    let invalid = br#"{
  "schema_version": 2,
  "producer_node": "branch:b1.augment:noise",
  "producer_port": "x_out",
  "producer_phase": "FIT_CV"
}"#;
    let status = unsafe {
        dagml_data_output_provenance_validate_json(invalid.as_ptr(), invalid.len(), &mut error)
    };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(error_message(&error).contains("unsupported schema_version"));
    unsafe { dagml_string_free(error) };
}

#[test]
fn validates_node_result_against_task_over_abi() {
    let (_, task, result) = controller_task_result_fixture();
    let task_json = serde_json::to_vec(&task).unwrap();
    let result_json = serde_json::to_vec(&result).unwrap();
    let task_fixture =
        include_bytes!("../../../examples/fixtures/runtime/node_task_transform_scale.json");
    let result_fixture =
        include_bytes!("../../../examples/fixtures/runtime/node_result_transform_scale.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_node_task_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(contract["schema_id"], dag_ml_core::NODE_TASK_SCHEMA_ID);
    unsafe { dagml_owned_bytes_free(out) };

    let mut out = DagMlOwnedBytes::default();
    let status = unsafe { dagml_node_result_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(contract["schema_id"], dag_ml_core::NODE_RESULT_SCHEMA_ID);
    unsafe { dagml_owned_bytes_free(out) };

    let status = unsafe {
        dagml_node_result_validate_for_task_json(
            task_fixture.as_ptr(),
            task_fixture.len(),
            result_fixture.as_ptr(),
            result_fixture.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));

    let status = unsafe {
        dagml_node_result_validate_for_task_json(
            task_json.as_ptr(),
            task_json.len(),
            result_json.as_ptr(),
            result_json.len(),
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());

    let mut wrong_result = result;
    wrong_result.node_id = NodeId::new("transform:other").unwrap();
    let wrong_result_json = serde_json::to_vec(&wrong_result).unwrap();
    let status = unsafe {
        dagml_node_result_validate_for_task_json(
            task_json.as_ptr(),
            task_json.len(),
            wrong_result_json.as_ptr(),
            wrong_result_json.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(error_message(&error).contains("returned result"));
    unsafe { dagml_string_free(error) };
}

#[test]
fn exposes_process_adapter_contracts_over_abi() {
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_process_adapter_description_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(contract["schema_id"], PROCESS_ADAPTER_DESCRIPTION_SCHEMA_ID);
    unsafe { dagml_owned_bytes_free(out) };

    let mut out = DagMlOwnedBytes::default();
    let status = unsafe { dagml_process_adapter_frame_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(contract["schema_id"], PROCESS_ADAPTER_FRAME_SCHEMA_ID);
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn exposes_aggregation_controller_contracts_over_abi() {
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_aggregation_controller_task_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(
        contract["schema_id"],
        dag_ml_core::AGGREGATION_CONTROLLER_TASK_SCHEMA_ID
    );
    unsafe { dagml_owned_bytes_free(out) };

    let mut out = DagMlOwnedBytes::default();
    let status = unsafe { dagml_aggregation_controller_result_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(
        contract["schema_id"],
        dag_ml_core::AGGREGATION_CONTROLLER_RESULT_SCHEMA_ID
    );
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn validates_aggregation_controller_result_over_abi() {
    let task = br#"{
  "schema_version": 1,
  "task_id": "agg-task:obs.sample.fold0",
  "controller_id": "controller:agg.trimmed",
  "policy": {
    "aggregation_level": "sample",
    "method": "custom_controller",
    "weights": "none",
    "custom_controller": {
      "controller_id": "controller:agg.trimmed",
      "params": { "trim_fraction": 0.1 }
    },
    "emit_parallel_metrics": true,
    "selection_metric_level": "sample",
    "store_raw_predictions": true,
    "store_aggregated_predictions": true
  },
  "input": {
    "input_kind": "observation_to_sample",
    "block": {
      "prediction_id": "prediction:model.fold0",
      "producer_node": "model:pls",
      "partition": "validation",
      "fold_id": "fold:0",
      "observation_ids": ["obs:1", "obs:2"],
      "values": [[1.0], [3.0]],
      "target_names": ["y"]
    },
    "relations": {
      "records": [
        {
          "observation_id": "obs:1",
          "sample_id": "sample:1",
          "target_id": "target:1",
          "group_id": null,
          "origin_sample_id": null,
          "source_id": null,
          "is_augmented": false
        },
        {
          "observation_id": "obs:2",
          "sample_id": "sample:1",
          "target_id": "target:1",
          "group_id": null,
          "origin_sample_id": null,
          "source_id": null,
          "is_augmented": false
        }
      ]
    },
    "requested_sample_order": ["sample:1"]
  }
}"#;
    let result = br#"{
  "schema_version": 1,
  "task_id": "agg-task:obs.sample.fold0",
  "output": {
    "output_kind": "sample",
    "block": {
      "prediction_id": "prediction:model.fold0:custom_sample_agg",
      "producer_node": "model:pls",
      "partition": "validation",
      "fold_id": "fold:0",
      "sample_ids": ["sample:1"],
      "values": [[2.0]],
      "target_names": ["y"]
    }
  }
}"#;
    let wrong_result = br#"{
  "schema_version": 1,
  "task_id": "agg-task:obs.sample.fold0",
  "output": {
    "output_kind": "sample",
    "block": {
      "prediction_id": "prediction:model.fold0:custom_sample_agg",
      "producer_node": "model:pls",
      "partition": "validation",
      "fold_id": "fold:0",
      "sample_ids": ["sample:2"],
      "values": [[2.0]],
      "target_names": ["y"]
    }
  }
}"#;
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_aggregation_controller_task_validate_json(task.as_ptr(), task.len(), &mut error)
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());

    let status = unsafe {
        dagml_aggregation_controller_result_validate_for_task_json(
            task.as_ptr(),
            task.len(),
            result.as_ptr(),
            result.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());

    let status = unsafe {
        dagml_aggregation_controller_result_validate_for_task_json(
            task.as_ptr(),
            task.len(),
            wrong_result.as_ptr(),
            wrong_result.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(error_message(&error).contains("requested sample order"));
    unsafe { dagml_string_free(error) };
}

#[test]
fn compiles_pipeline_dsl_over_abi() {
    let dsl = include_bytes!("../../../examples/pipeline_dsl_branch_merge.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status =
        unsafe { dagml_pipeline_dsl_compile_json(dsl.as_ptr(), dsl.len(), &mut out, &mut error) };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let graph: GraphSpec = serde_json::from_slice(json).unwrap();
    assert_eq!(graph.id, "dsl-branch-merge-oof-smoke");
    assert_eq!(graph.nodes.len(), 4);
    assert!(graph.edges.iter().any(|edge| edge.contract.requires_oof
        && edge.target.node_id.as_str() == "merge:stack.pred_plus_original.meta:ridge"
        && edge.target.port_name == "b0_oof"));
    graph.validate().unwrap();
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn exposes_pipeline_dsl_contract_over_abi() {
    let dsl = include_bytes!("../../../examples/pipeline_dsl_nirs4all_compat.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_pipeline_dsl_contract_json(&mut out, &mut error) };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let contract: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(contract["schema_id"], dag_ml_core::PIPELINE_DSL_SCHEMA_ID);
    assert!(contract["accepted_profiles"]
        .as_array()
        .unwrap()
        .iter()
        .any(|profile| profile == "nirs4all_compat_json"));
    unsafe { dagml_owned_bytes_free(out) };

    let status = unsafe { dagml_pipeline_dsl_validate_json(dsl.as_ptr(), dsl.len(), &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
}

#[test]
fn compiles_nirs4all_compat_pipeline_dsl_over_abi() {
    let dsl = include_bytes!("../../../examples/pipeline_dsl_nirs4all_compat.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_pipeline_dsl_compile_artifact_json(dsl.as_ptr(), dsl.len(), &mut out, &mut error)
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let artifact: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(artifact["graph"]["id"], "dsl-nirs4all-compat-smoke");
    assert_eq!(
        artifact["campaign_template"]["split_invocation"]["params"]["kind"],
        "compat_split_chain"
    );
    assert_eq!(
        artifact["campaign_template"]["split_invocation"]["params"]["compat_split_chain"][0]
            ["params"]["type"],
        "GroupKFold"
    );
    assert_eq!(
        artifact["campaign_template"]["split_invocation"]["params"]["compat_split_chain"][1]
            ["params"]["class"],
        "sklearn.model_selection.KFold"
    );
    assert!(artifact["graph"]["edges"]
        .as_array()
        .unwrap()
        .iter()
        .any(|edge| edge["target"]["node_id"] == "model:compat.meta"
            && edge["contract"]["requires_oof"] == true));
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn compiles_pipeline_dsl_generation_artifact_over_abi() {
    let dsl = include_bytes!("../../../examples/pipeline_dsl_generation.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_pipeline_dsl_compile_artifact_json(dsl.as_ptr(), dsl.len(), &mut out, &mut error)
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let artifact: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(artifact["graph"]["id"], "dsl-generation-smoke");
    assert_eq!(artifact["generation"]["strategy"], "cartesian");
    assert_eq!(
        artifact["generation"]["dimensions"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        artifact["generation"]["dimensions"][1]["choices"][1]["param_overrides"][0]["params"]
            ["alpha"],
        1.0
    );
    assert_eq!(
        artifact["graph"]["search_space_fingerprint"],
        artifact["generation_fingerprint"]
    );
    assert_eq!(
        artifact["campaign_template"]["generation"],
        artifact["generation"]
    );
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn compiles_pipeline_dsl_coordinated_generation_artifact_over_abi() {
    let dsl = include_bytes!("../../../examples/pipeline_dsl_coordinated_generation.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_pipeline_dsl_compile_artifact_json(dsl.as_ptr(), dsl.len(), &mut out, &mut error)
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let artifact: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(
        artifact["generation"]["dimensions"][0]["name"],
        "stack_profile"
    );
    assert_eq!(
        artifact["generation"]["dimensions"][0]["choices"][1]["param_overrides"][2]["node_id"],
        "merge:stack.pred_plus_original.meta:ridge"
    );
    assert_eq!(
        artifact["graph"]["search_space_fingerprint"],
        artifact["generation_fingerprint"]
    );
    assert_eq!(
        artifact["campaign_template"]["split_invocation"]["id"],
        "split:group-kfold"
    );
    assert_eq!(
        artifact["campaign_template"]["generation"],
        artifact["generation"]
    );
    assert_eq!(
        artifact["data_bindings"]["merge:stack.pred_plus_original.meta:ridge"][0]["input_name"],
        "x_original"
    );
    assert_eq!(
        artifact["campaign_template"]["data_bindings"],
        artifact["data_bindings"]
    );
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn builds_pipeline_dsl_execution_plan_over_abi() {
    let dsl = include_bytes!("../../../examples/pipeline_dsl_coordinated_generation.json");
    let manifests = include_bytes!("../../../examples/controller_manifests.json");
    let plan_id = b"plan:cabi.dsl.coordinated";
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_pipeline_dsl_execution_plan_build_json(
            dsl.as_ptr(),
            dsl.len(),
            manifests.as_ptr(),
            manifests.len(),
            DagMlBytesView {
                ptr: plan_id.as_ptr(),
                len: plan_id.len(),
            },
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let plan: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(plan["id"], "plan:cabi.dsl.coordinated");
    assert_eq!(plan["variants"].as_array().unwrap().len(), 2);
    assert_eq!(
        plan["campaign"]["data_bindings"]["merge:stack.pred_plus_original.meta:ridge"][0]
            ["input_name"],
        "x_original"
    );
    assert!(plan["graph_plan"]["graph"]["search_space_fingerprint"]
        .as_str()
        .is_some());
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn compiles_pipeline_dsl_shape_plan_artifact_over_abi() {
    let dsl = include_bytes!("../../../examples/pipeline_dsl_shape_plan.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_pipeline_dsl_compile_artifact_json(dsl.as_ptr(), dsl.len(), &mut out, &mut error)
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let artifact: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(artifact["graph"]["id"], "dsl-shape-plan-smoke");
    assert_eq!(
        artifact["shape_plans"]["augment:synthetic"]["augmentation_policy"]["sample_scope"],
        "train_only"
    );
    assert_eq!(
        artifact["shape_plans"]["transform:select"]["selection_policy"]["scope"],
        "supervised_fold_train"
    );
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn returns_graph_parallel_levels_over_abi() {
    let graph = include_bytes!("../../../examples/minimal_graph.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_graph_parallel_levels_json(graph.as_ptr(), graph.len(), &mut out, &mut error)
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let levels: Vec<Vec<NodeId>> = serde_json::from_slice(json).unwrap();
    assert_eq!(
        levels,
        vec![
            vec![NodeId::new("transform:snv").unwrap()],
            vec![NodeId::new("model:base").unwrap()]
        ]
    );
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn returns_execution_schedule_over_abi() {
    let plan = fixture_plan_json();
    let phase = b"FIT_CV";
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_execution_plan_schedule_json(
            plan.as_ptr(),
            plan.len(),
            bytes_view(phase),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let schedule: dag_ml_core::PhaseExecutionSchedule = serde_json::from_slice(json).unwrap();
    assert_eq!(schedule.phase, Phase::FitCv);
    assert_eq!(schedule.scopes.len(), 4);
    assert_eq!(
        schedule.scopes[0].node_levels,
        vec![
            vec![NodeId::new("transform:snv").unwrap()],
            vec![NodeId::new("model:base").unwrap()]
        ]
    );
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn host_hpo_parallel_c_abi_uses_isolated_candidate_callbacks_and_ordered_tells() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    #[derive(Default)]
    struct Stats {
        active: AtomicUsize,
        maximum: AtomicUsize,
        destroyed: AtomicUsize,
        events: Mutex<Vec<String>>,
    }
    struct Host(Arc<Stats>);
    struct Candidate {
        stub: ControllerStub,
        stats: Arc<Stats>,
    }
    unsafe extern "C" fn ask(
        host: *mut c_void,
        index: u32,
        _phase: i32,
        out: *mut DagMlOwnedBytes,
    ) -> DagMlStatusCode {
        let host = &*(host.cast::<Host>());
        host.0.events.lock().unwrap().push(format!("ask:{index}"));
        let mut bytes =
            serde_json::to_vec(&serde_json::json!({"n_components": (index + 1) as f64})).unwrap();
        *out = DagMlOwnedBytes {
            ptr: bytes.as_mut_ptr(),
            len: bytes.len(),
            capacity: bytes.capacity(),
        };
        std::mem::forget(bytes);
        DagMlStatusCode::OK
    }
    unsafe extern "C" fn tell(host: *mut c_void, index: u32, _score: f64) -> DagMlStatusCode {
        let host = &*(host.cast::<Host>());
        host.0.events.lock().unwrap().push(format!("tell:{index}"));
        DagMlStatusCode::OK
    }
    unsafe extern "C" fn fail(
        host: *mut c_void,
        index: u32,
        _error: DagMlBytesView,
    ) -> DagMlStatusCode {
        let host = &*(host.cast::<Host>());
        host.0.events.lock().unwrap().push(format!("fail:{index}"));
        DagMlStatusCode::OK
    }
    unsafe extern "C" fn create(
        host: *mut c_void,
        _index: u32,
        out: *mut *mut c_void,
    ) -> DagMlStatusCode {
        let host = &*(host.cast::<Host>());
        *out = Box::into_raw(Box::new(Candidate {
            stub: ControllerStub::default(),
            stats: host.0.clone(),
        }))
        .cast();
        DagMlStatusCode::OK
    }
    unsafe extern "C" fn invoke(
        candidate: *mut c_void,
        task: DagMlBytesView,
        out: *mut DagMlOwnedBytes,
    ) -> DagMlStatusCode {
        let candidate = &mut *(candidate.cast::<Candidate>());
        let current = candidate.stats.active.fetch_add(1, Ordering::SeqCst) + 1;
        candidate.stats.maximum.fetch_max(current, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(25));
        let mut encoded = DagMlOwnedBytes::default();
        let status = phase_controller_invoke_stub(
            (&mut candidate.stub as *mut ControllerStub).cast(),
            task,
            &mut encoded,
        );
        candidate.stats.active.fetch_sub(1, Ordering::SeqCst);
        if status != DagMlStatusCode::OK {
            return status;
        }
        let mut result: NodeResult =
            serde_json::from_slice(slice::from_raw_parts(encoded.ptr, encoded.len)).unwrap();
        dagml_owned_bytes_free(encoded);
        if let Some(prediction) = result.predictions.first() {
            result.regression_targets.push(RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                unit_ids: prediction
                    .sample_ids
                    .iter()
                    .cloned()
                    .map(PredictionUnitId::Sample)
                    .collect(),
                values: prediction.sample_ids.iter().map(|_| vec![0.0]).collect(),
                target_names: vec!["y".into()],
            });
        }
        let mut bytes = serde_json::to_vec(&result).unwrap();
        *out = DagMlOwnedBytes {
            ptr: bytes.as_mut_ptr(),
            len: bytes.len(),
            capacity: bytes.capacity(),
        };
        std::mem::forget(bytes);
        DagMlStatusCode::OK
    }
    unsafe extern "C" fn release(_owner: *mut c_void, bytes: DagMlOwnedBytes) {
        dagml_owned_bytes_free(bytes);
    }
    unsafe extern "C" fn destroy(candidate: *mut c_void) {
        let candidate = Box::from_raw(candidate.cast::<Candidate>());
        candidate.stats.destroyed.fetch_add(1, Ordering::SeqCst);
    }
    unsafe extern "C" fn feedback(
        host: *mut c_void,
        event: DagMlBytesView,
        out: *mut DagMlOwnedBytes,
    ) -> DagMlStatusCode {
        let host = &*(host.cast::<Host>());
        let event: serde_json::Value =
            serde_json::from_slice(slice::from_raw_parts(event.ptr, event.len)).unwrap();
        let operation = event["operation"].as_str().unwrap();
        host.0.events.lock().unwrap().push(format!(
            "{operation}:{}",
            event
                .get("trial_index")
                .and_then(serde_json::Value::as_u64)
                .map_or_else(|| "checkpoint".to_string(), |index| index.to_string())
        ));
        let reply = if operation == "report_intermediate" {
            serde_json::json!({"prune": event["trial_index"] == 1 && event["step"] == 0})
        } else {
            serde_json::json!({"ok": true})
        };
        let mut bytes = serde_json::to_vec(&reply).unwrap();
        *out = DagMlOwnedBytes {
            ptr: bytes.as_mut_ptr(),
            len: bytes.len(),
            capacity: bytes.capacity(),
        };
        std::mem::forget(bytes);
        DagMlStatusCode::OK
    }

    let graph: GraphSpec =
        serde_json::from_str(include_str!("../../../examples/minimal_graph.json")).unwrap();
    let mut campaign: CampaignSpec = serde_json::from_str(include_str!(
        "../../../examples/campaign_oof_generation.json"
    ))
    .unwrap();
    campaign.generation = Default::default();
    campaign.data_bindings.clear();
    let manifests = fixture_phase_controller_manifests();
    let registry = controller_registry_from_manifests(manifests.clone()).unwrap();
    let plan = build_execution_plan("plan:cabi.host_hpo", graph, campaign, &registry).unwrap();
    let plan = serde_json::to_vec(&plan).unwrap();
    let manifests = serde_json::to_vec(&manifests).unwrap();
    let envelope = include_bytes!("../../dag-ml-core/tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json");
    let request = serde_json::to_vec(&serde_json::json!({
        "target_node": "model:base", "trial_budget": 2, "metric": "rmse",
        "direction": "minimize", "optimizer_descriptor": {"owner": "c-test"}
    }))
    .unwrap();
    let stats = Arc::new(Stats::default());
    let mut host = Host(stats.clone());
    let callbacks = DagMlHostHpoCallbacks {
        abi_version: DAG_ML_HOST_HPO_CALLBACKS_ABI_VERSION,
        user_data: (&mut host as *mut Host).cast(),
        ask: Some(ask),
        tell: Some(tell),
        fail: Some(fail),
        release_proposal_bytes: Some(release),
        create_candidate: Some(create),
        invoke_candidate: Some(invoke),
        release_candidate_bytes: Some(release),
        destroy_candidate: Some(destroy),
    };
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();
    let status = unsafe {
        dagml_host_hpo_search_json(
            plan.as_ptr(),
            plan.len(),
            manifests.as_ptr(),
            manifests.len(),
            envelope.as_ptr(),
            envelope.len(),
            request.as_ptr(),
            request.len(),
            callbacks,
            2,
            &mut out,
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let result: dag_ml_core::HostHpoSearchResult =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    unsafe { dagml_owned_bytes_free(out) };
    assert_eq!(result.trials.len(), 2);
    assert_eq!(
        stats.events.lock().unwrap().as_slice(),
        ["ask:0", "ask:1", "tell:0", "tell:1"]
    );
    assert!(stats.maximum.load(Ordering::SeqCst) >= 2);
    assert_eq!(stats.destroyed.load(Ordering::SeqCst), 2);
    stats.maximum.store(0, Ordering::SeqCst);
    stats.destroyed.store(0, Ordering::SeqCst);
    stats.events.lock().unwrap().clear();

    let request = serde_json::to_vec(&serde_json::json!({
        "target_node": "model:base", "trial_budget": 2, "metric": "rmse",
        "direction": "minimize", "optimizer_descriptor": {"owner": "c-test"},
        "progressive_pruning": true,
    }))
    .unwrap();
    let feedback_callbacks = DagMlHostHpoFeedbackCallbacks {
        abi_version: DAG_ML_HOST_HPO_FEEDBACK_ABI_VERSION,
        user_data: (&mut host as *mut Host).cast(),
        invoke: Some(feedback),
        release_bytes: Some(release),
    };
    let mut out = DagMlOwnedBytes::default();
    let status = unsafe {
        dagml_host_hpo_search_json_v2(
            plan.as_ptr(),
            plan.len(),
            manifests.as_ptr(),
            manifests.len(),
            envelope.as_ptr(),
            envelope.len(),
            request.as_ptr(),
            request.len(),
            std::ptr::null(),
            0,
            callbacks,
            feedback_callbacks,
            2,
            &mut out,
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let first: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    unsafe { dagml_owned_bytes_free(out) };
    assert_eq!(first["status"], "completed");
    assert_eq!(first["trials"].as_array().unwrap().len(), 1);
    assert_eq!(first["pruned_trials"].as_array().unwrap().len(), 1);
    assert!(stats.maximum.load(Ordering::SeqCst) >= 2);
    assert_eq!(stats.destroyed.load(Ordering::SeqCst), 2);
    let events = stats.events.lock().unwrap().clone();
    assert!(events.iter().any(|event| event == "report_intermediate:1"));
    assert!(events
        .iter()
        .any(|event| event == "prepare_terminal:checkpoint"));
    assert!(events.iter().any(|event| event == "checkpoint:checkpoint"));
    assert!(events.iter().any(|event| event == "pruned:1"));

    let resume = serde_json::to_vec(&first["checkpoint"]).unwrap();
    let interrupted = serde_json::to_vec(&serde_json::json!([{
        "trial_index": 2, "params": {"n_components": 3},
    }]))
    .unwrap();
    let mut recovered_out = DagMlOwnedBytes::default();
    let recovery_status = unsafe {
        dagml_host_hpo_checkpoint_recover_json(
            resume.as_ptr(),
            resume.len(),
            std::ptr::null(),
            0,
            interrupted.as_ptr(),
            interrupted.len(),
            &mut recovered_out,
            &mut error,
        )
    };
    assert_eq!(
        recovery_status,
        DagMlStatusCode::OK,
        "{}",
        error_message(&error)
    );
    let recovered: dag_ml_core::HostHpoCheckpoint = serde_json::from_slice(unsafe {
        slice::from_raw_parts(recovered_out.ptr, recovered_out.len)
    })
    .unwrap();
    unsafe { dagml_owned_bytes_free(recovered_out) };
    recovered.verify_seal().unwrap();
    assert_eq!(recovered.trials.len(), 3);
    assert!(matches!(
        recovered.trials[2],
        dag_ml_core::HostHpoTerminalTrial::Failed { .. }
    ));
    let request = serde_json::to_vec(&serde_json::json!({
        "target_node": "model:base", "trial_budget": 3, "metric": "rmse",
        "direction": "minimize", "optimizer_descriptor": {"owner": "c-test"},
        "progressive_pruning": true,
    }))
    .unwrap();
    let mut out = DagMlOwnedBytes::default();
    let status = unsafe {
        dagml_host_hpo_search_json_v2(
            plan.as_ptr(),
            plan.len(),
            manifests.as_ptr(),
            manifests.len(),
            envelope.as_ptr(),
            envelope.len(),
            request.as_ptr(),
            request.len(),
            resume.as_ptr(),
            resume.len(),
            callbacks,
            feedback_callbacks,
            2,
            &mut out,
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let resumed: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    unsafe { dagml_owned_bytes_free(out) };
    assert_eq!(resumed["status"], "completed");
    assert_eq!(resumed["checkpoint"]["trials"].as_array().unwrap().len(), 3);
    assert_eq!(resumed["trials"].as_array().unwrap().len(), 2);
    assert_eq!(resumed["pruned_trials"].as_array().unwrap().len(), 1);
    assert!(stats.events.lock().unwrap().contains(&"ask:2".to_string()));
    assert_eq!(stats.destroyed.load(Ordering::SeqCst), 3);
}

#[test]
fn executes_execution_plan_phase_over_abi() {
    let plan = fixture_phase_plan_json();
    let manifests = fixture_phase_controller_manifests_json();
    let run_id = b"run:cabi.phase";
    let phase = b"FIT_CV";
    let mut transform_state = ControllerStub::default();
    let mut model_state = ControllerStub::default();
    let bindings = [
        DagMlControllerBinding {
            controller_id: bytes_view(b"controller:transform.mock"),
            vtable: DagMlControllerVTable {
                abi_version: DAG_ML_CONTROLLER_VTABLE_BORROWED_ABI_VERSION,
                user_data: (&mut transform_state as *mut ControllerStub).cast::<c_void>(),
                clone_with: None,
                describe: None,
                fit: None,
                predict: None,
                invoke: Some(phase_controller_invoke_stub),
                release_bytes: Some(controller_release_bytes_stub),
                release: None,
                destroy: None,
            },
        },
        DagMlControllerBinding {
            controller_id: bytes_view(b"controller:model.mock"),
            vtable: DagMlControllerVTable {
                abi_version: DAG_ML_CONTROLLER_VTABLE_BORROWED_ABI_VERSION,
                user_data: (&mut model_state as *mut ControllerStub).cast::<c_void>(),
                clone_with: None,
                describe: None,
                fit: None,
                predict: None,
                invoke: Some(phase_controller_invoke_stub),
                release_bytes: Some(controller_release_bytes_stub),
                release: None,
                destroy: None,
            },
        },
    ];
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_execution_plan_execute_phase_json(
            plan.as_ptr(),
            plan.len(),
            manifests.as_ptr(),
            manifests.len(),
            bytes_view(run_id),
            17,
            bytes_view(phase),
            bindings.as_ptr(),
            bindings.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let results: Vec<NodeResult> = serde_json::from_slice(json).unwrap();
    assert_eq!(results.len(), 8);
    assert_eq!(transform_state.invocation_count, 4);
    assert_eq!(model_state.invocation_count, 4);
    assert!(results.iter().all(|result| result.lineage.seed.is_some()));
    let model_result = results
        .iter()
        .find(|result| result.node_id.as_str() == "model:base")
        .expect("model result");
    assert!(
        !model_result.lineage.loss_attestations.is_empty(),
        "model phase result should carry required loss attestations"
    );
    assert!(
        results
            .iter()
            .all(|result| result.lineage.metrics.is_empty()),
        "phase bridge must keep metrics separate from loss attestations"
    );
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn execution_plan_phase_refuses_untrusted_manifests_before_callbacks() {
    let plan = fixture_phase_plan_json();
    let manifests = b"[]";
    let mut transform_state = ControllerStub::default();
    let binding = DagMlControllerBinding {
        controller_id: bytes_view(b"controller:transform.mock"),
        vtable: DagMlControllerVTable {
            abi_version: DAG_ML_CONTROLLER_VTABLE_BORROWED_ABI_VERSION,
            user_data: (&mut transform_state as *mut ControllerStub).cast::<c_void>(),
            clone_with: None,
            describe: None,
            fit: None,
            predict: None,
            invoke: Some(phase_controller_invoke_stub),
            release_bytes: Some(controller_release_bytes_stub),
            release: None,
            destroy: None,
        },
    };
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_execution_plan_execute_phase_json(
            plan.as_ptr(),
            plan.len(),
            manifests.as_ptr(),
            manifests.len(),
            bytes_view(b"run:cabi.phase"),
            17,
            bytes_view(b"FIT_CV"),
            &binding,
            1,
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(out.ptr.is_null());
    assert!(error_message(&error).contains("absent from the trusted runtime manifests"));
    assert_eq!(transform_state.invocation_count, 0);
    unsafe { dagml_string_free(error) };
}

#[test]
fn execution_plan_phase_refuses_releasing_vtables_before_callbacks() {
    let plan = fixture_phase_plan_json();
    let manifests = fixture_phase_controller_manifests_json();
    let mut transform_state = ControllerStub::default();
    let binding = DagMlControllerBinding {
        controller_id: bytes_view(b"controller:transform.mock"),
        vtable: DagMlControllerVTable {
            abi_version: DAG_ML_CONTROLLER_VTABLE_BORROWED_ABI_VERSION,
            user_data: (&mut transform_state as *mut ControllerStub).cast::<c_void>(),
            clone_with: None,
            describe: None,
            fit: None,
            predict: None,
            invoke: Some(phase_controller_invoke_stub),
            release_bytes: Some(controller_release_bytes_stub),
            release: Some(controller_release_stub),
            destroy: None,
        },
    };
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_execution_plan_execute_phase_json(
            plan.as_ptr(),
            plan.len(),
            manifests.as_ptr(),
            manifests.len(),
            bytes_view(b"run:cabi.phase"),
            17,
            bytes_view(b"FIT_CV"),
            &binding,
            1,
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(out.ptr.is_null());
    assert!(error_message(&error).contains("borrowed controller vtables"));
    assert_eq!(transform_state.invocation_count, 0);
    unsafe { dagml_string_free(error) };
}

#[test]
fn initial_full_refit_package_validates_and_builds_predict_envelope_over_abi() {
    let package =
        include_bytes!("../../dag-ml-core/tests/fixtures/initial_full_refit/package.json");
    let mut error = DagMlString::default();
    let status = unsafe {
        dagml_initial_full_refit_package_validate_json(package.as_ptr(), package.len(), &mut error)
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let parsed = InitialFullRefitPackage::from_json(std::str::from_utf8(package).unwrap()).unwrap();
    let heldout: Relations = serde_json::from_value(serde_json::json!({"records": [{
        "observation_id": "obs.H001", "sample_id": "sample:heldout:1",
        "target_id": "target:heldout:1", "group_id": "group:heldout",
        "origin_sample_id": null, "source_id": "nir", "is_augmented": false
    }]}))
    .unwrap();
    let cohort = dag_ml_core::PredictCohort::from_relations(
        dag_ml_core::PredictCohortRole::ExternalTest,
        heldout.clone(),
        vec!["y".into()],
        "a".repeat(64),
        Some("b".repeat(64)),
    )
    .unwrap();
    let cohort_json = serde_json::to_vec(&dag_ml_core::PredictCohortConstructionRequest {
        role: dag_ml_core::PredictCohortRole::ExternalTest,
        relations: heldout,
        target_names: vec!["y".into()],
        data_content_fingerprint: "a".repeat(64),
        target_content_fingerprint: Some("b".repeat(64)),
    })
    .unwrap();
    let mut out = DagMlOwnedBytes::default();
    let status = unsafe {
        dagml_initial_full_refit_predict_envelope_json(
            package.as_ptr(),
            package.len(),
            cohort_json.as_ptr(),
            cohort_json.len(),
            &mut out,
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let envelope: ExternalDataPlanEnvelope =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(envelope.schema_version, 2);
    assert_eq!(envelope.predict_cohort, Some(cohort));
    assert_eq!(
        envelope.coordinator_relations,
        Some(parsed.training_relations)
    );
    unsafe { dagml_owned_bytes_free(out) };

    let mut forged: serde_json::Value = serde_json::from_slice(package).unwrap();
    forged["outputs"][0]["output_id"] = serde_json::json!("output:forged");
    let forged = serde_json::to_vec(&forged).unwrap();
    let status = unsafe {
        dagml_initial_full_refit_package_validate_json(forged.as_ptr(), forged.len(), &mut error)
    };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(error_message(&error).contains("fingerprint"));
    unsafe { dagml_string_free(error) };
}

#[test]
fn initial_full_refit_procedure_record_validates_over_abi() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../examples/fixtures/training/initial_full_refit_procedure_record.v1.json"
    ))
    .unwrap();
    let section = |value: &serde_json::Value| serde_json::to_vec(value).unwrap();
    let (record, package, reproduction) = (
        section(&fixture["record"]),
        section(&fixture["package"]),
        section(&fixture["reproduction"]),
    );
    let validate = |record: &[u8], package: Option<&[u8]>, reproduction: Option<&[u8]>| {
        let mut error = DagMlString::default();
        let (package_ptr, package_len) =
            package.map_or((std::ptr::null(), 0), |bytes| (bytes.as_ptr(), bytes.len()));
        let (reproduction_ptr, reproduction_len) =
            reproduction.map_or((std::ptr::null(), 0), |bytes| (bytes.as_ptr(), bytes.len()));
        let status = unsafe {
            dagml_initial_full_refit_procedure_record_validate_json(
                record.as_ptr(),
                record.len(),
                package_ptr,
                package_len,
                reproduction_ptr,
                reproduction_len,
                &mut error,
            )
        };
        let message = error_message(&error);
        unsafe { dagml_string_free(error) };
        (status, message)
    };
    assert_eq!(validate(&record, None, None).0, DagMlStatusCode::OK);
    let (status, message) = validate(&record, Some(&package), Some(&reproduction));
    assert_eq!(status, DagMlStatusCode::OK, "{message}");

    // TCV1-re-fingerprinted forgeries are self-consistent; the package and
    // the re-fit refuse them. TCV1-invisible changes fail the result digest.
    let counterexamples = fixture["counterexamples"].as_object().unwrap();
    for (name, forged) in counterexamples {
        let forged = section(forged);
        let fully = name.ends_with("fully_refingerprinted");
        let (status, message) = validate(&forged, None, None);
        if fully {
            assert_eq!(status, DagMlStatusCode::OK, "{name}: {message}");
        } else {
            assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR, "{name}");
            assert!(
                message.contains("differs from its result_fingerprint"),
                "{name}: {message}"
            );
        }
        let (status, message) = validate(&forged, Some(&package), None);
        assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR, "{name}");
        assert!(message.contains("differs from its"), "{name}: {message}");
        let (status, message) = validate(&forged, None, Some(&reproduction));
        assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR, "{name}");
        assert!(
            message.contains("re-fit differs at") || message.contains("differs from its"),
            "{name}: {message}"
        );
    }

    // A model-free chart capture: raw named input, no fitted state, target-free
    // input identities. It validates on its own terms and never against the
    // model package.
    let chart = &fixture["procedure_only"];
    let chart_package = &chart["package"];
    assert!(chart_package["outputs"].as_array().unwrap().is_empty());
    assert!(chart_package["artifacts"].as_array().unwrap().is_empty());
    assert!(chart_package["data_identities"]
        .as_array()
        .unwrap()
        .is_empty());
    assert!(chart_package["input_data_identities"][0]["target_content_fingerprint"].is_null());
    let (chart_record, chart_package, chart_reproduction) = (
        section(&chart["record"]),
        section(chart_package),
        section(&chart["reproduction"]),
    );
    let (status, message) = validate(
        &chart_record,
        Some(&chart_package),
        Some(&chart_reproduction),
    );
    assert_eq!(status, DagMlStatusCode::OK, "{message}");
    let chart_forged = section(&chart["forged_value_fully_refingerprinted"]);
    assert_eq!(validate(&chart_forged, None, None).0, DagMlStatusCode::OK);
    let (status, message) = validate(&chart_forged, Some(&chart_package), None);
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(message.contains("differs from its package"), "{message}");
    let (status, message) = validate(&chart_forged, None, Some(&chart_reproduction));
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(message.contains("re-fit differs at"), "{message}");
    let (status, message) = validate(&chart_record, Some(&package), None);
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(message.contains("differs from its package"), "{message}");

    // A NULL optional input must have a zero length.
    let mut error = DagMlString::default();
    let status = unsafe {
        dagml_initial_full_refit_procedure_record_validate_json(
            record.as_ptr(),
            record.len(),
            std::ptr::null(),
            3,
            std::ptr::null(),
            0,
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::INVALID_ARGUMENT);
    assert!(error_message(&error).contains("non-zero length"));
    unsafe { dagml_string_free(error) };
    // A zero-length view is omitted irrespective of its pointer.
    let mut error = DagMlString::default();
    let status = unsafe {
        dagml_initial_full_refit_procedure_record_validate_json(
            record.as_ptr(),
            record.len(),
            package.as_ptr(),
            0,
            reproduction.as_ptr(),
            0,
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    unsafe { dagml_string_free(error) };
}

#[test]
fn selects_portable_output_by_explicit_id_over_abi() {
    let package =
        include_bytes!("../../../examples/fixtures/training/portable_predictor_package.v1.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();
    let status = unsafe {
        dagml_select_portable_output_json(
            package.as_ptr(),
            package.len(),
            bytes_view(b"output:meta.final"),
            &mut out,
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let selected: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(
        selected["output_binding"]["binding_id"],
        "output:meta.final"
    );
    assert_eq!(selected["package_id"], "predictor:package.fixture");
    unsafe { dagml_owned_bytes_free(out) };

    let mut out = DagMlOwnedBytes::default();
    let status = unsafe {
        dagml_select_portable_output_json(
            package.as_ptr(),
            package.len(),
            bytes_view(b"output:missing"),
            &mut out,
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(out.ptr.is_null());
    assert!(error_message(&error).contains("no output binding"));
    unsafe { dagml_string_free(error) };
}

#[test]
fn selects_stacking_producer_from_validation_scores_over_abi() {
    let request = serde_json::json!({
        "producer_nodes": ["model:a", "model:b"], "select": "best", "metric": "rmse",
        "reports": [
            {"producer_node": "model:a", "partition": "validation", "fold_id": "fold:0",
             "level": "sample", "row_count": 1, "target_width": 1, "metrics": {"rmse": 4.0}},
            {"producer_node": "model:b", "partition": "validation", "fold_id": "fold:0",
             "level": "sample", "row_count": 1, "target_width": 1, "metrics": {"rmse": 2.0}}
        ]
    });
    let bytes = serde_json::to_vec(&request).unwrap();
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();
    let status = unsafe {
        dagml_select_stacking_producers_json(bytes.as_ptr(), bytes.len(), &mut out, &mut error)
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let selected: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(selected, serde_json::json!(["model:b"]));
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn selects_stacking_fold_from_validation_scores_over_abi() {
    let request = br#"{"producer_node":"model:a","fold_ids":["fold:0","fold:1"],"metric":"rmse","reports":[{"producer_node":"model:a","partition":"validation","fold_id":"fold:0","level":"sample","row_count":1,"target_width":1,"metrics":{"rmse":4.0}},{"producer_node":"model:a","partition":"validation","fold_id":"fold:1","level":"sample","row_count":1,"target_width":1,"metrics":{"rmse":2.0}}]}"#;
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();
    let status = unsafe {
        dagml_select_stacking_fold_json(request.as_ptr(), request.len(), &mut out, &mut error)
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let selected: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(selected, serde_json::json!("fold:1"));
    unsafe { dagml_owned_bytes_free(out) };
    let mut weights_out = DagMlOwnedBytes::default();
    let status = unsafe {
        dagml_stacking_fold_weights_json(
            request.as_ptr(),
            request.len(),
            &mut weights_out,
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let weights: Vec<f64> =
        serde_json::from_slice(unsafe { slice::from_raw_parts(weights_out.ptr, weights_out.len) })
            .unwrap();
    assert_eq!(weights.len(), 2);
    assert!(weights[1] > weights[0]);
    unsafe { dagml_owned_bytes_free(weights_out) };
}

#[test]
fn aligns_named_source_rows_over_abi() {
    let request = br#"{"sample_ids":["s1","s2"],"required_source_ids":["source_0","source_1"],"sources":[{"source_id":"source_0","sample_ids":["s2","s1"]},{"source_id":"source_1","sample_ids":["s1","s2"]}]}"#;
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();
    let status = unsafe {
        dagml_align_named_source_rows_json(request.as_ptr(), request.len(), &mut out, &mut error)
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let aligned: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(
        aligned["sources"][0]["row_indices"],
        serde_json::json!([1, 0])
    );
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn selects_grouped_candidates_over_abi() {
    let policy = include_bytes!("../../../examples/fixtures/bundle/selection_policy_rmse.json");
    let decision =
        include_bytes!("../../../examples/fixtures/bundle/selection_decision_branch_b0.json");
    let candidates = include_bytes!("../../../examples/fixtures/bundle/candidate_scores_demo.json");
    let groups = include_bytes!("../../../examples/fixtures/bundle/candidate_groups_demo.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe { dagml_selection_policy_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(
        contract["schema_id"],
        dag_ml_core::SELECTION_POLICY_SCHEMA_ID
    );
    unsafe { dagml_owned_bytes_free(out) };

    let mut out = DagMlOwnedBytes::default();
    let status = unsafe { dagml_selection_decision_contract_json(&mut out, &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let contract: serde_json::Value =
        serde_json::from_slice(unsafe { slice::from_raw_parts(out.ptr, out.len) }).unwrap();
    assert_eq!(contract["schema_version"], 1);
    assert_eq!(
        contract["schema_id"],
        dag_ml_core::SELECTION_DECISION_SCHEMA_ID
    );
    unsafe { dagml_owned_bytes_free(out) };

    let status =
        unsafe { dagml_selection_policy_validate_json(policy.as_ptr(), policy.len(), &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let status = unsafe {
        dagml_selection_decision_validate_json(decision.as_ptr(), decision.len(), &mut error)
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));

    let mut out = DagMlOwnedBytes::default();
    let status = unsafe {
        dagml_select_candidate_groups_json(
            policy.as_ptr(),
            policy.len(),
            candidates.as_ptr(),
            candidates.len(),
            groups.as_ptr(),
            groups.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let decisions: BTreeMap<String, SelectionDecision> = serde_json::from_slice(json).unwrap();
    assert_eq!(
        decisions["merge"].selected_candidate_id,
        "merge:m1.predictions_plus_original"
    );
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn scores_regression_predictions_over_abi() {
    let predictions = br#"{
  "prediction_id": "pred:sample",
  "producer_node": "model:pls",
  "partition": "validation",
  "sample_ids": ["sample:1", "sample:2"],
  "values": [[2.0], [4.0]],
  "target_names": ["y"]
}"#;
    let targets = br#"{
  "level": "sample",
  "unit_ids": [
    {"level": "sample", "id": "sample:2"},
    {"level": "sample", "id": "sample:1"}
  ],
  "values": [[5.0], [1.0]],
  "target_names": ["y"]
}"#;
    let metrics = br#"["rmse", "mae", "r2"]"#;
    let mut report_out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_score_regression_prediction_block_json(
            predictions.as_ptr(),
            predictions.len(),
            targets.as_ptr(),
            targets.len(),
            metrics.as_ptr(),
            metrics.len(),
            &mut report_out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!report_out.ptr.is_null());
    let report_json = unsafe { slice::from_raw_parts(report_out.ptr, report_out.len) };
    let report: RegressionMetricReport = serde_json::from_slice(report_json).unwrap();
    assert_eq!(report.producer_node, NodeId::new("model:pls").unwrap());
    assert_eq!(report.partition, PredictionPartition::Validation);
    assert_eq!(report.metrics["rmse"], 1.0);
    assert_eq!(report.metrics["r2"], 0.75);

    let candidate_id = b"model:pls";
    let mut candidate_out = DagMlOwnedBytes::default();
    let status = unsafe {
        dagml_regression_report_candidate_score_json(
            report_json.as_ptr(),
            report_json.len(),
            bytes_view(candidate_id),
            &mut candidate_out,
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    let candidate_json = unsafe { slice::from_raw_parts(candidate_out.ptr, candidate_out.len) };
    let candidate: CandidateScore = serde_json::from_slice(candidate_json).unwrap();
    assert_eq!(candidate.candidate_id, "model:pls");
    assert_eq!(candidate.metrics["rmse"], 1.0);
    assert_eq!(candidate.metadata["producer_node"], "model:pls");
    unsafe { dagml_owned_bytes_free(candidate_out) };
    unsafe { dagml_owned_bytes_free(report_out) };
}

#[test]
fn exports_prediction_block_f64_tensor_over_abi() {
    let predictions = br#"{
  "prediction_id": "pred:sample",
  "producer_node": "model:base",
  "partition": "validation",
  "fold_id": "fold:0",
  "sample_ids": ["sample:1", "sample:2"],
  "values": [[1.0, 2.5], [3.0, 4.5]],
  "target_names": ["y1", "y2"]
}"#;
    let mut out = DagMlF64Tensor::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_block_f64_tensor_json(
            predictions.as_ptr(),
            predictions.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    assert_eq!(out.rows, 2);
    assert_eq!(out.cols, 2);
    assert_eq!(out.len, 4);
    let values = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    assert_eq!(values, &[1.0, 2.5, 3.0, 4.5]);
    unsafe { dagml_f64_tensor_free(out) };
}

#[test]
fn exports_aggregated_prediction_block_f64_tensor_over_abi() {
    let predictions = br#"{
  "prediction_id": "pred:target",
  "producer_node": "model:base",
  "partition": "validation",
  "fold_id": "fold:0",
  "level": "target",
  "unit_ids": [
    {"level": "target", "id": "target:1"},
    {"level": "target", "id": "target:2"}
  ],
  "values": [[9.0], [11.0]],
  "target_names": ["y"]
}"#;
    let mut out = DagMlF64Tensor::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_aggregated_prediction_block_f64_tensor_json(
            predictions.as_ptr(),
            predictions.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    assert_eq!(out.rows, 2);
    assert_eq!(out.cols, 1);
    assert_eq!(out.len, 2);
    let values = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    assert_eq!(values, &[9.0, 11.0]);
    unsafe { dagml_f64_tensor_free(out) };
}

#[test]
fn exports_prediction_block_f32_tensor_over_abi() {
    let predictions = br#"{
  "prediction_id": "pred:sample",
  "producer_node": "model:base",
  "partition": "validation",
  "fold_id": "fold:0",
  "sample_ids": ["sample:1", "sample:2"],
  "values": [[1.0, 2.5], [3.0, 4.5]],
  "target_names": ["y1", "y2"]
}"#;
    let mut out = DagMlF32Tensor::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_block_f32_tensor_json(
            predictions.as_ptr(),
            predictions.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    assert_eq!(out.rows, 2);
    assert_eq!(out.cols, 2);
    assert_eq!(out.len, 4);
    let values = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    assert_eq!(values, &[1.0_f32, 2.5, 3.0, 4.5]);
    unsafe { dagml_f32_tensor_free(out) };
}

#[test]
fn exports_aggregated_prediction_block_f32_tensor_over_abi() {
    let predictions = br#"{
  "prediction_id": "pred:target",
  "producer_node": "model:base",
  "partition": "validation",
  "fold_id": "fold:0",
  "level": "target",
  "unit_ids": [
    {"level": "target", "id": "target:1"},
    {"level": "target", "id": "target:2"}
  ],
  "values": [[9.0], [11.0]],
  "target_names": ["y"]
}"#;
    let mut out = DagMlF32Tensor::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_aggregated_prediction_block_f32_tensor_json(
            predictions.as_ptr(),
            predictions.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    assert_eq!(out.rows, 2);
    assert_eq!(out.cols, 1);
    assert_eq!(out.len, 2);
    let values = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    assert_eq!(values, &[9.0_f32, 11.0]);
    unsafe { dagml_f32_tensor_free(out) };
}

#[test]
fn rejects_prediction_block_overflowing_f32_over_abi() {
    let predictions = br#"{
  "prediction_id": "pred:sample",
  "producer_node": "model:base",
  "partition": "validation",
  "sample_ids": ["sample:1"],
  "values": [[1.0e40]],
  "target_names": ["y"]
}"#;
    let mut out = DagMlF32Tensor::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_block_f32_tensor_json(
            predictions.as_ptr(),
            predictions.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(out.ptr.is_null());
    let message = error_message(&error);
    assert!(
        message.contains("does not round-trip into a finite f32"),
        "unexpected error: {message}"
    );
    unsafe { dagml_string_free(error) };
}

#[test]
fn rejects_null_f64_tensor_output_pointer_over_abi() {
    let predictions = br#"{
  "prediction_id": "pred:sample",
  "producer_node": "model:base",
  "partition": "validation",
  "sample_ids": ["sample:1"],
  "values": [[1.0]],
  "target_names": ["y"]
}"#;
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_block_f64_tensor_json(
            predictions.as_ptr(),
            predictions.len(),
            std::ptr::null_mut(),
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::INVALID_ARGUMENT);
    assert_eq!(error_message(&error), "output F64 tensor pointer is null");
    unsafe { dagml_string_free(error) };
}

#[test]
fn rejects_null_f32_tensor_output_pointer_over_abi() {
    let predictions = br#"{
  "prediction_id": "pred:sample",
  "producer_node": "model:base",
  "partition": "validation",
  "sample_ids": ["sample:1"],
  "values": [[1.0]],
  "target_names": ["y"]
}"#;
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_block_f32_tensor_json(
            predictions.as_ptr(),
            predictions.len(),
            std::ptr::null_mut(),
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::INVALID_ARGUMENT);
    assert_eq!(error_message(&error), "output F32 tensor pointer is null");
    unsafe { dagml_string_free(error) };
}

#[test]
fn scores_aggregated_regression_predictions_over_abi() {
    let predictions = br#"{
  "prediction_id": "pred:target",
  "producer_node": "model:pls",
  "partition": "validation",
  "level": "target",
  "unit_ids": [
    {"level": "target", "id": "target:a"},
    {"level": "target", "id": "target:b"}
  ],
  "values": [[1.0, 10.0], [3.0, 30.0]],
  "target_names": ["y1", "y2"]
}"#;
    let targets = br#"{
  "level": "target",
  "unit_ids": [
    {"level": "target", "id": "target:b"},
    {"level": "target", "id": "target:a"}
  ],
  "values": [[2.0, 28.0], [2.0, 12.0]],
  "target_names": ["y1", "y2"]
}"#;
    let metrics = br#"["mse", "rmse"]"#;
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_score_regression_aggregated_block_json(
            predictions.as_ptr(),
            predictions.len(),
            targets.as_ptr(),
            targets.len(),
            metrics.as_ptr(),
            metrics.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let report: RegressionMetricReport = serde_json::from_slice(json).unwrap();
    assert_eq!(report.row_count, 2);
    assert_eq!(report.target_width, 2);
    assert_eq!(report.metrics["mse"], 2.5);
    assert_eq!(report.metrics["rmse"], 1.5);
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn validates_bundle_replay_contracts_over_abi() {
    let bundle = include_bytes!("../../../examples/generated/execution_bundle_minimal.json");
    let request = include_bytes!("../../../examples/fixtures/bundle/replay_request_predict.json");
    let envelope = include_str!(
        "../../../examples/fixtures/data/coordinator_data_plan_envelope_sample12.json"
    );
    let envelopes = format!(r#"{{"model:base.x":{envelope}}}"#);
    let mut error = DagMlString::default();

    let status =
        unsafe { dagml_execution_bundle_validate_json(bundle.as_ptr(), bundle.len(), &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());

    let status = unsafe {
        dagml_execution_bundle_validate_replay_envelopes_json(
            bundle.as_ptr(),
            bundle.len(),
            envelopes.as_ptr(),
            envelopes.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());

    let status = unsafe {
        dagml_replay_request_validate_for_bundle_json(
            bundle.as_ptr(),
            bundle.len(),
            request.as_ptr(),
            request.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK);
    assert!(error.ptr.is_null());
}

#[test]
fn validates_prediction_cache_payload_over_abi() {
    let bundle =
        include_bytes!("../../../examples/generated/execution_bundle_branch_merge_cv_refit.json");
    let payload =
        include_bytes!("../../../examples/generated/prediction_cache_branch_merge_cv_refit.json");
    let refit_request =
        include_bytes!("../../../examples/fixtures/bundle/replay_request_branch_merge_refit.json");
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_cache_payload_validate_for_bundle_json(
            bundle.as_ptr(),
            bundle.len(),
            payload.as_ptr(),
            payload.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK);
    assert!(error.ptr.is_null());

    let status = unsafe {
        dagml_replay_request_validate_for_bundle_json(
            bundle.as_ptr(),
            bundle.len(),
            refit_request.as_ptr(),
            refit_request.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(!error.ptr.is_null());
    unsafe { dagml_string_free(error) };
    error = DagMlString::default();

    let status = unsafe {
        dagml_replay_request_validate_for_bundle_with_prediction_cache_payload_json(
            bundle.as_ptr(),
            bundle.len(),
            refit_request.as_ptr(),
            refit_request.len(),
            payload.as_ptr(),
            payload.len(),
            &mut error,
        )
    };
    assert_eq!(status, DagMlStatusCode::OK);
    assert!(error.ptr.is_null());
}

#[test]
fn exports_prediction_cache_payload_f64_tensor_over_abi() {
    let bundle =
        include_bytes!("../../../examples/generated/execution_bundle_branch_merge_cv_refit.json");
    let payload =
        include_bytes!("../../../examples/generated/prediction_cache_branch_merge_cv_refit.json");
    let requirement_key =
        b"branch:b0.model:ridge.oof->merge:stack.pred_plus_original.meta:ridge.b0_oof";
    let mut tensor = DagMlF64Tensor::default();
    let mut metadata_out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_cache_payload_f64_tensor_json(
            bundle.as_ptr(),
            bundle.len(),
            payload.as_ptr(),
            payload.len(),
            bytes_view(requirement_key),
            &mut tensor,
            &mut metadata_out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!tensor.ptr.is_null());
    assert_eq!(tensor.rows, 4);
    assert_eq!(tensor.cols, 1);
    assert_eq!(tensor.len, 4);
    let values = unsafe { slice::from_raw_parts(tensor.ptr, tensor.len) };
    assert_eq!(values, &[9931.0, 9931.0, 9932.0, 9932.0]);

    assert!(!metadata_out.ptr.is_null());
    let metadata_json = unsafe { slice::from_raw_parts(metadata_out.ptr, metadata_out.len) };
    let metadata: serde_json::Value = serde_json::from_slice(metadata_json).unwrap();
    assert_eq!(
        metadata["requirement_key"],
        "branch:b0.model:ridge.oof->merge:stack.pred_plus_original.meta:ridge.b0_oof"
    );
    assert_eq!(metadata["schema_version"], 1);
    assert_eq!(metadata["prediction_level"], "sample");
    assert_eq!(metadata["block_count"], 2);
    assert_eq!(metadata["row_count"], 4);
    assert_eq!(metadata["rows"], 4);
    assert_eq!(metadata["cols"], 1);
    assert_eq!(metadata["target_names"][0], "y");
    assert_eq!(metadata["blocks"][0]["fold_id"], "fold:0");
    assert_eq!(metadata["blocks"][0]["row_offset"], 0);
    assert_eq!(metadata["blocks"][0]["row_count"], 2);
    assert_eq!(metadata["blocks"][0]["sample_ids"][0], "sample:1");
    assert_eq!(metadata["blocks"][1]["fold_id"], "fold:1");
    assert_eq!(metadata["blocks"][1]["row_offset"], 2);
    unsafe { dagml_f64_tensor_free(tensor) };
    unsafe { dagml_owned_bytes_free(metadata_out) };
}

#[test]
fn exports_prediction_cache_payload_f64_columnar_tensor_over_abi() {
    let bundle =
        include_bytes!("../../../examples/generated/execution_bundle_branch_merge_cv_refit.json");
    let payload =
        include_bytes!("../../../examples/generated/prediction_cache_branch_merge_cv_refit.json");
    let requirement_key =
        b"branch:b0.model:ridge.oof->merge:stack.pred_plus_original.meta:ridge.b0_oof";
    let mut tensor = DagMlF64ColumnarTensor::default();
    let mut metadata_out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_cache_payload_f64_columnar_tensor_json(
            bundle.as_ptr(),
            bundle.len(),
            payload.as_ptr(),
            payload.len(),
            bytes_view(requirement_key),
            &mut tensor,
            &mut metadata_out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!tensor.ptr.is_null());
    assert_eq!(tensor.rows, 4);
    assert_eq!(tensor.cols, 1);
    assert_eq!(tensor.len, 4);
    let values = unsafe { slice::from_raw_parts(tensor.ptr, tensor.len) };
    assert_eq!(values, &[9931.0, 9931.0, 9932.0, 9932.0]);

    assert!(!metadata_out.ptr.is_null());
    let metadata_json = unsafe { slice::from_raw_parts(metadata_out.ptr, metadata_out.len) };
    let metadata: serde_json::Value = serde_json::from_slice(metadata_json).unwrap();
    assert_eq!(metadata["schema_version"], 1);
    assert_eq!(metadata["layout"], "column_major_f64");
    assert_eq!(metadata["column_offsets"][0], 0);
    assert_eq!(metadata["prediction_level"], "sample");
    assert_eq!(metadata["blocks"][1]["row_offset"], 2);
    assert_eq!(metadata["blocks"][1]["sample_ids"][1], "sample:4");
    unsafe { dagml_f64_columnar_tensor_free(tensor) };
    unsafe { dagml_owned_bytes_free(metadata_out) };
}

#[test]
fn exports_prediction_cache_payload_f32_tensor_over_abi() {
    let bundle =
        include_bytes!("../../../examples/generated/execution_bundle_branch_merge_cv_refit.json");
    let payload =
        include_bytes!("../../../examples/generated/prediction_cache_branch_merge_cv_refit.json");
    let requirement_key =
        b"branch:b0.model:ridge.oof->merge:stack.pred_plus_original.meta:ridge.b0_oof";
    let mut tensor = DagMlF32Tensor::default();
    let mut metadata_out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_cache_payload_f32_tensor_json(
            bundle.as_ptr(),
            bundle.len(),
            payload.as_ptr(),
            payload.len(),
            bytes_view(requirement_key),
            &mut tensor,
            &mut metadata_out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!tensor.ptr.is_null());
    assert_eq!(tensor.rows, 4);
    assert_eq!(tensor.cols, 1);
    assert_eq!(tensor.len, 4);
    let values = unsafe { slice::from_raw_parts(tensor.ptr, tensor.len) };
    assert_eq!(values, &[9931.0_f32, 9931.0, 9932.0, 9932.0]);
    assert!(!metadata_out.ptr.is_null());

    unsafe { dagml_f32_tensor_free(tensor) };
    unsafe { dagml_owned_bytes_free(metadata_out) };
}

#[test]
fn exports_prediction_cache_payload_f32_columnar_tensor_over_abi() {
    let bundle =
        include_bytes!("../../../examples/generated/execution_bundle_branch_merge_cv_refit.json");
    let payload =
        include_bytes!("../../../examples/generated/prediction_cache_branch_merge_cv_refit.json");
    let requirement_key =
        b"branch:b0.model:ridge.oof->merge:stack.pred_plus_original.meta:ridge.b0_oof";
    let mut tensor = DagMlF32ColumnarTensor::default();
    let mut metadata_out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_cache_payload_f32_columnar_tensor_json(
            bundle.as_ptr(),
            bundle.len(),
            payload.as_ptr(),
            payload.len(),
            bytes_view(requirement_key),
            &mut tensor,
            &mut metadata_out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!tensor.ptr.is_null());
    assert_eq!(tensor.rows, 4);
    assert_eq!(tensor.cols, 1);
    assert_eq!(tensor.len, 4);
    let values = unsafe { slice::from_raw_parts(tensor.ptr, tensor.len) };
    assert_eq!(values, &[9931.0_f32, 9931.0, 9932.0, 9932.0]);

    unsafe { dagml_f32_columnar_tensor_free(tensor) };
    unsafe { dagml_owned_bytes_free(metadata_out) };
}

#[test]
fn prediction_cache_columnar_tensor_exports_multi_target_columns() {
    let requirement = BundlePredictionRequirement {
        producer_node: NodeId::new("model:multi").unwrap(),
        source_port: "pred".to_string(),
        consumer_node: NodeId::new("model:meta").unwrap(),
        target_port: "pred".to_string(),
        partition: PredictionPartition::Validation,
        prediction_level: PredictionLevel::Sample,
        fold_ids: vec![
            FoldId::new("fold:0").unwrap(),
            FoldId::new("fold:1").unwrap(),
        ],
        unit_ids: Vec::new(),
        sample_ids: vec![
            SampleId::new("sample:1").unwrap(),
            SampleId::new("sample:2").unwrap(),
            SampleId::new("sample:3").unwrap(),
            SampleId::new("sample:4").unwrap(),
        ],
        prediction_width: 2,
        target_names: vec!["moisture".to_string(), "protein".to_string()],
    };
    let blocks = vec![
        PredictionBlock {
            prediction_id: Some("prediction:model:multi.fold0".to_string()),
            producer_node: requirement.producer_node.clone(),
            producer_port: Some("pred".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            sample_ids: vec![
                SampleId::new("sample:1").unwrap(),
                SampleId::new("sample:2").unwrap(),
            ],
            values: vec![vec![1.0, 10.0], vec![2.0, 20.0]].into(),
            target_names: requirement.target_names.clone(),
        },
        PredictionBlock {
            prediction_id: Some("prediction:model:multi.fold1".to_string()),
            producer_node: requirement.producer_node.clone(),
            producer_port: Some("pred".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:1").unwrap()),
            sample_ids: vec![
                SampleId::new("sample:3").unwrap(),
                SampleId::new("sample:4").unwrap(),
            ],
            values: vec![vec![3.0, 30.0], vec![4.0, 40.0]].into(),
            target_names: requirement.target_names.clone(),
        },
    ];
    let payload = build_prediction_cache_payload(&requirement, &blocks).unwrap();

    let (values, metadata) = prediction_cache_payload_to_f64_columnar_tensor(&payload).unwrap();

    assert_eq!(values, &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]);
    assert_eq!(metadata.rows, 4);
    assert_eq!(metadata.cols, 2);
    assert_eq!(metadata.layout, "column_major_f64");
    assert_eq!(metadata.column_offsets, vec![0, 4]);
    assert_eq!(metadata.target_names, vec!["moisture", "protein"]);
    assert_eq!(metadata.blocks[0].row_offset, 0);
    assert_eq!(metadata.blocks[0].row_count, 2);
    assert_eq!(metadata.blocks[1].row_offset, 2);
    assert_eq!(metadata.blocks[1].fold_id.as_deref(), Some("fold:1"));
}

#[test]
fn rejects_null_prediction_cache_payload_tensor_metadata_pointer_over_abi() {
    let bundle =
        include_bytes!("../../../examples/generated/execution_bundle_branch_merge_cv_refit.json");
    let payload =
        include_bytes!("../../../examples/generated/prediction_cache_branch_merge_cv_refit.json");
    let requirement_key =
        b"branch:b0.model:ridge.oof->merge:stack.pred_plus_original.meta:ridge.b0_oof";
    let mut tensor = DagMlF64Tensor::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_prediction_cache_payload_f64_tensor_json(
            bundle.as_ptr(),
            bundle.len(),
            payload.as_ptr(),
            payload.len(),
            bytes_view(requirement_key),
            &mut tensor,
            std::ptr::null_mut(),
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::INVALID_ARGUMENT);
    assert_eq!(
        error_message(&error),
        "output metadata JSON pointer is null"
    );
    assert!(tensor.ptr.is_null());
    unsafe { dagml_string_free(error) };
}

#[test]
fn exports_research_provenance_over_abi() {
    let plan = fixture_plan_json();
    let bundle = include_bytes!("../../../examples/generated/execution_bundle_minimal.json");
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_research_provenance_export_json(
            plan.as_ptr(),
            plan.len(),
            bundle.as_ptr(),
            bundle.len(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let export: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(export["schema_version"], 1);
    assert_eq!(
        export["prov_jsonld"]["@context"]["prov"],
        "http://www.w3.org/ns/prov#"
    );
    assert!(export["prov_jsonld"]["wasDerivedFrom"]
        .to_string()
        .contains("dagml:derived:bundle-plan"));
    assert!(export["ro_crate_metadata"]["@graph"]
        .as_array()
        .unwrap()
        .iter()
        .any(|entry| entry["@type"].to_string().contains("ComputationalWorkflow")));
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn exports_openlineage_run_event_over_abi() {
    let plan = fixture_plan_json();
    let bundle = include_bytes!("../../../examples/generated/execution_bundle_minimal.json");
    let namespace = b"dag-ml-capi-test";
    let event_time = b"2026-05-27T00:00:00Z";
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_openlineage_run_event_json(
            plan.as_ptr(),
            plan.len(),
            bundle.as_ptr(),
            bundle.len(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
            bytes_view(namespace),
            bytes_view(event_time),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let event: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(event["eventType"], "COMPLETE");
    assert_eq!(event["job"]["namespace"], "dag-ml-capi-test");
    assert!(event["run"]["facets"]["dagml_reproducibility"]
        .to_string()
        .contains("graph_fingerprint"));
    assert!(event["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .any(|output| output["namespace"] == "dagml:bundle"));
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn executes_mock_replay_over_abi() {
    let plan = fixture_plan_json();
    let bundle = include_bytes!("../../../examples/generated/execution_bundle_minimal.json");
    let request = include_bytes!("../../../examples/fixtures/bundle/replay_request_predict.json");
    let envelope = include_str!(
        "../../../examples/fixtures/data/coordinator_data_plan_envelope_sample12.json"
    );
    let envelopes = format!(r#"{{"model:base.x":{envelope}}}"#);
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_mock_replay_execute_json(
            plan.as_ptr(),
            plan.len(),
            bundle.as_ptr(),
            bundle.len(),
            request.as_ptr(),
            request.len(),
            envelopes.as_ptr(),
            envelopes.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let summary: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(summary["bundle_id"], "bundle:cli.demo");
    assert_eq!(summary["result_count"], 2);
    assert_eq!(summary["prediction_block_count"], 1);
    assert_eq!(summary["data_handle_count"], 1);
    assert_eq!(summary["data_view_count"], 1);
    assert_eq!(summary["artifact_handle_count"], 1);
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn executes_vtable_replay_over_abi() {
    let plan = fixture_plan_json();
    let bundle = include_bytes!("../../../examples/generated/execution_bundle_minimal.json");
    let request = include_bytes!("../../../examples/fixtures/bundle/replay_request_predict.json");
    let envelope = include_str!(
        "../../../examples/fixtures/data/coordinator_data_plan_envelope_sample12.json"
    );
    let envelopes = format!(r#"{{"model:base.x":{envelope}}}"#);
    let mut data_state = DataProviderStub::default();
    let data_provider = DagMlDataVTable {
        abi_version: DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION,
        user_data: (&mut data_state as *mut DataProviderStub).cast::<c_void>(),
        materialize: Some(materialize_stub),
        make_view: Some(make_view_stub),
        view_identity: None,
        target_arrow: None,
        feature_arrow: None,
        release: None,
        destroy: None,
    };
    let mut artifact_state = ArtifactStoreStub {
        handle: DagMlHandleRef {
            handle: 700,
            kind: DAG_ML_HANDLE_KIND_MODEL,
        },
        ..Default::default()
    };
    let artifact_store = DagMlArtifactStoreVTable {
        abi_version: 1,
        user_data: (&mut artifact_state as *mut ArtifactStoreStub).cast::<c_void>(),
        materialize: Some(artifact_store_materialize_stub),
        release: None,
        destroy: None,
    };
    let mut transform_state = ControllerStub::default();
    let mut model_state = ControllerStub::default();
    let transform_controller_id = b"controller:transform.mock";
    let model_controller_id = b"controller:model.mock";
    let bindings = [
        DagMlControllerBinding {
            controller_id: bytes_view(transform_controller_id),
            vtable: DagMlControllerVTable {
                abi_version: 2,
                user_data: (&mut transform_state as *mut ControllerStub).cast::<c_void>(),
                clone_with: None,
                describe: None,
                fit: None,
                predict: None,
                invoke: Some(replay_controller_invoke_stub),
                release_bytes: Some(controller_release_bytes_stub),
                release: None,
                destroy: None,
            },
        },
        DagMlControllerBinding {
            controller_id: bytes_view(model_controller_id),
            vtable: DagMlControllerVTable {
                abi_version: 2,
                user_data: (&mut model_state as *mut ControllerStub).cast::<c_void>(),
                clone_with: None,
                describe: None,
                fit: None,
                predict: None,
                invoke: Some(replay_controller_invoke_stub),
                release_bytes: Some(controller_release_bytes_stub),
                release: None,
                destroy: None,
            },
        },
    ];
    let data_owner = b"controller:data.provider";
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_replay_execute_json(
            plan.as_ptr(),
            plan.len(),
            bundle.as_ptr(),
            bundle.len(),
            request.as_ptr(),
            request.len(),
            envelopes.as_ptr(),
            envelopes.len(),
            bytes_view(data_owner),
            7,
            data_provider,
            artifact_store,
            std::ptr::null(),
            bindings.as_ptr(),
            bindings.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let summary: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(summary["bundle_id"], "bundle:cli.demo");
    assert_eq!(summary["result_count"], 2);
    assert_eq!(summary["prediction_block_count"], 1);
    assert_eq!(summary["controller_count"], 2);
    assert_eq!(summary["prediction_cache_store"], false);
    assert_eq!(data_state.materialize_dataset, 7);
    assert_eq!(artifact_state.handle.handle, 700);
    assert_eq!(transform_state.task_node_ids, vec!["transform:snv"]);
    assert_eq!(model_state.task_node_ids, vec!["model:base"]);
    assert_eq!(transform_state.release_count, 1);
    assert_eq!(model_state.release_count, 1);
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn executes_vtable_refit_replay_with_prediction_cache_over_abi() {
    let plan = fixture_branch_merge_plan_json();
    let bundle =
        include_bytes!("../../../examples/generated/execution_bundle_branch_merge_cv_refit.json");
    let request =
        include_bytes!("../../../examples/fixtures/bundle/replay_request_branch_merge_refit.json");
    let envelope = include_str!(
        "../../../examples/fixtures/data/coordinator_data_plan_envelope_sample12.json"
    );
    let envelopes = format!(
        r#"{{
                "branch:b0.model:ridge.x":{envelope},
                "branch:b1.model:rf.x":{envelope},
                "merge:stack.pred_plus_original.meta:ridge.x_original":{envelope}
            }}"#
    );
    let payloads: BundlePredictionCachePayloadSet = serde_json::from_slice(include_bytes!(
        "../../../examples/generated/prediction_cache_branch_merge_cv_refit.json"
    ))
    .unwrap();
    let mut blocks_by_key = BTreeMap::new();
    for payload in payloads.caches {
        blocks_by_key.insert(
            payload.requirement_key.clone(),
            serde_json::to_vec(&payload.blocks).unwrap(),
        );
    }
    let mut prediction_cache_state = PredictionCacheStub {
        blocks_by_key,
        ..Default::default()
    };
    let prediction_cache = DagMlPredictionCacheVTable {
        abi_version: 1,
        user_data: (&mut prediction_cache_state as *mut PredictionCacheStub).cast::<c_void>(),
        load_blocks: Some(prediction_cache_load_blocks_stub),
        materialize: Some(prediction_cache_materialize_stub),
        release_bytes: Some(prediction_cache_release_bytes_stub),
        release: None,
        destroy: None,
    };
    let mut data_state = DataProviderStub::default();
    let data_provider = DagMlDataVTable {
        abi_version: DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION,
        user_data: (&mut data_state as *mut DataProviderStub).cast::<c_void>(),
        materialize: Some(materialize_stub),
        make_view: Some(make_view_stub),
        view_identity: None,
        target_arrow: None,
        feature_arrow: None,
        release: None,
        destroy: None,
    };
    let mut artifact_state = ArtifactStoreStub {
        handle: DagMlHandleRef {
            handle: 701,
            kind: DAG_ML_HANDLE_KIND_MODEL,
        },
        ..Default::default()
    };
    let artifact_store = DagMlArtifactStoreVTable {
        abi_version: 1,
        user_data: (&mut artifact_state as *mut ArtifactStoreStub).cast::<c_void>(),
        materialize: Some(artifact_store_materialize_stub),
        release: None,
        destroy: None,
    };
    let mut model_state = ControllerStub::default();
    let model_controller_id = b"controller:model.mock";
    let bindings = [DagMlControllerBinding {
        controller_id: bytes_view(model_controller_id),
        vtable: DagMlControllerVTable {
            abi_version: 2,
            user_data: (&mut model_state as *mut ControllerStub).cast::<c_void>(),
            clone_with: None,
            describe: None,
            fit: None,
            predict: None,
            invoke: Some(replay_controller_invoke_stub),
            release_bytes: Some(controller_release_bytes_stub),
            release: None,
            destroy: None,
        },
    }];
    let data_owner = b"controller:data.provider";
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_replay_execute_json(
            plan.as_ptr(),
            plan.len(),
            bundle.as_ptr(),
            bundle.len(),
            request.as_ptr(),
            request.len(),
            envelopes.as_ptr(),
            envelopes.len(),
            bytes_view(data_owner),
            7,
            data_provider,
            artifact_store,
            &prediction_cache,
            bindings.as_ptr(),
            bindings.len(),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let summary: serde_json::Value = serde_json::from_slice(json).unwrap();
    assert_eq!(
        summary["bundle_id"],
        "bundle:generated.branch.merge.cv.refit"
    );
    assert_eq!(summary["phase"], "REFIT");
    assert_eq!(summary["result_count"], 3);
    assert_eq!(summary["prediction_cache_store"], true);
    assert_eq!(prediction_cache_state.load_keys.len(), 2);
    assert_eq!(prediction_cache_state.materialize_count, 2);
    assert_eq!(prediction_cache_state.release_count, 2);
    assert_eq!(
        model_state.task_node_ids,
        vec![
            "branch:b0.model:ridge".to_string(),
            "branch:b1.model:rf".to_string(),
            "merge:stack.pred_plus_original.meta:ridge".to_string()
        ]
    );
    assert_eq!(model_state.release_count, 3);
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn invalid_bundle_returns_error_string() {
    let invalid = br#"{"bundle_id":"bundle:bad","schema_version":3}"#;
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_execution_bundle_validate_json(invalid.as_ptr(), invalid.len(), &mut error)
    };

    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(!error.ptr.is_null());
    let message = unsafe { CStr::from_ptr(error.ptr) }
        .to_string_lossy()
        .into_owned();
    assert!(
        message.contains(r#""code":"serialization_error""#)
            && message.contains("missing field `plan_id`"),
        "unexpected validation error: {message}"
    );
    unsafe { dagml_string_free(error) };
}

#[test]
fn null_json_pointer_is_invalid_argument() {
    let mut error = DagMlString::default();

    let status = unsafe { dagml_graph_validate_json(std::ptr::null(), 0, &mut error) };

    assert_eq!(status, DagMlStatusCode::INVALID_ARGUMENT);
    assert!(!error.ptr.is_null());
    unsafe { dagml_string_free(error) };
}

#[test]
fn builds_execution_plan_over_abi() {
    let graph = include_bytes!("../../../examples/minimal_graph.json");
    let campaign = include_bytes!("../../../examples/campaign_oof_generation.json");
    let manifests = include_bytes!("../../../examples/controller_manifests.json");
    let plan_id = b"plan:cabi.build";
    let mut out = DagMlOwnedBytes::default();
    let mut error = DagMlString::default();

    let status = unsafe {
        dagml_execution_plan_build_json(
            graph.as_ptr(),
            graph.len(),
            campaign.as_ptr(),
            campaign.len(),
            manifests.as_ptr(),
            manifests.len(),
            bytes_view(plan_id),
            &mut out,
            &mut error,
        )
    };

    assert_eq!(
        status,
        DagMlStatusCode::OK,
        "{}",
        if error.ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(error.ptr) }
                .to_string_lossy()
                .into_owned()
        }
    );
    assert!(error.ptr.is_null());
    assert!(!out.ptr.is_null());
    let json = unsafe { slice::from_raw_parts(out.ptr, out.len) };
    let status =
        unsafe { dagml_execution_plan_validate_json(json.as_ptr(), json.len(), &mut error) };
    assert_eq!(status, DagMlStatusCode::OK, "{}", error_message(&error));
    assert!(error.ptr.is_null());
    let plan: ExecutionPlan = serde_json::from_slice(json).unwrap();
    plan.validate().unwrap();
    assert_eq!(plan.id, "plan:cabi.build");
    assert_eq!(plan.node_plans.len(), plan.graph_plan.graph.nodes.len());
    assert_eq!(plan.controller_manifests.len(), 2);
    unsafe { dagml_owned_bytes_free(out) };
}

#[test]
fn c_execution_plan_boundaries_reject_positional_struct_sequences() {
    let mut plan: serde_json::Value =
        serde_json::from_slice(&fixture_plan_json()).expect("fixture plan JSON");
    plan["campaign"]["leakage_policy"] = serde_json::json!([]);
    let json = serde_json::to_vec(&plan).unwrap();

    let mut error = DagMlString::default();
    let status =
        unsafe { dagml_execution_plan_validate_json(json.as_ptr(), json.len(), &mut error) };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(error_message(&error).contains("must use a JSON object"));
    unsafe { dagml_string_free(error) };

    let mut out = DagMlOwnedBytes::default();
    let mut schedule_error = DagMlString::default();
    let status = unsafe {
        dagml_execution_plan_schedule_json(
            json.as_ptr(),
            json.len(),
            bytes_view(b"PREDICT"),
            &mut out,
            &mut schedule_error,
        )
    };
    assert_eq!(status, DagMlStatusCode::VALIDATION_ERROR);
    assert!(out.ptr.is_null());
    assert!(error_message(&schedule_error).contains("must use a JSON object"));
    unsafe { dagml_string_free(schedule_error) };
}

fn fixture_plan_json() -> Vec<u8> {
    let graph: GraphSpec =
        serde_json::from_str(include_str!("../../../examples/minimal_graph.json")).unwrap();
    let campaign: CampaignSpec = serde_json::from_str(include_str!(
        "../../../examples/campaign_oof_generation.json"
    ))
    .unwrap();
    let manifests: Vec<ControllerManifest> =
        serde_json::from_str(include_str!("../../../examples/controller_manifests.json")).unwrap();
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).unwrap();
    }
    let plan = build_execution_plan("plan:cli.bundle", graph, campaign, &registry).unwrap();
    serde_json::to_vec(&plan).unwrap()
}

fn fixture_phase_plan_json() -> Vec<u8> {
    let graph: GraphSpec =
        serde_json::from_str(include_str!("../../../examples/minimal_graph.json")).unwrap();
    let mut campaign: CampaignSpec = serde_json::from_str(include_str!(
        "../../../examples/campaign_oof_generation.json"
    ))
    .unwrap();
    campaign.data_bindings.clear();
    let manifests = fixture_phase_controller_manifests();
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).unwrap();
    }
    let plan = build_execution_plan("plan:cabi.phase", graph, campaign, &registry).unwrap();
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../examples/fixtures/criteria/criteria_contracts.v1.json"
    ))
    .unwrap();
    let mut loss_role: dag_ml_core::TrainingLossRoleReference =
        serde_json::from_value(fixture["valid"]["training_loss_role"].clone()).unwrap();
    loss_role.node_id = NodeId::new("model:base").unwrap();
    let plan = plan.with_training_losses(vec![loss_role]).unwrap();
    serde_json::to_vec(&plan).unwrap()
}

fn fixture_phase_controller_manifests() -> Vec<ControllerManifest> {
    let mut manifests: Vec<ControllerManifest> =
        serde_json::from_str(include_str!("../../../examples/controller_manifests.json")).unwrap();
    for manifest in &mut manifests {
        if manifest.controller_id.as_str() == "controller:model.mock" {
            manifest
                .capabilities
                .insert(dag_ml_core::ControllerCapability::SupportsConfigurableLoss);
            manifest
                .capabilities
                .insert(dag_ml_core::ControllerCapability::SupportsCustomLoss);
            manifest
                .capabilities
                .insert(dag_ml_core::ControllerCapability::SupportsDifferentiableLoss);
            manifest
                .capabilities
                .insert(dag_ml_core::ControllerCapability::NeedsPythonGil);
        }
    }
    manifests
}

fn fixture_phase_controller_manifests_json() -> Vec<u8> {
    serde_json::to_vec(&fixture_phase_controller_manifests()).unwrap()
}

fn fixture_branch_merge_plan_json() -> Vec<u8> {
    let graph: GraphSpec = serde_json::from_str(include_str!(
        "../../../examples/branch_merge_oof_graph.json"
    ))
    .unwrap();
    let campaign: CampaignSpec = serde_json::from_str(include_str!(
        "../../../examples/campaign_branch_merge_oof.json"
    ))
    .unwrap();
    let manifests: Vec<ControllerManifest> =
        serde_json::from_str(include_str!("../../../examples/controller_manifests.json")).unwrap();
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).unwrap();
    }
    let plan = build_execution_plan(
        "plan:generated.branch.merge.cv.refit",
        graph,
        campaign,
        &registry,
    )
    .unwrap();
    serde_json::to_vec(&plan).unwrap()
}
