//! Browser-friendly bindings for DAG-ML JSON contracts.
//!
//! The WASM surface exposes validation, DSL compilation and plan construction
//! over UTF-8 JSON strings, plus an `execute_campaign_phase_json` entry point
//! that drives the in-process [`SequentialScheduler`] with host operators
//! supplied as a synchronous JavaScript callback. Feature matrices, fitted
//! models and data buffers still never cross this boundary — the JS controller
//! resolves those out-of-band, the core only routes ids, predictions and
//! lineage (the same ownership boundary as the C ABI host bridge).

use serde::de::DeserializeOwned;
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{
    build_execution_plan, compile_pipeline_dsl, compile_pipeline_dsl_with_generation,
    compile_pipeline_dsl_with_generation_and_controller_registry, deserialize_external_contract,
    fold_set_fingerprint, n4m_host_controller_specs, parse_pipeline_dsl_json, select_candidate,
    select_candidate_groups, validate_runtime_controller_manifests, CampaignSpec, CandidateScore,
    ControllerManifest, ControllerRegistry, DagMlError as CoreDagMlError, ExecutionBundle,
    ExecutionPlan, FoldSet, GraphSpec, GroupId, GroupKFoldSpec, HostControllerSpec,
    InitialFullRefitPackage, KFoldSpec, PortablePredictorPackage, PredictCohortConstructionRequest,
    SampleId, SelectionPolicy, StackingFoldSelectionRequest, StackingProducerSelectionRequest,
    StratifiedKFoldSpec, TrainingLossRoleReference,
};
use dag_ml_core::{
    ArtifactId, ArtifactMaterializationRequest, ControllerId, HandleRef, NodeResult, NodeTask,
    Phase, PortableArtifactBridgeResult, PortableArtifactBridgeTask, Result as CoreResult,
    RunContext, RunId, RuntimeController, RuntimeControllerRegistry, SequentialScheduler,
    PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
};

mod host_hpo;
mod initial_refit;
mod js_text;
mod local_implementation;
mod nested_selection;
mod observation_scoring;
mod staged_selection;
mod training;

pub use host_hpo::{
    host_hpo_evaluate_worker_fold_json, host_hpo_evaluate_worker_task_json, host_hpo_search_json,
    host_hpo_search_parallel_json, recover_host_hpo_checkpoint_json,
};
pub use initial_refit::{execute_initial_full_refit_json, replay_initial_full_refit_json};
pub use local_implementation::{loss_execution_attestation_json, LocalImplementationRegistry};
pub use nested_selection::execute_nested_selection_json;
pub use observation_scoring::{
    aggregate_observation_predictions_json, execute_execution_plan_phase_with_envelope_json,
    execute_single_holdout_bank_json, score_regression_prediction_block_json,
    score_regression_prediction_block_with_profile_json,
};
pub use staged_selection::execute_staged_selection_json;

// The fast path avoids scanning the original JS string unless conversion may
// have replaced an unpaired surrogate. A literal U+FFFD remains valid.
fn callback_utf16_string(value: &JsValue) -> Result<Option<String>, ()> {
    let Some(text) = value.as_string() else {
        return Ok(None);
    };
    if text.contains('\u{fffd}') && !value.unchecked_ref::<js_sys::JsString>().is_valid_utf16() {
        return Err(());
    }
    Ok(Some(text))
}

const SHARED_FOLD_SET_FINGERPRINT: &str =
    "54d3185d6c628ef0df848828a8d8ae650222a283a78bbd3ab3bc2256f222c05c";

#[wasm_bindgen]
pub fn dag_ml_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[wasm_bindgen]
pub fn contract_manifest_json() -> Result<String, JsValue> {
    serde_json::to_string(&contract_manifest()).map_err(js_serde_error)
}

#[wasm_bindgen]
pub fn validate_graph_json(json: &js_sys::JsString) -> Result<(), JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    validate_graph_json_impl(&json)
}

fn validate_graph_json_impl(json: &str) -> Result<(), JsValue> {
    GraphSpec::from_json(json)
        .map(|_| ())
        .map_err(js_core_error)
}

#[wasm_bindgen]
pub fn validate_campaign_json(json: &js_sys::JsString) -> Result<(), JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    validate_campaign_json_impl(&json)
}

fn validate_campaign_json_impl(json: &str) -> Result<(), JsValue> {
    CampaignSpec::from_json(json)
        .map(|_| ())
        .map_err(js_core_error)
}

#[wasm_bindgen]
pub fn validate_controller_manifest_json(json: &js_sys::JsString) -> Result<(), JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    validate_controller_manifest_json_impl(&json)
}

fn validate_controller_manifest_json_impl(json: &str) -> Result<(), JsValue> {
    validate_json::<ControllerManifest>(json, ControllerManifest::validate)
}

#[wasm_bindgen]
pub fn validate_controller_manifest_list_json(json: &js_sys::JsString) -> Result<(), JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    validate_controller_manifest_list_json_impl(&json)
}

fn validate_controller_manifest_list_json_impl(json: &str) -> Result<(), JsValue> {
    controller_registry_from_json(json).map(|_| ())
}

#[wasm_bindgen]
pub fn derive_controller_manifest_json(
    host_controller_spec_json: &js_sys::JsString,
) -> Result<String, JsValue> {
    let host_controller_spec_json =
        crate::js_text::text_argument(host_controller_spec_json, "host_controller_spec_json")?;
    derive_controller_manifest_json_impl(&host_controller_spec_json)
}

fn derive_controller_manifest_json_impl(
    host_controller_spec_json: &str,
) -> Result<String, JsValue> {
    let spec: HostControllerSpec =
        serde_json::from_str(host_controller_spec_json).map_err(js_serde_error)?;
    let manifest = spec.derive().map_err(js_core_error)?;
    serde_json::to_string(&manifest).map_err(js_serde_error)
}

#[wasm_bindgen]
pub fn derive_controller_manifest_list_json(
    host_controller_specs_json: &js_sys::JsString,
) -> Result<String, JsValue> {
    let host_controller_specs_json =
        crate::js_text::text_argument(host_controller_specs_json, "host_controller_specs_json")?;
    derive_controller_manifest_list_json_impl(&host_controller_specs_json)
}

fn derive_controller_manifest_list_json_impl(
    host_controller_specs_json: &str,
) -> Result<String, JsValue> {
    let specs = serde_json::from_str::<Vec<HostControllerSpec>>(host_controller_specs_json)
        .map_err(js_serde_error)?;
    let manifests = derive_controller_manifests(specs)?;
    serde_json::to_string(&manifests).map_err(js_serde_error)
}

/// Sign a descriptor whose native facts were inspected by the owning bridge.
/// Consumers must reinspect N4ME bytes before accepting this descriptor.
#[wasm_bindgen]
pub fn native_estimator_descriptor_json(json: &js_sys::JsString) -> Result<String, JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    native_estimator_descriptor_json_impl(&json)
}

fn native_estimator_descriptor_json_impl(json: &str) -> Result<String, JsValue> {
    let mut descriptor: dag_ml_core::NativeEstimatorDescriptorV1 =
        serde_json::from_str(json).map_err(js_serde_error)?;
    descriptor.descriptor_fingerprint = descriptor.compute_fingerprint().map_err(js_core_error)?;
    descriptor.validate().map_err(js_core_error)?;
    serde_json::to_string(&descriptor).map_err(js_serde_error)
}

/// One HostControllerSpec per graph role of an n4m method manifest
/// (`n4m_method_manifest_json`).
#[wasm_bindgen]
pub fn n4m_host_controller_specs_json(manifest_json: &js_sys::JsString) -> Result<String, JsValue> {
    let manifest_json = crate::js_text::text_argument(manifest_json, "manifest_json")?;
    n4m_host_controller_specs_json_impl(&manifest_json)
}

fn n4m_host_controller_specs_json_impl(manifest_json: &str) -> Result<String, JsValue> {
    let specs = n4m_host_controller_specs(manifest_json).map_err(js_core_error)?;
    serde_json::to_string(&specs).map_err(js_serde_error)
}

/// `n4m:<method_id>` references of the X-only generic procedures of an n4m
/// method manifest, for a controller manifest's `terminal_procedures`.
#[wasm_bindgen]
pub fn n4m_terminal_procedure_refs_json(
    manifest_json: &js_sys::JsString,
) -> Result<String, JsValue> {
    let manifest_json = crate::js_text::text_argument(manifest_json, "manifest_json")?;
    n4m_terminal_procedure_refs_json_impl(&manifest_json)
}

fn n4m_terminal_procedure_refs_json_impl(manifest_json: &str) -> Result<String, JsValue> {
    let refs = dag_ml_core::n4m_terminal_procedure_refs(manifest_json).map_err(js_core_error)?;
    serde_json::to_string(&refs).map_err(js_serde_error)
}

/// Role admission (`operator -> role -> usage`) of the generic procedures of
/// an n4m method manifest whose inputs are only routable roles, for a
/// controller manifest's `terminal_procedure_roles`.
#[wasm_bindgen]
pub fn n4m_terminal_procedure_role_refs_json(
    manifest_json: &js_sys::JsString,
) -> Result<String, JsValue> {
    let manifest_json = crate::js_text::text_argument(manifest_json, "manifest_json")?;
    let refs =
        dag_ml_core::n4m_terminal_procedure_role_refs(&manifest_json).map_err(js_core_error)?;
    serde_json::to_string(&refs).map_err(js_serde_error)
}

#[wasm_bindgen]
pub fn validate_pipeline_dsl_json(json: &js_sys::JsString) -> Result<(), JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    validate_pipeline_dsl_json_impl(&json)
}

fn validate_pipeline_dsl_json_impl(json: &str) -> Result<(), JsValue> {
    let spec = parse_pipeline_dsl_json(json.as_bytes()).map_err(js_core_error)?;
    compile_pipeline_dsl_with_generation(&spec)
        .map(|_| ())
        .map_err(js_core_error)
}

#[wasm_bindgen]
pub fn validate_execution_plan_json(json: &js_sys::JsString) -> Result<(), JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    validate_execution_plan_json_impl(&json)
}

fn validate_execution_plan_json_impl(json: &str) -> Result<(), JsValue> {
    ExecutionPlan::from_json(json)
        .map(|_| ())
        .map_err(js_core_error)
}

#[wasm_bindgen]
pub fn validate_execution_bundle_json(json: &js_sys::JsString) -> Result<(), JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    validate_execution_bundle_json_impl(&json)
}

fn validate_execution_bundle_json_impl(json: &str) -> Result<(), JsValue> {
    ExecutionBundle::from_json(json)
        .map(|_| ())
        .map_err(js_core_error)
}

#[wasm_bindgen]
pub fn validate_fold_set_json(json: &js_sys::JsString) -> Result<(), JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    validate_fold_set_json_impl(&json)
}

fn validate_fold_set_json_impl(json: &str) -> Result<(), JsValue> {
    validate_json::<FoldSet>(json, FoldSet::validate)
}

#[wasm_bindgen]
pub fn fold_set_fingerprint_json(json: &js_sys::JsString) -> Result<String, JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    fold_set_fingerprint_json_impl(&json)
}

fn fold_set_fingerprint_json_impl(json: &str) -> Result<String, JsValue> {
    let fold_set = parse_and_validate::<FoldSet>(json, FoldSet::validate)?;
    fold_set_fingerprint(&fold_set).map_err(js_core_error)
}

/// Parse the optional JSON array of target-missing sample ids accepted by the splitters.
fn target_missing_from_json(json: Option<&str>) -> Result<BTreeSet<SampleId>, JsValue> {
    match json {
        Some(json) => serde_json::from_str(json).map_err(js_serde_error),
        None => Ok(BTreeSet::new()),
    }
}

/// Build a K-fold `FoldSet` from a `KFoldSpec` JSON + a JSON array of sample ids.
/// dag-ml owns the split — the host stops building folds itself.
///
/// `target_missing_json` (optional JSON array of sample ids) names samples whose target is
/// missing: they are kept out of every fold and declared in the returned
/// `FoldSet.target_missing_sample_ids`, so they never train or get scored but stay eligible for
/// PREDICT. Too few target-observed samples is refused with a `target_missing_exclusion` error.
#[wasm_bindgen]
pub fn kfold_split_json(
    spec_json: &js_sys::JsString,
    sample_ids_json: &js_sys::JsString,
    id: &js_sys::JsString,
    target_missing_json: Option<js_sys::JsString>,
) -> Result<String, JsValue> {
    let spec_json = crate::js_text::text_argument(spec_json, "spec_json")?;
    let sample_ids_json = crate::js_text::text_argument(sample_ids_json, "sample_ids_json")?;
    let id = crate::js_text::text_argument(id, "id")?;
    let target_missing_json =
        crate::js_text::optional_text_argument(target_missing_json, "target_missing_json")?;
    kfold_split_json_impl(
        &spec_json,
        &sample_ids_json,
        &id,
        target_missing_json.as_deref(),
    )
}

fn kfold_split_json_impl(
    spec_json: &str,
    sample_ids_json: &str,
    id: &str,
    target_missing_json: Option<&str>,
) -> Result<String, JsValue> {
    let spec: KFoldSpec = serde_json::from_str(spec_json).map_err(js_serde_error)?;
    let samples: Vec<SampleId> = serde_json::from_str(sample_ids_json).map_err(js_serde_error)?;
    let target_missing = target_missing_from_json(target_missing_json)?;
    let fold_set = spec
        .split_with_target_missing(id, &samples, &target_missing)
        .map_err(js_core_error)?;
    serde_json::to_string(&fold_set).map_err(js_serde_error)
}

/// Build a native group-disjoint FoldSet from explicit candidate ids and sample -> group identities.
/// No group inference, clipping, randomization or feature values occur in the binding.
/// `sample_ids_json` is a JSON array of candidate ids. Groups are required only for target-observed
/// candidates; groups outside the candidates are refused. `target_missing_json` behaves as in
/// [`kfold_split_json`]; any groups supplied for those missing candidates are ignored.
#[wasm_bindgen]
pub fn group_kfold_split_json(
    spec_json: &js_sys::JsString,
    sample_ids_json: &js_sys::JsString,
    sample_groups_json: &js_sys::JsString,
    id: &js_sys::JsString,
    target_missing_json: Option<js_sys::JsString>,
) -> Result<String, JsValue> {
    let spec_json = crate::js_text::text_argument(spec_json, "spec_json")?;
    let sample_ids_json = crate::js_text::text_argument(sample_ids_json, "sample_ids_json")?;
    let sample_groups_json =
        crate::js_text::text_argument(sample_groups_json, "sample_groups_json")?;
    let id = crate::js_text::text_argument(id, "id")?;
    let target_missing_json =
        crate::js_text::optional_text_argument(target_missing_json, "target_missing_json")?;
    group_kfold_split_json_impl(
        &spec_json,
        &sample_ids_json,
        &sample_groups_json,
        &id,
        target_missing_json.as_deref(),
    )
}

fn group_kfold_split_json_impl(
    spec_json: &str,
    sample_ids_json: &str,
    sample_groups_json: &str,
    id: &str,
    target_missing_json: Option<&str>,
) -> Result<String, JsValue> {
    let spec: GroupKFoldSpec = serde_json::from_str(spec_json).map_err(js_serde_error)?;
    let samples: Vec<SampleId> = serde_json::from_str(sample_ids_json).map_err(js_serde_error)?;
    let groups: BTreeMap<SampleId, GroupId> =
        serde_json::from_str(sample_groups_json).map_err(js_serde_error)?;
    let target_missing = target_missing_from_json(target_missing_json)?;
    let fold_set = spec
        .split_with_target_missing(id, &samples, &groups, &target_missing)
        .map_err(js_core_error)?;
    serde_json::to_string(&fold_set).map_err(js_serde_error)
}

/// Build a stratified K-fold `FoldSet`: same OOF-once guarantee as K-fold, but
/// balanced by a per-sample class label. `strata_json` is a JSON object mapping
/// sample id → class label (identity-keyed metadata, never feature values).
/// `target_missing_json` behaves as in [`kfold_split_json`]; those samples need no label.
#[wasm_bindgen]
pub fn stratified_kfold_split_json(
    spec_json: &js_sys::JsString,
    sample_ids_json: &js_sys::JsString,
    strata_json: &js_sys::JsString,
    id: &js_sys::JsString,
    target_missing_json: Option<js_sys::JsString>,
) -> Result<String, JsValue> {
    let spec_json = crate::js_text::text_argument(spec_json, "spec_json")?;
    let sample_ids_json = crate::js_text::text_argument(sample_ids_json, "sample_ids_json")?;
    let strata_json = crate::js_text::text_argument(strata_json, "strata_json")?;
    let id = crate::js_text::text_argument(id, "id")?;
    let target_missing_json =
        crate::js_text::optional_text_argument(target_missing_json, "target_missing_json")?;
    stratified_kfold_split_json_impl(
        &spec_json,
        &sample_ids_json,
        &strata_json,
        &id,
        target_missing_json.as_deref(),
    )
}

fn stratified_kfold_split_json_impl(
    spec_json: &str,
    sample_ids_json: &str,
    strata_json: &str,
    id: &str,
    target_missing_json: Option<&str>,
) -> Result<String, JsValue> {
    let spec: StratifiedKFoldSpec = serde_json::from_str(spec_json).map_err(js_serde_error)?;
    let samples: Vec<SampleId> = serde_json::from_str(sample_ids_json).map_err(js_serde_error)?;
    let strata: BTreeMap<SampleId, String> =
        serde_json::from_str(strata_json).map_err(js_serde_error)?;
    let target_missing = target_missing_from_json(target_missing_json)?;
    let fold_set = spec
        .split_with_target_missing(id, &samples, &strata, &target_missing)
        .map_err(js_core_error)?;
    serde_json::to_string(&fold_set).map_err(js_serde_error)
}

/// Narrow a host-supplied `FoldSet` by removing target-missing samples (JSON array of ids) from
/// its universe, folds and groups and declaring them in `target_missing_sample_ids`. A fold that
/// loses all of its validation or training samples is refused with a `target_missing_exclusion`
/// error instead of being emitted.
#[wasm_bindgen]
pub fn exclude_target_missing_json(
    fold_set_json: &js_sys::JsString,
    target_missing_json: &js_sys::JsString,
) -> Result<String, JsValue> {
    let fold_set_json = crate::js_text::text_argument(fold_set_json, "fold_set_json")?;
    let target_missing_json =
        crate::js_text::text_argument(target_missing_json, "target_missing_json")?;
    exclude_target_missing_json_impl(&fold_set_json, &target_missing_json)
}

fn exclude_target_missing_json_impl(
    fold_set_json: &str,
    target_missing_json: &str,
) -> Result<String, JsValue> {
    let fold_set = parse_and_validate::<FoldSet>(fold_set_json, FoldSet::validate)?;
    let target_missing: BTreeSet<SampleId> =
        serde_json::from_str(target_missing_json).map_err(js_serde_error)?;
    let narrowed = fold_set
        .exclude_target_missing(&target_missing)
        .map_err(js_core_error)?;
    serde_json::to_string(&narrowed).map_err(js_serde_error)
}

/// Rank candidate variants and return the winner — the SELECT phase for in-browser
/// generators/finetune. Selection stays in dag-ml (deterministic argmin/argmax +
/// id tie-break), not the host. `policy_json` = SelectionPolicy, `candidates_json`
/// = `CandidateScore` array. With `groups_json` (group id to candidate ids) returns a
/// {group → SelectionDecision} map; otherwise a single SelectionDecision.
#[wasm_bindgen]
pub fn select_candidates_json(
    policy_json: &js_sys::JsString,
    candidates_json: &js_sys::JsString,
    groups_json: Option<js_sys::JsString>,
) -> Result<String, JsValue> {
    let policy_json = crate::js_text::text_argument(policy_json, "policy_json")?;
    let candidates_json = crate::js_text::text_argument(candidates_json, "candidates_json")?;
    let groups_json = crate::js_text::optional_text_argument(groups_json, "groups_json")?;
    select_candidates_json_impl(&policy_json, &candidates_json, groups_json.as_deref())
}

fn select_candidates_json_impl(
    policy_json: &str,
    candidates_json: &str,
    groups_json: Option<&str>,
) -> Result<String, JsValue> {
    let policy: SelectionPolicy = serde_json::from_str(policy_json).map_err(js_serde_error)?;
    let candidates: Vec<CandidateScore> =
        serde_json::from_str(candidates_json).map_err(js_serde_error)?;
    match groups_json {
        Some(groups_json) => {
            let groups: BTreeMap<String, Vec<String>> =
                serde_json::from_str(groups_json).map_err(js_serde_error)?;
            let decisions =
                select_candidate_groups(&policy, &candidates, &groups).map_err(js_core_error)?;
            serde_json::to_string(&decisions).map_err(js_serde_error)
        }
        None => {
            let decision = select_candidate(&policy, &candidates).map_err(js_core_error)?;
            serde_json::to_string(&decision).map_err(js_serde_error)
        }
    }
}

/// Resolve one explicitly named output of a signed portable package.
#[wasm_bindgen]
pub fn select_portable_output_json(
    package_json: &js_sys::JsString,
    binding_id: &js_sys::JsString,
) -> Result<String, JsValue> {
    let package_json = crate::js_text::text_argument(package_json, "package_json")?;
    let binding_id = crate::js_text::text_argument(binding_id, "binding_id")?;
    select_portable_output_json_impl(&package_json, &binding_id)
}

fn select_portable_output_json_impl(
    package_json: &str,
    binding_id: &str,
) -> Result<String, JsValue> {
    let package = PortablePredictorPackage::from_json(package_json).map_err(js_core_error)?;
    let selected = package.select_output(binding_id).map_err(js_core_error)?;
    serde_json::to_string(&selected).map_err(js_serde_error)
}

/// Select stacking producers from validation scores with the native policy.
#[wasm_bindgen]
pub fn select_stacking_producers_json(request_json: &js_sys::JsString) -> Result<String, JsValue> {
    let request_json = crate::js_text::text_argument(request_json, "request_json")?;
    select_stacking_producers_json_impl(&request_json)
}

fn select_stacking_producers_json_impl(request_json: &str) -> Result<String, JsValue> {
    let request: StackingProducerSelectionRequest = deserialize_external_contract(
        request_json,
        "stacking producer selection",
        CoreDagMlError::RuntimeValidation,
    )
    .map_err(js_core_error)?;
    let selected = request.selected_producer_nodes().map_err(js_core_error)?;
    serde_json::to_string(&selected).map_err(js_serde_error)
}

/// Select a CV fold for stacking test predictions from validation scores.
#[wasm_bindgen]
pub fn select_stacking_fold_json(request_json: &js_sys::JsString) -> Result<String, JsValue> {
    let request_json = crate::js_text::text_argument(request_json, "request_json")?;
    select_stacking_fold_json_impl(&request_json)
}

fn select_stacking_fold_json_impl(request_json: &str) -> Result<String, JsValue> {
    let request: StackingFoldSelectionRequest = deserialize_external_contract(
        request_json,
        "stacking fold selection",
        CoreDagMlError::RuntimeValidation,
    )
    .map_err(js_core_error)?;
    let selected = request.selected_fold_id().map_err(js_core_error)?;
    serde_json::to_string(&selected).map_err(js_serde_error)
}

/// Objective-aware normalized CV-fold weights for stacking test predictions.
#[wasm_bindgen]
pub fn stacking_fold_weights_json(request_json: &js_sys::JsString) -> Result<String, JsValue> {
    let request_json = crate::js_text::text_argument(request_json, "request_json")?;
    stacking_fold_weights_json_impl(&request_json)
}

fn stacking_fold_weights_json_impl(request_json: &str) -> Result<String, JsValue> {
    let request: StackingFoldSelectionRequest = deserialize_external_contract(
        request_json,
        "stacking fold weights",
        CoreDagMlError::RuntimeValidation,
    )
    .map_err(js_core_error)?;
    let weights = request.normalized_weights().map_err(js_core_error)?;
    serde_json::to_string(&weights).map_err(js_serde_error)
}

/// Validate a signed no-splitter REFIT package before any host operator callback.
#[wasm_bindgen]
pub fn validate_initial_full_refit_package_json(
    package_json: &js_sys::JsString,
) -> Result<(), JsValue> {
    let package_json = crate::js_text::text_argument(package_json, "package_json")?;
    validate_initial_full_refit_package_json_impl(&package_json)
}

fn validate_initial_full_refit_package_json_impl(package_json: &str) -> Result<(), JsValue> {
    InitialFullRefitPackage::from_json(package_json)
        .map(|_| ())
        .map_err(js_core_error)
}

/// Validate a results-only terminal-procedure record on its own, and
/// optionally against its package and the record of a cold re-fit. Store the
/// record byte for byte: a JavaScript number cannot keep a `-0.0`.
#[wasm_bindgen]
pub fn validate_initial_full_refit_procedure_record_json(
    record_json: &js_sys::JsString,
    package_json: Option<js_sys::JsString>,
    reproduction_json: Option<js_sys::JsString>,
) -> Result<(), JsValue> {
    let record_json = crate::js_text::text_argument(record_json, "record_json")?;
    let package_json = package_json
        .map(|text| crate::js_text::text_argument(&text, "package_json"))
        .transpose()?;
    let reproduction_json = reproduction_json
        .map(|text| crate::js_text::text_argument(&text, "reproduction_json"))
        .transpose()?;
    validate_initial_full_refit_procedure_record_json_impl(
        &record_json,
        package_json.as_deref(),
        reproduction_json.as_deref(),
    )
}

fn validate_initial_full_refit_procedure_record_json_impl(
    record_json: &str,
    package_json: Option<&str>,
    reproduction_json: Option<&str>,
) -> Result<(), JsValue> {
    dag_ml_core::validate_initial_refit_procedure_record_json(
        record_json,
        package_json,
        reproduction_json,
    )
    .map(|_| ())
    .map_err(js_core_error)
}

/// Attach a new V2 PREDICT cohort to the package's signed training envelope.
#[wasm_bindgen]
pub fn initial_full_refit_predict_envelope_json(
    package_json: &js_sys::JsString,
    cohort_json: &js_sys::JsString,
) -> Result<String, JsValue> {
    let package_json = crate::js_text::text_argument(package_json, "package_json")?;
    let cohort_json = crate::js_text::text_argument(cohort_json, "cohort_json")?;
    initial_full_refit_predict_envelope_json_impl(&package_json, &cohort_json)
}

fn initial_full_refit_predict_envelope_json_impl(
    package_json: &str,
    cohort_json: &str,
) -> Result<String, JsValue> {
    let package = InitialFullRefitPackage::from_json(package_json).map_err(js_core_error)?;
    let request: PredictCohortConstructionRequest = deserialize_external_contract(
        cohort_json,
        "predict cohort construction request",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let envelope = package
        .predict_envelope(request.derive().map_err(js_core_error)?)
        .map_err(js_core_error)?;
    serde_json::to_string(&envelope).map_err(js_serde_error)
}

/// Validate named source/sample coverage and return identity-only row indices.
#[wasm_bindgen]
pub fn align_named_source_rows_json(request_json: &js_sys::JsString) -> Result<String, JsValue> {
    let request_json = crate::js_text::text_argument(request_json, "request_json")?;
    align_named_source_rows_json_impl(&request_json)
}

fn align_named_source_rows_json_impl(request_json: &str) -> Result<String, JsValue> {
    let request: dag_ml_core::NamedSourceAlignmentRequest =
        serde_json::from_str(request_json).map_err(js_serde_error)?;
    let alignment = dag_ml_core::align_named_source_rows(&request).map_err(js_core_error)?;
    serde_json::to_string(&alignment).map_err(js_serde_error)
}

#[wasm_bindgen]
pub fn compile_pipeline_dsl_graph_json(json: &js_sys::JsString) -> Result<String, JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    compile_pipeline_dsl_graph_json_impl(&json)
}

fn compile_pipeline_dsl_graph_json_impl(json: &str) -> Result<String, JsValue> {
    let spec = parse_pipeline_dsl_json(json.as_bytes()).map_err(js_core_error)?;
    let graph = compile_pipeline_dsl(&spec).map_err(js_core_error)?;
    serde_json::to_string(&graph).map_err(js_serde_error)
}

#[wasm_bindgen]
pub fn compile_pipeline_dsl_artifact_json(json: &js_sys::JsString) -> Result<String, JsValue> {
    let json = crate::js_text::text_argument(json, "json")?;
    compile_pipeline_dsl_artifact_json_impl(&json)
}

fn compile_pipeline_dsl_artifact_json_impl(json: &str) -> Result<String, JsValue> {
    let spec = parse_pipeline_dsl_json(json.as_bytes()).map_err(js_core_error)?;
    let artifact = compile_pipeline_dsl_with_generation(&spec).map_err(js_core_error)?;
    serde_json::to_string(&artifact).map_err(js_serde_error)
}

#[wasm_bindgen]
pub fn compile_pipeline_dsl_artifact_with_controllers_json(
    dsl_json: &js_sys::JsString,
    controller_manifests_json: &js_sys::JsString,
) -> Result<String, JsValue> {
    let dsl_json = crate::js_text::text_argument(dsl_json, "dsl_json")?;
    let controller_manifests_json =
        crate::js_text::text_argument(controller_manifests_json, "controller_manifests_json")?;
    compile_pipeline_dsl_artifact_with_controllers_json_impl(&dsl_json, &controller_manifests_json)
}

fn compile_pipeline_dsl_artifact_with_controllers_json_impl(
    dsl_json: &str,
    controller_manifests_json: &str,
) -> Result<String, JsValue> {
    let spec = parse_pipeline_dsl_json(dsl_json.as_bytes()).map_err(js_core_error)?;
    let registry = controller_registry_from_json(controller_manifests_json)?;
    let artifact = compile_pipeline_dsl_with_generation_and_controller_registry(&spec, &registry)
        .map_err(js_core_error)?;
    serde_json::to_string(&artifact).map_err(js_serde_error)
}

#[wasm_bindgen]
pub fn build_execution_plan_json(
    plan_id: &js_sys::JsString,
    graph_json: &js_sys::JsString,
    campaign_json: &js_sys::JsString,
    controller_manifests_json: &js_sys::JsString,
) -> Result<String, JsValue> {
    let plan_id = crate::js_text::text_argument(plan_id, "plan_id")?;
    let graph_json = crate::js_text::text_argument(graph_json, "graph_json")?;
    let campaign_json = crate::js_text::text_argument(campaign_json, "campaign_json")?;
    let controller_manifests_json =
        crate::js_text::text_argument(controller_manifests_json, "controller_manifests_json")?;
    build_execution_plan_json_impl(
        &plan_id,
        &graph_json,
        &campaign_json,
        &controller_manifests_json,
    )
}

fn build_execution_plan_json_impl(
    plan_id: &str,
    graph_json: &str,
    campaign_json: &str,
    controller_manifests_json: &str,
) -> Result<String, JsValue> {
    let graph = parse_and_validate::<GraphSpec>(graph_json, GraphSpec::validate)?;
    let campaign = parse_and_validate::<CampaignSpec>(campaign_json, CampaignSpec::validate)?;
    let registry = controller_registry_from_json(controller_manifests_json)?;
    let plan = build_execution_plan(plan_id.to_string(), graph, campaign, &registry)
        .map_err(js_core_error)?;
    serde_json::to_string(&plan).map_err(js_serde_error)
}

/// Compile a pipeline DSL into the concrete plan of one explicit `REFIT` or `PREDICT` phase:
/// the same Rust path as the Python in-process phase (`plan:<dsl id>:<phase>`, REFIT
/// `explicit_training_sample_ids`, data-aware fan-out, one concrete variant, no REFIT split,
/// envelope relations checked). The compiled graph never crosses into JavaScript values, so
/// typed recipe numbers such as `0.0` keep their canonical identity. `training_sample_ids_json`
/// is the ordered REFIT ID list and must be absent for PREDICT.
#[wasm_bindgen]
pub fn build_explicit_phase_plan_json(
    dsl_json: &js_sys::JsString,
    envelope_json: &js_sys::JsString,
    controller_manifests_json: &js_sys::JsString,
    phase: &js_sys::JsString,
    training_sample_ids_json: Option<js_sys::JsString>,
) -> Result<String, JsValue> {
    let dsl_json = crate::js_text::text_argument(dsl_json, "dsl_json")?;
    let envelope_json = crate::js_text::text_argument(envelope_json, "envelope_json")?;
    let controller_manifests_json =
        crate::js_text::text_argument(controller_manifests_json, "controller_manifests_json")?;
    let phase = crate::js_text::text_argument(phase, "phase")?;
    let training_sample_ids_json = crate::js_text::optional_text_argument(
        training_sample_ids_json,
        "training_sample_ids_json",
    )?;
    build_explicit_phase_plan_json_impl(
        &dsl_json,
        &envelope_json,
        &controller_manifests_json,
        &phase,
        training_sample_ids_json.as_deref(),
    )
}

fn build_explicit_phase_plan_json_impl(
    dsl_json: &str,
    envelope_json: &str,
    controller_manifests_json: &str,
    phase: &str,
    training_sample_ids_json: Option<&str>,
) -> Result<String, JsValue> {
    let phase = match phase {
        "REFIT" => Phase::Refit,
        "PREDICT" => Phase::Predict,
        _ => {
            return Err(js_core_error(CoreDagMlError::CampaignValidation(
                "Explicit execution phase must be REFIT or PREDICT".into(),
            )))
        }
    };
    let envelope: dag_ml_core::ExternalDataPlanEnvelope = deserialize_external_contract(
        envelope_json,
        "explicit phase data envelope",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    envelope.validate().map_err(js_core_error)?;
    let training_sample_ids = training_sample_ids_json
        .map(|json| {
            deserialize_external_contract::<Vec<SampleId>, _>(
                json,
                "explicit phase training IDs",
                CoreDagMlError::CampaignValidation,
            )
        })
        .transpose()
        .map_err(js_core_error)?;
    let spec = parse_pipeline_dsl_json(dsl_json.as_bytes()).map_err(js_core_error)?;
    let registry = controller_registry_from_json(controller_manifests_json)?;
    let plan = dag_ml_core::build_explicit_phase_plan(
        &spec,
        &envelope,
        &registry,
        phase,
        training_sample_ids.as_deref(),
    )
    .map_err(js_core_error)?;
    serde_json::to_string(&plan).map_err(js_serde_error)
}

/// Build an execution plan and lower an explicit set of native training-loss
/// roles into its node plans. The supplied set replaces every node's roles.
#[wasm_bindgen]
pub fn build_execution_plan_with_training_losses_json(
    plan_id: &js_sys::JsString,
    graph_json: &js_sys::JsString,
    campaign_json: &js_sys::JsString,
    controller_manifests_json: &js_sys::JsString,
    training_loss_roles_json: &js_sys::JsString,
) -> Result<String, JsValue> {
    let plan_id = crate::js_text::text_argument(plan_id, "plan_id")?;
    let graph_json = crate::js_text::text_argument(graph_json, "graph_json")?;
    let campaign_json = crate::js_text::text_argument(campaign_json, "campaign_json")?;
    let controller_manifests_json =
        crate::js_text::text_argument(controller_manifests_json, "controller_manifests_json")?;
    let training_loss_roles_json =
        crate::js_text::text_argument(training_loss_roles_json, "training_loss_roles_json")?;
    build_execution_plan_with_training_losses_json_impl(
        &plan_id,
        &graph_json,
        &campaign_json,
        &controller_manifests_json,
        &training_loss_roles_json,
    )
}

fn build_execution_plan_with_training_losses_json_impl(
    plan_id: &str,
    graph_json: &str,
    campaign_json: &str,
    controller_manifests_json: &str,
    training_loss_roles_json: &str,
) -> Result<String, JsValue> {
    let graph = parse_and_validate::<GraphSpec>(graph_json, GraphSpec::validate)?;
    let campaign = parse_and_validate::<CampaignSpec>(campaign_json, CampaignSpec::validate)?;
    let registry = controller_registry_from_json(controller_manifests_json)?;
    let roles = training_loss_roles_from_json(training_loss_roles_json).map_err(js_core_error)?;
    let plan = build_execution_plan(plan_id.to_string(), graph, campaign, &registry)
        .map_err(js_core_error)?
        .with_training_losses(roles)
        .map_err(js_core_error)?;
    serde_json::to_string(&plan).map_err(js_serde_error)
}

fn training_loss_roles_from_json(json: &str) -> CoreResult<Vec<TrainingLossRoleReference>> {
    deserialize_external_contract(
        json,
        "training loss roles",
        CoreDagMlError::CampaignValidation,
    )
}

fn validate_json<T>(
    json: &str,
    validate: impl FnOnce(&T) -> dag_ml_core::Result<()>,
) -> Result<(), JsValue>
where
    T: DeserializeOwned,
{
    parse_and_validate::<T>(json, validate).map(|_| ())
}

fn parse_and_validate<T>(
    json: &str,
    validate: impl FnOnce(&T) -> dag_ml_core::Result<()>,
) -> Result<T, JsValue>
where
    T: DeserializeOwned,
{
    let value = serde_json::from_str::<T>(json).map_err(js_serde_error)?;
    validate(&value).map_err(js_core_error)?;
    Ok(value)
}

fn controller_registry_from_json(json: &str) -> Result<ControllerRegistry, JsValue> {
    let manifests =
        serde_json::from_str::<Vec<ControllerManifest>>(json).map_err(js_serde_error)?;
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).map_err(js_core_error)?;
    }
    Ok(registry)
}

fn derive_controller_manifests(
    specs: Vec<HostControllerSpec>,
) -> Result<Vec<ControllerManifest>, JsValue> {
    let mut registry = ControllerRegistry::new();
    let mut manifests = Vec::with_capacity(specs.len());
    for spec in specs {
        let manifest = spec.derive().map_err(js_core_error)?;
        registry.register(manifest.clone()).map_err(js_core_error)?;
        manifests.push(manifest);
    }
    Ok(manifests)
}

fn contract_manifest() -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1,
        "crate": "dag-ml",
        "package": "dag-ml",
        "version": env!("CARGO_PKG_VERSION"),
        "surface": "json-contract-bindings",
        "contracts": [
            {"id": "graph_spec", "version": 1},
            {"id": "campaign_spec", "version": 1},
            {"id": "controller_manifest", "version": 1},
            {"id": "pipeline_dsl", "version": 1},
            {"id": "execution_plan", "version": 1},
            {"id": "execution_bundle", "version": 1},
            {"id": "fold_set", "version": 1}
        ],
        "capabilities": [
            "validate_json_contracts",
            "compile_pipeline_dsl",
            "compile_pipeline_dsl_with_generation",
            "compile_pipeline_dsl_with_controller_registry",
            "derive_controller_manifest_from_host_spec",
            "derive_controller_manifest_registry_from_host_specs",
            "derive_n4m_host_controller_specs",
            "build_execution_plan",
            "bind_training_losses_to_execution_plan",
            "execute_execution_plan_phase",
            "execute_execution_plan_phase_with_envelope",
            "observation_to_sample_aggregation",
            "sample_regression_scoring",
            "host_hpo_search_sequential",
            "host_hpo_search_parallel_workers",
            "host_hpo_search_parallel_pruning",
            "host_hpo_checkpoint_recovery",
            "fold_set_fingerprint",
            "target_missing_exclusion",
            "process_local_implementation_registry",
            "loss_execution_attestation",
            "structured_error_descriptors"
        ],
        "shared": {
            "fold_set_fixture_fingerprint": SHARED_FOLD_SET_FINGERPRINT
        },
        "python_exports": [
            "version",
            "contract_manifest_json",
            "validate_graph_json",
            "validate_campaign_json",
            "validate_controller_manifest_json",
            "validate_controller_manifest_list_json",
            "derive_controller_manifest_json",
            "derive_controller_manifest_list_json",
            "n4m_host_controller_specs_json",
            "validate_pipeline_dsl_json",
            "validate_execution_plan_json",
            "validate_execution_bundle_json",
            "validate_fold_set_json",
            "fold_set_fingerprint_json",
            "compile_pipeline_dsl_graph_json",
            "compile_pipeline_dsl_artifact_json",
            "compile_pipeline_dsl_artifact_with_controllers_json",
            "build_execution_plan_json"
        ],
        "wasm_exports": [
            "dag_ml_version",
            "contract_manifest_json",
            "validate_graph_json",
            "validate_campaign_json",
            "validate_controller_manifest_json",
            "validate_controller_manifest_list_json",
            "derive_controller_manifest_json",
            "derive_controller_manifest_list_json",
            "n4m_host_controller_specs_json",
            "n4m_terminal_procedure_refs_json",
            "validate_pipeline_dsl_json",
            "validate_execution_plan_json",
            "validate_execution_bundle_json",
            "validate_fold_set_json",
            "fold_set_fingerprint_json",
            "compile_pipeline_dsl_graph_json",
            "compile_pipeline_dsl_artifact_json",
            "compile_pipeline_dsl_artifact_with_controllers_json",
            "build_execution_plan_json",
            "build_explicit_phase_plan_json",
            "build_execution_plan_with_training_losses_json",
            "kfold_split_json",
            "group_kfold_split_json",
            "stratified_kfold_split_json",
            "exclude_target_missing_json",
            "select_candidates_json",
            "select_portable_output_json",
            "select_stacking_producers_json",
            "select_stacking_fold_json",
            "stacking_fold_weights_json",
            "validate_initial_full_refit_package_json",
            "validate_initial_full_refit_procedure_record_json",
            "initial_full_refit_predict_envelope_json",
            "execute_initial_full_refit_json",
            "replay_initial_full_refit_json",
            "align_named_source_rows_json",
            "LocalImplementationRegistry",
            "loss_execution_attestation_json",
            "execute_campaign_phase_json",
            "execute_execution_plan_phase_json",
            "execute_execution_plan_phase_with_envelope_json",
            "execute_single_holdout_bank_json",
            "aggregate_observation_predictions_json",
            "score_regression_prediction_block_json",
            "score_regression_prediction_block_with_profile_json",
            "host_hpo_search_json",
            "host_hpo_search_parallel_json",
            "host_hpo_evaluate_worker_fold_json",
            "host_hpo_evaluate_worker_task_json",
            "recover_host_hpo_checkpoint_json"
        ]
    })
}

fn js_serde_error(error: serde_json::Error) -> JsValue {
    js_core_error(CoreDagMlError::Serialization(error))
}

fn js_core_error(error: CoreDagMlError) -> JsValue {
    let payload = error
        .descriptor_json()
        .unwrap_or_else(|_| error.to_string());
    JsValue::from_str(&payload)
}

// ---------------------------------------------------------------------------
// In-browser execution: drive the SequentialScheduler with a JS controller.
// ---------------------------------------------------------------------------

/// A [`RuntimeController`] backed by a synchronous JavaScript callback.
///
/// `invoke` serializes the `NodeTask` to JSON, calls
/// `js_invoke(controller_id, task_json, exact_seed)` and parses the returned
/// `NodeResult` JSON. `exact_seed` is a decimal string (or `null`) because a JS
/// number cannot losslessly represent every native `u64`. The host (JS)
/// resolves feature matrices and fitted models out-of-band — the core never
/// sees them.
struct JsRuntimeController {
    id: ControllerId,
    js_invoke: js_sys::Function,
}

// SAFETY: wasm32 is single-threaded and `SequentialScheduler` never moves the
// controller across threads; the held `js_sys::Function` is only ever called on
// the same (only) thread. Mirrors the `CAbiRuntimeController` precedent in
// `dag-ml-capi`.
unsafe impl Send for JsRuntimeController {}
unsafe impl Sync for JsRuntimeController {}

impl RuntimeController for JsRuntimeController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> CoreResult<NodeResult> {
        let task_json = serde_json::to_string(task).map_err(CoreDagMlError::Serialization)?;
        let exact_seed = task
            .seed
            .map(|seed| JsValue::from_str(&seed.to_string()))
            .unwrap_or(JsValue::NULL);
        let returned = self
            .js_invoke
            .call3(
                &JsValue::NULL,
                &JsValue::from_str(self.id.as_str()),
                &JsValue::from_str(&task_json),
                &exact_seed,
            )
            .map_err(|err| {
                CoreDagMlError::RuntimeValidation(format!(
                    "JS controller `{}` threw: {}",
                    self.id,
                    crate::js_text::js_failure_text(&err)
                ))
            })?;
        let result_json = callback_utf16_string(&returned)
            .map_err(|()| {
                CoreDagMlError::RuntimeValidation(
                    "JS controller NodeResult is not valid UTF-16".into(),
                )
            })?
            .ok_or_else(|| {
                CoreDagMlError::RuntimeValidation(format!(
                    "JS controller `{}` must return a NodeResult JSON string",
                    self.id
                ))
            })?;
        let mut result: NodeResult = deserialize_external_contract(
            &result_json,
            "JS controller NodeResult",
            CoreDagMlError::RuntimeValidation,
        )?;
        if let Some(returned_seed) = result.lineage.seed {
            if Some(returned_seed) != task.seed {
                return Err(CoreDagMlError::RuntimeValidation(format!(
                    "JS controller `{}` returned lineage seed {returned_seed}, expected {:?}; use the exact-seed callback argument or return null for bridge injection",
                    self.id, task.seed
                )));
            }
        } else {
            result.lineage.seed = task.seed;
        }
        Ok(result)
    }

    fn invoke_split(
        &self,
        task: &dag_ml_core::SplitControllerTask,
        _data_provider: &dyn dag_ml_core::RuntimeDataProvider,
    ) -> CoreResult<dag_ml_core::SplitControllerResult> {
        self.invoke_contract(task, "split controller result")
    }

    fn export_artifact_payload(&self, artifact_id: &ArtifactId) -> CoreResult<Option<Vec<u8>>> {
        let task = PortableArtifactBridgeTask::ExportArtifactPayload {
            schema_version: PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
            artifact_id: artifact_id.clone(),
        };
        match self.invoke_portable(&task)? {
            PortableArtifactBridgeResult::ExportedArtifactPayload {
                schema_version: 1,
                payload,
            } if !payload.is_empty() => Ok(Some(payload)),
            _ => Err(CoreDagMlError::RuntimeValidation(
                "JS controller returned invalid portable artifact export response".into(),
            )),
        }
    }

    fn hydrate_artifact_payload(
        &self,
        request: &ArtifactMaterializationRequest,
        payload: &[u8],
    ) -> CoreResult<HandleRef> {
        let task = PortableArtifactBridgeTask::HydrateArtifactPayload {
            schema_version: PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
            request: Box::new(request.clone()),
            payload: payload.to_vec(),
        };
        match self.invoke_portable(&task)? {
            PortableArtifactBridgeResult::HydratedArtifactPayload {
                schema_version: 1,
                handle,
            } if handle.owner_controller == self.id && handle.handle != 0 => Ok(handle),
            _ => Err(CoreDagMlError::RuntimeValidation(
                "JS controller returned invalid portable artifact hydration response".into(),
            )),
        }
    }

    fn release_hydrated_artifact_payload(&self, handle: &HandleRef) -> CoreResult<()> {
        let task = PortableArtifactBridgeTask::ReleaseHydratedArtifactPayload {
            schema_version: PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
            handle: handle.clone(),
        };
        match self.invoke_portable(&task)? {
            PortableArtifactBridgeResult::ReleasedHydratedArtifactPayload { schema_version: 1 } => {
                Ok(())
            }
            _ => Err(CoreDagMlError::RuntimeValidation(
                "JS controller returned invalid portable artifact release response".into(),
            )),
        }
    }
}

impl JsRuntimeController {
    fn invoke_portable(
        &self,
        task: &PortableArtifactBridgeTask,
    ) -> CoreResult<PortableArtifactBridgeResult> {
        self.invoke_contract(task, "portable artifact result")
    }

    /// One non-node JSON task through the same callback, with a strict result.
    fn invoke_contract<T: serde::Serialize, R: serde::de::DeserializeOwned + serde::Serialize>(
        &self,
        task: &T,
        label: &str,
    ) -> CoreResult<R> {
        let task_json = serde_json::to_string(task).map_err(CoreDagMlError::Serialization)?;
        let returned = self
            .js_invoke
            .call3(
                &JsValue::NULL,
                &JsValue::from_str(self.id.as_str()),
                &JsValue::from_str(&task_json),
                &JsValue::NULL,
            )
            .map_err(|error| {
                CoreDagMlError::RuntimeValidation(format!(
                    "JS controller `{}` rejected the {label} task: {}",
                    self.id,
                    crate::js_text::js_failure_text(&error)
                ))
            })?;
        let result_json = callback_utf16_string(&returned)
            .map_err(|()| {
                CoreDagMlError::RuntimeValidation(format!("{label} is not valid UTF-16"))
            })?
            .ok_or_else(|| {
                CoreDagMlError::RuntimeValidation(format!(
                    "JS controller must return a {label} JSON string"
                ))
            })?;
        deserialize_external_contract(&result_json, label, CoreDagMlError::RuntimeValidation)
    }
}

fn parse_phase(phase: &str) -> Result<Phase, JsValue> {
    match phase {
        "FIT_CV" => Ok(Phase::FitCv),
        "SELECT" => Ok(Phase::Select),
        "REFIT" => Ok(Phase::Refit),
        "PREDICT" => Ok(Phase::Predict),
        "EXPLAIN" => Ok(Phase::Explain),
        other => Err(JsValue::from_str(&format!("unknown phase `{other}`"))),
    }
}

fn execute_plan_phase(
    plan: &ExecutionPlan,
    trusted_manifests: &ControllerRegistry,
    run_id: &str,
    root_seed: u64,
    phase: Phase,
    js_invoke: &js_sys::Function,
) -> CoreResult<Vec<NodeResult>> {
    validate_runtime_controller_manifests(plan, trusted_manifests)?;
    let mut controllers = RuntimeControllerRegistry::new();
    for manifest in plan.controller_manifests.values() {
        controllers.register(Box::new(JsRuntimeController {
            id: manifest.controller_id.clone(),
            js_invoke: js_invoke.clone(),
        }))?;
    }

    let run = RunId::new(run_id)?;
    let mut ctx = RunContext::new(run, Some(root_seed));
    SequentialScheduler.execute_campaign_phase(plan, &controllers, &mut ctx, phase)
}

/// Execute one phase of a campaign with the in-process [`SequentialScheduler`],
/// invoking host operators through the supplied JS callback.
///
/// - `graph_json` / `campaign_json` / `controller_manifests_json`: the same
///   inputs as [`build_execution_plan_json`]. The campaign's
///   `split_invocation.fold_set` drives the FIT_CV fold loop.
/// - `js_invoke`: `(controllerId: string, taskJson: string, exactSeed: string | null)
///   => nodeResultJson: string`, **synchronous** (no `await` across this boundary).
///   A callback may return `lineage.seed: null`; the bridge injects the native
///   `u64` from the task before scheduler validation.
///
/// Returns the phase's `Vec<NodeResult>` as JSON (predictions + lineage).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn execute_campaign_phase_json(
    plan_id: &js_sys::JsString,
    graph_json: &js_sys::JsString,
    campaign_json: &js_sys::JsString,
    controller_manifests_json: &js_sys::JsString,
    run_id: &js_sys::JsString,
    root_seed: u32,
    phase: &js_sys::JsString,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let plan_id = crate::js_text::text_argument(plan_id, "plan_id")?;
    let graph_json = crate::js_text::text_argument(graph_json, "graph_json")?;
    let campaign_json = crate::js_text::text_argument(campaign_json, "campaign_json")?;
    let controller_manifests_json =
        crate::js_text::text_argument(controller_manifests_json, "controller_manifests_json")?;
    let run_id = crate::js_text::text_argument(run_id, "run_id")?;
    let phase = crate::js_text::text_argument(phase, "phase")?;
    execute_campaign_phase_json_impl(
        &plan_id,
        &graph_json,
        &campaign_json,
        &controller_manifests_json,
        &run_id,
        root_seed,
        &phase,
        js_invoke,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_campaign_phase_json_impl(
    plan_id: &str,
    graph_json: &str,
    campaign_json: &str,
    controller_manifests_json: &str,
    run_id: &str,
    root_seed: u32,
    phase: &str,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let graph = parse_and_validate::<GraphSpec>(graph_json, GraphSpec::validate)?;
    let campaign = parse_and_validate::<CampaignSpec>(campaign_json, CampaignSpec::validate)?;
    let registry = controller_registry_from_json(controller_manifests_json)?;
    let plan = build_execution_plan(plan_id.to_string(), graph, campaign, &registry)
        .map_err(js_core_error)?;

    let phase = parse_phase(phase)?;
    let results = execute_plan_phase(
        &plan,
        &registry,
        run_id,
        u64::from(root_seed),
        phase,
        js_invoke,
    )
    .map_err(js_core_error)?;
    serde_json::to_string(&results).map_err(js_serde_error)
}

/// Execute one phase from a previously built and validated execution plan.
///
/// Unlike [`execute_campaign_phase_json`], this preserves native training-loss
/// roles already lowered into `NodePlan.training_losses`. Every embedded
/// controller manifest must exactly match the independently supplied trusted
/// runtime registry before any callback is dispatched.
#[wasm_bindgen]
pub fn execute_execution_plan_phase_json(
    execution_plan_json: &js_sys::JsString,
    trusted_controller_manifests_json: &js_sys::JsString,
    run_id: &js_sys::JsString,
    root_seed: u32,
    phase: &js_sys::JsString,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let execution_plan_json =
        crate::js_text::text_argument(execution_plan_json, "execution_plan_json")?;
    let trusted_controller_manifests_json = crate::js_text::text_argument(
        trusted_controller_manifests_json,
        "trusted_controller_manifests_json",
    )?;
    let run_id = crate::js_text::text_argument(run_id, "run_id")?;
    let phase = crate::js_text::text_argument(phase, "phase")?;
    execute_execution_plan_phase_json_impl(
        &execution_plan_json,
        &trusted_controller_manifests_json,
        &run_id,
        root_seed,
        &phase,
        js_invoke,
    )
}

fn execute_execution_plan_phase_json_impl(
    execution_plan_json: &str,
    trusted_controller_manifests_json: &str,
    run_id: &str,
    root_seed: u32,
    phase: &str,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let plan = ExecutionPlan::from_json(execution_plan_json).map_err(js_core_error)?;
    let trusted_manifests = controller_registry_from_json(trusted_controller_manifests_json)?;
    let phase = parse_phase(phase)?;
    let results = execute_plan_phase(
        &plan,
        &trusted_manifests,
        run_id,
        u64::from(root_seed),
        phase,
        js_invoke,
    )
    .map_err(js_core_error)?;
    serde_json::to_string(&results).map_err(js_serde_error)
}

/// Full-width seed variant for JavaScript hosts. Pass an exact decimal u64 string.
#[wasm_bindgen]
pub fn execute_execution_plan_phase_u64_json(
    execution_plan_json: &js_sys::JsString,
    trusted_controller_manifests_json: &js_sys::JsString,
    run_id: &js_sys::JsString,
    root_seed: &js_sys::JsString,
    phase: &js_sys::JsString,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let execution_plan_json =
        crate::js_text::text_argument(execution_plan_json, "execution_plan_json")?;
    let trusted_controller_manifests_json = crate::js_text::text_argument(
        trusted_controller_manifests_json,
        "trusted_controller_manifests_json",
    )?;
    let run_id = crate::js_text::text_argument(run_id, "run_id")?;
    let root_seed = crate::js_text::text_argument(root_seed, "root_seed")?;
    let phase = crate::js_text::text_argument(phase, "phase")?;
    execute_execution_plan_phase_u64_json_impl(
        &execution_plan_json,
        &trusted_controller_manifests_json,
        &run_id,
        &root_seed,
        &phase,
        js_invoke,
    )
}

fn execute_execution_plan_phase_u64_json_impl(
    execution_plan_json: &str,
    trusted_controller_manifests_json: &str,
    run_id: &str,
    root_seed: &str,
    phase: &str,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let seed = root_seed
        .parse::<u64>()
        .map_err(|_| JsValue::from_str("root_seed must be an exact decimal u64"))?;
    let plan = ExecutionPlan::from_json(execution_plan_json).map_err(js_core_error)?;
    let trusted = controller_registry_from_json(trusted_controller_manifests_json)?;
    let results = execute_plan_phase(
        &plan,
        &trusted,
        run_id,
        seed,
        parse_phase(phase)?,
        js_invoke,
    )
    .map_err(js_core_error)?;
    serde_json::to_string(&results).map_err(js_serde_error)
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn execute_campaign_phase_u64_json(
    plan_id: &js_sys::JsString,
    graph_json: &js_sys::JsString,
    campaign_json: &js_sys::JsString,
    controller_manifests_json: &js_sys::JsString,
    run_id: &js_sys::JsString,
    root_seed: &js_sys::JsString,
    phase: &js_sys::JsString,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let plan_id = crate::js_text::text_argument(plan_id, "plan_id")?;
    let graph_json = crate::js_text::text_argument(graph_json, "graph_json")?;
    let campaign_json = crate::js_text::text_argument(campaign_json, "campaign_json")?;
    let controller_manifests_json =
        crate::js_text::text_argument(controller_manifests_json, "controller_manifests_json")?;
    let run_id = crate::js_text::text_argument(run_id, "run_id")?;
    let root_seed = crate::js_text::text_argument(root_seed, "root_seed")?;
    let phase = crate::js_text::text_argument(phase, "phase")?;
    execute_campaign_phase_u64_json_impl(
        &plan_id,
        &graph_json,
        &campaign_json,
        &controller_manifests_json,
        &run_id,
        &root_seed,
        &phase,
        js_invoke,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_campaign_phase_u64_json_impl(
    plan_id: &str,
    graph_json: &str,
    campaign_json: &str,
    controller_manifests_json: &str,
    run_id: &str,
    root_seed: &str,
    phase: &str,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let graph = parse_and_validate::<GraphSpec>(graph_json, GraphSpec::validate)?;
    let campaign = parse_and_validate::<CampaignSpec>(campaign_json, CampaignSpec::validate)?;
    let registry = controller_registry_from_json(controller_manifests_json)?;
    let plan = build_execution_plan(plan_id.to_string(), graph, campaign, &registry)
        .map_err(js_core_error)?;
    execute_execution_plan_phase_u64_json_impl(
        &serde_json::to_string(&plan).map_err(js_serde_error)?,
        controller_manifests_json,
        run_id,
        root_seed,
        phase,
        js_invoke,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_phase_plan_binding_plans_the_typed_dsl_text() {
        // The binding reads the DSL text itself: integer-valued doubles and the
        // signed zero keep their typing, and the plan equals the core planner's.
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../examples/fixtures/training/explicit_phase_chart_recipe.v1.json"
        ))
        .unwrap();
        let text = |key: &str| fixture[key].to_string();
        let plan_json = build_explicit_phase_plan_json_impl(
            fixture["dsl_json"].as_str().unwrap(),
            &text("envelope"),
            &text("controller_manifests"),
            "REFIT",
            Some(&text("training_sample_ids")),
        )
        .unwrap();
        assert!(plan_json.contains(r#""probabilities":[0.1,0.0,1.0,-0.0]"#));
        let registry = controller_registry_from_json(&text("controller_manifests")).unwrap();
        let ids: Vec<SampleId> =
            serde_json::from_value(fixture["training_sample_ids"].clone()).unwrap();
        let expected = dag_ml_core::build_explicit_phase_plan(
            &parse_pipeline_dsl_json(fixture["dsl_json"].as_str().unwrap().as_bytes()).unwrap(),
            &serde_json::from_value(fixture["envelope"].clone()).unwrap(),
            &registry,
            Phase::Refit,
            Some(&ids),
        )
        .unwrap();
        assert_eq!(plan_json, serde_json::to_string(&expected).unwrap());
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .iter()
            .any(|name| name == "build_explicit_phase_plan_json"));
    }

    #[test]
    fn procedure_record_binding_validates_the_shared_fixture() {
        // Native tests cannot build a `JsValue` error; refusals of the same
        // core entry point are covered by the C ABI, CLI and core tests.
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../examples/fixtures/training/initial_full_refit_procedure_record.v1.json"
        ))
        .unwrap();
        let section = |key: &str| fixture[key].to_string();
        validate_initial_full_refit_procedure_record_json_impl(&section("record"), None, None)
            .unwrap();
        validate_initial_full_refit_procedure_record_json_impl(
            &section("record"),
            Some(&section("package")),
            Some(&section("reproduction")),
        )
        .unwrap();
        let chart = &fixture["procedure_only"];
        validate_initial_full_refit_procedure_record_json_impl(
            &chart["record"].to_string(),
            Some(&chart["package"].to_string()),
            Some(&chart["reproduction"].to_string()),
        )
        .unwrap();
        let exports = &contract_manifest()["wasm_exports"];
        for name in [
            "validate_initial_full_refit_procedure_record_json",
            "n4m_terminal_procedure_refs_json",
        ] {
            assert!(exports
                .as_array()
                .unwrap()
                .contains(&serde_json::json!(name)));
        }
    }

    #[test]
    fn group_kfold_binding_keeps_repeated_groups_disjoint_and_complete() {
        let groups = serde_json::json!({
            "sample:1": "group:A", "sample:2": "group:A", "sample:3": "group:A",
            "sample:4": "group:B", "sample:5": "group:C", "sample:6": "group:C"
        });
        let json = group_kfold_split_json_impl(
            "{\"n_splits\":3}",
            r#"["sample:1","sample:2","sample:3","sample:4","sample:5","sample:6"]"#,
            &groups.to_string(),
            "outer",
            None,
        )
        .expect("native group split");
        let folds: FoldSet = serde_json::from_str(&json).unwrap();
        folds.validate().unwrap();
        let mut validated = std::collections::BTreeSet::new();
        for fold in &folds.folds {
            let train_groups = fold
                .train_sample_ids
                .iter()
                .map(|id| &folds.sample_groups[id])
                .collect::<std::collections::BTreeSet<_>>();
            let val_groups = fold
                .validation_sample_ids
                .iter()
                .map(|id| &folds.sample_groups[id])
                .collect::<std::collections::BTreeSet<_>>();
            assert!(train_groups.is_disjoint(&val_groups));
            for id in &fold.validation_sample_ids {
                assert!(validated.insert(id));
            }
        }
        assert_eq!(validated.len(), 6);
        assert_eq!(folds.sample_groups.len(), 6);
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("group_kfold_split_json")));
    }

    #[test]
    fn group_kfold_binding_accepts_target_missing_without_group() {
        let json = group_kfold_split_json_impl(
            r#"{"n_splits":2}"#,
            r#"["s0","s1","missing"]"#,
            r#"{"s0":"g0","s1":"g1"}"#,
            "outer",
            Some(r#"["missing"]"#),
        )
        .expect("target-missing candidate needs no group");
        let folds: FoldSet = serde_json::from_str(&json).unwrap();
        let missing = SampleId::new("missing").unwrap();
        folds.validate().unwrap();
        assert_eq!(folds.target_missing_sample_ids, vec![missing.clone()]);
        assert_eq!(folds.sample_ids.len(), 2);
        assert!(!folds.sample_ids.contains(&missing));
        assert!(!folds.sample_groups.contains_key(&missing));
        for fold in &folds.folds {
            assert!(!fold.train_sample_ids.contains(&missing));
            assert!(!fold.validation_sample_ids.contains(&missing));
        }
    }

    #[test]
    fn splitters_declare_target_missing_samples_outside_cv() {
        let ids = r#"["s0","s1","s2","s3","s4","s5"]"#;
        let missing = Some(r#"["s2"]"#.to_string());
        let folds: FoldSet = serde_json::from_str(
            &kfold_split_json_impl(
                r#"{"n_splits":3,"seed":null}"#,
                ids,
                "outer",
                missing.as_deref(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            folds.target_missing_sample_ids,
            vec![SampleId::new("s2").unwrap()]
        );
        assert_eq!(folds.sample_ids.len(), 5);
        let legacy: FoldSet = serde_json::from_str(
            &kfold_split_json_impl(r#"{"n_splits":3,"seed":null}"#, ids, "outer", None).unwrap(),
        )
        .unwrap();
        let narrowed: FoldSet = serde_json::from_str(
            &exclude_target_missing_json_impl(
                &serde_json::to_string(&legacy).unwrap(),
                r#"["s2"]"#,
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            narrowed.target_missing_sample_ids,
            folds.target_missing_sample_ids
        );
        assert_eq!(narrowed.sample_ids, folds.sample_ids);
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("exclude_target_missing_json")));
    }

    #[test]
    fn derives_controller_manifest_json_for_wasm_surface() {
        let spec_json = r#"{
            "controller_id": "controller:nirs4all.model",
            "controller_version": "0.10.0",
            "operator_kind": "model",
            "priority": 20
        }"#;
        let manifest_json = derive_controller_manifest_json_impl(spec_json)
            .expect("host spec derives manifest JSON");
        validate_controller_manifest_json_impl(&manifest_json).expect("derived manifest validates");
        let manifest: ControllerManifest =
            serde_json::from_str(&manifest_json).expect("manifest JSON decodes");
        assert_eq!(manifest.controller_id.as_str(), "controller:nirs4all.model");
        assert_eq!(manifest.priority, 20);
    }

    #[test]
    fn derives_controller_manifest_list_json_for_wasm_surface() {
        let specs_json = r#"[
            {
                "controller_id": "controller:nirs4all.transform",
                "controller_version": "0.10.0",
                "operator_kind": "transform"
            },
            {
                "controller_id": "controller:nirs4all.model",
                "controller_version": "0.10.0",
                "operator_kind": "model"
            }
        ]"#;
        let manifests_json = derive_controller_manifest_list_json_impl(specs_json)
            .expect("host specs derive manifest list JSON");
        validate_controller_manifest_list_json_impl(&manifests_json)
            .expect("derived manifest list validates");
        let manifests: Vec<ControllerManifest> =
            serde_json::from_str(&manifests_json).expect("manifest list decodes");
        assert_eq!(manifests.len(), 2);

        let manifest = contract_manifest();
        assert!(manifest["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("derive_controller_manifest_json")));
        assert!(manifest["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("derive_controller_manifest_list_json")));
    }

    #[test]
    fn derives_n4m_role_controller_specs_for_wasm_surface() {
        let manifest_json = r#"{"abi": "2.13.0", "methods": [
            {"method_id": "models.pls.pls_regression", "roles": ["transformer", "regressor"], "node_kinds": ["model", "transform"]},
            {"method_id": "filters.y_outlier", "roles": ["sample_filter"], "node_kinds": ["exclude"]}
        ]}"#;
        let specs_json =
            n4m_host_controller_specs_json_impl(manifest_json).expect("n4m manifest derives specs");
        let manifests_json =
            derive_controller_manifest_list_json_impl(&specs_json).expect("specs derive manifests");
        let manifests: Vec<ControllerManifest> =
            serde_json::from_str(&manifests_json).expect("manifest list decodes");
        assert_eq!(
            manifests
                .iter()
                .map(|manifest| manifest.controller_id.as_str())
                .collect::<Vec<_>>(),
            vec![
                "controller:n4m.transformer",
                "controller:n4m.regressor",
                "controller:n4m.sample_filter",
                // The data-only native feature join is always derived.
                dag_ml_core::METHODS_FEATURE_JOIN_CONTROLLER,
            ]
        );
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("n4m_host_controller_specs_json")));
    }

    #[test]
    fn training_loss_role_list_rejects_positional_structs() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../examples/fixtures/criteria/javascript_local_implementations.v1.json"
        ))
        .unwrap();
        let role = fixture["training_loss_role"].clone();
        let valid = serde_json::to_string(&serde_json::json!([role.clone()])).unwrap();
        assert_eq!(training_loss_roles_from_json(&valid).unwrap().len(), 1);

        let positional = serde_json::json!([[
            role["schema_version"].clone(),
            role["node_id"].clone(),
            role.get("output_id")
                .cloned()
                .unwrap_or(serde_json::Value::Null),
            role["phases"].clone(),
            role["loss"].clone()
        ]]);
        assert!(training_loss_roles_from_json(&positional.to_string()).is_err());
    }

    #[test]
    fn initial_full_refit_package_predict_envelope_is_exposed() {
        let package =
            include_str!("../../dag-ml-core/tests/fixtures/initial_full_refit/package.json");
        validate_initial_full_refit_package_json_impl(package).unwrap();
        let parsed = InitialFullRefitPackage::from_json(package).unwrap();
        let heldout: dag_ml_core::SampleRelationSet =
            serde_json::from_value(serde_json::json!({"records": [{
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
        let request = PredictCohortConstructionRequest {
            role: dag_ml_core::PredictCohortRole::ExternalTest,
            relations: heldout,
            target_names: vec!["y".into()],
            data_content_fingerprint: "a".repeat(64),
            target_content_fingerprint: Some("b".repeat(64)),
        };
        let envelope_json = initial_full_refit_predict_envelope_json_impl(
            package,
            &serde_json::to_string(&request).unwrap(),
        )
        .unwrap();
        let envelope: dag_ml_core::ExternalDataPlanEnvelope =
            serde_json::from_str(&envelope_json).unwrap();
        assert_eq!(envelope.schema_version, 2);
        assert_eq!(envelope.predict_cohort, Some(cohort));
        assert_eq!(
            envelope.coordinator_relations,
            Some(parsed.training_relations)
        );
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!(
                "validate_initial_full_refit_package_json"
            )));
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!(
                "initial_full_refit_predict_envelope_json"
            )));
    }

    #[test]
    fn portable_package_output_requires_explicit_binding_id() {
        let package =
            include_str!("../../../examples/fixtures/training/portable_predictor_package.v1.json");
        let selected = select_portable_output_json_impl(package, "output:meta.final").unwrap();
        let selected: serde_json::Value = serde_json::from_str(&selected).unwrap();
        assert_eq!(
            selected["output_binding"]["binding_id"],
            "output:meta.final"
        );
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("select_portable_output_json")));
    }

    #[test]
    fn stacking_selection_uses_native_validation_scores() {
        let request = serde_json::json!({
            "producer_nodes": ["model:a", "model:b"], "select": "best", "metric": "rmse",
            "reports": [
                {"producer_node": "model:a", "partition": "validation", "fold_id": "fold:0",
                 "level": "sample", "row_count": 1, "target_width": 1, "metrics": {"rmse": 4.0}},
                {"producer_node": "model:b", "partition": "validation", "fold_id": "fold:0",
                 "level": "sample", "row_count": 1, "target_width": 1, "metrics": {"rmse": 2.0}}
            ]
        });
        let selected = select_stacking_producers_json_impl(&request.to_string()).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&selected).unwrap(),
            serde_json::json!(["model:b"])
        );
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("select_stacking_producers_json")));
    }

    #[test]
    fn stacking_fold_selection_uses_native_validation_scores() {
        let request = serde_json::json!({
            "producer_node": "model:a", "fold_ids": ["fold:0", "fold:1"], "metric": "rmse",
            "reports": [
                {"producer_node": "model:a", "partition": "validation", "fold_id": "fold:0",
                 "level": "sample", "row_count": 1, "target_width": 1, "metrics": {"rmse": 4.0}},
                {"producer_node": "model:a", "partition": "validation", "fold_id": "fold:1",
                 "level": "sample", "row_count": 1, "target_width": 1, "metrics": {"rmse": 2.0}}
            ]
        });
        let selected = select_stacking_fold_json_impl(&request.to_string()).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&selected).unwrap(),
            serde_json::json!("fold:1")
        );
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("select_stacking_fold_json")));
        let weights: Vec<f64> =
            serde_json::from_str(&stacking_fold_weights_json_impl(&request.to_string()).unwrap())
                .unwrap();
        assert_eq!(weights.len(), 2);
        assert!(weights[1] > weights[0]);
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("stacking_fold_weights_json")));
    }

    #[test]
    fn aligns_named_source_rows_for_browser_hosts() {
        let request = r#"{"sample_ids":["s1","s2"],"required_source_ids":["source_0"],"sources":[{"source_id":"source_0","sample_ids":["s2","s1"]}]}"#;
        let aligned: serde_json::Value =
            serde_json::from_str(&align_named_source_rows_json_impl(request).unwrap()).unwrap();
        assert_eq!(
            aligned["sources"][0]["row_indices"],
            serde_json::json!([1, 0])
        );
        assert!(contract_manifest()["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("align_named_source_rows_json")));
    }
}
