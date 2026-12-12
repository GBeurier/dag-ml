//! Browser/Node bindings for a no-splitter initial REFIT and later PREDICT replay.

use super::*;
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{
    attach_initial_refit_data_outputs, attach_initial_refit_node_timings,
    attach_initial_refit_procedure_record, execute_initial_full_refit_prediction,
    execute_initial_full_refit_with_procedure_references, procedure_paired_keys, ArtifactId,
    ArtifactLoadMode, ExplicitPhaseDataProvider, ExternalDataPlanEnvelope, HandleRef,
    InMemoryArtifactStore, InitialFullRefitExecutionInput, InitialRefitReplayInput,
    InitialRefitScheduler, ProcedureReferenceInput,
};

pub(super) fn controllers_for_plan(
    plan: &ExecutionPlan,
    js_invoke: &js_sys::Function,
) -> CoreResult<RuntimeControllerRegistry> {
    let mut controllers = RuntimeControllerRegistry::new();
    for manifest in plan.controller_manifests.values() {
        controllers.register(Box::new(JsRuntimeController {
            id: manifest.controller_id.clone(),
            js_invoke: js_invoke.clone(),
        }))?;
    }
    Ok(controllers)
}

/// Execute a no-splitter REFIT once and return the closed package and node evidence.
/// The synchronous JS callback owns host-sidecar operator state by artifact ID.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn execute_initial_full_refit_json(
    plan_json: &js_sys::JsString,
    trusted_controller_manifests_json: &js_sys::JsString,
    envelope_json: &js_sys::JsString,
    training_sample_ids_json: &js_sys::JsString,
    package_id: &js_sys::JsString,
    run_id: &js_sys::JsString,
    root_seed: &js_sys::JsString,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let plan_json = crate::js_text::text_argument(plan_json, "plan_json")?;
    let trusted_controller_manifests_json = crate::js_text::text_argument(
        trusted_controller_manifests_json,
        "trusted_controller_manifests_json",
    )?;
    let envelope_json = crate::js_text::text_argument(envelope_json, "envelope_json")?;
    let training_sample_ids_json =
        crate::js_text::text_argument(training_sample_ids_json, "training_sample_ids_json")?;
    let package_id = crate::js_text::text_argument(package_id, "package_id")?;
    let run_id = crate::js_text::text_argument(run_id, "run_id")?;
    let root_seed = crate::js_text::text_argument(root_seed, "root_seed")?;
    execute_initial_full_refit_json_impl(
        &plan_json,
        &trusted_controller_manifests_json,
        &envelope_json,
        &training_sample_ids_json,
        None,
        &package_id,
        &run_id,
        &root_seed,
        js_invoke,
    )
}

/// [`execute_initial_full_refit_json`] for a procedure-only plan whose chart
/// procedures bind input roles. `procedure_references_json` is the JSON object
/// of the role inputs by requirement key (`<node>.<port>`), each
/// `{envelope, sample_ids}`: the attested envelope (the identity of the exact
/// values) and the ordered rows. A row-paired (`labels`/`groups`) input must
/// hold exactly the training rows, in order, with their relations; a missing,
/// extra, reordered or unsupplied input is refused before dispatch.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn execute_initial_full_refit_with_procedure_references_json(
    plan_json: &js_sys::JsString,
    trusted_controller_manifests_json: &js_sys::JsString,
    envelope_json: &js_sys::JsString,
    training_sample_ids_json: &js_sys::JsString,
    procedure_references_json: &js_sys::JsString,
    package_id: &js_sys::JsString,
    run_id: &js_sys::JsString,
    root_seed: &js_sys::JsString,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let plan_json = crate::js_text::text_argument(plan_json, "plan_json")?;
    let trusted_controller_manifests_json = crate::js_text::text_argument(
        trusted_controller_manifests_json,
        "trusted_controller_manifests_json",
    )?;
    let envelope_json = crate::js_text::text_argument(envelope_json, "envelope_json")?;
    let training_sample_ids_json =
        crate::js_text::text_argument(training_sample_ids_json, "training_sample_ids_json")?;
    let procedure_references_json =
        crate::js_text::text_argument(procedure_references_json, "procedure_references_json")?;
    let package_id = crate::js_text::text_argument(package_id, "package_id")?;
    let run_id = crate::js_text::text_argument(run_id, "run_id")?;
    let root_seed = crate::js_text::text_argument(root_seed, "root_seed")?;
    execute_initial_full_refit_json_impl(
        &plan_json,
        &trusted_controller_manifests_json,
        &envelope_json,
        &training_sample_ids_json,
        Some(&procedure_references_json),
        &package_id,
        &run_id,
        &root_seed,
        js_invoke,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_initial_full_refit_json_impl(
    plan_json: &str,
    trusted_controller_manifests_json: &str,
    envelope_json: &str,
    training_sample_ids_json: &str,
    procedure_references_json: Option<&str>,
    package_id: &str,
    run_id: &str,
    root_seed: &str,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let plan = ExecutionPlan::from_json(plan_json).map_err(js_core_error)?;
    let trusted = controller_registry_from_json(trusted_controller_manifests_json)?;
    validate_runtime_controller_manifests(&plan, &trusted).map_err(js_core_error)?;
    let envelope: ExternalDataPlanEnvelope = deserialize_external_contract(
        envelope_json,
        "initial full-refit data envelope",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let ids: Vec<SampleId> = deserialize_external_contract(
        training_sample_ids_json,
        "initial full-refit training IDs",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let references: BTreeMap<String, ProcedureReferenceInput> = match procedure_references_json {
        Some(json) => deserialize_external_contract(
            json,
            "initial full-refit procedure role inputs",
            CoreDagMlError::CampaignValidation,
        )
        .map_err(js_core_error)?,
        None => BTreeMap::new(),
    };
    let owner = ControllerId::new("controller:data.provider").map_err(js_core_error)?;
    let provider = if procedure_references_json.is_some() {
        ExplicitPhaseDataProvider::with_procedure_role_inputs(
            owner,
            envelope.clone(),
            Some(ids.clone()),
            references.clone(),
            &procedure_paired_keys(&plan).map_err(js_core_error)?,
        )
    } else {
        ExplicitPhaseDataProvider::new(owner, envelope.clone(), Some(ids.clone()))
    }
    .map_err(js_core_error)?;
    let controllers = controllers_for_plan(&plan, js_invoke).map_err(js_core_error)?;
    let root_seed = root_seed.parse::<u64>().map_err(|_| {
        js_core_error(CoreDagMlError::CampaignValidation(
            "initial full-refit root seed must be a decimal u64 string".into(),
        ))
    })?;
    let execution = execute_initial_full_refit_with_procedure_references(
        InitialFullRefitExecutionInput {
            package_id: package_id.to_owned(),
            run_id: RunId::new(run_id).map_err(js_core_error)?,
            plan: &plan,
            training_envelope: &envelope,
            training_sample_ids: &ids,
            controllers: &controllers,
            data_provider: &provider,
            root_seed: Some(root_seed),
            resource_limits: None,
            scheduler: InitialRefitScheduler::Sequential,
        },
        &references,
    )
    .map_err(js_core_error)?;
    // JSON.parse rounds u64 values above 2^53. Expose exact package bytes
    // alongside the decoded object so JavaScript can replay a sealed package.
    let package_json = serde_json::to_string(&execution.package).map_err(js_serde_error)?;
    let outcome = attach_initial_refit_data_outputs(
        serde_json::json!({
            "initial_full_refit_package": execution.package,
            "initial_full_refit_package_json": package_json,
            "node_results": execution.results, "scores": execution.scores,
        }),
        &execution.data_outputs,
    )
    .and_then(|outcome| {
        attach_initial_refit_procedure_record(outcome, execution.procedure_record.as_ref())
    })
    .and_then(|outcome| attach_initial_refit_node_timings(outcome, &execution.node_timings))
    .map_err(js_core_error)?;
    serde_json::to_string(&with_procedure_record_json(
        outcome,
        execution.procedure_record.as_ref(),
    )?)
    .map_err(js_serde_error)
}

/// Add the exact `procedure_record_json` text next to `procedure_record`.
/// A JavaScript number keeps neither `-0.0` nor a double such as `1.0`, and
/// TCV1 types both, so the validator refuses `JSON.stringify` of the decoded
/// record. A host stores and validates this text instead, as for the package.
fn with_procedure_record_json(
    mut outcome: serde_json::Value,
    record: Option<&dag_ml_core::InitialRefitProcedureRecord>,
) -> Result<serde_json::Value, JsValue> {
    if let (Some(object), Some(record)) = (outcome.as_object_mut(), record) {
        let text = serde_json::to_string(record).map_err(js_serde_error)?;
        object.insert("procedure_record_json".into(), text.into());
    }
    Ok(outcome)
}

/// Replay selected package outputs on a fresh V2 cohort without training.
/// Raw native payloads are hydrated from the package; host sidecars use exact
/// caller-owned artifact handles registered for this invocation only.
#[wasm_bindgen]
pub fn replay_initial_full_refit_json(
    package_json: &js_sys::JsString,
    envelope_json: &js_sys::JsString,
    output_ids_json: &js_sys::JsString,
    artifact_handles_json: &js_sys::JsString,
    run_id: &js_sys::JsString,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let package_json = crate::js_text::text_argument(package_json, "package_json")?;
    let envelope_json = crate::js_text::text_argument(envelope_json, "envelope_json")?;
    let output_ids_json = crate::js_text::text_argument(output_ids_json, "output_ids_json")?;
    let artifact_handles_json =
        crate::js_text::text_argument(artifact_handles_json, "artifact_handles_json")?;
    let run_id = crate::js_text::text_argument(run_id, "run_id")?;
    replay_initial_full_refit_json_impl(
        &package_json,
        &envelope_json,
        &output_ids_json,
        &artifact_handles_json,
        &run_id,
        js_invoke,
    )
}

fn replay_initial_full_refit_json_impl(
    package_json: &str,
    envelope_json: &str,
    output_ids_json: &str,
    artifact_handles_json: &str,
    run_id: &str,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let package = InitialFullRefitPackage::from_json(package_json).map_err(js_core_error)?;
    let envelope: ExternalDataPlanEnvelope = deserialize_external_contract(
        envelope_json,
        "initial full-refit predict envelope",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let output_ids: Vec<String> = deserialize_external_contract(
        output_ids_json,
        "initial full-refit output IDs",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let handles: BTreeMap<ArtifactId, HandleRef> = deserialize_external_contract(
        artifact_handles_json,
        "initial full-refit sidecar handles",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let expected = package
        .artifacts
        .iter()
        .filter(|artifact| artifact.load_mode == ArtifactLoadMode::HostSidecar)
        .map(|artifact| &artifact.record.artifact.id)
        .collect::<BTreeSet<_>>();
    if handles.keys().collect::<BTreeSet<_>>() != expected {
        return Err(js_core_error(CoreDagMlError::RuntimeValidation(
            "initial full-refit handles must exactly cover host-sidecar artifacts".into(),
        )));
    }
    let provider = ExplicitPhaseDataProvider::new(
        ControllerId::new("controller:data.provider").map_err(js_core_error)?,
        envelope.clone(),
        None,
    )
    .map_err(js_core_error)?;
    let controllers =
        controllers_for_plan(&package.effective_plan, js_invoke).map_err(js_core_error)?;
    let mut store = InMemoryArtifactStore::new();
    for artifact in &package.artifacts {
        if artifact.load_mode == ArtifactLoadMode::HostSidecar {
            store
                .register(
                    &artifact.record,
                    handles[&artifact.record.artifact.id].clone(),
                )
                .map_err(js_core_error)?;
        }
    }
    let replay = execute_initial_full_refit_prediction(InitialRefitReplayInput {
        package: &package,
        envelope: &envelope,
        output_ids: &output_ids,
        run_id: RunId::new(run_id).map_err(js_core_error)?,
        controllers: &controllers,
        data_provider: &provider,
        artifact_store: &store,
    })
    .map_err(js_core_error)?;
    let outcome = attach_initial_refit_data_outputs(
        serde_json::json!({
            "replay_outcome": replay.outcome, "node_results": replay.results,
        }),
        &replay.data_outputs,
    )
    .map_err(js_core_error)?;
    serde_json::to_string(&outcome).map_err(js_serde_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refit_outcome_carries_the_exact_procedure_record_text() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../examples/fixtures/training/initial_full_refit_procedure_record.v1.json"
        ))
        .unwrap();
        for section in [&fixture, &fixture["procedure_only"]] {
            let record: dag_ml_core::InitialRefitProcedureRecord =
                serde_json::from_value(section["record"].clone()).unwrap();
            let outcome = with_procedure_record_json(serde_json::json!({}), Some(&record)).unwrap();
            let text = outcome["procedure_record_json"].as_str().unwrap();
            dag_ml_core::validate_initial_refit_procedure_record_json(
                text,
                Some(&section["package"].to_string()),
                None,
            )
            .unwrap();
        }
        let without = with_procedure_record_json(serde_json::json!({}), None).unwrap();
        assert!(without.get("procedure_record_json").is_none());
    }
}
