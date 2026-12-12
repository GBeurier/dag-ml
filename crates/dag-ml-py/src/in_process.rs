//! In-process campaign execution (Mechanism B).
//!
//! Unlike the rest of this crate (control-plane only: validate / compile / plan
//! JSON in, JSON out), this module *executes* a campaign through the existing
//! `dag-ml-core` runtime while calling BACK into Python for operator execution —
//! no subprocess. The data path is **identical** to the subprocess CLI
//! (`dag-ml-cli run-process-dsl-cv-refit-bundle`): the same envelope-based
//! [`InMemoryDataProvider`] produces the per-fold / per-partition `data_views`
//! (the `sample_ids`), so the host adapter's `run_node` self-fetches the same
//! X / y and the scores cannot diverge. An optional view callback can supply
//! scheduler-selected data views; training on those views remains gated until
//! the returned result attests the buffers consumed by the operator.
//!
//! The host wires an operator callback and, when requested, a view callback:
//!
//! * `op_callback(task_dict) -> result_dict` runs one [`NodeTask`] and returns a
//!   [`NodeResult`] (the same JSON contract the JSONL subprocess adapter uses).
//! * `view_callback({request, handle}) -> receipt` stores one selected host view.
//!
//! Every bridge crossing is a DIRECT serde<->`PyObject` conversion via the
//! `pythonize` crate (Rust value -> `pythonize` -> Python dict; and the returned
//! dict -> `depythonize` -> Rust value) — no intermediate JSON *string* step
//! (`json.dumps` / `json.loads`). `pythonize` walks the same serde data model as
//! `serde_json`, so the dict the callback receives is structurally identical to
//! the JSONL frame the subprocess adapter would see; only the per-NodeTask string
//! serialization overhead is removed. A Python callback panic is contained with
//! [`std::panic::catch_unwind`] so it surfaces as a structured [`DagMlError`]
//! instead of unwinding across the FFI boundary; a Python *exception* is
//! propagated as [`DagMlError::RuntimeValidation`] carrying the message text.
//!
//! The phase sequence mirrors the CLI's `build_bundle_from_cv_then_captured_refit`
//! exactly: native variant SELECT (when the plan is multi-variant and unpinned)
//! -> FIT_CV -> REFIT in ONE [`RunContext`] -> cross-fold OOF scoring -> the
//! native [`dag_ml_core::ScoreSet`]. That is what the host maps into a `RunResult`, so the
//! returned `scores` is byte-identical to the bundle's `scores` the subprocess
//! path reads back.

use std::collections::BTreeMap;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, MutexGuard};

use pyo3::prelude::*;
use pyo3::types::PyAnyMethods;
use pythonize::{depythonize, pythonize};

use dag_ml_core::{
    build_execution_bundle, build_execution_plan, build_explicit_phase_plan,
    compile_operator_variant_models, compile_pipeline_dsl_with_generation_and_controller_registry,
    enumerate_operator_variants, execute_terminal_prediction, fan_out_data_aware_branches,
    parse_pipeline_dsl_json, plan_oof_partition_mode, pruned_plan_for_operator_models,
    select_best_operator_variant_outcome_from_models, select_best_variant_outcome_by_cv,
    validate_terminal_prediction_preflight, AggregationControllerResult, AggregationControllerTask,
    ArtifactMaterializationRequest, AttestedDataView, BundleId, ControllerId, ControllerRegistry,
    DagMlError as CoreDagMlError, DataBinding, DataMaterializationRequest, DataProviderViewSpec,
    DataViewReceipt, DataViewRequest, ExecutionPlan, ExplicitPhaseDataProvider,
    ExternalDataPlanEnvelope, HandleKind, HandleRef, InMemoryArtifactStore, InMemoryDataProvider,
    NodeResult, NodeTask, OperatorVariantModel, Phase, PredictCohort, RegressionMetricKind,
    RegressionMetricReport, RunContext, RunId, RuntimeController, RuntimeControllerRegistry,
    RuntimeDataProvider, SampleId, SampleRelationSet, SequentialScheduler,
    TerminalPredictionReplay, TerminalPredictionSelector, TrainingDataIdentity,
    TrainingLossRoleReference, TrainingResourceLimits, VariantId, VariantValidationPredictions,
};

use crate::{py_core_error, py_serde_error};

/// Execute exactly one concrete REFIT or PREDICT phase through the Rust
/// scheduler. This does not select variants, invent folds, fit before PREDICT,
/// or claim a portable predictor package for host-managed artifacts.
#[pyfunction]
#[pyo3(signature = (dsl_json, envelope_json, controller_manifests_json, op_callback, phase, training_sample_ids=None, package_id=None, artifact_callback=None, view_callback=None, resource_limits_json=None, procedure_references_json=None))]
#[allow(clippy::too_many_arguments)] // Preserve the public PyO3 phase call while adding optional package capture.
pub fn execute_phase_in_process(
    py: Python<'_>,
    dsl_json: &str,
    envelope_json: &str,
    controller_manifests_json: &str,
    op_callback: Py<PyAny>,
    phase: &str,
    training_sample_ids: Option<Vec<String>>,
    package_id: Option<String>,
    artifact_callback: Option<Py<PyAny>>,
    view_callback: Option<Py<PyAny>>,
    resource_limits_json: Option<&str>,
    procedure_references_json: Option<&str>,
) -> PyResult<String> {
    let phase = match phase {
        "REFIT" => Phase::Refit,
        "PREDICT" => Phase::Predict,
        _ => {
            return Err(py_core_error(CoreDagMlError::CampaignValidation(
                "Explicit execution phase must be REFIT or PREDICT".into(),
            )))
        }
    };
    if !op_callback.bind(py).is_callable() {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "op_callback must be callable".into(),
        )));
    }
    if view_callback
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "view_callback must be callable".into(),
        )));
    }
    if package_id.is_some() && phase != Phase::Refit {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "initial full-refit package is only available for REFIT".into(),
        )));
    }
    let resource_limits = phase_resource_limits(resource_limits_json)?;
    let envelope: ExternalDataPlanEnvelope = dag_ml_core::canonical::deserialize_external_contract(
        envelope_json,
        "explicit phase data envelope",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(py_core_error)?;
    // Reference populations of chart procedure role ports, by requirement key;
    // only a captured REFIT package records them.
    let procedure_references: BTreeMap<String, dag_ml_core::ProcedureReferenceInput> =
        match procedure_references_json {
            Some(json) if package_id.is_some() => {
                dag_ml_core::canonical::deserialize_external_contract(
                    json,
                    "procedure reference inputs",
                    CoreDagMlError::CampaignValidation,
                )
                .map_err(py_core_error)?
            }
            Some(_) => {
                return Err(py_core_error(CoreDagMlError::RuntimeValidation(
                    "procedure reference inputs require a REFIT package capture (package_id)"
                        .into(),
                )))
            }
            None => BTreeMap::new(),
        };
    envelope.validate().map_err(py_core_error)?;
    if phase == Phase::Predict {
        dag_ml_core::require_terminal_predict_cohort(&envelope).map_err(py_core_error)?;
    }
    let training_sample_ids = match (phase, training_sample_ids) {
        (Phase::Refit, Some(ids)) => {
            let ids = ids.into_iter().map(dag_ml_core::SampleId::new)
                .collect::<dag_ml_core::Result<Vec<_>>>().map_err(py_core_error)?;
            Some(ids)
        }
        (Phase::Refit, None) => return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "REFIT requires explicit training_sample_ids; relation canonical ordering is not row ordering".into()
        ))),
        (Phase::Predict, Some(_)) => return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "PREDICT must not supply training_sample_ids".into()
        ))),
        _ => None,
    };
    let dsl = parse_pipeline_dsl_json(dsl_json.as_bytes()).map_err(py_core_error)?;
    let manifests: Vec<dag_ml_core::ControllerManifest> =
        crate::strict_json_input(controller_manifests_json).map_err(py_serde_error)?;
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).map_err(py_core_error)?;
    }
    let plan = build_explicit_phase_plan(
        &dsl,
        &envelope,
        &registry,
        phase,
        training_sample_ids.as_deref(),
    )
    .map_err(py_core_error)?;
    let provider = ExplicitPhaseDataProvider::with_procedure_role_inputs(
        ControllerId::new("controller:data.provider").map_err(py_core_error)?,
        envelope.clone(),
        training_sample_ids.clone(),
        procedure_references.clone(),
        &dag_ml_core::procedure_paired_keys(&plan).map_err(py_core_error)?,
    )
    .map_err(py_core_error)?;
    let provider: Box<dyn RuntimeDataProvider> = match view_callback {
        Some(callback) => Box::new(PyViewDataProvider {
            inner: provider,
            callback,
            receipts: Arc::new(Mutex::new(BTreeMap::new())),
        }),
        None => Box::new(provider),
    };
    if artifact_callback
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "artifact_callback must be callable".into(),
        )));
    }
    let controllers = build_runtime_controllers_with_artifact_callback(
        py,
        &plan,
        &op_callback,
        artifact_callback.as_ref(),
    )
    .map_err(py_core_error)?;
    let run_id = RunId::new(format!("run:{}:{}:in-process", dsl.id, phase.as_str()))
        .map_err(py_core_error)?;
    if let Some(package_id) = package_id {
        let execution = dag_ml_core::execute_initial_full_refit_with_procedure_references(
            dag_ml_core::InitialFullRefitExecutionInput {
                package_id,
                run_id,
                plan: &plan,
                training_envelope: &envelope,
                training_sample_ids: training_sample_ids.as_deref().ok_or_else(|| {
                    py_core_error(CoreDagMlError::RuntimeValidation(
                        "REFIT package requires training ids".into(),
                    ))
                })?,
                controllers: &controllers,
                data_provider: provider.as_ref(),
                root_seed: plan.campaign.root_seed,
                resource_limits: resource_limits.clone(),
                scheduler: dag_ml_core::InitialRefitScheduler::Sequential,
            },
            &procedure_references,
        )
        .map_err(py_core_error)?;
        let outcome = dag_ml_core::attach_initial_refit_data_outputs(
            serde_json::json!({
                "node_results": execution.results, "phase": phase,
                "effective_plan": plan, "initial_full_refit_package": execution.package,
                "scores": execution.scores,
            }),
            &execution.data_outputs,
        )
        .and_then(|outcome| {
            dag_ml_core::attach_initial_refit_procedure_record(
                outcome,
                execution.procedure_record.as_ref(),
            )
        })
        .and_then(|outcome| {
            dag_ml_core::attach_initial_refit_node_timings(outcome, &execution.node_timings)
        })
        .map_err(py_core_error)?;
        return serde_json::to_string(&outcome).map_err(py_serde_error);
    }
    let mut context = RunContext::new(run_id, plan.campaign.root_seed);
    context.resource_limits = resource_limits;
    let results = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            provider.as_ref(),
            &mut context,
            phase,
        )
        .map_err(py_core_error)?;
    let scores = context.build_score_set(plan.id.clone(), None);
    serde_json::to_string(&serde_json::json!({"node_results": results, "scores": scores, "phase": phase, "effective_plan": plan})).map_err(py_serde_error)
}

/// Replay a separately attested PREDICT cohort from a no-CV REFIT package.
/// The host supplies only invocation-local handles for the package's exact
/// artifact IDs; the core checks their metadata before invoking any operator.
#[pyfunction]
#[pyo3(signature = (package_json, envelope_json, op_callback, artifact_handles_json, output_ids_json, run_id, artifact_callback=None, procedure_references_json=None))]
#[allow(clippy::too_many_arguments)] // Keep the public replay call compatible while adding an optional Raw bridge.
pub fn replay_initial_full_refit_in_process(
    py: Python<'_>,
    package_json: &str,
    envelope_json: &str,
    op_callback: Py<PyAny>,
    artifact_handles_json: &str,
    output_ids_json: &str,
    run_id: &str,
    artifact_callback: Option<Py<PyAny>>,
    procedure_references_json: Option<&str>,
) -> PyResult<String> {
    if !op_callback.bind(py).is_callable() {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "op_callback must be callable".into(),
        )));
    }
    if artifact_callback
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "artifact_callback must be callable".into(),
        )));
    }
    let package =
        dag_ml_core::InitialFullRefitPackage::from_json(package_json).map_err(py_core_error)?;
    let envelope: ExternalDataPlanEnvelope = dag_ml_core::canonical::deserialize_external_contract(
        envelope_json,
        "initial full-refit replay envelope",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(py_core_error)?;
    let handles: BTreeMap<dag_ml_core::ArtifactId, HandleRef> =
        crate::strict_json_input(artifact_handles_json).map_err(py_serde_error)?;
    let output_ids: Vec<String> =
        crate::strict_json_input(output_ids_json).map_err(py_serde_error)?;
    let expected = package
        .artifacts
        .iter()
        .filter(|artifact| artifact.load_mode == dag_ml_core::ArtifactLoadMode::HostSidecar)
        .map(|artifact| &artifact.record.artifact.id)
        .collect::<std::collections::BTreeSet<_>>();
    if handles.keys().collect::<std::collections::BTreeSet<_>>() != expected {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "initial full-refit replay handles must exactly cover package host-sidecar artifacts"
                .into(),
        )));
    }
    // The recorded REFIT reference populations, re-bound by requirement key.
    let reference_envelopes: BTreeMap<String, ExternalDataPlanEnvelope> =
        match procedure_references_json {
            Some(json) => dag_ml_core::canonical::deserialize_external_contract(
                json,
                "procedure reference envelopes",
                CoreDagMlError::CampaignValidation,
            )
            .map_err(py_core_error)?,
            None => BTreeMap::new(),
        };
    let provider = ExplicitPhaseDataProvider::with_procedure_references(
        ControllerId::new("controller:data.provider").map_err(py_core_error)?,
        envelope.clone(),
        None,
        package
            .procedure_reference_inputs(&reference_envelopes)
            .map_err(py_core_error)?,
    )
    .map_err(py_core_error)?;
    let controllers = build_runtime_controllers_with_artifact_callback(
        py,
        &package.effective_plan,
        &op_callback,
        artifact_callback.as_ref(),
    )
    .map_err(py_core_error)?;
    let mut artifact_store = InMemoryArtifactStore::new();
    for artifact in &package.artifacts {
        if artifact.load_mode != dag_ml_core::ArtifactLoadMode::HostSidecar {
            continue;
        }
        artifact_store
            .register(
                &artifact.record,
                handles[&artifact.record.artifact.id].clone(),
            )
            .map_err(py_core_error)?;
    }
    let execution = dag_ml_core::execute_initial_full_refit_prediction_with_procedure_references(
        dag_ml_core::InitialRefitReplayInput {
            package: &package,
            envelope: &envelope,
            output_ids: &output_ids,
            run_id: RunId::new(run_id.to_owned()).map_err(py_core_error)?,
            controllers: &controllers,
            data_provider: &provider,
            artifact_store: &artifact_store,
        },
        &reference_envelopes,
    )
    .map_err(py_core_error)?;
    let outcome = dag_ml_core::attach_initial_refit_data_outputs(
        serde_json::json!({
            "replay_outcome": execution.outcome, "node_results": execution.results,
        }),
        &execution.data_outputs,
    )
    .map_err(py_core_error)?;
    serde_json::to_string(&outcome).map_err(py_serde_error)
}

/// Serialize a `dag-ml-core` value directly to a Python object with `pythonize`
/// (serde data model -> `PyObject`), skipping any JSON *string* step. The dict
/// the callback receives is structurally identical to `json.loads` of the value's
/// JSON, so the host `op_callback` (`node_runner.run_node`) sees the same shape it
/// always did.
fn to_py_object<T: serde::Serialize>(
    py: Python<'_>,
    value: &T,
) -> Result<Py<PyAny>, CoreDagMlError> {
    pythonize(py, value)
        .map(|bound| bound.unbind())
        .map_err(pythonize_error)
}

/// Deserialize a Python object returned by a callback directly into a
/// `dag-ml-core` value with `depythonize` (`PyObject` -> serde data model),
/// skipping any JSON *string* step.
fn from_py_object<T>(obj: &Bound<'_, PyAny>) -> Result<T, CoreDagMlError>
where
    T: serde::de::DeserializeOwned + serde::Serialize,
{
    validate_python_finiteness(obj, 0)?;
    let raw: serde_json::Value = depythonize(obj).map_err(pythonize_error)?;
    dag_ml_core::deserialize_external_value(
        raw,
        "in-process callback result",
        CoreDagMlError::RuntimeValidation,
    )
}

pub(crate) fn validate_python_finiteness(
    obj: &Bound<'_, PyAny>,
    depth: usize,
) -> Result<(), CoreDagMlError> {
    if depth > 128 {
        return Err(CoreDagMlError::RuntimeValidation(
            "Python callback result exceeds nesting limit".into(),
        ));
    }
    if obj.is_instance_of::<pyo3::types::PyFloat>() {
        let value: f64 = obj.extract().map_err(core_error_from_py)?;
        if !value.is_finite() {
            return Err(CoreDagMlError::RuntimeValidation(
                "Python callback returned a non-finite float".into(),
            ));
        }
    } else if let Ok(dict) = obj.cast::<pyo3::types::PyDict>() {
        for (key, value) in dict.iter() {
            validate_python_finiteness(&key, depth + 1)?;
            validate_python_finiteness(&value, depth + 1)?;
        }
    } else if let Ok(values) = obj.cast::<pyo3::types::PyList>() {
        for value in values.iter() {
            validate_python_finiteness(&value, depth + 1)?;
        }
    } else if let Ok(values) = obj.cast::<pyo3::types::PyTuple>() {
        for value in values.iter() {
            validate_python_finiteness(&value, depth + 1)?;
        }
    }
    Ok(())
}

/// Map a `pythonize`/`depythonize` conversion failure to a structured core error.
fn pythonize_error(err: pythonize::PythonizeError) -> CoreDagMlError {
    CoreDagMlError::RuntimeValidation(format!("in-process bridge conversion failed: {err}"))
}

/// Convert a Python exception into a structured core error carrying its message.
static PY_INTERRUPTS: std::sync::OnceLock<Mutex<BTreeMap<u64, PyErr>>> = std::sync::OnceLock::new();
static NEXT_PY_INTERRUPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
const PY_INTERRUPT_PREFIX: &str = "python interrupt token=";

pub(crate) fn take_python_interrupt(error: &CoreDagMlError) -> Option<PyErr> {
    let CoreDagMlError::RuntimeValidation(detail) = error else {
        return None;
    };
    let token = detail
        .strip_prefix(PY_INTERRUPT_PREFIX)?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    PY_INTERRUPTS.get()?.lock().ok()?.remove(&token)
}

fn core_error_from_py(err: PyErr) -> CoreDagMlError {
    Python::attach(|py| {
        let name = err
            .get_type(py)
            .name()
            .map(|name| name.to_string())
            .unwrap_or_else(|_| "PythonException".into());
        let detail = py
            .import("traceback")
            .and_then(|module| {
                module.call_method1(
                    "format_exception",
                    (err.get_type(py), err.value(py), err.traceback(py)),
                )
            })
            .and_then(|lines| lines.extract::<Vec<String>>())
            .map(|lines| lines.concat())
            .unwrap_or_else(|_| format!("{name}: {}", err.value(py)));
        if err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py)
            || err.is_instance_of::<pyo3::exceptions::PySystemExit>(py)
        {
            let token = NEXT_PY_INTERRUPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            PY_INTERRUPTS
                .get_or_init(Mutex::default)
                .lock()
                .expect("Python interrupt registry")
                .insert(token, err);
            return CoreDagMlError::RuntimeValidation(format!(
                "{PY_INTERRUPT_PREFIX}{token} {detail}"
            ));
        }
        CoreDagMlError::RuntimeValidation(format!("python callback raised {name}: {detail}"))
    })
}

/// Convert a payload captured from a `catch_unwind` panic into a message.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// Invoke a Python callback with a single serialized request and deserialize the
/// returned object. The whole GIL section is wrapped in `catch_unwind` so a
/// panic inside PyO3 (or a panicking `__del__`, etc.) becomes a structured error
/// rather than an unwind across the FFI boundary.
fn call_py_bridge<Req, Resp>(
    callback: &Py<PyAny>,
    request: &Req,
    bridge: &str,
) -> Result<Resp, CoreDagMlError>
where
    Req: serde::Serialize,
    Resp: serde::de::DeserializeOwned + serde::Serialize,
{
    call_python(bridge, |py| {
        let payload = to_py_object(py, request)?;
        let returned = callback
            .bind(py)
            .call1((payload,))
            .map_err(core_error_from_py)?;
        from_py_object::<Resp>(&returned)
    })
}

fn call_python<T>(
    bridge: &str,
    action: impl FnOnce(Python<'_>) -> Result<T, CoreDagMlError>,
) -> Result<T, CoreDagMlError> {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        Python::attach(|py| {
            py.check_signals().map_err(core_error_from_py)?;
            action(py)
        })
    }));
    match result {
        Ok(value) => value,
        Err(payload) => Err(CoreDagMlError::RuntimeValidation(format!(
            "{bridge} python callback panicked: {}",
            panic_message(payload.as_ref())
        ))),
    }
}

/// Host view bridge for scheduler-selected CV and explicit phase requests.
/// Training still requires receipts bound to consumed buffers and native identity.
struct PyViewDataProvider<I = InMemoryDataProvider> {
    inner: I,
    callback: Py<PyAny>,
    receipts: GeneratedReceiptRegistry,
}

type GeneratedReceiptRegistry = Arc<Mutex<BTreeMap<String, GeneratedViewRecord>>>;

fn lock_generated_receipts(
    receipts: &GeneratedReceiptRegistry,
) -> dag_ml_core::Result<MutexGuard<'_, BTreeMap<String, GeneratedViewRecord>>> {
    receipts.lock().map_err(|_| {
        CoreDagMlError::RuntimeValidation("generated view receipt registry is poisoned".into())
    })
}

/// One stable data request and its host-attested content. Runtime handles and
/// estimator/variant IDs are deliberately omitted: one view key can be reused
/// by several candidates while its selector and content must stay identical.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedViewRecord {
    view_key: String,
    view_seed: u64,
    binding_identity: GeneratedViewBindingIdentity,
    view: DataProviderViewSpec,
    #[serde(skip_serializing_if = "Option::is_none")]
    predict_cohort_fingerprint: Option<String>,
    schema_fingerprint: String,
    content_fingerprint: String,
}

/// Exactly the binding fields used by `data_view_identity` in dag-ml-core.
/// In particular, the producer node and view policy do not distinguish a
/// shared view, so they must not perturb its manifest identity either.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedViewBindingIdentity {
    schema_fingerprint: String,
    plan_fingerprint: String,
    relation_fingerprint: Option<String>,
    output_representation: String,
    request_id: String,
    input_name: String,
    feature_set_id: String,
    source_ids: Vec<String>,
    metadata: BTreeMap<String, serde_json::Value>,
}

impl From<&DataBinding> for GeneratedViewBindingIdentity {
    fn from(binding: &DataBinding) -> Self {
        Self {
            schema_fingerprint: binding.schema_fingerprint.clone(),
            plan_fingerprint: binding.plan_fingerprint.clone(),
            relation_fingerprint: binding.relation_fingerprint.clone(),
            output_representation: binding.output_representation.clone(),
            request_id: binding.request_id.clone(),
            input_name: binding.input_name.clone(),
            feature_set_id: binding.feature_set_id().to_string(),
            source_ids: binding.source_ids.clone(),
            metadata: binding.metadata.clone(),
        }
    }
}

impl GeneratedViewRecord {
    fn from_receipt(
        request: &DataViewRequest,
        receipt: &DataViewReceipt,
    ) -> dag_ml_core::Result<Self> {
        Ok(Self {
            view_key: request.view_key.clone(),
            view_seed: request.view_seed.ok_or_else(|| {
                CoreDagMlError::RuntimeValidation("generated view has no native seed".into())
            })?,
            binding_identity: GeneratedViewBindingIdentity::from(&request.binding),
            view: request.view.clone(),
            predict_cohort_fingerprint: request
                .predict_cohort
                .as_ref()
                .map(|cohort| cohort.cohort_fingerprint.clone()),
            schema_fingerprint: receipt.schema_fingerprint.clone(),
            content_fingerprint: receipt.content_fingerprint.clone(),
        })
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedViewManifest {
    schema_version: u32,
    views: Vec<GeneratedViewRecord>,
    fingerprint: String,
}

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct GeneratedViewRecheck {
    schema_fingerprint: String,
    content_fingerprint: String,
}

fn restore_host_hpo_generated_receipts(
    checkpoint: &dag_ml_core::HostHpoCheckpoint,
    validator: &Py<PyAny>,
    receipts: &GeneratedReceiptRegistry,
) -> dag_ml_core::Result<()> {
    checkpoint.verify_seal()?;
    let mut previous = BTreeMap::new();
    for trial in &checkpoint.trials {
        let (value, failed_before_evaluation) = match trial {
            dag_ml_core::HostHpoTerminalTrial::Complete { evidence } => {
                (evidence.generated_view_manifest.as_ref(), false)
            }
            dag_ml_core::HostHpoTerminalTrial::Pruned { evidence } => {
                (evidence.generated_view_manifest.as_ref(), false)
            }
            dag_ml_core::HostHpoTerminalTrial::Failed {
                generated_view_manifest,
                error,
                ..
            } => (
                generated_view_manifest.as_ref(),
                error == "interrupted_before_native_evaluation",
            ),
        };
        if failed_before_evaluation && value.is_none() {
            // Recovery discards this in-flight candidate without terminal
            // evidence. Earlier terminal manifests remain authoritative.
            continue;
        }
        let value = value.ok_or_else(|| {
            CoreDagMlError::RuntimeValidation(
                "generated host HPO checkpoint has a terminal trial without a view manifest".into(),
            )
        })?;
        let manifest: GeneratedViewManifest =
            serde_json::from_value(value.clone()).map_err(|error| {
                CoreDagMlError::RuntimeValidation(format!(
                    "generated host HPO checkpoint has an invalid view manifest: {error}"
                ))
            })?;
        if manifest.views.is_empty()
            && matches!(trial, dag_ml_core::HostHpoTerminalTrial::Failed { .. })
        {
            if manifest.schema_version != 1
                || manifest.fingerprint != generated_views_fingerprint(&[])?
                || !previous.is_empty()
            {
                return Err(CoreDagMlError::RuntimeValidation(
                    "generated host HPO failed trial has an invalid empty view manifest".into(),
                ));
            }
        } else {
            validate_generated_view_manifest(&manifest)?;
        }
        let current = manifest
            .views
            .into_iter()
            .map(|record| (record.view_key.clone(), record))
            .collect::<BTreeMap<_, _>>();
        if previous
            .iter()
            .any(|(key, record)| current.get(key) != Some(record))
        {
            return Err(CoreDagMlError::RuntimeValidation(
                "generated host HPO checkpoint changed a previously attested view".into(),
            ));
        }
        previous = current;
    }
    for record in previous.values() {
        let rechecked: GeneratedViewRecheck =
            call_py_bridge(validator, record, "generated view resume")?;
        if rechecked.schema_fingerprint != record.schema_fingerprint
            || rechecked.content_fingerprint != record.content_fingerprint
        {
            return Err(CoreDagMlError::RuntimeValidation(format!(
                "generated host HPO resume changed content for view key `{}`",
                record.view_key
            )));
        }
    }
    *lock_generated_receipts(receipts)? = previous;
    Ok(())
}

fn generated_views_fingerprint(views: &[GeneratedViewRecord]) -> dag_ml_core::Result<String> {
    // TCV1 canonicalizes object keys, Unicode and binary64 numbers across
    // language runtimes. The array is sorted by view_key before hashing.
    let serialized = serde_json::to_vec(&("generated-view-manifest-v1", views))?;
    let typed = dag_ml_core::canonical::parse_typed_json_bytes(&serialized)
        .map_err(|error| CoreDagMlError::RuntimeValidation(error.to_string()))?;
    dag_ml_core::canonical::tcv1_sha256(&typed)
        .map_err(|error| CoreDagMlError::RuntimeValidation(error.to_string()))
}

fn generated_view_manifest(
    receipts: &BTreeMap<String, GeneratedViewRecord>,
) -> dag_ml_core::Result<serde_json::Value> {
    if receipts.is_empty() {
        return Err(CoreDagMlError::RuntimeValidation(
            "generated view manifest has no generated views".into(),
        ));
    }
    let views = receipts.values().cloned().collect::<Vec<_>>();
    serde_json::to_value(GeneratedViewManifest {
        schema_version: 1,
        fingerprint: generated_views_fingerprint(&views)?,
        views,
    })
    .map_err(Into::into)
}

fn empty_failed_generated_view_manifest() -> dag_ml_core::Result<serde_json::Value> {
    serde_json::to_value(GeneratedViewManifest {
        schema_version: 1,
        fingerprint: generated_views_fingerprint(&[])?,
        views: Vec::new(),
    })
    .map_err(Into::into)
}

fn validate_generated_view_manifest(manifest: &GeneratedViewManifest) -> dag_ml_core::Result<()> {
    let invalid = |message: &str| {
        CoreDagMlError::RuntimeValidation(format!("generated view manifest {message}"))
    };
    if manifest.schema_version != 1 {
        return Err(invalid("uses an unsupported schema version"));
    }
    if manifest.views.is_empty() {
        return Err(invalid("has no generated views"));
    }
    let mut prior_key: Option<&str> = None;
    for record in &manifest.views {
        let digest = record.view_key.strip_prefix("view:v1:").unwrap_or("");
        if !lowercase_sha256(digest) {
            return Err(invalid("contains an invalid view key"));
        }
        if prior_key.is_some_and(|prior| prior >= record.view_key.as_str()) {
            return Err(invalid("view keys must be unique and sorted"));
        }
        prior_key = Some(&record.view_key);
        record.view.validate()?;
        if record.view.sample_ids.is_none() {
            return Err(invalid("contains a view without ordered sample IDs"));
        }
        let binding = &record.binding_identity;
        if [
            &binding.output_representation,
            &binding.request_id,
            &binding.input_name,
            &binding.feature_set_id,
        ]
        .iter()
        .any(|value| value.is_empty())
            || binding.source_ids.iter().any(String::is_empty)
        {
            return Err(invalid("contains an empty binding identity field"));
        }
        for digest in [
            &record.schema_fingerprint,
            &record.content_fingerprint,
            &record.binding_identity.schema_fingerprint,
            &record.binding_identity.plan_fingerprint,
        ] {
            if !lowercase_sha256(digest) {
                return Err(invalid("contains an invalid SHA-256 fingerprint"));
            }
        }
        if record
            .binding_identity
            .relation_fingerprint
            .as_deref()
            .is_some_and(|digest| !lowercase_sha256(digest))
            || record
                .predict_cohort_fingerprint
                .as_deref()
                .is_some_and(|digest| !lowercase_sha256(digest))
        {
            return Err(invalid("contains an invalid optional fingerprint"));
        }
    }
    if manifest.fingerprint != generated_views_fingerprint(&manifest.views)? {
        return Err(invalid("fingerprint does not match its views"));
    }
    Ok(())
}

fn lowercase_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Validate a persisted generated-view manifest before a host archive trusts it.
/// Returns the verified TCV1 fingerprint; no view callback or model is invoked.
#[pyfunction]
pub fn validate_generated_view_manifest_in_process(manifest_json: &str) -> PyResult<String> {
    let raw_typed = dag_ml_core::canonical::parse_typed_json(manifest_json)
        .map_err(|error| py_core_error(CoreDagMlError::RuntimeValidation(error.to_string())))?;
    let manifest: GeneratedViewManifest = crate::strict_json_input(manifest_json)
        .map_err(|error| py_core_error(CoreDagMlError::RuntimeValidation(error.to_string())))?;
    let normalized_json = serde_json::to_string(&manifest)
        .map_err(|error| py_core_error(CoreDagMlError::RuntimeValidation(error.to_string())))?;
    let normalized_typed = dag_ml_core::canonical::parse_typed_json(&normalized_json)
        .map_err(|error| py_core_error(CoreDagMlError::RuntimeValidation(error.to_string())))?;
    let raw_fingerprint = dag_ml_core::canonical::tcv1_sha256(&raw_typed)
        .map_err(|error| py_core_error(CoreDagMlError::RuntimeValidation(error.to_string())))?;
    let normalized_fingerprint = dag_ml_core::canonical::tcv1_sha256(&normalized_typed)
        .map_err(|error| py_core_error(CoreDagMlError::RuntimeValidation(error.to_string())))?;
    if raw_fingerprint != normalized_fingerprint {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "generated view manifest contains unknown or noncanonical fields".into(),
        )));
    }
    validate_generated_view_manifest(&manifest).map_err(py_core_error)?;
    Ok(manifest.fingerprint)
}

fn record_generated_view(
    receipts: &mut BTreeMap<String, GeneratedViewRecord>,
    record: GeneratedViewRecord,
) -> dag_ml_core::Result<()> {
    if receipts
        .get(&record.view_key)
        .is_some_and(|prior| *prior != record)
    {
        return Err(CoreDagMlError::RuntimeValidation(format!(
            "Python view provider changed selector, seed, schema, or content for view key `{}`",
            record.view_key
        )));
    }
    receipts.insert(record.view_key.clone(), record);
    Ok(())
}

#[cfg(test)]
mod generated_view_manifest_tests {
    use super::*;

    #[test]
    fn same_view_key_cannot_hide_changed_content_or_selector() {
        let request: DataViewRequest = crate::strict_json_input(include_str!(
            "../../../examples/fixtures/data/data_view_request_v3.json"
        ))
        .unwrap();
        let receipt = DataViewReceipt {
            handle: request.data_handle.clone(),
            view_key: request.view_key.clone(),
            sample_ids: request.view.sample_ids.clone().unwrap(),
            schema_fingerprint: "a".repeat(64),
            content_fingerprint: "b".repeat(64),
        };
        let original = GeneratedViewRecord::from_receipt(&request, &receipt).unwrap();
        let mut records = BTreeMap::new();
        record_generated_view(&mut records, original.clone()).unwrap();
        record_generated_view(&mut records, original.clone()).unwrap();
        let mut same_view_other_model = request.clone();
        same_view_other_model.binding.node_id = dag_ml_core::NodeId::new("model:other").unwrap();
        same_view_other_model.node_id = dag_ml_core::NodeId::new("model:other").unwrap();
        let shared = GeneratedViewRecord::from_receipt(&same_view_other_model, &receipt).unwrap();
        record_generated_view(&mut records, shared).unwrap();
        let fingerprint = generated_view_manifest(&records).unwrap()["fingerprint"]
            .as_str()
            .unwrap()
            .to_string();

        let mut changed = original.clone();
        changed.content_fingerprint = "c".repeat(64);
        assert!(record_generated_view(&mut records, changed.clone()).is_err());
        assert_eq!(records.len(), 1);
        changed.view_key = "view:v1:other".to_string();
        record_generated_view(&mut records, changed).unwrap();
        assert_ne!(
            generated_view_manifest(&records).unwrap()["fingerprint"],
            fingerprint
        );

        let mut changed = original;
        changed.view.source_ids = Some(vec!["other-source".to_string()]);
        assert!(record_generated_view(&mut records, changed).is_err());
    }
}

#[derive(serde::Serialize)]
struct PyViewCall<'a> {
    request: &'a DataViewRequest,
    handle: &'a HandleRef,
}

impl<I: RuntimeDataProvider> RuntimeDataProvider for PyViewDataProvider<I> {
    fn generated_views_enabled(&self) -> bool {
        true
    }

    fn generated_view_manifest(&self) -> dag_ml_core::Result<Option<serde_json::Value>> {
        Ok(Some(generated_view_manifest(&*lock_generated_receipts(
            &self.receipts,
        )?)?))
    }

    fn generated_view_manifest_on_failure(&self) -> dag_ml_core::Result<Option<serde_json::Value>> {
        let receipts = lock_generated_receipts(&self.receipts)?;
        Ok(Some(if receipts.is_empty() {
            empty_failed_generated_view_manifest()?
        } else {
            generated_view_manifest(&receipts)?
        }))
    }

    fn materialize(&self, request: &DataMaterializationRequest) -> dag_ml_core::Result<HandleRef> {
        self.inner.materialize(request)
    }

    fn make_view(&self, request: &DataViewRequest) -> dag_ml_core::Result<HandleRef> {
        Ok(self.make_view_attested(request)?.handle)
    }

    fn make_view_attested(
        &self,
        request: &DataViewRequest,
    ) -> dag_ml_core::Result<AttestedDataView> {
        if request.view.sample_ids.is_none() {
            return Err(CoreDagMlError::RuntimeValidation(
                "Python view provider requires scheduler-selected sample IDs".into(),
            ));
        }
        if request.view_key.trim().is_empty() || request.view_seed.is_none() {
            return Err(CoreDagMlError::RuntimeValidation(
                "Python view provider requires a stable view key and seed".into(),
            ));
        }
        let handle = self.inner.make_view(request)?;
        let attested = (|| {
            let receipt: DataViewReceipt = call_py_bridge(
                &self.callback,
                &PyViewCall {
                    request,
                    handle: &handle,
                },
                "data view",
            )?;
            receipt.validate_for(request, &handle).map_err(|_| {
            CoreDagMlError::RuntimeValidation(
                "Python view provider receipt does not match the native handle, key, ordered IDs, or content digests".into(),
            )
        })?;
            let record = GeneratedViewRecord::from_receipt(request, &receipt)?;
            record_generated_view(&mut *lock_generated_receipts(&self.receipts)?, record)?;
            Ok(AttestedDataView {
                handle: handle.clone(),
                receipt: Some(receipt),
            })
        })();
        if attested.is_err() {
            self.inner.discard_view(&handle)?;
        }
        attested
    }

    fn training_data_identity(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<TrainingDataIdentity>> {
        self.inner.training_data_identity(binding)
    }

    fn coordinator_relations(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<SampleRelationSet>> {
        self.inner.coordinator_relations(binding)
    }

    fn refit_sample_ids(
        &self,
        binding: &DataBinding,
    ) -> dag_ml_core::Result<Option<Vec<SampleId>>> {
        self.inner.refit_sample_ids(binding)
    }

    fn predict_cohort(
        &self,
        binding: &DataBinding,
        phase: Phase,
    ) -> dag_ml_core::Result<Option<PredictCohort>> {
        self.inner.predict_cohort(binding, phase)
    }

    fn cv_test_cohort(&self, binding: &DataBinding) -> dag_ml_core::Result<Option<PredictCohort>> {
        self.inner.cv_test_cohort(binding)
    }
}

/// Qualify one host-generated view without executing a training controller.
/// The request is supplied by the caller, so this probes the bridge contract;
/// it does not claim that a scheduler fold or training identity is attested.
#[pyfunction]
#[pyo3(signature = (envelope_json, request_json, view_callback, include_manifest=false))]
pub fn probe_data_view_in_process(
    py: Python<'_>,
    envelope_json: &str,
    request_json: &str,
    view_callback: Py<PyAny>,
    include_manifest: bool,
) -> PyResult<String> {
    if !view_callback.bind(py).is_callable() {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "view_callback must be callable".into(),
        )));
    }
    let envelope: ExternalDataPlanEnvelope =
        crate::strict_json_input(envelope_json).map_err(py_serde_error)?;
    let mut request: DataViewRequest =
        crate::strict_json_input(request_json).map_err(py_serde_error)?;
    request.view.validate().map_err(py_core_error)?;
    let selected = request.view.sample_ids.as_ref().ok_or_else(|| {
        py_core_error(CoreDagMlError::RuntimeValidation(
            "data view probe requires explicit sample IDs".into(),
        ))
    })?;
    let relations = envelope.coordinator_relations.as_ref().ok_or_else(|| {
        py_core_error(CoreDagMlError::RuntimeValidation(
            "data view probe requires attested coordinator relations".into(),
        ))
    })?;
    let available = relations
        .records
        .iter()
        .map(|record| &record.sample_id)
        .collect::<std::collections::BTreeSet<_>>();
    if selected
        .iter()
        .any(|sample_id| !available.contains(sample_id))
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "data view probe selected IDs outside its attested cohort".into(),
        )));
    }
    let inner = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data.provider").map_err(py_core_error)?,
        envelope,
    )
    .map_err(py_core_error)?;
    let receipts = Arc::new(Mutex::new(BTreeMap::new()));
    let provider = PyViewDataProvider {
        inner,
        callback: view_callback,
        receipts: Arc::clone(&receipts),
    };
    request.data_handle = provider
        .materialize(&DataMaterializationRequest {
            run_id: request.run_id.clone(),
            node_id: request.node_id.clone(),
            input_name: request.input_name.clone(),
            phase: request.phase,
            variant_id: request.variant_id.clone(),
            fold_id: request.fold_id.clone(),
            binding: request.binding.clone(),
            predict_cohort: request.predict_cohort.clone(),
        })
        .map_err(py_core_error)?;
    let handle = provider.make_view(&request).map_err(py_core_error)?;
    let record = lock_generated_receipts(&receipts)
        .map_err(py_core_error)?
        .get(&request.view_key)
        .cloned()
        .ok_or_else(|| {
            py_core_error(CoreDagMlError::RuntimeValidation(
                "data view probe produced no content receipt".into(),
            ))
        })?;
    let mut payload = serde_json::json!({
        "handle": handle,
        "view_key": request.view_key,
        "sample_ids": request.view.sample_ids,
        "schema_fingerprint": record.schema_fingerprint,
        "content_fingerprint": record.content_fingerprint,
    });
    if include_manifest {
        payload["generated_view_manifest"] =
            generated_view_manifest(&*lock_generated_receipts(&receipts).map_err(py_core_error)?)
                .map_err(py_core_error)?;
    }
    serde_json::to_string(&payload).map_err(py_serde_error)
}

/// A [`RuntimeController`] backed by a Python callback. The scheduler hands it a
/// [`NodeTask`]; it round-trips the task to a Python dict, calls the host's node
/// runner, and round-trips the returned dict back into a [`NodeResult`].
struct PyOperatorController {
    controller_id: ControllerId,
    op_callback: Py<PyAny>,
    artifact_callback: Option<Py<PyAny>>,
}

struct PyHostHpoProposals {
    callback: Py<PyAny>,
}

struct PyHostHpoProviderFactory {
    envelope: ExternalDataPlanEnvelope,
    controller_id: ControllerId,
    view_callback_factory: Option<Py<PyAny>>,
    receipts: GeneratedReceiptRegistry,
}

struct PyHostHpoControllerFactory {
    callback_factory: Py<PyAny>,
    plan: ExecutionPlan,
}

impl dag_ml_core::HostHpoCandidateControllerFactory for PyHostHpoControllerFactory {
    fn create(&self, trial_index: u32) -> dag_ml_core::Result<RuntimeControllerRegistry> {
        Python::attach(|py| {
            let callback = self
                .callback_factory
                .bind(py)
                .call1((trial_index,))
                .map_err(core_error_from_py)?;
            if !callback.is_callable() {
                return Err(CoreDagMlError::RuntimeValidation(
                    "host HPO candidate callback factory must return a callable".into(),
                ));
            }
            build_runtime_controllers(py, &self.plan, &callback.unbind())
        })
    }
}

impl dag_ml_core::HostHpoCandidateProviderFactory for PyHostHpoProviderFactory {
    fn batch_generated_view_manifest(
        &self,
        has_success: bool,
    ) -> dag_ml_core::Result<Option<serde_json::Value>> {
        if self.view_callback_factory.is_none() {
            return Ok(None);
        }
        let receipts = lock_generated_receipts(&self.receipts)?;
        Ok(Some(if receipts.is_empty() && !has_success {
            empty_failed_generated_view_manifest()?
        } else {
            generated_view_manifest(&receipts)?
        }))
    }

    fn create(
        &self,
        trial_index: u32,
    ) -> dag_ml_core::Result<Box<dyn dag_ml_core::RuntimeDataProvider + Send>> {
        let inner =
            InMemoryDataProvider::with_envelope(self.controller_id.clone(), self.envelope.clone())?;
        let Some(factory) = &self.view_callback_factory else {
            return Ok(Box::new(inner));
        };
        Python::attach(|py| {
            let callback = factory
                .bind(py)
                .call1((trial_index,))
                .map_err(core_error_from_py)?;
            if !callback.is_callable() {
                return Err(CoreDagMlError::RuntimeValidation(
                    "host HPO view callback factory must return a callable".into(),
                ));
            }
            Ok(Box::new(PyViewDataProvider {
                inner,
                callback: callback.unbind(),
                receipts: Arc::clone(&self.receipts),
            }) as Box<dyn RuntimeDataProvider + Send>)
        })
    }
}

struct PyDataProviderSource {
    callback: Py<PyAny>,
}

impl dag_ml_core::RuntimeDataProviderSource for PyDataProviderSource {
    fn materialize(
        &self,
        task: &NodeTask,
    ) -> dag_ml_core::Result<dag_ml_core::DataProviderMaterialization> {
        call_py_bridge(&self.callback, task, "data provider")
    }
}

/// Execute one finite source in native PLAN; the host retains all data buffers.
#[pyfunction]
pub fn execute_data_provider(
    py: Python<'_>,
    recipe_json: &str,
    callback: Py<PyAny>,
) -> PyResult<String> {
    if !callback.bind(py).is_callable() {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "data provider callback must be callable".into(),
        )));
    }
    let recipe: dag_ml_core::DataProviderRecipe =
        dag_ml_core::canonical::deserialize_external_contract(
            recipe_json,
            "data provider recipe",
            CoreDagMlError::RuntimeValidation,
        )
        .map_err(py_core_error)?;
    let result =
        dag_ml_core::execute_data_provider(&recipe, Box::new(PyDataProviderSource { callback }))
            .map_err(py_core_error)?;
    serde_json::to_string(&result).map_err(py_serde_error)
}

impl dag_ml_core::HostHpoProposalSource for PyHostHpoProposals {
    fn ask(
        &mut self,
        trial_index: u32,
    ) -> dag_ml_core::Result<Option<std::collections::BTreeMap<String, serde_json::Value>>> {
        call_py_bridge(
            &self.callback,
            &serde_json::json!({"operation": "ask", "trial_index": trial_index}),
            "host optimizer",
        )
    }

    fn ask_in_phase(
        &mut self,
        trial_index: u32,
        phase_index: Option<u32>,
    ) -> dag_ml_core::Result<Option<std::collections::BTreeMap<String, serde_json::Value>>> {
        call_py_bridge(
            &self.callback,
            &serde_json::json!({"operation": "ask", "trial_index": trial_index, "phase_index": phase_index}),
            "host optimizer",
        )
    }

    fn tell(&mut self, trial_index: u32, score: f64) -> dag_ml_core::Result<()> {
        call_py_bridge(
            &self.callback,
            &serde_json::json!({"operation": "tell", "trial_index": trial_index, "score": score}),
            "host optimizer",
        )
    }

    fn report_intermediate(
        &mut self,
        trial_index: u32,
        step: u32,
        score: f64,
    ) -> dag_ml_core::Result<bool> {
        call_py_bridge(
            &self.callback,
            &serde_json::json!({"operation": "report_intermediate", "trial_index": trial_index, "step": step, "score": score}),
            "host optimizer",
        )
    }

    fn pruned(&mut self, trial_index: u32) -> dag_ml_core::Result<()> {
        call_py_bridge(
            &self.callback,
            &serde_json::json!({"operation": "pruned", "trial_index": trial_index}),
            "host optimizer",
        )
    }

    fn fail(&mut self, trial_index: u32, error: &str) -> dag_ml_core::Result<()> {
        // The native host search reports controller failures through this hook.
        // Preserve Python's cancellation exception instead of terminalizing it
        // as an ordinary failed candidate and continuing the search.
        if let Some(index) = error.find(PY_INTERRUPT_PREFIX) {
            let detail = &error[index..];
            let token = detail
                .strip_prefix(PY_INTERRUPT_PREFIX)
                .and_then(|rest| rest.split_whitespace().next())
                .and_then(|text| text.parse::<u64>().ok());
            if token.is_some_and(|token| {
                PY_INTERRUPTS
                    .get()
                    .and_then(|registry| registry.lock().ok())
                    .is_some_and(|registry| registry.contains_key(&token))
            }) {
                return Err(CoreDagMlError::RuntimeValidation(detail.to_owned()));
            }
        }
        call_py_bridge(
            &self.callback,
            &serde_json::json!({"operation": "fail", "trial_index": trial_index, "error": error}),
            "host optimizer",
        )
    }
}

struct PyHostHpoProgress {
    callback: Option<Py<PyAny>>,
}

impl dag_ml_core::HostHpoProgress for PyHostHpoProgress {
    fn prepare_terminal(
        &mut self,
        checkpoint: &dag_ml_core::HostHpoCheckpoint,
        status: dag_ml_core::HostHpoSearchStatus,
    ) -> dag_ml_core::Result<()> {
        if let Some(callback) = &self.callback {
            let _: Option<bool> = call_py_bridge(
                callback,
                &serde_json::json!({"operation": "prepare_terminal", "checkpoint": checkpoint, "status": status}),
                "host HPO progress",
            )?;
        }
        Ok(())
    }

    fn checkpoint(
        &mut self,
        checkpoint: &dag_ml_core::HostHpoCheckpoint,
        status: dag_ml_core::HostHpoSearchStatus,
    ) -> dag_ml_core::Result<bool> {
        let Some(callback) = &self.callback else {
            return Ok(true);
        };
        let keep_running: Option<bool> = call_py_bridge(
            callback,
            &serde_json::json!({"operation": "checkpoint", "checkpoint": checkpoint, "status": status}),
            "host HPO progress",
        )?;
        Ok(keep_running.unwrap_or(true))
    }
}

/// Verify a prepared native terminal and append trials interrupted before
/// native evaluation. The recovered checkpoint is revalidated by core when
/// the search resumes; the host never constructs its fingerprint itself.
#[pyfunction]
pub fn recover_host_hpo_checkpoint_json(
    checkpoint_json: &str,
    prepared_json: &str,
    interrupted_json: &str,
) -> PyResult<String> {
    let checkpoint: dag_ml_core::HostHpoCheckpoint =
        crate::strict_json_input(checkpoint_json).map_err(py_serde_error)?;
    let prepared: Option<dag_ml_core::HostHpoCheckpoint> =
        crate::strict_json_input(prepared_json).map_err(py_serde_error)?;
    let interrupted: Vec<dag_ml_core::HostHpoInterruptedTrial> =
        crate::strict_json_input(interrupted_json).map_err(py_serde_error)?;
    let recovered = checkpoint
        .recover_interrupted_trials(prepared, interrupted)
        .map_err(py_core_error)?;
    serde_json::to_string(&recovered).map_err(py_serde_error)
}

/// Bounded nonportable host-optimizer search. Only proposals cross from the
/// tuner; all candidate execution, scoring and selection remain in core.
#[pyfunction]
#[pyo3(signature = (dsl_json, envelope_json, controller_manifests_json, request_json, op_callback, optimizer_callback, *, resume_checkpoint_json=None, progress_callback=None, candidate_callback_factory=None, view_callback_factory=None, resume_view_validator=None))]
#[allow(clippy::too_many_arguments)]
pub fn run_host_hpo_search_in_process(
    py: Python<'_>,
    dsl_json: &str,
    envelope_json: &str,
    controller_manifests_json: &str,
    request_json: &str,
    op_callback: Py<PyAny>,
    optimizer_callback: Py<PyAny>,
    resume_checkpoint_json: Option<&str>,
    progress_callback: Option<Py<PyAny>>,
    candidate_callback_factory: Option<Py<PyAny>>,
    view_callback_factory: Option<Py<PyAny>>,
    resume_view_validator: Option<Py<PyAny>>,
) -> PyResult<String> {
    if !op_callback.bind(py).is_callable() || !optimizer_callback.bind(py).is_callable() {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "host HPO requires callable operator and optimizer hosts".into(),
        )));
    }
    if progress_callback
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "host HPO progress callback must be callable".into(),
        )));
    }
    if candidate_callback_factory
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "host HPO candidate callback factory must be callable".into(),
        )));
    }
    if view_callback_factory
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "host HPO view callback factory must be callable".into(),
        )));
    }
    if resume_view_validator
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "host HPO resume view validator must be callable".into(),
        )));
    }
    if resume_checkpoint_json.is_some()
        && view_callback_factory.is_some()
        && resume_view_validator.is_none()
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "generated host HPO resume requires a view-content validator".into(),
        )));
    }
    if resume_view_validator.is_some()
        && (resume_checkpoint_json.is_none() || view_callback_factory.is_none())
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "host HPO resume view validator requires a generated-view checkpoint".into(),
        )));
    }
    let envelope: ExternalDataPlanEnvelope = dag_ml_core::canonical::deserialize_external_contract(
        envelope_json,
        "host HPO envelope",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(py_core_error)?;
    envelope.validate().map_err(py_core_error)?;
    let durable = resume_checkpoint_json.is_some() || progress_callback.is_some();
    let resume_checkpoint = resume_checkpoint_json
        .map(|value| {
            dag_ml_core::canonical::deserialize_external_contract(
                value,
                "host HPO checkpoint",
                CoreDagMlError::CampaignValidation,
            )
        })
        .transpose()
        .map_err(py_core_error)?;
    let resume_options =
        dag_ml_core::HostHpoResumeOptions::from_envelope(&envelope, resume_checkpoint)
            .map_err(py_core_error)?;
    let request: dag_ml_core::HostHpoSearchRequest =
        dag_ml_core::canonical::deserialize_external_contract(
            request_json,
            "host HPO request",
            CoreDagMlError::CampaignValidation,
        )
        .map_err(py_core_error)?;
    let n_jobs = match request.optimizer_descriptor.get("n_jobs") {
        None => 1,
        Some(value) => value.as_i64().ok_or_else(|| {
            py_core_error(CoreDagMlError::RuntimeValidation(
                "host HPO n_jobs must be an integer".into(),
            ))
        })?,
    };
    let workers = if n_jobs == -1 {
        std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
    } else {
        usize::try_from(n_jobs).map_err(|_| {
            py_core_error(CoreDagMlError::RuntimeValidation(
                "host HPO n_jobs must be positive or -1".into(),
            ))
        })?
    };
    if workers == 0 {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "host HPO n_jobs must be positive or -1".into(),
        )));
    }
    // Refuse forged profiles before any resume-content validator, proposal,
    // progress or candidate-factory callback can observe the request.
    request
        .validate_parallel_execution(workers)
        .map_err(py_core_error)?;
    let declared_generated = request
        .optimizer_descriptor
        .get("generated_view_mode")
        .and_then(serde_json::Value::as_str)
        == Some("checkpoint_manifest_v1");
    if declared_generated != view_callback_factory.is_some() {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "host HPO generated-view descriptor and callback factory disagree".into(),
        )));
    }
    let dsl = parse_pipeline_dsl_json(dsl_json.as_bytes()).map_err(py_core_error)?;
    let dsl = fan_out_data_aware_branches(&dsl, &envelope).map_err(py_core_error)?;
    let manifests: Vec<dag_ml_core::ControllerManifest> =
        crate::strict_json_input(controller_manifests_json).map_err(py_serde_error)?;
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).map_err(py_core_error)?;
    }
    if let Some(catalogue) = &request.structural_catalogue {
        let resolved = dag_ml_core::resolve_pipeline_dsl_minimal_aliases(&dsl, &registry)
            .map_err(py_core_error)?;
        if catalogue.source_dsl != resolved {
            return Err(py_core_error(CoreDagMlError::CampaignValidation(
                "structural host HPO catalogue differs from the resolved caller DSL".into(),
            )));
        }
        if candidate_callback_factory.is_none() {
            return Err(py_core_error(CoreDagMlError::RuntimeValidation(
                "structural host HPO requires candidate-local operator callbacks".into(),
            )));
        }
    } else if !compile_operator_variant_models(&dsl)
        .map_err(py_core_error)?
        .is_empty()
    {
        return Err(py_core_error(CoreDagMlError::CampaignValidation(
            "host HPO requires a concrete operator topology".into(),
        )));
    }
    let compiled = compile_pipeline_dsl_with_generation_and_controller_registry(&dsl, &registry)
        .map_err(py_core_error)?;
    let plan = build_execution_plan(
        format!("plan:{}:host_hpo", dsl.id),
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
    .map_err(py_core_error)?;
    request
        .validate_parallel_execution_for_plan(workers, &plan)
        .map_err(py_core_error)?;
    plan.campaign
        .validate_data_envelope_relations(&envelope)
        .map_err(py_core_error)?;
    if resume_options.checkpoint.is_some() || request.structural_catalogue.is_some() {
        dag_ml_core::prepare_host_hpo_checkpoint(&plan, &request, &resume_options)
            .map_err(py_core_error)?;
    }
    let provider_controller_id =
        ControllerId::new("controller:data.provider").map_err(py_core_error)?;
    let generated_receipts = Arc::new(Mutex::new(BTreeMap::new()));
    if let (Some(checkpoint), Some(validator)) = (
        resume_options.checkpoint.as_ref(),
        resume_view_validator.as_ref(),
    ) {
        restore_host_hpo_generated_receipts(checkpoint, validator, &generated_receipts)
            .map_err(py_core_error)?;
    }
    let provider_factory = PyHostHpoProviderFactory {
        envelope: envelope.clone(),
        controller_id: provider_controller_id.clone(),
        view_callback_factory,
        receipts: Arc::clone(&generated_receipts),
    };
    let provider = InMemoryDataProvider::with_envelope(provider_controller_id, envelope)
        .map_err(py_core_error)?;
    let controllers = build_runtime_controllers(py, &plan, &op_callback).map_err(py_core_error)?;
    let candidate_controllers =
        candidate_callback_factory.map(|callback_factory| PyHostHpoControllerFactory {
            callback_factory,
            plan: plan.clone(),
        });
    if n_jobs != 1 {
        // n_jobs=-1 on a one-core host remains sequential.
        if workers > 1 {
            let factory = candidate_controllers.as_ref().ok_or_else(|| {
                py_core_error(CoreDagMlError::RuntimeValidation(
                    "parallel host HPO requires candidate-local operator callbacks".into(),
                ))
            })?;
            if durable {
                let result = py
                    .detach(|| {
                        SequentialScheduler
                            .execute_resumable_parallel_host_hpo_search_with_candidate_factories(
                                &plan,
                                &provider_factory,
                                factory,
                                &request,
                                &mut PyHostHpoProposals {
                                    callback: optimizer_callback,
                                },
                                workers,
                                &resume_options,
                                &mut PyHostHpoProgress {
                                    callback: progress_callback,
                                },
                            )
                    })
                    .map_err(py_core_error)?;
                return serde_json::to_string(&result).map_err(py_serde_error);
            }
            let result = py
                .detach(|| {
                    SequentialScheduler.execute_parallel_host_hpo_search_with_candidate_factories(
                        &plan,
                        &provider_factory,
                        factory,
                        &request,
                        &mut PyHostHpoProposals {
                            callback: optimizer_callback,
                        },
                        workers,
                    )
                })
                .map_err(py_core_error)?;
            return serde_json::to_string(&result).map_err(py_serde_error);
        }
    }
    if durable {
        let scheduler = SequentialScheduler;
        let result = if let Some(factory) = &candidate_controllers {
            scheduler.execute_resumable_host_hpo_search_with_candidate_factories(
                &plan,
                &controllers,
                &provider,
                &provider_factory,
                factory,
                &request,
                &mut PyHostHpoProposals {
                    callback: optimizer_callback,
                },
                &resume_options,
                &mut PyHostHpoProgress {
                    callback: progress_callback,
                },
            )
        } else {
            scheduler.execute_resumable_host_hpo_search_with_provider_factory(
                &plan,
                &controllers,
                &provider,
                &provider_factory,
                &request,
                &mut PyHostHpoProposals {
                    callback: optimizer_callback,
                },
                &resume_options,
                &mut PyHostHpoProgress {
                    callback: progress_callback,
                },
            )
        }
        .map_err(py_core_error)?;
        if provider_factory.view_callback_factory.is_some() {
            let mut payload = serde_json::to_value(&result).map_err(py_serde_error)?;
            if !lock_generated_receipts(&generated_receipts)
                .map_err(py_core_error)?
                .is_empty()
            {
                payload["generated_view_manifest"] = generated_view_manifest(
                    &*lock_generated_receipts(&generated_receipts).map_err(py_core_error)?,
                )
                .map_err(py_core_error)?;
            }
            return serde_json::to_string(&payload).map_err(py_serde_error);
        }
        return serde_json::to_string(&result).map_err(py_serde_error);
    }
    let scheduler = SequentialScheduler;
    let result = if let Some(factory) = &candidate_controllers {
        scheduler.execute_host_hpo_search_with_candidate_factories(
            &plan,
            &controllers,
            &provider,
            &provider_factory,
            factory,
            &request,
            &mut PyHostHpoProposals {
                callback: optimizer_callback,
            },
        )
    } else {
        scheduler.execute_host_hpo_search_with_provider_factory(
            &plan,
            &controllers,
            &provider,
            &provider_factory,
            &request,
            &mut PyHostHpoProposals {
                callback: optimizer_callback,
            },
        )
    }
    .map_err(py_core_error)?;
    if provider_factory.view_callback_factory.is_some() {
        let mut payload = serde_json::to_value(&result).map_err(py_serde_error)?;
        payload["generated_view_manifest"] = generated_view_manifest(
            &*lock_generated_receipts(&generated_receipts).map_err(py_core_error)?,
        )
        .map_err(py_core_error)?;
        serde_json::to_string(&payload).map_err(py_serde_error)
    } else {
        serde_json::to_string(&result).map_err(py_serde_error)
    }
}

#[derive(serde::Serialize)]
struct PyArtifactExportRequest<'a> {
    operation: &'static str,
    artifact_id: &'a dag_ml_core::ArtifactId,
}

#[derive(serde::Serialize)]
struct PyArtifactHydrationRequest<'a> {
    operation: &'static str,
    request: &'a ArtifactMaterializationRequest,
    #[serde(skip)]
    payload: &'a [u8],
}

#[derive(serde::Serialize)]
struct PyArtifactReleaseRequest<'a> {
    operation: &'static str,
    handle: &'a HandleRef,
}

impl RuntimeController for PyOperatorController {
    fn controller_id(&self) -> &ControllerId {
        &self.controller_id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult, CoreDagMlError> {
        call_py_bridge::<NodeTask, NodeResult>(&self.op_callback, task, "operator")
    }

    fn invoke_aggregation(
        &self,
        task: &AggregationControllerTask,
    ) -> Result<AggregationControllerResult, CoreDagMlError> {
        call_py_bridge::<AggregationControllerTask, AggregationControllerResult>(
            &self.op_callback,
            task,
            "aggregation",
        )
    }

    fn invoke_split(
        &self,
        task: &dag_ml_core::SplitControllerTask,
        _data_provider: &dyn dag_ml_core::RuntimeDataProvider,
    ) -> Result<dag_ml_core::SplitControllerResult, CoreDagMlError> {
        call_py_bridge::<dag_ml_core::SplitControllerTask, dag_ml_core::SplitControllerResult>(
            &self.op_callback,
            task,
            "split",
        )
    }

    fn export_artifact_payload(
        &self,
        artifact_id: &dag_ml_core::ArtifactId,
    ) -> Result<Option<Vec<u8>>, CoreDagMlError> {
        let callback = self.artifact_callback.as_ref().ok_or_else(|| {
            CoreDagMlError::RuntimeValidation(format!(
                "Python runtime controller `{}` cannot export a raw portable artifact without artifact_callback",
                self.controller_id
            ))
        })?;
        let payload: Vec<u8> = call_python("artifact export", |py| {
            let request = to_py_object(
                py,
                &PyArtifactExportRequest {
                    operation: "export",
                    artifact_id,
                },
            )?;
            callback
                .bind(py)
                .call1((request,))
                .map_err(core_error_from_py)?
                .extract()
                .map_err(core_error_from_py)
        })?;
        if payload.is_empty() {
            return Err(CoreDagMlError::RuntimeValidation(
                "Python artifact_callback returned an empty raw payload".into(),
            ));
        }
        Ok(Some(payload))
    }

    fn hydrate_artifact_payload(
        &self,
        request: &ArtifactMaterializationRequest,
        payload: &[u8],
    ) -> Result<HandleRef, CoreDagMlError> {
        let callback = self.artifact_callback.as_ref().ok_or_else(|| {
            CoreDagMlError::RuntimeValidation(format!(
                "Python runtime controller `{}` cannot hydrate a raw portable artifact without artifact_callback",
                self.controller_id
            ))
        })?;
        let handle: HandleRef = call_python("artifact hydration", |py| {
            let hydration = PyArtifactHydrationRequest {
                operation: "hydrate",
                request,
                payload,
            };
            let object = to_py_object(py, &hydration)?;
            object
                .bind(py)
                .cast::<pyo3::types::PyDict>()
                .map_err(|error| CoreDagMlError::RuntimeValidation(error.to_string()))?
                .set_item("payload", pyo3::types::PyBytes::new(py, hydration.payload))
                .map_err(core_error_from_py)?;
            let returned = callback
                .bind(py)
                .call1((object,))
                .map_err(core_error_from_py)?;
            from_py_object(&returned)
        })?;
        if handle.owner_controller != self.controller_id
            || !matches!(handle.kind, HandleKind::Model | HandleKind::Artifact)
        {
            return Err(CoreDagMlError::RuntimeValidation(format!(
                "Python artifact_callback returned an invalid handle for controller `{}`",
                self.controller_id
            )));
        }
        Ok(handle)
    }

    fn release_hydrated_artifact_payload(&self, handle: &HandleRef) -> Result<(), CoreDagMlError> {
        let callback = self.artifact_callback.as_ref().ok_or_else(|| {
            CoreDagMlError::RuntimeValidation(format!(
                "Python runtime controller `{}` cannot release a raw portable artifact without artifact_callback",
                self.controller_id
            ))
        })?;
        if handle.owner_controller != self.controller_id {
            return Err(CoreDagMlError::RuntimeValidation(format!(
                "Python artifact_callback release handle is not owned by controller `{}`",
                self.controller_id
            )));
        }
        let response = call_py_bridge::<PyArtifactReleaseRequest<'_>, serde_json::Value>(
            callback,
            &PyArtifactReleaseRequest {
                operation: "release",
                handle,
            },
            "artifact release",
        )?;
        if !response.is_null() {
            return Err(CoreDagMlError::RuntimeValidation(
                "Python artifact_callback release must return null".to_string(),
            ));
        }
        Ok(())
    }
}

/// Map the host's explicit selection metric to the core metric kind.
/// `balanced_accuracy` matches nirs4all's default classification ranking metric.
fn parse_selection_metric(metric: &str) -> Result<RegressionMetricKind, CoreDagMlError> {
    match metric {
        "rmse" => Ok(RegressionMetricKind::Rmse),
        "accuracy" => Ok(RegressionMetricKind::Accuracy),
        "balanced_accuracy" => Ok(RegressionMetricKind::BalancedAccuracy),
        _ => Err(CoreDagMlError::CampaignValidation(format!(
            "unsupported in-process selection metric `{metric}`; expected rmse, accuracy or balanced_accuracy"
        ))),
    }
}

/// Build the in-process runtime controller registry: one [`PyOperatorController`]
/// per controller the plan references, all backed by the SAME host `op_callback`
/// (the host dispatches by node kind inside `run_node`, exactly as the subprocess
/// adapter does).
pub(crate) fn build_runtime_controllers(
    py: Python<'_>,
    plan: &ExecutionPlan,
    op_callback: &Py<PyAny>,
) -> Result<RuntimeControllerRegistry, CoreDagMlError> {
    build_runtime_controllers_with_artifact_callback(py, plan, op_callback, None)
}

/// Build the Python-backed registry with an optional portable-artifact bridge.
/// The bridge is deliberately separate from ordinary node execution: packages
/// with durable raw artifacts must opt in explicitly, while historical
/// host-sidecar controllers retain their fail-closed behavior.
pub(crate) fn build_runtime_controllers_with_artifact_callback(
    py: Python<'_>,
    plan: &ExecutionPlan,
    op_callback: &Py<PyAny>,
    artifact_callback: Option<&Py<PyAny>>,
) -> Result<RuntimeControllerRegistry, CoreDagMlError> {
    let mut runtime_controllers = RuntimeControllerRegistry::new();
    for controller_id in plan.controller_manifests.keys() {
        runtime_controllers.register(Box::new(PyOperatorController {
            controller_id: controller_id.clone(),
            op_callback: op_callback.clone_ref(py),
            artifact_callback: artifact_callback.map(|callback| callback.clone_ref(py)),
        }))?;
    }
    Ok(runtime_controllers)
}

/// The resolved REFIT target plus the non-selected variants' VALIDATION (OOF) reports, so the host
/// bundle can surface ALL variants' CV scores — not just the winner's. The winner's validation
/// reports come fresh from the real FIT_CV run, so only the LOSER variants' reports are carried here
/// (avoiding a duplicate `(node, variant, partition, fold, level)` key in the final `ScoreSet`).
#[derive(Debug)]
struct ResolvedRefitVariant {
    variant_id: VariantId,
    ranked_variant_ids: Vec<VariantId>,
    loser_validation_reports: Vec<RegressionMetricReport>,
    /// The non-selected variants' VALIDATION (OOF) PREDICTIONS, each re-tagged with its own variant
    /// id + content fingerprint, so the host can fill a LOSER variant's per-sample prediction rows
    /// (not just its scalar CV score). The WINNER's predictions come fresh from the real FIT_CV pass,
    /// so only the LOSERS' are carried here. Empty for param-variant / pinned / single-variant runs.
    loser_validation_predictions: Vec<VariantValidationPredictions>,
    /// `Some` only for operator-SELECT: the union plan PRUNED to the winning operator choice
    /// (merge, meta-model and inactive choices elided), on which the winner FIT_CV + REFIT must run
    /// instead of the stacking union. `None` for param-variant / pinned / single-variant runs (the
    /// union plan is the refit plan) — mirrors the CLI `ResolvedRefitVariant::pruned_plan`.
    pruned_plan: Option<ExecutionPlan>,
    /// The WINNER's operator-variant content fingerprint (Phase 5 `variant_label`): `Some(<sha256>)`
    /// for an operator-SELECT winner, `None` otherwise. Stamped onto the winner's fresh FIT_CV/REFIT
    /// reports so the WINNER report carries `variant_label`, not just the losers.
    winner_variant_label: Option<String>,
}

/// Run native OPERATOR-SELECT off the lowered operator-variant models, mirroring the CLI's
/// `resolve_operator_select`: score each choice on its PRUNED plan, return the winner together with
/// its pruned plan, the losers' OOF reports, and the winner's content fingerprint. Returns
/// `Ok(None)` when scoring is off (no host targets) so the caller falls back to the default. Keeps
/// The caller may subsequently refit several ranked candidates on their own pruned plans.
#[allow(clippy::too_many_arguments)]
fn resolve_operator_select(
    plan: &ExecutionPlan,
    operator_variant_models: &[OperatorVariantModel],
    run_id: &RunId,
    root_seed: u64,
    selection_metric: RegressionMetricKind,
    runtime_controllers: &RuntimeControllerRegistry,
    data_provider: &dyn RuntimeDataProvider,
    resource_limits: Option<&TrainingResourceLimits>,
) -> Result<Option<ResolvedRefitVariant>, CoreDagMlError> {
    let selected = select_best_operator_variant_outcome_from_models(
        plan,
        operator_variant_models,
        run_id,
        Some(root_seed),
        selection_metric,
        |pruned_plan, ctx| {
            ctx.resource_limits = resource_limits.cloned();
            SequentialScheduler
                .execute_campaign_phase_with_data_provider(
                    pruned_plan,
                    runtime_controllers,
                    data_provider,
                    ctx,
                    Phase::FitCv,
                )
                .map(|_results| ())
        },
    )?;
    let Some(outcome) = selected else {
        return Ok(None);
    };
    let ranked_variant_ids = outcome
        .decision
        .ranked_candidates
        .iter()
        .map(|candidate| VariantId::new(candidate.candidate_id.clone()))
        .collect::<dag_ml_core::Result<Vec<_>>>()?;
    let selection = outcome.selection;
    let variant_id = selection.selected_variant_id.clone();
    // The winner's content fingerprint (Phase 5) — recovered from its OWN report in the selection
    // loop (already stamped there) so the fresh winner FIT_CV/REFIT reports get the SAME label.
    let winner_variant_label = selection
        .validation_reports
        .iter()
        .find(|report| report.variant_id.as_ref() == Some(&variant_id))
        .and_then(|report| report.variant_label.clone());
    let loser_validation_reports = selection
        .validation_reports
        .into_iter()
        .filter(|report| report.variant_id.as_ref() != Some(&variant_id))
        .collect();
    // Keep only the LOSER variants' captured VALIDATION (OOF) predictions — the winner's come fresh
    // from the real FIT_CV pass below, so re-surfacing the transient ones would duplicate them.
    let loser_validation_predictions = selection
        .variant_validation_predictions
        .into_iter()
        .filter(|captured| captured.variant_id != variant_id)
        .collect();
    // Recompute the complete winning combination so FIT_CV + REFIT use all selected branches.
    let pruned_plan =
        pruned_plan_for_operator_variant(plan, operator_variant_models, &variant_id, root_seed)?;
    Ok(Some(ResolvedRefitVariant {
        ranked_variant_ids,
        variant_id,
        loser_validation_reports,
        loser_validation_predictions,
        pruned_plan: Some(pruned_plan),
        winner_variant_label,
    }))
}

/// Rebuild the PRUNED plan for a chosen operator combination by re-enumerating
/// the product deterministically, then pruning all inactive choices.
fn pruned_plan_for_operator_variant(
    union_plan: &ExecutionPlan,
    models: &[OperatorVariantModel],
    variant_id: &VariantId,
    root_seed: u64,
) -> Result<ExecutionPlan, CoreDagMlError> {
    let variants = enumerate_operator_variants(models, Some(root_seed))?;
    let variant = variants
        .iter()
        .find(|variant| &variant.variant_id == variant_id)
        .ok_or_else(|| {
            CoreDagMlError::RuntimeValidation(format!(
                "operator-SELECT winner `{variant_id}` not found in enumerated variants"
            ))
        })?;
    pruned_plan_for_operator_models(union_plan, models, variant)
}

/// Resolve the variant REFIT targets, mirroring the CLI's `resolve_refit_variant`:
///
/// * when the spec carries operator-variant models (a DSL operator generator), run native
///   OPERATOR-SELECT — each choice scored on its PRUNED plan; the winner FIT_CV + REFITs on its
///   pruned plan (winner-ONLY refit), or
/// * otherwise, a multi-variant plan runs one single-variant FIT_CV per variant and refits the best
///   by `selection_metric` (Mechanism A), or
/// * a single-variant plan refits that variant (or the default when native scoring is off).
#[allow(clippy::too_many_arguments)]
fn resolve_refit_variant(
    plan: &ExecutionPlan,
    operator_variant_models: &[OperatorVariantModel],
    run_id: &RunId,
    root_seed: u64,
    selection_metric: RegressionMetricKind,
    runtime_controllers: &RuntimeControllerRegistry,
    data_provider: &dyn RuntimeDataProvider,
    resource_limits: Option<&TrainingResourceLimits>,
) -> Result<ResolvedRefitVariant, CoreDagMlError> {
    if !operator_variant_models.is_empty() {
        if let Some(resolved) = resolve_operator_select(
            plan,
            operator_variant_models,
            run_id,
            root_seed,
            selection_metric,
            runtime_controllers,
            data_provider,
            resource_limits,
        )? {
            return Ok(resolved);
        }
        // Operator scoring was off (no host targets): fall back to the union plan's default variant,
        // exactly today's behavior for unscored runs.
    }
    if plan.variants.len() > 1 {
        let selected = select_best_variant_outcome_by_cv(
            plan,
            run_id,
            Some(root_seed),
            selection_metric,
            |variant_plan, ctx| {
                ctx.resource_limits = resource_limits.cloned();
                SequentialScheduler
                    .execute_campaign_phase_with_data_provider(
                        variant_plan,
                        runtime_controllers,
                        data_provider,
                        ctx,
                        Phase::FitCv,
                    )
                    .map(|_results| ())
            },
        )?;
        if let Some(outcome) = selected {
            let selection = outcome.selection;
            let variant_id = selection.selected_variant_id.clone();
            let ranked_variant_ids = outcome
                .decision
                .ranked_candidates
                .iter()
                .map(|candidate| VariantId::new(candidate.candidate_id.clone()))
                .collect::<dag_ml_core::Result<Vec<_>>>()?;
            // Keep only the LOSER variants' reports — the winner's come from the real FIT_CV run.
            let loser_validation_reports = selection
                .validation_reports
                .into_iter()
                .filter(|report| report.variant_id.as_ref() != Some(&variant_id))
                .collect();
            let loser_validation_predictions = selection
                .variant_validation_predictions
                .into_iter()
                .filter(|captured| captured.variant_id != variant_id)
                .collect();
            return Ok(ResolvedRefitVariant {
                ranked_variant_ids,
                variant_id,
                loser_validation_reports,
                loser_validation_predictions,
                pruned_plan: None,
                winner_variant_label: None,
            });
        }
    }
    let variant_id = plan
        .variants
        .first()
        .map(|variant| variant.variant_id.clone())
        .ok_or_else(|| {
            CoreDagMlError::RuntimeValidation("execution plan has no variants to refit".to_string())
        })?;
    Ok(ResolvedRefitVariant {
        ranked_variant_ids: Vec::new(),
        variant_id,
        loser_validation_reports: Vec::new(),
        loser_validation_predictions: Vec::new(),
        pruned_plan: None,
        winner_variant_label: None,
    })
}

/// Build the additive synthetic frames that surface one LOSER variant's captured VALIDATION (OOF)
/// predictions, each TAGGED with the loser's `variant_id` + `variant_label` so the host routes them
/// to ITS OWN variant (no cross-variant mixing). One frame per per-fold prediction block (paired
/// POSITION-FOR-POSITION with its id-matched y_true), plus one frame for the cross-fold OOF AVERAGE
/// block — exactly the shape the host's `_index_sample_blocks` reads for the winner (per-fold
/// `predictions` + `regression_targets`; the avg as a sample-level `aggregated_predictions` block).
/// The blocks are the loser's OWN validation predictions, surfaced for host display only — they never
/// feed a training/feature path.
fn surface_loser_validation_frames(
    captured: &VariantValidationPredictions,
) -> Vec<serde_json::Value> {
    let mut frames = Vec::new();
    let variant_id = captured.variant_id.as_str();
    for (block, target) in captured
        .predictions
        .iter()
        .zip(captured.regression_targets.iter())
    {
        frames.push(serde_json::json!({
            "node_id": block.producer_node,
            "variant_id": variant_id,
            "variant_label": captured.variant_label,
            "predictions": [block],
            "regression_targets": [target],
        }));
    }
    for oof in &captured.oof_averages {
        frames.push(serde_json::json!({
            "node_id": oof.predictions.producer_node,
            "variant_id": variant_id,
            "variant_label": captured.variant_label,
            "aggregated_predictions": [oof.predictions],
            "regression_targets": [oof.y_true],
        }));
    }
    frames
}

/// Run a CV + refit campaign IN-PROCESS through the existing runtime, dispatching
/// operator execution back to Python while the data path stays entirely in Rust
/// via the SAME envelope-based [`InMemoryDataProvider`] the subprocess CLI uses.
///
/// * `dsl_json` — the executable compat DSL (carries the embedded `fold_set` in
///   `split_invocation` and the model `data_bindings`, exactly as the host
///   `assemble_cv_refit_dsl` builds for the subprocess path).
/// * `envelope_json` — the [`ExternalDataPlanEnvelope`]; its coordinator
///   relations + the DSL fold set drive `data_views` production.
/// * `controller_manifests_json` — the controller manifest list.
/// * `op_callback` — the host bridge running one [`NodeTask`] (`run_node`).
/// * `selection_metric` — `rmse` | `accuracy` | `balanced_accuracy`, used only
///   for native multi-variant SELECT (validated even for single-variant plans).
/// * `root_seed` — optional native control seed for view keys and task RNG;
///   omitting it preserves the historical zero-seed campaign.
///
/// Returns a JSON object `{ "node_results": [...], "scores": <ScoreSet|null> }`.
/// `scores` is byte-identical to the subprocess bundle's `scores`, so the host
/// maps it into the same `RunResult`.
#[pyfunction(signature = (
    dsl_json,
    envelope_json,
    controller_manifests_json,
    op_callback,
    selection_metric,
    resource_limits_json = None,
    refit = true,
    refit_top_k = 1,
    view_callback = None,
    root_seed = 0,
))]
#[allow(clippy::too_many_arguments)]
pub fn run_cv_refit_in_process(
    py: Python<'_>,
    dsl_json: &str,
    envelope_json: &str,
    controller_manifests_json: &str,
    op_callback: Py<PyAny>,
    selection_metric: &str,
    resource_limits_json: Option<&str>,
    refit: bool,
    refit_top_k: usize,
    view_callback: Option<Py<PyAny>>,
    root_seed: u64,
) -> PyResult<String> {
    run_cv_refit_in_process_impl(
        py,
        dsl_json,
        envelope_json,
        controller_manifests_json,
        None,
        op_callback,
        selection_metric,
        resource_limits_json,
        refit,
        refit_top_k,
        view_callback,
        root_seed,
    )
}

/// Run a CV + refit campaign IN-PROCESS after binding native training-loss
/// role references into the execution plan.
///
/// This is the same scheduler path as [`run_cv_refit_in_process`], with one
/// additional native step: the supplied roles replace `NodePlan.training_losses`
/// via [`ExecutionPlan::with_training_losses`] before any `NodeTask` is built.
/// The roles remain contract data; process-local callable resolution still
/// happens in the host callback that receives the exact native `NodeTask`.
#[pyfunction]
#[allow(dead_code)]
pub fn run_cv_refit_in_process_with_training_losses(
    py: Python<'_>,
    dsl_json: &str,
    envelope_json: &str,
    controller_manifests_json: &str,
    training_loss_roles_json: &str,
    op_callback: Py<PyAny>,
    selection_metric: &str,
) -> PyResult<String> {
    run_cv_refit_in_process_impl(
        py,
        dsl_json,
        envelope_json,
        controller_manifests_json,
        Some(training_loss_roles_json),
        op_callback,
        selection_metric,
        None,
        true,
        1,
        None,
        0,
    )
}

/// Run CV + REFIT, capture the selected execution bundle, then execute one
/// closed terminal PREDICT replay against a V2 `predict_cohort`.
///
/// Unlike [`run_cv_refit_in_process`], this route does not surface mutable
/// phase frames for a host to replay.  The selected variant and REFIT artifacts
/// are captured into an [`ExecutionBundle`] in Rust, then
/// [`execute_terminal_prediction`] reuses the same in-memory artifact store for
/// exactly one `PREDICT` phase.  A valid V1 envelope remains accepted by the
/// frozen CV/REFIT API, but is deliberately refused here.
///
/// Returns `{ "execution_bundle", "terminal_prediction", "terminal_receipt" }`.
#[pyfunction]
pub fn run_cv_refit_predict_in_process(
    py: Python<'_>,
    dsl_json: &str,
    envelope_json: &str,
    controller_manifests_json: &str,
    op_callback: Py<PyAny>,
    selection_metric: &str,
    terminal_selector_json: &str,
) -> PyResult<String> {
    let metric = parse_selection_metric(selection_metric).map_err(py_core_error)?;

    // The V2 boundary is checked before a plan is compiled or any callback is
    // invoked.  This prevents a valid frozen V1 envelope from accidentally
    // entering a terminal PREDICT operation through the legacy CV/REFIT path.
    let envelope: ExternalDataPlanEnvelope = dag_ml_core::canonical::deserialize_external_contract(
        envelope_json,
        "external data-plan envelope",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(py_core_error)?;
    dag_ml_core::require_terminal_predict_cohort(&envelope).map_err(py_core_error)?;

    let dsl_spec = parse_pipeline_dsl_json(dsl_json.as_bytes()).map_err(py_core_error)?;
    let dsl_spec = fan_out_data_aware_branches(&dsl_spec, &envelope).map_err(py_core_error)?;
    let manifests =
        crate::strict_json_input::<Vec<dag_ml_core::ControllerManifest>>(controller_manifests_json)
            .map_err(py_serde_error)?;
    let mut controller_registry = ControllerRegistry::new();
    for manifest in &manifests {
        controller_registry
            .register(manifest.clone())
            .map_err(py_core_error)?;
    }
    let compiled = compile_pipeline_dsl_with_generation_and_controller_registry(
        &dsl_spec,
        &controller_registry,
    )
    .map_err(py_core_error)?;
    let operator_variant_models =
        compile_operator_variant_models(&dsl_spec).map_err(py_core_error)?;
    let plan = build_execution_plan(
        format!("plan:{}", dsl_spec.id),
        compiled.graph,
        compiled.campaign_template,
        &controller_registry,
    )
    .map_err(py_core_error)?;

    plan.campaign
        .validate_data_envelope_relations(&envelope)
        .map_err(py_core_error)?;
    let selector: TerminalPredictionSelector =
        dag_ml_core::canonical::deserialize_external_contract(
            terminal_selector_json,
            "terminal prediction selector",
            CoreDagMlError::RuntimeValidation,
        )
        .map_err(py_core_error)?;
    // This must happen before variant resolution, CV, REFIT, or construction
    // of the Python callback runtime.  A terminal request that cannot ever be
    // replayed is a preflight refusal, not a partial training attempt.
    validate_terminal_prediction_preflight(&plan, &envelope, &selector).map_err(py_core_error)?;
    let data_provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data.provider").map_err(py_core_error)?,
        envelope.clone(),
    )
    .map_err(py_core_error)?;
    let runtime_controllers =
        build_runtime_controllers(py, &plan, &op_callback).map_err(py_core_error)?;
    let run_id =
        RunId::new(format!("run:{}:in-process-terminal", dsl_spec.id)).map_err(py_core_error)?;
    let root_seed = plan.campaign.root_seed.unwrap_or(0);

    let resolved = resolve_refit_variant(
        &plan,
        &operator_variant_models,
        &run_id,
        root_seed,
        metric,
        &runtime_controllers,
        &data_provider,
        None,
    )
    .map_err(py_core_error)?;
    let selected_variant_id = resolved.variant_id;
    let loser_validation_reports = resolved.loser_validation_reports;
    let winner_variant_label = resolved.winner_variant_label;
    let refit_plan = resolved.pruned_plan.as_ref().unwrap_or(&plan);

    let mut artifact_store = InMemoryArtifactStore::new();
    let mut ctx = RunContext::new(run_id, Some(root_seed));
    ctx.variant_id = Some(selected_variant_id.clone());
    let _fit_cv_results = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            refit_plan,
            &runtime_controllers,
            &data_provider,
            &mut ctx,
            Phase::FitCv,
        )
        .map_err(py_core_error)?;
    let _refit_results = SequentialScheduler
        .execute_campaign_phase_with_data_provider_and_artifact_store(
            refit_plan,
            &runtime_controllers,
            &data_provider,
            &mut artifact_store,
            &mut ctx,
            Phase::Refit,
        )
        .map_err(py_core_error)?;

    // The bundle captures exactly the winner's REFIT artifacts.  Scores are
    // computed before PREDICT so this terminal external cohort can never alter
    // CV selection evidence.
    ctx.collect_cross_fold_validation_scores(plan_oof_partition_mode(refit_plan))
        .map_err(py_core_error)?;
    ctx.collect_cross_fold_train_scores(metric)
        .map_err(py_core_error)?;
    ctx.collect_cross_fold_test_scores(metric)
        .map_err(py_core_error)?;
    let mut scores = ctx.build_score_set(refit_plan.id.clone(), None);
    dag_ml_core::finalize_variant_scores(
        &mut scores,
        &refit_plan.id,
        winner_variant_label.as_deref(),
        loser_validation_reports,
    );
    let mut bundle = build_execution_bundle(
        BundleId::new(format!("bundle:{}:in-process-terminal", dsl_spec.id))
            .map_err(py_core_error)?,
        refit_plan,
        Some(selected_variant_id),
        Default::default(),
        artifact_store.refit_artifacts(),
    )
    .map_err(py_core_error)?;
    bundle.scores = scores;
    if !ctx.residual_gate_records().is_empty() {
        bundle.metadata.insert(
            "residual_gates".to_string(),
            serde_json::to_value(ctx.residual_gate_records()).map_err(py_serde_error)?,
        );
    }

    let terminal = execute_terminal_prediction(
        TerminalPredictionReplay {
            plan: refit_plan,
            bundle: &bundle,
            envelope: &envelope,
            selector: &selector,
            controllers: &runtime_controllers,
            data_provider: &data_provider,
            artifact_store: &artifact_store,
        },
        &mut ctx,
    )
    .map_err(py_core_error)?;

    serde_json::to_string(&serde_json::json!({
        "execution_bundle": bundle,
        "terminal_prediction": terminal.prediction(),
        "terminal_receipt": terminal.receipt(),
    }))
    .map_err(py_serde_error)
}

/// Parse and validate explicit-phase and CV budgets with the shared native contract.
fn phase_resource_limits(
    resource_limits_json: Option<&str>,
) -> PyResult<Option<TrainingResourceLimits>> {
    let resources = resource_limits_json
        .map(crate::strict_json_input::<TrainingResourceLimits>)
        .transpose()
        .map_err(py_serde_error)?;
    if let Some(resources) = &resources {
        resources
            .validate(&dag_ml_core::TrainingSchedulerOptions {
                kind: dag_ml_core::TrainingSchedulerKind::Sequential,
                backend: None,
                workers: 1,
            })
            .map_err(py_core_error)?;
    }
    Ok(resources)
}

/// Validate the shared CV + REFIT execution options.
fn cv_refit_options(
    selection_metric: &str,
    resource_limits_json: Option<&str>,
    refit: bool,
    refit_top_k: usize,
) -> PyResult<(RegressionMetricKind, Option<TrainingResourceLimits>)> {
    if refit_top_k == 0 || (!refit && refit_top_k != 1) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "refit_top_k must be positive and requires refit enabled",
        ));
    }
    let metric = parse_selection_metric(selection_metric).map_err(py_core_error)?;
    // Keep the legacy Python exception for the previously exposed CPU guard.
    if resource_limits_json
        .map(crate::strict_json_input::<TrainingResourceLimits>)
        .transpose()
        .map_err(py_serde_error)?
        .is_some_and(|resources| resources.cpu_threads == 0)
    {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "resource limits require cpu_threads >= 1",
        ));
    }
    let resource_limits = phase_resource_limits(resource_limits_json)?;
    Ok((metric, resource_limits))
}

/// One compiled CV + REFIT campaign: its plan, operator-variant models and
/// the envelope whose relations the plan's folds were validated against.
struct CvRefitCampaign {
    dsl_id: String,
    plan: ExecutionPlan,
    operator_variant_models: Vec<OperatorVariantModel>,
    envelope: ExternalDataPlanEnvelope,
}

/// Compile a CV + REFIT campaign exactly as the CLI's
/// `build_plan_from_dsl_path_with_envelope`: read the envelope first (data-aware
/// branch fan-out discovers partition values from its coordinator relations),
/// compile with the controller registry, lower the operator-level generators
/// into operator-variant models (the SAME additive derivation the CLI runs; it
/// does not touch the compiled graph, OOF lanes or fingerprints), build the
/// plan and validate the envelope relations against the campaign folds.
fn compile_cv_refit_campaign(
    dsl_json: &str,
    envelope: ExternalDataPlanEnvelope,
    controller_registry: &ControllerRegistry,
) -> Result<CvRefitCampaign, CoreDagMlError> {
    let dsl_spec = parse_pipeline_dsl_json(dsl_json.as_bytes())?;
    let dsl_spec = fan_out_data_aware_branches(&dsl_spec, &envelope)?;
    let compiled = compile_pipeline_dsl_with_generation_and_controller_registry(
        &dsl_spec,
        controller_registry,
    )?;
    let operator_variant_models = compile_operator_variant_models(&dsl_spec)?;
    let plan = build_execution_plan(
        format!("plan:{}", dsl_spec.id),
        compiled.graph,
        compiled.campaign_template,
        controller_registry,
    )?;
    plan.campaign.validate_data_envelope_relations(&envelope)?;
    Ok(CvRefitCampaign {
        dsl_id: dsl_spec.id,
        plan,
        operator_variant_models,
        envelope,
    })
}

/// Outcome of [`execute_cv_refit`]: the host payload and every REFIT
/// artifact record the run captured (the selected variant first).
struct CvRefitRun {
    payload: serde_json::Value,
    /// Read by the callback-free Methods twin, which exports their payloads.
    #[cfg_attr(not(feature = "methods-optimizer"), allow(dead_code))]
    refit_artifacts: Vec<dag_ml_core::RefitArtifactRecord>,
}

/// Run one compiled campaign through the runtime, mirroring the CLI's
/// `build_bundle_from_cv_then_captured_refit`: native operator-SELECT (when
/// the spec carries an operator generator) or param-variant SELECT (when
/// multi-variant), then the winner FIT_CV + REFIT in ONE RunContext, then
/// score. For operator-SELECT the winner runs on its PRUNED plan (merge +
/// meta-model + inactive choices elided), not the stacking union.
#[allow(clippy::too_many_arguments)]
fn execute_cv_refit(
    campaign: &CvRefitCampaign,
    runtime_controllers: &RuntimeControllerRegistry,
    data_provider: &dyn RuntimeDataProvider,
    metric: RegressionMetricKind,
    resource_limits: Option<TrainingResourceLimits>,
    refit: bool,
    refit_top_k: usize,
    root_seed: u64,
) -> Result<CvRefitRun, CoreDagMlError> {
    let plan = &campaign.plan;
    if let Some(policy) = dag_ml_core::target_domain::TargetDomainPolicy::from_metadata(
        &plan.graph_plan.graph.metadata,
    )? {
        if !refit
            || refit_top_k != 1
            || !matches!(
                metric,
                RegressionMetricKind::Accuracy
                    | RegressionMetricKind::BalancedAccuracy
                    | RegressionMetricKind::F1
            )
        {
            return Err(CoreDagMlError::RuntimeValidation(
                "fold-local target domains require one final refit and a classification metric"
                    .into(),
            ));
        }
        if !plan
            .graph_plan
            .graph
            .nodes
            .iter()
            .any(|node| node.id == policy.node_id)
        {
            return Err(CoreDagMlError::RuntimeValidation(
                "fold-local domain producer is absent".into(),
            ));
        }
    }

    let operator_variant_models = &campaign.operator_variant_models;
    let run_id = RunId::new(format!("run:{}:in-process", campaign.dsl_id))?;

    let resolved = resolve_refit_variant(
        plan,
        operator_variant_models,
        &run_id,
        root_seed,
        metric,
        runtime_controllers,
        data_provider,
        resource_limits.as_ref(),
    )?;
    let selected_variant_id = resolved.variant_id;
    let additional_variant_ids = resolved
        .ranked_variant_ids
        .into_iter()
        .filter(|variant_id| *variant_id != selected_variant_id)
        .take(refit_top_k.saturating_sub(1))
        .collect::<Vec<_>>();
    let loser_validation_reports = resolved.loser_validation_reports;
    let additional_variant_labels = loser_validation_reports
        .iter()
        .filter_map(|report| Some((report.variant_id.clone()?, report.variant_label.clone()?)))
        .collect::<BTreeMap<_, _>>();
    let loser_validation_predictions = resolved.loser_validation_predictions;
    let winner_variant_label = resolved.winner_variant_label;
    // For operator-SELECT the winner FIT_CV + REFIT run on the WINNER's PRUNED plan; for all other
    // paths the union plan IS the refit plan.
    let refit_plan = resolved.pruned_plan.as_ref().unwrap_or(plan);

    let mut ctx = RunContext::new(run_id.clone(), Some(root_seed));
    ctx.variant_id = Some(selected_variant_id.clone());
    ctx.resource_limits = resource_limits.clone();

    let fit_cv_results = SequentialScheduler.execute_campaign_phase_with_data_provider(
        refit_plan,
        runtime_controllers,
        data_provider,
        &mut ctx,
        Phase::FitCv,
    )?;

    let mut refit_artifacts = Vec::new();
    let refit_results = if refit {
        let mut artifact_store = InMemoryArtifactStore::new();
        let results = SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                refit_plan,
                runtime_controllers,
                data_provider,
                &mut artifact_store,
                &mut ctx,
                Phase::Refit,
            )?;
        refit_artifacts.extend(artifact_store.refit_artifacts());
        results
    } else {
        Vec::new()
    };

    // Score: collect the cross-fold OOF average (cv_best_score) + the REFIT
    // final/test reports. The loser variants' VALIDATION (OOF) reports captured
    // during native SELECT are merged in FIRST (each tagged its own variant_id,
    // REPORT-ONLY — they carry no predictions/handles), so the bundle surfaces
    // every variant's CV score, not just the winner's. Then build the native
    // ScoreSet the host maps to a RunResult — identical to the CLI's
    // `bundle.scores`.
    ctx.collect_cross_fold_validation_scores(plan_oof_partition_mode(refit_plan))?;
    ctx.collect_cross_fold_train_scores(metric)?;
    ctx.collect_cross_fold_test_scores(metric)?;
    let mut scores = ctx.build_score_set(refit_plan.id.clone(), None);
    // Phase 5: the winner reports come from the REAL winner FIT_CV/REFIT pass above (not the
    // transient selection loop), so stamp the winner's operator-variant content fingerprint on them
    // BEFORE merging the (already-labeled) loser reports — so the WINNER report carries
    // `variant_label`, not just the losers.
    dag_ml_core::finalize_variant_scores(
        &mut scores,
        &refit_plan.id,
        winner_variant_label.as_deref(),
        loser_validation_reports,
    );

    let mut node_results = fit_cv_results;
    node_results.extend(refit_results);
    for variant_id in &additional_variant_ids {
        let extra_pruned_plan = if !operator_variant_models.is_empty() {
            Some(pruned_plan_for_operator_variant(
                plan,
                operator_variant_models,
                variant_id,
                root_seed,
            )?)
        } else {
            None
        };
        let extra_plan = extra_pruned_plan.as_ref().unwrap_or(refit_plan);
        let mut extra_ctx = RunContext::new(run_id.clone(), Some(root_seed));
        extra_ctx.variant_id = Some(variant_id.clone());
        extra_ctx.resource_limits = resource_limits.clone();
        SequentialScheduler.execute_campaign_phase_with_data_provider(
            extra_plan,
            runtime_controllers,
            data_provider,
            &mut extra_ctx,
            Phase::FitCv,
        )?;
        let mut extra_store = InMemoryArtifactStore::new();
        let extra_results = SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                extra_plan,
                runtime_controllers,
                data_provider,
                &mut extra_store,
                &mut extra_ctx,
                Phase::Refit,
            )?;
        if extra_store.is_empty() {
            return Err(CoreDagMlError::RuntimeValidation(format!(
                "additional refit for `{variant_id}` captured no artifacts"
            )));
        }
        refit_artifacts.extend(extra_store.refit_artifacts());
        node_results.extend(extra_results);
        if let Some(mut extra_scores) = extra_ctx.build_score_set(refit_plan.id.clone(), None) {
            for report in &mut extra_scores.reports {
                report.variant_label = additional_variant_labels.get(variant_id).cloned();
            }
            extra_scores
                .reports
                .retain(|report| report.partition != dag_ml_core::PredictionPartition::Validation);
            if let Some(primary_scores) = scores.as_mut() {
                primary_scores.reports.extend(extra_scores.reports);
            } else if !extra_scores.reports.is_empty() {
                scores = Some(extra_scores);
            }
        }
    }

    // ADDITIVELY surface the per-sample cross-fold OOF AVERAGE so the host fills the
    // `(validation, avg)` row's y_pred (it had only the scalar OOF report before). Each
    // `OofAverageBlock` becomes a synthetic NodeResult frame carrying the SAMPLE-level
    // `aggregated_predictions` block (producer / validation / `avg`) + its id-matched sample-level
    // `regression_targets` y_true — the exact shape `result._index_sample_blocks` reads. The block
    // holds the SAME averaged values the scalar was computed from (purely additive; no score,
    // `num_predictions` or existing block changes), and never feeds a training/feature path.
    let node_results = serde_json::to_value(&node_results)
        .map_err(|error| CoreDagMlError::RuntimeValidation(error.to_string()))?;
    let mut node_results = match node_results {
        serde_json::Value::Array(frames) => frames,
        other => vec![other],
    };
    for oof in ctx
        .oof_average_blocks
        .iter()
        .chain(&ctx.test_ensemble_blocks)
        .chain(&ctx.train_ensemble_blocks)
    {
        node_results.push(serde_json::json!({
            "node_id": oof.predictions.producer_node,
            "aggregated_predictions": [oof.predictions],
            "regression_targets": [oof.y_true],
        }));
    }

    // ADDITIVELY surface each LOSER variant's per-fold VALIDATION (OOF) predictions so the host can
    // fill that variant's per-sample prediction rows (it had only the loser's scalar OOF report
    // before). Each loser's captured per-fold `PredictionBlock` (paired POSITION-FOR-POSITION with
    // its id-matched y_true) + cross-fold OOF AVERAGE block becomes a synthetic frame TAGGED with
    // the loser's `variant_id` + `variant_label`, so the host routes a loser's frames to ITS OWN
    // variant (NO cross-variant mixing). These are the loser's OWN validation (OOF) predictions —
    // for host persistence/display only, never fed as a training feature / across a `requires_oof`
    // edge (strictly additive, analogous to the OOF-average block above).
    for captured in &loser_validation_predictions {
        node_results.extend(surface_loser_validation_frames(captured));
    }

    Ok(CvRefitRun {
        payload: serde_json::json!({
            "node_results": node_results,
            "scores": scores,
            "residual_gates": ctx.residual_gate_records(),
            "refit_enabled": refit,
            "selected_refit_variant_ids": std::iter::once(&selected_variant_id).chain(additional_variant_ids.iter()).collect::<Vec<_>>(),
            "variant_catalog": plan.variants,
        }),
        refit_artifacts,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_cv_refit_in_process_impl(
    py: Python<'_>,
    dsl_json: &str,
    envelope_json: &str,
    controller_manifests_json: &str,
    training_loss_roles_json: Option<&str>,
    op_callback: Py<PyAny>,
    selection_metric: &str,
    resource_limits_json: Option<&str>,
    refit: bool,
    refit_top_k: usize,
    view_callback: Option<Py<PyAny>>,
    root_seed: u64,
) -> PyResult<String> {
    if view_callback
        .as_ref()
        .is_some_and(|callback| !callback.bind(py).is_callable())
    {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "view_callback must be callable".into(),
        )));
    }
    let (metric, resource_limits) =
        cv_refit_options(selection_metric, resource_limits_json, refit, refit_top_k)?;
    let manifests =
        crate::strict_json_input::<Vec<dag_ml_core::ControllerManifest>>(controller_manifests_json)
            .map_err(py_serde_error)?;
    let mut controller_registry = ControllerRegistry::new();
    for manifest in &manifests {
        controller_registry
            .register(manifest.clone())
            .map_err(py_core_error)?;
    }
    let envelope: ExternalDataPlanEnvelope =
        crate::strict_json_input(envelope_json).map_err(py_serde_error)?;
    let mut campaign = compile_cv_refit_campaign(dsl_json, envelope, &controller_registry)
        .map_err(py_core_error)?;
    if let Some(training_loss_roles_json) = training_loss_roles_json {
        let roles: Vec<TrainingLossRoleReference> =
            crate::strict_json_input(training_loss_roles_json).map_err(py_serde_error)?;
        campaign.plan = campaign
            .plan
            .with_training_losses(roles)
            .map_err(py_core_error)?;
    }
    // The SAME Rust data provider the CLI uses (`data_provider_for_training_envelope`):
    // data_views / sample_ids are produced identically to the subprocess path.
    let static_provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data.provider").map_err(py_core_error)?,
        campaign.envelope.clone(),
    )
    .map_err(py_core_error)?;
    let generated_receipts = view_callback
        .as_ref()
        .map(|_| Arc::new(Mutex::new(BTreeMap::new())));
    let data_provider: Box<dyn RuntimeDataProvider> = match view_callback {
        Some(callback) => Box::new(PyViewDataProvider {
            inner: static_provider,
            callback,
            receipts: Arc::clone(
                generated_receipts
                    .as_ref()
                    .expect("receipt registry initialized"),
            ),
        }),
        None => Box::new(static_provider),
    };
    let runtime_controllers =
        build_runtime_controllers(py, &campaign.plan, &op_callback).map_err(py_core_error)?;
    let mut run = execute_cv_refit(
        &campaign,
        &runtime_controllers,
        data_provider.as_ref(),
        metric,
        resource_limits,
        refit,
        refit_top_k,
        root_seed,
    )
    .map_err(py_core_error)?;
    if let Some(receipts) = generated_receipts {
        let manifest =
            generated_view_manifest(&*lock_generated_receipts(&receipts).map_err(py_core_error)?)
                .map_err(py_core_error)?;
        let payload = run.payload.as_object_mut().ok_or_else(|| {
            py_core_error(CoreDagMlError::RuntimeValidation(
                "CV/refit result has no object payload for generated view manifest".into(),
            ))
        })?;
        payload.insert("generated_view_manifest".to_string(), manifest);
    }
    serde_json::to_string(&run.payload).map_err(py_serde_error)
}

/// Run a CV + REFIT campaign IN-PROCESS with NO Python callback: every
/// executable node is a native Methods controller (the n4m role estimators
/// derived from the configured libn4m's live manifest, plus Methods PLS and
/// Ridge).
///
/// The callback-free twin of [`run_cv_refit_in_process`]: the SAME campaign
/// compilation, envelope-based data views, variant SELECT, FIT_CV, REFIT and
/// scoring, with the numeric rows supplied up front.
///
/// * `dsl_json` — the executable DSL. Its nodes name methods as
///   `n4m:<method_id>` operators whose `method_id` parameter is set; they are
///   resolved through controller manifests derived natively from libn4m.
/// * `envelope_json` — the [`ExternalDataPlanEnvelope`]. Native Methods
///   training is target-bound: the envelope must carry its relation, data
///   content and target content fingerprints.
/// * `methods_inputs_json` — strict `{node_id.input_name: {sample_ids, x, y,
///   target_names}}` rows, exactly covering the plan's data bindings; the
///   scheduler selects rows by identity, never by position.
/// * `methods_library_path` — the exact absolute libn4m file.
///
/// Returns `(payload_json, refit_payloads)`: the payload has the same shape
/// as [`run_cv_refit_in_process`] plus `refit_artifacts` (the REFIT artifact
/// records), and `refit_payloads` maps each record's artifact id to its raw
/// N4ME bytes.
#[pyfunction]
#[pyo3(signature = (
    dsl_json,
    envelope_json,
    methods_inputs_json,
    methods_library_path,
    selection_metric,
    resource_limits_json = None,
    refit = true,
    refit_top_k = 1,
))]
#[allow(clippy::too_many_arguments)]
pub fn run_cv_refit_methods_in_process<'py>(
    py: Python<'py>,
    dsl_json: &str,
    envelope_json: &str,
    methods_inputs_json: &str,
    methods_library_path: &str,
    selection_metric: &str,
    resource_limits_json: Option<&str>,
    refit: bool,
    refit_top_k: usize,
) -> PyResult<(String, Bound<'py, pyo3::types::PyDict>)> {
    #[cfg(not(feature = "methods-optimizer"))]
    {
        let _ = (
            py,
            dsl_json,
            envelope_json,
            methods_inputs_json,
            methods_library_path,
            selection_metric,
            resource_limits_json,
            refit,
            refit_top_k,
        );
        Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "Methods CV/REFIT support is absent from this dag-ml binding; install a wheel rebuilt with the `methods-optimizer` feature".to_string(),
        )))
    }
    #[cfg(feature = "methods-optimizer")]
    {
        use pyo3::types::{PyBytes, PyDict};

        let (metric, resource_limits) =
            cv_refit_options(selection_metric, resource_limits_json, refit, refit_top_k)?;
        let runtime = dag_ml_core::MethodsRuntime::configure(methods_library_path)
            .map_err(|error| py_core_error(CoreDagMlError::RuntimeValidation(error.to_string())))?;
        let controller_registry = dag_ml_core::derive_host_controller_registry(
            &dag_ml_core::methods_estimator_host_controller_specs(&runtime)
                .map_err(py_core_error)?,
        )
        .map_err(py_core_error)?;
        let envelope: ExternalDataPlanEnvelope =
            crate::strict_json_input(envelope_json).map_err(py_serde_error)?;
        let campaign = compile_cv_refit_campaign(dsl_json, envelope, &controller_registry)
            .map_err(py_core_error)?;
        crate::training::require_native_methods_controllers(
            &campaign.plan,
            "native Methods CV/REFIT",
        )
        .map_err(py_core_error)?;
        let bindings = campaign
            .plan
            .node_plans
            .values()
            .flat_map(|node_plan| node_plan.data_bindings.iter().cloned())
            .collect::<Vec<_>>();
        let inputs = crate::training::parse_strict_json::<
            BTreeMap<String, crate::training::MethodsTrainingInputJson>,
        >(methods_inputs_json, "native Methods CV/REFIT input map")?
        .into_iter()
        .map(|(key, input)| {
            Ok((
                key,
                crate::training::methods_dataset_from_json(input, false)?,
            ))
        })
        .collect::<dag_ml_core::Result<BTreeMap<_, _>>>()
        .map_err(py_core_error)?;
        let data_provider = crate::training::MethodsInputProvider::new(
            InMemoryDataProvider::with_envelope(
                ControllerId::new("controller:data.provider").map_err(py_core_error)?,
                campaign.envelope.clone(),
            )
            .map_err(py_core_error)?,
            &bindings,
            inputs,
        )
        .map_err(py_core_error)?;
        let mut runtime_controllers = RuntimeControllerRegistry::new();
        dag_ml_core::register_methods_native_controllers(&mut runtime_controllers, runtime)
            .map_err(py_core_error)?;

        let (run, payloads) = py
            .detach(move || {
                let run = execute_cv_refit(
                    &campaign,
                    &runtime_controllers,
                    &data_provider,
                    metric,
                    resource_limits,
                    refit,
                    refit_top_k,
                    campaign.plan.campaign.root_seed.unwrap_or(0),
                )?;
                let payloads = run
                    .refit_artifacts
                    .iter()
                    .map(|record| {
                        let payload = runtime_controllers
                            .get(&record.controller_id)
                            .ok_or_else(|| {
                                CoreDagMlError::RuntimeValidation(format!(
                                    "REFIT artifact `{}` has no registered native controller `{}`",
                                    record.artifact.id, record.controller_id
                                ))
                            })?
                            .export_artifact_payload(&record.artifact.id)?
                            .ok_or_else(|| {
                                CoreDagMlError::RuntimeValidation(format!(
                                    "native controller `{}` exported no payload for REFIT artifact `{}`",
                                    record.controller_id, record.artifact.id
                                ))
                            })?;
                        Ok((record.artifact.id.to_string(), payload))
                    })
                    .collect::<Result<BTreeMap<_, _>, CoreDagMlError>>()?;
                Ok::<_, CoreDagMlError>((run, payloads))
            })
            .map_err(py_core_error)?;
        let mut payload = run.payload;
        payload["refit_artifacts"] =
            serde_json::to_value(&run.refit_artifacts).map_err(py_serde_error)?;
        let refit_payloads = PyDict::new(py);
        for (artifact_id, bytes) in payloads {
            refit_payloads.set_item(artifact_id, PyBytes::new(py, &bytes))?;
        }
        Ok((
            serde_json::to_string(&payload).map_err(py_serde_error)?,
            refit_payloads,
        ))
    }
}

#[cfg(test)]
mod tests {
    //! Phase 7 (dag-ml part) — operator-SELECT through the DEFAULT in-process binding.
    //!
    //! These mirror the CLI's Phase-4 operator-SELECT tests for the in-process resolution path:
    //! `resolve_refit_variant` runs native operator-SELECT off the lowered models, returns the
    //! winner + its PRUNED plan + the losers' OOF reports (each carrying the Phase-5 `variant_label`),
    //! keeps winner-ONLY refit, and rejects multiple operator generators. The data path uses an empty
    //! `InMemoryDataProvider` (no envelope) over a hand-built union plan + model + mock controllers —
    //! identical in shape to the CLI Phase-4 fixtures — so the test is self-contained and needs no
    //! Python callback (the Python op bridge is exercised by the existing JSON-contract tests).

    use std::collections::{BTreeMap, BTreeSet};

    use dag_ml_core::{
        ArtifactId, ArtifactMaterializationRequest, ArtifactRef, BundleId, ControllerId,
        ControllerManifest, ExecutionPlan, ExternalDataPlanEnvelope, HandleKind, HandleRef,
        LineageId, LineageRecord, NodeId, NodeKind, NodeResult, NodeTask, OperatorVariantModel,
        Phase, PredictCohort, PredictCohortRole, PredictionBlock, PredictionLevel,
        PredictionPartition, PredictionUnitId, RegressionMetricKind, RegressionTargetBlock, RunId,
        RuntimeController, RuntimeControllerRegistry, SampleId, SampleRelationSet,
    };

    use super::*;

    // Two distinct, pinned 64-hex `variant_labels` (the cross-language content fingerprints). The
    // derivation is contract-tested in dag-ml-core; here we only assert the labels PROPAGATE from the
    // model onto the winner + loser reports through the in-process resolution path.
    const CHOICE0_LABEL: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const CHOICE1_LABEL: &str = "2222222222222222222222222222222222222222222222222222222222222222";

    #[derive(Default)]
    #[pyclass]
    struct ArtifactCallback {
        calls: std::sync::Mutex<Vec<String>>,
    }

    #[pymethods]
    impl ArtifactCallback {
        fn __call__(&self, py: Python<'_>, payload: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
            let request_object = payload.cast::<pyo3::types::PyDict>()?.copy()?;
            let raw = request_object
                .get_item("payload")?
                .map(|value| {
                    assert!(value.is_instance_of::<pyo3::types::PyBytes>());
                    value.extract::<Vec<u8>>()
                })
                .transpose()?;
            if raw.is_some() {
                request_object.del_item("payload")?;
            }
            let request: serde_json::Value = pythonize::depythonize(&request_object)
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
            let operation = request
                .get("operation")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("missing operation"))?;
            self.calls.lock().unwrap().push(operation.to_string());
            match operation {
                "export" => {
                    assert!(
                        request["artifact_id"] == "artifact:python.native"
                            || request["artifact_id"] == "artifact:model:terminal:refit"
                    );
                    Ok(pyo3::types::PyBytes::new(py, &[1, 2, 3])
                        .into_any()
                        .unbind())
                }
                "hydrate" => {
                    assert_eq!(raw, Some(vec![1, 2, 3]));
                    let owner: ControllerId =
                        serde_json::from_value(request["request"]["controller_id"].clone())
                            .map_err(|error| {
                                pyo3::exceptions::PyValueError::new_err(error.to_string())
                            })?;
                    pythonize(
                        py,
                        &HandleRef {
                            handle: 41,
                            kind: HandleKind::Model,
                            owner_controller: owner,
                        },
                    )
                    .map(|value| value.unbind())
                    .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
                }
                "release" => Ok(py.None()),
                _ => Err(pyo3::exceptions::PyValueError::new_err(
                    "unexpected operation",
                )),
            }
        }
    }

    #[test]
    fn python_artifact_callback_exports_hydrates_and_releases_portable_payloads() {
        Python::initialize();
        Python::attach(|py| {
            let controller_id = ControllerId::new("controller:python.native").unwrap();
            let callback = Py::new(py, ArtifactCallback::default()).unwrap();
            let callback_any = callback.clone_ref(py).into_any();
            let controller = PyOperatorController {
                controller_id: controller_id.clone(),
                op_callback: callback_any.clone_ref(py),
                artifact_callback: Some(callback_any),
            };
            let request = ArtifactMaterializationRequest {
                run_id: RunId::new("run:python.native").unwrap(),
                bundle_id: BundleId::new("bundle:python.native").unwrap(),
                node_id: NodeId::new("model:python.native").unwrap(),
                phase: Phase::Predict,
                variant_id: None,
                controller_id: controller_id.clone(),
                artifact: ArtifactRef {
                    id: ArtifactId::new("artifact:python.native").unwrap(),
                    kind: "n4m_model".to_string(),
                    controller_id: controller_id.clone(),
                    backend: None,
                    uri: None,
                    content_fingerprint: None,
                    size_bytes: Some(3),
                    plugin: None,
                    plugin_version: None,
                    abi_major: None,
                    abi_min_minor: None,
                    native_predictor_descriptor: None,
                    native_estimator_descriptor: None,
                },
                params_fingerprint: "a".repeat(64),
                training_loss_fingerprint: None,
            };
            assert_eq!(
                controller
                    .export_artifact_payload(&ArtifactId::new("artifact:python.native").unwrap())
                    .unwrap(),
                Some(vec![1, 2, 3])
            );
            let handle = controller
                .hydrate_artifact_payload(&request, &[1, 2, 3])
                .unwrap();
            assert_eq!(handle.handle, 41);
            controller
                .release_hydrated_artifact_payload(&handle)
                .unwrap();
            let calls = callback.bind(py).borrow().calls.lock().unwrap().clone();
            assert_eq!(calls, ["export", "hydrate", "release"]);
        });
    }

    #[test]
    fn in_process_callback_result_preserves_closed_object_shapes() {
        Python::initialize();
        Python::attach(|py| {
            let valid = serde_json::json!({
                "handle": 7,
                "kind": "data",
                "owner_controller": "controller:python.strict"
            });
            let valid_object = pythonize(py, &valid).unwrap();
            from_py_object::<HandleRef>(&valid_object).expect("object-form handle is accepted");

            let positional = serde_json::json!([7, "data", "controller:python.strict"]);
            let positional_object = pythonize(py, &positional).unwrap();
            let error = from_py_object::<HandleRef>(&positional_object)
                .expect_err("serde's positional struct form must stay internal");
            assert!(
                error
                    .to_string()
                    .contains("must use a JSON object at the external contract boundary"),
                "{error}"
            );

            let mut unknown = valid;
            unknown.as_object_mut().unwrap().insert(
                "unexpected_contract_field".to_string(),
                serde_json::json!(true),
            );
            let unknown_object = pythonize(py, &unknown).unwrap();
            let error = from_py_object::<HandleRef>(&unknown_object)
                .expect_err("schema-closed callback fields must be rejected");
            assert!(
                error.to_string().contains("unexpected_contract_field"),
                "{error}"
            );

            let mut colliding_keys = serde_json::Map::new();
            colliding_keys.insert("é".to_string(), serde_json::json!(1));
            colliding_keys.insert("e\u{301}".to_string(), serde_json::json!(2));
            let colliding_object =
                pythonize(py, &serde_json::Value::Object(colliding_keys)).unwrap();
            let error = from_py_object::<BTreeMap<String, serde_json::Value>>(&colliding_object)
                .expect_err("NFC-colliding callback map keys must be rejected");
            assert!(error.to_string().contains("NFC-colliding"), "{error}");
        });
    }

    fn stable_handle(node_id: &str) -> u64 {
        let mut hash = 1469598103934665603u64;
        for byte in node_id.bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(1099511628211);
        }
        hash
    }

    /// A mock model/transform/filter/merge controller mirroring the CLI's `OperatorScoringCliController`:
    /// a model node scores per fold (`model:choice0__pls` predicts y_true exactly -> RMSE 0, the
    /// winner; `model:choice1__ridge` predicts y_true + 1 -> RMSE 1), emits a refit artifact, and the
    /// non-model nodes pass through.
    struct MockController {
        id: ControllerId,
        offsets: BTreeMap<NodeId, f64>,
    }

    impl MockController {
        fn fold_sample(task: &NodeTask) -> Option<(SampleId, f64)> {
            match task.fold_id.as_ref()?.as_str() {
                "fold:0" => Some((SampleId::new("s1").unwrap(), 1.0)),
                "fold:1" => Some((SampleId::new("s2").unwrap(), 2.0)),
                _ => None,
            }
        }
    }

    impl RuntimeController for MockController {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }

        fn invoke(&self, task: &NodeTask) -> Result<NodeResult, CoreDagMlError> {
            let is_model = matches!(task.node_plan.kind, NodeKind::Model);
            let data_output = HandleRef {
                handle: stable_handle(task.node_plan.node_id.as_str()),
                kind: HandleKind::Data,
                owner_controller: self.id.clone(),
            };
            let prediction_output = HandleRef {
                handle: stable_handle(task.node_plan.node_id.as_str()),
                kind: HandleKind::Prediction,
                owner_controller: self.id.clone(),
            };
            let mut predictions = Vec::new();
            let mut regression_targets = Vec::new();
            if is_model {
                if task.phase == Phase::FitCv {
                    if let Some((sample_id, y_true)) = Self::fold_sample(task) {
                        let offset = self
                            .offsets
                            .get(&task.node_plan.node_id)
                            .copied()
                            .unwrap_or(0.0);
                        predictions.push(PredictionBlock {
                            prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                            producer_node: task.node_plan.node_id.clone(),
                            producer_port: None,
                            partition: PredictionPartition::Validation,
                            fold_id: task.fold_id.clone(),
                            sample_ids: vec![sample_id.clone()],
                            values: vec![vec![y_true + offset]],
                            target_names: vec!["y".to_string()],
                        });
                        regression_targets.push(RegressionTargetBlock {
                            validity_masks: None,
                            level: PredictionLevel::Sample,
                            unit_ids: vec![PredictionUnitId::Sample(sample_id)],
                            values: vec![vec![y_true]],
                            target_names: vec!["y".to_string()],
                        });
                    }
                } else {
                    predictions.push(PredictionBlock {
                        prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                        producer_node: task.node_plan.node_id.clone(),
                        producer_port: None,
                        partition: PredictionPartition::Final,
                        fold_id: None,
                        sample_ids: vec![SampleId::new("s1").unwrap()],
                        values: vec![vec![1.0]],
                        target_names: vec!["y".to_string()],
                    });
                }
            }
            let artifacts = if task.phase == Phase::Refit && is_model {
                vec![ArtifactRef {
                    id: ArtifactId::new(format!("artifact:{}:refit", task.node_plan.node_id))
                        .unwrap(),
                    kind: "mock_model".to_string(),
                    controller_id: self.id.clone(),
                    backend: None,
                    uri: None,
                    content_fingerprint: None,
                    size_bytes: Some(128),
                    plugin: None,
                    plugin_version: None,
                    abi_major: None,
                    abi_min_minor: None,
                    native_predictor_descriptor: None,
                    native_estimator_descriptor: None,
                }]
            } else {
                Vec::new()
            };
            let artifact_handles = artifacts
                .iter()
                .map(|artifact| {
                    (
                        artifact.id.clone(),
                        HandleRef {
                            handle: stable_handle(artifact.id.as_str()),
                            kind: HandleKind::Model,
                            owner_controller: self.id.clone(),
                        },
                    )
                })
                .collect::<BTreeMap<_, _>>();
            Ok(NodeResult {
                schema_version: None,
                classification_probabilities: Vec::new(),
                consumed_data_views: std::collections::BTreeMap::new(),
                node_id: task.node_plan.node_id.clone(),
                outputs: BTreeMap::from([
                    ("x".to_string(), data_output.clone()),
                    ("out".to_string(), data_output),
                    ("oof".to_string(), prediction_output),
                ]),
                predictions,
                observation_predictions: Vec::new(),
                aggregated_predictions: Vec::new(),
                explanations: Vec::new(),
                shape_deltas: Vec::new(),
                fit_influence_diagnostics: Vec::new(),
                artifacts: artifacts.clone(),
                artifact_handles,
                regression_targets,
                procedure_results: Vec::new(),
                operator_elapsed_ns: None,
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
                    ))
                    .unwrap(),
                    run_id: task.run_id.clone(),
                    node_id: task.node_plan.node_id.clone(),
                    phase: task.phase,
                    controller_id: self.id.clone(),
                    controller_version: task.node_plan.controller_version.clone(),
                    variant_id: task.variant_id.clone(),
                    fold_id: task.fold_id.clone(),
                    branch_path: task.branch_path.clone(),
                    input_lineage: Vec::new(),
                    artifact_refs: artifacts,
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

    /// The operator-SELECT UNION plan: a STACKING graph `filter -> choice_i(transform -> model) ->
    /// merge:gen (oof) -> model:meta`, identical in shape to the CLI Phase-4 fixture.
    fn operator_select_union_plan() -> ExecutionPlan {
        let graph: dag_ml_core::GraphSpec = crate::strict_json_input(
            r#"{
  "id": "graph:in_process.operator.select",
  "interface": {"inputs": [], "outputs": []},
  "nodes": [
    {"id": "filter:y_outlier", "kind": "exclude", "operator": null, "params": {},
     "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
               "outputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}]},
     "metadata": {}, "seed_label": null},
    {"id": "transform:choice0__snv", "kind": "transform", "operator": null, "params": {},
     "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
               "outputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}]},
     "metadata": {}, "seed_label": null},
    {"id": "model:choice0__pls", "kind": "model", "operator": null, "params": {},
     "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
               "outputs": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]},
     "metadata": {}, "seed_label": null},
    {"id": "transform:choice1__msc", "kind": "transform", "operator": null, "params": {},
     "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
               "outputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}]},
     "metadata": {}, "seed_label": null},
    {"id": "model:choice1__ridge", "kind": "model", "operator": null, "params": {},
     "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
               "outputs": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]},
     "metadata": {}, "seed_label": null},
    {"id": "merge:gen", "kind": "prediction_join", "operator": null, "params": {},
     "ports": {"inputs": [{"name": "c0", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""},
                           {"name": "c1", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}],
               "outputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}]},
     "metadata": {}, "seed_label": null},
    {"id": "model:meta", "kind": "model", "operator": null, "params": {},
     "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
               "outputs": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]},
     "metadata": {}, "seed_label": null}
  ],
  "edges": [
    {"source": {"node_id": "filter:y_outlier", "port_name": "x"}, "target": {"node_id": "transform:choice0__snv", "port_name": "x"},
     "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}},
    {"source": {"node_id": "transform:choice0__snv", "port_name": "x"}, "target": {"node_id": "model:choice0__pls", "port_name": "x"},
     "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}},
    {"source": {"node_id": "filter:y_outlier", "port_name": "x"}, "target": {"node_id": "transform:choice1__msc", "port_name": "x"},
     "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}},
    {"source": {"node_id": "transform:choice1__msc", "port_name": "x"}, "target": {"node_id": "model:choice1__ridge", "port_name": "x"},
     "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}},
    {"source": {"node_id": "model:choice0__pls", "port_name": "oof"}, "target": {"node_id": "merge:gen", "port_name": "c0"},
     "contract": {"kind": "prediction", "representation": null, "requires_oof": true, "requires_fold_alignment": false, "propagates_lineage": true}},
    {"source": {"node_id": "model:choice1__ridge", "port_name": "oof"}, "target": {"node_id": "merge:gen", "port_name": "c1"},
     "contract": {"kind": "prediction", "representation": null, "requires_oof": true, "requires_fold_alignment": false, "propagates_lineage": true}},
    {"source": {"node_id": "merge:gen", "port_name": "x"}, "target": {"node_id": "model:meta", "port_name": "x"},
     "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}}
  ],
  "search_space_fingerprint": null,
  "metadata": {}
}"#,
        )
        .unwrap();
        let campaign: dag_ml_core::CampaignSpec = crate::strict_json_input(
            r#"{
  "id": "campaign:in_process.operator.select",
  "root_seed": 7,
  "leakage_policy": {"split_unit": "sample", "forbid_origin_cross_fold": true,
    "allow_observation_split_with_shared_target": false, "require_group_ids": false, "unsafe_flags": []},
  "aggregation_policy": {"aggregation_level": "sample", "method": "mean", "weights": "none",
    "emit_parallel_metrics": true, "selection_metric_level": "sample",
    "store_raw_predictions": true, "store_aggregated_predictions": true},
  "split_invocation": {
    "id": "split:in_process.operator.select", "controller_id": null,
    "leakage_policy": {"split_unit": "sample", "forbid_origin_cross_fold": true,
      "allow_observation_split_with_shared_target": false, "require_group_ids": false, "unsafe_flags": []},
    "params": {},
    "fold_set": {
      "id": "folds:in_process.operator.select",
      "sample_ids": ["s1", "s2"],
      "folds": [
        {"fold_id": "fold:0", "train_sample_ids": ["s2"], "validation_sample_ids": ["s1"], "metadata": {}},
        {"fold_id": "fold:1", "train_sample_ids": ["s1"], "validation_sample_ids": ["s2"], "metadata": {}}
      ],
      "sample_groups": {}
    }
  },
  "generation": {"strategy": "none", "dimensions": [], "max_variants": 1},
  "shape_plans": {},
  "data_bindings": {},
  "metadata": {}
}"#,
        )
        .unwrap();
        let mut manifests = ControllerRegistry::new();
        for json in [
            r#"{"controller_id": "controller:filter", "controller_version": "0.1.0", "operator_kind": "exclude",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"}"#,
            r#"{"controller_id": "controller:transform", "controller_version": "0.1.0", "operator_kind": "transform",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"}"#,
            r#"{"controller_id": "controller:model", "controller_version": "0.1.0", "operator_kind": "model",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe", "emits_predictions", "consumes_oof_predictions", "emits_artifacts", "stateful"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"}"#,
            r#"{"controller_id": "controller:merge", "controller_version": "0.1.0", "operator_kind": "prediction_join",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe", "emits_predictions", "consumes_oof_predictions"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"}"#,
        ] {
            manifests
                .register(crate::strict_json_input::<ControllerManifest>(json).unwrap())
                .unwrap();
        }
        build_execution_plan(
            "plan:in_process.operator.select",
            graph,
            campaign,
            &manifests,
        )
        .unwrap()
    }

    /// The operator-variant model with Phase-5 `variant_labels` populated (pinned valid 64-hex
    /// fingerprints), one per choice.
    fn operator_select_model() -> OperatorVariantModel {
        let model: OperatorVariantModel = crate::strict_json_input(&format!(
            r#"{{
              "generator_id": "generator:preproc_model",
              "dimension": {{
                "name": "generator:preproc_model.operators",
                "choices": [
                  {{"label": "choice0", "value": "choice0", "active_subsequence": "choice0"}},
                  {{"label": "choice1", "value": "choice1", "active_subsequence": "choice1"}}
                ]
              }},
              "active_nodes": {{
                "choice0": ["transform:choice0__snv", "model:choice0__pls"],
                "choice1": ["transform:choice1__msc", "model:choice1__ridge"]
              }},
              "variant_labels": {{
                "choice0": "{CHOICE0_LABEL}",
                "choice1": "{CHOICE1_LABEL}"
              }}
            }}"#
        ))
        .unwrap();
        model.validate().unwrap();
        model
    }

    fn operator_select_controllers() -> RuntimeControllerRegistry {
        let mut registry = RuntimeControllerRegistry::new();
        for id in [
            "controller:filter",
            "controller:transform",
            "controller:merge",
        ] {
            registry
                .register(Box::new(MockController {
                    id: ControllerId::new(id).unwrap(),
                    offsets: BTreeMap::new(),
                }))
                .unwrap();
        }
        registry
            .register(Box::new(MockController {
                id: ControllerId::new("controller:model").unwrap(),
                offsets: BTreeMap::from([
                    (NodeId::new("model:choice0__pls").unwrap(), 0.0),
                    (NodeId::new("model:choice1__ridge").unwrap(), 1.0),
                ]),
            }))
            .unwrap();
        registry
    }

    fn empty_provider() -> InMemoryDataProvider {
        InMemoryDataProvider::new(ControllerId::new("controller:data.provider").unwrap())
    }

    #[test]
    fn in_process_resolve_refit_variant_runs_operator_select_and_labels_reports() {
        // Mirrors the CLI Phase-4 operator-SELECT path through the IN-PROCESS resolver: the winner is
        // the lower-RMSE choice (choice0, offset 0); the loser report carries its Phase-5
        // variant_label; the winner runs FIT_CV + REFIT on its PRUNED plan (merge + meta + sibling
        // elided); and the WINNER's content fingerprint comes back so it can be stamped on the winner
        // reports.
        let union_plan = operator_select_union_plan();
        let model = operator_select_model();
        let controllers = operator_select_controllers();
        let provider = empty_provider();
        let run_id = RunId::new("run:in_process.operator.select").unwrap();

        let resolved = resolve_refit_variant(
            &union_plan,
            std::slice::from_ref(&model),
            &run_id,
            7,
            RegressionMetricKind::Rmse,
            &controllers,
            &provider,
            None,
        )
        .expect("in-process operator-SELECT must succeed");

        // (a) The winner runs on the PRUNED plan — merge + meta + the losing sibling are elided.
        let pruned = resolved
            .pruned_plan
            .as_ref()
            .expect("operator-SELECT must thread out the pruned winner plan");
        assert!(pruned
            .node_plans
            .contains_key(&NodeId::new("model:choice0__pls").unwrap()));
        for elided in ["merge:gen", "model:meta", "model:choice1__ridge"] {
            assert!(
                !pruned
                    .node_plans
                    .contains_key(&NodeId::new(elided).unwrap()),
                "`{elided}` must be elided from the pruned winner plan"
            );
        }

        // (b) The winner's content fingerprint is choice0's label (so it can stamp the winner reports).
        assert_eq!(
            resolved.winner_variant_label.as_deref(),
            Some(CHOICE0_LABEL),
            "the winner's variant_label must be the choice0 content fingerprint"
        );

        // (c) Loser reports each carry their OWN variant_label (the losing choice1's fingerprint).
        assert!(
            !resolved.loser_validation_reports.is_empty(),
            "the losing choice must surface its OOF reports"
        );
        for report in &resolved.loser_validation_reports {
            assert_eq!(
                report.partition,
                PredictionPartition::Validation,
                "operator-SELECT retains only Validation (OOF) reports"
            );
            assert_eq!(
                report.variant_label.as_deref(),
                Some(CHOICE1_LABEL),
                "every loser report must carry the loser choice's variant_label"
            );
        }
    }

    #[test]
    fn in_process_surfaces_loser_validation_predictions_tagged_by_variant() {
        // The in-process resolver carries the LOSER variant's per-fold VALIDATION (OOF) predictions
        // (not just its scalar reports), and `surface_loser_validation_frames` turns them into
        // synthetic frames TAGGED with the loser's variant_id + variant_label — what lets the host fill
        // the loser's per-fold val rows. The winner's predictions are NOT carried here (they come fresh
        // from the real FIT_CV pass); only the loser's Validation (OOF) predictions are surfaced.
        let union_plan = operator_select_union_plan();
        let model = operator_select_model();
        let controllers = operator_select_controllers();
        let provider = empty_provider();
        let run_id = RunId::new("run:in_process.operator.loser.predictions").unwrap();

        let resolved = resolve_refit_variant(
            &union_plan,
            std::slice::from_ref(&model),
            &run_id,
            7,
            RegressionMetricKind::Rmse,
            &controllers,
            &provider,
            None,
        )
        .unwrap();

        // Only the LOSER (choice1) surfaces captured predictions — the winner's come fresh below.
        assert_eq!(
            resolved.loser_validation_predictions.len(),
            1,
            "exactly the single loser variant surfaces captured predictions"
        );
        let loser = &resolved.loser_validation_predictions[0];
        assert_ne!(
            loser.variant_id, resolved.variant_id,
            "the carried predictions belong to the LOSER, not the winner"
        );
        assert_eq!(
            loser.variant_label.as_deref(),
            Some(CHOICE1_LABEL),
            "the loser's captured predictions carry the loser choice's content fingerprint"
        );
        assert!(
            !loser.predictions.is_empty()
                && loser
                    .predictions
                    .iter()
                    .all(|block| block.partition == PredictionPartition::Validation),
            "only the loser's Validation (OOF) predictions are surfaced — no refit/train/test"
        );

        // The synthetic frames carry the loser's variant tag (so the host routes them to ITS variant)
        // and exactly the captured per-fold prediction + paired y_true (id-matched).
        let frames = surface_loser_validation_frames(loser);
        assert!(
            !frames.is_empty(),
            "the loser surfaces at least one validation frame"
        );
        for frame in &frames {
            assert_eq!(
                frame.get("variant_id").and_then(|value| value.as_str()),
                Some(loser.variant_id.as_str()),
                "every surfaced loser frame is tagged with the loser's variant_id"
            );
            assert_eq!(
                frame.get("variant_label").and_then(|value| value.as_str()),
                Some(CHOICE1_LABEL),
                "every surfaced loser frame is tagged with the loser's variant_label"
            );
        }
        // A per-fold frame pairs `predictions[0]` with `regression_targets[0]` (the host reads them
        // position-for-position), covering the SAME samples (id-matched).
        let fold_frame = frames
            .iter()
            .find(|frame| frame.get("predictions").is_some())
            .expect("a per-fold prediction frame is surfaced");
        let pred = &fold_frame["predictions"][0];
        let target = &fold_frame["regression_targets"][0];
        assert_eq!(
            pred["partition"].as_str(),
            Some("validation"),
            "the surfaced per-fold block is a Validation (OOF) block"
        );
        let pred_ids: BTreeSet<String> = pred["sample_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap().to_string())
            .collect();
        let target_ids: BTreeSet<String> = target["unit_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|unit| unit["id"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            pred_ids, target_ids,
            "the per-fold y_true covers exactly the prediction block's samples (id-matched)"
        );
    }

    #[test]
    fn in_process_winner_report_carries_variant_label() {
        // (3) The WINNER report (not just losers) carries variant_label: build the winner's freshly
        // scored ScoreSet (real FIT_CV + REFIT on the pruned plan) and stamp it with the resolved
        // winner label — exactly what `run_cv_refit_in_process` does before merging the losers.
        let union_plan = operator_select_union_plan();
        let model = operator_select_model();
        let controllers = operator_select_controllers();
        let provider = empty_provider();
        let run_id = RunId::new("run:in_process.operator.winner").unwrap();

        let resolved = resolve_refit_variant(
            &union_plan,
            std::slice::from_ref(&model),
            &run_id,
            7,
            RegressionMetricKind::Rmse,
            &controllers,
            &provider,
            None,
        )
        .unwrap();
        let refit_plan = resolved.pruned_plan.as_ref().unwrap();

        let mut ctx = RunContext::new(run_id, Some(7));
        ctx.variant_id = Some(resolved.variant_id.clone());
        SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                refit_plan,
                &controllers,
                &provider,
                &mut ctx,
                Phase::FitCv,
            )
            .unwrap();
        let mut artifact_store = InMemoryArtifactStore::new();
        SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                refit_plan,
                &controllers,
                &provider,
                &mut artifact_store,
                &mut ctx,
                Phase::Refit,
            )
            .unwrap();
        ctx.collect_cross_fold_validation_scores(plan_oof_partition_mode(refit_plan))
            .unwrap();
        let mut scores = ctx.build_score_set(refit_plan.id.clone(), None);
        dag_ml_core::finalize_variant_scores(
            &mut scores,
            &refit_plan.id,
            resolved.winner_variant_label.as_deref(),
            Vec::new(),
        );

        let score_set = scores.expect("the winner must produce a cross-fold OOF score");
        assert!(
            score_set
                .reports
                .iter()
                .any(|report| report.variant_label.as_deref() == Some(CHOICE0_LABEL)),
            "the WINNER report must carry the winner's variant_label, not just the losers"
        );
        assert!(
            score_set
                .reports
                .iter()
                .all(|report| report.variant_label.as_deref() == Some(CHOICE0_LABEL)),
            "every winner report carries the winner's variant_label"
        );
    }

    #[test]
    fn in_process_refit_plan_replays_multiple_operator_choices() {
        // Product IDs are resolved to the same selected choices during refit.
        let union_plan = operator_select_union_plan();
        let model = operator_select_model();
        let mut second = model.clone();
        second.generator_id = NodeId::new("generator:other").unwrap();
        second.dimension.name = "generator:other.operators".to_string();
        let models = vec![model, second];
        let variant = enumerate_operator_variants(&models, Some(7))
            .unwrap()
            .into_iter()
            .find(|variant| {
                variant
                    .choices
                    .values()
                    .all(|choice| choice.label == "choice0")
            })
            .unwrap();
        let pruned =
            pruned_plan_for_operator_variant(&union_plan, &models, &variant.variant_id, 7).unwrap();
        assert_eq!(pruned.variants[0].variant_id, variant.variant_id);
        assert!(pruned
            .node_plans
            .contains_key(&NodeId::new("model:choice0__pls").unwrap()));
        assert!(!pruned
            .node_plans
            .contains_key(&NodeId::new("model:choice1__ridge").unwrap()));
    }

    #[derive(Default)]
    #[pyclass]
    struct TerminalPredictCallback {
        calls: std::sync::Mutex<Vec<String>>,
        saw_predict_refit_artifact: std::sync::Mutex<bool>,
        resources: std::sync::Mutex<Vec<Option<TrainingResourceLimits>>>,
        explicit_phase: bool,
        portable_raw: bool,
        /// Requested terminal data ports per invocation, in call order.
        data_requests: std::sync::Mutex<Vec<Vec<String>>>,
        /// Ignore a terminal data request, to exercise the owner refusal.
        omit_data_output: bool,
        /// Requested terminal procedure ports per invocation, in call order.
        procedure_requests: std::sync::Mutex<Vec<Vec<String>>>,
        /// Ignore a terminal procedure request, to exercise the owner refusal.
        omit_procedure: bool,
    }

    #[pymethods]
    impl TerminalPredictCallback {
        fn __call__(&self, py: Python<'_>, payload: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
            let task: NodeTask = depythonize(payload)
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
            self.calls
                .lock()
                .unwrap()
                .push(task.phase.as_str().to_string());
            self.resources.lock().unwrap().push(task.resources.clone());
            self.data_requests
                .lock()
                .unwrap()
                .push(task.terminal_data_outputs.clone());
            self.procedure_requests.lock().unwrap().push(
                task.terminal_procedures
                    .iter()
                    .map(|request| request.port_name.clone())
                    .collect(),
            );
            let sample_ids = match task.phase {
                Phase::FitCv => task
                    .data_views
                    .get("data:x:validation")
                    .and_then(|view| view.sample_ids.clone())
                    .ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(
                            "FIT_CV callback did not receive validation sample identities",
                        )
                    })?,
                Phase::Predict => {
                    let view = task.data_views.get("data:x").ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(
                            "PREDICT callback did not receive data:x cohort view",
                        )
                    })?;
                    if view.partition != dag_ml_core::DataRequestPartition::Predict
                        || view.fold_id.is_some()
                    {
                        return Err(pyo3::exceptions::PyValueError::new_err(
                            "PREDICT callback received a non-terminal cohort view",
                        ));
                    }
                    if !self.explicit_phase {
                        let artifact_id = "artifact:model:terminal:refit";
                        let replay_key = format!("artifact:{artifact_id}");
                        let artifact = task.artifact_inputs.get(&replay_key).ok_or_else(|| {
                            pyo3::exceptions::PyValueError::new_err(
                                "PREDICT callback did not receive REFIT artifact metadata",
                            )
                        })?;
                        let handle = task.input_handles.get(&replay_key).ok_or_else(|| {
                            pyo3::exceptions::PyValueError::new_err(
                                "PREDICT callback did not receive REFIT artifact handle",
                            )
                        })?;
                        if artifact.artifact.id.as_str() != artifact_id
                            || !matches!(handle.kind, HandleKind::Model | HandleKind::Artifact)
                        {
                            return Err(pyo3::exceptions::PyValueError::new_err(
                                "PREDICT callback received an invalid REFIT artifact input",
                            ));
                        }
                        *self.saw_predict_refit_artifact.lock().unwrap() = true;
                    }
                    view.sample_ids.clone().ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(
                            "PREDICT callback cohort view has no sample identities",
                        )
                    })?
                }
                _ => task
                    .data_views
                    .get("data:x")
                    .and_then(|view| view.sample_ids.clone())
                    .ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(
                            "callback did not receive primary data identities",
                        )
                    })?,
            };
            let predictions = match task.phase {
                Phase::FitCv => vec![PredictionBlock {
                    prediction_id: Some(format!("prediction:{}:fit-cv", task.node_plan.node_id)),
                    producer_node: task.node_plan.node_id.clone(),
                    producer_port: Some("oof".to_string()),
                    partition: PredictionPartition::Validation,
                    fold_id: task.fold_id.clone(),
                    sample_ids: sample_ids.clone(),
                    values: vec![vec![0.0]; sample_ids.len()],
                    target_names: vec!["y".to_string()],
                }],
                Phase::Predict | Phase::Refit
                    if self.explicit_phase || task.phase == Phase::Predict =>
                {
                    vec![PredictionBlock {
                        prediction_id: Some(format!(
                            "prediction:{}:predict",
                            task.node_plan.node_id
                        )),
                        producer_node: task.node_plan.node_id.clone(),
                        producer_port: Some("oof".to_string()),
                        partition: PredictionPartition::Final,
                        fold_id: None,
                        sample_ids: sample_ids.clone(),
                        values: vec![vec![0.0]; sample_ids.len()],
                        target_names: vec!["y".to_string()],
                    }]
                }
                _ => Vec::new(),
            };
            let regression_targets = if task.phase == Phase::FitCv
                || (self.explicit_phase && task.phase == Phase::Refit)
            {
                vec![RegressionTargetBlock {
                    validity_masks: None,
                    level: PredictionLevel::Sample,
                    unit_ids: sample_ids
                        .iter()
                        .cloned()
                        .map(PredictionUnitId::Sample)
                        .collect(),
                    values: vec![
                        vec![if self.explicit_phase { 1.0 } else { 0.0 }];
                        sample_ids.len()
                    ],
                    target_names: vec!["y".to_string()],
                }]
            } else {
                Vec::new()
            };
            let artifacts = if task.phase == Phase::Refit {
                vec![ArtifactRef {
                    id: ArtifactId::new("artifact:model:terminal:refit").unwrap(),
                    kind: "mock_model".to_string(),
                    controller_id: task.node_plan.controller_id.clone(),
                    backend: self
                        .portable_raw
                        .then_some(dag_ml_core::ArtifactBackend::Raw),
                    uri: None,
                    content_fingerprint: self.portable_raw.then(|| {
                        "039058c6f2c0cb492c533b0a4d14ef77cc0f78abccced5287d84a1a2011cfb81".into()
                    }),
                    size_bytes: Some(if self.portable_raw { 3 } else { 1 }),
                    plugin: None,
                    plugin_version: None,
                    abi_major: None,
                    abi_min_minor: None,
                    native_predictor_descriptor: None,
                    native_estimator_descriptor: None,
                }]
            } else {
                Vec::new()
            };
            let artifact_handles = artifacts
                .iter()
                .map(|artifact| {
                    (
                        artifact.id.clone(),
                        HandleRef {
                            handle: stable_handle(artifact.id.as_str()),
                            kind: HandleKind::Model,
                            owner_controller: task.node_plan.controller_id.clone(),
                        },
                    )
                })
                .collect::<BTreeMap<_, _>>();
            let mut outputs = BTreeMap::from([(
                "oof".to_string(),
                HandleRef {
                    handle: stable_handle(task.node_plan.node_id.as_str()),
                    kind: HandleKind::Prediction,
                    owner_controller: task.node_plan.controller_id.clone(),
                },
            )]);
            // Mock procedure outputs of every kind; no numerical procedure runs.
            let procedure_results = if self.omit_procedure {
                Vec::new()
            } else {
                task.terminal_procedures
                    .iter()
                    .map(|request| dag_ml_core::TerminalProcedureResult {
                        port_name: request.port_name.clone(),
                        sample_ids: sample_ids.clone(),
                        outputs: serde_json::from_value(serde_json::json!([
                            {"kind": "scalar", "name": "n_rows", "value": sample_ids.len()},
                            {"kind": "double_matrix", "name": "per_row", "rows": 1,
                             "cols": sample_ids.len(),
                             "values": [(0..sample_ids.len()).map(|i| i as f64 + 0.5).collect::<Vec<_>>()]},
                            {"kind": "scalar", "name": "undefined", "value": "NaN"},
                            {"kind": "int_vector", "name": "status", "values": [0, 1]},
                            {"kind": "int64_vector", "name": "wide", "values": ["9007199254740993"]},
                            {"kind": "string_vector", "name": "operator", "values": [request.operator]}
                        ]))
                        .unwrap(),
                        role_sample_ids: Default::default(),
                    })
                    .collect()
            };
            if !self.omit_data_output {
                for port in &task.terminal_data_outputs {
                    // An opaque host buffer: the core never sees its values.
                    outputs.insert(
                        port.clone(),
                        HandleRef {
                            handle: stable_handle(&format!("{port}:{}", task.phase.as_str())),
                            kind: HandleKind::Data,
                            owner_controller: task.node_plan.controller_id.clone(),
                        },
                    );
                }
            }
            let result = NodeResult {
                schema_version: None,
                classification_probabilities: Vec::new(),
                consumed_data_views: std::collections::BTreeMap::new(),
                node_id: task.node_plan.node_id.clone(),
                outputs,
                predictions,
                observation_predictions: Vec::new(),
                aggregated_predictions: Vec::new(),
                explanations: Vec::new(),
                shape_deltas: Vec::new(),
                fit_influence_diagnostics: Vec::new(),
                artifacts: artifacts.clone(),
                artifact_handles,
                regression_targets,
                procedure_results,
                operator_elapsed_ns: None,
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
                    artifact_refs: artifacts,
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
            pythonize(py, &result)
                .map(|value| value.unbind())
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
        }
    }

    fn terminal_predict_dsl_json() -> String {
        serde_json::json!({
            "id": "dsl:terminal.predict.fixture",
            "input": {"name": "x", "representation": "tabular_numeric"},
            "campaign_id": "campaign:terminal.predict.fixture",
            "root_seed": 7,
            "leakage_policy": {
                "split_unit": "sample",
                "forbid_origin_cross_fold": true,
                "allow_observation_split_with_shared_target": false,
                "require_group_ids": false,
                "unsafe_flags": []
            },
            "aggregation_policy": {
                "aggregation_level": "sample",
                "method": "mean",
                "weights": "none",
                "emit_parallel_metrics": true,
                "selection_metric_level": "sample",
                "store_raw_predictions": true,
                "store_aggregated_predictions": true
            },
            "split_invocation": {
                "id": "split:terminal.predict.fixture",
                "controller_id": null,
                "leakage_policy": {
                    "split_unit": "sample",
                    "forbid_origin_cross_fold": true,
                    "allow_observation_split_with_shared_target": false,
                    "require_group_ids": false,
                    "unsafe_flags": []
                },
                "params": {},
                "fold_set": {
                    "id": "folds:terminal.predict.fixture",
                    "sample_ids": ["sample:1", "sample:2"],
                    "folds": [
                        {"fold_id": "fold:0", "train_sample_ids": ["sample:2"], "validation_sample_ids": ["sample:1"], "metadata": {}},
                        {"fold_id": "fold:1", "train_sample_ids": ["sample:1"], "validation_sample_ids": ["sample:2"], "metadata": {}}
                    ],
                    "sample_groups": {}
                }
            },
            "data_bindings": [{
                "node_id": "model:terminal",
                "input_name": "x",
                "request_id": "nir-to-tabular",
                "schema_fingerprint": "f97b37872fa22134b508f98fd8e207e5b776b52594fb8f6f5c3e15bee212246b",
                "plan_fingerprint": "7c5431d85574b3f337022fa5d25971d5b5cf445b90331b49938f573ff6901e4d",
                "relation_fingerprint": crate::strict_json_input::<ExternalDataPlanEnvelope>(
                    &terminal_predict_envelope_json(),
                )
                .unwrap()
                .relation_fingerprint
                .unwrap(),
                "output_representation": "tabular_numeric",
                "feature_set_id": "x",
                "source_ids": ["nir"],
                "require_relations": true
            }],
            "steps": [{
                "kind": "model",
                "id": "model:terminal",
                "operator": {"type": "TerminalMock"},
                "params": {}
            }]
        })
        .to_string()
    }

    fn terminal_predict_observation_aggregation_dsl_json() -> String {
        let mut dsl: serde_json::Value = crate::strict_json_input(&terminal_predict_dsl_json())
            .expect("fixture DSL is valid JSON");
        dsl["steps"][0]["shape"] = serde_json::json!({
            "aggregation_policy": {
                "aggregation_level": "observation",
                "method": "none",
                "weights": "none",
                "selection_metric_level": "observation"
            }
        });
        serde_json::to_string(&dsl).expect("altered fixture DSL serializes")
    }

    fn terminal_predict_manifest_json() -> String {
        serde_json::json!([{
            "controller_id": "controller:model.terminal",
            "controller_version": "0.1.0",
            "operator_kind": "model",
            "priority": 0,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": [],
            "output_ports": [],
            "data_requirements": null,
            "capabilities": [
                "deterministic", "thread_safe", "process_safe", "emits_predictions",
                "emits_artifacts", "stateful"
            ],
            "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed",
            "artifact_policy": "serializable"
        }])
        .to_string()
    }

    fn terminal_predict_envelope_json() -> String {
        let mut envelope: ExternalDataPlanEnvelope = crate::strict_json_input(include_str!(
            "../../dag-ml-core/tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
        ))
        .unwrap();
        envelope.relation_fingerprint = Some(
            envelope
                .coordinator_relations
                .as_ref()
                .unwrap()
                .fingerprint()
                .unwrap(),
        );
        let heldout_relations: SampleRelationSet = serde_json::from_value(serde_json::json!({
            "records": [
                {"observation_id": "obs.H001", "sample_id": "sample:holdout:1", "target_id": "target:holdout:1", "group_id": "group:holdout", "origin_sample_id": null, "source_id": "nir", "is_augmented": false},
                {"observation_id": "obs.H002", "sample_id": "sample:holdout:2", "target_id": "target:holdout:2", "group_id": "group:holdout", "origin_sample_id": null, "source_id": "nir", "is_augmented": false}
            ]
        }))
        .unwrap();
        envelope.schema_version = dag_ml_core::EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V2;
        envelope.predict_cohort = Some(
            PredictCohort::from_relations(
                PredictCohortRole::ExternalTest,
                heldout_relations,
                vec!["y".to_string()],
                "c".repeat(64),
                Some("d".repeat(64)),
            )
            .unwrap(),
        );
        envelope.validate().unwrap();
        serde_json::to_string(&envelope).unwrap()
    }

    #[test]
    fn explicit_phase_refit_and_predict_use_distinct_attested_universes_without_cv() {
        Python::initialize();
        Python::attach(|py| {
            let mut dsl: serde_json::Value =
                crate::strict_json_input(&terminal_predict_dsl_json()).unwrap();
            dsl.as_object_mut().unwrap().remove("split_invocation");
            for (phase, expected_ids) in [
                ("REFIT", serde_json::json!(["sample:2", "sample:1"])),
                (
                    "PREDICT",
                    serde_json::json!(["sample:holdout:1", "sample:holdout:2"]),
                ),
            ] {
                let callback = Py::new(
                    py,
                    TerminalPredictCallback {
                        explicit_phase: true,
                        ..Default::default()
                    },
                )
                .unwrap();
                let payload = execute_phase_in_process(
                    py,
                    &dsl.to_string(),
                    &terminal_predict_envelope_json(),
                    &terminal_predict_manifest_json(),
                    callback.clone_ref(py).into_any(),
                    phase,
                    (phase == "REFIT").then(|| vec!["sample:2".into(), "sample:1".into()]),
                    None,
                    None,
                    None,
                 Some(r#"{"cpu_threads":1,"gpu_devices":[],"memory_bytes":4096,"wall_time_ms":1000}"#), None)
                .unwrap();
                assert_eq!(
                    serde_json::to_value(
                        callback.bind(py).borrow().resources.lock().unwrap()[0]
                            .as_ref()
                            .unwrap()
                    )
                    .unwrap(),
                    serde_json::json!({"cpu_threads":1,"gpu_devices":[],"memory_bytes":4096,"wall_time_ms":1000})
                );
                let result: serde_json::Value = crate::strict_json_input(&payload).unwrap();
                assert_eq!(result["phase"], phase);
                assert_eq!(result["node_results"].as_array().unwrap().len(), 1);
                assert_eq!(
                    result["node_results"][0]["predictions"][0]["sample_ids"],
                    expected_ids
                );
                assert!(result["node_results"][0]["predictions"][0]["fold_id"].is_null());
                assert_eq!(
                    callback.bind(py).borrow().calls.lock().unwrap().as_slice(),
                    [phase]
                );
                if phase == "REFIT" {
                    assert_eq!(
                        result["effective_plan"]["campaign"]["metadata"]
                            ["explicit_training_sample_ids"],
                        expected_ids
                    );
                    let reports = result["scores"]["reports"]
                        .as_array()
                        .expect("native REFIT score reports");
                    assert!(!reports.is_empty());
                    assert!(reports.iter().all(|report| report["partition"] == "final"));
                    assert!(reports
                        .iter()
                        .all(|report| report["metrics"]["rmse"] == 1.0));
                } else {
                    assert!(
                        result["scores"].is_null(),
                        "unlabelled prediction must not invent a score"
                    );
                }
            }
        });
    }

    #[test]
    fn initial_full_refit_package_has_no_cv_parent_or_selection() {
        Python::initialize();
        Python::attach(|py| {
            let mut dsl: serde_json::Value =
                crate::strict_json_input(&terminal_predict_dsl_json()).unwrap();
            dsl.as_object_mut().unwrap().remove("split_invocation");
            let mut envelope: ExternalDataPlanEnvelope =
                crate::strict_json_input(&terminal_predict_envelope_json()).unwrap();
            envelope.data_content_fingerprint = Some("e".repeat(64));
            envelope.target_content_fingerprint = Some("f".repeat(64));
            let relations_fingerprint = envelope
                .coordinator_relations
                .as_ref()
                .unwrap()
                .fingerprint()
                .unwrap();
            envelope.relation_fingerprint = Some(relations_fingerprint.clone());
            dsl["data_bindings"][0]["relation_fingerprint"] =
                serde_json::json!(relations_fingerprint);
            let callback = Py::new(
                py,
                TerminalPredictCallback {
                    explicit_phase: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let payload = execute_phase_in_process(
                py,
                &dsl.to_string(),
                &serde_json::to_string(&envelope).unwrap(),
                &terminal_predict_manifest_json(),
                callback.clone_ref(py).into_any(),
                "REFIT",
                Some(vec!["sample:2".into(), "sample:1".into()]),
                Some("package:test:initial-refit".into()),
                None,
                None,
                Some(
                    r#"{"cpu_threads":1,"gpu_devices":[],"memory_bytes":4096,"wall_time_ms":1000}"#,
                ),
                None,
            )
            .expect("initial package executes without CV");
            assert_eq!(
                serde_json::to_value(
                    callback.bind(py).borrow().resources.lock().unwrap()[0]
                        .as_ref()
                        .unwrap()
                )
                .unwrap(),
                serde_json::json!({"cpu_threads":1,"gpu_devices":[],"memory_bytes":4096,"wall_time_ms":1000})
            );
            let outcome: serde_json::Value = crate::strict_json_input(&payload).unwrap();
            assert!(outcome["scores"]["reports"]
                .as_array()
                .unwrap()
                .iter()
                .all(|report| report["partition"] == "final" || report["partition"] == "test"));
            let package = &outcome["initial_full_refit_package"];
            assert_eq!(package["schema_version"], 1);
            assert_eq!(package["execution_root_seed"], 7);
            assert_eq!(
                package["training_sample_ids"],
                serde_json::json!(["sample:2", "sample:1"])
            );
            assert!(package.get("parent_bundle_id").is_none());
            assert!(package.get("selection").is_none());
            let parsed =
                dag_ml_core::InitialFullRefitPackage::from_json(&package.to_string()).unwrap();
            assert_eq!(
                parsed
                    .predict_envelope(envelope.predict_cohort.clone().unwrap())
                    .unwrap(),
                envelope,
            );
            crate::validate_initial_full_refit_package_json(&package.to_string()).unwrap();
            assert_eq!(parsed.artifacts.len(), 1);
            assert_eq!(
                parsed.artifacts[0].load_mode,
                dag_ml_core::ArtifactLoadMode::HostSidecar
            );
            let mut tampered = package.clone();
            tampered["training_sample_ids"][0] = serde_json::json!("sample:1");
            assert!(
                dag_ml_core::InitialFullRefitPackage::from_json(&tampered.to_string()).is_err()
            );
            assert!(
                crate::validate_initial_full_refit_package_json(&tampered.to_string()).is_err()
            );
            let replay_callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
            let artifact_handles = outcome["node_results"][0]["artifact_handles"].to_string();
            let output_ids = serde_json::json!([package["outputs"][0]["output_id"]]).to_string();
            let replay = replay_initial_full_refit_in_process(
                py,
                &package.to_string(),
                &serde_json::to_string(&envelope).unwrap(),
                replay_callback.clone_ref(py).into_any(),
                &artifact_handles,
                &output_ids,
                "run:test:initial.refit.predict",
                None,
                None,
            )
            .expect("independent initial-refit package replays PREDICT");
            let replay: serde_json::Value = crate::strict_json_input(&replay).unwrap();
            assert_eq!(
                replay["replay_outcome"]["outputs"][0]["prediction"]["sample_ids"],
                serde_json::json!(["sample:holdout:1", "sample:holdout:2"])
            );
            assert!(*replay_callback
                .bind(py)
                .borrow()
                .saw_predict_refit_artifact
                .lock()
                .unwrap());
        });
    }

    #[test]
    fn initial_full_refit_terminal_data_output_is_typed_aligned_and_replayed() {
        Python::initialize();
        Python::attach(|py| {
            let mut dsl: serde_json::Value =
                crate::strict_json_input(&terminal_predict_dsl_json()).unwrap();
            dsl.as_object_mut().unwrap().remove("split_invocation");
            let mut envelope: ExternalDataPlanEnvelope =
                crate::strict_json_input(&terminal_predict_envelope_json()).unwrap();
            envelope.data_content_fingerprint = Some("e".repeat(64));
            envelope.target_content_fingerprint = Some("f".repeat(64));
            let relations = envelope
                .coordinator_relations
                .as_ref()
                .unwrap()
                .fingerprint()
                .unwrap();
            envelope.relation_fingerprint = Some(relations.clone());
            dsl["data_bindings"][0]["relation_fingerprint"] = serde_json::json!(relations);
            let envelope_json = serde_json::to_string(&envelope).unwrap();
            let refit = |dsl: &serde_json::Value, callback: &Py<TerminalPredictCallback>| {
                execute_phase_in_process(
                    py,
                    &dsl.to_string(),
                    &envelope_json,
                    &terminal_predict_manifest_json(),
                    callback.clone_ref(py).into_any(),
                    "REFIT",
                    Some(vec!["sample:2".into(), "sample:1".into()]),
                    Some("package:test:terminal-data".into()),
                    None,
                    None,
                    None,
                    None,
                )
            };

            // Prediction-only callers: no request, no data key, unchanged package shape.
            let plain = Py::new(
                py,
                TerminalPredictCallback {
                    explicit_phase: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let outcome: serde_json::Value =
                crate::strict_json_input(&refit(&dsl, &plain).unwrap()).unwrap();
            assert!(outcome.get("data_outputs").is_none());
            assert!(outcome["initial_full_refit_package"]
                .get("data_outputs")
                .is_none());
            assert_eq!(
                *plain.bind(py).borrow().data_requests.lock().unwrap(),
                [Vec::<String>::new()]
            );

            // Explicit terminal data output of the fitted model node.
            dsl["steps"][0]["data_output_ports"] =
                serde_json::json!([{"name": "x_transformed", "representation": "tabular_numeric"}]);
            let callback = Py::new(
                py,
                TerminalPredictCallback {
                    explicit_phase: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let outcome: serde_json::Value =
                crate::strict_json_input(&refit(&dsl, &callback).unwrap()).unwrap();
            assert_eq!(
                *callback.bind(py).borrow().data_requests.lock().unwrap(),
                [vec!["x_transformed".to_string()]]
            );
            let output_id = "output:model:terminal:x_transformed";
            assert_eq!(
                outcome["data_outputs"],
                serde_json::json!([{
                    "output": {
                        "output_id": output_id, "node_id": "model:terminal",
                        "port_name": "x_transformed", "phase": "REFIT",
                        "representation": "tabular_numeric",
                        "sample_ids": ["sample:2", "sample:1"]
                    },
                    "handle": {
                        "handle": stable_handle("x_transformed:REFIT"), "kind": "data",
                        "owner_controller": "controller:model.terminal"
                    }
                }])
            );
            let package = &outcome["initial_full_refit_package"];
            assert_eq!(
                package["data_outputs"],
                serde_json::json!([{"output_id": output_id, "node_id": "model:terminal", "port_name": "x_transformed"}])
            );
            dag_ml_core::InitialFullRefitPackage::from_json(&package.to_string()).unwrap();
            let mut forged = package.clone();
            forged.as_object_mut().unwrap().remove("data_outputs");
            assert!(crate::validate_initial_full_refit_package_json(&forged.to_string()).is_err());

            // Cold replay: prediction only, data only, or both. An unselected
            // data port is never requested from the controller.
            let handles = outcome["node_results"][0]["artifact_handles"].to_string();
            let prediction_id = package["outputs"][0]["output_id"].as_str().unwrap();
            for selected in [
                vec![prediction_id],
                vec![output_id],
                vec![prediction_id, output_id],
            ] {
                let wants_data = selected.contains(&output_id);
                let replay_callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
                let replay: serde_json::Value = crate::strict_json_input(
                    &replay_initial_full_refit_in_process(
                        py,
                        &package.to_string(),
                        &envelope_json,
                        replay_callback.clone_ref(py).into_any(),
                        &handles,
                        &serde_json::json!(selected).to_string(),
                        "run:test:terminal-data.predict",
                        None,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap();
                assert_eq!(
                    *replay_callback.bind(py).borrow().calls.lock().unwrap(),
                    ["PREDICT"]
                );
                let expected_request = if wants_data {
                    vec!["x_transformed".to_string()]
                } else {
                    Vec::new()
                };
                assert_eq!(
                    *replay_callback
                        .bind(py)
                        .borrow()
                        .data_requests
                        .lock()
                        .unwrap(),
                    [expected_request]
                );
                let prediction_count = usize::from(selected.contains(&prediction_id));
                assert_eq!(
                    replay["replay_outcome"]["outputs"]
                        .as_array()
                        .unwrap()
                        .len(),
                    prediction_count
                );
                if !wants_data {
                    assert!(replay.get("data_outputs").is_none());
                    assert!(replay["replay_outcome"].get("data_outputs").is_none());
                    continue;
                }
                let holdout = serde_json::json!(["sample:holdout:1", "sample:holdout:2"]);
                let typed = &replay["replay_outcome"]["data_outputs"];
                assert_eq!(typed.as_array().unwrap().len(), 1);
                assert_eq!(typed[0]["phase"], "PREDICT");
                assert_eq!(typed[0]["sample_ids"], holdout);
                assert!(
                    typed[0].get("handle").is_none(),
                    "handles are not outcome evidence"
                );
                assert_eq!(replay["data_outputs"][0]["output"], typed[0]);
                assert_eq!(replay["data_outputs"][0]["handle"]["kind"], "data");
            }

            // A controller that ignores the request is refused by the owner.
            let silent = Py::new(
                py,
                TerminalPredictCallback {
                    explicit_phase: true,
                    omit_data_output: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let error = refit(&dsl, &silent).unwrap_err().to_string();
            assert!(
                error.contains("did not return requested terminal data output"),
                "{error}"
            );

            // Only a model step can expose a terminal data observation.
            let mut transform = dsl.clone();
            let model = transform["steps"][0].clone();
            transform["steps"] = serde_json::json!([
                {"kind": "transform", "id": "transform:snv", "operator": {"type": "Snv"},
                 "data_output_ports": [{"name": "x_snv", "representation": "tabular_numeric"}]},
                model
            ]);
            let error = refit(&transform, &plain).unwrap_err().to_string();
            assert!(
                error.contains("only a model step can expose a terminal data output"),
                "{error}"
            );
        });
    }

    #[test]
    fn initial_full_refit_terminal_procedures_are_typed_recorded_and_replayed() {
        Python::initialize();
        Python::attach(|py| {
            let mut dsl: serde_json::Value =
                crate::strict_json_input(&terminal_predict_dsl_json()).unwrap();
            dsl.as_object_mut().unwrap().remove("split_invocation");
            let mut envelope: ExternalDataPlanEnvelope =
                crate::strict_json_input(&terminal_predict_envelope_json()).unwrap();
            envelope.data_content_fingerprint = Some("e".repeat(64));
            envelope.target_content_fingerprint = Some("f".repeat(64));
            let relations = envelope
                .coordinator_relations
                .as_ref()
                .unwrap()
                .fingerprint()
                .unwrap();
            envelope.relation_fingerprint = Some(relations.clone());
            dsl["data_bindings"][0]["relation_fingerprint"] = serde_json::json!(relations);
            let envelope_json = serde_json::to_string(&envelope).unwrap();
            // The controller manifest admits the procedure before dispatch.
            let mut admitting: serde_json::Value =
                crate::strict_json_input(&terminal_predict_manifest_json()).unwrap();
            admitting[0]["terminal_procedures"] = serde_json::json!(["n4m:utilities.hotelling_t2"]);
            let admitting = admitting.to_string();
            let refit_with = |dsl: &serde_json::Value,
                              callback: &Py<TerminalPredictCallback>,
                              manifests: &str| {
                execute_phase_in_process(
                    py,
                    &dsl.to_string(),
                    &envelope_json,
                    manifests,
                    callback.clone_ref(py).into_any(),
                    "REFIT",
                    Some(vec!["sample:2".into(), "sample:1".into()]),
                    Some("package:test:terminal-procedure".into()),
                    None,
                    None,
                    None,
                    None,
                )
            };
            let refit = |dsl: &serde_json::Value, callback: &Py<TerminalPredictCallback>| {
                refit_with(dsl, callback, &admitting)
            };
            let callback = |omit_procedure| {
                Py::new(
                    py,
                    TerminalPredictCallback {
                        explicit_phase: true,
                        omit_procedure,
                        ..Default::default()
                    },
                )
                .unwrap()
            };

            // Prediction-only callers: no request, no record, unchanged package.
            let plain = callback(false);
            let outcome: serde_json::Value =
                crate::strict_json_input(&refit(&dsl, &plain).unwrap()).unwrap();
            assert!(outcome.get("procedure_record").is_none());
            assert!(outcome["initial_full_refit_package"]
                .get("procedure_outputs")
                .is_none());
            assert_eq!(
                *plain.bind(py).borrow().procedure_requests.lock().unwrap(),
                [Vec::<String>::new()]
            );

            dsl["steps"][0]["data_output_ports"] =
                serde_json::json!([{"name": "x_transformed", "representation": "tabular_numeric"}]);
            dsl["steps"][0]["terminal_procedures"] = serde_json::json!([{
                "name": "t2", "operator": "n4m:utilities.hotelling_t2",
                "input_port": "x_transformed", "params": {"n_components": 2}
            }]);
            let host = callback(false);
            let outcome: serde_json::Value =
                crate::strict_json_input(&refit(&dsl, &host).unwrap()).unwrap();
            assert_eq!(
                *host.bind(py).borrow().procedure_requests.lock().unwrap(),
                [vec!["t2".to_string()]]
            );
            // The data port feeds the procedure; it is captured separately.
            assert_eq!(
                *host.bind(py).borrow().data_requests.lock().unwrap(),
                [vec!["x_transformed".to_string()]]
            );
            let output_id = "output:model:terminal:t2";
            let package = &outcome["initial_full_refit_package"];
            assert_eq!(
                package["procedure_outputs"],
                serde_json::json!([{
                    "output_id": output_id, "node_id": "model:terminal", "port_name": "t2",
                    "result_fingerprint":
                        outcome["procedure_record"]["procedure_results"][0]["result_fingerprint"]
                }])
            );
            let package_typed =
                dag_ml_core::InitialFullRefitPackage::from_json(&package.to_string()).unwrap();
            let record = &outcome["procedure_record"];
            assert_eq!(
                record["package_fingerprint"],
                package["package_fingerprint"]
            );
            assert_eq!(record["data_identities"], package["data_identities"]);
            let result = &record["procedure_results"][0];
            assert_eq!(result["phase"], "REFIT");
            assert_eq!(result["operator"], "n4m:utilities.hotelling_t2");
            assert_eq!(result["input_port"], "x_transformed");
            assert_eq!(result["params"], serde_json::json!({"n_components": 2}));
            assert_eq!(
                result["sample_ids"],
                serde_json::json!(["sample:2", "sample:1"])
            );
            let kinds = result["outputs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|output| {
                    (
                        output["name"].as_str().unwrap(),
                        output["kind"].as_str().unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            assert_eq!(
                kinds,
                [
                    ("n_rows", "scalar"),
                    ("per_row", "double_matrix"),
                    ("undefined", "scalar"),
                    ("status", "int_vector"),
                    ("wide", "int64_vector"),
                    ("operator", "string_vector"),
                ]
            );
            assert_eq!(result["outputs"][2]["value"], "NaN");
            assert_eq!(result["outputs"][4]["values"][0], "9007199254740993");
            // The package closed the exact result digest during the capture.
            assert_eq!(
                package["procedure_outputs"][0]["result_fingerprint"],
                result["result_fingerprint"]
            );
            let record_json = record.to_string();
            let typed = dag_ml_core::InitialRefitProcedureRecord::from_json(&record_json).unwrap();
            typed.validate_against(&package_typed).unwrap();
            // The results-only record holds the recipe, not fitted state.
            for key in [
                "raw_artifact_payloads",
                "artifacts",
                "artifact_handles",
                "states",
            ] {
                assert!(!record_json.contains(&format!("\"{key}\"")), "{key}");
            }
            assert_eq!(
                record["effective_plan_fingerprint"],
                package["effective_plan_fingerprint"]
            );
            let mut tampered = record.clone();
            tampered["procedure_results"][0]["outputs"][0]["value"] = serde_json::json!(3.0);
            assert!(
                dag_ml_core::InitialRefitProcedureRecord::from_json(&tampered.to_string()).is_err()
            );
            // A forged value with a recomputed result digest and record
            // fingerprint is self-consistent, but not the captured result.
            let mut forged: dag_ml_core::InitialRefitProcedureRecord =
                serde_json::from_value(record.clone()).unwrap();
            forged.procedure_results[0].outputs[0] = serde_json::from_value(
                serde_json::json!({"kind": "scalar", "name": "n_rows", "value": 3.0}),
            )
            .unwrap();
            forged.procedure_results[0].result_fingerprint = forged.procedure_results[0]
                .compute_result_fingerprint()
                .unwrap();
            forged.record_fingerprint = forged.compute_fingerprint().unwrap();
            let forged_json = serde_json::to_string(&forged).unwrap();
            dag_ml_core::InitialRefitProcedureRecord::from_json(&forged_json).unwrap();
            let error = dag_ml_core::validate_initial_refit_procedure_record_json(
                &forged_json,
                Some(&package.to_string()),
                None,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("differs from its package"), "{error}");
            // A second capture reproduces the record exactly; the forgery does not.
            let again: serde_json::Value =
                crate::strict_json_input(&refit(&dsl, &callback(false)).unwrap()).unwrap();
            let again_json = again["procedure_record"].to_string();
            dag_ml_core::validate_initial_refit_procedure_record_json(
                &record_json,
                Some(&package.to_string()),
                Some(&again_json),
            )
            .unwrap();
            let error = dag_ml_core::validate_initial_refit_procedure_record_json(
                &forged_json,
                None,
                Some(&again_json),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("re-fit differs at `n_rows`"), "{error}");
            let mut forged = package.clone();
            forged.as_object_mut().unwrap().remove("procedure_outputs");
            assert!(crate::validate_initial_full_refit_package_json(&forged.to_string()).is_err());

            // Cold replay selects the procedure alone or with the prediction.
            let handles = outcome["node_results"][0]["artifact_handles"].to_string();
            let prediction_id = package["outputs"][0]["output_id"].as_str().unwrap();
            for selected in [
                vec![output_id],
                vec![prediction_id, output_id],
                vec![prediction_id],
            ] {
                let wants = selected.contains(&output_id);
                let replay_callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
                let replay: serde_json::Value = crate::strict_json_input(
                    &replay_initial_full_refit_in_process(
                        py,
                        &package.to_string(),
                        &envelope_json,
                        replay_callback.clone_ref(py).into_any(),
                        &handles,
                        &serde_json::json!(selected).to_string(),
                        "run:test:terminal-procedure.predict",
                        None,
                        None,
                    )
                    .unwrap(),
                )
                .unwrap();
                let requested = replay_callback
                    .bind(py)
                    .borrow()
                    .procedure_requests
                    .lock()
                    .unwrap()
                    .clone();
                let outcome = &replay["replay_outcome"];
                if !wants {
                    assert_eq!(requested, [Vec::<String>::new()]);
                    assert!(outcome.get("procedure_results").is_none());
                    continue;
                }
                assert_eq!(requested, [vec!["t2".to_string()]]);
                let replayed = &outcome["procedure_results"][0];
                assert_eq!(replayed["phase"], "PREDICT");
                assert_eq!(
                    replayed["sample_ids"],
                    serde_json::json!(["sample:holdout:1", "sample:holdout:2"])
                );
                assert_eq!(replayed["outputs"][0]["value"], 2.0);
                let typed: dag_ml_core::InitialRefitReplayOutcome =
                    serde_json::from_value(outcome.clone()).unwrap();
                assert_eq!(
                    typed.outcome_fingerprint,
                    typed.compute_fingerprint().unwrap()
                );
            }

            // A controller that ignores the request is refused by the owner.
            let error = refit(&dsl, &callback(true)).unwrap_err().to_string();
            assert!(
                error.contains("did not return every requested terminal procedure result"),
                "{error}"
            );
            // A controller manifest that does not admit the procedure is
            // refused at plan validation, before any dispatch.
            let blind = callback(false);
            let error = refit_with(&dsl, &blind, &terminal_predict_manifest_json())
                .unwrap_err()
                .to_string();
            assert!(error.contains("is not admitted by controller"), "{error}");
            assert!(blind.bind(py).borrow().calls.lock().unwrap().is_empty());
            // The procedure input must be a declared data port of the model.
            let mut unknown = dsl.clone();
            unknown["steps"][0]["terminal_procedures"][0]["input_port"] = serde_json::json!("x");
            let error = refit(&unknown, &plain).unwrap_err().to_string();
            assert!(error.contains("is not a Data output port"), "{error}");
        });
    }

    #[test]
    fn initial_full_refit_raw_package_replays_without_host_sidecars() {
        Python::initialize();
        Python::attach(|py| {
            let mut dsl: serde_json::Value =
                crate::strict_json_input(&terminal_predict_dsl_json()).unwrap();
            dsl.as_object_mut().unwrap().remove("split_invocation");
            let mut envelope: ExternalDataPlanEnvelope =
                crate::strict_json_input(&terminal_predict_envelope_json()).unwrap();
            envelope.data_content_fingerprint = Some("e".repeat(64));
            envelope.target_content_fingerprint = Some("f".repeat(64));
            let relation_fingerprint = envelope
                .coordinator_relations
                .as_ref()
                .unwrap()
                .fingerprint()
                .unwrap();
            envelope.relation_fingerprint = Some(relation_fingerprint.clone());
            dsl["data_bindings"][0]["relation_fingerprint"] =
                serde_json::json!(relation_fingerprint);
            let refit_callback = Py::new(
                py,
                TerminalPredictCallback {
                    explicit_phase: true,
                    portable_raw: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let capture_artifacts = Py::new(py, ArtifactCallback::default()).unwrap();
            let captured = execute_phase_in_process(
                py,
                &dsl.to_string(),
                &serde_json::to_string(&envelope).unwrap(),
                &terminal_predict_manifest_json(),
                refit_callback.into_any(),
                "REFIT",
                Some(vec!["sample:2".into(), "sample:1".into()]),
                Some("package:test:python.raw".into()),
                Some(capture_artifacts.clone_ref(py).into_any()),
                None,
                None,
                None,
            )
            .unwrap();
            let captured: serde_json::Value = crate::strict_json_input(&captured).unwrap();
            let package = &captured["initial_full_refit_package"];
            assert_eq!(package["artifacts"][0]["load_mode"], "native_portable");
            assert_eq!(
                package["raw_artifact_payloads"]["artifact:model:terminal:refit"],
                serde_json::json!([1, 2, 3])
            );
            let predict_callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
            let replay_artifacts = Py::new(py, ArtifactCallback::default()).unwrap();
            let output_ids = serde_json::json!([package["outputs"][0]["output_id"]]).to_string();
            let replay = replay_initial_full_refit_in_process(
                py,
                &package.to_string(),
                &serde_json::to_string(&envelope).unwrap(),
                predict_callback.clone_ref(py).into_any(),
                "{}",
                &output_ids,
                "run:test:python.raw.predict",
                Some(replay_artifacts.clone_ref(py).into_any()),
                None,
            )
            .unwrap();
            let replay: serde_json::Value = crate::strict_json_input(&replay).unwrap();
            assert_eq!(
                replay["replay_outcome"]["outputs"]
                    .as_array()
                    .unwrap()
                    .len(),
                1
            );
            assert!(*predict_callback
                .bind(py)
                .borrow()
                .saw_predict_refit_artifact
                .lock()
                .unwrap());
            let capture_calls = capture_artifacts
                .bind(py)
                .borrow()
                .calls
                .lock()
                .unwrap()
                .clone();
            let replay_calls = replay_artifacts
                .bind(py)
                .borrow()
                .calls
                .lock()
                .unwrap()
                .clone();
            assert_eq!(capture_calls, ["export"]);
            assert_eq!(replay_calls, ["hydrate", "release"]);
        });
    }

    #[test]
    fn explicit_phase_rejects_invalid_phase_and_unattested_predict_before_callback() {
        Python::initialize();
        Python::attach(|py| {
            let callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
            for phase in ["FIT_CV", "PREDICT"] {
                let error = execute_phase_in_process(py, "{}", include_str!("../../dag-ml-core/tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"), "[]", callback.clone_ref(py).into_any(), phase, None, None, None, None, None, None).unwrap_err().to_string();
                assert!(
                    error.contains(if phase == "FIT_CV" {
                        "REFIT or PREDICT"
                    } else {
                        "V2"
                    }),
                    "{error}"
                );
            }
            assert!(callback.bind(py).borrow().calls.lock().unwrap().is_empty());
        });
    }

    #[test]
    fn explicit_phase_rejects_unresolved_operator_choices_before_callback() {
        Python::initialize();
        Python::attach(|py| {
            let callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
            let error = execute_phase_in_process(
                py,
                include_str!("../../../examples/pipeline_dsl_nirs4all_generator_parity.json"),
                &terminal_predict_envelope_json(),
                &terminal_predict_manifest_json(),
                callback.clone_ref(py).into_any(),
                "REFIT",
                Some(vec!["sample:1".into(), "sample:2".into()]),
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("resolved operator choices"), "{error}");
            assert!(callback.bind(py).borrow().calls.lock().unwrap().is_empty());
        });
    }

    #[test]
    fn explicit_phase_rejects_missing_duplicate_subset_or_external_training_ids() {
        Python::initialize();
        Python::attach(|py| {
            let callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
            let mut dsl: serde_json::Value =
                crate::strict_json_input(&terminal_predict_dsl_json()).unwrap();
            dsl.as_object_mut().unwrap().remove("split_invocation");
            for ids in [
                None,
                Some(vec![]),
                Some(vec!["sample:1".into()]),
                Some(vec!["sample:1".into(), "sample:1".into()]),
                Some(vec!["sample:1".into(), "sample:holdout:1".into()]),
            ] {
                let error = execute_phase_in_process(
                    py,
                    &dsl.to_string(),
                    &terminal_predict_envelope_json(),
                    &terminal_predict_manifest_json(),
                    callback.clone_ref(py).into_any(),
                    "REFIT",
                    ids,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .unwrap_err()
                .to_string();
                assert!(error.contains("training_sample_ids"), "{error}");
            }
            let error = execute_phase_in_process(
                py,
                &dsl.to_string(),
                &terminal_predict_envelope_json(),
                &terminal_predict_manifest_json(),
                callback.clone_ref(py).into_any(),
                "PREDICT",
                Some(vec!["sample:1".into()]),
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("must not supply training_sample_ids"),
                "{error}"
            );
            assert!(callback.bind(py).borrow().calls.lock().unwrap().is_empty());
        });
    }

    #[test]
    fn explicit_phase_refuses_fold_campaign_instead_of_ignoring_training_order() {
        Python::initialize();
        Python::attach(|py| {
            let callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
            let error = execute_phase_in_process(
                py,
                &terminal_predict_dsl_json(),
                &terminal_predict_envelope_json(),
                &terminal_predict_manifest_json(),
                callback.clone_ref(py).into_any(),
                "REFIT",
                Some(vec!["sample:2".into(), "sample:1".into()]),
                None,
                None,
                None,
                None,
                None,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("without a split invocation"), "{error}");
            assert!(callback.bind(py).borrow().calls.lock().unwrap().is_empty());
        });
    }

    #[test]
    fn py_in_process_terminal_predict_replays_refit_artifact_for_exact_v2_cohort() {
        Python::initialize();
        Python::attach(|py| {
            let callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
            let payload = run_cv_refit_predict_in_process(
                py,
                &terminal_predict_dsl_json(),
                &terminal_predict_envelope_json(),
                &terminal_predict_manifest_json(),
                callback.clone_ref(py).into_any(),
                "rmse",
                r#"{"node_id":"model:terminal","port":"oof"}"#,
            )
            .expect("V2 terminal in-process execution succeeds");
            let outcome: serde_json::Value = crate::strict_json_input(&payload).unwrap();
            assert_eq!(
                outcome["terminal_prediction"]["sample_ids"],
                serde_json::json!(["sample:holdout:1", "sample:holdout:2"])
            );
            assert_eq!(outcome["terminal_prediction"]["partition"], "final");
            assert_eq!(
                outcome["terminal_receipt"]["terminal_node_id"],
                "model:terminal"
            );
            assert_eq!(outcome["terminal_receipt"]["terminal_port"], "oof");
            assert_eq!(
                outcome["execution_bundle"]["refit_artifacts"]
                    .as_array()
                    .unwrap()
                    .len(),
                1
            );
            let callback = callback.bind(py).borrow();
            assert!(*callback.saw_predict_refit_artifact.lock().unwrap());
            assert_eq!(
                callback.calls.lock().unwrap().as_slice(),
                ["FIT_CV", "FIT_CV", "REFIT", "PREDICT"]
            );
        });
    }

    #[test]
    fn py_in_process_terminal_predict_refuses_v1_before_callback() {
        Python::initialize();
        Python::attach(|py| {
            let callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
            let error = run_cv_refit_predict_in_process(
                py,
                "{}",
                include_str!("../../dag-ml-core/tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"),
                "[]",
                callback.clone_ref(py).into_any(),
                "rmse",
                "{}",
            )
            .expect_err("V1 terminal path must fail before parsing the campaign");
            assert!(error
                .to_string()
                .contains("requires external data-plan envelope V2"));
            assert!(callback.bind(py).borrow().calls.lock().unwrap().is_empty());
        });
    }

    #[test]
    fn py_in_process_terminal_predict_preflights_selector_and_aggregation_before_callback() {
        Python::initialize();
        Python::attach(|py| {
            for (dsl_json, selector_json, expected) in [
                (
                    terminal_predict_dsl_json(),
                    r#"{"node_id":"model:terminal","port":"missing"}"#.to_string(),
                    "has no output port `missing`",
                ),
                (
                    terminal_predict_observation_aggregation_dsl_json(),
                    r#"{"node_id":"model:terminal","port":"oof"}"#.to_string(),
                    "unsupported non-sample aggregation",
                ),
            ] {
                let callback = Py::new(py, TerminalPredictCallback::default()).unwrap();
                let error = run_cv_refit_predict_in_process(
                    py,
                    &dsl_json,
                    &terminal_predict_envelope_json(),
                    &terminal_predict_manifest_json(),
                    callback.clone_ref(py).into_any(),
                    "rmse",
                    &selector_json,
                )
                .expect_err("invalid terminal requests must fail before FIT_CV");
                assert!(
                    error.to_string().contains(expected),
                    "unexpected terminal preflight error: {error}"
                );
                assert!(
                    callback.bind(py).borrow().calls.lock().unwrap().is_empty(),
                    "terminal preflight must not invoke a controller callback"
                );
            }
        });
    }
}

/// Validate a complete prepared-plan host checkpoint and replay native SELECT.
/// There is no operator registry or optimizer implementation in this path.
#[pyfunction]
pub fn validate_host_hpo_snapshot_json(
    plan_json: &str,
    envelope_json: &str,
    request_json: &str,
    checkpoint_json: &str,
) -> PyResult<String> {
    struct FrozenOptimizer;
    impl dag_ml_core::HostHpoProposalSource for FrozenOptimizer {
        fn ask(
            &mut self,
            _: u32,
        ) -> dag_ml_core::Result<Option<BTreeMap<String, serde_json::Value>>> {
            Err(CoreDagMlError::RuntimeValidation(
                "cold checkpoint validation cannot ask".into(),
            ))
        }
        fn tell(&mut self, _: u32, _: f64) -> dag_ml_core::Result<()> {
            Err(CoreDagMlError::RuntimeValidation(
                "cold checkpoint validation cannot tell".into(),
            ))
        }
    }
    struct FrozenProgress;
    impl dag_ml_core::HostHpoProgress for FrozenProgress {
        fn checkpoint(
            &mut self,
            _: &dag_ml_core::HostHpoCheckpoint,
            _: dag_ml_core::HostHpoSearchStatus,
        ) -> dag_ml_core::Result<bool> {
            Ok(true)
        }
    }
    let plan = ExecutionPlan::from_json(plan_json).map_err(py_core_error)?;
    let envelope: ExternalDataPlanEnvelope =
        crate::strict_json_input(envelope_json).map_err(py_serde_error)?;
    let request: dag_ml_core::HostHpoSearchRequest =
        crate::strict_json_input(request_json).map_err(py_serde_error)?;
    let checkpoint: dag_ml_core::HostHpoCheckpoint =
        crate::strict_json_input(checkpoint_json).map_err(py_serde_error)?;
    if checkpoint.trials.len() != request.trial_budget as usize {
        return Err(py_core_error(CoreDagMlError::RuntimeValidation(
            "cold checkpoint validation requires a complete terminal budget".into(),
        )));
    }
    let options = dag_ml_core::HostHpoResumeOptions::from_envelope(&envelope, Some(checkpoint))
        .map_err(py_core_error)?;
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:checkpoint.validation").map_err(py_core_error)?,
        envelope,
    )
    .map_err(py_core_error)?;
    let outcome = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &RuntimeControllerRegistry::new(),
            &provider,
            &request,
            &mut FrozenOptimizer,
            &options,
            &mut FrozenProgress,
        )
        .map_err(py_core_error)?;
    serde_json::to_string(&outcome).map_err(py_serde_error)
}
