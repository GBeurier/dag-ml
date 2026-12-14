//! Browser nested grouped selection. Every loop, selection and score stays in
//! dag-ml-core; JavaScript owns operators through the synchronous controller
//! callback (for example `ExampleWasmRegressionController`), and numeric rows
//! never cross this boundary.

use super::*;
use dag_ml_core::{
    execute_nested_selection_with_metrics, BuiltinNestedSelectionMetrics, ExternalDataPlanEnvelope,
    InMemoryDataProvider, NestedSelectionMetrics, RegressionMetricKind,
};

/// Host metrics through a synchronous callback
/// `(metricName, payloadJson) => number`, payload `{"y_true": [...], "y_pred": [...]}`.
struct JsMetrics(js_sys::Function);

impl NestedSelectionMetrics for JsMetrics {
    fn regression_metric(
        &self,
        metric: RegressionMetricKind,
        y_true: &[f64],
        y_pred: &[f64],
    ) -> CoreResult<f64> {
        let payload =
            serde_json::to_string(&serde_json::json!({"y_true": y_true, "y_pred": y_pred}))
                .map_err(CoreDagMlError::Serialization)?;
        let value = self
            .0
            .call2(
                &JsValue::NULL,
                &JsValue::from_str(metric.name()),
                &JsValue::from_str(&payload),
            )
            .map_err(|error| {
                CoreDagMlError::RuntimeValidation(format!(
                    "JS metrics `{}` threw: {}",
                    metric.name(),
                    crate::js_text::js_failure_text(&error)
                ))
            })?;
        value.as_f64().ok_or_else(|| {
            CoreDagMlError::RuntimeValidation(format!(
                "JS metrics `{}` must return a number",
                metric.name()
            ))
        })
    }
}

/// Run `execute_nested_selection` with JS controllers in the same worker.
/// `trusted_controller_manifests_json` resolves the request's graph nodes and
/// registers one bridge controller per manifest; `js_invoke` is
/// `(controllerId, taskJson, exactSeed) => nodeResultJson`. The envelope must
/// attest the request campaign's data bindings. The optional `js_metrics`
/// computes the selection and pooled metrics (`mse`, `rmse`, `mae`); without
/// it the DAG-ML metric registry is used. Returns the outcome JSON.
#[wasm_bindgen]
pub fn execute_nested_selection_json(
    request_json: &js_sys::JsString,
    trusted_controller_manifests_json: &js_sys::JsString,
    data_envelope_json: &js_sys::JsString,
    js_invoke: &js_sys::Function,
    js_metrics: Option<js_sys::Function>,
) -> Result<String, JsValue> {
    let request_json = crate::js_text::text_argument(request_json, "request_json")?;
    let trusted_controller_manifests_json = crate::js_text::text_argument(
        trusted_controller_manifests_json,
        "trusted_controller_manifests_json",
    )?;
    let data_envelope_json =
        crate::js_text::text_argument(data_envelope_json, "data_envelope_json")?;
    execute_nested_selection_json_impl(
        &request_json,
        &trusted_controller_manifests_json,
        &data_envelope_json,
        js_invoke,
        js_metrics,
    )
}

fn execute_nested_selection_json_impl(
    request_json: &str,
    trusted_controller_manifests_json: &str,
    data_envelope_json: &str,
    js_invoke: &js_sys::Function,
    js_metrics: Option<js_sys::Function>,
) -> Result<String, JsValue> {
    let request: dag_ml_core::NestedSelectionRequest = deserialize_external_contract(
        request_json,
        "nested selection request",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    with_nested_selection_host(
        trusted_controller_manifests_json,
        data_envelope_json,
        js_invoke,
        js_metrics,
        |registry, controllers, provider, metrics| {
            execute_nested_selection_with_metrics(
                &request,
                registry,
                controllers,
                provider,
                metrics,
            )
        },
    )
}

/// Build the default ordered outer CV partition for individual samples.
#[wasm_bindgen]
pub fn contiguous_stack_folds_json(
    sample_ids_json: &js_sys::JsString,
    splits: usize,
) -> Result<String, JsValue> {
    let sample_ids_json = crate::js_text::text_argument(sample_ids_json, "sample_ids_json")?;
    let ids = deserialize_external_contract(
        &sample_ids_json,
        "ordered stack sample IDs",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let folds = dag_ml_core::contiguous_stack_folds(ids, splits).map_err(js_core_error)?;
    serde_json::to_string(&folds)
        .map_err(|error| js_core_error(CoreDagMlError::Serialization(error)))
}

/// Build the ordered inner CV scopes of a declared outer stack partition.
#[wasm_bindgen]
pub fn contiguous_stack_training_scopes_json(
    outer_folds_json: &js_sys::JsString,
    inner_splits: usize,
) -> Result<String, JsValue> {
    let outer_folds_json = crate::js_text::text_argument(outer_folds_json, "outer_folds_json")?;
    let outer = deserialize_external_contract(
        &outer_folds_json,
        "ordered stack outer folds",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let scopes = dag_ml_core::contiguous_stack_training_scopes(&outer, inner_splits)
        .map_err(js_core_error)?;
    serde_json::to_string(&scopes)
        .map_err(|error| js_core_error(CoreDagMlError::Serialization(error)))
}

/// Select and join base models that emit a jointly fitted response vector.
#[wasm_bindgen]
pub fn execute_nested_response_stack_selection_json(
    request_json: &js_sys::JsString,
    response_names_json: &js_sys::JsString,
    trusted_controller_manifests_json: &js_sys::JsString,
    data_envelope_json: &js_sys::JsString,
    js_invoke: &js_sys::Function,
    js_metrics: Option<js_sys::Function>,
) -> Result<String, JsValue> {
    let request_json = crate::js_text::text_argument(request_json, "request_json")?;
    let response_names_json =
        crate::js_text::text_argument(response_names_json, "response_names_json")?;
    let trusted_controller_manifests_json = crate::js_text::text_argument(
        trusted_controller_manifests_json,
        "trusted_controller_manifests_json",
    )?;
    let data_envelope_json =
        crate::js_text::text_argument(data_envelope_json, "data_envelope_json")?;
    let request = deserialize_external_contract(
        &request_json,
        "nested response stack request",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let response_names: Vec<String> = deserialize_external_contract(
        &response_names_json,
        "joint response names",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    with_nested_selection_host(
        &trusted_controller_manifests_json,
        &data_envelope_json,
        js_invoke,
        js_metrics,
        |registry, controllers, provider, metrics| {
            dag_ml_core::execute_nested_response_stack_selection(
                &request,
                &response_names,
                registry,
                controllers,
                provider,
                metrics,
            )
        },
    )
}

/// Select each stack branch in nested CV, assemble aligned OOF calibration,
/// and select the full-training branch parameters. Uses an explicit outer
/// partition shared by every branch.
#[wasm_bindgen]
pub fn execute_nested_stack_selection_json(
    request_json: &js_sys::JsString,
    trusted_controller_manifests_json: &js_sys::JsString,
    data_envelope_json: &js_sys::JsString,
    js_invoke: &js_sys::Function,
    js_metrics: Option<js_sys::Function>,
) -> Result<String, JsValue> {
    let request_json = crate::js_text::text_argument(request_json, "request_json")?;
    let trusted_controller_manifests_json = crate::js_text::text_argument(
        trusted_controller_manifests_json,
        "trusted_controller_manifests_json",
    )?;
    let data_envelope_json =
        crate::js_text::text_argument(data_envelope_json, "data_envelope_json")?;
    let request: dag_ml_core::NestedStackSelectionRequest = deserialize_external_contract(
        &request_json,
        "nested stack selection request",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    with_nested_selection_host(
        &trusted_controller_manifests_json,
        &data_envelope_json,
        js_invoke,
        js_metrics,
        |registry, controllers, provider, metrics| {
            dag_ml_core::execute_nested_stack_selection(
                &request,
                registry,
                controllers,
                provider,
                metrics,
            )
        },
    )
}

/// Tune a single estimator on declared calibration folds. This can select
/// stack meta parameters on the already assembled OOF calibration table.
#[wasm_bindgen]
pub fn select_parameters_for_full_fit_json(
    request_json: &js_sys::JsString,
    folds_json: &js_sys::JsString,
    trusted_controller_manifests_json: &js_sys::JsString,
    data_envelope_json: &js_sys::JsString,
    js_invoke: &js_sys::Function,
    js_metrics: Option<js_sys::Function>,
) -> Result<String, JsValue> {
    let request_json = crate::js_text::text_argument(request_json, "request_json")?;
    let trusted_controller_manifests_json = crate::js_text::text_argument(
        trusted_controller_manifests_json,
        "trusted_controller_manifests_json",
    )?;
    let data_envelope_json =
        crate::js_text::text_argument(data_envelope_json, "data_envelope_json")?;
    let folds_json = crate::js_text::text_argument(folds_json, "folds_json")?;
    let request = deserialize_external_contract(
        &request_json,
        "fit-only selection request",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let folds = deserialize_external_contract(
        &folds_json,
        "fit-only folds",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    with_nested_selection_host(
        &trusted_controller_manifests_json,
        &data_envelope_json,
        js_invoke,
        js_metrics,
        |registry, controllers, provider, metrics| {
            dag_ml_core::select_parameters_for_full_fit(
                &request,
                &folds,
                registry,
                controllers,
                provider,
                metrics,
            )
        },
    )
}

fn with_nested_selection_host<T: serde::Serialize>(
    trusted_controller_manifests_json: &str,
    data_envelope_json: &str,
    js_invoke: &js_sys::Function,
    js_metrics: Option<js_sys::Function>,
    execute: impl FnOnce(
        &dag_ml_core::ControllerRegistry,
        &RuntimeControllerRegistry,
        &InMemoryDataProvider,
        &dyn NestedSelectionMetrics,
    ) -> CoreResult<T>,
) -> Result<String, JsValue> {
    let registry = controller_registry_from_json(trusted_controller_manifests_json)?;
    let envelope: ExternalDataPlanEnvelope = deserialize_external_contract(
        data_envelope_json,
        "data envelope",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:wasm.nested_selection.provider").map_err(js_core_error)?,
        envelope,
    )
    .map_err(js_core_error)?;
    let manifests =
        serde_json::from_str::<Vec<ControllerManifest>>(trusted_controller_manifests_json)
            .map_err(js_serde_error)?;
    let mut controllers = RuntimeControllerRegistry::new();
    for manifest in manifests {
        controllers
            .register(Box::new(JsRuntimeController {
                id: manifest.controller_id,
                js_invoke: js_invoke.clone(),
            }))
            .map_err(js_core_error)?;
    }
    let outcome = match js_metrics {
        Some(callback) => execute(&registry, &controllers, &provider, &JsMetrics(callback)),
        None => execute(
            &registry,
            &controllers,
            &provider,
            &BuiltinNestedSelectionMetrics,
        ),
    }
    .map_err(js_core_error)?;
    serde_json::to_string(&outcome).map_err(js_serde_error)
}
