use super::*;
use dag_ml_core::{execute_staged_selection, StagedSelectionRequest, StagedSelectionResult};

/// Execute ranked stage screening and exact candidate selection in DAG-ML.
/// The synchronous controller receives one JSON task and returns one JSON result.
#[wasm_bindgen]
pub fn execute_staged_selection_json(
    request_json: &str,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let request: StagedSelectionRequest = deserialize_external_contract(
        request_json,
        "staged selection request",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(js_core_error)?;
    let result = execute_staged_selection(&request, |task| {
        let payload = serde_json::to_string(&task)?;
        let value = js_invoke
            .call1(&JsValue::NULL, &JsValue::from_str(&payload))
            .map_err(|error| {
                CoreDagMlError::RuntimeValidation(format!(
                    "staged selection controller threw: {error:?}"
                ))
            })?;
        let text = value.as_string().ok_or_else(|| {
            CoreDagMlError::RuntimeValidation(
                "staged selection controller must return JSON text".into(),
            )
        })?;
        deserialize_external_contract::<StagedSelectionResult, _>(
            &text,
            "staged selection result",
            CoreDagMlError::RuntimeValidation,
        )
    })
    .map_err(js_core_error)?;
    serde_json::to_string(&result).map_err(js_serde_error)
}
