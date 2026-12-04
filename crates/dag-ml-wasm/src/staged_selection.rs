use super::*;
use dag_ml_core::{
    execute_staged_selection, parse_staged_selection_request, StagedSelectionResult,
};

/// Execute ranked stage screening and exact candidate selection in DAG-ML.
/// The synchronous controller receives one JSON task and returns one JSON result.
#[wasm_bindgen]
pub fn execute_staged_selection_json(
    request_json: &js_sys::JsString,
    js_invoke: &js_sys::Function,
) -> Result<String, JsValue> {
    let request_json = crate::js_text::text_argument(request_json, "request_json")?;
    let request = parse_staged_selection_request(&request_json).map_err(js_core_error)?;
    let result = execute_staged_selection(&request, |task| {
        let payload = serde_json::to_string(&task)?;
        let value = js_invoke
            .call1(&JsValue::NULL, &JsValue::from_str(&payload))
            .map_err(|error| {
                CoreDagMlError::RuntimeValidation(format!(
                    "staged selection controller threw: {}",
                    crate::js_text::js_failure_text(&error)
                ))
            })?;
        let text = match callback_utf16_string(&value) {
            Ok(Some(text)) => text,
            Ok(None) => {
                return Err(CoreDagMlError::RuntimeValidation(
                    "staged selection controller must return JSON text".into(),
                ))
            }
            Err(()) => {
                return Err(CoreDagMlError::RuntimeValidation(
                    "staged selection controller returned text that is not valid UTF-16".into(),
                ))
            }
        };
        deserialize_external_contract::<StagedSelectionResult, _>(
            &text,
            "staged selection result",
            CoreDagMlError::RuntimeValidation,
        )
    })
    .map_err(js_core_error)?;
    serde_json::to_string(&result).map_err(js_serde_error)
}
