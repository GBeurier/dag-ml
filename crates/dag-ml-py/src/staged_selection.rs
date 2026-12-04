use super::*;
use dag_ml_core::{
    deserialize_external_contract, execute_staged_selection, StagedSelectionRequest,
    StagedSelectionResult,
};

/// Run the native staged coordinator with a Python numerical controller.
/// `invoke` accepts task JSON and returns result JSON.
#[pyfunction]
pub fn execute_staged_selection_json(
    request_json: &str,
    invoke: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let request: StagedSelectionRequest = deserialize_external_contract(
        request_json,
        "staged selection request",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(py_core_error)?;
    let mut callback_error = None;
    let result = execute_staged_selection(&request, |task| {
        let payload = serde_json::to_string(&task)?;
        let text = invoke
            .call1((payload,))
            .and_then(|value| value.extract::<String>())
            .map_err(|error| {
                callback_error = Some(error);
                CoreDagMlError::RuntimeValidation("staged selection controller failed".into())
            })?;
        deserialize_external_contract::<StagedSelectionResult, _>(
            &text,
            "staged selection result",
            CoreDagMlError::RuntimeValidation,
        )
    });
    if let Some(error) = callback_error {
        return Err(error);
    }
    serde_json::to_string(&result.map_err(py_core_error)?).map_err(py_serde_error)
}
