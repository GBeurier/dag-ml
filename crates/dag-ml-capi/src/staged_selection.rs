use super::*;
use dag_ml_core::{
    deserialize_external_contract, execute_staged_selection, parse_staged_selection_request,
    StagedSelectionResult,
};

pub type DagMlStagedSelectionInvoke =
    unsafe extern "C" fn(*mut c_void, DagMlBytesView, *mut DagMlBytesView) -> DagMlStatusCode;

/// Execute staged screening and exact candidate refit on the caller thread.
///
/// # Safety
/// Caller-owned inputs and the callback context must be valid for the call.
/// A successful callback must supply a result view valid until the next callback
/// or until this function returns. Release output with the DAG-ML free functions.
#[no_mangle]
pub unsafe extern "C" fn dagml_execute_staged_selection_json(
    request_json: DagMlBytesView,
    invoke: Option<DagMlStagedSelectionInvoke>,
    user_data: *mut c_void,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    clear_error(error_out);
    clear_owned_bytes(out_json);
    let Some(invoke) = invoke.filter(|_| !out_json.is_null()) else {
        set_error(
            error_out,
            "staged selection callback and output are required",
        );
        return DagMlStatusCode::INVALID_ARGUMENT;
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let request = match parse_external_contract_ptr(
            request_json.ptr,
            request_json.len,
            error_out,
            "staged selection request",
            parse_staged_selection_request,
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        let outcome = execute_staged_selection(&request, |task| {
            let payload = serde_json::to_vec(&task)?;
            let view = DagMlBytesView {
                ptr: payload.as_ptr(),
                len: payload.len(),
            };
            let mut reply = DagMlBytesView {
                ptr: std::ptr::null(),
                len: 0,
            };
            let status = invoke(user_data, view, &mut reply);
            if status != DagMlStatusCode::OK || reply.ptr.is_null() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "staged selection callback failed or supplied no reply ({status:?})"
                )));
            }
            let bytes = slice::from_raw_parts(reply.ptr, reply.len);
            let text = std::str::from_utf8(bytes)
                .map_err(|error| DagMlError::RuntimeValidation(error.to_string()))?;
            deserialize_external_contract::<StagedSelectionResult, _>(
                text,
                "staged selection result",
                DagMlError::RuntimeValidation,
            )
        });
        match outcome {
            Ok(outcome) => write_owned_json(out_json, error_out, &outcome),
            Err(error) => validation_error(error_out, error),
        }
    })) {
        Ok(status) => status,
        Err(_) => {
            set_error(error_out, "panic while executing staged selection");
            DagMlStatusCode::PANIC
        }
    }
}
