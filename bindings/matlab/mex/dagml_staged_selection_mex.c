/* Synchronous Octave/MATLAB adapter over the DAG-ML staged selection C API. */
#include "dag_ml.h"
#include "mex.h"
#include <string.h>

typedef struct {
    const mxArray *callback;
    char *result;
    mxArray *exception;
} Callback;

static DagMlStatusCode invoke(void *opaque, DagMlBytesView task, DagMlBytesView *result) {
    Callback *state = opaque;
    mxArray *arguments[2];
    mxArray *reply = NULL;
    mxFree(state->result);
    state->result = NULL;
    char *text = mxMalloc(task.len + 1);
    memcpy(text, task.ptr, task.len);
    text[task.len] = 0;
    arguments[0] = (mxArray *)state->callback;
    arguments[1] = mxCreateString(text);
    mxFree(text);
    state->exception = mexCallMATLABWithTrap(1, &reply, 2, arguments, "feval");
    mxDestroyArray(arguments[1]);
    if (reply && mxIsChar(reply)) state->result = mxArrayToString(reply);
    if (reply) mxDestroyArray(reply);
    if (state->exception || !state->result) return DAG_ML_STATUS_VALIDATION_ERROR;
    result->ptr = (const uint8_t *)state->result;
    result->len = strlen(state->result);
    return DAG_ML_STATUS_OK;
}

void mexFunction(int nlhs, mxArray *out[], int nrhs, const mxArray *in[]) {
    if (nrhs != 2 || nlhs != 1 || !mxIsChar(in[0]) || !mxIsClass(in[1], "function_handle")) {
        mexErrMsgIdAndTxt("dagml:StagedSelectionInputs", "Expected JSON text and a task callback.");
    }
    char *request = mxArrayToString(in[0]);
    if (!request) mexErrMsgIdAndTxt("dagml:StagedSelectionInputs", "Cannot read request text.");
    const DagMlBytesView request_view = { (const uint8_t *)request, strlen(request) };
    Callback state = { in[1], NULL, NULL };
    DagMlOwnedBytes outcome = {0};
    DagMlString error = {0};
    const DagMlStatusCode status = dagml_execute_staged_selection_json(
        request_view, invoke, &state, &outcome, &error);
    mxFree(request);
    mxFree(state.result);
    if (status != DAG_ML_STATUS_OK) {
        char *message = mxCalloc(error.len + 1, 1);
        if (error.ptr) memcpy(message, error.ptr, error.len);
        dagml_string_free(error);
        const mxArray *property = state.exception ?
            mxGetProperty(state.exception, 0, "message") : NULL;
        if (!property && state.exception && mxIsStruct(state.exception))
            property = mxGetField(state.exception, 0, "message");
        char *callback_error = property && mxIsChar(property) ? mxArrayToString(property) : NULL;
        if (state.exception) mxDestroyArray(state.exception);
        mexErrMsgIdAndTxt("dagml:StagedSelectionFailed", "%s %s", message,
                          callback_error ? callback_error : "");
    }
    char *text = mxMalloc(outcome.len + 1);
    memcpy(text, outcome.ptr, outcome.len);
    text[outcome.len] = 0;
    dagml_owned_bytes_free(outcome);
    out[0] = mxCreateString(text);
    mxFree(text);
}
