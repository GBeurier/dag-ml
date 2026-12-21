#include "mex.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
typedef HMODULE LibraryHandle;
#define OPEN_LIBRARY(path) LoadLibraryA(path)
#define CLOSE_LIBRARY(library) FreeLibrary(library)
#define LOAD_SYMBOL(library, name) GetProcAddress(library, name)
#else
#include <dlfcn.h>
typedef void *LibraryHandle;
#define OPEN_LIBRARY(path) dlopen(path, RTLD_NOW | RTLD_LOCAL)
#define CLOSE_LIBRARY(library) dlclose(library)
#define LOAD_SYMBOL(library, name) dlsym(library, name)
#endif

/* C ABI transport types mirrored from dag_ml.h, as in the other MEX bridges. */
typedef uint32_t DagMlStatusCode;

typedef struct DagMlString {
    char *ptr;
    size_t len;
} DagMlString;

typedef struct DagMlOwnedBytes {
    uint8_t *ptr;
    size_t len;
    size_t capacity;
} DagMlOwnedBytes;

enum { DAG_ML_STATUS_OK = 0 };

typedef DagMlStatusCode (*CompileGraphFn)(
    const uint8_t *, size_t, DagMlOwnedBytes *, DagMlString *);
typedef void (*FreeBytesFn)(DagMlOwnedBytes);
typedef void (*FreeStringFn)(DagMlString);

void mexFunction(int nlhs, mxArray *plhs[], int nrhs, const mxArray *prhs[]) {
    if (nlhs != 1 || nrhs != 2 || !mxIsUint8(prhs[0]) || !mxIsChar(prhs[1])) {
        mexErrMsgIdAndTxt("dagml:CompilePipelineDslGraph:Arguments",
                         "Expected DSL bytes and the native library path.");
    }
    char *library_path = mxArrayToString(prhs[1]);
    if (!library_path) {
        mexErrMsgIdAndTxt("dagml:CompilePipelineDslGraph:Library",
                         "Could not read the native library path.");
    }
    LibraryHandle library = OPEN_LIBRARY(library_path);
    mxFree(library_path);
    if (!library) {
        mexErrMsgIdAndTxt("dagml:CompilePipelineDslGraph:Library",
                         "Could not load the native DAG-ML library.");
    }
    CompileGraphFn compile = (CompileGraphFn)LOAD_SYMBOL(library, "dagml_pipeline_dsl_compile_json");
    FreeBytesFn free_bytes = (FreeBytesFn)LOAD_SYMBOL(library, "dagml_owned_bytes_free");
    FreeStringFn free_string = (FreeStringFn)LOAD_SYMBOL(library, "dagml_string_free");
    if (!compile || !free_bytes || !free_string) {
        CLOSE_LIBRARY(library);
        mexErrMsgIdAndTxt("dagml:CompilePipelineDslGraph:Abi",
                         "The native DAG-ML library lacks the DSL graph compilation ABI.");
    }

    DagMlOwnedBytes out = {0};
    DagMlString error = {0};
    DagMlStatusCode status = compile((const uint8_t *)mxGetData(prhs[0]),
                                    mxGetNumberOfElements(prhs[0]), &out, &error);
    if (status != DAG_ML_STATUS_OK || !out.ptr) {
        const char *fallback = status == DAG_ML_STATUS_OK ?
            "invalid output bytes" : "no native error message";
        const char *source = error.ptr ? error.ptr : fallback;
        size_t len = error.ptr ? error.len : strlen(fallback);
        char message[1024];
        size_t count = len < sizeof(message) - 1 ? len : sizeof(message) - 1;
        memcpy(message, source, count);
        message[count] = '\0';
        if (out.ptr) free_bytes(out);
        if (error.ptr) free_string(error);
        CLOSE_LIBRARY(library);
        mexErrMsgIdAndTxt("dagml:CompilePipelineDslGraph:Compiler", "%s", message);
    }
    plhs[0] = mxCreateNumericMatrix(1, out.len, mxUINT8_CLASS, mxREAL);
    memcpy(mxGetData(plhs[0]), out.ptr, out.len);
    free_bytes(out);
    if (error.ptr) free_string(error);
    CLOSE_LIBRARY(library);
}
