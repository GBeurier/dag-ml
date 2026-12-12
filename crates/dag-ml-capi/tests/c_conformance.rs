use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use dag_ml_core::{
    build_execution_bundle, build_execution_plan, ArtifactId, ArtifactPolicy, ArtifactRef,
    BundleId, CampaignSpec, ControllerCapability, ControllerFitScope, ControllerId,
    ControllerManifest, ControllerRegistry, FitInfluenceTask, FoldId, GraphSpec, HandleKind,
    HandleRef, LineageId, LineageRecord, NodeId, NodeKind, NodePlan, NodeResult, NodeTask, Phase,
    RefitArtifactRecord, RngPolicy, RunId, VariantId,
};
use std::collections::{BTreeMap, BTreeSet};

const C_CONFORMANCE_SOURCE: &str = r#"
#include "dag_ml.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Buffer {
    uint8_t *ptr;
    size_t len;
} Buffer;

static Buffer read_file(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "failed to open %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fprintf(stderr, "failed to seek %s\n", path);
        exit(2);
    }
    long size = ftell(file);
    if (size < 0) {
        fprintf(stderr, "failed to tell %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "failed to rewind %s\n", path);
        exit(2);
    }
    uint8_t *data = (uint8_t *)malloc((size_t)size);
    if (!data) {
        fprintf(stderr, "allocation failure\n");
        exit(2);
    }
    if (fread(data, 1, (size_t)size, file) != (size_t)size) {
        fprintf(stderr, "failed to read %s\n", path);
        exit(2);
    }
    fclose(file);
    Buffer buffer = { data, (size_t)size };
    return buffer;
}

static DagMlBytesView bytes_view(const char *text) {
    DagMlBytesView view = { (const uint8_t *)text, strlen(text) };
    return view;
}

static int contains_bytes(const uint8_t *haystack, size_t haystack_len, const char *needle) {
    size_t needle_len = strlen(needle);
    if (!haystack || needle_len == 0 || needle_len > haystack_len) {
        return 0;
    }
    for (size_t i = 0; i + needle_len <= haystack_len; i++) {
        if (memcmp(haystack + i, needle, needle_len) == 0) {
            return 1;
        }
    }
    return 0;
}

static int extract_string(
    const char *json,
    size_t len,
    const char *pattern,
    char *out,
    size_t out_len
) {
    const char *end = json + len;
    const char *start = strstr(json, pattern);
    if (!start) {
        return 0;
    }
    start += strlen(pattern);
    const char *cursor = start;
    while (cursor < end && *cursor != '"') {
        cursor++;
    }
    if (cursor >= end) {
        return 0;
    }
    size_t value_len = (size_t)(cursor - start);
    if (value_len + 1 > out_len) {
        return 0;
    }
    memcpy(out, start, value_len);
    out[value_len] = '\0';
    return 1;
}

static int extract_seed(const char *json, size_t len, char *out, size_t out_len) {
    const char *end = json + len;
    const char *start = NULL;
    const char *search = json;
    while (search < end) {
        const char *candidate = strstr(search, "\"seed\":");
        if (!candidate || candidate >= end) {
            break;
        }
        start = candidate;
        search = candidate + 1;
    }
    if (!start) {
        return 0;
    }
    start += strlen("\"seed\":");
    while (start < end && (*start == ' ' || *start == '\n' || *start == '\t')) {
        start++;
    }
    const char *cursor = start;
    while (cursor < end && *cursor != ',' && *cursor != '}') {
        cursor++;
    }
    size_t value_len = (size_t)(cursor - start);
    if (value_len + 1 > out_len) {
        return 0;
    }
    memcpy(out, start, value_len);
    out[value_len] = '\0';
    return 1;
}

static unsigned controller_invoke_count = 0;
static unsigned data_callback_count = 0;
static unsigned artifact_materialize_count = 0;

static DagMlStatusCode data_materialize(
    void *user_data,
    DagMlHandle dataset,
    DagMlBytesView request_json,
    DagMlHandle *out_handle
) {
    (void)user_data;
    (void)request_json;
    data_callback_count++;
    if (!out_handle || dataset == 0) {
        return DAG_ML_STATUS_INVALID_ARGUMENT;
    }
    *out_handle = 41;
    return DAG_ML_STATUS_OK;
}

static DagMlStatusCode data_make_view(
    void *user_data,
    DagMlHandle data,
    DagMlBytesView selector_json,
    DagMlHandle *out_view
) {
    (void)user_data;
    (void)selector_json;
    data_callback_count++;
    if (!out_view || data == 0) {
        return DAG_ML_STATUS_INVALID_ARGUMENT;
    }
    *out_view = 42;
    return DAG_ML_STATUS_OK;
}

static unsigned data_release_count = 0;
static DagMlHandle data_released[8] = {0};

static void data_release(void *user_data, DagMlHandle handle) {
    (void)user_data;
    if (data_release_count < 8) {
        data_released[data_release_count] = handle;
    }
    data_release_count++;
}

static DagMlStatusCode artifact_materialize(
    void *user_data,
    DagMlBytesView request_json,
    DagMlHandleRef *out_handle
) {
    (void)user_data;
    (void)request_json;
    artifact_materialize_count++;
    if (!out_handle) {
        return DAG_ML_STATUS_INVALID_ARGUMENT;
    }
    out_handle->handle = 700;
    out_handle->kind = DAG_ML_HANDLE_KIND_MODEL;
    return DAG_ML_STATUS_OK;
}

static DagMlStatusCode controller_invoke(
    void *user_data,
    DagMlBytesView task_json,
    DagMlOwnedBytes *out_result_json
) {
    (void)user_data;
    controller_invoke_count++;
    if (!task_json.ptr || !out_result_json) {
        return DAG_ML_STATUS_INVALID_ARGUMENT;
    }
    const char *json = (const char *)task_json.ptr;
    char run_id[128];
    char node_id[128];
    char controller_id[128];
    char controller_version[64];
    char params_fingerprint[128];
    char phase[32];
    char variant_id[128];
    char variant_json[160];
    char seed[64];
    if (!extract_string(json, task_json.len, "\"run_id\":\"", run_id, sizeof(run_id)) ||
        !extract_string(json, task_json.len, "\"node_id\":\"", node_id, sizeof(node_id)) ||
        !extract_string(json, task_json.len, "\"controller_id\":\"", controller_id, sizeof(controller_id)) ||
        !extract_string(json, task_json.len, "\"controller_version\":\"", controller_version, sizeof(controller_version)) ||
        !extract_string(json, task_json.len, "\"params_fingerprint\":\"", params_fingerprint, sizeof(params_fingerprint)) ||
        !extract_string(json, task_json.len, "\"phase\":\"", phase, sizeof(phase)) ||
        !extract_seed(json, task_json.len, seed, sizeof(seed))) {
        return DAG_ML_STATUS_VALIDATION_ERROR;
    }
    if (extract_string(json, task_json.len, "\"variant_id\":\"", variant_id, sizeof(variant_id))) {
        snprintf(variant_json, sizeof(variant_json), "\"%s\"", variant_id);
    } else {
        strcpy(variant_id, "base");
        strcpy(variant_json, "null");
    }

    int is_model = strstr(node_id, "model:base") != NULL;
    const char *prediction_json = "";
    if (is_model) {
        prediction_json =
            ",\"predictions\":[{\"prediction_id\":\"prediction:c.conformance\","
            "\"producer_node\":\"model:base\",\"partition\":\"final\",\"fold_id\":null,"
            "\"sample_ids\":[\"sample:c.conformance\"],\"values\":[[0.7]],"
            "\"target_names\":[\"y\"]}]";
    }

    int needed = snprintf(
        NULL,
        0,
        "{\"node_id\":\"%s\",\"outputs\":{\"out\":{\"handle\":88,\"kind\":\"data\","
        "\"owner_controller\":\"%s\"}}%s,\"shape_deltas\":[],\"artifacts\":[],"
        "\"artifact_handles\":{},\"lineage\":{\"record_id\":\"lineage:c.conformance.%s\","
        "\"run_id\":\"%s\",\"node_id\":\"%s\",\"phase\":\"%s\",\"controller_id\":\"%s\","
        "\"controller_version\":\"%s\",\"variant_id\":%s,\"fold_id\":null,"
        "\"branch_path\":[],\"input_lineage\":[],\"artifact_refs\":[],"
        "\"params_fingerprint\":\"%s\",\"data_model_shape_fingerprint\":null,"
        "\"aggregation_policy_fingerprint\":null,\"seed\":%s,\"unsafe_flags\":[],"
        "\"metrics\":{}}}",
        node_id,
        controller_id,
        prediction_json,
        is_model ? "model" : "transform",
        run_id,
        node_id,
        phase,
        controller_id,
        controller_version,
        variant_json,
        params_fingerprint,
        seed
    );
    if (needed < 0) {
        return DAG_ML_STATUS_VALIDATION_ERROR;
    }
    char *result = (char *)malloc((size_t)needed + 1);
    if (!result) {
        return DAG_ML_STATUS_PANIC;
    }
    snprintf(
        result,
        (size_t)needed + 1,
        "{\"node_id\":\"%s\",\"outputs\":{\"out\":{\"handle\":88,\"kind\":\"data\","
        "\"owner_controller\":\"%s\"}}%s,\"shape_deltas\":[],\"artifacts\":[],"
        "\"artifact_handles\":{},\"lineage\":{\"record_id\":\"lineage:c.conformance.%s\","
        "\"run_id\":\"%s\",\"node_id\":\"%s\",\"phase\":\"%s\",\"controller_id\":\"%s\","
        "\"controller_version\":\"%s\",\"variant_id\":%s,\"fold_id\":null,"
        "\"branch_path\":[],\"input_lineage\":[],\"artifact_refs\":[],"
        "\"params_fingerprint\":\"%s\",\"data_model_shape_fingerprint\":null,"
        "\"aggregation_policy_fingerprint\":null,\"seed\":%s,\"unsafe_flags\":[],"
        "\"metrics\":{}}}",
        node_id,
        controller_id,
        prediction_json,
        is_model ? "model" : "transform",
        run_id,
        node_id,
        phase,
        controller_id,
        controller_version,
        variant_json,
        params_fingerprint,
        seed
    );
    out_result_json->ptr = (uint8_t *)result;
    out_result_json->len = (size_t)needed;
    out_result_json->capacity = (size_t)needed + 1;
    return DAG_ML_STATUS_OK;
}

static void release_bytes(void *user_data, DagMlOwnedBytes bytes) {
    (void)user_data;
    free(bytes.ptr);
}

static int verify_prediction_tensor_exports(void) {
    const char *sample_predictions =
        "{\"prediction_id\":\"pred:c.sample\","
        "\"producer_node\":\"model:c\","
        "\"partition\":\"validation\","
        "\"fold_id\":\"fold:0\","
        "\"sample_ids\":[\"sample:1\",\"sample:2\"],"
        "\"values\":[[1.0,2.5],[3.0,4.5]],"
        "\"target_names\":[\"y1\",\"y2\"]}";
    DagMlF64Tensor sample_tensor = {0};
    DagMlString error = {0};
    DagMlStatusCode status = dagml_prediction_block_f64_tensor_json(
        (const uint8_t *)sample_predictions,
        strlen(sample_predictions),
        &sample_tensor,
        &error
    );
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "sample tensor export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 0;
    }
    if (!sample_tensor.ptr || sample_tensor.rows != 2 || sample_tensor.cols != 2 ||
        sample_tensor.len != 4 || sample_tensor.capacity < sample_tensor.len ||
        sample_tensor.ptr[0] != 1.0 || sample_tensor.ptr[1] != 2.5 ||
        sample_tensor.ptr[2] != 3.0 || sample_tensor.ptr[3] != 4.5) {
        fprintf(stderr, "unexpected sample tensor shape or values\n");
        dagml_f64_tensor_free(sample_tensor);
        return 0;
    }
    dagml_f64_tensor_free(sample_tensor);

    const char *aggregated_predictions =
        "{\"prediction_id\":\"pred:c.target\","
        "\"producer_node\":\"model:c\","
        "\"partition\":\"validation\","
        "\"fold_id\":\"fold:0\","
        "\"level\":\"target\","
        "\"unit_ids\":["
        "{\"level\":\"target\",\"id\":\"target:1\"},"
        "{\"level\":\"target\",\"id\":\"target:2\"}],"
        "\"values\":[[9.0],[11.0]],"
        "\"target_names\":[\"y\"]}";
    DagMlF64Tensor aggregated_tensor = {0};
    status = dagml_aggregated_prediction_block_f64_tensor_json(
        (const uint8_t *)aggregated_predictions,
        strlen(aggregated_predictions),
        &aggregated_tensor,
        &error
    );
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "aggregated tensor export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 0;
    }
    if (!aggregated_tensor.ptr || aggregated_tensor.rows != 2 ||
        aggregated_tensor.cols != 1 || aggregated_tensor.len != 2 ||
        aggregated_tensor.capacity < aggregated_tensor.len ||
        aggregated_tensor.ptr[0] != 9.0 || aggregated_tensor.ptr[1] != 11.0) {
        fprintf(stderr, "unexpected aggregated tensor shape or values\n");
        dagml_f64_tensor_free(aggregated_tensor);
        return 0;
    }
    dagml_f64_tensor_free(aggregated_tensor);
    return 1;
}

static int verify_pipeline_dsl_compile(void) {
    const char *dsl =
        "{\"id\":\"dsl:c.conformance\","
        "\"steps\":["
        "{\"kind\":\"branch\",\"branches\":["
        "{\"id\":\"b0\",\"steps\":[{\"kind\":\"model\","
        "\"id\":\"branch:b0.model:ridge\","
        "\"operator\":{\"type\":\"Ridge\"}}]},"
        "{\"id\":\"b1\",\"steps\":[{\"kind\":\"model\","
        "\"id\":\"branch:b1.model:rf\","
        "\"operator\":{\"type\":\"RandomForestRegressor\"}}]}]},"
        "{\"kind\":\"merge_model\","
        "\"id\":\"merge:stack.pred_plus_original.meta:ridge\","
        "\"operator\":{\"type\":\"RidgeMetaStacker\"}}]}";
    DagMlOwnedBytes graph = {0};
    DagMlString error = {0};
    DagMlStatusCode status = dagml_pipeline_dsl_compile_json(
        (const uint8_t *)dsl,
        strlen(dsl),
        &graph,
        &error
    );
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "pipeline DSL compile failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 0;
    }
    if (!graph.ptr ||
        !contains_bytes(graph.ptr, graph.len, "\"id\":\"dsl:c.conformance\"") ||
        !contains_bytes(graph.ptr, graph.len, "\"requires_oof\":true") ||
        !contains_bytes(graph.ptr, graph.len, "\"port_name\":\"b0_oof\"")) {
        fprintf(stderr, "unexpected compiled DSL graph: %.*s\n",
            (int)graph.len,
            graph.ptr ? (char *)graph.ptr : "");
        if (graph.ptr) {
            dagml_owned_bytes_free(graph);
        }
        return 0;
    }
    dagml_owned_bytes_free(graph);
    const char *dsl_generation =
        "{\"id\":\"dsl:c.generation\","
        "\"max_variants\":2,"
        "\"steps\":[{\"kind\":\"model\","
        "\"id\":\"model:base\","
        "\"operator\":{\"type\":\"Ridge\"},"
        "\"variants\":["
        "{\"label\":\"low\",\"params\":{\"alpha\":0.1}},"
        "{\"label\":\"high\",\"params\":{\"alpha\":1.0}}]}]}";
    DagMlOwnedBytes artifact = {0};
    status = dagml_pipeline_dsl_compile_artifact_json(
        (const uint8_t *)dsl_generation,
        strlen(dsl_generation),
        &artifact,
        &error
    );
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "pipeline DSL artifact compile failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 0;
    }
    if (!artifact.ptr ||
        !contains_bytes(artifact.ptr, artifact.len, "\"strategy\":\"cartesian\"") ||
        !contains_bytes(artifact.ptr, artifact.len, "\"generation_fingerprint\"") ||
        !contains_bytes(artifact.ptr, artifact.len, "\"node_id\":\"model:base\"")) {
        fprintf(stderr, "unexpected compiled DSL artifact: %.*s\n",
            (int)artifact.len,
            artifact.ptr ? (char *)artifact.ptr : "");
        if (artifact.ptr) {
            dagml_owned_bytes_free(artifact);
        }
        return 0;
    }
    dagml_owned_bytes_free(artifact);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 7 && argc != 8) {
        fprintf(stderr, "usage: %s GRAPH CAMPAIGN CONTROLLERS BUNDLE REQUEST ENVELOPES [EXPECTED_ERROR]\n", argv[0]);
        return 2;
    }
    if (!verify_prediction_tensor_exports()) {
        return 1;
    }
    if (!verify_pipeline_dsl_compile()) {
        return 1;
    }
    Buffer graph = read_file(argv[1]);
    Buffer campaign = read_file(argv[2]);
    Buffer controllers = read_file(argv[3]);
    Buffer bundle = read_file(argv[4]);
    Buffer request = read_file(argv[5]);
    Buffer envelopes = read_file(argv[6]);

    DagMlDataVTable data_provider = {0};
    data_provider.abi_version = DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION;
    data_provider.materialize = data_materialize;
    data_provider.make_view = data_make_view;
    data_provider.release = data_release;

    DagMlArtifactStoreVTable artifact_store = {0};
    artifact_store.abi_version = 1;
    artifact_store.materialize = artifact_materialize;

    DagMlControllerBinding bindings[2];
    memset(bindings, 0, sizeof(bindings));
    bindings[0].controller_id = bytes_view("controller:transform.mock");
    bindings[0].vtable.abi_version = 2;
    bindings[0].vtable.invoke = controller_invoke;
    bindings[0].vtable.release_bytes = release_bytes;
    bindings[1].controller_id = bytes_view("controller:model.mock");
    bindings[1].vtable.abi_version = 2;
    bindings[1].vtable.invoke = controller_invoke;
    bindings[1].vtable.release_bytes = release_bytes;

    DagMlOwnedBytes plan = {0};
    DagMlOwnedBytes out = {0};
    DagMlString error = {0};
    DagMlOwnedBytes plan_contract = {0};
    DagMlStatusCode contract_status = dagml_execution_plan_contract_json(
        &plan_contract,
        &error
    );
    if (contract_status != DAG_ML_STATUS_OK ||
        !plan_contract.ptr ||
        !contains_bytes(plan_contract.ptr, plan_contract.len, "execution_plan.v1.schema.json")) {
        fprintf(stderr, "dagml_execution_plan_contract_json failed with status %u: %.*s\n",
            contract_status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        free(graph.ptr);
        free(campaign.ptr);
        free(controllers.ptr);
        free(bundle.ptr);
        free(request.ptr);
        free(envelopes.ptr);
        if (plan_contract.ptr) {
            dagml_owned_bytes_free(plan_contract);
        }
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    dagml_owned_bytes_free(plan_contract);
    DagMlStatusCode plan_status = dagml_execution_plan_build_json(
        graph.ptr,
        graph.len,
        campaign.ptr,
        campaign.len,
        controllers.ptr,
        controllers.len,
        bytes_view("plan:cli.bundle"),
        &plan,
        &error
    );
    free(graph.ptr);
    free(campaign.ptr);
    free(controllers.ptr);
    if (plan_status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "dagml_execution_plan_build_json failed with status %u: %.*s\n",
            plan_status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        free(bundle.ptr);
        free(request.ptr);
        free(envelopes.ptr);
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    DagMlStatusCode plan_validate_status = dagml_execution_plan_validate_json(
        plan.ptr,
        plan.len,
        &error
    );
    if (plan_validate_status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "dagml_execution_plan_validate_json failed with status %u: %.*s\n",
            plan_validate_status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        free(bundle.ptr);
        free(request.ptr);
        free(envelopes.ptr);
        dagml_owned_bytes_free(plan);
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }

    DagMlStatusCode status = dagml_replay_execute_json(
        plan.ptr,
        plan.len,
        bundle.ptr,
        bundle.len,
        request.ptr,
        request.len,
        envelopes.ptr,
        envelopes.len,
        bytes_view("controller:data.provider"),
        7,
        data_provider,
        artifact_store,
        NULL,
        bindings,
        2,
        &out,
        &error
    );
    free(bundle.ptr);
    free(request.ptr);
    free(envelopes.ptr);
    dagml_owned_bytes_free(plan);
    printf("callbacks: invoke=%u data=%u artifact=%u\n",
        controller_invoke_count, data_callback_count, artifact_materialize_count);
    if (argc == 8) {
        int refused = status != DAG_ML_STATUS_OK && error.ptr &&
            contains_bytes((const uint8_t *)error.ptr, error.len, argv[7]);
        int zero_callbacks = controller_invoke_count == 0 && data_callback_count == 0 &&
            artifact_materialize_count == 0 && data_release_count == 0;
        if (!refused || !zero_callbacks) {
            fprintf(stderr, "expected refusal before callbacks; status=%u error=%.*s output=%.*s\n",
                status, (int)error.len, error.ptr ? error.ptr : "",
                (int)out.len, out.ptr ? (char *)out.ptr : "");
        }
        if (error.ptr) {
            dagml_string_free(error);
        }
        if (out.ptr) {
            dagml_owned_bytes_free(out);
        }
        return refused && zero_callbacks ? 0 : 1;
    }
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "dagml_replay_execute_json failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    if (!out.ptr || !contains_bytes(out.ptr, out.len, "\"result_count\":2") ||
        !contains_bytes(out.ptr, out.len, "\"prediction_block_count\":1")) {
        fprintf(stderr, "unexpected replay summary: %.*s\n", (int)out.len, out.ptr ? (char *)out.ptr : "");
        if (out.ptr) {
            dagml_owned_bytes_free(out);
        }
        return 1;
    }
    if (data_release_count != 2 || data_released[0] != 42 || data_released[1] != 41) {
        fprintf(stderr, "unexpected data release lifecycle: count=%u first=%llu second=%llu\n",
            data_release_count,
            (unsigned long long)data_released[0],
            (unsigned long long)data_released[1]);
        dagml_owned_bytes_free(out);
        return 1;
    }
    if (controller_invoke_count != 2 || data_callback_count == 0 || artifact_materialize_count == 0) {
        fprintf(stderr, "successful replay did not exercise all callback kinds\n");
        dagml_owned_bytes_free(out);
        return 1;
    }
    printf("replay result_count=2\n");
    dagml_owned_bytes_free(out);
    return 0;
}
"#;

const C_PREDICTION_CACHE_TENSOR_SOURCE: &str = r#"
#include "dag_ml.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Buffer {
    uint8_t *ptr;
    size_t len;
} Buffer;

static Buffer read_file(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "failed to open %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fprintf(stderr, "failed to seek %s\n", path);
        exit(2);
    }
    long size = ftell(file);
    if (size < 0) {
        fprintf(stderr, "failed to tell %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "failed to rewind %s\n", path);
        exit(2);
    }
    uint8_t *data = (uint8_t *)malloc((size_t)size);
    if (!data) {
        fprintf(stderr, "allocation failure\n");
        exit(2);
    }
    if (fread(data, 1, (size_t)size, file) != (size_t)size) {
        fprintf(stderr, "failed to read %s\n", path);
        exit(2);
    }
    fclose(file);
    Buffer buffer = { data, (size_t)size };
    return buffer;
}

static int contains_bytes(const uint8_t *haystack, size_t haystack_len, const char *needle) {
    size_t needle_len = strlen(needle);
    if (!haystack || needle_len == 0 || needle_len > haystack_len) {
        return 0;
    }
    for (size_t i = 0; i + needle_len <= haystack_len; i++) {
        if (memcmp(haystack + i, needle, needle_len) == 0) {
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s BUNDLE PAYLOAD REQUIREMENT_KEY\n", argv[0]);
        return 2;
    }
    Buffer bundle = read_file(argv[1]);
    Buffer payload = read_file(argv[2]);
    DagMlBytesView requirement_key = { (const uint8_t *)argv[3], strlen(argv[3]) };
    DagMlF64Tensor tensor = {0};
    DagMlOwnedBytes metadata = {0};
    DagMlF64ColumnarTensor columnar = {0};
    DagMlOwnedBytes columnar_metadata = {0};
    DagMlString error = {0};
    DagMlStatusCode status = dagml_prediction_cache_payload_f64_tensor_json(
        bundle.ptr,
        bundle.len,
        payload.ptr,
        payload.len,
        requirement_key,
        &tensor,
        &metadata,
        &error
    );
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "prediction-cache tensor export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        free(bundle.ptr);
        free(payload.ptr);
        return 1;
    }
    status = dagml_prediction_cache_payload_f64_columnar_tensor_json(
        bundle.ptr,
        bundle.len,
        payload.ptr,
        payload.len,
        requirement_key,
        &columnar,
        &columnar_metadata,
        &error
    );
    free(bundle.ptr);
    free(payload.ptr);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "prediction-cache columnar tensor export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        dagml_f64_tensor_free(tensor);
        if (metadata.ptr) {
            dagml_owned_bytes_free(metadata);
        }
        return 1;
    }
    if (!tensor.ptr || tensor.rows != 4 || tensor.cols != 1 || tensor.len != 4 ||
        tensor.ptr[0] != 9931.0 || tensor.ptr[1] != 9931.0 ||
        tensor.ptr[2] != 9932.0 || tensor.ptr[3] != 9932.0) {
        fprintf(stderr, "unexpected prediction-cache tensor shape or values\n");
        dagml_f64_tensor_free(tensor);
        if (metadata.ptr) {
            dagml_owned_bytes_free(metadata);
        }
        dagml_f64_columnar_tensor_free(columnar);
        if (columnar_metadata.ptr) {
            dagml_owned_bytes_free(columnar_metadata);
        }
        return 1;
    }
    if (!metadata.ptr ||
        !contains_bytes(metadata.ptr, metadata.len, "\"schema_version\":1") ||
        !contains_bytes(metadata.ptr, metadata.len, "\"prediction_level\":\"sample\"") ||
        !contains_bytes(metadata.ptr, metadata.len, "\"row_offset\":2") ||
        !contains_bytes(metadata.ptr, metadata.len, "\"sample:4\"")) {
        fprintf(stderr, "unexpected prediction-cache tensor metadata: %.*s\n",
            (int)metadata.len,
            metadata.ptr ? (char *)metadata.ptr : "");
        dagml_f64_tensor_free(tensor);
        if (metadata.ptr) {
            dagml_owned_bytes_free(metadata);
        }
        dagml_f64_columnar_tensor_free(columnar);
        if (columnar_metadata.ptr) {
            dagml_owned_bytes_free(columnar_metadata);
        }
        return 1;
    }
    if (!columnar.ptr || columnar.rows != 4 || columnar.cols != 1 || columnar.len != 4 ||
        columnar.ptr[0] != 9931.0 || columnar.ptr[1] != 9931.0 ||
        columnar.ptr[2] != 9932.0 || columnar.ptr[3] != 9932.0) {
        fprintf(stderr, "unexpected prediction-cache columnar tensor shape or values\n");
        dagml_f64_tensor_free(tensor);
        dagml_owned_bytes_free(metadata);
        dagml_f64_columnar_tensor_free(columnar);
        if (columnar_metadata.ptr) {
            dagml_owned_bytes_free(columnar_metadata);
        }
        return 1;
    }
    if (!columnar_metadata.ptr ||
        !contains_bytes(columnar_metadata.ptr, columnar_metadata.len, "\"layout\":\"column_major_f64\"") ||
        !contains_bytes(columnar_metadata.ptr, columnar_metadata.len, "\"column_offsets\":[0]") ||
        !contains_bytes(columnar_metadata.ptr, columnar_metadata.len, "\"sample:4\"")) {
        fprintf(stderr, "unexpected prediction-cache columnar metadata: %.*s\n",
            (int)columnar_metadata.len,
            columnar_metadata.ptr ? (char *)columnar_metadata.ptr : "");
        dagml_f64_tensor_free(tensor);
        dagml_owned_bytes_free(metadata);
        dagml_f64_columnar_tensor_free(columnar);
        if (columnar_metadata.ptr) {
            dagml_owned_bytes_free(columnar_metadata);
        }
        return 1;
    }
    dagml_f64_tensor_free(tensor);
    dagml_owned_bytes_free(metadata);
    dagml_f64_columnar_tensor_free(columnar);
    dagml_owned_bytes_free(columnar_metadata);
    return 0;
}
"#;

const C_DATA_OUTPUT_PROVENANCE_SOURCE: &str = r#"
#include "dag_ml.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Buffer {
    uint8_t *ptr;
    size_t len;
} Buffer;

static Buffer read_file(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "failed to open %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fprintf(stderr, "failed to seek %s\n", path);
        exit(2);
    }
    long size = ftell(file);
    if (size < 0) {
        fprintf(stderr, "failed to tell %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "failed to rewind %s\n", path);
        exit(2);
    }
    uint8_t *data = (uint8_t *)malloc((size_t)size);
    if (!data) {
        fprintf(stderr, "allocation failure\n");
        exit(2);
    }
    if (fread(data, 1, (size_t)size, file) != (size_t)size) {
        fprintf(stderr, "failed to read %s\n", path);
        exit(2);
    }
    fclose(file);
    Buffer buffer = { data, (size_t)size };
    return buffer;
}

static int contains_bytes(const uint8_t *haystack, size_t haystack_len, const char *needle) {
    size_t needle_len = strlen(needle);
    if (!haystack || needle_len == 0 || needle_len > haystack_len) {
        return 0;
    }
    for (size_t i = 0; i + needle_len <= haystack_len; i++) {
        if (memcmp(haystack + i, needle, needle_len) == 0) {
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s PROVENANCE_FIXTURE MODEL_INPUT_FIXTURE DATA_PLAN_FIXTURE\n", argv[0]);
        return 2;
    }
    if (DAG_ML_GRAPH_SPEC_SCHEMA_VERSION != 1u ||
        DAG_ML_CAMPAIGN_SPEC_SCHEMA_VERSION != 1u ||
        DAG_ML_MODEL_INPUT_SPEC_SCHEMA_VERSION != 1u ||
        DAG_ML_DATA_PLAN_SCHEMA_VERSION != 1u ||
        DAG_ML_CONTROLLER_MANIFEST_SCHEMA_VERSION != 1u ||
        DAG_ML_DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION != 1u ||
        DAG_ML_SELECTION_POLICY_SCHEMA_VERSION != 1u ||
        DAG_ML_SELECTION_DECISION_SCHEMA_VERSION != 1u ||
        strcmp(DAG_ML_DATA_OUTPUT_PROVENANCE_EXTRA_KEY, "dag_ml_output") != 0) {
        fprintf(stderr, "C schema macros are not aligned\n");
        return 1;
    }

    DagMlString error = {0};
    DagMlOwnedBytes contract = {0};
    DagMlStatusCode status = dagml_graph_spec_contract_json(&contract, &error);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "graph contract export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    if (!contract.ptr ||
        !contains_bytes(contract.ptr, contract.len, "\"schema_version\":1") ||
        !contains_bytes(contract.ptr, contract.len, "graph_spec.v1.schema.json")) {
        fprintf(stderr, "unexpected graph spec contract: %.*s\n",
            (int)contract.len,
            contract.ptr ? (char *)contract.ptr : "");
        if (contract.ptr) {
            dagml_owned_bytes_free(contract);
        }
        return 1;
    }
    dagml_owned_bytes_free(contract);

    contract.ptr = NULL;
    contract.len = 0;
    contract.capacity = 0;
    status = dagml_selection_policy_contract_json(&contract, &error);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "selection policy contract export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    if (!contract.ptr ||
        !contains_bytes(contract.ptr, contract.len, "\"schema_version\":1") ||
        !contains_bytes(contract.ptr, contract.len, "selection_policy.v1.schema.json")) {
        fprintf(stderr, "unexpected selection policy contract: %.*s\n",
            (int)contract.len,
            contract.ptr ? (char *)contract.ptr : "");
        if (contract.ptr) {
            dagml_owned_bytes_free(contract);
        }
        return 1;
    }
    dagml_owned_bytes_free(contract);

    contract.ptr = NULL;
    contract.len = 0;
    contract.capacity = 0;
    status = dagml_selection_decision_contract_json(&contract, &error);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "selection decision contract export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    if (!contract.ptr ||
        !contains_bytes(contract.ptr, contract.len, "\"schema_version\":1") ||
        !contains_bytes(contract.ptr, contract.len, "selection_decision.v1.schema.json")) {
        fprintf(stderr, "unexpected selection decision contract: %.*s\n",
            (int)contract.len,
            contract.ptr ? (char *)contract.ptr : "");
        if (contract.ptr) {
            dagml_owned_bytes_free(contract);
        }
        return 1;
    }
    dagml_owned_bytes_free(contract);

    contract.ptr = NULL;
    contract.len = 0;
    contract.capacity = 0;
    status = dagml_campaign_spec_contract_json(&contract, &error);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "campaign contract export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    if (!contract.ptr ||
        !contains_bytes(contract.ptr, contract.len, "\"schema_version\":1") ||
        !contains_bytes(contract.ptr, contract.len, "campaign_spec.v1.schema.json")) {
        fprintf(stderr, "unexpected campaign spec contract: %.*s\n",
            (int)contract.len,
            contract.ptr ? (char *)contract.ptr : "");
        if (contract.ptr) {
            dagml_owned_bytes_free(contract);
        }
        return 1;
    }
    dagml_owned_bytes_free(contract);

    contract.ptr = NULL;
    contract.len = 0;
    contract.capacity = 0;
    status = dagml_controller_manifest_contract_json(&contract, &error);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "controller manifest contract export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    if (!contract.ptr ||
        !contains_bytes(contract.ptr, contract.len, "\"schema_version\":1") ||
        !contains_bytes(contract.ptr, contract.len, "controller_manifest.v1.schema.json")) {
        fprintf(stderr, "unexpected controller manifest contract: %.*s\n",
            (int)contract.len,
            contract.ptr ? (char *)contract.ptr : "");
        if (contract.ptr) {
            dagml_owned_bytes_free(contract);
        }
        return 1;
    }
    dagml_owned_bytes_free(contract);

    contract.ptr = NULL;
    contract.len = 0;
    contract.capacity = 0;
    status = dagml_model_input_spec_contract_json(&contract, &error);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "model input contract export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    if (!contract.ptr ||
        !contains_bytes(contract.ptr, contract.len, "\"schema_version\":1") ||
        !contains_bytes(contract.ptr, contract.len, "model_input_spec.v1.schema.json")) {
        fprintf(stderr, "unexpected model input spec contract: %.*s\n",
            (int)contract.len,
            contract.ptr ? (char *)contract.ptr : "");
        if (contract.ptr) {
            dagml_owned_bytes_free(contract);
        }
        return 1;
    }
    dagml_owned_bytes_free(contract);

    contract.ptr = NULL;
    contract.len = 0;
    contract.capacity = 0;
    status = dagml_data_plan_contract_json(&contract, &error);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "data plan contract export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    if (!contract.ptr ||
        !contains_bytes(contract.ptr, contract.len, "\"schema_version\":1") ||
        !contains_bytes(contract.ptr, contract.len, "data_plan.v1.schema.json")) {
        fprintf(stderr, "unexpected data plan contract: %.*s\n",
            (int)contract.len,
            contract.ptr ? (char *)contract.ptr : "");
        if (contract.ptr) {
            dagml_owned_bytes_free(contract);
        }
        return 1;
    }
    dagml_owned_bytes_free(contract);

    contract.ptr = NULL;
    contract.len = 0;
    contract.capacity = 0;
    status = dagml_data_output_provenance_contract_json(&contract, &error);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "contract export failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    if (!contract.ptr ||
        !contains_bytes(contract.ptr, contract.len, "\"schema_version\":1") ||
        !contains_bytes(contract.ptr, contract.len, "\"extra_key\":\"dag_ml_output\"") ||
        !contains_bytes(contract.ptr, contract.len, "data_output_provenance.v1.schema.json")) {
        fprintf(stderr, "unexpected data-output provenance contract: %.*s\n",
            (int)contract.len,
            contract.ptr ? (char *)contract.ptr : "");
        if (contract.ptr) {
            dagml_owned_bytes_free(contract);
        }
        return 1;
    }
    dagml_owned_bytes_free(contract);

    Buffer provenance = read_file(argv[1]);
    status = dagml_data_output_provenance_validate_json(
        provenance.ptr,
        provenance.len,
        &error
    );
    free(provenance.ptr);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "provenance fixture validation failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }

    Buffer model_input = read_file(argv[2]);
    status = dagml_model_input_spec_validate_json(
        model_input.ptr,
        model_input.len,
        &error
    );
    free(model_input.ptr);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "model input fixture validation failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }

    Buffer data_plan = read_file(argv[3]);
    status = dagml_data_plan_validate_json(
        data_plan.ptr,
        data_plan.len,
        &error
    );
    free(data_plan.ptr);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "data plan fixture validation failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }

    const uint8_t invalid[] =
        "{\"schema_version\":2,"
        "\"producer_node\":\"branch:b1.augment:noise\","
        "\"producer_port\":\"x_out\","
        "\"producer_phase\":\"FIT_CV\"}";
    status = dagml_data_output_provenance_validate_json(
        invalid,
        sizeof(invalid) - 1,
        &error
    );
    if (status != DAG_ML_STATUS_VALIDATION_ERROR || !error.ptr) {
        fprintf(stderr, "invalid provenance did not fail as expected, status=%u\n", status);
        return 1;
    }
    if (!contains_bytes((const uint8_t *)error.ptr, error.len, "unsupported schema_version")) {
        fprintf(stderr, "unexpected invalid provenance error: %.*s\n",
            (int)error.len,
            error.ptr);
        dagml_string_free(error);
        return 1;
    }
    dagml_string_free(error);
    return 0;
}
"#;

const C_NODE_RESULT_VALIDATION_SOURCE: &str = r#"
#include "dag_ml.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Buffer {
    uint8_t *ptr;
    size_t len;
} Buffer;

static Buffer read_file(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "failed to open %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fprintf(stderr, "failed to seek %s\n", path);
        exit(2);
    }
    long size = ftell(file);
    if (size < 0) {
        fprintf(stderr, "failed to tell %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "failed to rewind %s\n", path);
        exit(2);
    }
    uint8_t *data = (uint8_t *)malloc((size_t)size);
    if (!data) {
        fprintf(stderr, "allocation failure\n");
        exit(2);
    }
    if (fread(data, 1, (size_t)size, file) != (size_t)size) {
        fprintf(stderr, "failed to read %s\n", path);
        exit(2);
    }
    fclose(file);
    Buffer buffer = { data, (size_t)size };
    return buffer;
}

static int contains_bytes(const uint8_t *haystack, size_t haystack_len, const char *needle) {
    size_t needle_len = strlen(needle);
    if (!haystack || needle_len == 0 || needle_len > haystack_len) {
        return 0;
    }
    for (size_t i = 0; i + needle_len <= haystack_len; i++) {
        if (memcmp(haystack + i, needle, needle_len) == 0) {
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s TASK VALID_RESULT INVALID_RESULT\n", argv[0]);
        return 2;
    }
    Buffer task = read_file(argv[1]);
    Buffer valid = read_file(argv[2]);
    Buffer invalid = read_file(argv[3]);
    DagMlString error = {0};
    DagMlOwnedBytes task_contract = {0};
    DagMlStatusCode status = dagml_node_task_contract_json(&task_contract, &error);
    if (status != DAG_ML_STATUS_OK ||
        !task_contract.ptr ||
        !contains_bytes(task_contract.ptr, task_contract.len, "node_task.v1.schema.json")) {
        fprintf(stderr, "dagml_node_task_contract_json failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        free(task.ptr);
        free(valid.ptr);
        free(invalid.ptr);
        if (task_contract.ptr) {
            dagml_owned_bytes_free(task_contract);
        }
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    dagml_owned_bytes_free(task_contract);

    DagMlOwnedBytes result_contract = {0};
    status = dagml_node_result_contract_json(&result_contract, &error);
    if (status != DAG_ML_STATUS_OK ||
        !result_contract.ptr ||
        !contains_bytes(result_contract.ptr, result_contract.len, "node_result.v1.schema.json")) {
        fprintf(stderr, "dagml_node_result_contract_json failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        free(task.ptr);
        free(valid.ptr);
        free(invalid.ptr);
        if (result_contract.ptr) {
            dagml_owned_bytes_free(result_contract);
        }
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    dagml_owned_bytes_free(result_contract);

    DagMlOwnedBytes adapter_description_contract = {0};
    status = dagml_process_adapter_description_contract_json(&adapter_description_contract, &error);
    if (status != DAG_ML_STATUS_OK ||
        !adapter_description_contract.ptr ||
        !contains_bytes(adapter_description_contract.ptr, adapter_description_contract.len, "process_adapter_description.v1.schema.json")) {
        fprintf(stderr, "dagml_process_adapter_description_contract_json failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        free(task.ptr);
        free(valid.ptr);
        free(invalid.ptr);
        if (adapter_description_contract.ptr) {
            dagml_owned_bytes_free(adapter_description_contract);
        }
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    dagml_owned_bytes_free(adapter_description_contract);

    DagMlOwnedBytes adapter_frame_contract = {0};
    status = dagml_process_adapter_frame_contract_json(&adapter_frame_contract, &error);
    if (status != DAG_ML_STATUS_OK ||
        !adapter_frame_contract.ptr ||
        !contains_bytes(adapter_frame_contract.ptr, adapter_frame_contract.len, "process_adapter_frame.v1.schema.json")) {
        fprintf(stderr, "dagml_process_adapter_frame_contract_json failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        free(task.ptr);
        free(valid.ptr);
        free(invalid.ptr);
        if (adapter_frame_contract.ptr) {
            dagml_owned_bytes_free(adapter_frame_contract);
        }
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    dagml_owned_bytes_free(adapter_frame_contract);

    status = dagml_node_result_validate_for_task_json(
        task.ptr,
        task.len,
        valid.ptr,
        valid.len,
        &error
    );
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "valid NodeResult failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        free(task.ptr);
        free(valid.ptr);
        free(invalid.ptr);
        return 1;
    }

    status = dagml_node_result_validate_for_task_json(
        task.ptr,
        task.len,
        invalid.ptr,
        invalid.len,
        &error
    );
    free(task.ptr);
    free(valid.ptr);
    free(invalid.ptr);
    if (status != DAG_ML_STATUS_VALIDATION_ERROR || !error.ptr) {
        fprintf(stderr, "invalid NodeResult did not fail as expected, status=%u\n", status);
        return 1;
    }
    if (!contains_bytes((const uint8_t *)error.ptr, error.len, "returned result")) {
        fprintf(stderr, "unexpected invalid NodeResult error: %.*s\n",
            (int)error.len,
            error.ptr);
        dagml_string_free(error);
        return 1;
    }
    dagml_string_free(error);
    return 0;
}
"#;

const C_DAG_ML_DATA_PROVIDER_SOURCE: &str = r#"
#include "dag_ml.h"
#include "dag_ml_data.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Buffer {
    uint8_t *ptr;
    size_t len;
} Buffer;

typedef struct ProviderBridge {
    DagMlDataVTable inner;
    DagMlHandle last_data;
    DagMlHandle last_view;
    unsigned release_count;
    DagMlHandle released[8];
} ProviderBridge;

typedef struct ControllerState {
    ProviderBridge *provider;
} ControllerState;

static Buffer read_file(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        fprintf(stderr, "failed to open %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        fprintf(stderr, "failed to seek %s\n", path);
        exit(2);
    }
    long size = ftell(file);
    if (size < 0) {
        fprintf(stderr, "failed to tell %s\n", path);
        exit(2);
    }
    if (fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "failed to rewind %s\n", path);
        exit(2);
    }
    uint8_t *data = (uint8_t *)malloc((size_t)size);
    if (!data) {
        fprintf(stderr, "allocation failure\n");
        exit(2);
    }
    if (fread(data, 1, (size_t)size, file) != (size_t)size) {
        fprintf(stderr, "failed to read %s\n", path);
        exit(2);
    }
    fclose(file);
    Buffer buffer = { data, (size_t)size };
    return buffer;
}

static DagMlBytesView ml_bytes_view(const char *text) {
    DagMlBytesView view = { (const uint8_t *)text, strlen(text) };
    return view;
}

static DagMlDataBytesView data_bytes_view(const char *text) {
    DagMlDataBytesView view = { (const uint8_t *)text, strlen(text) };
    return view;
}

static int contains_bytes(const uint8_t *haystack, size_t haystack_len, const char *needle) {
    size_t needle_len = strlen(needle);
    if (!haystack || needle_len == 0 || needle_len > haystack_len) {
        return 0;
    }
    for (size_t i = 0; i + needle_len <= haystack_len; i++) {
        if (memcmp(haystack + i, needle, needle_len) == 0) {
            return 1;
        }
    }
    return 0;
}

static int extract_string(
    const char *json,
    size_t len,
    const char *pattern,
    char *out,
    size_t out_len
) {
    const char *end = json + len;
    const char *start = strstr(json, pattern);
    if (!start) {
        return 0;
    }
    start += strlen(pattern);
    const char *cursor = start;
    while (cursor < end && *cursor != '"') {
        cursor++;
    }
    if (cursor >= end) {
        return 0;
    }
    size_t value_len = (size_t)(cursor - start);
    if (value_len + 1 > out_len) {
        return 0;
    }
    memcpy(out, start, value_len);
    out[value_len] = '\0';
    return 1;
}

static int extract_seed(const char *json, size_t len, char *out, size_t out_len) {
    const char *end = json + len;
    const char *start = NULL;
    const char *search = json;
    while (search < end) {
        const char *candidate = strstr(search, "\"seed\":");
        if (!candidate || candidate >= end) {
            break;
        }
        start = candidate;
        search = candidate + 1;
    }
    if (!start) {
        return 0;
    }
    start += strlen("\"seed\":");
    while (start < end && (*start == ' ' || *start == '\n' || *start == '\t')) {
        start++;
    }
    const char *cursor = start;
    while (cursor < end && *cursor != ',' && *cursor != '}') {
        cursor++;
    }
    size_t value_len = (size_t)(cursor - start);
    if (value_len + 1 > out_len) {
        return 0;
    }
    memcpy(out, start, value_len);
    out[value_len] = '\0';
    return 1;
}

static double f64_value(ArrowArray *array, int64_t row) {
    const double *values = (const double *)array->buffers[1];
    return values[row];
}

static DagMlStatusCode bridge_materialize(
    void *user_data,
    DagMlHandle dataset,
    DagMlBytesView request_json,
    DagMlHandle *out_handle
) {
    ProviderBridge *bridge = (ProviderBridge *)user_data;
    if (!bridge || !bridge->inner.materialize || !out_handle) {
        return DAG_ML_STATUS_INVALID_ARGUMENT;
    }
    DagMlStatusCode status = bridge->inner.materialize(
        bridge->inner.user_data,
        dataset,
        request_json,
        out_handle
    );
    if (status == DAG_ML_STATUS_OK) {
        bridge->last_data = *out_handle;
    }
    return status;
}

static DagMlStatusCode bridge_make_view(
    void *user_data,
    DagMlHandle data,
    DagMlBytesView selector_json,
    DagMlHandle *out_view
) {
    ProviderBridge *bridge = (ProviderBridge *)user_data;
    if (!bridge || !bridge->inner.make_view || !out_view) {
        return DAG_ML_STATUS_INVALID_ARGUMENT;
    }
    DagMlStatusCode status = bridge->inner.make_view(
        bridge->inner.user_data,
        data,
        selector_json,
        out_view
    );
    if (status == DAG_ML_STATUS_OK) {
        bridge->last_view = *out_view;
    }
    return status;
}

static DagMlStatusCode bridge_feature_arrow(
    void *user_data,
    DagMlHandle view,
    DagMlBytesView feature_set_name,
    ArrowArray **out_arrow_array,
    ArrowSchema **out_arrow_schema
) {
    ProviderBridge *bridge = (ProviderBridge *)user_data;
    if (!bridge || !bridge->inner.feature_arrow) {
        return DAG_ML_STATUS_INVALID_ARGUMENT;
    }
    return bridge->inner.feature_arrow(
        bridge->inner.user_data,
        view,
        feature_set_name,
        out_arrow_array,
        out_arrow_schema
    );
}

static DagMlStatusCode bridge_target_arrow(
    void *user_data,
    DagMlHandle view,
    DagMlBytesView target_name,
    ArrowArray **out_arrow_array,
    ArrowSchema **out_arrow_schema
) {
    ProviderBridge *bridge = (ProviderBridge *)user_data;
    if (!bridge || !bridge->inner.target_arrow) {
        return DAG_ML_STATUS_INVALID_ARGUMENT;
    }
    return bridge->inner.target_arrow(
        bridge->inner.user_data,
        view,
        target_name,
        out_arrow_array,
        out_arrow_schema
    );
}

static void bridge_release(void *user_data, DagMlHandle handle) {
    ProviderBridge *bridge = (ProviderBridge *)user_data;
    if (!bridge) {
        return;
    }
    if (bridge->release_count < 8) {
        bridge->released[bridge->release_count] = handle;
    }
    bridge->release_count++;
    if (bridge->inner.release) {
        bridge->inner.release(bridge->inner.user_data, handle);
    }
}

static DagMlStatusCode artifact_materialize(
    void *user_data,
    DagMlBytesView request_json,
    DagMlHandleRef *out_handle
) {
    (void)user_data;
    (void)request_json;
    if (!out_handle) {
        return DAG_ML_STATUS_INVALID_ARGUMENT;
    }
    out_handle->handle = 700;
    out_handle->kind = DAG_ML_HANDLE_KIND_MODEL;
    return DAG_ML_STATUS_OK;
}

static DagMlStatusCode verify_provider_values(ProviderBridge *provider, double *out_prediction) {
    if (!provider || provider->last_view == 0) {
        return DAG_ML_STATUS_VALIDATION_ERROR;
    }
    ArrowArray *feature_array = NULL;
    ArrowSchema *feature_schema = NULL;
    ArrowArray *target_array = NULL;
    ArrowSchema *target_schema = NULL;
    DagMlStatusCode status = bridge_feature_arrow(
        provider,
        provider->last_view,
        ml_bytes_view("x"),
        &feature_array,
        &feature_schema
    );
    if (status != DAG_ML_STATUS_OK || !feature_array || feature_array->length != 3 || feature_array->n_children != 4) {
        return DAG_ML_STATUS_VALIDATION_ERROR;
    }
    ArrowArray **feature_children = feature_array->children;
    double f0_first = f64_value(feature_children[2], 0);
    double f1_last = f64_value(feature_children[3], feature_array->length - 1);

    status = bridge_target_arrow(
        provider,
        provider->last_view,
        ml_bytes_view("y"),
        &target_array,
        &target_schema
    );
    if (status != DAG_ML_STATUS_OK || !target_array || target_array->length != 2 || target_array->n_children != 3) {
        dagmldata_arrow_array_free(feature_array);
        dagmldata_arrow_schema_free(feature_schema);
        return DAG_ML_STATUS_VALIDATION_ERROR;
    }
    ArrowArray **target_children = target_array->children;
    double y_first = f64_value(target_children[2], 0);
    dagmldata_arrow_array_free(feature_array);
    dagmldata_arrow_schema_free(feature_schema);
    dagmldata_arrow_array_free(target_array);
    dagmldata_arrow_schema_free(target_schema);

    if (f0_first != 1.0 || f1_last != 40.0 || y_first != 42.0) {
        return DAG_ML_STATUS_VALIDATION_ERROR;
    }
    *out_prediction = f0_first + f1_last + y_first;
    return DAG_ML_STATUS_OK;
}

static DagMlStatusCode controller_invoke(
    void *user_data,
    DagMlBytesView task_json,
    DagMlOwnedBytes *out_result_json
) {
    ControllerState *state = (ControllerState *)user_data;
    if (!task_json.ptr || !out_result_json || !state) {
        return DAG_ML_STATUS_INVALID_ARGUMENT;
    }
    const char *json = (const char *)task_json.ptr;
    char run_id[128];
    char node_id[128];
    char controller_id[128];
    char controller_version[64];
    char params_fingerprint[128];
    char phase[32];
    char variant_id[128];
    char variant_json[160];
    char seed[64];
    if (!extract_string(json, task_json.len, "\"run_id\":\"", run_id, sizeof(run_id)) ||
        !extract_string(json, task_json.len, "\"node_id\":\"", node_id, sizeof(node_id)) ||
        !extract_string(json, task_json.len, "\"controller_id\":\"", controller_id, sizeof(controller_id)) ||
        !extract_string(json, task_json.len, "\"controller_version\":\"", controller_version, sizeof(controller_version)) ||
        !extract_string(json, task_json.len, "\"params_fingerprint\":\"", params_fingerprint, sizeof(params_fingerprint)) ||
        !extract_string(json, task_json.len, "\"phase\":\"", phase, sizeof(phase)) ||
        !extract_seed(json, task_json.len, seed, sizeof(seed))) {
        return DAG_ML_STATUS_VALIDATION_ERROR;
    }
    if (extract_string(json, task_json.len, "\"variant_id\":\"", variant_id, sizeof(variant_id))) {
        snprintf(variant_json, sizeof(variant_json), "\"%s\"", variant_id);
    } else {
        strcpy(variant_id, "base");
        strcpy(variant_json, "null");
    }

    int is_model = strstr(node_id, "model:base") != NULL;
    double prediction_value = 0.7;
    if (is_model) {
        DagMlStatusCode provider_status = verify_provider_values(state->provider, &prediction_value);
        if (provider_status != DAG_ML_STATUS_OK) {
            return provider_status;
        }
    }

    char prediction_json[512] = {0};
    if (is_model) {
        snprintf(
            prediction_json,
            sizeof(prediction_json),
            ",\"predictions\":[{\"prediction_id\":\"prediction:dagml.data.provider\","
            "\"producer_node\":\"model:base\",\"partition\":\"final\",\"fold_id\":null,"
            "\"sample_ids\":[\"S001\"],\"values\":[[%.1f]],"
            "\"target_names\":[\"y\"]}]",
            prediction_value
        );
    }

    int needed = snprintf(
        NULL,
        0,
        "{\"node_id\":\"%s\",\"outputs\":{\"out\":{\"handle\":88,\"kind\":\"data\","
        "\"owner_controller\":\"%s\"}}%s,\"shape_deltas\":[],\"artifacts\":[],"
        "\"artifact_handles\":{},\"lineage\":{\"record_id\":\"lineage:dagml.data.%s\","
        "\"run_id\":\"%s\",\"node_id\":\"%s\",\"phase\":\"%s\",\"controller_id\":\"%s\","
        "\"controller_version\":\"%s\",\"variant_id\":%s,\"fold_id\":null,"
        "\"branch_path\":[],\"input_lineage\":[],\"artifact_refs\":[],"
        "\"params_fingerprint\":\"%s\",\"data_model_shape_fingerprint\":null,"
        "\"aggregation_policy_fingerprint\":null,\"seed\":%s,\"unsafe_flags\":[],"
        "\"metrics\":{}}}",
        node_id,
        controller_id,
        prediction_json,
        is_model ? "model" : "transform",
        run_id,
        node_id,
        phase,
        controller_id,
        controller_version,
        variant_json,
        params_fingerprint,
        seed
    );
    if (needed < 0) {
        return DAG_ML_STATUS_VALIDATION_ERROR;
    }
    char *result = (char *)malloc((size_t)needed + 1);
    if (!result) {
        return DAG_ML_STATUS_PANIC;
    }
    snprintf(
        result,
        (size_t)needed + 1,
        "{\"node_id\":\"%s\",\"outputs\":{\"out\":{\"handle\":88,\"kind\":\"data\","
        "\"owner_controller\":\"%s\"}}%s,\"shape_deltas\":[],\"artifacts\":[],"
        "\"artifact_handles\":{},\"lineage\":{\"record_id\":\"lineage:dagml.data.%s\","
        "\"run_id\":\"%s\",\"node_id\":\"%s\",\"phase\":\"%s\",\"controller_id\":\"%s\","
        "\"controller_version\":\"%s\",\"variant_id\":%s,\"fold_id\":null,"
        "\"branch_path\":[],\"input_lineage\":[],\"artifact_refs\":[],"
        "\"params_fingerprint\":\"%s\",\"data_model_shape_fingerprint\":null,"
        "\"aggregation_policy_fingerprint\":null,\"seed\":%s,\"unsafe_flags\":[],"
        "\"metrics\":{}}}",
        node_id,
        controller_id,
        prediction_json,
        is_model ? "model" : "transform",
        run_id,
        node_id,
        phase,
        controller_id,
        controller_version,
        variant_json,
        params_fingerprint,
        seed
    );
    out_result_json->ptr = (uint8_t *)result;
    out_result_json->len = (size_t)needed;
    out_result_json->capacity = (size_t)needed + 1;
    return DAG_ML_STATUS_OK;
}

static void release_bytes(void *user_data, DagMlOwnedBytes bytes) {
    (void)user_data;
    free(bytes.ptr);
}

int main(int argc, char **argv) {
    if (argc != 7) {
        fprintf(stderr, "usage: %s GRAPH CAMPAIGN CONTROLLERS BUNDLE REQUEST ENVELOPE\n", argv[0]);
        return 2;
    }
    Buffer graph = read_file(argv[1]);
    Buffer campaign = read_file(argv[2]);
    Buffer controllers = read_file(argv[3]);
    Buffer bundle = read_file(argv[4]);
    Buffer request = read_file(argv[5]);
    Buffer envelope = read_file(argv[6]);

    const uint8_t target_tables[] =
        "[{\"target_id\":\"y\",\"values\":[{\"sample_id\":\"S001\",\"value\":42.0},"
        "{\"sample_id\":\"S002\",\"value\":7.0}]}]";
    const DagMlDataBytesView feature_names[] = {
        {(const uint8_t *)"f0", sizeof("f0") - 1},
        {(const uint8_t *)"f1", sizeof("f1") - 1},
    };
    const DagMlDataBytesView observation_ids[] = {
        {(const uint8_t *)"obs.S001.aug0", sizeof("obs.S001.aug0") - 1},
        {(const uint8_t *)"obs.S001.base", sizeof("obs.S001.base") - 1},
        {(const uint8_t *)"obs.S001.rep1", sizeof("obs.S001.rep1") - 1},
        {(const uint8_t *)"obs.S002.base", sizeof("obs.S002.base") - 1},
    };
    const double feature_values[] = {3.0, 30.0, 1.0, 10.0, 2.0, 20.0, 4.0, 40.0};
    const DagMlDataFeatureMatrixF64View feature_matrices[] = {{
        {(const uint8_t *)"x", sizeof("x") - 1},
        {(const uint8_t *)"tabular_numeric", sizeof("tabular_numeric") - 1},
        feature_names,
        2,
        observation_ids,
        4,
        feature_values,
        8,
        NULL,
        0,
    }};

    DagMlDataVTable provider = {0};
    DagMlDataString data_error = {0};
    DagMlDataStatusCode provider_status = dagmldata_inmemory_provider_new_with_f64_feature_views(
        envelope.ptr,
        envelope.len,
        target_tables,
        sizeof(target_tables) - 1,
        feature_matrices,
        1,
        &provider,
        &data_error
    );
    if (provider_status != DAG_ML_DATA_STATUS_OK) {
        fprintf(stderr, "failed to create dag-ml-data provider: %.*s\n",
            (int)data_error.len,
            data_error.ptr ? data_error.ptr : "");
        if (data_error.ptr) {
            dagmldata_string_free(data_error);
        }
        return 1;
    }

    ProviderBridge bridge = {0};
    bridge.inner = provider;
    DagMlDataVTable bridged_provider = provider;
    bridged_provider.user_data = &bridge;
    bridged_provider.materialize = bridge_materialize;
    bridged_provider.make_view = bridge_make_view;
    bridged_provider.target_arrow = bridge_target_arrow;
    bridged_provider.feature_arrow = bridge_feature_arrow;
    bridged_provider.release = bridge_release;
    bridged_provider.destroy = NULL;

    DagMlArtifactStoreVTable artifact_store = {0};
    artifact_store.abi_version = 1;
    artifact_store.materialize = artifact_materialize;

    ControllerState controller_state = { &bridge };
    DagMlControllerBinding bindings[2];
    memset(bindings, 0, sizeof(bindings));
    bindings[0].controller_id = ml_bytes_view("controller:transform.mock");
    bindings[0].vtable.abi_version = 2;
    bindings[0].vtable.user_data = &controller_state;
    bindings[0].vtable.invoke = controller_invoke;
    bindings[0].vtable.release_bytes = release_bytes;
    bindings[1].controller_id = ml_bytes_view("controller:model.mock");
    bindings[1].vtable.abi_version = 2;
    bindings[1].vtable.user_data = &controller_state;
    bindings[1].vtable.invoke = controller_invoke;
    bindings[1].vtable.release_bytes = release_bytes;

    DagMlOwnedBytes plan = {0};
    DagMlOwnedBytes out = {0};
    DagMlString error = {0};
    DagMlStatusCode plan_status = dagml_execution_plan_build_json(
        graph.ptr,
        graph.len,
        campaign.ptr,
        campaign.len,
        controllers.ptr,
        controllers.len,
        ml_bytes_view("plan:dagml.data.provider.smoke"),
        &plan,
        &error
    );
    free(graph.ptr);
    free(campaign.ptr);
    free(controllers.ptr);
    if (plan_status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "dagml_execution_plan_build_json failed with status %u: %.*s\n",
            plan_status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }
    DagMlStatusCode plan_validate_status = dagml_execution_plan_validate_json(
        plan.ptr,
        plan.len,
        &error
    );
    if (plan_validate_status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "dagml_execution_plan_validate_json failed with status %u: %.*s\n",
            plan_validate_status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        dagml_owned_bytes_free(plan);
        if (error.ptr) {
            dagml_string_free(error);
        }
        return 1;
    }

    size_t replay_envelopes_len = strlen("{\"model:base.x\":}") + envelope.len;
    char *replay_envelopes = (char *)malloc(replay_envelopes_len + 1);
    if (!replay_envelopes) {
        return 1;
    }
    memcpy(replay_envelopes, "{\"model:base.x\":", strlen("{\"model:base.x\":"));
    memcpy(replay_envelopes + strlen("{\"model:base.x\":"), envelope.ptr, envelope.len);
    replay_envelopes[replay_envelopes_len - 1] = '}';
    replay_envelopes[replay_envelopes_len] = '\0';

    DagMlStatusCode status = dagml_replay_execute_json(
        plan.ptr,
        plan.len,
        bundle.ptr,
        bundle.len,
        request.ptr,
        request.len,
        (const uint8_t *)replay_envelopes,
        replay_envelopes_len,
        ml_bytes_view("controller:data.provider"),
        7,
        bridged_provider,
        artifact_store,
        NULL,
        bindings,
        2,
        &out,
        &error
    );
    free(bundle.ptr);
    free(request.ptr);
    free(replay_envelopes);
    dagml_owned_bytes_free(plan);
    if (status != DAG_ML_STATUS_OK) {
        fprintf(stderr, "dagml_replay_execute_json failed with status %u: %.*s\n",
            status,
            (int)error.len,
            error.ptr ? error.ptr : "");
        if (error.ptr) {
            dagml_string_free(error);
        }
        dagmldata_inmemory_provider_destroy(&provider);
        free(envelope.ptr);
        return 1;
    }
    if (!out.ptr || !contains_bytes(out.ptr, out.len, "\"result_count\":2") ||
        !contains_bytes(out.ptr, out.len, "\"prediction_block_count\":1")) {
        fprintf(stderr, "unexpected replay summary: %.*s\n", (int)out.len, out.ptr ? (char *)out.ptr : "");
        if (out.ptr) {
            dagml_owned_bytes_free(out);
        }
        dagmldata_inmemory_provider_destroy(&provider);
        free(envelope.ptr);
        return 1;
    }
    if (bridge.release_count != 2 || bridge.released[0] != bridge.last_view || bridge.released[1] != bridge.last_data) {
        fprintf(stderr, "unexpected bridged provider release lifecycle: count=%u view=%llu data=%llu first=%llu second=%llu\n",
            bridge.release_count,
            (unsigned long long)bridge.last_view,
            (unsigned long long)bridge.last_data,
            (unsigned long long)bridge.released[0],
            (unsigned long long)bridge.released[1]);
        dagml_owned_bytes_free(out);
        dagmldata_inmemory_provider_destroy(&provider);
        free(envelope.ptr);
        return 1;
    }
    dagml_owned_bytes_free(out);
    dagmldata_inmemory_provider_destroy(&provider);
    free(envelope.ptr);
    return 0;
}
"#;

#[test]
fn c_headers_can_be_included_with_dag_ml_data_peer() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crate lives under workspace/crates")
        .to_path_buf();
    let Some(peer) = dag_ml_data_peer_root(&workspace) else {
        eprintln!("skipping cross-header smoke; dag-ml-data checkout not found");
        return;
    };
    let peer_include = peer.join("crates/dag-ml-data-capi/include");
    assert!(
        peer_include.exists(),
        "dag-ml-data include directory not found at {}",
        peer_include.display()
    );

    let sources = [
        (
            "dag_ml_first",
            r#"
#include "dag_ml.h"
#include "dag_ml_data.h"

int main(void) {
#if DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION != 2u
#error unexpected data-provider ABI version
#endif
    DagMlDataVTable table = {0};
    DagMlDataTensorF64 tensor = {0};
    table.abi_version = DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION;
    tensor.abi_version = DAG_ML_DATA_TENSOR_F64_ABI_VERSION;
    return table.abi_version == 0 || tensor.abi_version == 0;
}
"#,
        ),
        (
            "dag_ml_data_first",
            r#"
#include "dag_ml_data.h"
#include "dag_ml.h"

int main(void) {
#if DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION != 2u
#error unexpected data-provider ABI version
#endif
    DagMlDataVTable table = {0};
    DagMlDataTensorF64 tensor = {0};
    table.abi_version = DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION;
    tensor.abi_version = DAG_ML_DATA_TENSOR_F64_ABI_VERSION;
    return table.abi_version == 0 || tensor.abi_version == 0;
}
"#,
        ),
    ];

    for (name, source) in sources {
        let path = std::env::temp_dir().join(format!(
            "dag_ml_cross_header_{name}_{}_{}.c",
            std::process::id(),
            unique_suffix()
        ));
        fs::write(&path, source).expect("write cross-header smoke source");
        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
        let output = Command::new(cc)
            .arg("-std=c11")
            .arg("-fsyntax-only")
            .arg("-I")
            .arg(manifest_dir.join("include"))
            .arg("-I")
            .arg(&peer_include)
            .arg(&path)
            .output()
            .expect("run C compiler");
        let _ = fs::remove_file(&path);
        assert!(
            output.status.success(),
            "cross-header smoke `{name}` failed\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn c_program_executes_vtable_replay_against_c_abi() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crate lives under workspace/crates")
        .to_path_buf();
    let target_debug = std::env::current_exe()
        .expect("current test exe path")
        .parent()
        .and_then(Path::parent)
        .expect("test exe lives under target/debug/deps")
        .to_path_buf();
    let dynamic_lib = find_dynamic_library(&target_debug);
    let dynamic_lib_dir = dynamic_lib
        .parent()
        .expect("dynamic library has parent directory")
        .to_path_buf();
    let temp = std::env::temp_dir().join(format!(
        "dag_ml_c_conformance_{}_{}",
        std::process::id(),
        unique_suffix()
    ));
    fs::create_dir_all(&temp).expect("create conformance temp dir");

    let c_path = temp.join("conformance.c");
    let envelopes_path = temp.join("envelopes.json");
    let exe_path = temp.join("conformance");
    fs::write(&c_path, C_CONFORMANCE_SOURCE).expect("write C conformance source");
    let envelope = fs::read_to_string(
        workspace.join("examples/fixtures/data/coordinator_data_plan_envelope_sample12.json"),
    )
    .expect("read data envelope fixture");
    fs::write(&envelopes_path, format!(r#"{{"model:base.x":{envelope}}}"#))
        .expect("write replay envelopes fixture");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let mut compile = Command::new(cc);
    compile
        .arg("-std=c11")
        .arg(&c_path)
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg(&dynamic_lib)
        .arg("-o")
        .arg(&exe_path);
    if cfg!(any(target_os = "linux", target_os = "macos")) {
        compile.arg(format!("-Wl,-rpath,{}", dynamic_lib_dir.display()));
    }
    let compile_output = compile.output().expect("run C compiler");
    assert!(
        compile_output.status.success(),
        "C conformance compile failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile_output.stdout),
        String::from_utf8_lossy(&compile_output.stderr)
    );

    let run_output = Command::new(&exe_path)
        .arg(workspace.join("examples/minimal_graph.json"))
        .arg(workspace.join("examples/campaign_oof_generation.json"))
        .arg(workspace.join("examples/controller_manifests.json"))
        .arg(workspace.join("examples/generated/execution_bundle_minimal.json"))
        .arg(workspace.join("examples/fixtures/bundle/replay_request_predict.json"))
        .arg(&envelopes_path)
        .output()
        .expect("run C conformance executable");
    assert!(
        run_output.status.success(),
        "C conformance executable failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_output.stdout),
        String::from_utf8_lossy(&run_output.stderr)
    );
}

#[test]
fn c_program_exports_prediction_cache_payload_tensor_against_c_abi() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crate lives under workspace/crates")
        .to_path_buf();
    let target_debug = std::env::current_exe()
        .expect("current test exe path")
        .parent()
        .and_then(Path::parent)
        .expect("test exe lives under target/debug/deps")
        .to_path_buf();
    let dynamic_lib = find_dynamic_library(&target_debug);
    let dynamic_lib_dir = dynamic_lib
        .parent()
        .expect("dynamic library has parent directory")
        .to_path_buf();
    let temp = std::env::temp_dir().join(format!(
        "dag_ml_cache_tensor_conformance_{}_{}",
        std::process::id(),
        unique_suffix()
    ));
    fs::create_dir_all(&temp).expect("create prediction-cache tensor conformance temp dir");

    let c_path = temp.join("prediction_cache_tensor.c");
    let exe_path = temp.join("prediction_cache_tensor");
    fs::write(&c_path, C_PREDICTION_CACHE_TENSOR_SOURCE)
        .expect("write prediction-cache tensor C conformance source");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let mut compile = Command::new(cc);
    compile
        .arg("-std=c11")
        .arg(&c_path)
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg(&dynamic_lib)
        .arg("-o")
        .arg(&exe_path);
    if cfg!(any(target_os = "linux", target_os = "macos")) {
        compile.arg(format!("-Wl,-rpath,{}", dynamic_lib_dir.display()));
    }
    let compile_output = compile.output().expect("run C compiler");
    assert!(
        compile_output.status.success(),
        "prediction-cache tensor C conformance compile failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile_output.stdout),
        String::from_utf8_lossy(&compile_output.stderr)
    );

    let run_output = Command::new(&exe_path)
        .arg(workspace.join("examples/generated/execution_bundle_branch_merge_cv_refit.json"))
        .arg(workspace.join("examples/generated/prediction_cache_branch_merge_cv_refit.json"))
        .arg("branch:b0.model:ridge.oof->merge:stack.pred_plus_original.meta:ridge.b0_oof")
        .output()
        .expect("run prediction-cache tensor C conformance executable");
    assert!(
        run_output.status.success(),
        "prediction-cache tensor C conformance executable failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_output.stdout),
        String::from_utf8_lossy(&run_output.stderr)
    );
}

#[test]
fn c_program_validates_data_output_provenance_against_c_abi() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crate lives under workspace/crates")
        .to_path_buf();
    let target_debug = std::env::current_exe()
        .expect("current test exe path")
        .parent()
        .and_then(Path::parent)
        .expect("test exe lives under target/debug/deps")
        .to_path_buf();
    let dynamic_lib = find_dynamic_library(&target_debug);
    let dynamic_lib_dir = dynamic_lib
        .parent()
        .expect("dynamic library has parent directory")
        .to_path_buf();
    let temp = std::env::temp_dir().join(format!(
        "dag_ml_data_output_provenance_conformance_{}_{}",
        std::process::id(),
        unique_suffix()
    ));
    fs::create_dir_all(&temp).expect("create data-output provenance conformance temp dir");

    let c_path = temp.join("data_output_provenance.c");
    let exe_path = temp.join("data_output_provenance");
    fs::write(&c_path, C_DATA_OUTPUT_PROVENANCE_SOURCE)
        .expect("write data-output provenance C conformance source");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let mut compile = Command::new(cc);
    compile
        .arg("-std=c11")
        .arg(&c_path)
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg(&dynamic_lib)
        .arg("-o")
        .arg(&exe_path);
    if cfg!(any(target_os = "linux", target_os = "macos")) {
        compile.arg(format!("-Wl,-rpath,{}", dynamic_lib_dir.display()));
    }
    let compile_output = compile.output().expect("run C compiler");
    assert!(
        compile_output.status.success(),
        "data-output provenance C conformance compile failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile_output.stdout),
        String::from_utf8_lossy(&compile_output.stderr)
    );

    let run_output = Command::new(&exe_path)
        .arg(workspace.join("examples/fixtures/runtime/data_output_provenance_augmented_view.json"))
        .arg(workspace.join("examples/fixtures/data/model_input_spec_tabular_regressor.json"))
        .arg(workspace.join("examples/fixtures/data/data_plan_tabular_fusion.json"))
        .output()
        .expect("run data-output provenance C conformance executable");
    assert!(
        run_output.status.success(),
        "data-output provenance C conformance executable failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_output.stdout),
        String::from_utf8_lossy(&run_output.stderr)
    );
}

fn node_task_result_fixture() -> (NodeTask, NodeResult) {
    let controller_id = ControllerId::new("controller:transform").unwrap();
    let node_id = NodeId::new("transform:scale").unwrap();
    let task = NodeTask {
        residual_targets: None,
        inner_fold_set: None,
        prediction_feature_matrix: None,
        prediction_feature_off_fold_matrix: None,
        run_id: RunId::new("run:c.conformance.node-result").unwrap(),
        node_plan: NodePlan {
            inner_cv: None,
            node_id: node_id.clone(),
            kind: NodeKind::Transform,
            controller_id: controller_id.clone(),
            controller_version: "0.1.0".to_string(),
            supported_phases: BTreeSet::from([Phase::FitCv]),
            controller_capabilities: BTreeSet::from([
                ControllerCapability::Deterministic,
                ControllerCapability::ThreadSafe,
            ]),
            training_losses: Vec::new(),
            fit_scope: ControllerFitScope::FoldTrain,
            rng_policy: RngPolicy::UsesCoreSeed,
            artifact_policy: ArtifactPolicy::Serializable,
            input_nodes: Vec::new(),
            output_nodes: Vec::new(),
            shape_plan: None,
            data_bindings: Vec::new(),
            params: BTreeMap::new(),
            params_fingerprint: "params:c-conformance".to_string(),
        },
        phase: Phase::FitCv,
        resources: None,
        variant_id: Some(VariantId::new("variant:c-conformance").unwrap()),
        variant: None,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        branch_path: Vec::new(),
        input_handles: BTreeMap::new(),
        data_views: BTreeMap::new(),
        data_view_receipts: BTreeMap::new(),
        prediction_inputs: BTreeMap::new(),
        artifact_inputs: BTreeMap::new(),
        required_loss_attestations: Vec::new(),
        fit_influence: FitInfluenceTask::default(),
        seed: Some(42),
        terminal_data_outputs: Vec::new(),
        terminal_procedures: Vec::new(),
    };
    let result = NodeResult {
        schema_version: None,
        node_id: node_id.clone(),
        outputs: BTreeMap::from([(
            "out".to_string(),
            HandleRef {
                handle: 88,
                kind: HandleKind::Data,
                owner_controller: controller_id.clone(),
            },
        )]),
        predictions: Vec::new(),
        classification_probabilities: Vec::new(),
        consumed_data_views: std::collections::BTreeMap::new(),
        observation_predictions: Vec::new(),
        aggregated_predictions: Vec::new(),
        explanations: Vec::new(),
        shape_deltas: Vec::new(),
        artifacts: Vec::new(),
        artifact_handles: BTreeMap::new(),
        fit_influence_diagnostics: Vec::new(),
        regression_targets: Vec::new(),
        procedure_results: Vec::new(),
        operator_elapsed_ns: None,
        lineage: LineageRecord {
            record_id: LineageId::new("lineage:c.conformance.node-result").unwrap(),
            run_id: task.run_id.clone(),
            node_id,
            phase: task.phase,
            controller_id,
            controller_version: task.node_plan.controller_version.clone(),
            variant_id: task.variant_id.clone(),
            fold_id: task.fold_id.clone(),
            branch_path: task.branch_path.clone(),
            input_lineage: Vec::new(),
            artifact_refs: Vec::new(),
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
    result.validate_for_task(&task).unwrap();
    (task, result)
}

#[test]
fn c_program_validates_node_result_against_task_c_abi() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let target_debug = std::env::current_exe()
        .expect("current test exe path")
        .parent()
        .and_then(Path::parent)
        .expect("test exe lives under target/debug/deps")
        .to_path_buf();
    let dynamic_lib = find_dynamic_library(&target_debug);
    let dynamic_lib_dir = dynamic_lib
        .parent()
        .expect("dynamic library has parent directory")
        .to_path_buf();
    let temp = std::env::temp_dir().join(format!(
        "dag_ml_node_result_conformance_{}_{}",
        std::process::id(),
        unique_suffix()
    ));
    fs::create_dir_all(&temp).expect("create node-result conformance temp dir");

    let c_path = temp.join("node_result_validation.c");
    let exe_path = temp.join("node_result_validation");
    let task_path = temp.join("task.json");
    let valid_result_path = temp.join("valid_result.json");
    let invalid_result_path = temp.join("invalid_result.json");
    fs::write(&c_path, C_NODE_RESULT_VALIDATION_SOURCE)
        .expect("write node-result C conformance source");
    let (task, result) = node_task_result_fixture();
    let mut invalid_result = result.clone();
    invalid_result.node_id = NodeId::new("transform:other").unwrap();
    fs::write(&task_path, serde_json::to_vec(&task).unwrap()).expect("write task JSON");
    fs::write(&valid_result_path, serde_json::to_vec(&result).unwrap())
        .expect("write valid result JSON");
    fs::write(
        &invalid_result_path,
        serde_json::to_vec(&invalid_result).unwrap(),
    )
    .expect("write invalid result JSON");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let mut compile = Command::new(cc);
    compile
        .arg("-std=c11")
        .arg(&c_path)
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg(&dynamic_lib)
        .arg("-o")
        .arg(&exe_path);
    if cfg!(any(target_os = "linux", target_os = "macos")) {
        compile.arg(format!("-Wl,-rpath,{}", dynamic_lib_dir.display()));
    }
    let compile_output = compile.output().expect("run C compiler");
    assert!(
        compile_output.status.success(),
        "node-result C conformance compile failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile_output.stdout),
        String::from_utf8_lossy(&compile_output.stderr)
    );

    let run_output = Command::new(&exe_path)
        .arg(&task_path)
        .arg(&valid_result_path)
        .arg(&invalid_result_path)
        .output()
        .expect("run node-result C conformance executable");
    assert!(
        run_output.status.success(),
        "node-result C conformance executable failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_output.stdout),
        String::from_utf8_lossy(&run_output.stderr)
    );
}

#[test]
fn c_program_executes_replay_with_dag_ml_data_f64_provider() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest_dir
        .parent()
        .and_then(Path::parent)
        .expect("crate lives under workspace/crates")
        .to_path_buf();
    let Some(peer) = dag_ml_data_peer_root(&workspace) else {
        eprintln!("skipping dag-ml-data provider conformance; sibling checkout not found");
        return;
    };
    let peer_include = peer.join("crates/dag-ml-data-capi/include");
    assert!(
        peer_include.exists(),
        "dag-ml-data include directory not found at {}",
        peer_include.display()
    );
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
    let build = Command::new(cargo)
        .arg("build")
        .arg("-p")
        .arg("dag-ml-data-capi")
        .arg("--lib")
        .current_dir(&peer)
        .output()
        .expect("run cargo build for dag-ml-data cdylib");
    assert!(
        build.status.success(),
        "dag-ml-data cargo build failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );

    let target_debug = std::env::current_exe()
        .expect("current test exe path")
        .parent()
        .and_then(Path::parent)
        .expect("test exe lives under target/debug/deps")
        .to_path_buf();
    let dag_ml_dynamic_lib = find_dynamic_library(&target_debug);
    let dag_ml_dynamic_lib_dir = dag_ml_dynamic_lib
        .parent()
        .expect("dynamic library has parent directory")
        .to_path_buf();
    let peer_target_debug = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| peer.join("target"))
        .join("debug");
    let dag_ml_data_dynamic_lib =
        find_named_dynamic_library(&peer_target_debug, "dag_ml_data_capi");
    let dag_ml_data_dynamic_lib_dir = dag_ml_data_dynamic_lib
        .parent()
        .expect("dag-ml-data dynamic library has parent directory")
        .to_path_buf();

    let temp = std::env::temp_dir().join(format!(
        "dag_ml_data_provider_c_conformance_{}_{}",
        std::process::id(),
        unique_suffix()
    ));
    fs::create_dir_all(&temp).expect("create dag-ml-data provider temp dir");
    let c_path = temp.join("dag_ml_data_provider_conformance.c");
    let bundle_path = temp.join("execution_bundle_dag_ml_data_provider.json");
    let exe_path = temp.join("dag_ml_data_provider_conformance");
    fs::write(&c_path, C_DAG_ML_DATA_PROVIDER_SOURCE)
        .expect("write dag-ml-data provider conformance source");
    write_dag_ml_data_provider_bundle(&workspace, &bundle_path);

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let mut compile = Command::new(cc);
    compile
        .arg("-std=c11")
        .arg(&c_path)
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg("-I")
        .arg(&peer_include)
        .arg(&dag_ml_dynamic_lib)
        .arg(&dag_ml_data_dynamic_lib)
        .arg("-o")
        .arg(&exe_path);
    if cfg!(any(target_os = "linux", target_os = "macos")) {
        compile
            .arg(format!("-Wl,-rpath,{}", dag_ml_dynamic_lib_dir.display()))
            .arg(format!(
                "-Wl,-rpath,{}",
                dag_ml_data_dynamic_lib_dir.display()
            ));
    }
    let compile_output = compile.output().expect("run C compiler");
    assert!(
        compile_output.status.success(),
        "dag-ml-data provider C conformance compile failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile_output.stdout),
        String::from_utf8_lossy(&compile_output.stderr)
    );

    let run_output = Command::new(&exe_path)
        .arg(workspace.join("examples/minimal_graph.json"))
        .arg(workspace.join("examples/campaign_data_contract_nir_s001.json"))
        .arg(workspace.join("examples/controller_manifests.json"))
        .arg(&bundle_path)
        .arg(workspace.join("examples/fixtures/bundle/replay_request_predict.json"))
        .arg(workspace.join("examples/fixtures/data/coordinator_data_plan_envelope_nir.json"))
        .output()
        .expect("run dag-ml-data provider C conformance executable");
    let _ = fs::remove_dir_all(&temp);
    assert!(
        run_output.status.success(),
        "dag-ml-data provider C conformance executable failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_output.stdout),
        String::from_utf8_lossy(&run_output.stderr)
    );
}

fn write_dag_ml_data_provider_bundle(workspace: &Path, path: &Path) {
    let graph: GraphSpec = serde_json::from_str(
        &fs::read_to_string(workspace.join("examples/minimal_graph.json"))
            .expect("read minimal graph fixture"),
    )
    .expect("parse minimal graph fixture");
    let campaign: CampaignSpec = serde_json::from_str(
        &fs::read_to_string(workspace.join("examples/campaign_data_contract_nir_s001.json"))
            .expect("read S001 campaign fixture"),
    )
    .expect("parse S001 campaign fixture");
    let manifests: Vec<ControllerManifest> = serde_json::from_str(
        &fs::read_to_string(workspace.join("examples/controller_manifests.json"))
            .expect("read controller manifests fixture"),
    )
    .expect("parse controller manifests fixture");
    let mut controllers = ControllerRegistry::new();
    for manifest in manifests {
        controllers
            .register(manifest)
            .expect("register controller manifest");
    }
    let plan = build_execution_plan(
        "plan:dagml.data.provider.smoke",
        graph,
        campaign,
        &controllers,
    )
    .expect("build S001 data-provider execution plan");
    let model_node = NodeId::new("model:base").expect("valid model node id");
    let model_plan = plan
        .node_plans
        .get(&model_node)
        .expect("model node exists in plan");
    let controller_id = ControllerId::new("controller:model.mock").expect("valid controller id");
    let artifact = RefitArtifactRecord {
        node_id: model_node,
        controller_id: controller_id.clone(),
        artifact: ArtifactRef {
            id: ArtifactId::new("artifact:model:base:refit").expect("valid artifact id"),
            kind: "mock_model".to_string(),
            controller_id,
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
        },
        params_fingerprint: model_plan.params_fingerprint.clone(),
        training_loss_fingerprint: None,
        data_requirement_keys: vec!["model:base.x".to_string()],
        prediction_requirement_keys: Vec::new(),
    };
    let bundle = build_execution_bundle(
        BundleId::new("bundle:cli.demo").expect("valid bundle id"),
        &plan,
        None,
        BTreeMap::new(),
        vec![artifact],
    )
    .expect("build S001 data-provider execution bundle");
    fs::write(
        path,
        serde_json::to_vec_pretty(&bundle).expect("serialize S001 data-provider bundle"),
    )
    .expect("write S001 data-provider bundle");
}

fn dag_ml_data_peer_root(workspace: &Path) -> Option<PathBuf> {
    std::env::var_os("DAG_ML_DATA_REPO")
        .map(PathBuf::from)
        .into_iter()
        .chain([
            workspace.parent()?.join("dag-ml-data"),
            workspace.join("external/dag-ml-data"),
        ])
        .find(|candidate| candidate.exists())
        .map(|candidate| candidate.canonicalize().unwrap_or(candidate))
}

fn unique_suffix() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system time after unix epoch")
        .as_nanos()
}

fn find_dynamic_library(target_debug: &Path) -> PathBuf {
    find_named_dynamic_library(target_debug, "dag_ml_capi")
}

fn find_named_dynamic_library(target_debug: &Path, crate_name: &str) -> PathBuf {
    let library_name = if cfg!(target_os = "macos") {
        format!("lib{crate_name}.dylib")
    } else if cfg!(target_os = "windows") {
        format!("{crate_name}.dll")
    } else {
        format!("lib{crate_name}.so")
    };
    for directory in [target_debug.join("deps"), target_debug.to_path_buf()] {
        let candidate = directory.join(&library_name);
        if candidate.exists() {
            return candidate;
        }
    }
    panic!(
        "could not locate dynamic C ABI library `{}` under {}",
        library_name,
        target_debug.display()
    );
}

const C_TRAINING_EXECUTE_PREFLIGHT_SOURCE: &str = r#"
#include "dag_ml.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_invoked = 0;
static int g_controller_destroyed = 0;

static DagMlBytesView bytes_view(const char *text) {
    DagMlBytesView view = { (const uint8_t *)text, strlen(text) };
    return view;
}

static DagMlStatusCode controller_invoke(void *user_data, DagMlBytesView task_json, DagMlOwnedBytes *out_json) {
    (void)user_data;
    (void)task_json;
    (void)out_json;
    g_invoked += 1;
    return 2; /* VALIDATION_ERROR: must never be reached before the preflight refusal */
}

static void controller_release_bytes(void *user_data, DagMlOwnedBytes bytes) {
    (void)user_data;
    (void)bytes;
}

static void controller_release(void *user_data, DagMlHandle handle) {
    (void)user_data;
    (void)handle;
}

static void controller_destroy(void *user_data) {
    (void)user_data;
    g_controller_destroyed += 1;
}

static DagMlStatusCode data_materialize(void *user_data, DagMlHandle dataset, DagMlBytesView request_json, DagMlHandle *out_handle) {
    (void)user_data;
    (void)dataset;
    (void)request_json;
    *out_handle = 1;
    return 0;
}

static DagMlStatusCode data_make_view(void *user_data, DagMlHandle data, DagMlBytesView selector_json, DagMlHandle *out_view) {
    (void)user_data;
    (void)data;
    (void)selector_json;
    *out_view = 2;
    return 0;
}

int main(void) {
    DagMlControllerVTable controller;
    memset(&controller, 0, sizeof(controller));
    controller.abi_version = 3u; /* owned: user_data is destroyed by the call */
    controller.user_data = NULL;
    controller.invoke = controller_invoke;
    controller.release_bytes = controller_release_bytes;
    controller.release = controller_release;
    controller.destroy = controller_destroy;

    DagMlControllerBinding binding;
    binding.controller_id = bytes_view("controller:model.mock");
    binding.vtable = controller;

    DagMlDataVTable data;
    memset(&data, 0, sizeof(data));
    data.abi_version = DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION;
    data.user_data = NULL;
    data.materialize = data_materialize;
    data.make_view = data_make_view;

    DagMlTrainingExecuteRequest request;
    memset(&request, 0, sizeof(request));
    request.request_json = bytes_view("{}"); /* not a self-signed TrainingRequest */
    request.outcome_id = bytes_view("outcome:c.native");
    request.run_id = bytes_view("run:c.native");
    request.bundle_id = bytes_view("bundle:c.native");
    request.relations_json = bytes_view("{\"records\":[]}");
    request.influence_json = bytes_view("{}");
    request.envelopes_json = bytes_view("{}");
    /* warnings_json / diagnostics_json left NULL: treated as empty defaults */
    request.dataset = 1;
    request.data_provider = data;
    request.data_owner_controller_id = bytes_view("controller:model.mock");
    request.controller_bindings = &binding;
    request.controller_binding_count = 1;

    DagMlTrainingResult *result = (DagMlTrainingResult *)0xdeadbeef; /* poisoned */
    DagMlString error;
    memset(&error, 0, sizeof(error));

    DagMlStatusCode status = dagml_training_execute(&request, &result, &error);
    if (status == 0) {
        fprintf(stderr, "expected a failure for an invalid training request\n");
        return 2;
    }
    if (result != NULL) {
        fprintf(stderr, "out_result must be NULL on failure\n");
        return 2;
    }
    if (g_invoked != 0) {
        fprintf(stderr, "controller callback fired before the preflight refusal\n");
        return 2;
    }
    if (g_controller_destroyed != 1) {
        fprintf(stderr, "owned controller destroyed %d time(s), expected exactly 1\n", g_controller_destroyed);
        return 2;
    }
    dagml_string_free(error);

    /* Freeing NULL is a no-op; the getter rejects NULL with INVALID_ARGUMENT. */
    dagml_training_result_free(NULL);
    DagMlOwnedBytes out_json;
    memset(&out_json, 0, sizeof(out_json));
    DagMlString getter_error;
    memset(&getter_error, 0, sizeof(getter_error));
    DagMlStatusCode getter_status = dagml_training_result_outcome_json(NULL, &out_json, &getter_error);
    if (getter_status != 1) {
        fprintf(stderr, "outcome getter should reject NULL with INVALID_ARGUMENT\n");
        return 2;
    }
    if (out_json.ptr != NULL) {
        fprintf(stderr, "outcome getter must not allocate on a NULL result\n");
        return 2;
    }
    dagml_string_free(getter_error);

    return 0;
}
"#;

#[test]
fn c_program_refuses_native_training_before_callbacks_against_c_abi() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let target_debug = std::env::current_exe()
        .expect("current test exe path")
        .parent()
        .and_then(Path::parent)
        .expect("test exe lives under target/debug/deps")
        .to_path_buf();
    let dynamic_lib = find_dynamic_library(&target_debug);
    let dynamic_lib_dir = dynamic_lib
        .parent()
        .expect("dynamic library has parent directory")
        .to_path_buf();
    let temp = std::env::temp_dir().join(format!(
        "dag_ml_training_execute_conformance_{}_{}",
        std::process::id(),
        unique_suffix()
    ));
    fs::create_dir_all(&temp).expect("create training-execute conformance temp dir");

    let c_path = temp.join("training_execute.c");
    let exe_path = temp.join("training_execute");
    fs::write(&c_path, C_TRAINING_EXECUTE_PREFLIGHT_SOURCE)
        .expect("write training-execute C conformance source");

    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let mut compile = Command::new(cc);
    compile
        .arg("-std=c11")
        .arg(&c_path)
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg(&dynamic_lib)
        .arg("-o")
        .arg(&exe_path);
    if cfg!(any(target_os = "linux", target_os = "macos")) {
        compile.arg(format!("-Wl,-rpath,{}", dynamic_lib_dir.display()));
    }
    let compile_output = compile.output().expect("run C compiler");
    assert!(
        compile_output.status.success(),
        "training-execute C conformance compile failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&compile_output.stdout),
        String::from_utf8_lossy(&compile_output.stderr)
    );

    let run_output = Command::new(&exe_path)
        .output()
        .expect("run training-execute C conformance executable");
    assert!(
        run_output.status.success(),
        "training-execute C conformance executable failed\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_output.stdout),
        String::from_utf8_lossy(&run_output.stderr)
    );
}

#[test]
fn c_program_checks_external_test_training_authority_before_callbacks() {
    use dag_ml_core::{
        ExternalDataPlanEnvelope, PredictCohort, PredictCohortRole, ReplayPhaseRequest,
        SampleRelationSet,
    };
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace = manifest_dir.parent().and_then(Path::parent).unwrap();
    let read = |path: &str| -> serde_json::Value {
        serde_json::from_slice(&fs::read(workspace.join(path)).unwrap()).unwrap()
    };
    let mut good: ExternalDataPlanEnvelope = serde_json::from_value(read(
        "examples/fixtures/data/coordinator_data_plan_envelope_sample12.json",
    ))
    .unwrap();
    let hash = good
        .coordinator_relations
        .as_ref()
        .unwrap()
        .fingerprint()
        .unwrap();
    good.relation_fingerprint = Some(hash.clone());
    good.schema_version = 2;
    let relations_for = |sample: &str| -> SampleRelationSet {
        serde_json::from_value(serde_json::json!({"records": [{
            "observation_id": format!("observation:{sample}"), "sample_id": sample,
            "target_id": format!("target:{sample}"), "group_id": format!("group:{sample}"),
            "source_id": "nir", "is_augmented": false, "origin_sample_id": null
        }]}))
        .unwrap()
    };
    good.predict_cohort = Some(
        PredictCohort::from_relations(
            PredictCohortRole::ExternalTest,
            relations_for("sample:c.conformance"),
            vec!["y".into()],
            "c".repeat(64),
            Some("d".repeat(64)),
        )
        .unwrap(),
    );
    good.validate().unwrap();
    let mut campaign: CampaignSpec =
        serde_json::from_value(read("examples/campaign_oof_generation.json")).unwrap();
    campaign
        .data_bindings
        .get_mut(&NodeId::new("model:base").unwrap())
        .unwrap()[0]
        .relation_fingerprint = Some(hash);
    let manifests: Vec<ControllerManifest> =
        serde_json::from_value(read("examples/controller_manifests.json")).unwrap();
    let mut registry = ControllerRegistry::new();
    for manifest in &manifests {
        registry.register(manifest.clone()).unwrap();
    }
    // The C harness rebuilds this exact plan id from the regenerated campaign.
    let plan = build_execution_plan(
        "plan:cli.bundle",
        serde_json::from_value(read("examples/minimal_graph.json")).unwrap(),
        campaign,
        &registry,
    )
    .unwrap();
    let spec = read("examples/fixtures/bundle/bundle_build_spec_minimal.json");
    let bundle = build_execution_bundle(
        serde_json::from_value(spec["bundle_id"].clone()).unwrap(),
        &plan,
        Some(plan.variants[0].variant_id.clone()),
        serde_json::from_value(spec["selections"].clone()).unwrap(),
        serde_json::from_value(spec["refit_artifacts"].clone()).unwrap(),
    )
    .unwrap();
    bundle.validate_against_plan(&plan).unwrap();
    let target_debug = std::env::current_exe()
        .unwrap()
        .parent()
        .and_then(Path::parent)
        .unwrap()
        .to_path_buf();
    let library = find_dynamic_library(&target_debug);
    let temp = std::env::temp_dir().join(format!(
        "dag_ml_c_authority_{}_{}",
        std::process::id(),
        unique_suffix()
    ));
    fs::create_dir(&temp).unwrap();
    let source_path = temp.join("authority.c");
    let executable = temp.join("authority");
    fs::write(&source_path, C_CONFORMANCE_SOURCE).unwrap();
    fs::write(
        temp.join("campaign.json"),
        serde_json::to_vec(&plan.campaign).unwrap(),
    )
    .unwrap();
    fs::write(
        temp.join("bundle.json"),
        serde_json::to_vec(&bundle).unwrap(),
    )
    .unwrap();
    let mut compiler = Command::new(std::env::var("CC").unwrap_or_else(|_| "cc".into()));
    compiler
        .arg("-std=c11")
        .arg(&source_path)
        .arg("-I")
        .arg(manifest_dir.join("include"))
        .arg(&library)
        .arg("-o")
        .arg(&executable);
    if cfg!(any(target_os = "linux", target_os = "macos")) {
        compiler.arg(format!(
            "-Wl,-rpath,{}",
            library.parent().unwrap().display()
        ));
    }
    let compiled = compiler.output().unwrap();
    assert!(
        compiled.status.success(),
        "C authority harness compile failed: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
    let authority_error = "external_test training relations do not match owner authority";
    let bundle_error = "replay envelope for `model:base.x` does not match bundle data requirement";
    for (label, expected, phase) in [
        ("positive", None, Phase::Predict),
        ("wrong-set", Some(authority_error), Phase::Predict),
        ("wrong-set", Some(authority_error), Phase::Explain),
        ("wrong-string", Some(bundle_error), Phase::Predict),
        ("v1", None, Phase::Predict),
        ("inference", None, Phase::Predict),
    ] {
        let mut envelope = good.clone();
        if label == "wrong-set" {
            envelope.coordinator_relations = Some(relations_for("sample:unrelated:authority"));
            envelope.predict_cohort = Some(
                PredictCohort::from_relations(
                    PredictCohortRole::ExternalTest,
                    relations_for("sample:1"),
                    vec!["y".into()],
                    "c".repeat(64),
                    Some("d".repeat(64)),
                )
                .unwrap(),
            );
        } else if label == "wrong-string" {
            envelope.relation_fingerprint = Some("a".repeat(64));
        } else if label == "v1" {
            envelope.schema_version = 1;
            envelope.predict_cohort = None;
        } else if label == "inference" {
            envelope.predict_cohort = Some(
                PredictCohort::from_relations(
                    PredictCohortRole::Inference,
                    relations_for("sample:c.conformance"),
                    vec!["y".into()],
                    "c".repeat(64),
                    None,
                )
                .unwrap(),
            );
            envelope.coordinator_relations = Some(relations_for("sample:unrelated:authority"));
        }
        envelope.validate().unwrap();
        let envelopes = BTreeMap::from([("model:base.x".to_string(), envelope)]);
        if label != "wrong-string" {
            bundle.validate_replay_envelopes(&envelopes).unwrap();
        }
        fs::write(
            temp.join("envelopes.json"),
            serde_json::to_vec(&envelopes).unwrap(),
        )
        .unwrap();
        let request = ReplayPhaseRequest {
            bundle_id: bundle.bundle_id.clone(),
            phase,
            data_envelope_keys: envelopes.keys().cloned().collect(),
        };
        fs::write(
            temp.join("request.json"),
            serde_json::to_vec(&request).unwrap(),
        )
        .unwrap();
        let mut command = Command::new(&executable);
        command
            .arg(workspace.join("examples/minimal_graph.json"))
            .arg(temp.join("campaign.json"))
            .arg(workspace.join("examples/controller_manifests.json"))
            .arg(temp.join("bundle.json"))
            .arg(temp.join("request.json"))
            .arg(temp.join("envelopes.json"));
        if let Some(expected) = expected {
            command.arg(expected);
        }
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "{label} {phase:?}: status={}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        if expected.is_some() {
            assert!(
                stdout.contains("callbacks: invoke=0 data=0 artifact=0"),
                "{label}: {stdout}"
            );
        } else {
            assert!(
                stdout.contains("replay result_count=2"),
                "{label}: {stdout}"
            );
        }
    }
    fs::remove_dir_all(temp).unwrap();
}
