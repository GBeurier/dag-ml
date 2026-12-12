//! C ABI contract discovery, validation, DSL compilation and execution planning.

use super::*;

pub(super) const PROCESS_ADAPTER_DESCRIPTION_SCHEMA_ID: &str =
    "https://github.com/GBeurier/dag-ml/schemas/process_adapter_description.v1.schema.json";
pub(super) const PROCESS_ADAPTER_FRAME_SCHEMA_ID: &str =
    "https://github.com/GBeurier/dag-ml/schemas/process_adapter_frame.v1.schema.json";

#[derive(Serialize)]
struct GraphSpecContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct CampaignSpecContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct ExecutionPlanContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct ModelInputSpecContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct DataPlanContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct ControllerManifestContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct DataOutputProvenanceContractInfo {
    schema_version: u32,
    extra_key: &'static str,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct NodeTaskContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct NodeResultContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct PipelineDslContractInfo {
    schema_version: u32,
    schema_id: &'static str,
    accepted_profiles: &'static [&'static str],
}

#[derive(Serialize)]
struct ProcessAdapterDescriptionContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct ProcessAdapterFrameContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct AggregationControllerTaskContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct AggregationControllerResultContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

/// Returns the public C ABI contract for canonical `GraphSpec` JSON.
///
/// # Safety
///
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`. Any
/// returned bytes must be released with `dagml_owned_bytes_free`.
/// `error_out` may be null; when non-null it follows the same ownership rules
/// as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_graph_spec_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = GraphSpecContractInfo {
            schema_version: DAG_ML_GRAPH_SPEC_SCHEMA_VERSION,
            schema_id: GRAPH_SPEC_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a canonical JSON `GraphSpec`.
///
/// # Safety
///
/// When `json_ptr` is non-null it must point to `json_len` readable bytes for
/// the duration of the call. `error_out` may be null; when non-null it must
/// point to writable memory for one `DagMlString`. Any returned string must be
/// released with `dagml_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_graph_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        match parse_external_contract_ptr(
            json_ptr,
            json_len,
            error_out,
            "graph",
            GraphSpec::from_json,
        ) {
            Ok(_) => DagMlStatusCode::OK,
            Err(status) => status,
        }
    })
}

/// Returns the public C ABI contract for canonical `CampaignSpec` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_campaign_spec_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = CampaignSpecContractInfo {
            schema_version: DAG_ML_CAMPAIGN_SPEC_SCHEMA_VERSION,
            schema_id: CAMPAIGN_SPEC_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a canonical JSON `CampaignSpec`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_campaign_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        match parse_external_contract_ptr(
            json_ptr,
            json_len,
            error_out,
            "campaign",
            CampaignSpec::from_json,
        ) {
            Ok(_) => DagMlStatusCode::OK,
            Err(status) => status,
        }
    })
}

/// Returns the public C ABI contract for canonical `ExecutionPlan` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_execution_plan_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = ExecutionPlanContractInfo {
            schema_version: DAG_ML_EXECUTION_PLAN_SCHEMA_VERSION,
            schema_id: EXECUTION_PLAN_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Returns the public C ABI contract for canonical `ModelInputSpec` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_model_input_spec_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = ModelInputSpecContractInfo {
            schema_version: DAG_ML_MODEL_INPUT_SPEC_SCHEMA_VERSION,
            schema_id: MODEL_INPUT_SPEC_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a canonical JSON `ModelInputSpec`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_model_input_spec_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        validate_json::<ModelInputSpec>(
            json_ptr,
            json_len,
            error_out,
            "model input spec",
            ModelInputSpec::validate,
        )
    })
}

/// Returns the public C ABI contract for canonical `DataPlan` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_data_plan_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = DataPlanContractInfo {
            schema_version: DAG_ML_DATA_PLAN_SCHEMA_VERSION,
            schema_id: DATA_PLAN_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a canonical JSON `DataPlan`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_data_plan_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        validate_json::<DataPlan>(
            json_ptr,
            json_len,
            error_out,
            "data plan",
            DataPlan::validate,
        )
    })
}

/// Returns the public C ABI contract for canonical `ControllerManifest` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_controller_manifest_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = ControllerManifestContractInfo {
            schema_version: DAG_ML_CONTROLLER_MANIFEST_SCHEMA_VERSION,
            schema_id: CONTROLLER_MANIFEST_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a single canonical JSON `ControllerManifest`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_controller_manifest_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        validate_json::<ControllerManifest>(
            json_ptr,
            json_len,
            error_out,
            "controller manifest",
            ControllerManifest::validate,
        )
    })
}

/// Validates a canonical JSON array of `ControllerManifest` values as a registry.
///
/// This catches per-manifest errors and duplicate controller ids before the
/// manifests are used to build an execution plan.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_controller_manifest_list_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let manifests = match parse_json_ptr::<Vec<ControllerManifest>>(
            json_ptr,
            json_len,
            error_out,
            "controller manifests",
        ) {
            Ok(manifests) => manifests,
            Err(status) => return status,
        };
        match controller_registry_from_manifests(manifests) {
            Ok(_) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Returns the public C ABI contract for propagated data-output provenance.
///
/// Host bindings should look for `extra_key` inside `DataProviderViewSpec.extra`
/// and parse that value as the schema identified by `schema_id`.
///
/// # Safety
///
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`. Any
/// returned bytes must be released with `dagml_owned_bytes_free`.
/// `error_out` follows the same ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_data_output_provenance_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = DataOutputProvenanceContractInfo {
            schema_version: DAG_ML_DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION,
            extra_key: DATA_OUTPUT_PROVENANCE_KEY,
            schema_id: DATA_OUTPUT_PROVENANCE_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a `DataOutputProvenance` JSON object.
///
/// This lets non-Rust controllers reject unsupported provenance schema versions,
/// malformed fingerprints and inconsistent shape deltas before trusting a
/// propagated data view's `extra[DAG_ML_DATA_OUTPUT_PROVENANCE_EXTRA_KEY]`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_data_output_provenance_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        validate_json::<DataOutputProvenance>(
            json_ptr,
            json_len,
            error_out,
            "data output provenance",
            DataOutputProvenance::validate,
        )
    })
}

/// Returns the public C ABI contract for controller `NodeTask` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_node_task_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = NodeTaskContractInfo {
            schema_version: DAG_ML_NODE_TASK_SCHEMA_VERSION,
            schema_id: NODE_TASK_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Returns the public C ABI contract for controller `NodeResult` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_node_result_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = NodeResultContractInfo {
            schema_version: DAG_ML_NODE_RESULT_SCHEMA_VERSION,
            schema_id: NODE_RESULT_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Returns the public process-adapter description JSON contract.
///
/// This is the `--describe` handshake used by CLI-managed process adapters.
/// Native wrappers can use it to pin the adapter protocol before wiring a
/// language-specific host process.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_process_adapter_description_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = ProcessAdapterDescriptionContractInfo {
            schema_version: DAG_ML_PROCESS_ADAPTER_DESCRIPTION_SCHEMA_VERSION,
            schema_id: PROCESS_ADAPTER_DESCRIPTION_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Returns the public persistent process-adapter frame JSON contract.
///
/// The frame contract covers coordinator `init`/`task`/`close` request frames
/// and adapter `ack`/`result`/`error` response frames. Task/result frames wrap
/// the published `NodeTask` and `NodeResult` contracts.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_process_adapter_frame_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = ProcessAdapterFrameContractInfo {
            schema_version: DAG_ML_PROCESS_ADAPTER_FRAME_SCHEMA_VERSION,
            schema_id: PROCESS_ADAPTER_FRAME_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Returns the public custom aggregation-controller task JSON contract.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_aggregation_controller_task_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = AggregationControllerTaskContractInfo {
            schema_version: DAG_ML_AGGREGATION_CONTROLLER_TASK_SCHEMA_VERSION,
            schema_id: AGGREGATION_CONTROLLER_TASK_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Returns the public custom aggregation-controller result JSON contract.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_aggregation_controller_result_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = AggregationControllerResultContractInfo {
            schema_version: DAG_ML_AGGREGATION_CONTROLLER_RESULT_SCHEMA_VERSION,
            schema_id: AGGREGATION_CONTROLLER_RESULT_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Returns the public C ABI contract for pipeline DSL input JSON.
///
/// The input parser accepts both canonical `PipelineDslSpec` JSON and the
/// serialized nirs4all-compatible list/dict profile described by the schema.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_pipeline_dsl_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = PipelineDslContractInfo {
            schema_version: DAG_ML_PIPELINE_DSL_SCHEMA_VERSION,
            schema_id: PIPELINE_DSL_SCHEMA_ID,
            accepted_profiles: &["canonical_pipeline_dsl", "nirs4all_compat_json"],
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a custom aggregation-controller task JSON payload.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_aggregation_controller_task_validate_json(
    task_ptr: *const u8,
    task_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        validate_json::<AggregationControllerTask>(
            task_ptr,
            task_len,
            error_out,
            "aggregation controller task",
            |task| task.validate(),
        )
    })
}

/// Validates a custom aggregation-controller result against the exact task sent
/// to the host aggregation controller.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_node_result_validate_for_task_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_aggregation_controller_result_validate_for_task_json(
    task_ptr: *const u8,
    task_len: usize,
    result_ptr: *const u8,
    result_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let task = match parse_json_ptr::<AggregationControllerTask>(
            task_ptr,
            task_len,
            error_out,
            "aggregation controller task",
        ) {
            Ok(task) => task,
            Err(status) => return status,
        };
        let result = match parse_json_ptr::<AggregationControllerResult>(
            result_ptr,
            result_len,
            error_out,
            "aggregation controller result",
        ) {
            Ok(result) => result,
            Err(status) => return status,
        };
        match result.validate_for_task(&task) {
            Ok(()) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Validates a controller-produced `NodeResult` against the exact `NodeTask`
/// that was sent to the host controller.
///
/// Bindings can call this helper before returning result JSON to Rust. The
/// scheduler still performs the same validation internally, so this function is
/// an early, binding-friendly conformance check rather than a trust boundary.
///
/// # Safety
///
/// `task_ptr` and `result_ptr` must point to readable JSON byte ranges for the
/// duration of the call. `error_out` follows the same ownership rules as
/// `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_node_result_validate_for_task_json(
    task_ptr: *const u8,
    task_len: usize,
    result_ptr: *const u8,
    result_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let task = match parse_json_ptr::<NodeTask>(task_ptr, task_len, error_out, "node task") {
            Ok(task) => task,
            Err(status) => return status,
        };
        let result =
            match parse_json_ptr::<NodeResult>(result_ptr, result_len, error_out, "node result") {
                Ok(result) => result,
                Err(status) => return status,
            };
        match result.validate_for_task(&task) {
            Ok(()) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Validates canonical or nirs4all-compatible pipeline DSL input JSON.
///
/// Validation parses the input through the same hybrid parser used by compile
/// entry points and then runs canonical DSL compilation validation.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_pipeline_dsl_validate_json(
    dsl_ptr: *const u8,
    dsl_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let dsl = match parse_pipeline_dsl_ptr(dsl_ptr, dsl_len, error_out) {
            Ok(dsl) => dsl,
            Err(status) => return status,
        };
        match compile_pipeline_dsl_with_generation(&dsl) {
            Ok(_) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Compiles canonical or nirs4all-compatible JSON DSL into a canonical
/// `GraphSpec` JSON.
///
/// This compiler is pure: it lowers host-declared operator references and
/// branch/merge structure into DAG-ML graph contracts without instantiating
/// operators or touching data.
///
/// # Safety
///
/// Same pointer and output ownership rules as `dagml_graph_validate_json` and
/// other JSON-output helpers.
#[no_mangle]
pub unsafe extern "C" fn dagml_pipeline_dsl_compile_json(
    dsl_ptr: *const u8,
    dsl_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let dsl = match parse_pipeline_dsl_ptr(dsl_ptr, dsl_len, error_out) {
            Ok(dsl) => dsl,
            Err(status) => return status,
        };
        match compile_pipeline_dsl(&dsl) {
            Ok(graph) => write_owned_json(out_json, error_out, &graph),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Compiles canonical or nirs4all-compatible JSON DSL into
/// `CompiledPipelineDsl` JSON.
///
/// The artifact contains the canonical graph, extracted `GenerationSpec`,
/// validated shape/data-binding fragments, a `CampaignSpec` template, and the
/// generation fingerprint copied into `graph.search_space_fingerprint` when
/// variants are present.
///
/// # Safety
///
/// Same pointer and output ownership rules as `dagml_pipeline_dsl_compile_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_pipeline_dsl_compile_artifact_json(
    dsl_ptr: *const u8,
    dsl_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let dsl = match parse_pipeline_dsl_ptr(dsl_ptr, dsl_len, error_out) {
            Ok(dsl) => dsl,
            Err(status) => return status,
        };
        match compile_pipeline_dsl_with_generation(&dsl) {
            Ok(compiled) => write_owned_json(out_json, error_out, &compiled),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Compiles canonical or nirs4all-compatible JSON DSL and controller manifests into
/// validated `ExecutionPlan` JSON.
///
/// This is the direct non-Rust binding path for the DSL artifact: splits,
/// generation, shape plans and data bindings are taken from the compiled
/// campaign template, while controller resolution and planner invariants still
/// run through Rust.
///
/// # Safety
///
/// Same pointer and output ownership rules as `dagml_execution_plan_build_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_pipeline_dsl_execution_plan_build_json(
    dsl_ptr: *const u8,
    dsl_len: usize,
    controllers_ptr: *const u8,
    controllers_len: usize,
    plan_id: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let dsl = match parse_pipeline_dsl_ptr(dsl_ptr, dsl_len, error_out) {
            Ok(dsl) => dsl,
            Err(status) => return status,
        };
        let manifests = match parse_json_ptr::<Vec<ControllerManifest>>(
            controllers_ptr,
            controllers_len,
            error_out,
            "controller manifests",
        ) {
            Ok(manifests) => manifests,
            Err(status) => return status,
        };
        let plan_id = match parse_utf8_view(plan_id, error_out, "execution plan id") {
            Ok(plan_id) => plan_id,
            Err(status) => return status,
        };
        let registry = match controller_registry_from_manifests(manifests) {
            Ok(registry) => registry,
            Err(error) => return validation_error(error_out, error),
        };
        let compiled =
            match compile_pipeline_dsl_with_generation_and_controller_registry(&dsl, &registry) {
                Ok(compiled) => compiled,
                Err(error) => return validation_error(error_out, error),
            };
        match build_execution_plan(
            plan_id,
            compiled.graph,
            compiled.campaign_template,
            &registry,
        ) {
            Ok(plan) => write_owned_json(out_json, error_out, &plan),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Returns deterministic topological levels for parallel node scheduling.
///
/// # Safety
///
/// Same pointer and output ownership rules as `dagml_graph_validate_json` and
/// other JSON-output helpers.
#[no_mangle]
pub unsafe extern "C" fn dagml_graph_parallel_levels_json(
    json_ptr: *const u8,
    json_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let graph = match parse_external_contract_ptr(
            json_ptr,
            json_len,
            error_out,
            "graph",
            GraphSpec::from_json,
        ) {
            Ok(graph) => graph,
            Err(status) => return status,
        };
        match graph.parallel_levels() {
            Ok(levels) => write_owned_json(out_json, error_out, &levels),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Builds an `ExecutionPlan` from graph, campaign and controller manifests.
///
/// # Safety
///
/// Input JSON pointers follow the same rules as `dagml_graph_validate_json`.
/// `plan_id` must point to UTF-8 bytes. `out_json` must point to writable
/// memory for one `DagMlOwnedBytes`; returned bytes must be released with
/// `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_execution_plan_build_json(
    graph_ptr: *const u8,
    graph_len: usize,
    campaign_ptr: *const u8,
    campaign_len: usize,
    controllers_ptr: *const u8,
    controllers_len: usize,
    plan_id: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dagml_execution_plan_build_json_impl(ExecutionPlanBuildJsonArgs {
            graph_ptr,
            graph_len,
            campaign_ptr,
            campaign_len,
            controllers_ptr,
            controllers_len,
            plan_id,
            out_json,
            error_out,
        })
    })) {
        Ok(status) => status,
        Err(_) => {
            clear_error(error_out);
            clear_owned_bytes(out_json);
            set_error(
                error_out,
                "panic while building execution plan through C ABI",
            );
            DagMlStatusCode::PANIC
        }
    }
}

/// Returns a deterministic phase execution schedule from an `ExecutionPlan`.
///
/// # Safety
///
/// Input JSON and output ownership follow `dagml_execution_plan_build_json`.
/// `phase` must point to UTF-8 bytes with one ABI phase name such as `FIT_CV`.
#[no_mangle]
pub unsafe extern "C" fn dagml_execution_plan_schedule_json(
    plan_ptr: *const u8,
    plan_len: usize,
    phase: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let plan = match parse_external_contract_ptr(
            plan_ptr,
            plan_len,
            error_out,
            "execution plan",
            ExecutionPlan::from_json,
        ) {
            Ok(plan) => plan,
            Err(status) => return status,
        };
        let phase = match parse_phase_view(phase, error_out, "phase") {
            Ok(phase) => phase,
            Err(status) => return status,
        };
        match plan.campaign_phase_schedule(phase) {
            Ok(schedule) => write_owned_json(out_json, error_out, &schedule),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Executes one phase from a previously built and validated `ExecutionPlan`.
///
/// The scheduler remains native: DAG-ML validates the execution plan, compares
/// its embedded controller manifests against the independently supplied trusted
/// runtime manifest list, dispatches `NodeTask` JSON through the supplied
/// controller vtables, and validates every returned `NodeResult`.
///
/// This JSON-returning helper is intended for language bindings and
/// conformance smokes that keep operator state local to the host callback. Long
/// lived native handle ownership still belongs to the opaque training/replay
/// APIs that retain their controller registries.
///
/// # Safety
///
/// Input JSON and output ownership follow `dagml_execution_plan_build_json`.
/// `run_id` and `phase` must point to UTF-8 bytes. `controller_bindings` must
/// point to `controller_binding_count` readable entries when the count is
/// non-zero. Returned bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_execution_plan_execute_phase_json(
    plan_ptr: *const u8,
    plan_len: usize,
    trusted_controllers_ptr: *const u8,
    trusted_controllers_len: usize,
    run_id: DagMlBytesView,
    root_seed: u64,
    phase: DagMlBytesView,
    controller_bindings: *const DagMlControllerBinding,
    controller_binding_count: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dagml_execution_plan_execute_phase_json_impl(ExecutionPlanExecutePhaseJsonArgs {
            plan_ptr,
            plan_len,
            trusted_controllers_ptr,
            trusted_controllers_len,
            run_id,
            root_seed,
            phase,
            controller_bindings,
            controller_binding_count,
            out_json,
            error_out,
        })
    })) {
        Ok(status) => status,
        Err(_) => {
            clear_error(error_out);
            clear_owned_bytes(out_json);
            set_error(
                error_out,
                "panic while executing execution plan phase through C ABI",
            );
            DagMlStatusCode::PANIC
        }
    }
}

/// Validates a canonical JSON `ExecutionPlan`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_execution_plan_validate_json(
    plan_ptr: *const u8,
    plan_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        match parse_external_contract_ptr(
            plan_ptr,
            plan_len,
            error_out,
            "execution plan",
            ExecutionPlan::from_json,
        ) {
            Ok(_) => DagMlStatusCode::OK,
            Err(status) => status,
        }
    })
}

struct ExecutionPlanBuildJsonArgs {
    graph_ptr: *const u8,
    graph_len: usize,
    campaign_ptr: *const u8,
    campaign_len: usize,
    controllers_ptr: *const u8,
    controllers_len: usize,
    plan_id: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
}

struct ExecutionPlanExecutePhaseJsonArgs {
    plan_ptr: *const u8,
    plan_len: usize,
    trusted_controllers_ptr: *const u8,
    trusted_controllers_len: usize,
    run_id: DagMlBytesView,
    root_seed: u64,
    phase: DagMlBytesView,
    controller_bindings: *const DagMlControllerBinding,
    controller_binding_count: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
}

unsafe fn dagml_execution_plan_build_json_impl(
    args: ExecutionPlanBuildJsonArgs,
) -> DagMlStatusCode {
    let ExecutionPlanBuildJsonArgs {
        graph_ptr,
        graph_len,
        campaign_ptr,
        campaign_len,
        controllers_ptr,
        controllers_len,
        plan_id,
        out_json,
        error_out,
    } = args;
    clear_error(error_out);
    clear_owned_bytes(out_json);
    let graph = match parse_external_contract_ptr(
        graph_ptr,
        graph_len,
        error_out,
        "graph",
        GraphSpec::from_json,
    ) {
        Ok(graph) => graph,
        Err(status) => return status,
    };
    let campaign = match parse_external_contract_ptr(
        campaign_ptr,
        campaign_len,
        error_out,
        "campaign",
        CampaignSpec::from_json,
    ) {
        Ok(campaign) => campaign,
        Err(status) => return status,
    };
    let manifests = match parse_json_ptr::<Vec<ControllerManifest>>(
        controllers_ptr,
        controllers_len,
        error_out,
        "controller manifests",
    ) {
        Ok(manifests) => manifests,
        Err(status) => return status,
    };
    let plan_id = match parse_utf8_view(plan_id, error_out, "execution plan id") {
        Ok(plan_id) => plan_id,
        Err(status) => return status,
    };
    let registry = match controller_registry_from_manifests(manifests) {
        Ok(registry) => registry,
        Err(error) => return validation_error(error_out, error),
    };
    match build_execution_plan(plan_id, graph, campaign, &registry) {
        Ok(plan) => write_owned_json(out_json, error_out, &plan),
        Err(error) => validation_error(error_out, error),
    }
}

unsafe fn dagml_execution_plan_execute_phase_json_impl(
    args: ExecutionPlanExecutePhaseJsonArgs,
) -> DagMlStatusCode {
    let ExecutionPlanExecutePhaseJsonArgs {
        plan_ptr,
        plan_len,
        trusted_controllers_ptr,
        trusted_controllers_len,
        run_id,
        root_seed,
        phase,
        controller_bindings,
        controller_binding_count,
        out_json,
        error_out,
    } = args;
    clear_error(error_out);
    clear_owned_bytes(out_json);
    let plan = match parse_external_contract_ptr(
        plan_ptr,
        plan_len,
        error_out,
        "execution plan",
        ExecutionPlan::from_json,
    ) {
        Ok(plan) => plan,
        Err(status) => return status,
    };
    let trusted_manifests = match parse_json_ptr::<Vec<ControllerManifest>>(
        trusted_controllers_ptr,
        trusted_controllers_len,
        error_out,
        "trusted controller manifests",
    ) {
        Ok(manifests) => manifests,
        Err(status) => return status,
    };
    let trusted_registry = match controller_registry_from_manifests(trusted_manifests) {
        Ok(registry) => registry,
        Err(error) => return validation_error(error_out, error),
    };
    if let Err(error) = validate_execution_plan_controller_manifests(&plan, &trusted_registry) {
        return validation_error(error_out, error);
    }
    let run = match parse_run_id_view(run_id, error_out, "run id") {
        Ok(run) => run,
        Err(status) => return status,
    };
    let phase = match parse_phase_view(phase, error_out, "phase") {
        Ok(phase) => phase,
        Err(status) => return status,
    };
    let controllers = match build_phase_controller_registry(
        controller_bindings,
        controller_binding_count,
        error_out,
    ) {
        Ok(controllers) => controllers,
        Err(status) => return status,
    };
    let mut context = RunContext::new(run, Some(root_seed));
    match SequentialScheduler.execute_campaign_phase(&plan, &controllers, &mut context, phase) {
        Ok(results) => write_owned_json(out_json, error_out, &results),
        Err(error) => validation_error(error_out, error),
    }
}

pub(super) fn controller_registry_from_manifests(
    manifests: Vec<ControllerManifest>,
) -> dag_ml_core::Result<ControllerRegistry> {
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest)?;
    }
    Ok(registry)
}

unsafe fn build_phase_controller_registry(
    controller_bindings: *const DagMlControllerBinding,
    controller_binding_count: usize,
    error_out: *mut DagMlString,
) -> Result<RuntimeControllerRegistry, DagMlStatusCode> {
    if controller_binding_count > 0 && controller_bindings.is_null() {
        set_error(error_out, "controller bindings pointer is null");
        return Err(DagMlStatusCode::INVALID_ARGUMENT);
    }
    let bindings = if controller_binding_count == 0 {
        &[][..]
    } else {
        slice::from_raw_parts(controller_bindings, controller_binding_count)
    };
    let mut registry = RuntimeControllerRegistry::new();
    for binding in bindings {
        if binding.vtable.abi_version >= DAG_ML_CONTROLLER_VTABLE_OWNED_ABI_VERSION
            || binding.vtable.release.is_some()
            || binding.vtable.destroy.is_some()
        {
            return Err(validation_error(
                error_out,
                DagMlError::RuntimeValidation(
                    "execution plan phase JSON accepts only borrowed controller vtables without release/destroy callbacks; use the opaque training/replay APIs for long-lived native handles"
                        .to_string(),
                ),
            ));
        }
        let controller_id =
            parse_controller_id_view(binding.controller_id, error_out, "controller id")?;
        let controller = CAbiRuntimeController::new(controller_id, binding.vtable)
            .map_err(|error| validation_error(error_out, error))?;
        registry
            .register(Box::new(controller))
            .map_err(|error| validation_error(error_out, error))?;
    }
    crate::register_configured_methods_controllers(&mut registry)
        .map_err(|error| validation_error(error_out, error))?;
    Ok(registry)
}

pub(super) fn validate_execution_plan_controller_manifests(
    plan: &ExecutionPlan,
    trusted_registry: &ControllerRegistry,
) -> dag_ml_core::Result<()> {
    for (controller_id, embedded_manifest) in &plan.controller_manifests {
        let trusted_manifest = trusted_registry.get(controller_id).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "execution plan controller `{controller_id}` is absent from the trusted runtime manifests"
            ))
        })?;
        if trusted_manifest != embedded_manifest {
            return Err(DagMlError::RuntimeValidation(format!(
                "execution plan controller `{controller_id}` does not match the trusted runtime manifest"
            )));
        }
    }
    Ok(())
}
