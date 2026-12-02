use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_void, CString};
use std::os::raw::c_char;
use std::slice;
use std::sync::Mutex;

use dag_ml_core::{
    build_execution_plan, build_openlineage_run_event, build_research_provenance_export,
    compile_pipeline_dsl, compile_pipeline_dsl_with_generation,
    compile_pipeline_dsl_with_generation_and_controller_registry, parse_pipeline_dsl_json,
    regression_report_to_candidate_score, score_regression_aggregated_block,
    score_regression_prediction_block, select_candidate, select_candidate_groups,
    AggregatedPredictionBlock, AggregationControllerResult, AggregationControllerTask,
    ArtifactMaterializationRequest, BundlePredictionCachePayload, BundlePredictionCachePayloadSet,
    BundleReplayExecution, CampaignSpec, CandidateScore, ControllerId, ControllerManifest,
    ControllerRegistry, DagMlError, DataMaterializationRequest, DataOutputProvenance, DataPlan,
    DataRequestPartition, DataViewRequest, ExecutionBundle, ExecutionPlan,
    ExternalDataPlanEnvelope, FileArtifactManifest, FilePredictionCacheManifest, GraphSpec,
    HandleKind, HandleRef, InMemoryArtifactStore, InMemoryDataProvider, LineageId, LineageRecord,
    ModelInputSpec, NodeResult, NodeTask, OpenLineageRunEventOptions, Phase, PipelineDslSpec,
    PortableArtifactBridgeResult, PortableArtifactBridgeTask, PortablePredictorPackage,
    PredictionBlock, PredictionCacheMaterializationRequest, PredictionLevel, PredictionPartition,
    PredictionUnitId, RegressionMetricKind, RegressionMetricReport, RegressionTargetBlock,
    ReplayPhaseRequest, RunContext, RunId, RuntimeArtifactStore, RuntimeController,
    RuntimeControllerRegistry, RuntimeDataProvider, RuntimePredictionCacheStore, SampleId,
    SelectionDecision, SelectionPolicy, SequentialScheduler,
    AGGREGATION_CONTROLLER_RESULT_SCHEMA_ID, AGGREGATION_CONTROLLER_RESULT_SCHEMA_VERSION,
    AGGREGATION_CONTROLLER_TASK_SCHEMA_ID, AGGREGATION_CONTROLLER_TASK_SCHEMA_VERSION,
    CAMPAIGN_SPEC_SCHEMA_ID, CAMPAIGN_SPEC_SCHEMA_VERSION, CONTROLLER_MANIFEST_SCHEMA_ID,
    CONTROLLER_MANIFEST_SCHEMA_VERSION, DATA_OUTPUT_PROVENANCE_KEY,
    DATA_OUTPUT_PROVENANCE_SCHEMA_ID, DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION, DATA_PLAN_SCHEMA_ID,
    DATA_PLAN_SCHEMA_VERSION, EXECUTION_PLAN_SCHEMA_ID, EXECUTION_PLAN_SCHEMA_VERSION,
    GRAPH_SPEC_SCHEMA_ID, GRAPH_SPEC_SCHEMA_VERSION, MODEL_INPUT_SPEC_SCHEMA_ID,
    MODEL_INPUT_SPEC_SCHEMA_VERSION, NODE_RESULT_SCHEMA_ID, NODE_RESULT_SCHEMA_VERSION,
    NODE_TASK_SCHEMA_ID, NODE_TASK_SCHEMA_VERSION, PIPELINE_DSL_SCHEMA_ID,
    PIPELINE_DSL_SCHEMA_VERSION, PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
    SELECTION_DECISION_SCHEMA_ID, SELECTION_DECISION_SCHEMA_VERSION, SELECTION_POLICY_SCHEMA_ID,
    SELECTION_POLICY_SCHEMA_VERSION,
};
use dag_ml_core::{
    execute_attached_training_replay, execute_training, parse_typed_json, ArtifactLoadMode,
    AttachedTrainingReplayInput, BundleId, DataBinding, EnvelopeAttestedRuntimeDataProvider,
    FittedArtifactMode, InitialFullRefitPackage, PredictCohortConstructionRequest,
    SampleRelationSet, StackingFoldSelectionRequest, StackingProducerSelectionRequest,
    TrainingExecutionInput, TrainingInfluenceManifest, TrainingOutcome, TrainingReplayRequest,
    TrainingRequest,
};
use serde::{de::DeserializeOwned, Serialize};

mod host_hpo;
mod initial_refit;
mod local_implementation;

pub use host_hpo::*;
pub use initial_refit::*;
pub use local_implementation::*;

pub type DagMlHandle = u64;
pub const DAG_ML_CONTROLLER_VTABLE_BORROWED_ABI_VERSION: u32 = 2;
pub const DAG_ML_CONTROLLER_VTABLE_OWNED_ABI_VERSION: u32 = 3;
pub const DAG_ML_ARTIFACT_STORE_VTABLE_BORROWED_ABI_VERSION: u32 = 1;
pub const DAG_ML_ARTIFACT_STORE_VTABLE_OWNED_ABI_VERSION: u32 = 2;
pub const DAG_ML_PREDICTION_CACHE_VTABLE_BORROWED_ABI_VERSION: u32 = 1;
pub const DAG_ML_PREDICTION_CACHE_VTABLE_OWNED_ABI_VERSION: u32 = 2;
pub const DAG_ML_PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_VERSION: u32 = 1;
pub const DAG_ML_PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_VERSION: u32 = 1;
pub const DAG_ML_GRAPH_SPEC_SCHEMA_VERSION: u32 = GRAPH_SPEC_SCHEMA_VERSION;
pub const DAG_ML_CAMPAIGN_SPEC_SCHEMA_VERSION: u32 = CAMPAIGN_SPEC_SCHEMA_VERSION;
pub const DAG_ML_EXECUTION_PLAN_SCHEMA_VERSION: u32 = EXECUTION_PLAN_SCHEMA_VERSION;
pub const DAG_ML_MODEL_INPUT_SPEC_SCHEMA_VERSION: u32 = MODEL_INPUT_SPEC_SCHEMA_VERSION;
pub const DAG_ML_DATA_PLAN_SCHEMA_VERSION: u32 = DATA_PLAN_SCHEMA_VERSION;
pub const DAG_ML_CONTROLLER_MANIFEST_SCHEMA_VERSION: u32 = CONTROLLER_MANIFEST_SCHEMA_VERSION;
pub const DAG_ML_DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION: u32 = DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION;
pub const DAG_ML_NODE_TASK_SCHEMA_VERSION: u32 = NODE_TASK_SCHEMA_VERSION;
pub const DAG_ML_NODE_RESULT_SCHEMA_VERSION: u32 = NODE_RESULT_SCHEMA_VERSION;
pub const DAG_ML_PIPELINE_DSL_SCHEMA_VERSION: u32 = PIPELINE_DSL_SCHEMA_VERSION;
pub const DAG_ML_PROCESS_ADAPTER_DESCRIPTION_SCHEMA_VERSION: u32 = 1;
pub const DAG_ML_PROCESS_ADAPTER_FRAME_SCHEMA_VERSION: u32 = 1;
pub const DAG_ML_SELECTION_POLICY_SCHEMA_VERSION: u32 = SELECTION_POLICY_SCHEMA_VERSION;
pub const DAG_ML_SELECTION_DECISION_SCHEMA_VERSION: u32 = SELECTION_DECISION_SCHEMA_VERSION;
pub const DAG_ML_AGGREGATION_CONTROLLER_TASK_SCHEMA_VERSION: u32 =
    AGGREGATION_CONTROLLER_TASK_SCHEMA_VERSION;
pub const DAG_ML_AGGREGATION_CONTROLLER_RESULT_SCHEMA_VERSION: u32 =
    AGGREGATION_CONTROLLER_RESULT_SCHEMA_VERSION;
pub const DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION: u32 = 2;
/// Opt-in payload upgrade: `make_view` receives the complete scheduler request.
/// The vtable layout remains identical, and ABI v2 keeps its selector-only JSON.
pub const DAG_ML_DATA_PROVIDER_VIEW_REQUEST_ABI_VERSION: u32 = 3;
pub const DAG_ML_HANDLE_KIND_DATA: u32 = 1;
pub const DAG_ML_HANDLE_KIND_DATA_VIEW: u32 = 2;
pub const DAG_ML_HANDLE_KIND_MODEL: u32 = 3;
pub const DAG_ML_HANDLE_KIND_ARTIFACT: u32 = 4;
pub const DAG_ML_HANDLE_KIND_PREDICTION: u32 = 5;
pub const DAG_ML_HANDLE_KIND_RELATION: u32 = 6;
const PROCESS_ADAPTER_DESCRIPTION_SCHEMA_ID: &str =
    "https://github.com/GBeurier/dag-ml/schemas/process_adapter_description.v1.schema.json";
const PROCESS_ADAPTER_FRAME_SCHEMA_ID: &str =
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

#[derive(Serialize)]
struct SelectionPolicyContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[derive(Serialize)]
struct SelectionDecisionContractInfo {
    schema_version: u32,
    schema_id: &'static str,
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DagMlStatusCode(pub u32);

impl DagMlStatusCode {
    pub const OK: Self = Self(0);
    pub const INVALID_ARGUMENT: Self = Self(1);
    pub const VALIDATION_ERROR: Self = Self(2);
    pub const PANIC: Self = Self(255);
}

impl Default for DagMlStatusCode {
    fn default() -> Self {
        Self::OK
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DagMlVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlString {
    pub ptr: *mut c_char,
    pub len: usize,
}

impl Default for DagMlString {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlBytesView {
    pub ptr: *const u8,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DagMlHandleRef {
    pub handle: DagMlHandle,
    pub kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlOwnedBytes {
    pub ptr: *mut u8,
    pub len: usize,
    pub capacity: usize,
}

impl Default for DagMlOwnedBytes {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            capacity: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlF64Tensor {
    pub ptr: *mut f64,
    pub len: usize,
    pub capacity: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Default for DagMlF64Tensor {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            capacity: 0,
            rows: 0,
            cols: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlF64ColumnarTensor {
    pub ptr: *mut f64,
    pub len: usize,
    pub capacity: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Default for DagMlF64ColumnarTensor {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            capacity: 0,
            rows: 0,
            cols: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlF32Tensor {
    pub ptr: *mut f32,
    pub len: usize,
    pub capacity: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Default for DagMlF32Tensor {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            capacity: 0,
            rows: 0,
            cols: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DagMlF32ColumnarTensor {
    pub ptr: *mut f32,
    pub len: usize,
    pub capacity: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Default for DagMlF32ColumnarTensor {
    fn default() -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            len: 0,
            capacity: 0,
            rows: 0,
            cols: 0,
        }
    }
}

#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<unsafe extern "C" fn(array: *mut ArrowArray)>,
    pub private_data: *mut c_void,
}

#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<unsafe extern "C" fn(schema: *mut ArrowSchema)>,
    pub private_data: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DagMlControllerVTable {
    pub abi_version: u32,
    pub user_data: *mut c_void,
    pub clone_with: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            op: DagMlHandle,
            params_json: DagMlBytesView,
            out_op: *mut DagMlHandle,
        ) -> DagMlStatusCode,
    >,
    pub describe: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            op: DagMlHandle,
            out_json: *mut DagMlOwnedBytes,
        ) -> DagMlStatusCode,
    >,
    pub fit: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            op: DagMlHandle,
            data: DagMlHandle,
            context_json: DagMlBytesView,
            out_fitted: *mut DagMlHandle,
        ) -> DagMlStatusCode,
    >,
    pub predict: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            fitted: DagMlHandle,
            data: DagMlHandle,
            out_arrow_array: *mut *mut ArrowArray,
            out_arrow_schema: *mut *mut ArrowSchema,
        ) -> DagMlStatusCode,
    >,
    pub invoke: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            task_json: DagMlBytesView,
            out_result_json: *mut DagMlOwnedBytes,
        ) -> DagMlStatusCode,
    >,
    pub release_bytes: Option<unsafe extern "C" fn(user_data: *mut c_void, bytes: DagMlOwnedBytes)>,
    pub release: Option<unsafe extern "C" fn(user_data: *mut c_void, handle: DagMlHandle)>,
    pub destroy: Option<unsafe extern "C" fn(user_data: *mut c_void)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DagMlDataVTable {
    pub abi_version: u32,
    pub user_data: *mut c_void,
    pub materialize: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            dataset: DagMlHandle,
            request_json: DagMlBytesView,
            out_handle: *mut DagMlHandle,
        ) -> DagMlStatusCode,
    >,
    pub make_view: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            data: DagMlHandle,
            selector_json: DagMlBytesView,
            out_view: *mut DagMlHandle,
        ) -> DagMlStatusCode,
    >,
    pub view_identity: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            view: DagMlHandle,
            out_arrow_array: *mut *mut ArrowArray,
            out_arrow_schema: *mut *mut ArrowSchema,
        ) -> DagMlStatusCode,
    >,
    pub target_arrow: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            view: DagMlHandle,
            target_name: DagMlBytesView,
            out_arrow_array: *mut *mut ArrowArray,
            out_arrow_schema: *mut *mut ArrowSchema,
        ) -> DagMlStatusCode,
    >,
    pub feature_arrow: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            view: DagMlHandle,
            feature_set_name: DagMlBytesView,
            out_arrow_array: *mut *mut ArrowArray,
            out_arrow_schema: *mut *mut ArrowSchema,
        ) -> DagMlStatusCode,
    >,
    pub release: Option<unsafe extern "C" fn(user_data: *mut c_void, handle: DagMlHandle)>,
    pub destroy: Option<unsafe extern "C" fn(user_data: *mut c_void)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DagMlPredictionCacheVTable {
    pub abi_version: u32,
    pub user_data: *mut c_void,
    pub load_blocks: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            requirement_key: DagMlBytesView,
            out_json: *mut DagMlOwnedBytes,
        ) -> DagMlStatusCode,
    >,
    pub materialize: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            request_json: DagMlBytesView,
            out_handle: *mut DagMlHandle,
        ) -> DagMlStatusCode,
    >,
    pub release_bytes: Option<unsafe extern "C" fn(user_data: *mut c_void, bytes: DagMlOwnedBytes)>,
    pub release: Option<unsafe extern "C" fn(user_data: *mut c_void, handle: DagMlHandle)>,
    pub destroy: Option<unsafe extern "C" fn(user_data: *mut c_void)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DagMlArtifactStoreVTable {
    pub abi_version: u32,
    pub user_data: *mut c_void,
    pub materialize: Option<
        unsafe extern "C" fn(
            user_data: *mut c_void,
            request_json: DagMlBytesView,
            out_handle: *mut DagMlHandleRef,
        ) -> DagMlStatusCode,
    >,
    pub release: Option<unsafe extern "C" fn(user_data: *mut c_void, handle: DagMlHandle)>,
    pub destroy: Option<unsafe extern "C" fn(user_data: *mut c_void)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DagMlControllerBinding {
    pub controller_id: DagMlBytesView,
    pub vtable: DagMlControllerVTable,
}

/// Recover Rust panics at every status-returning foreign boundary. Host
/// callbacks must still obey their language's own no-unwind ABI contract.
fn ffi_status_boundary(
    error_out: *mut DagMlString,
    action: impl FnOnce() -> DagMlStatusCode,
) -> DagMlStatusCode {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(action)) {
        Ok(status) => status,
        Err(_) => {
            unsafe {
                write_error_string(
                    error_out,
                    "Rust panic at the DAG-ML ABI boundary".to_string(),
                );
            }
            DagMlStatusCode::PANIC
        }
    }
}

#[no_mangle]
pub extern "C" fn dagml_version() -> DagMlVersion {
    DagMlVersion {
        major: env!("CARGO_PKG_VERSION_MAJOR")
            .parse()
            .expect("Cargo version major"),
        minor: env!("CARGO_PKG_VERSION_MINOR")
            .parse()
            .expect("Cargo version minor"),
        patch: env!("CARGO_PKG_VERSION_PATCH")
            .parse()
            .expect("Cargo version patch"),
    }
}

thread_local! {
    /// ADR-11 thread-local last-error buffer: the structured descriptor JSON and
    /// numeric error code of the most recent failing C ABI call on this thread.
    static LAST_ERROR: RefCell<Option<(String, u32)>> = const { RefCell::new(None) };
}

/// Record the descriptor JSON and numeric code of the most recent error in the
/// calling thread's last-error buffer.
fn store_last_error(payload: &str, code: u32) {
    LAST_ERROR.with(|cell| *cell.borrow_mut() = Some((payload.to_string(), code)));
}

/// Writes the structured ADR-11 descriptor JSON of the most recent failing C ABI
/// call on the calling thread into `out`.
///
/// The buffer is thread-local and persists until the next failing call on the
/// same thread. When no error has been recorded, `out` is set to an empty string
/// (`ptr` is null). Returns [`DagMlStatusCode::OK`].
///
/// # Safety
///
/// `out` may be null; when non-null it must point to writable memory for one
/// `DagMlString`. Any returned string must be released with `dagml_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_last_error_json(out: *mut DagMlString) -> DagMlStatusCode {
    crate::ffi_status_boundary(std::ptr::null_mut(), || {
        // Clone the payload out of the borrow before writing: the writer must not be
        // a path that re-borrows LAST_ERROR. `write_error_string` is the pure writer
        // (it does not touch the thread-local), so reading it here is not "the most
        // recent failing call" and must not overwrite the buffer.
        let payload = LAST_ERROR.with(|cell| cell.borrow().as_ref().map(|(p, _)| p.clone()));
        clear_error(out);
        if let Some(payload) = payload {
            write_error_string(out, payload);
        }
        DagMlStatusCode::OK
    })
}

/// Returns the stable ADR-11 numeric error code (`(category << 16) | code`) of the
/// most recent failing C ABI call on the calling thread, or `0` when no error has
/// been recorded. The buffer is thread-local and persists until the next failing
/// call on the same thread.
#[no_mangle]
pub extern "C" fn dagml_last_error_code() -> u32 {
    LAST_ERROR.with(|cell| cell.borrow().as_ref().map(|(_, code)| *code).unwrap_or(0))
}

/// Install a process-global ADR-12 `tracing` subscriber writing span/event
/// telemetry to stderr, filtered by the `RUST_LOG` environment variable
/// (defaulting to `info` when unset). When `json_output` is non-zero, events are
/// emitted as JSON-logfmt; otherwise as a compact text format. Phase/node span
/// close events are included, so the host sees per-phase and per-node timing.
///
/// This is the minimal C-host telemetry hook (ADR-12). Returns
/// [`DagMlStatusCode::OK`] on success, or [`DagMlStatusCode::VALIDATION_ERROR`]
/// if a global subscriber is already installed (the call is then a no-op). Call
/// it once near host startup, before driving a run.
#[no_mangle]
pub extern "C" fn dagml_init_tracing(json_output: u8) -> DagMlStatusCode {
    crate::ffi_status_boundary(std::ptr::null_mut(), || {
        use tracing_subscriber::fmt::format::FmtSpan;
        use tracing_subscriber::{fmt, EnvFilter};
        let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
        let builder = fmt()
            .with_env_filter(filter)
            .with_span_events(FmtSpan::CLOSE)
            .with_writer(std::io::stderr);
        let installed = if json_output != 0 {
            builder.json().try_init().is_ok()
        } else {
            builder.try_init().is_ok()
        };
        if installed {
            DagMlStatusCode::OK
        } else {
            // Refusal is still a failing call: keep the thread-local last-error
            // consistent with the returned status (errno-like contract).
            store_last_error(
                &c_abi_argument_descriptor("a tracing subscriber is already installed"),
                C_ABI_ARGUMENT_ERROR_CODE,
            );
            DagMlStatusCode::VALIDATION_ERROR
        }
    })
}

/// Releases a string allocated by DAG-ML.
///
/// # Safety
///
/// `value.ptr` must either be null or a pointer previously returned by a
/// DAG-ML C ABI function in a `DagMlString`. Passing any other pointer, or
/// freeing the same string twice, is undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagml_string_free(value: DagMlString) {
    if !value.ptr.is_null() {
        drop(CString::from_raw(value.ptr));
    }
}

/// Releases bytes allocated by DAG-ML.
///
/// # Safety
///
/// `value.ptr` must either be null or a pointer previously returned by a
/// DAG-ML C ABI function in a `DagMlOwnedBytes`. Passing any other pointer, or
/// freeing the same byte buffer twice, is undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagml_owned_bytes_free(value: DagMlOwnedBytes) {
    if !value.ptr.is_null() {
        drop(Vec::from_raw_parts(value.ptr, value.len, value.capacity));
    }
}

/// Releases an F64 tensor allocated by DAG-ML.
///
/// # Safety
///
/// `value.ptr` must either be null or a pointer previously returned by a
/// DAG-ML C ABI function in a `DagMlF64Tensor`. Passing any other pointer, or
/// freeing the same tensor twice, is undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagml_f64_tensor_free(value: DagMlF64Tensor) {
    if !value.ptr.is_null() {
        drop(Vec::from_raw_parts(value.ptr, value.len, value.capacity));
    }
}

/// Releases a column-major F64 tensor allocated by DAG-ML.
///
/// # Safety
///
/// `value.ptr` must either be null or a pointer previously returned by a
/// DAG-ML C ABI function in a `DagMlF64ColumnarTensor`. Passing any other
/// pointer, or freeing the same tensor twice, is undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagml_f64_columnar_tensor_free(value: DagMlF64ColumnarTensor) {
    if !value.ptr.is_null() {
        drop(Vec::from_raw_parts(value.ptr, value.len, value.capacity));
    }
}

/// Releases an F32 tensor allocated by DAG-ML.
///
/// # Safety
///
/// `value.ptr` must either be null or a pointer previously returned by a
/// DAG-ML C ABI function in a `DagMlF32Tensor`. Passing any other pointer, or
/// freeing the same tensor twice, is undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagml_f32_tensor_free(value: DagMlF32Tensor) {
    if !value.ptr.is_null() {
        drop(Vec::from_raw_parts(value.ptr, value.len, value.capacity));
    }
}

/// Releases a column-major F32 tensor allocated by DAG-ML.
///
/// # Safety
///
/// `value.ptr` must either be null or a pointer previously returned by a
/// DAG-ML C ABI function in a `DagMlF32ColumnarTensor`. Passing any other
/// pointer, or freeing the same tensor twice, is undefined behavior.
#[no_mangle]
pub unsafe extern "C" fn dagml_f32_columnar_tensor_free(value: DagMlF32ColumnarTensor) {
    if !value.ptr.is_null() {
        drop(Vec::from_raw_parts(value.ptr, value.len, value.capacity));
    }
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

fn controller_registry_from_manifests(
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
    Ok(registry)
}

fn validate_execution_plan_controller_manifests(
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

/// Returns the public C ABI contract for canonical `SelectionPolicy` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_selection_policy_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = SelectionPolicyContractInfo {
            schema_version: DAG_ML_SELECTION_POLICY_SCHEMA_VERSION,
            schema_id: SELECTION_POLICY_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a canonical JSON `SelectionPolicy`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_selection_policy_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        validate_json::<SelectionPolicy>(
            json_ptr,
            json_len,
            error_out,
            "selection policy",
            SelectionPolicy::validate,
        )
    })
}

/// Returns the public C ABI contract for canonical `SelectionDecision` JSON.
///
/// # Safety
///
/// Same output and error ownership rules as `dagml_graph_spec_contract_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_selection_decision_contract_json(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let contract = SelectionDecisionContractInfo {
            schema_version: DAG_ML_SELECTION_DECISION_SCHEMA_VERSION,
            schema_id: SELECTION_DECISION_SCHEMA_ID,
        };
        write_owned_json(out_json, error_out, &contract)
    })
}

/// Validates a canonical JSON `SelectionDecision`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_selection_decision_validate_json(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        validate_json::<SelectionDecision>(
            json_ptr,
            json_len,
            error_out,
            "selection decision",
            SelectionDecision::validate,
        )
    })
}

/// Selects one candidate from JSON `SelectionPolicy` and `CandidateScore[]`.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_select_candidate_json(
    policy_ptr: *const u8,
    policy_len: usize,
    candidates_ptr: *const u8,
    candidates_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let policy = match parse_json_ptr::<SelectionPolicy>(
            policy_ptr,
            policy_len,
            error_out,
            "selection policy",
        ) {
            Ok(policy) => policy,
            Err(status) => return status,
        };
        let candidates = match parse_json_ptr::<Vec<CandidateScore>>(
            candidates_ptr,
            candidates_len,
            error_out,
            "candidate scores",
        ) {
            Ok(candidates) => candidates,
            Err(status) => return status,
        };
        match select_candidate(&policy, &candidates) {
            Ok(decision) => write_owned_json(out_json, error_out, &decision),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Resolve one explicitly named output of a signed portable package.
///
/// # Safety
///
/// All input pointers must address their declared byte lengths. The caller
/// releases `out_json` with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_select_portable_output_json(
    package_ptr: *const u8,
    package_len: usize,
    binding_id: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let package = match parse_external_contract_ptr(
            package_ptr,
            package_len,
            error_out,
            "portable predictor package",
            PortablePredictorPackage::from_json,
        ) {
            Ok(package) => package,
            Err(status) => return status,
        };
        let binding_id = match parse_utf8_view(binding_id, error_out, "output binding id") {
            Ok(binding_id) => binding_id,
            Err(status) => return status,
        };
        match package.select_output(&binding_id) {
            Ok(selected) => write_owned_json(out_json, error_out, &selected),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Select stacking producers from validation score evidence in the native core.
///
/// # Safety
/// `request_ptr` addresses `request_len` bytes; release outputs with
/// `dagml_owned_bytes_free` and errors with `dagml_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_select_stacking_producers_json(
    request_ptr: *const u8,
    request_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let request: StackingProducerSelectionRequest = match parse_json_ptr(
            request_ptr,
            request_len,
            error_out,
            "stacking producer selection",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        match request.selected_producer_nodes() {
            Ok(selected) => write_owned_json(out_json, error_out, &selected),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Select one CV fold from validation evidence for a stacking test feature.
///
/// # Safety
/// `request_ptr` addresses `request_len` bytes; release outputs with
/// `dagml_owned_bytes_free` and errors with `dagml_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_select_stacking_fold_json(
    request_ptr: *const u8,
    request_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let request: StackingFoldSelectionRequest = match parse_json_ptr(
            request_ptr,
            request_len,
            error_out,
            "stacking fold selection",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        match request.selected_fold_id() {
            Ok(selected) => write_owned_json(out_json, error_out, &selected),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Objective-aware normalized CV-fold weights for stacking test predictions.
///
/// # Safety
/// `request_ptr` addresses `request_len` bytes; release outputs with
/// `dagml_owned_bytes_free` and errors with `dagml_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_stacking_fold_weights_json(
    request_ptr: *const u8,
    request_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let request: StackingFoldSelectionRequest =
            match parse_json_ptr(request_ptr, request_len, error_out, "stacking fold weights") {
                Ok(request) => request,
                Err(status) => return status,
            };
        match request.normalized_weights() {
            Ok(weights) => write_owned_json(out_json, error_out, &weights),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Validate the closed no-splitter REFIT package, including its TCV1 signature.
///
/// # Safety
/// `package_ptr` addresses `package_len` bytes; errors use `dagml_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_initial_full_refit_package_validate_json(
    package_ptr: *const u8,
    package_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        match parse_external_contract_ptr(
            package_ptr,
            package_len,
            error_out,
            "initial full-refit package",
            InitialFullRefitPackage::from_json,
        ) {
            Ok(_) => DagMlStatusCode::OK,
            Err(status) => status,
        }
    })
}

/// Attach a separately attested PREDICT cohort to the package's signed training envelope.
///
/// # Safety
/// JSON pointers address their declared byte lengths. Release returned bytes with
/// `dagml_owned_bytes_free` and errors with `dagml_string_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_initial_full_refit_predict_envelope_json(
    package_ptr: *const u8,
    package_len: usize,
    cohort_ptr: *const u8,
    cohort_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let package = match parse_external_contract_ptr(
            package_ptr,
            package_len,
            error_out,
            "initial full-refit package",
            InitialFullRefitPackage::from_json,
        ) {
            Ok(package) => package,
            Err(status) => return status,
        };
        let request: PredictCohortConstructionRequest =
            match parse_json_ptr(cohort_ptr, cohort_len, error_out, "predict cohort") {
                Ok(request) => request,
                Err(status) => return status,
            };
        match request
            .derive()
            .and_then(|cohort| package.predict_envelope(cohort))
        {
            Ok(envelope) => write_owned_json(out_json, error_out, &envelope),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Validate named source/sample coverage and return identity-only row indices.
///
/// # Safety
///
/// `request_ptr` addresses `request_len` bytes; release `out_json` with
/// `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_align_named_source_rows_json(
    request_ptr: *const u8,
    request_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let request: dag_ml_core::NamedSourceAlignmentRequest = match parse_json_ptr(
            request_ptr,
            request_len,
            error_out,
            "named source alignment",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        match dag_ml_core::align_named_source_rows(&request) {
            Ok(alignment) => write_owned_json(out_json, error_out, &alignment),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Selects candidates per group from JSON policy, candidates and group map.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_select_candidate_groups_json(
    policy_ptr: *const u8,
    policy_len: usize,
    candidates_ptr: *const u8,
    candidates_len: usize,
    groups_ptr: *const u8,
    groups_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let policy = match parse_json_ptr::<SelectionPolicy>(
            policy_ptr,
            policy_len,
            error_out,
            "selection policy",
        ) {
            Ok(policy) => policy,
            Err(status) => return status,
        };
        let candidates = match parse_json_ptr::<Vec<CandidateScore>>(
            candidates_ptr,
            candidates_len,
            error_out,
            "candidate scores",
        ) {
            Ok(candidates) => candidates,
            Err(status) => return status,
        };
        let groups = match parse_json_ptr::<BTreeMap<String, Vec<String>>>(
            groups_ptr,
            groups_len,
            error_out,
            "candidate groups",
        ) {
            Ok(groups) => groups,
            Err(status) => return status,
        };
        match select_candidate_groups(&policy, &candidates, &groups) {
            Ok(decisions) => write_owned_json(out_json, error_out, &decisions),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Scores a sample-level `PredictionBlock` against a `RegressionTargetBlock`.
///
/// `metrics_json` must be a JSON array of metric names, for example
/// `["rmse","mae","r2"]`.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_score_regression_prediction_block_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    targets_ptr: *const u8,
    targets_len: usize,
    metrics_ptr: *const u8,
    metrics_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let predictions = match parse_json_ptr::<PredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "sample prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let targets = match parse_json_ptr::<RegressionTargetBlock>(
            targets_ptr,
            targets_len,
            error_out,
            "regression target block",
        ) {
            Ok(targets) => targets,
            Err(status) => return status,
        };
        let metrics = match parse_json_ptr::<Vec<RegressionMetricKind>>(
            metrics_ptr,
            metrics_len,
            error_out,
            "regression metric list",
        ) {
            Ok(metrics) => metrics,
            Err(status) => return status,
        };
        match score_regression_prediction_block(&predictions, &targets, &metrics) {
            Ok(report) => write_owned_json(out_json, error_out, &report),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Scores an `AggregatedPredictionBlock` against a `RegressionTargetBlock`.
///
/// `metrics_json` must be a JSON array of metric names, for example
/// `["rmse","mae","r2"]`.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_score_regression_aggregated_block_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    targets_ptr: *const u8,
    targets_len: usize,
    metrics_ptr: *const u8,
    metrics_len: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let predictions = match parse_json_ptr::<AggregatedPredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "aggregated prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let targets = match parse_json_ptr::<RegressionTargetBlock>(
            targets_ptr,
            targets_len,
            error_out,
            "regression target block",
        ) {
            Ok(targets) => targets,
            Err(status) => return status,
        };
        let metrics = match parse_json_ptr::<Vec<RegressionMetricKind>>(
            metrics_ptr,
            metrics_len,
            error_out,
            "regression metric list",
        ) {
            Ok(metrics) => metrics,
            Err(status) => return status,
        };
        match score_regression_aggregated_block(&predictions, &targets, &metrics) {
            Ok(report) => write_owned_json(out_json, error_out, &report),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Converts a sample-level prediction block JSON into an owned row-major F64 tensor.
///
/// The tensor has `rows == sample_ids.len()`, `cols == prediction width`, and
/// `len == rows * cols`. The returned data must be released with
/// `dagml_f64_tensor_free`.
///
/// # Safety
///
/// `predictions_ptr` must point to `predictions_len` readable bytes.
/// `out_tensor` must point to writable memory for one `DagMlF64Tensor`.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_block_f64_tensor_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    out_tensor: *mut DagMlF64Tensor,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f64_tensor(out_tensor);
        let predictions = match parse_json_ptr::<PredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "sample prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let width = match predictions.validate_shape() {
            Ok(width) => width,
            Err(error) => return validation_error(error_out, error),
        };
        let values = match flatten_f64_rows(
            "sample prediction block",
            predictions.producer_node.as_str(),
            &predictions.values,
            width,
        ) {
            Ok(values) => values,
            Err(error) => return validation_error(error_out, error),
        };
        write_f64_tensor(
            out_tensor,
            error_out,
            values,
            predictions.sample_ids.len(),
            width,
        )
    })
}

/// Converts an aggregated target/group prediction block JSON into an owned
/// row-major F64 tensor.
///
/// The tensor has `rows == unit_ids.len()`, `cols == prediction width`, and
/// `len == rows * cols`. The returned data must be released with
/// `dagml_f64_tensor_free`.
///
/// # Safety
///
/// `predictions_ptr` must point to `predictions_len` readable bytes.
/// `out_tensor` must point to writable memory for one `DagMlF64Tensor`.
#[no_mangle]
pub unsafe extern "C" fn dagml_aggregated_prediction_block_f64_tensor_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    out_tensor: *mut DagMlF64Tensor,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f64_tensor(out_tensor);
        let predictions = match parse_json_ptr::<AggregatedPredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "aggregated prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let width = match predictions.validate_shape() {
            Ok(width) => width,
            Err(error) => return validation_error(error_out, error),
        };
        let values = match flatten_f64_rows(
            "aggregated prediction block",
            predictions.producer_node.as_str(),
            &predictions.values,
            width,
        ) {
            Ok(values) => values,
            Err(error) => return validation_error(error_out, error),
        };
        write_f64_tensor(
            out_tensor,
            error_out,
            values,
            predictions.unit_ids.len(),
            width,
        )
    })
}

/// Converts a sample-level prediction block JSON into an owned row-major F32
/// tensor.
///
/// The kernel still validates and flattens in f64 to preserve canonical
/// numeric semantics; each value is cast to f32 at the ABI boundary and the
/// call returns `VALIDATION_ERROR` if any value does not round-trip into a
/// finite f32. The returned data must be released with
/// `dagml_f32_tensor_free`.
///
/// # Safety
///
/// `predictions_ptr` must point to `predictions_len` readable bytes.
/// `out_tensor` must point to writable memory for one `DagMlF32Tensor`.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_block_f32_tensor_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    out_tensor: *mut DagMlF32Tensor,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f32_tensor(out_tensor);
        let predictions = match parse_json_ptr::<PredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "sample prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let width = match predictions.validate_shape() {
            Ok(width) => width,
            Err(error) => return validation_error(error_out, error),
        };
        let values = match flatten_f64_rows(
            "sample prediction block",
            predictions.producer_node.as_str(),
            &predictions.values,
            width,
        )
        .and_then(|values| {
            cast_f64_to_f32(
                "sample prediction block",
                predictions.producer_node.as_str(),
                values,
            )
        }) {
            Ok(values) => values,
            Err(error) => return validation_error(error_out, error),
        };
        write_f32_tensor(
            out_tensor,
            error_out,
            values,
            predictions.sample_ids.len(),
            width,
        )
    })
}

/// Converts an aggregated target/group prediction block JSON into an owned
/// row-major F32 tensor with the same cast-and-reject contract as
/// `dagml_prediction_block_f32_tensor_json`.
///
/// # Safety
///
/// `predictions_ptr` must point to `predictions_len` readable bytes.
/// `out_tensor` must point to writable memory for one `DagMlF32Tensor`.
#[no_mangle]
pub unsafe extern "C" fn dagml_aggregated_prediction_block_f32_tensor_json(
    predictions_ptr: *const u8,
    predictions_len: usize,
    out_tensor: *mut DagMlF32Tensor,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f32_tensor(out_tensor);
        let predictions = match parse_json_ptr::<AggregatedPredictionBlock>(
            predictions_ptr,
            predictions_len,
            error_out,
            "aggregated prediction block",
        ) {
            Ok(predictions) => predictions,
            Err(status) => return status,
        };
        let width = match predictions.validate_shape() {
            Ok(width) => width,
            Err(error) => return validation_error(error_out, error),
        };
        let values = match flatten_f64_rows(
            "aggregated prediction block",
            predictions.producer_node.as_str(),
            &predictions.values,
            width,
        )
        .and_then(|values| {
            cast_f64_to_f32(
                "aggregated prediction block",
                predictions.producer_node.as_str(),
                values,
            )
        }) {
            Ok(values) => values,
            Err(error) => return validation_error(error_out, error),
        };
        write_f32_tensor(
            out_tensor,
            error_out,
            values,
            predictions.unit_ids.len(),
            width,
        )
    })
}

/// Converts a `RegressionMetricReport` to a selection `CandidateScore`.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `candidate_id` must point to UTF-8 bytes.
#[no_mangle]
pub unsafe extern "C" fn dagml_regression_report_candidate_score_json(
    report_ptr: *const u8,
    report_len: usize,
    candidate_id: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        let report = match parse_json_ptr::<RegressionMetricReport>(
            report_ptr,
            report_len,
            error_out,
            "regression metric report",
        ) {
            Ok(report) => report,
            Err(status) => return status,
        };
        let candidate_id = match parse_utf8_view(candidate_id, error_out, "candidate id") {
            Ok(candidate_id) => candidate_id,
            Err(status) => return status,
        };
        match regression_report_to_candidate_score(candidate_id, report) {
            Ok(score) => write_owned_json(out_json, error_out, &score),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Validates a canonical JSON `ExecutionBundle`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_execution_bundle_validate_json(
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
            "execution bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(_) => DagMlStatusCode::OK,
            Err(status) => status,
        }
    })
}

/// Validates replay data envelopes against an `ExecutionBundle`.
///
/// `envelopes_json` must be a JSON object keyed by bundle data requirement key,
/// for example `{ "model:base.x": { ... ExternalDataPlanEnvelope ... } }`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_execution_bundle_validate_replay_envelopes_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let envelopes = match parse_json_ptr::<BTreeMap<String, ExternalDataPlanEnvelope>>(
            envelopes_ptr,
            envelopes_len,
            error_out,
            "replay envelopes",
        ) {
            Ok(envelopes) => envelopes,
            Err(status) => return status,
        };
        match bundle.validate_replay_envelopes(&envelopes) {
            Ok(()) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Validates a replay request against an `ExecutionBundle`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_replay_request_validate_for_bundle_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    request_ptr: *const u8,
    request_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let request = match parse_json_ptr::<ReplayPhaseRequest>(
            request_ptr,
            request_len,
            error_out,
            "replay request",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        match request.validate_for_bundle(&bundle) {
            Ok(()) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Validates a prediction-cache payload set against an `ExecutionBundle`.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_cache_payload_validate_for_bundle_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let payload = match parse_json_ptr::<BundlePredictionCachePayloadSet>(
            payload_ptr,
            payload_len,
            error_out,
            "prediction cache payload set",
        ) {
            Ok(payload) => payload,
            Err(status) => return status,
        };
        match payload.validate_against_bundle(&bundle) {
            Ok(()) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Exports one validated prediction-cache payload requirement as an owned
/// row-major F64 tensor plus JSON metadata.
///
/// The payload set is first validated against the bundle, then the requested
/// requirement's blocks are concatenated in payload order. The tensor contains
/// only prediction values; `out_metadata_json` carries block offsets, fold ids,
/// sample/unit ids and target names needed to interpret each row. Returned
/// values must be released with `dagml_f64_tensor_free` and
/// `dagml_owned_bytes_free`.
///
/// # Safety
///
/// Same pointer ownership rules as `dagml_graph_validate_json`.
/// `requirement_key` must point to UTF-8 bytes. `out_tensor` and
/// `out_metadata_json` must point to writable output structs.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_cache_payload_f64_tensor_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    requirement_key: DagMlBytesView,
    out_tensor: *mut DagMlF64Tensor,
    out_metadata_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f64_tensor(out_tensor);
        clear_owned_bytes(out_metadata_json);
        if out_tensor.is_null() {
            set_error(error_out, "output F64 tensor pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        if out_metadata_json.is_null() {
            set_error(error_out, "output metadata JSON pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let (payload_set, payload_index) = match select_validated_prediction_cache_payload(
            bundle_ptr,
            bundle_len,
            payload_ptr,
            payload_len,
            requirement_key,
            error_out,
        ) {
            Ok(selection) => selection,
            Err(status) => return status,
        };
        let payload = &payload_set.caches[payload_index];
        let (values, metadata) = match prediction_cache_payload_to_f64_tensor(payload) {
            Ok(output) => output,
            Err(error) => return validation_error(error_out, error),
        };
        let metadata_json = match serde_json::to_vec(&metadata) {
            Ok(metadata_json) => metadata_json,
            Err(error) => {
                set_error(
                    error_out,
                    format!("failed to serialize output metadata JSON: {error}"),
                );
                return DagMlStatusCode::VALIDATION_ERROR;
            }
        };
        let status = write_f64_tensor(out_tensor, error_out, values, metadata.rows, metadata.cols);
        if status != DagMlStatusCode::OK {
            return status;
        }
        write_owned_vec(out_metadata_json, metadata_json);
        DagMlStatusCode::OK
    })
}

/// Exports one validated prediction-cache payload requirement as an owned
/// column-major F64 tensor plus JSON metadata.
///
/// The payload set is first validated against the bundle, then the requested
/// requirement's blocks are concatenated in payload order and transposed into
/// column-major order. Column `c` starts at `column_offsets[c]` in the returned
/// buffer and contains all rows for that target. Returned values must be
/// released with `dagml_f64_columnar_tensor_free` and
/// `dagml_owned_bytes_free`.
///
/// # Safety
///
/// Same pointer ownership rules as `dagml_graph_validate_json`.
/// `requirement_key` must point to UTF-8 bytes. `out_tensor` and
/// `out_metadata_json` must point to writable output structs.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_cache_payload_f64_columnar_tensor_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    requirement_key: DagMlBytesView,
    out_tensor: *mut DagMlF64ColumnarTensor,
    out_metadata_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f64_columnar_tensor(out_tensor);
        clear_owned_bytes(out_metadata_json);
        if out_tensor.is_null() {
            set_error(error_out, "output columnar F64 tensor pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        if out_metadata_json.is_null() {
            set_error(error_out, "output metadata JSON pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let (payload_set, payload_index) = match select_validated_prediction_cache_payload(
            bundle_ptr,
            bundle_len,
            payload_ptr,
            payload_len,
            requirement_key,
            error_out,
        ) {
            Ok(selection) => selection,
            Err(status) => return status,
        };
        let payload = &payload_set.caches[payload_index];
        let (values, metadata) = match prediction_cache_payload_to_f64_columnar_tensor(payload) {
            Ok(output) => output,
            Err(error) => return validation_error(error_out, error),
        };
        let metadata_json = match serde_json::to_vec(&metadata) {
            Ok(metadata_json) => metadata_json,
            Err(error) => {
                set_error(
                    error_out,
                    format!("failed to serialize output metadata JSON: {error}"),
                );
                return DagMlStatusCode::VALIDATION_ERROR;
            }
        };
        let status =
            write_f64_columnar_tensor(out_tensor, error_out, values, metadata.rows, metadata.cols);
        if status != DagMlStatusCode::OK {
            return status;
        }
        write_owned_vec(out_metadata_json, metadata_json);
        DagMlStatusCode::OK
    })
}

/// Exports one validated prediction-cache payload requirement as an owned
/// row-major F32 tensor plus JSON metadata. Mirrors the f64 row-major path
/// with cast-to-f32 at the ABI boundary; the call returns `VALIDATION_ERROR`
/// if any value does not round-trip into a finite f32. Returned values must
/// be released with `dagml_f32_tensor_free` and `dagml_owned_bytes_free`.
///
/// # Safety
///
/// Same pointer ownership rules as `dagml_graph_validate_json`.
/// `requirement_key` must point to UTF-8 bytes. `out_tensor` and
/// `out_metadata_json` must point to writable output structs.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_cache_payload_f32_tensor_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    requirement_key: DagMlBytesView,
    out_tensor: *mut DagMlF32Tensor,
    out_metadata_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f32_tensor(out_tensor);
        clear_owned_bytes(out_metadata_json);
        if out_tensor.is_null() {
            set_error(error_out, "output F32 tensor pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        if out_metadata_json.is_null() {
            set_error(error_out, "output metadata JSON pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let (payload_set, payload_index) = match select_validated_prediction_cache_payload(
            bundle_ptr,
            bundle_len,
            payload_ptr,
            payload_len,
            requirement_key,
            error_out,
        ) {
            Ok(selection) => selection,
            Err(status) => return status,
        };
        let payload = &payload_set.caches[payload_index];
        let (values, metadata) =
            match prediction_cache_payload_to_f64_tensor(payload).and_then(|(values, metadata)| {
                let cache_id = metadata.cache_id.clone();
                cast_f64_to_f32("prediction cache payload", cache_id.as_str(), values)
                    .map(|values| (values, metadata))
            }) {
                Ok(output) => output,
                Err(error) => return validation_error(error_out, error),
            };
        let metadata_json = match serde_json::to_vec(&metadata) {
            Ok(metadata_json) => metadata_json,
            Err(error) => {
                set_error(
                    error_out,
                    format!("failed to serialize output metadata JSON: {error}"),
                );
                return DagMlStatusCode::VALIDATION_ERROR;
            }
        };
        let status = write_f32_tensor(out_tensor, error_out, values, metadata.rows, metadata.cols);
        if status != DagMlStatusCode::OK {
            return status;
        }
        write_owned_vec(out_metadata_json, metadata_json);
        DagMlStatusCode::OK
    })
}

/// Exports one validated prediction-cache payload requirement as an owned
/// column-major F32 tensor plus JSON metadata. Mirrors the f64 column-major
/// path with cast-to-f32 at the ABI boundary. Returned values must be
/// released with `dagml_f32_columnar_tensor_free` and
/// `dagml_owned_bytes_free`.
///
/// # Safety
///
/// Same pointer ownership rules as `dagml_graph_validate_json`.
/// `requirement_key` must point to UTF-8 bytes. `out_tensor` and
/// `out_metadata_json` must point to writable output structs.
#[no_mangle]
pub unsafe extern "C" fn dagml_prediction_cache_payload_f32_columnar_tensor_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    requirement_key: DagMlBytesView,
    out_tensor: *mut DagMlF32ColumnarTensor,
    out_metadata_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        clear_f32_columnar_tensor(out_tensor);
        clear_owned_bytes(out_metadata_json);
        if out_tensor.is_null() {
            set_error(error_out, "output columnar F32 tensor pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        if out_metadata_json.is_null() {
            set_error(error_out, "output metadata JSON pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let (payload_set, payload_index) = match select_validated_prediction_cache_payload(
            bundle_ptr,
            bundle_len,
            payload_ptr,
            payload_len,
            requirement_key,
            error_out,
        ) {
            Ok(selection) => selection,
            Err(status) => return status,
        };
        let payload = &payload_set.caches[payload_index];
        let (values, metadata) = match prediction_cache_payload_to_f64_columnar_tensor(payload)
            .and_then(|(values, metadata)| {
                let cache_id = metadata.cache_id.clone();
                cast_f64_to_f32("prediction cache payload", cache_id.as_str(), values)
                    .map(|values| (values, metadata))
            }) {
            Ok(output) => output,
            Err(error) => return validation_error(error_out, error),
        };
        let metadata_json = match serde_json::to_vec(&metadata) {
            Ok(metadata_json) => metadata_json,
            Err(error) => {
                set_error(
                    error_out,
                    format!("failed to serialize output metadata JSON: {error}"),
                );
                return DagMlStatusCode::VALIDATION_ERROR;
            }
        };
        let status =
            write_f32_columnar_tensor(out_tensor, error_out, values, metadata.rows, metadata.cols);
        if status != DagMlStatusCode::OK {
            return status;
        }
        write_owned_vec(out_metadata_json, metadata_json);
        DagMlStatusCode::OK
    })
}

/// Validates a replay request against an `ExecutionBundle` plus OOF cache payloads.
///
/// This variant is required for OOF-dependent `REFIT` replay; the manifest-only
/// validator keeps refusing that case.
///
/// # Safety
///
/// Same pointer and error ownership rules as `dagml_graph_validate_json`.
#[no_mangle]
pub unsafe extern "C" fn dagml_replay_request_validate_for_bundle_with_prediction_cache_payload_json(
    bundle_ptr: *const u8,
    bundle_len: usize,
    request_ptr: *const u8,
    request_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        clear_error(error_out);
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let request = match parse_json_ptr::<ReplayPhaseRequest>(
            request_ptr,
            request_len,
            error_out,
            "replay request",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        let payload = match parse_json_ptr::<BundlePredictionCachePayloadSet>(
            payload_ptr,
            payload_len,
            error_out,
            "prediction cache payload set",
        ) {
            Ok(payload) => payload,
            Err(status) => return status,
        };
        match request.validate_for_bundle_with_prediction_cache_payloads(&bundle, Some(&payload)) {
            Ok(()) => DagMlStatusCode::OK,
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Builds a standards-facing research provenance export from validated DAG-ML
/// contracts.
///
/// The returned JSON is a serialized `ResearchProvenanceExport` containing
/// `lineage.prov.jsonld` and `ro-crate-metadata.json` payloads. `lineage`,
/// `envelopes`, `prediction_cache_manifest` and `artifact_manifest` are
/// optional: pass a null pointer with length 0 to omit them. When present,
/// `lineage` must be a JSON array of `LineageRecord`, `envelopes` a JSON object
/// keyed by bundle data requirement key, and the manifest inputs must match the
/// bundle.
///
/// # Safety
///
/// Non-null input pointers must point to readable bytes for the duration of the
/// call. `out_json` must point to writable memory for one `DagMlOwnedBytes`;
/// returned bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_research_provenance_export_json(
    plan_ptr: *const u8,
    plan_len: usize,
    bundle_ptr: *const u8,
    bundle_len: usize,
    lineage_ptr: *const u8,
    lineage_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    prediction_cache_manifest_ptr: *const u8,
    prediction_cache_manifest_len: usize,
    artifact_manifest_ptr: *const u8,
    artifact_manifest_len: usize,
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
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let lineage = match parse_optional_json_ptr::<Vec<LineageRecord>>(
            lineage_ptr,
            lineage_len,
            error_out,
            "lineage records",
        ) {
            Ok(Some(lineage)) => lineage,
            Ok(None) => Vec::new(),
            Err(status) => return status,
        };
        let envelopes = match parse_optional_json_ptr::<BTreeMap<String, ExternalDataPlanEnvelope>>(
            envelopes_ptr,
            envelopes_len,
            error_out,
            "replay envelopes",
        ) {
            Ok(Some(envelopes)) => envelopes,
            Ok(None) => BTreeMap::new(),
            Err(status) => return status,
        };
        let prediction_cache_manifest = match parse_optional_json_ptr::<FilePredictionCacheManifest>(
            prediction_cache_manifest_ptr,
            prediction_cache_manifest_len,
            error_out,
            "prediction cache manifest",
        ) {
            Ok(manifest) => manifest,
            Err(status) => return status,
        };
        let artifact_manifest = match parse_optional_json_ptr::<FileArtifactManifest>(
            artifact_manifest_ptr,
            artifact_manifest_len,
            error_out,
            "artifact manifest",
        ) {
            Ok(manifest) => manifest,
            Err(status) => return status,
        };

        match build_research_provenance_export(
            &plan,
            &bundle,
            &lineage,
            &envelopes,
            prediction_cache_manifest.as_ref(),
            artifact_manifest.as_ref(),
        ) {
            Ok(export) => write_owned_json(out_json, error_out, &export),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Builds an OpenLineage RunEvent from validated DAG-ML provenance contracts.
///
/// This function mirrors `dagml_research_provenance_export_json` inputs, but
/// returns a single OpenLineage-compatible JSON event. The event is a
/// publication view only: DAG-ML fingerprints and OOF evidence remain available
/// through custom `dagml_*` facets.
///
/// # Safety
///
/// Non-null input pointers must point to readable bytes for the duration of the
/// call. `namespace` and `event_time` must be valid UTF-8 byte views.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_openlineage_run_event_json(
    plan_ptr: *const u8,
    plan_len: usize,
    bundle_ptr: *const u8,
    bundle_len: usize,
    lineage_ptr: *const u8,
    lineage_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    prediction_cache_manifest_ptr: *const u8,
    prediction_cache_manifest_len: usize,
    artifact_manifest_ptr: *const u8,
    artifact_manifest_len: usize,
    namespace: DagMlBytesView,
    event_time: DagMlBytesView,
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
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let lineage = match parse_optional_json_ptr::<Vec<LineageRecord>>(
            lineage_ptr,
            lineage_len,
            error_out,
            "lineage records",
        ) {
            Ok(Some(lineage)) => lineage,
            Ok(None) => Vec::new(),
            Err(status) => return status,
        };
        let envelopes = match parse_optional_json_ptr::<BTreeMap<String, ExternalDataPlanEnvelope>>(
            envelopes_ptr,
            envelopes_len,
            error_out,
            "replay envelopes",
        ) {
            Ok(Some(envelopes)) => envelopes,
            Ok(None) => BTreeMap::new(),
            Err(status) => return status,
        };
        let prediction_cache_manifest = match parse_optional_json_ptr::<FilePredictionCacheManifest>(
            prediction_cache_manifest_ptr,
            prediction_cache_manifest_len,
            error_out,
            "prediction cache manifest",
        ) {
            Ok(manifest) => manifest,
            Err(status) => return status,
        };
        let artifact_manifest = match parse_optional_json_ptr::<FileArtifactManifest>(
            artifact_manifest_ptr,
            artifact_manifest_len,
            error_out,
            "artifact manifest",
        ) {
            Ok(manifest) => manifest,
            Err(status) => return status,
        };
        let namespace = match parse_utf8_view(namespace, error_out, "OpenLineage namespace") {
            Ok(namespace) => namespace,
            Err(status) => return status,
        };
        let event_time = match parse_utf8_view(event_time, error_out, "OpenLineage event_time") {
            Ok(event_time) => event_time,
            Err(status) => return status,
        };
        let options = OpenLineageRunEventOptions {
            namespace,
            event_time,
        };

        match build_openlineage_run_event(
            &plan,
            &bundle,
            &lineage,
            &envelopes,
            prediction_cache_manifest.as_ref(),
            artifact_manifest.as_ref(),
            &options,
        ) {
            Ok(event) => write_owned_json(out_json, error_out, &event),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Executes a deterministic Rust-side mock replay from JSON contracts.
///
/// This is a conformance smoke for bindings: it validates the replay bundle,
/// materializes data and refit artifact handles, invokes mock controllers, and
/// returns a small JSON summary. Real host controller execution is handled by
/// the vtable roadmap and is intentionally not implemented by this helper.
///
/// # Safety
///
/// Input pointers follow the same rules as `dagml_graph_validate_json`.
/// `out_json` must point to writable memory for one `DagMlOwnedBytes`; returned
/// bytes must be released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_mock_replay_execute_json(
    plan_ptr: *const u8,
    plan_len: usize,
    bundle_ptr: *const u8,
    bundle_len: usize,
    request_ptr: *const u8,
    request_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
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
        let bundle = match parse_external_contract_ptr(
            bundle_ptr,
            bundle_len,
            error_out,
            "bundle",
            ExecutionBundle::from_json,
        ) {
            Ok(bundle) => bundle,
            Err(status) => return status,
        };
        let request = match parse_json_ptr::<ReplayPhaseRequest>(
            request_ptr,
            request_len,
            error_out,
            "replay request",
        ) {
            Ok(request) => request,
            Err(status) => return status,
        };
        let envelopes = match parse_json_ptr::<BTreeMap<String, ExternalDataPlanEnvelope>>(
            envelopes_ptr,
            envelopes_len,
            error_out,
            "replay envelopes",
        ) {
            Ok(envelopes) => envelopes,
            Err(status) => return status,
        };

        match execute_mock_replay(&plan, &bundle, &request, &envelopes) {
            Ok(summary) => write_owned_json(out_json, error_out, &summary),
            Err(error) => validation_error(error_out, error),
        }
    })
}

/// Executes replay from JSON contracts through host-provided runtime vtables.
///
/// Rust keeps control over bundle/replay validation, data-view construction,
/// OOF cache preloading, artifact handle materialization, scheduler ordering
/// and `NodeResult` conformance. Host bindings provide the operator,
/// data-provider, artifact-store and optional prediction-cache implementations.
///
/// # Safety
///
/// Input JSON pointers follow the same rules as `dagml_graph_validate_json`.
/// `controller_bindings` must point to `controller_binding_count` readable
/// entries when the count is non-zero. `prediction_cache_store` may be null
/// when the bundle does not require OOF cache replay. Returned bytes must be
/// released with `dagml_owned_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn dagml_replay_execute_json(
    plan_ptr: *const u8,
    plan_len: usize,
    bundle_ptr: *const u8,
    bundle_len: usize,
    request_ptr: *const u8,
    request_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    data_owner_controller_id: DagMlBytesView,
    dataset: DagMlHandle,
    data_provider: DagMlDataVTable,
    artifact_store: DagMlArtifactStoreVTable,
    prediction_cache_store: *const DagMlPredictionCacheVTable,
    controller_bindings: *const DagMlControllerBinding,
    controller_binding_count: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dagml_replay_execute_json_impl(CAbiReplayExecuteArgs {
            plan_ptr,
            plan_len,
            bundle_ptr,
            bundle_len,
            request_ptr,
            request_len,
            envelopes_ptr,
            envelopes_len,
            data_owner_controller_id,
            dataset,
            data_provider,
            artifact_store,
            prediction_cache_store,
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
            set_error(error_out, "panic while executing replay through C ABI");
            DagMlStatusCode::PANIC
        }
    }
}

struct CAbiReplayExecuteArgs {
    plan_ptr: *const u8,
    plan_len: usize,
    bundle_ptr: *const u8,
    bundle_len: usize,
    request_ptr: *const u8,
    request_len: usize,
    envelopes_ptr: *const u8,
    envelopes_len: usize,
    data_owner_controller_id: DagMlBytesView,
    dataset: DagMlHandle,
    data_provider: DagMlDataVTable,
    artifact_store: DagMlArtifactStoreVTable,
    prediction_cache_store: *const DagMlPredictionCacheVTable,
    controller_bindings: *const DagMlControllerBinding,
    controller_binding_count: usize,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
}

unsafe fn dagml_replay_execute_json_impl(args: CAbiReplayExecuteArgs) -> DagMlStatusCode {
    let CAbiReplayExecuteArgs {
        plan_ptr,
        plan_len,
        bundle_ptr,
        bundle_len,
        request_ptr,
        request_len,
        envelopes_ptr,
        envelopes_len,
        data_owner_controller_id,
        dataset,
        data_provider,
        artifact_store,
        prediction_cache_store,
        controller_bindings,
        controller_binding_count,
        out_json,
        error_out,
    } = args;
    clear_error(error_out);
    clear_owned_bytes(out_json);
    if (artifact_store.abi_version >= DAG_ML_ARTIFACT_STORE_VTABLE_OWNED_ABI_VERSION
        && artifact_store.destroy.is_some())
        || (!prediction_cache_store.is_null()
            && (*prediction_cache_store).abi_version
                >= DAG_ML_PREDICTION_CACHE_VTABLE_OWNED_ABI_VERSION
            && (*prediction_cache_store).destroy.is_some())
    {
        set_error(error_out, "replay requires borrowed artifact and prediction-cache vtables; caller retains ownership");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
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
    let bundle = match parse_external_contract_ptr(
        bundle_ptr,
        bundle_len,
        error_out,
        "bundle",
        ExecutionBundle::from_json,
    ) {
        Ok(bundle) => bundle,
        Err(status) => return status,
    };
    let request = match parse_json_ptr::<ReplayPhaseRequest>(
        request_ptr,
        request_len,
        error_out,
        "replay request",
    ) {
        Ok(request) => request,
        Err(status) => return status,
    };
    let envelopes = match parse_json_ptr::<BTreeMap<String, ExternalDataPlanEnvelope>>(
        envelopes_ptr,
        envelopes_len,
        error_out,
        "replay envelopes",
    ) {
        Ok(envelopes) => envelopes,
        Err(status) => return status,
    };
    let data_owner = match parse_controller_id_view(
        data_owner_controller_id,
        error_out,
        "data owner controller id",
    ) {
        Ok(controller_id) => controller_id,
        Err(status) => return status,
    };
    let data_provider = match CAbiRuntimeDataProvider::new(data_owner, dataset, data_provider) {
        Ok(provider) => provider,
        Err(error) => return validation_error(error_out, error),
    };
    let artifact_store = match CAbiRuntimeArtifactStore::new(artifact_store) {
        Ok(store) => store,
        Err(error) => return validation_error(error_out, error),
    };
    let prediction_cache = if prediction_cache_store.is_null() {
        None
    } else {
        match CAbiRuntimePredictionCacheStore::new(*prediction_cache_store) {
            Ok(store) => Some(store),
            Err(error) => return validation_error(error_out, error),
        }
    };
    let controllers =
        match build_controller_registry(controller_bindings, controller_binding_count, error_out) {
            Ok(controllers) => controllers,
            Err(status) => return status,
        };
    let prediction_cache_ref = prediction_cache
        .as_ref()
        .map(|store| store as &dyn RuntimePredictionCacheStore);
    match execute_vtable_replay(
        &plan,
        &bundle,
        &request,
        &envelopes,
        VtableReplayRuntime {
            data_provider: &data_provider,
            artifact_store: &artifact_store,
            prediction_cache_store: prediction_cache_ref,
            controllers: &controllers,
        },
    ) {
        Ok(summary) => write_owned_json(out_json, error_out, &summary),
        Err(error) => validation_error(error_out, error),
    }
}

/// Opaque, owning result of one native training run (`dagml_training_execute`).
///
/// It keeps alive every host resource the outcome's handles depend on:
/// * the portable [`TrainingOutcome`] (serialized on demand by the getter),
/// * the [`RuntimeControllerRegistry`], so every controller's emitted
///   model/refit handle stays valid and each owning controller `user_data` is
///   destroyed exactly once when the result is freed, and
/// * the [`InMemoryArtifactStore`], so the outcome's `ArtifactId -> HandleRef`
///   map stays coherent with those still-live controller handles.
///
/// Freeing it (`dagml_training_result_free`) drops the registry, which first
/// releases each controller's tracked handles and then destroys its owned
/// `user_data` exactly once. Passing a null pointer to the getter or the free
/// function is a no-op; the pointer must be freed at most once.
pub struct DagMlTrainingResult {
    outcome: TrainingOutcome,
    // Declaration order is the Drop order. The artifact store only maps
    // `ArtifactId -> HandleRef` and never releases handles, so dropping it first
    // is inert; the controller registry drops last and performs the documented
    // "release handles, then destroy owned user_data" sequence per controller.
    _artifact_store: InMemoryArtifactStore,
    _controllers: RuntimeControllerRegistry,
}

/// Stateless input for [`dagml_training_execute`]. All JSON payloads are UTF-8.
///
/// `warnings_json` (`["..."]`) and `diagnostics_json` (`{"k": <json>}`) are
/// optional: a null pointer (or zero length) is treated as the empty default.
/// Every other JSON payload is required. `data_provider` is a borrowed data
/// vtable (its `user_data` is never destroyed by this crate); controllers whose
/// vtable advertises the owned ABI are consumed by the call.
#[repr(C)]
pub struct DagMlTrainingExecuteRequest {
    pub request_json: DagMlBytesView,
    pub outcome_id: DagMlBytesView,
    pub run_id: DagMlBytesView,
    pub bundle_id: DagMlBytesView,
    pub relations_json: DagMlBytesView,
    pub influence_json: DagMlBytesView,
    pub envelopes_json: DagMlBytesView,
    pub warnings_json: DagMlBytesView,
    pub diagnostics_json: DagMlBytesView,
    pub dataset: DagMlHandle,
    pub data_provider: DagMlDataVTable,
    pub data_owner_controller_id: DagMlBytesView,
    pub controller_bindings: *const DagMlControllerBinding,
    pub controller_binding_count: usize,
}

/// Stateless input for [`dagml_training_result_replay`]. All JSON payloads are
/// UTF-8. `warnings_json` (`["..."]`) and `diagnostics_json` (`{"k": <json>}`)
/// are optional. `data_provider` is borrowed for the replay call; controller and
/// artifact handles come from the live [`DagMlTrainingResult`].
#[repr(C)]
pub struct DagMlTrainingReplayRequest {
    pub replay_request_json: DagMlBytesView,
    pub outcome_id: DagMlBytesView,
    pub run_id: DagMlBytesView,
    pub data_envelopes_json: DagMlBytesView,
    pub warnings_json: DagMlBytesView,
    pub diagnostics_json: DagMlBytesView,
    pub dataset: DagMlHandle,
    pub data_provider: DagMlDataVTable,
    pub data_owner_controller_id: DagMlBytesView,
}

/// Execute native COMPILE/PLAN -> FIT_CV -> SELECT -> optional REFIT and return
/// an opaque, owning [`DagMlTrainingResult`].
///
/// Ownership-transfer boundary: after the required `request` and `out_result`
/// pointers have been accepted, as soon as the controller-bindings slice is
/// readable (`controller_binding_count == 0`, or a non-null pointer), the call
/// takes ownership of every *distinct* owning controller `user_data` (a vtable
/// whose `abi_version` is at least the owned version and whose `destroy` is
/// non-null) and consumes each exactly once. On success they are transferred
/// into `*out_result` (a heap-owned result freed with
/// `dagml_training_result_free`). On any failure `*out_result` is left null and
/// each distinct owning `user_data` is destroyed exactly once before returning —
/// including bindings whose id/vtable was rejected and bindings never reached.
/// The borrowed data vtable and any borrowed controller vtable are never
/// destroyed by this crate. If the bindings pointer/count contract is invalid
/// (a null pointer with a non-zero count) the slice cannot be read and the
/// caller retains ownership of every binding. A null `request` or `out_result`
/// is likewise rejected before the slice can transfer ownership. Every training
/// controller binding must provide a non-null handle `release` callback. All preflight refusals
/// (strict-JSON/duplicate-key rejection, envelope coverage/collision, and shared
/// owning `user_data`) happen before any controller or data callback is invoked.
///
/// # Safety
/// `request` must be a valid `DagMlTrainingExecuteRequest` (or null) and every
/// non-optional field must point at initialized memory for the given length.
#[no_mangle]
pub unsafe extern "C" fn dagml_training_execute(
    request: *const DagMlTrainingExecuteRequest,
    out_result: *mut *mut DagMlTrainingResult,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dagml_training_execute_impl(request, out_result, error_out)
    })) {
        Ok(status) => status,
        Err(_) => {
            clear_error(error_out);
            if !out_result.is_null() {
                *out_result = std::ptr::null_mut();
            }
            set_error(
                error_out,
                "panic while executing native training through C ABI",
            );
            DagMlStatusCode::PANIC
        }
    }
}

unsafe fn dagml_training_execute_impl(
    request: *const DagMlTrainingExecuteRequest,
    out_result: *mut *mut DagMlTrainingResult,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    clear_error(error_out);
    if out_result.is_null() {
        set_error(error_out, "training out_result pointer is null");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    *out_result = std::ptr::null_mut();
    if request.is_null() {
        set_error(error_out, "training request struct pointer is null");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let request = &*request;

    // Take ownership of the controller bindings first. Once this succeeds every
    // owning `user_data` is consumed exactly once by any later return: a failure
    // drops `controllers` (release handles, then destroy), a success moves it
    // into the result. Any address alias involving an owning `user_data` is
    // refused here, before a wrapper is built, so each distinct owner is still
    // destroyed exactly once without leaving a borrowed wrapper dangling.
    let controllers = match build_training_controller_registry(
        request.controller_bindings,
        request.controller_binding_count,
        error_out,
    ) {
        Ok(controllers) => controllers,
        Err(status) => return status,
    };

    let training_request = match parse_training_request_view(request.request_json, error_out) {
        Ok(training_request) => training_request,
        Err(status) => return status,
    };
    let relations = match parse_strict_json_view::<SampleRelationSet>(
        request.relations_json,
        error_out,
        "training relations",
    ) {
        Ok(relations) => relations,
        Err(status) => return status,
    };
    let training_influence = match parse_strict_json_view::<TrainingInfluenceManifest>(
        request.influence_json,
        error_out,
        "training influence manifest",
    ) {
        Ok(influence) => influence,
        Err(status) => return status,
    };
    let envelopes = match parse_strict_json_view::<BTreeMap<String, ExternalDataPlanEnvelope>>(
        request.envelopes_json,
        error_out,
        "training data envelopes",
    ) {
        Ok(envelopes) => envelopes,
        Err(status) => return status,
    };
    let warnings = match parse_optional_strict_json_view::<Vec<String>>(
        request.warnings_json,
        error_out,
        "training warnings",
    ) {
        Ok(warnings) => warnings,
        Err(status) => return status,
    };
    let diagnostics = match parse_optional_strict_json_view::<BTreeMap<String, serde_json::Value>>(
        request.diagnostics_json,
        error_out,
        "training diagnostics",
    ) {
        Ok(diagnostics) => diagnostics,
        Err(status) => return status,
    };

    let outcome_id = match parse_utf8_view(request.outcome_id, error_out, "training outcome id") {
        Ok(outcome_id) => outcome_id,
        Err(status) => return status,
    };
    let run_id = match parse_run_id_view(request.run_id, error_out, "training run id") {
        Ok(run_id) => run_id,
        Err(status) => return status,
    };
    let bundle_id = match parse_bundle_id_view(request.bundle_id, error_out, "training bundle id") {
        Ok(bundle_id) => bundle_id,
        Err(status) => return status,
    };

    let data_owner = match parse_controller_id_view(
        request.data_owner_controller_id,
        error_out,
        "training data owner controller id",
    ) {
        Ok(data_owner) => data_owner,
        Err(status) => return status,
    };
    let cabi_provider =
        match CAbiRuntimeDataProvider::new(data_owner, request.dataset, request.data_provider) {
            Ok(provider) => provider,
            Err(error) => return validation_error(error_out, error),
        };
    // The exact runtime data bindings the request signs. The attested provider's
    // constructor validates exact envelope coverage and rejects colliding
    // requirement keys before any data callback can run.
    let bindings: Vec<DataBinding> = training_request
        .campaign
        .data_bindings
        .values()
        .flatten()
        .cloned()
        .collect();
    let data_provider =
        match EnvelopeAttestedRuntimeDataProvider::new(cabi_provider, bindings, envelopes) {
            Ok(data_provider) => data_provider,
            Err(error) => return validation_error(error_out, error),
        };

    let mut artifact_store = InMemoryArtifactStore::new();
    let outcome = match execute_training(TrainingExecutionInput {
        request: &training_request,
        outcome_id,
        run_id,
        bundle_id,
        controllers: &controllers,
        data_provider: &data_provider,
        relations: &relations,
        training_influence: &training_influence,
        artifact_store: &mut artifact_store,
        warnings,
        diagnostics,
    }) {
        Ok(outcome) => outcome,
        Err(error) => return validation_error(error_out, error),
    };

    // Success: move the outcome, the populated artifact store, and the still-live
    // controller registry into the opaque result. `data_provider` (and its
    // borrowed data vtable) is dropped here, releasing only ephemeral data-view
    // handles the outcome never references.
    let result = Box::new(DagMlTrainingResult {
        outcome,
        _artifact_store: artifact_store,
        _controllers: controllers,
    });
    *out_result = Box::into_raw(result);
    DagMlStatusCode::OK
}

/// Serialize the outcome owned by `result` into freshly allocated JSON bytes
/// (release them with `dagml_owned_bytes_free`). A null `result` is rejected
/// without touching the returned buffer.
///
/// # Safety
/// `result` must be a live pointer returned by `dagml_training_execute` (or
/// null); `out_json`/`error_out` must be valid or null.
#[no_mangle]
pub unsafe extern "C" fn dagml_training_result_outcome_json(
    result: *const DagMlTrainingResult,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        if result.is_null() {
            set_error(error_out, "training result pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let result = &*result;
        write_owned_json(out_json, error_out, &result.outcome)
    })) {
        Ok(status) => status,
        Err(_) => {
            clear_error(error_out);
            clear_owned_bytes(out_json);
            set_error(
                error_out,
                "panic while reading native training outcome JSON",
            );
            DagMlStatusCode::PANIC
        }
    }
}

/// Export a signed predictor package from the live training outcome. The mode
/// strings are `portable_required`/`allow_host_sidecar` and
/// `native_portable`/`host_sidecar`, respectively. The core validates the
/// package before any bytes are returned; this does not export host artifact
/// payloads, which must be supplied by the owning controller/sidecar.
///
/// # Safety
/// `result` must be a live training result; byte views and output pointers
/// must be valid or null according to the ordinary C ABI rules.
#[no_mangle]
pub unsafe extern "C" fn dagml_training_result_portable_predictor_package_json(
    result: *const DagMlTrainingResult,
    package_id: DagMlBytesView,
    fitted_artifact_mode: DagMlBytesView,
    artifact_load_mode: DagMlBytesView,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        clear_error(error_out);
        clear_owned_bytes(out_json);
        if result.is_null() {
            set_error(error_out, "training result pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let package_id = match parse_utf8_view(package_id, error_out, "package id") {
            Ok(value) => value,
            Err(status) => return status,
        };
        let fitted_mode =
            match parse_utf8_view(fitted_artifact_mode, error_out, "fitted artifact mode") {
                Ok(value) => match value.as_str() {
                    "portable_required" => FittedArtifactMode::PortableRequired,
                    "allow_host_sidecar" => FittedArtifactMode::AllowHostSidecar,
                    _ => {
                        set_error(
                            error_out,
                            format!("unsupported fitted artifact mode `{value}`"),
                        );
                        return DagMlStatusCode::VALIDATION_ERROR;
                    }
                },
                Err(status) => return status,
            };
        let load_mode = match parse_utf8_view(artifact_load_mode, error_out, "artifact load mode") {
            Ok(value) => match value.as_str() {
                "native_portable" => ArtifactLoadMode::NativePortable,
                "host_sidecar" => ArtifactLoadMode::HostSidecar,
                _ => {
                    set_error(
                        error_out,
                        format!("unsupported artifact load mode `{value}`"),
                    );
                    return DagMlStatusCode::VALIDATION_ERROR;
                }
            },
            Err(status) => return status,
        };
        let package = match (*result).outcome.to_portable_predictor_package(
            package_id,
            fitted_mode,
            load_mode,
        ) {
            Ok(package) => package,
            Err(error) => return validation_error(error_out, error),
        };
        write_owned_json(out_json, error_out, &package)
    })) {
        Ok(status) => status,
        Err(_) => {
            clear_error(error_out);
            clear_owned_bytes(out_json);
            set_error(
                error_out,
                "panic while exporting native training predictor package",
            );
            DagMlStatusCode::PANIC
        }
    }
}

/// Execute an attached PREDICT/EXPLAIN replay from a live
/// [`DagMlTrainingResult`] and serialize the resulting `TrainingReplayOutcome`
/// JSON into freshly allocated bytes (release them with
/// `dagml_owned_bytes_free`).
///
/// # Safety
/// `result` must be a live pointer returned by `dagml_training_execute`;
/// `request` must be a valid [`DagMlTrainingReplayRequest`] and every
/// non-optional field must point at initialized memory for the given length.
#[no_mangle]
pub unsafe extern "C" fn dagml_training_result_replay(
    result: *const DagMlTrainingResult,
    request: *const DagMlTrainingReplayRequest,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        dagml_training_result_replay_impl(result, request, out_json, error_out)
    })) {
        Ok(status) => status,
        Err(_) => {
            clear_error(error_out);
            clear_owned_bytes(out_json);
            set_error(error_out, "panic while executing native training replay");
            DagMlStatusCode::PANIC
        }
    }
}

unsafe fn dagml_training_result_replay_impl(
    result: *const DagMlTrainingResult,
    request: *const DagMlTrainingReplayRequest,
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    clear_error(error_out);
    clear_owned_bytes(out_json);
    if result.is_null() {
        set_error(error_out, "training result pointer is null");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    if request.is_null() {
        set_error(error_out, "training replay request struct pointer is null");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let result = &*result;
    let request = &*request;

    let replay_request =
        match parse_training_replay_request_view(request.replay_request_json, error_out) {
            Ok(replay_request) => replay_request,
            Err(status) => return status,
        };
    let data_envelopes = match parse_strict_json_view::<BTreeMap<String, ExternalDataPlanEnvelope>>(
        request.data_envelopes_json,
        error_out,
        "training replay data envelopes",
    ) {
        Ok(envelopes) => envelopes,
        Err(status) => return status,
    };
    let warnings = match parse_optional_strict_json_view::<Vec<String>>(
        request.warnings_json,
        error_out,
        "training replay warnings",
    ) {
        Ok(warnings) => warnings,
        Err(status) => return status,
    };
    let diagnostics = match parse_optional_strict_json_view::<BTreeMap<String, serde_json::Value>>(
        request.diagnostics_json,
        error_out,
        "training replay diagnostics",
    ) {
        Ok(diagnostics) => diagnostics,
        Err(status) => return status,
    };
    let outcome_id =
        match parse_utf8_view(request.outcome_id, error_out, "training replay outcome id") {
            Ok(outcome_id) => outcome_id,
            Err(status) => return status,
        };
    let run_id = match parse_run_id_view(request.run_id, error_out, "training replay run id") {
        Ok(run_id) => run_id,
        Err(status) => return status,
    };
    let data_owner = match parse_controller_id_view(
        request.data_owner_controller_id,
        error_out,
        "training replay data owner controller id",
    ) {
        Ok(data_owner) => data_owner,
        Err(status) => return status,
    };
    let data_provider =
        match CAbiRuntimeDataProvider::new(data_owner, request.dataset, request.data_provider) {
            Ok(provider) => provider,
            Err(error) => return validation_error(error_out, error),
        };
    let outcome = match execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &result.outcome,
        request: &replay_request,
        outcome_id,
        run_id,
        controllers: &result._controllers,
        data_provider: &data_provider,
        artifact_store: &result._artifact_store,
        data_envelopes: &data_envelopes,
        warnings,
        diagnostics,
    }) {
        Ok(outcome) => outcome,
        Err(error) => return validation_error(error_out, error),
    };
    write_owned_json(out_json, error_out, &outcome)
}

/// Free an opaque [`DagMlTrainingResult`]. Passing null is a no-op; the pointer
/// must be freed at most once.
///
/// # Safety
/// `result` must be null or a pointer returned by `dagml_training_execute` that
/// has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn dagml_training_result_free(result: *mut DagMlTrainingResult) {
    if result.is_null() {
        return;
    }
    // Host `release`/`destroy` callbacks run during this drop; contain any panic
    // so it cannot unwind across the C ABI boundary.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drop(Box::from_raw(result));
    }));
}

/// Strictly parse the self-fingerprinted training request through its existing
/// `from_json`, which verifies the TCV1 fingerprint before validation.
unsafe fn parse_training_request_view(
    view: DagMlBytesView,
    error_out: *mut DagMlString,
) -> Result<TrainingRequest, DagMlStatusCode> {
    let raw = parse_utf8_view(view, error_out, "training request")?;
    TrainingRequest::from_json(&raw).map_err(|error| validation_error(error_out, error))
}

/// Strictly parse the self-fingerprinted training replay request through its
/// existing `from_json`, which verifies the TCV1 fingerprint before validation.
unsafe fn parse_training_replay_request_view(
    view: DagMlBytesView,
    error_out: *mut DagMlString,
) -> Result<TrainingReplayRequest, DagMlStatusCode> {
    let raw = parse_utf8_view(view, error_out, "training replay request")?;
    TrainingReplayRequest::from_json(&raw).map_err(|error| validation_error(error_out, error))
}

/// Strictly parse a required JSON payload: reject duplicate/NFC-colliding object
/// keys via TCV1 before serde so `BTreeMap`/struct deserialization can never
/// silently drop a shadowed key.
unsafe fn parse_strict_json_view<T>(
    view: DagMlBytesView,
    error_out: *mut DagMlString,
    label: &str,
) -> Result<T, DagMlStatusCode>
where
    T: DeserializeOwned + Serialize,
{
    let raw = parse_utf8_view(view, error_out, label)?;
    if let Err(error) = parse_typed_json(&raw) {
        set_error(
            error_out,
            format!("{label} is not strict canonical JSON: {error}"),
        );
        return Err(DagMlStatusCode::VALIDATION_ERROR);
    }
    dag_ml_core::deserialize_external_contract(&raw, label, DagMlError::RuntimeValidation)
        .map_err(|error| validation_error(error_out, error))
}

/// Like [`parse_strict_json_view`], but a null pointer or zero length yields the
/// type's default (used for the optional warnings/diagnostics payloads).
unsafe fn parse_optional_strict_json_view<T: DeserializeOwned + Serialize + Default>(
    view: DagMlBytesView,
    error_out: *mut DagMlString,
    label: &str,
) -> Result<T, DagMlStatusCode> {
    if view.len == 0 {
        return Ok(T::default());
    }
    parse_strict_json_view::<T>(view, error_out, label)
}

unsafe fn parse_run_id_view(
    view: DagMlBytesView,
    error_out: *mut DagMlString,
    label: &str,
) -> Result<RunId, DagMlStatusCode> {
    let raw = parse_utf8_view(view, error_out, label)?;
    RunId::new(raw).map_err(|error| validation_error(error_out, error))
}

unsafe fn parse_bundle_id_view(
    view: DagMlBytesView,
    error_out: *mut DagMlString,
    label: &str,
) -> Result<BundleId, DagMlStatusCode> {
    let raw = parse_utf8_view(view, error_out, label)?;
    BundleId::new(raw).map_err(|error| validation_error(error_out, error))
}

/// One distinct owning controller `user_data` held in escrow: the raw pointer
/// and the `destroy` callback that must run for it exactly once.
struct EscrowedOwner {
    user_data: *mut c_void,
    destroy: unsafe extern "C" fn(*mut c_void),
}

/// Transactional RAII escrow over every *distinct* owning controller `user_data`
/// in an accepted bindings slice.
///
/// Constructing it is the ownership-transfer boundary: from that point the call
/// owns each distinct owning `user_data` and this guard destroys each exactly
/// once when dropped (any early return, including a panic unwinding through the
/// builder), unless a successfully built `CAbiRuntimeController` wrapper has
/// `disarm`ed it — the wrapper's own `Drop` then destroys it instead. Owners are
/// deduplicated by address solely so a rejected alias is destroyed exactly once;
/// any repeated address involving an owner is refused. Borrowed vtables (ABI
/// below the owned version, or a null `destroy`) are never recorded or destroyed.
struct OwningControllerEscrow {
    pending: BTreeMap<usize, EscrowedOwner>,
    null_pending: std::collections::VecDeque<EscrowedOwner>,
}

impl OwningControllerEscrow {
    /// Record every distinct owning `user_data` in `bindings`. Returns the escrow
    /// plus whether an address is shared by multiple bindings and at least one
    /// of them owns it. Such borrowed/owned or owned/owned aliasing could make one
    /// wrapper use the address after another wrapper destroyed it.
    fn from_bindings(bindings: &[DagMlControllerBinding]) -> (Self, bool) {
        let mut pending = BTreeMap::new();
        let mut null_pending = std::collections::VecDeque::new();
        let mut ownership_by_address = BTreeMap::<usize, bool>::new();
        let mut aliased_owner = false;
        for binding in bindings {
            let user_data = binding.vtable.user_data;
            let address = user_data as usize;
            let owning = binding.vtable.abi_version >= DAG_ML_CONTROLLER_VTABLE_OWNED_ABI_VERSION
                && binding.vtable.destroy.is_some();
            if user_data.is_null() {
                if let Some(destroy) = binding.vtable.destroy.filter(|_| owning) {
                    null_pending.push_back(EscrowedOwner { user_data, destroy });
                }
                continue;
            }
            match ownership_by_address.entry(address) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(owning);
                }
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    if *entry.get() || owning {
                        aliased_owner = true;
                    }
                    *entry.get_mut() |= owning;
                }
            }
            if owning {
                let destroy = binding
                    .vtable
                    .destroy
                    .expect("owning controller vtable has destroy");
                pending
                    .entry(address)
                    .or_insert(EscrowedOwner { user_data, destroy });
            }
        }
        (
            Self {
                pending,
                null_pending,
            },
            aliased_owner,
        )
    }

    /// Hand a `user_data` over to the wrapper that now owns it, so this escrow no
    /// longer destroys it. A no-op for pointers it never held (borrowed vtables).
    fn disarm(&mut self, user_data: *mut c_void) {
        if user_data.is_null() {
            self.null_pending.pop_front();
        } else {
            self.pending.remove(&(user_data as usize));
        }
    }
}

impl Drop for OwningControllerEscrow {
    fn drop(&mut self) {
        for owner in std::mem::take(&mut self.pending)
            .into_values()
            .chain(self.null_pending.drain(..))
        {
            unsafe { (owner.destroy)(owner.user_data) };
        }
    }
}

/// Build a controller registry that takes ownership of every *distinct* owning
/// `user_data` in the bindings slice and consumes each exactly once on every
/// return.
///
/// If the pointer/count contract itself is invalid (`count > 0` with a null
/// pointer) the slice cannot be read and the caller retains ownership of every
/// binding — nothing is escrowed or destroyed. Otherwise an
/// [`OwningControllerEscrow`] takes ownership up front: any repeated address
/// involving an owning `user_data` is refused before any wrapper or callback
/// (the escrow still destroys each distinct owner once); an invalid controller id, an invalid
/// vtable, or a later failing binding leaves its (and every not-yet-built
/// binding's) owner to the escrow; a successfully built wrapper `disarm`s its
/// owner and thereafter owns the destroy. Borrowed vtables are never destroyed.
unsafe fn build_training_controller_registry(
    controller_bindings: *const DagMlControllerBinding,
    controller_binding_count: usize,
    error_out: *mut DagMlString,
) -> Result<RuntimeControllerRegistry, DagMlStatusCode> {
    if controller_binding_count > 0 && controller_bindings.is_null() {
        // The slice is unreadable: the caller still owns every binding it meant
        // to pass, so we must not fabricate or drop any owner here.
        set_error(error_out, "controller bindings pointer is null");
        return Err(DagMlStatusCode::INVALID_ARGUMENT);
    }
    let bindings = if controller_binding_count == 0 {
        &[][..]
    } else {
        slice::from_raw_parts(controller_bindings, controller_binding_count)
    };

    // Ownership-transfer boundary: `escrow` now owns every distinct owning
    // `user_data` and destroys each exactly once on any early return below.
    let (mut escrow, aliased_owner) = OwningControllerEscrow::from_bindings(bindings);
    if aliased_owner {
        set_error(
            error_out,
            "controller bindings alias a user_data address involving an owning vtable; refusing a configuration that could use-after-free or double-destroy",
        );
        return Err(DagMlStatusCode::VALIDATION_ERROR);
    }

    let mut registry = RuntimeControllerRegistry::new();
    for binding in bindings {
        let owning = binding.vtable.abi_version >= DAG_ML_CONTROLLER_VTABLE_OWNED_ABI_VERSION
            && binding.vtable.destroy.is_some();
        if binding.vtable.release.is_none() {
            return Err(validation_error(
                error_out,
                DagMlError::RuntimeValidation(
                    "native training controller vtable is missing release callback".to_string(),
                ),
            ));
        }
        let controller_id =
            parse_controller_id_view(binding.controller_id, error_out, "controller id")?;
        let controller = CAbiRuntimeController::new(controller_id, binding.vtable)
            .map_err(|error| validation_error(error_out, error))?;
        // The wrapper now owns this owning vtable — its `Drop` destroys the
        // `user_data`, whether it is registered or dropped by a failed
        // `register`. Hand the pointer over so the escrow no longer holds it.
        if owning {
            escrow.disarm(binding.vtable.user_data);
        }
        registry
            .register(Box::new(controller))
            .map_err(|error| validation_error(error_out, error))?;
    }
    // Every owning `user_data` was transferred to a wrapper; the escrow is empty.
    Ok(registry)
}

unsafe fn clear_error(error_out: *mut DagMlString) {
    if !error_out.is_null() {
        *error_out = DagMlString::default();
    }
}

unsafe fn clear_owned_bytes(out_json: *mut DagMlOwnedBytes) {
    if !out_json.is_null() {
        *out_json = DagMlOwnedBytes::default();
    }
}

unsafe fn clear_f64_tensor(out_tensor: *mut DagMlF64Tensor) {
    if !out_tensor.is_null() {
        *out_tensor = DagMlF64Tensor::default();
    }
}

unsafe fn clear_f64_columnar_tensor(out_tensor: *mut DagMlF64ColumnarTensor) {
    if !out_tensor.is_null() {
        *out_tensor = DagMlF64ColumnarTensor::default();
    }
}

unsafe fn clear_f32_tensor(out_tensor: *mut DagMlF32Tensor) {
    if !out_tensor.is_null() {
        *out_tensor = DagMlF32Tensor::default();
    }
}

unsafe fn clear_f32_columnar_tensor(out_tensor: *mut DagMlF32ColumnarTensor) {
    if !out_tensor.is_null() {
        *out_tensor = DagMlF32ColumnarTensor::default();
    }
}

/// Numeric ADR-11 code for generic C ABI boundary/argument errors that do not
/// originate from a `DagMlError` (null pointers, malformed UTF-8, JSON parse
/// failures): validation category (0), reserved C-ABI code id `0xFFFF`.
const C_ABI_ARGUMENT_ERROR_CODE: u32 = 0x0000_FFFF;

/// Build a structured descriptor for a plain boundary `message`, so the
/// thread-local last-error stays valid JSON and carries a stable taxonomy.
fn c_abi_argument_descriptor(message: &str) -> String {
    serde_json::json!({
        "category": "validation",
        "code": "c_abi_argument",
        "severity": "error",
        "message": message,
        "remediation_hint": "Pass valid, non-null arguments that satisfy the C ABI contract.",
        "context": {"detail": message},
    })
    .to_string()
}

/// Write `message` into `error_out` (no-op when null). Does not touch the
/// thread-local last-error buffer; callers record that separately so structured
/// and boundary errors store the correct descriptor.
unsafe fn write_error_string(error_out: *mut DagMlString, message: String) {
    if error_out.is_null() {
        return;
    }
    let sanitized = message.replace('\0', "\\0");
    let c_string = CString::new(sanitized).expect("nul bytes were sanitized");
    let len = c_string.as_bytes().len();
    *error_out = DagMlString {
        ptr: c_string.into_raw(),
        len,
    };
}

/// Record a plain boundary error: update the thread-local last-error with a
/// generic descriptor and write the message to `error_out`. The thread-local is
/// updated even when `error_out` is null so `dagml_last_error_*` stay accurate.
unsafe fn set_error(error_out: *mut DagMlString, message: impl Into<String>) {
    let message = message.into();
    store_last_error(
        &c_abi_argument_descriptor(&message),
        C_ABI_ARGUMENT_ERROR_CODE,
    );
    write_error_string(error_out, message);
}

unsafe fn validate_json<T>(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
    label: &str,
    validate: impl FnOnce(&T) -> dag_ml_core::Result<()>,
) -> DagMlStatusCode
where
    T: DeserializeOwned + Serialize,
{
    clear_error(error_out);
    let value = match parse_json_ptr::<T>(json_ptr, json_len, error_out, label) {
        Ok(value) => value,
        Err(status) => return status,
    };
    match validate(&value) {
        Ok(()) => DagMlStatusCode::OK,
        Err(error) => validation_error(error_out, error),
    }
}

unsafe fn parse_json_ptr<T>(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
    label: &str,
) -> Result<T, DagMlStatusCode>
where
    T: DeserializeOwned + Serialize,
{
    if json_ptr.is_null() {
        set_error(error_out, format!("{label} json pointer is null"));
        return Err(DagMlStatusCode::INVALID_ARGUMENT);
    }
    let bytes = slice::from_raw_parts(json_ptr, json_len);
    let json = std::str::from_utf8(bytes).map_err(|error| {
        set_error(error_out, format!("failed to parse {label} UTF-8: {error}"));
        DagMlStatusCode::VALIDATION_ERROR
    })?;
    dag_ml_core::deserialize_external_contract(json, label, DagMlError::RuntimeValidation)
        .map_err(|error| validation_error(error_out, error))
}

/// Parse one public object-only JSON contract through its dedicated core
/// boundary reader. Unlike bare serde deserialization, these readers reject the
/// positional sequence representation that derive-generated struct visitors
/// accept internally.
unsafe fn parse_external_contract_ptr<T>(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
    label: &str,
    parse: impl FnOnce(&str) -> dag_ml_core::Result<T>,
) -> Result<T, DagMlStatusCode> {
    if json_ptr.is_null() {
        set_error(error_out, format!("{label} json pointer is null"));
        return Err(DagMlStatusCode::INVALID_ARGUMENT);
    }
    let bytes = slice::from_raw_parts(json_ptr, json_len);
    let json = std::str::from_utf8(bytes).map_err(|error| {
        set_error(error_out, format!("failed to parse {label} UTF-8: {error}"));
        DagMlStatusCode::VALIDATION_ERROR
    })?;
    parse(json).map_err(|error| validation_error(error_out, error))
}

unsafe fn parse_pipeline_dsl_ptr(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
) -> Result<PipelineDslSpec, DagMlStatusCode> {
    if json_ptr.is_null() {
        set_error(error_out, "pipeline DSL json pointer is null".to_string());
        return Err(DagMlStatusCode::INVALID_ARGUMENT);
    }
    let json = slice::from_raw_parts(json_ptr, json_len);
    // `parse_pipeline_dsl_json` returns a real `DagMlError` (e.g. GraphValidation);
    // emit its true descriptor/code rather than the generic c_abi_argument.
    parse_pipeline_dsl_json(json).map_err(|error| validation_error(error_out, error))
}

unsafe fn parse_optional_json_ptr<T>(
    json_ptr: *const u8,
    json_len: usize,
    error_out: *mut DagMlString,
    label: &str,
) -> Result<Option<T>, DagMlStatusCode>
where
    T: DeserializeOwned + Serialize,
{
    if json_len == 0 {
        return Ok(None);
    }
    parse_json_ptr::<T>(json_ptr, json_len, error_out, label).map(Some)
}

unsafe fn select_validated_prediction_cache_payload(
    bundle_ptr: *const u8,
    bundle_len: usize,
    payload_ptr: *const u8,
    payload_len: usize,
    requirement_key: DagMlBytesView,
    error_out: *mut DagMlString,
) -> Result<(BundlePredictionCachePayloadSet, usize), DagMlStatusCode> {
    let bundle = parse_external_contract_ptr(
        bundle_ptr,
        bundle_len,
        error_out,
        "bundle",
        ExecutionBundle::from_json,
    )?;
    let payload_set = parse_json_ptr::<BundlePredictionCachePayloadSet>(
        payload_ptr,
        payload_len,
        error_out,
        "prediction cache payload set",
    )?;
    if let Err(error) = payload_set.validate_against_bundle(&bundle) {
        return Err(validation_error(error_out, error));
    }
    let requirement_key = parse_utf8_view(requirement_key, error_out, "requirement key")?;
    if requirement_key.trim().is_empty() {
        set_error(error_out, "requirement key is empty");
        return Err(DagMlStatusCode::VALIDATION_ERROR);
    }
    let payload_index = match payload_set
        .caches
        .iter()
        .position(|payload| payload.requirement_key == requirement_key)
    {
        Some(payload_index) => payload_index,
        None => {
            set_error(
                error_out,
                format!(
                    "prediction cache payload set for bundle `{}` has no requirement `{}`",
                    payload_set.bundle_id, requirement_key
                ),
            );
            return Err(DagMlStatusCode::VALIDATION_ERROR);
        }
    };
    Ok((payload_set, payload_index))
}

unsafe fn write_owned_json<T>(
    out_json: *mut DagMlOwnedBytes,
    error_out: *mut DagMlString,
    value: &T,
) -> DagMlStatusCode
where
    T: Serialize,
{
    if out_json.is_null() {
        set_error(error_out, "output JSON pointer is null");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    match serde_json::to_vec(value) {
        Ok(mut data) => {
            let owned = DagMlOwnedBytes {
                ptr: data.as_mut_ptr(),
                len: data.len(),
                capacity: data.capacity(),
            };
            std::mem::forget(data);
            *out_json = owned;
            DagMlStatusCode::OK
        }
        Err(error) => {
            set_error(
                error_out,
                format!("failed to serialize output JSON: {error}"),
            );
            DagMlStatusCode::VALIDATION_ERROR
        }
    }
}

unsafe fn write_owned_vec(out_json: *mut DagMlOwnedBytes, mut data: Vec<u8>) {
    let owned = DagMlOwnedBytes {
        ptr: data.as_mut_ptr(),
        len: data.len(),
        capacity: data.capacity(),
    };
    std::mem::forget(data);
    *out_json = owned;
}

unsafe fn write_f64_tensor(
    out_tensor: *mut DagMlF64Tensor,
    error_out: *mut DagMlString,
    mut values: Vec<f64>,
    rows: usize,
    cols: usize,
) -> DagMlStatusCode {
    if out_tensor.is_null() {
        set_error(error_out, "output F64 tensor pointer is null");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let expected_len = match rows.checked_mul(cols) {
        Some(expected_len) => expected_len,
        None => {
            set_error(error_out, "F64 tensor shape overflows usize");
            return DagMlStatusCode::VALIDATION_ERROR;
        }
    };
    if values.len() != expected_len {
        set_error(
            error_out,
            format!(
                "F64 tensor has {} value(s), expected {} for shape {}x{}",
                values.len(),
                expected_len,
                rows,
                cols
            ),
        );
        return DagMlStatusCode::VALIDATION_ERROR;
    }
    let tensor = DagMlF64Tensor {
        ptr: values.as_mut_ptr(),
        len: values.len(),
        capacity: values.capacity(),
        rows,
        cols,
    };
    std::mem::forget(values);
    *out_tensor = tensor;
    DagMlStatusCode::OK
}

unsafe fn write_f64_columnar_tensor(
    out_tensor: *mut DagMlF64ColumnarTensor,
    error_out: *mut DagMlString,
    mut values: Vec<f64>,
    rows: usize,
    cols: usize,
) -> DagMlStatusCode {
    if out_tensor.is_null() {
        set_error(error_out, "output columnar F64 tensor pointer is null");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let expected_len = match rows.checked_mul(cols) {
        Some(expected_len) => expected_len,
        None => {
            set_error(error_out, "columnar F64 tensor shape overflows usize");
            return DagMlStatusCode::VALIDATION_ERROR;
        }
    };
    if values.len() != expected_len {
        set_error(
            error_out,
            format!(
                "columnar F64 tensor has {} value(s), expected {} for shape {}x{}",
                values.len(),
                expected_len,
                rows,
                cols
            ),
        );
        return DagMlStatusCode::VALIDATION_ERROR;
    }
    let tensor = DagMlF64ColumnarTensor {
        ptr: values.as_mut_ptr(),
        len: values.len(),
        capacity: values.capacity(),
        rows,
        cols,
    };
    std::mem::forget(values);
    *out_tensor = tensor;
    DagMlStatusCode::OK
}

fn flatten_f64_rows(
    label: &str,
    producer_node: &str,
    rows: &[Vec<f64>],
    width: usize,
) -> dag_ml_core::Result<Vec<f64>> {
    let expected_len = rows.len().checked_mul(width).ok_or_else(|| {
        DagMlError::RuntimeValidation(format!(
            "{label} for producer `{producer_node}` shape overflows usize"
        ))
    })?;
    let mut values = Vec::with_capacity(expected_len);
    for row in rows {
        if row.len() != width {
            return Err(DagMlError::RuntimeValidation(format!(
                "{label} for producer `{producer_node}` has ragged rows"
            )));
        }
        for value in row {
            if !value.is_finite() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "{label} for producer `{producer_node}` contains non-finite value"
                )));
            }
            values.push(*value);
        }
    }
    Ok(values)
}

unsafe fn write_f32_tensor(
    out_tensor: *mut DagMlF32Tensor,
    error_out: *mut DagMlString,
    mut values: Vec<f32>,
    rows: usize,
    cols: usize,
) -> DagMlStatusCode {
    if out_tensor.is_null() {
        set_error(error_out, "output F32 tensor pointer is null");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let expected_len = match rows.checked_mul(cols) {
        Some(expected_len) => expected_len,
        None => {
            set_error(error_out, "F32 tensor shape overflows usize");
            return DagMlStatusCode::VALIDATION_ERROR;
        }
    };
    if values.len() != expected_len {
        set_error(
            error_out,
            format!(
                "F32 tensor has {} value(s), expected {} for shape {}x{}",
                values.len(),
                expected_len,
                rows,
                cols
            ),
        );
        return DagMlStatusCode::VALIDATION_ERROR;
    }
    let tensor = DagMlF32Tensor {
        ptr: values.as_mut_ptr(),
        len: values.len(),
        capacity: values.capacity(),
        rows,
        cols,
    };
    std::mem::forget(values);
    *out_tensor = tensor;
    DagMlStatusCode::OK
}

unsafe fn write_f32_columnar_tensor(
    out_tensor: *mut DagMlF32ColumnarTensor,
    error_out: *mut DagMlString,
    mut values: Vec<f32>,
    rows: usize,
    cols: usize,
) -> DagMlStatusCode {
    if out_tensor.is_null() {
        set_error(error_out, "output columnar F32 tensor pointer is null");
        return DagMlStatusCode::INVALID_ARGUMENT;
    }
    let expected_len = match rows.checked_mul(cols) {
        Some(expected_len) => expected_len,
        None => {
            set_error(error_out, "columnar F32 tensor shape overflows usize");
            return DagMlStatusCode::VALIDATION_ERROR;
        }
    };
    if values.len() != expected_len {
        set_error(
            error_out,
            format!(
                "columnar F32 tensor has {} value(s), expected {} for shape {}x{}",
                values.len(),
                expected_len,
                rows,
                cols
            ),
        );
        return DagMlStatusCode::VALIDATION_ERROR;
    }
    let tensor = DagMlF32ColumnarTensor {
        ptr: values.as_mut_ptr(),
        len: values.len(),
        capacity: values.capacity(),
        rows,
        cols,
    };
    std::mem::forget(values);
    *out_tensor = tensor;
    DagMlStatusCode::OK
}

/// Cast already-validated f64 prediction values to f32 with finite-cast
/// rejection. Mirrors the dag-ml-data tensor-to-f32 policy: subnormal results
/// are passed through (consumers on hardware with flush-to-zero must handle
/// that themselves), but overflow to infinity is rejected so downstream
/// consumers cannot silently process garbage.
fn cast_f64_to_f32(
    label: &str,
    producer_node: &str,
    values: Vec<f64>,
) -> dag_ml_core::Result<Vec<f32>> {
    let mut casted = Vec::with_capacity(values.len());
    for (idx, value) in values.iter().enumerate() {
        let cast = *value as f32;
        if cast.is_finite() {
            casted.push(cast);
        } else {
            return Err(DagMlError::RuntimeValidation(format!(
                "{label} for producer `{producer_node}` value at index {idx} ({value}) does not round-trip into a finite f32"
            )));
        }
    }
    Ok(casted)
}

#[derive(Serialize)]
struct PredictionCacheTensorMetadata {
    schema_version: u32,
    requirement_key: String,
    cache_id: String,
    prediction_level: PredictionLevel,
    block_count: usize,
    row_count: usize,
    rows: usize,
    cols: usize,
    target_names: Vec<String>,
    blocks: Vec<PredictionCacheTensorBlockMetadata>,
}

#[derive(Serialize)]
struct PredictionCacheTensorBlockMetadata {
    block_index: usize,
    prediction_id: Option<String>,
    fold_id: Option<String>,
    row_offset: usize,
    row_count: usize,
    sample_ids: Vec<SampleId>,
    unit_ids: Vec<PredictionUnitId>,
}

#[derive(Serialize)]
struct PredictionCacheColumnarTensorMetadata {
    schema_version: u32,
    requirement_key: String,
    cache_id: String,
    prediction_level: PredictionLevel,
    block_count: usize,
    row_count: usize,
    rows: usize,
    cols: usize,
    layout: &'static str,
    target_names: Vec<String>,
    column_offsets: Vec<usize>,
    blocks: Vec<PredictionCacheTensorBlockMetadata>,
}

fn prediction_cache_payload_to_f64_tensor(
    payload: &BundlePredictionCachePayload,
) -> dag_ml_core::Result<(Vec<f64>, PredictionCacheTensorMetadata)> {
    payload.validate()?;
    match payload.prediction_level {
        PredictionLevel::Observation => Err(DagMlError::RuntimeValidation(format!(
            "prediction cache payload `{}` cannot export observation-level tensors",
            payload.cache_id
        ))),
        PredictionLevel::Sample => sample_prediction_cache_payload_to_f64_tensor(payload),
        PredictionLevel::Target | PredictionLevel::Group => {
            aggregated_prediction_cache_payload_to_f64_tensor(payload)
        }
    }
}

fn prediction_cache_payload_to_f64_columnar_tensor(
    payload: &BundlePredictionCachePayload,
) -> dag_ml_core::Result<(Vec<f64>, PredictionCacheColumnarTensorMetadata)> {
    let (row_major_values, metadata) = prediction_cache_payload_to_f64_tensor(payload)?;
    let values =
        row_major_f64_to_column_major_f64(&row_major_values, metadata.rows, metadata.cols)?;
    let column_offsets = (0..metadata.cols)
        .map(|column| column * metadata.rows)
        .collect::<Vec<_>>();
    let metadata = PredictionCacheColumnarTensorMetadata {
        schema_version: DAG_ML_PREDICTION_CACHE_COLUMNAR_TENSOR_METADATA_SCHEMA_VERSION,
        requirement_key: metadata.requirement_key,
        cache_id: metadata.cache_id,
        prediction_level: metadata.prediction_level,
        block_count: metadata.block_count,
        row_count: metadata.row_count,
        rows: metadata.rows,
        cols: metadata.cols,
        layout: "column_major_f64",
        target_names: metadata.target_names,
        column_offsets,
        blocks: metadata.blocks,
    };
    Ok((values, metadata))
}

fn row_major_f64_to_column_major_f64(
    row_major_values: &[f64],
    rows: usize,
    cols: usize,
) -> dag_ml_core::Result<Vec<f64>> {
    let expected_len = rows.checked_mul(cols).ok_or_else(|| {
        DagMlError::RuntimeValidation("prediction cache tensor shape overflows usize".to_string())
    })?;
    if row_major_values.len() != expected_len {
        return Err(DagMlError::RuntimeValidation(format!(
            "prediction cache row-major tensor has {} value(s), expected {} for shape {}x{}",
            row_major_values.len(),
            expected_len,
            rows,
            cols
        )));
    }
    let mut column_major_values = Vec::with_capacity(expected_len);
    for column in 0..cols {
        for row in 0..rows {
            column_major_values.push(row_major_values[row * cols + column]);
        }
    }
    Ok(column_major_values)
}

fn sample_prediction_cache_payload_to_f64_tensor(
    payload: &BundlePredictionCachePayload,
) -> dag_ml_core::Result<(Vec<f64>, PredictionCacheTensorMetadata)> {
    let mut values = Vec::new();
    let mut blocks = Vec::with_capacity(payload.blocks.len());
    let mut width = None;
    let mut target_names = None::<Vec<String>>;
    let mut row_offset = 0usize;
    for (block_index, block) in payload.blocks.iter().enumerate() {
        let block_width = block.validate_shape()?;
        ensure_prediction_tensor_width(
            payload,
            &mut width,
            &mut target_names,
            block_width,
            &block.target_names,
        )?;
        let flattened = flatten_f64_rows(
            "prediction cache sample block",
            block.producer_node.as_str(),
            &block.values,
            block_width,
        )?;
        values.extend(flattened);
        let row_count = block.sample_ids.len();
        blocks.push(PredictionCacheTensorBlockMetadata {
            block_index,
            prediction_id: block.prediction_id.clone(),
            fold_id: block.fold_id.as_ref().map(ToString::to_string),
            row_offset,
            row_count,
            sample_ids: block.sample_ids.clone(),
            unit_ids: Vec::new(),
        });
        row_offset += row_count;
    }
    let cols = width.unwrap_or(0);
    build_prediction_cache_tensor_metadata(payload, row_offset, cols, target_names, blocks)
        .map(|metadata| (values, metadata))
}

fn aggregated_prediction_cache_payload_to_f64_tensor(
    payload: &BundlePredictionCachePayload,
) -> dag_ml_core::Result<(Vec<f64>, PredictionCacheTensorMetadata)> {
    let mut values = Vec::new();
    let mut blocks = Vec::with_capacity(payload.aggregated_blocks.len());
    let mut width = None;
    let mut target_names = None::<Vec<String>>;
    let mut row_offset = 0usize;
    for (block_index, block) in payload.aggregated_blocks.iter().enumerate() {
        let block_width = block.validate_shape()?;
        ensure_prediction_tensor_width(
            payload,
            &mut width,
            &mut target_names,
            block_width,
            &block.target_names,
        )?;
        let flattened = flatten_f64_rows(
            "prediction cache aggregated block",
            block.producer_node.as_str(),
            &block.values,
            block_width,
        )?;
        values.extend(flattened);
        let row_count = block.unit_ids.len();
        blocks.push(PredictionCacheTensorBlockMetadata {
            block_index,
            prediction_id: block.prediction_id.clone(),
            fold_id: block.fold_id.as_ref().map(ToString::to_string),
            row_offset,
            row_count,
            sample_ids: Vec::new(),
            unit_ids: block.unit_ids.clone(),
        });
        row_offset += row_count;
    }
    let cols = width.unwrap_or(0);
    build_prediction_cache_tensor_metadata(payload, row_offset, cols, target_names, blocks)
        .map(|metadata| (values, metadata))
}

fn ensure_prediction_tensor_width(
    payload: &BundlePredictionCachePayload,
    width: &mut Option<usize>,
    target_names: &mut Option<Vec<String>>,
    block_width: usize,
    block_target_names: &[String],
) -> dag_ml_core::Result<()> {
    match width {
        Some(width) if *width != block_width => {
            return Err(DagMlError::RuntimeValidation(format!(
                "prediction cache payload `{}` has mixed prediction widths",
                payload.cache_id
            )));
        }
        Some(_) => {}
        None => {
            *width = Some(block_width);
            *target_names = Some(block_target_names.to_vec());
            return Ok(());
        }
    }
    if target_names.as_deref().unwrap_or(&[]) != block_target_names {
        return Err(DagMlError::RuntimeValidation(format!(
            "prediction cache payload `{}` has mixed target names",
            payload.cache_id
        )));
    }
    Ok(())
}

fn build_prediction_cache_tensor_metadata(
    payload: &BundlePredictionCachePayload,
    rows: usize,
    cols: usize,
    target_names: Option<Vec<String>>,
    blocks: Vec<PredictionCacheTensorBlockMetadata>,
) -> dag_ml_core::Result<PredictionCacheTensorMetadata> {
    if rows != payload.row_count {
        return Err(DagMlError::RuntimeValidation(format!(
            "prediction cache payload `{}` tensor row count {} does not match payload row count {}",
            payload.cache_id, rows, payload.row_count
        )));
    }
    if cols == 0 {
        return Err(DagMlError::RuntimeValidation(format!(
            "prediction cache payload `{}` tensor has zero width",
            payload.cache_id
        )));
    }
    Ok(PredictionCacheTensorMetadata {
        schema_version: DAG_ML_PREDICTION_CACHE_TENSOR_METADATA_SCHEMA_VERSION,
        requirement_key: payload.requirement_key.clone(),
        cache_id: payload.cache_id.clone(),
        prediction_level: payload.prediction_level,
        block_count: payload.block_count,
        row_count: payload.row_count,
        rows,
        cols,
        target_names: target_names.unwrap_or_default(),
        blocks,
    })
}

unsafe fn validation_error(error_out: *mut DagMlString, error: DagMlError) -> DagMlStatusCode {
    set_structured_error(error_out, &error);
    DagMlStatusCode::VALIDATION_ERROR
}

unsafe fn set_structured_error(error_out: *mut DagMlString, error: &DagMlError) {
    let payload = error
        .descriptor_json()
        .unwrap_or_else(|_| error.to_string());
    store_last_error(&payload, error.error_code());
    write_error_string(error_out, payload);
}

unsafe fn parse_controller_id_view(
    view: DagMlBytesView,
    error_out: *mut DagMlString,
    label: &str,
) -> Result<ControllerId, DagMlStatusCode> {
    let raw = parse_utf8_view(view, error_out, label)?;
    ControllerId::new(raw).map_err(|error| validation_error(error_out, error))
}

unsafe fn parse_utf8_view(
    view: DagMlBytesView,
    error_out: *mut DagMlString,
    label: &str,
) -> Result<String, DagMlStatusCode> {
    if view.ptr.is_null() {
        set_error(error_out, format!("{label} pointer is null"));
        return Err(DagMlStatusCode::INVALID_ARGUMENT);
    }
    let bytes = slice::from_raw_parts(view.ptr, view.len);
    let raw = std::str::from_utf8(bytes).map_err(|error| {
        set_error(error_out, format!("{label} is not valid UTF-8: {error}"));
        DagMlStatusCode::VALIDATION_ERROR
    })?;
    Ok(raw.to_string())
}

unsafe fn build_controller_registry(
    controller_bindings: *const DagMlControllerBinding,
    controller_binding_count: usize,
    error_out: *mut DagMlString,
) -> Result<RuntimeControllerRegistry, DagMlStatusCode> {
    if controller_binding_count > 0 && controller_bindings.is_null() {
        set_error(error_out, "controller bindings pointer is null");
        return Err(DagMlStatusCode::INVALID_ARGUMENT);
    }
    let mut registry = RuntimeControllerRegistry::new();
    let bindings = if controller_binding_count == 0 {
        &[][..]
    } else {
        slice::from_raw_parts(controller_bindings, controller_binding_count)
    };
    if bindings.iter().any(|binding| {
        binding.vtable.abi_version >= DAG_ML_CONTROLLER_VTABLE_OWNED_ABI_VERSION
            && binding.vtable.destroy.is_some()
    }) {
        set_error(error_out, "replay and initial-refit require borrowed controller vtables; caller retains ownership");
        return Err(DagMlStatusCode::INVALID_ARGUMENT);
    }
    for binding in bindings {
        let controller_id =
            parse_controller_id_view(binding.controller_id, error_out, "controller id")?;
        let controller = CAbiRuntimeController::new(controller_id, binding.vtable)
            .map_err(|error| validation_error(error_out, error))?;
        registry
            .register(Box::new(controller))
            .map_err(|error| validation_error(error_out, error))?;
    }
    Ok(registry)
}

pub struct CAbiRuntimeDataProvider {
    vtable: DagMlDataVTable,
    dataset: DagMlHandle,
    owner_controller: ControllerId,
    live_handles: Mutex<Vec<DagMlHandle>>,
}

impl CAbiRuntimeDataProvider {
    pub fn new(
        owner_controller: ControllerId,
        dataset: DagMlHandle,
        vtable: DagMlDataVTable,
    ) -> dag_ml_core::Result<Self> {
        if !(DAG_ML_DATA_PROVIDER_VTABLE_ABI_VERSION
            ..=DAG_ML_DATA_PROVIDER_VIEW_REQUEST_ABI_VERSION)
            .contains(&vtable.abi_version)
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "data provider ABI version {} is unsupported",
                vtable.abi_version
            )));
        }
        if vtable.materialize.is_none() {
            return Err(DagMlError::RuntimeValidation(
                "data provider vtable is missing materialize".to_string(),
            ));
        }
        if vtable.make_view.is_none() {
            return Err(DagMlError::RuntimeValidation(
                "data provider vtable is missing make_view".to_string(),
            ));
        }
        Ok(Self {
            vtable,
            dataset,
            owner_controller,
            live_handles: Mutex::new(Vec::new()),
        })
    }
}

impl Drop for CAbiRuntimeDataProvider {
    fn drop(&mut self) {
        if let Some(release) = self.vtable.release {
            let handles = self
                .live_handles
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for handle in handles.iter().rev() {
                unsafe { release(self.vtable.user_data, *handle) };
            }
            handles.clear();
        }
    }
}

impl RuntimeDataProvider for CAbiRuntimeDataProvider {
    fn materialize(&self, request: &DataMaterializationRequest) -> dag_ml_core::Result<HandleRef> {
        let materialize = self.vtable.materialize.ok_or_else(|| {
            DagMlError::RuntimeValidation("data provider vtable is missing materialize".to_string())
        })?;
        let request_json = serde_json::to_vec(&CAbiDataMaterializationJson::from(request))
            .map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "failed to serialize data materialization request: {error}"
                ))
            })?;
        let mut out_handle = 0;
        let status = unsafe {
            materialize(
                self.vtable.user_data,
                self.dataset,
                bytes_view(&request_json),
                &mut out_handle,
            )
        };
        data_provider_status(status, "materialize")?;
        if out_handle == 0 {
            return Err(DagMlError::RuntimeValidation(
                "data provider materialize returned empty handle".to_string(),
            ));
        }
        self.live_handles
            .lock()
            .map_err(|_| {
                DagMlError::RuntimeValidation(
                    "data provider handle registry is poisoned".to_string(),
                )
            })?
            .push(out_handle);
        Ok(HandleRef {
            handle: out_handle,
            kind: HandleKind::Data,
            owner_controller: self.owner_controller.clone(),
        })
    }

    fn make_view(&self, request: &DataViewRequest) -> dag_ml_core::Result<HandleRef> {
        let make_view = self.vtable.make_view.ok_or_else(|| {
            DagMlError::RuntimeValidation("data provider vtable is missing make_view".to_string())
        })?;
        if request.data_handle.kind != HandleKind::Data {
            return Err(DagMlError::RuntimeValidation(format!(
                "data provider make_view received non-data parent handle for `{}` on `{}`",
                request.input_name, request.node_id
            )));
        }
        let payload_json = if self.vtable.abi_version
            >= DAG_ML_DATA_PROVIDER_VIEW_REQUEST_ABI_VERSION
        {
            serde_json::to_vec(request)
        } else {
            serde_json::to_vec(&request.view)
        }
        .map_err(|error| {
            DagMlError::RuntimeValidation(format!("failed to serialize data view request: {error}"))
        })?;
        let mut out_view = 0;
        let status = unsafe {
            make_view(
                self.vtable.user_data,
                request.data_handle.handle,
                bytes_view(&payload_json),
                &mut out_view,
            )
        };
        data_provider_status(status, "make_view")?;
        if out_view == 0 {
            return Err(DagMlError::RuntimeValidation(
                "data provider make_view returned empty handle".to_string(),
            ));
        }
        self.live_handles
            .lock()
            .map_err(|_| {
                DagMlError::RuntimeValidation(
                    "data provider handle registry is poisoned".to_string(),
                )
            })?
            .push(out_view);
        Ok(HandleRef {
            handle: out_view,
            kind: HandleKind::DataView,
            owner_controller: self.owner_controller.clone(),
        })
    }
}

pub struct CAbiRuntimeController {
    id: ControllerId,
    vtable: DagMlControllerVTable,
    live_handles: Mutex<Vec<DagMlHandle>>,
}

// The C ABI controller is an opaque host callback table. dag-ml only forwards
// immutable task JSON and release calls through the supplied function pointers;
// host implementations are responsible for making `user_data` safe for any
// scheduler mode they opt into.
unsafe impl Send for CAbiRuntimeController {}
unsafe impl Sync for CAbiRuntimeController {}

impl CAbiRuntimeController {
    pub fn new(id: ControllerId, vtable: DagMlControllerVTable) -> dag_ml_core::Result<Self> {
        if vtable.abi_version < DAG_ML_CONTROLLER_VTABLE_BORROWED_ABI_VERSION {
            return Err(DagMlError::RuntimeValidation(format!(
                "controller ABI version {} is unsupported for generic invoke",
                vtable.abi_version
            )));
        }
        if vtable.invoke.is_none() {
            return Err(DagMlError::RuntimeValidation(
                "controller vtable is missing invoke".to_string(),
            ));
        }
        if vtable.release_bytes.is_none() {
            return Err(DagMlError::RuntimeValidation(
                "controller vtable is missing release_bytes".to_string(),
            ));
        }
        Ok(Self {
            id,
            vtable,
            live_handles: Mutex::new(Vec::new()),
        })
    }

    fn track_result_handles(&self, result: &NodeResult) -> dag_ml_core::Result<()> {
        if self.vtable.release.is_none() {
            // Legacy/generic replay controllers may expose borrowed handles.
            // Native training rejects this vtable shape during its registry
            // preflight, before constructing this wrapper.
            return Ok(());
        }
        let result_handles = result
            .outputs
            .values()
            .chain(result.artifact_handles.values())
            .filter(|handle| handle.owner_controller == self.id && handle.handle != 0)
            .map(|handle| handle.handle)
            .collect::<BTreeSet<_>>();
        if result_handles.is_empty() {
            return Ok(());
        }
        let mut handles = self.live_handles.lock().map_err(|_| {
            DagMlError::RuntimeValidation("controller handle registry is poisoned".to_string())
        })?;
        for handle in result_handles {
            if !handles.contains(&handle) {
                handles.push(handle);
            }
        }
        Ok(())
    }

    fn release_result_handles_immediately(&self, result: &NodeResult) {
        if let Some(release) = self.vtable.release {
            let mut released = BTreeSet::new();
            for handle in result
                .outputs
                .values()
                .chain(result.artifact_handles.values())
            {
                if handle.owner_controller == self.id
                    && handle.handle != 0
                    && !self
                        .live_handles
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .contains(&handle.handle)
                    && released.insert(handle.handle)
                {
                    unsafe { release(self.vtable.user_data, handle.handle) };
                }
            }
        }
    }

    fn invoke_json_task<ResultT>(
        &self,
        task_json: Vec<u8>,
        task_label: &str,
        result_label: &str,
    ) -> dag_ml_core::Result<ResultT>
    where
        ResultT: DeserializeOwned + Serialize,
    {
        let invoke = self.vtable.invoke.ok_or_else(|| {
            DagMlError::RuntimeValidation("controller vtable is missing invoke".to_string())
        })?;
        let release_bytes = self.vtable.release_bytes.ok_or_else(|| {
            DagMlError::RuntimeValidation("controller vtable is missing release_bytes".to_string())
        })?;
        let mut out_json = DagMlOwnedBytes::default();
        let status =
            unsafe { invoke(self.vtable.user_data, bytes_view(&task_json), &mut out_json) };
        if status != DagMlStatusCode::OK {
            let detail = unsafe { host_callback_error_detail(out_json) };
            if !out_json.ptr.is_null() {
                unsafe { release_bytes(self.vtable.user_data, out_json) };
            }
            controller_status(status, "invoke")
                .map_err(|error| DagMlError::RuntimeValidation(format!("{error}{detail}")))?;
        }
        if out_json.ptr.is_null() {
            return Err(DagMlError::RuntimeValidation(format!(
                "controller invoke returned null {result_label} JSON"
            )));
        }
        let data = unsafe { slice::from_raw_parts(out_json.ptr, out_json.len) }.to_vec();
        unsafe { release_bytes(self.vtable.user_data, out_json) };
        let raw = std::str::from_utf8(&data).map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "controller invoke returned invalid {result_label} JSON for {task_label}: {error}"
            ))
        })?;
        parse_typed_json(raw).map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "controller invoke returned non-strict {result_label} JSON for {task_label}: {error}"
            ))
        })?;
        dag_ml_core::deserialize_external_contract(raw, result_label, DagMlError::RuntimeValidation)
            .map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                "controller invoke returned invalid {result_label} JSON for {task_label}: {error}"
            ))
            })
    }
}

impl Drop for CAbiRuntimeController {
    fn drop(&mut self) {
        if let Some(release) = self.vtable.release {
            let handles = self
                .live_handles
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for handle in handles.iter().rev() {
                unsafe { release(self.vtable.user_data, *handle) };
            }
            handles.clear();
        }
        if self.vtable.abi_version >= DAG_ML_CONTROLLER_VTABLE_OWNED_ABI_VERSION {
            if let Some(destroy) = self.vtable.destroy {
                unsafe { destroy(self.vtable.user_data) };
            }
        }
    }
}

impl RuntimeController for CAbiRuntimeController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> dag_ml_core::Result<NodeResult> {
        let task_json = serde_json::to_vec(task).map_err(|error| {
            DagMlError::RuntimeValidation(format!("failed to serialize node task: {error}"))
        })?;
        let result = self.invoke_json_task::<NodeResult>(task_json, "node task", "node result")?;
        if let Err(error) = result.validate_for_task(task) {
            self.release_result_handles_immediately(&result);
            return Err(error);
        }
        self.track_result_handles(&result)?;
        Ok(result)
    }

    fn export_artifact_payload(
        &self,
        artifact_id: &dag_ml_core::ArtifactId,
    ) -> dag_ml_core::Result<Option<Vec<u8>>> {
        let task = PortableArtifactBridgeTask::ExportArtifactPayload {
            schema_version: PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
            artifact_id: artifact_id.clone(),
        };
        let response = self.invoke_json_task::<PortableArtifactBridgeResult>(
            serde_json::to_vec(&task)?,
            "portable artifact export",
            "portable artifact result",
        )?;
        match response {
            PortableArtifactBridgeResult::ExportedArtifactPayload {
                schema_version: 1,
                payload,
            } if !payload.is_empty() => Ok(Some(payload)),
            _ => Err(DagMlError::RuntimeValidation(
                "controller returned invalid portable artifact export response".into(),
            )),
        }
    }

    fn hydrate_artifact_payload(
        &self,
        request: &ArtifactMaterializationRequest,
        payload: &[u8],
    ) -> dag_ml_core::Result<HandleRef> {
        let task = PortableArtifactBridgeTask::HydrateArtifactPayload {
            schema_version: PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
            request: Box::new(request.clone()),
            payload: payload.to_vec(),
        };
        let response = self.invoke_json_task::<PortableArtifactBridgeResult>(
            serde_json::to_vec(&task)?,
            "portable artifact hydration",
            "portable artifact result",
        )?;
        match response {
            PortableArtifactBridgeResult::HydratedArtifactPayload {
                schema_version: 1,
                handle,
            } if handle.owner_controller == self.id && handle.handle != 0 => Ok(handle),
            _ => Err(DagMlError::RuntimeValidation(
                "controller returned invalid portable artifact hydration response".into(),
            )),
        }
    }

    fn release_hydrated_artifact_payload(&self, handle: &HandleRef) -> dag_ml_core::Result<()> {
        let task = PortableArtifactBridgeTask::ReleaseHydratedArtifactPayload {
            schema_version: PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
            handle: handle.clone(),
        };
        let response = self.invoke_json_task::<PortableArtifactBridgeResult>(
            serde_json::to_vec(&task)?,
            "portable artifact release",
            "portable artifact result",
        )?;
        match response {
            PortableArtifactBridgeResult::ReleasedHydratedArtifactPayload { schema_version: 1 } => {
                Ok(())
            }
            _ => Err(DagMlError::RuntimeValidation(
                "controller returned invalid portable artifact release response".into(),
            )),
        }
    }

    fn invoke_aggregation(
        &self,
        task: &AggregationControllerTask,
    ) -> dag_ml_core::Result<AggregationControllerResult> {
        task.validate()?;
        let task_json = serde_json::to_vec(task).map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "failed to serialize aggregation controller task: {error}"
            ))
        })?;
        let result = self.invoke_json_task::<AggregationControllerResult>(
            task_json,
            "aggregation controller task",
            "aggregation controller result",
        )?;
        result.validate_for_task(task)?;
        Ok(result)
    }
}

unsafe fn host_callback_error_detail(bytes: DagMlOwnedBytes) -> String {
    if bytes.ptr.is_null() || bytes.len == 0 {
        return String::new();
    }
    let raw = String::from_utf8_lossy(slice::from_raw_parts(bytes.ptr, bytes.len.min(16384)));
    let text = raw.trim();
    if text.is_empty() {
        String::new()
    } else {
        format!(": {text}")
    }
}

fn controller_status(status: DagMlStatusCode, action: &str) -> dag_ml_core::Result<()> {
    if status == DagMlStatusCode::OK {
        Ok(())
    } else if status == DagMlStatusCode::INVALID_ARGUMENT {
        Err(DagMlError::RuntimeValidation(format!(
            "controller {action} rejected invalid arguments"
        )))
    } else if status == DagMlStatusCode::VALIDATION_ERROR {
        Err(DagMlError::RuntimeValidation(format!(
            "controller {action} rejected request"
        )))
    } else if status == DagMlStatusCode::PANIC {
        Err(DagMlError::RuntimeValidation(format!(
            "controller {action} reported panic"
        )))
    } else {
        Err(DagMlError::RuntimeValidation(format!(
            "controller {action} returned unknown status code {}",
            status.0
        )))
    }
}

pub struct CAbiRuntimeArtifactStore {
    vtable: DagMlArtifactStoreVTable,
    live_handles: Mutex<Vec<DagMlHandle>>,
}

impl CAbiRuntimeArtifactStore {
    pub fn new(vtable: DagMlArtifactStoreVTable) -> dag_ml_core::Result<Self> {
        if vtable.abi_version < DAG_ML_ARTIFACT_STORE_VTABLE_BORROWED_ABI_VERSION {
            return Err(DagMlError::RuntimeValidation(format!(
                "artifact store ABI version {} is unsupported",
                vtable.abi_version
            )));
        }
        if vtable.materialize.is_none() {
            return Err(DagMlError::RuntimeValidation(
                "artifact store vtable is missing materialize".to_string(),
            ));
        }
        Ok(Self {
            vtable,
            live_handles: Mutex::new(Vec::new()),
        })
    }
}

impl Drop for CAbiRuntimeArtifactStore {
    fn drop(&mut self) {
        if let Some(release) = self.vtable.release {
            let handles = self
                .live_handles
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for handle in handles.iter().rev() {
                unsafe { release(self.vtable.user_data, *handle) };
            }
            handles.clear();
        }
        if self.vtable.abi_version >= DAG_ML_ARTIFACT_STORE_VTABLE_OWNED_ABI_VERSION {
            if let Some(destroy) = self.vtable.destroy {
                unsafe { destroy(self.vtable.user_data) };
            }
        }
    }
}

impl RuntimeArtifactStore for CAbiRuntimeArtifactStore {
    fn materialize(
        &self,
        request: &ArtifactMaterializationRequest,
    ) -> dag_ml_core::Result<HandleRef> {
        let materialize = self.vtable.materialize.ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "artifact store vtable is missing materialize".to_string(),
            )
        })?;
        let request_json = serde_json::to_vec(request).map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "failed to serialize artifact materialization request: {error}"
            ))
        })?;
        let mut out_handle = DagMlHandleRef::default();
        let status = unsafe {
            materialize(
                self.vtable.user_data,
                bytes_view(&request_json),
                &mut out_handle,
            )
        };
        artifact_store_status(status, "materialize")?;
        if out_handle.handle == 0 {
            return Err(DagMlError::RuntimeValidation(
                "artifact store materialize returned empty handle".to_string(),
            ));
        }
        let kind = match handle_kind_from_abi(out_handle.kind) {
            Ok(kind) => kind,
            Err(error) => {
                if let Some(release) = self.vtable.release {
                    unsafe { release(self.vtable.user_data, out_handle.handle) };
                }
                return Err(error);
            }
        };
        self.live_handles
            .lock()
            .map_err(|_| {
                DagMlError::RuntimeValidation(
                    "artifact store handle registry is poisoned".to_string(),
                )
            })?
            .push(out_handle.handle);
        Ok(HandleRef {
            handle: out_handle.handle,
            kind,
            owner_controller: request.controller_id.clone(),
        })
    }
}

fn handle_kind_from_abi(kind: u32) -> dag_ml_core::Result<HandleKind> {
    match kind {
        DAG_ML_HANDLE_KIND_DATA => Ok(HandleKind::Data),
        DAG_ML_HANDLE_KIND_DATA_VIEW => Ok(HandleKind::DataView),
        DAG_ML_HANDLE_KIND_MODEL => Ok(HandleKind::Model),
        DAG_ML_HANDLE_KIND_ARTIFACT => Ok(HandleKind::Artifact),
        DAG_ML_HANDLE_KIND_PREDICTION => Ok(HandleKind::Prediction),
        DAG_ML_HANDLE_KIND_RELATION => Ok(HandleKind::Relation),
        _ => Err(DagMlError::RuntimeValidation(format!(
            "unknown ABI handle kind {kind}"
        ))),
    }
}

fn artifact_store_status(status: DagMlStatusCode, action: &str) -> dag_ml_core::Result<()> {
    if status == DagMlStatusCode::OK {
        Ok(())
    } else if status == DagMlStatusCode::INVALID_ARGUMENT {
        Err(DagMlError::RuntimeValidation(format!(
            "artifact store {action} rejected invalid arguments"
        )))
    } else if status == DagMlStatusCode::VALIDATION_ERROR {
        Err(DagMlError::RuntimeValidation(format!(
            "artifact store {action} rejected request"
        )))
    } else if status == DagMlStatusCode::PANIC {
        Err(DagMlError::RuntimeValidation(format!(
            "artifact store {action} reported panic"
        )))
    } else {
        Err(DagMlError::RuntimeValidation(format!(
            "artifact store {action} returned unknown status code {}",
            status.0
        )))
    }
}

pub struct CAbiRuntimePredictionCacheStore {
    vtable: DagMlPredictionCacheVTable,
    live_handles: Mutex<Vec<DagMlHandle>>,
}

impl CAbiRuntimePredictionCacheStore {
    pub fn new(vtable: DagMlPredictionCacheVTable) -> dag_ml_core::Result<Self> {
        if vtable.abi_version < DAG_ML_PREDICTION_CACHE_VTABLE_BORROWED_ABI_VERSION {
            return Err(DagMlError::RuntimeValidation(format!(
                "prediction cache ABI version {} is unsupported",
                vtable.abi_version
            )));
        }
        if vtable.load_blocks.is_none() {
            return Err(DagMlError::RuntimeValidation(
                "prediction cache vtable is missing load_blocks".to_string(),
            ));
        }
        if vtable.materialize.is_none() {
            return Err(DagMlError::RuntimeValidation(
                "prediction cache vtable is missing materialize".to_string(),
            ));
        }
        if vtable.release_bytes.is_none() {
            return Err(DagMlError::RuntimeValidation(
                "prediction cache vtable is missing release_bytes".to_string(),
            ));
        }
        Ok(Self {
            vtable,
            live_handles: Mutex::new(Vec::new()),
        })
    }

    fn load_prediction_json(&self, requirement_key: &str) -> dag_ml_core::Result<Vec<u8>> {
        let load_blocks = self.vtable.load_blocks.ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "prediction cache vtable is missing load_blocks".to_string(),
            )
        })?;
        let release_bytes = self.vtable.release_bytes.ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "prediction cache vtable is missing release_bytes".to_string(),
            )
        })?;
        let mut out_json = DagMlOwnedBytes::default();
        let status = unsafe {
            load_blocks(
                self.vtable.user_data,
                bytes_view(requirement_key.as_bytes()),
                &mut out_json,
            )
        };
        if status != DagMlStatusCode::OK {
            let detail = unsafe { host_callback_error_detail(out_json) };
            if !out_json.ptr.is_null() {
                unsafe { release_bytes(self.vtable.user_data, out_json) };
            }
            prediction_cache_status(status, "load_blocks")
                .map_err(|error| DagMlError::RuntimeValidation(format!("{error}{detail}")))?;
        }
        if out_json.ptr.is_null() {
            return Err(DagMlError::RuntimeValidation(
                "prediction cache load_blocks returned null JSON".to_string(),
            ));
        }
        let data = unsafe { slice::from_raw_parts(out_json.ptr, out_json.len) }.to_vec();
        unsafe { release_bytes(self.vtable.user_data, out_json) };
        Ok(data)
    }
}

impl RuntimePredictionCacheStore for CAbiRuntimePredictionCacheStore {
    fn load_blocks(&self, requirement_key: &str) -> dag_ml_core::Result<Vec<PredictionBlock>> {
        let data = self.load_prediction_json(requirement_key)?;
        let json = std::str::from_utf8(&data).map_err(|error| {
            DagMlError::RuntimeValidation(format!("prediction cache JSON is not UTF-8: {error}"))
        })?;
        dag_ml_core::deserialize_external_contract(
            json,
            "prediction cache blocks",
            DagMlError::RuntimeValidation,
        )
    }

    fn load_aggregated_blocks(
        &self,
        requirement_key: &str,
    ) -> dag_ml_core::Result<Vec<AggregatedPredictionBlock>> {
        let data = self.load_prediction_json(requirement_key)?;
        let json = std::str::from_utf8(&data).map_err(|error| {
            DagMlError::RuntimeValidation(format!("prediction cache JSON is not UTF-8: {error}"))
        })?;
        dag_ml_core::deserialize_external_contract(
            json,
            "aggregated prediction cache blocks",
            DagMlError::RuntimeValidation,
        )
    }

    fn materialize(
        &self,
        request: &PredictionCacheMaterializationRequest,
    ) -> dag_ml_core::Result<HandleRef> {
        let materialize = self.vtable.materialize.ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "prediction cache vtable is missing materialize".to_string(),
            )
        })?;
        let request_json = serde_json::to_vec(request).map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "failed to serialize prediction cache materialization request: {error}"
            ))
        })?;
        let mut out_handle = 0;
        let status = unsafe {
            materialize(
                self.vtable.user_data,
                bytes_view(&request_json),
                &mut out_handle,
            )
        };
        prediction_cache_status(status, "materialize")?;
        if out_handle == 0 {
            return Err(DagMlError::RuntimeValidation(
                "prediction cache materialize returned empty handle".to_string(),
            ));
        }
        self.live_handles
            .lock()
            .map_err(|_| {
                DagMlError::RuntimeValidation(
                    "prediction cache handle registry is poisoned".to_string(),
                )
            })?
            .push(out_handle);
        Ok(HandleRef {
            handle: out_handle,
            kind: HandleKind::Prediction,
            owner_controller: request.producer_controller_id.clone(),
        })
    }
}

impl Drop for CAbiRuntimePredictionCacheStore {
    fn drop(&mut self) {
        if let Some(release) = self.vtable.release {
            let handles = self
                .live_handles
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for handle in handles.iter().rev() {
                unsafe { release(self.vtable.user_data, *handle) };
            }
            handles.clear();
        }
        if self.vtable.abi_version >= DAG_ML_PREDICTION_CACHE_VTABLE_OWNED_ABI_VERSION {
            if let Some(destroy) = self.vtable.destroy {
                unsafe { destroy(self.vtable.user_data) };
            }
        }
    }
}

fn prediction_cache_status(status: DagMlStatusCode, action: &str) -> dag_ml_core::Result<()> {
    if status == DagMlStatusCode::OK {
        Ok(())
    } else if status == DagMlStatusCode::INVALID_ARGUMENT {
        Err(DagMlError::RuntimeValidation(format!(
            "prediction cache {action} rejected invalid arguments"
        )))
    } else if status == DagMlStatusCode::VALIDATION_ERROR {
        Err(DagMlError::RuntimeValidation(format!(
            "prediction cache {action} rejected request"
        )))
    } else if status == DagMlStatusCode::PANIC {
        Err(DagMlError::RuntimeValidation(format!(
            "prediction cache {action} reported panic"
        )))
    } else {
        Err(DagMlError::RuntimeValidation(format!(
            "prediction cache {action} returned unknown status code {}",
            status.0
        )))
    }
}

#[derive(Debug, Serialize)]
struct CAbiDataMaterializationJson {
    run_id: String,
    node_id: String,
    input_name: String,
    phase: &'static str,
    variant_id: Option<String>,
    fold_id: Option<String>,
    request_id: String,
    schema_fingerprint: String,
    plan_fingerprint: String,
    relation_fingerprint: Option<String>,
    output_representation: String,
    source_ids: Vec<String>,
    require_relations: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    predict_cohort: Option<dag_ml_core::PredictCohort>,
}

impl From<&DataMaterializationRequest> for CAbiDataMaterializationJson {
    fn from(request: &DataMaterializationRequest) -> Self {
        Self {
            run_id: request.run_id.to_string(),
            node_id: request.node_id.to_string(),
            input_name: request.input_name.clone(),
            phase: phase_abi_name(request.phase),
            variant_id: request.variant_id.as_ref().map(ToString::to_string),
            fold_id: request.fold_id.as_ref().map(ToString::to_string),
            request_id: request.binding.request_id.clone(),
            schema_fingerprint: request.binding.schema_fingerprint.clone(),
            plan_fingerprint: request.binding.plan_fingerprint.clone(),
            relation_fingerprint: request.binding.relation_fingerprint.clone(),
            output_representation: request.binding.output_representation.clone(),
            source_ids: request.binding.source_ids.clone(),
            require_relations: request.binding.require_relations,
            predict_cohort: request.predict_cohort.clone(),
        }
    }
}

fn phase_abi_name(phase: Phase) -> &'static str {
    match phase {
        Phase::Compile => "COMPILE",
        Phase::Plan => "PLAN",
        Phase::FitCv => "FIT_CV",
        Phase::Select => "SELECT",
        Phase::Refit => "REFIT",
        Phase::Predict => "PREDICT",
        Phase::Explain => "EXPLAIN",
    }
}

unsafe fn parse_phase_view(
    view: DagMlBytesView,
    error_out: *mut DagMlString,
    label: &str,
) -> Result<Phase, DagMlStatusCode> {
    let raw = parse_utf8_view(view, error_out, label)?;
    match raw.as_str() {
        "COMPILE" => Ok(Phase::Compile),
        "PLAN" => Ok(Phase::Plan),
        "FIT_CV" => Ok(Phase::FitCv),
        "SELECT" => Ok(Phase::Select),
        "REFIT" => Ok(Phase::Refit),
        "PREDICT" => Ok(Phase::Predict),
        "EXPLAIN" => Ok(Phase::Explain),
        _ => {
            set_error(error_out, format!("unsupported {label} `{raw}`"));
            Err(DagMlStatusCode::VALIDATION_ERROR)
        }
    }
}

fn bytes_view(bytes: &[u8]) -> DagMlBytesView {
    DagMlBytesView {
        ptr: bytes.as_ptr(),
        len: bytes.len(),
    }
}

fn data_provider_status(status: DagMlStatusCode, action: &str) -> dag_ml_core::Result<()> {
    if status == DagMlStatusCode::OK {
        Ok(())
    } else if status == DagMlStatusCode::INVALID_ARGUMENT {
        Err(DagMlError::RuntimeValidation(format!(
            "data provider {action} returned invalid argument"
        )))
    } else if status == DagMlStatusCode::VALIDATION_ERROR {
        Err(DagMlError::RuntimeValidation(format!(
            "data provider {action} returned validation error"
        )))
    } else if status == DagMlStatusCode::PANIC {
        Err(DagMlError::RuntimeValidation(format!(
            "data provider {action} panicked"
        )))
    } else {
        Err(DagMlError::RuntimeValidation(format!(
            "data provider {action} returned unknown status code {}",
            status.0
        )))
    }
}

#[derive(Debug, Serialize)]
struct MockReplaySummary {
    bundle_id: String,
    phase: Phase,
    result_count: usize,
    lineage_record_count: usize,
    prediction_block_count: usize,
    data_handle_count: usize,
    data_view_count: usize,
    artifact_handle_count: usize,
}

#[derive(Debug, Serialize)]
struct ReplayExecutionSummary {
    bundle_id: String,
    phase: Phase,
    result_count: usize,
    lineage_record_count: usize,
    prediction_block_count: usize,
    controller_count: usize,
    prediction_cache_store: bool,
}

struct VtableReplayRuntime<'a> {
    data_provider: &'a dyn RuntimeDataProvider,
    artifact_store: &'a dyn RuntimeArtifactStore,
    prediction_cache_store: Option<&'a dyn RuntimePredictionCacheStore>,
    controllers: &'a RuntimeControllerRegistry,
}

fn execute_vtable_replay(
    plan: &ExecutionPlan,
    bundle: &ExecutionBundle,
    request: &ReplayPhaseRequest,
    envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
    runtime: VtableReplayRuntime<'_>,
) -> dag_ml_core::Result<ReplayExecutionSummary> {
    let prediction_cache_store = runtime.prediction_cache_store;
    let mut ctx = RunContext::new(RunId::new("run:capi.replay")?, None);
    let results = SequentialScheduler.execute_bundle_replay(
        BundleReplayExecution {
            plan,
            bundle,
            replay_request: request,
            prediction_cache_store,
            controllers: runtime.controllers,
            data_provider: runtime.data_provider,
            artifact_store: runtime.artifact_store,
            data_envelopes: envelopes,
        },
        &mut ctx,
    )?;
    Ok(ReplayExecutionSummary {
        bundle_id: bundle.bundle_id.to_string(),
        phase: request.phase,
        result_count: results.len(),
        lineage_record_count: ctx.lineage.len(),
        prediction_block_count: ctx.prediction_store.blocks().len(),
        controller_count: plan.controller_manifests.len(),
        prediction_cache_store: prediction_cache_store.is_some(),
    })
}

fn execute_mock_replay(
    plan: &ExecutionPlan,
    bundle: &ExecutionBundle,
    request: &ReplayPhaseRequest,
    envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
) -> dag_ml_core::Result<MockReplaySummary> {
    if envelopes.is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "mock replay requires at least one replay envelope".to_string(),
        ));
    }
    let mut data_provider =
        InMemoryDataProvider::new(ControllerId::new("controller:data.provider")?);
    for envelope in envelopes.values() {
        data_provider.register_envelope(envelope.clone())?;
    }
    let artifact_store = mock_artifact_store(plan, bundle)?;
    let controllers = mock_runtime_controllers(plan)?;
    let mut ctx = RunContext::new(RunId::new("run:capi.mock.replay")?, None);
    let results = SequentialScheduler.execute_bundle_replay(
        BundleReplayExecution {
            plan,
            bundle,
            replay_request: request,
            prediction_cache_store: None,
            controllers: &controllers,
            data_provider: &data_provider,
            artifact_store: &artifact_store,
            data_envelopes: envelopes,
        },
        &mut ctx,
    )?;
    Ok(MockReplaySummary {
        bundle_id: bundle.bundle_id.to_string(),
        phase: request.phase,
        result_count: results.len(),
        lineage_record_count: ctx.lineage.len(),
        prediction_block_count: ctx.prediction_store.blocks().len(),
        data_handle_count: data_provider.handle_records().len(),
        data_view_count: data_provider.view_records().len(),
        artifact_handle_count: artifact_store.len(),
    })
}

fn mock_artifact_store(
    plan: &ExecutionPlan,
    bundle: &ExecutionBundle,
) -> dag_ml_core::Result<InMemoryArtifactStore> {
    bundle.validate_against_plan(plan)?;
    let mut store = InMemoryArtifactStore::new();
    for artifact in &bundle.refit_artifacts {
        let node_plan = plan.node_plans.get(&artifact.node_id).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "bundle artifact `{}` references unknown node `{}`",
                artifact.artifact.id, artifact.node_id
            ))
        })?;
        let kind = if matches!(node_plan.kind, dag_ml_core::NodeKind::Model) {
            HandleKind::Model
        } else {
            HandleKind::Artifact
        };
        store.register(
            artifact,
            HandleRef {
                handle: stable_handle(artifact.artifact.id.as_str()),
                kind,
                owner_controller: artifact.controller_id.clone(),
            },
        )?;
    }
    Ok(store)
}

fn mock_runtime_controllers(
    plan: &ExecutionPlan,
) -> dag_ml_core::Result<RuntimeControllerRegistry> {
    let mut registry = RuntimeControllerRegistry::new();
    for controller_id in plan.controller_manifests.keys() {
        registry.register(Box::new(CapiMockController {
            id: controller_id.clone(),
        }))?;
    }
    Ok(registry)
}

struct CapiMockController {
    id: ControllerId,
}

impl RuntimeController for CapiMockController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> dag_ml_core::Result<NodeResult> {
        for binding in &task.node_plan.data_bindings {
            let key = format!("data:{}", binding.input_name);
            let handle = task.input_handles.get(&key).ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "node `{}` did not receive data handle `{key}`",
                    task.node_plan.node_id
                ))
            })?;
            if !matches!(handle.kind, HandleKind::Data | HandleKind::DataView) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` received non-data/data-view handle for `{key}`",
                    task.node_plan.node_id
                )));
            }
            if !task.data_views.contains_key(&key) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` did not receive data view spec for `{key}`",
                    task.node_plan.node_id
                )));
            }
            if task.phase == Phase::FitCv && task.fold_id.is_some() {
                let validation_key = format!("{key}:validation");
                let validation_view = task.data_views.get(&validation_key).ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "node `{}` did not receive validation data view spec for `{validation_key}`",
                        task.node_plan.node_id
                    ))
                })?;
                if validation_view.partition != DataRequestPartition::FoldValidation {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received non-validation data view for `{validation_key}`",
                        task.node_plan.node_id
                    )));
                }
            }
        }

        if task.phase == Phase::Predict
            && matches!(task.node_plan.kind, dag_ml_core::NodeKind::Model)
        {
            let artifact_handles = task
                .input_handles
                .iter()
                .filter(|(key, _)| key.starts_with("artifact:"))
                .collect::<Vec<_>>();
            if artifact_handles.is_empty() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` did not receive a replay artifact handle",
                    task.node_plan.node_id
                )));
            }
            for (key, handle) in artifact_handles {
                if !matches!(handle.kind, HandleKind::Model | HandleKind::Artifact) {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received invalid replay artifact handle `{key}`",
                        task.node_plan.node_id
                    )));
                }
            }
        }

        let predictions = if matches!(task.node_plan.kind, dag_ml_core::NodeKind::Model) {
            let sample_ids = task.mock_prediction_sample_ids()?;
            vec![PredictionBlock {
                prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: None,
                partition: prediction_partition_for_phase(task.phase),
                fold_id: if task.phase == Phase::FitCv {
                    task.fold_id.clone()
                } else {
                    None
                },
                sample_ids: sample_ids.clone(),
                values: vec![
                    vec![stable_handle(task.node_plan.node_id.as_str()) as f64];
                    sample_ids.len()
                ],
                target_names: vec!["y".to_string()],
            }]
        } else {
            Vec::new()
        };
        Ok(NodeResult {
            schema_version: None,
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([(
                "out".to_string(),
                HandleRef {
                    handle: stable_handle(task.node_plan.node_id.as_str()),
                    kind: HandleKind::Data,
                    owner_controller: self.id.clone(),
                },
            )]),
            predictions,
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
                ))?,
                run_id: task.run_id.clone(),
                node_id: task.node_plan.node_id.clone(),
                phase: task.phase,
                controller_id: self.id.clone(),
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
                target_domain: None,
            },
        })
    }
}

fn prediction_partition_for_phase(phase: Phase) -> PredictionPartition {
    match phase {
        Phase::FitCv => PredictionPartition::Validation,
        Phase::Refit | Phase::Predict | Phase::Explain => PredictionPartition::Final,
        Phase::Compile | Phase::Plan | Phase::Select => PredictionPartition::Test,
    }
}

fn stable_handle(value: &str) -> u64 {
    value.bytes().fold(17u64, |acc, byte| {
        acc.wrapping_mul(31).wrapping_add(byte as u64)
    })
}

#[cfg(test)]
mod tests;
