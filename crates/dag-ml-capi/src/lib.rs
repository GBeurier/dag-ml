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

mod contracts;
mod replay;
mod scores;
mod training;

pub use contracts::*;
pub use replay::*;
pub use scores::*;
pub use training::*;

use contracts::{controller_registry_from_manifests, validate_execution_plan_controller_manifests};
#[cfg(test)]
use contracts::{PROCESS_ADAPTER_DESCRIPTION_SCHEMA_ID, PROCESS_ADAPTER_FRAME_SCHEMA_ID};
#[cfg(test)]
use replay::stable_handle;
use training::parse_run_id_view;

mod host_hpo;
mod initial_refit;
mod local_implementation;
mod staged_selection;

pub use host_hpo::*;
pub use initial_refit::*;
pub use local_implementation::*;
pub use staged_selection::*;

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

/// Return the package version by value. Vtable and wire-schema versions are negotiated separately.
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

/// Native Methods runtime configured once for this process.
#[cfg(feature = "methods-runtime-dynamic")]
static METHODS_RUNTIME: std::sync::OnceLock<dag_ml_core::MethodsRuntime> =
    std::sync::OnceLock::new();

/// Configure the native Methods runtime from one absolute libn4m path. Every
/// later execution then registers the native Methods controllers beside the
/// host's bindings (a host binding of the same id is refused as a duplicate).
/// On success `out_manifests` receives the JSON array of their controller
/// manifests, for compiling DSL documents; release it with
/// `dagml_string_free`. A build without `methods-runtime-dynamic` refuses.
///
/// # Safety
///
/// `library_path` must view `len` readable bytes; `out_manifests` and
/// `error_out` (when non-null) must point to writable `DagMlString` values.
#[no_mangle]
pub unsafe extern "C" fn dagml_methods_runtime_configure(
    library_path: DagMlBytesView,
    out_manifests: *mut DagMlString,
    error_out: *mut DagMlString,
) -> DagMlStatusCode {
    crate::ffi_status_boundary(error_out, || {
        if out_manifests.is_null() {
            set_error(error_out, "manifest output pointer is null");
            return DagMlStatusCode::INVALID_ARGUMENT;
        }
        let path = match parse_utf8_view(library_path, error_out, "Methods library path") {
            Ok(path) => path,
            Err(status) => return status,
        };
        #[cfg(feature = "methods-runtime-dynamic")]
        {
            let configured = dag_ml_core::MethodsRuntime::configure(&path)
                .map_err(|error| DagMlError::RuntimeValidation(error.to_string()))
                .and_then(|runtime| {
                    let manifests = dag_ml_core::methods_estimator_controller_registry(&runtime)?
                        .manifests()
                        .cloned()
                        .collect::<Vec<_>>();
                    let _ = METHODS_RUNTIME.set(runtime);
                    Ok(serde_json::to_string(&manifests)?)
                });
            match configured {
                Ok(json) => {
                    write_error_string(out_manifests, json);
                    DagMlStatusCode::OK
                }
                Err(error) => validation_error(error_out, error),
            }
        }
        #[cfg(not(feature = "methods-runtime-dynamic"))]
        {
            let _ = path;
            set_error(
                error_out,
                "native Methods controllers are not compiled into this C ABI build; rebuild with the `methods-runtime-dynamic` feature",
            );
            DagMlStatusCode::VALIDATION_ERROR
        }
    })
}

/// Register the configured native Methods controllers, if any.
pub(crate) fn register_configured_methods_controllers(
    registry: &mut RuntimeControllerRegistry,
) -> dag_ml_core::Result<()> {
    #[cfg(feature = "methods-runtime-dynamic")]
    if let Some(runtime) = METHODS_RUNTIME.get() {
        dag_ml_core::register_methods_native_controllers(registry, runtime.clone())?;
    }
    let _ = registry;
    Ok(())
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
    register_configured_methods_controllers(&mut registry)
        .map_err(|error| validation_error(error_out, error))?;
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

    fn invoke_split(
        &self,
        task: &dag_ml_core::SplitControllerTask,
        _data_provider: &dyn dag_ml_core::RuntimeDataProvider,
    ) -> dag_ml_core::Result<dag_ml_core::SplitControllerResult> {
        self.invoke_json_task::<dag_ml_core::SplitControllerResult>(
            serde_json::to_vec(task)?,
            "split controller task",
            "split controller result",
        )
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

#[cfg(test)]
mod tests;
