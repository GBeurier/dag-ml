//! Python bindings for DAG-ML JSON contracts.
//!
//! The first Python surface mirrors the browser/WASM surface: it validates,
//! compiles and plans serialized JSON contracts, but does not execute host
//! controllers or own data buffers.

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyType};
use serde::de::DeserializeOwned;

mod aligned_conformal;
mod grouped_predictions;
mod in_process;
mod local_implementation;
mod staged_selection;
mod training;

use dag_ml_core::{
    align_named_source_rows, build_conformal_presentation_v1, build_execution_plan,
    compile_pipeline_dsl, compile_pipeline_dsl_with_generation,
    compile_pipeline_dsl_with_generation_and_controller_registry, fan_out_data_aware_branches,
    fold_set_fingerprint, operator_variant_canonical_value, operator_variant_label_from_steps_json,
    parse_pipeline_dsl_json, select_candidate, CacheNamespace, CampaignSpec, CandidateScore,
    ControllerManifest, ControllerRegistry, DagMlError as CoreDagMlError, ExecutionBundle,
    ExecutionPlan, ExternalDataPlanEnvelope, FoldSet, GraphSpec, HostControllerSpec,
    NamedSourceAlignmentRequest, ParameterProjection, PortablePredictorPackage,
    PortableRefitPackageV3, PredictCohortConstructionRequest, Relations, SampleRelationSet, SelectionPolicy,
    StackingFoldSelectionRequest, StackingProducerSelectionRequest, TrainingContractProjection,
    TrainingOutcome, TrainingReplayOutcome, TrainingReplayRequest, TrainingRequest,
    EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V2,
};

create_exception!(_dag_ml, DagMlError, PyException);
// ADR-11 per-category subclasses spanning the full taxonomy surface. Every
// refusal raises the subclass matching its category while staying catchable as
// the base `DagMlError`.
create_exception!(_dag_ml, DagMlValidationError, DagMlError);
create_exception!(_dag_ml, DagMlRuntimeError, DagMlError);
create_exception!(_dag_ml, DagMlDataError, DagMlError);
create_exception!(_dag_ml, DagMlControllerError, DagMlError);
create_exception!(_dag_ml, DagMlBundleError, DagMlError);
create_exception!(_dag_ml, DagMlLineageError, DagMlError);
create_exception!(_dag_ml, DagMlReplayError, DagMlError);
create_exception!(_dag_ml, DagMlSecurityError, DagMlError);
create_exception!(_dag_ml, DagMlCompatibilityError, DagMlError);
create_exception!(_dag_ml, DagMlInternalError, DagMlError);
create_exception!(
    _dag_ml,
    OperatorFailure,
    PyException,
    "Raised by a callback, `from` the error of the operator that it called. In a comparison of \
     several variants DAG-ML then leaves this variant out and goes on. Its text is the text of the \
     error for the user."
);

/// Resolve the ADR-11 category string to its Python exception subclass. Unknown
/// categories fall back to the base `DagMlError`.
fn dag_ml_error_type_for_category<'py>(py: Python<'py>, category: &str) -> Bound<'py, PyType> {
    match category {
        "validation" => py.get_type::<DagMlValidationError>(),
        "runtime" => py.get_type::<DagMlRuntimeError>(),
        "data" => py.get_type::<DagMlDataError>(),
        "controller" => py.get_type::<DagMlControllerError>(),
        "bundle" => py.get_type::<DagMlBundleError>(),
        "lineage" => py.get_type::<DagMlLineageError>(),
        "replay" => py.get_type::<DagMlReplayError>(),
        "security" => py.get_type::<DagMlSecurityError>(),
        "compatibility" => py.get_type::<DagMlCompatibilityError>(),
        "internal" => py.get_type::<DagMlInternalError>(),
        _ => py.get_type::<DagMlError>(),
    }
}

const SHARED_FOLD_SET_FINGERPRINT: &str =
    "54d3185d6c628ef0df848828a8d8ae650222a283a78bbd3ab3bc2256f222c05c";

#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Feature probe for hosts that accept generated HPO on mixed installed versions.
#[pyfunction]
fn host_hpo_parallel_generated_views_supported() -> bool {
    true
}

#[pyfunction]
fn contract_manifest_json() -> PyResult<String> {
    serde_json::to_string(&contract_manifest()).map_err(py_serde_error)
}

/// Read a native results V2 directory through the Rust-owned generic store.
///
/// The returned JSON preserves the manifest and authoritative ScoreSet, and
/// materializes the queryable prediction projection. Artifact references remain
/// metadata only; this function never resolves or deserializes them.
#[pyfunction]
fn read_native_results_v2_json(run_dir: &str) -> PyResult<String> {
    let view = dag_ml_results::read_native_results(run_dir).map_err(py_native_results_error)?;
    serde_json::to_string(&view).map_err(py_serde_error)
}

/// Write the generic V2 native-results payload through the Rust-owned store.
///
/// The caller supplies a final manifest, authoritative ScoreSet, and projected
/// rows. Optional host artifacts stay outside this surface: their producer
/// writes them before calling this function and their consumer authorizes them
/// separately.
#[pyfunction]
fn write_native_results_v2_json(
    run_dir: &str,
    manifest_json: &str,
    score_set_json: &str,
    predictions_json: &str,
) -> PyResult<()> {
    let manifest = crate::strict_json_input(manifest_json).map_err(py_serde_error)?;
    let score_set = crate::strict_json_input(score_set_json).map_err(py_serde_error)?;
    let predictions = crate::strict_json_input(predictions_json).map_err(py_serde_error)?;
    dag_ml_results::write_native_results(run_dir, manifest, score_set, predictions)
        .map_err(py_native_results_error)
}

#[pyfunction]
fn validate_graph_json(json: &str) -> PyResult<()> {
    GraphSpec::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_campaign_json(json: &str) -> PyResult<()> {
    CampaignSpec::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_controller_manifest_json(json: &str) -> PyResult<()> {
    validate_json::<ControllerManifest>(json, ControllerManifest::validate)
}

#[pyfunction]
fn validate_controller_manifest_list_json(json: &str) -> PyResult<()> {
    controller_registry_from_json(json).map(|_| ())
}

#[pyfunction]
fn derive_controller_manifest_json(host_controller_spec_json: &str) -> PyResult<String> {
    let spec: HostControllerSpec =
        crate::strict_json_input(host_controller_spec_json).map_err(py_serde_error)?;
    let manifest = spec.derive().map_err(py_core_error)?;
    serde_json::to_string(&manifest).map_err(py_serde_error)
}

#[pyfunction]
fn derive_controller_manifest_list_json(host_controller_specs_json: &str) -> PyResult<String> {
    let specs = crate::strict_json_input::<Vec<HostControllerSpec>>(host_controller_specs_json)
        .map_err(py_serde_error)?;
    let manifests = derive_controller_manifests(specs)?;
    serde_json::to_string(&manifests).map_err(py_serde_error)
}

#[pyfunction]
fn validate_pipeline_dsl_json(json: &str) -> PyResult<()> {
    let spec = parse_pipeline_dsl_json(json.as_bytes()).map_err(py_core_error)?;
    compile_pipeline_dsl_with_generation(&spec)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_execution_plan_json(json: &str) -> PyResult<()> {
    ExecutionPlan::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_execution_bundle_json(json: &str) -> PyResult<()> {
    ExecutionBundle::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_training_request_json(json: &str) -> PyResult<()> {
    TrainingRequest::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn sample_relation_set_fingerprint_json(json: &str) -> PyResult<String> {
    let relations = crate::strict_json_input::<Relations>(json).map_err(py_serde_error)?;
    relations.fingerprint().map_err(py_core_error)
}

/// Attach a fully derived V2 PREDICT cohort to a host-supplied envelope.
///
/// This is the only supported Python producer path for a V2 `predict_cohort`:
/// it upgrades the envelope, derives canonical identities/fingerprints in
/// Rust, then validates the complete V2 authority before returning JSON.
#[pyfunction]
fn attach_predict_cohort_to_envelope_json(
    envelope_json: &str,
    cohort_request_json: &str,
) -> PyResult<String> {
    let mut envelope: ExternalDataPlanEnvelope =
        dag_ml_core::canonical::deserialize_external_contract(
            envelope_json,
            "external data-plan envelope",
            CoreDagMlError::CampaignValidation,
        )
        .map_err(py_core_error)?;
    let request: PredictCohortConstructionRequest =
        dag_ml_core::canonical::deserialize_external_contract(
            cohort_request_json,
            "predict cohort construction request",
            CoreDagMlError::CampaignValidation,
        )
        .map_err(py_core_error)?;
    let cohort = request.derive().map_err(py_core_error)?;
    envelope.schema_version = EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V2;
    envelope.predict_cohort = Some(cohort);
    envelope.validate().map_err(py_core_error)?;
    serde_json::to_string(&envelope).map_err(py_serde_error)
}

#[pyfunction]
fn sign_training_request_json(json: &str) -> PyResult<String> {
    let mut request = crate::strict_json_input::<TrainingRequest>(json).map_err(py_serde_error)?;
    request.request_fingerprint = request.compute_fingerprint().map_err(py_core_error)?;
    request.validate().map_err(py_core_error)?;
    serde_json::to_string(&request).map_err(py_serde_error)
}

/// Sign a PREDICT/EXPLAIN replay authorization without exposing TCV1 details
/// to a host binding. The host may assemble only current-cohort envelope keys
/// and output bindings; DAG-ML remains the sole authority for fingerprinting
/// and validation.
#[pyfunction]
fn sign_training_replay_request_json(json: &str) -> PyResult<String> {
    let mut request =
        crate::strict_json_input::<TrainingReplayRequest>(json).map_err(py_serde_error)?;
    request.request_fingerprint = request.compute_fingerprint().map_err(py_core_error)?;
    request.validate().map_err(py_core_error)?;
    serde_json::to_string(&request).map_err(py_serde_error)
}

/// Project a verified Package V2 PREDICT replay into the scalar, identity-bound
/// conformal presentation contract.  The binding validates every package,
/// replay and interval closure; Python only receives transport-ready JSON.
#[pyfunction]
fn build_conformal_presentation_v1_json(
    package_json: &str,
    request_json: &str,
    replay_json: &str,
) -> PyResult<String> {
    let package = PortablePredictorPackage::from_json(package_json).map_err(py_core_error)?;
    let request = TrainingReplayRequest::from_json(request_json).map_err(py_core_error)?;
    let replay = TrainingReplayOutcome::from_json(replay_json).map_err(py_core_error)?;
    let presentation =
        build_conformal_presentation_v1(&package, &request, &replay).map_err(py_core_error)?;
    serde_json::to_string(&presentation).map_err(py_serde_error)
}

#[pyfunction]
fn project_training_request_json(json: &str) -> PyResult<String> {
    let request = TrainingRequest::from_json(json).map_err(py_core_error)?;
    let projection = request.project().map_err(py_core_error)?;
    serde_json::to_string(&projection).map_err(py_serde_error)
}

#[pyfunction]
fn validate_training_contract_projection_json(json: &str) -> PyResult<()> {
    TrainingContractProjection::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_parameter_projection_json(json: &str) -> PyResult<()> {
    ParameterProjection::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_cache_namespace_json(json: &str) -> PyResult<()> {
    CacheNamespace::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_portable_predictor_package_json(json: &str) -> PyResult<()> {
    PortablePredictorPackage::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn select_portable_output_json(package_json: &str, binding_id: &str) -> PyResult<String> {
    let package = PortablePredictorPackage::from_json(package_json).map_err(py_core_error)?;
    let selected = package.select_output(binding_id).map_err(py_core_error)?;
    serde_json::to_string(&selected).map_err(py_serde_error)
}

#[pyfunction]
fn select_stacking_producers_json(request_json: &str) -> PyResult<String> {
    let request: StackingProducerSelectionRequest =
        crate::strict_json_input(request_json).map_err(py_serde_error)?;
    let selected = request.selected_producer_nodes().map_err(py_core_error)?;
    serde_json::to_string(&selected).map_err(py_serde_error)
}

#[pyfunction]
fn select_stacking_fold_json(request_json: &str) -> PyResult<String> {
    let request: StackingFoldSelectionRequest =
        crate::strict_json_input(request_json).map_err(py_serde_error)?;
    let selected = request.selected_fold_id().map_err(py_core_error)?;
    serde_json::to_string(&selected).map_err(py_serde_error)
}

#[pyclass(frozen, name = "_OrderedTemplate")]
struct PyOrderedTemplate(dag_ml_core::generation::template::OrderedTemplate);

#[pymethods]
impl PyOrderedTemplate {
    #[new]
    fn new(spec: &str) -> PyResult<Self> {
        dag_ml_core::generation::template::OrderedTemplate::from_ordered_json(spec)
            .map(Self)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[staticmethod]
    fn estimate(template_json: &str, profile: &str) -> PyResult<usize> {
        dag_ml_core::generation::template::OrderedTemplate::estimate(template_json, profile)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    #[getter]
    fn total_count(&self) -> usize {
        self.0.len()
    }

    #[pyo3(signature = (start, stop=None))]
    fn page_json(&self, start: usize, stop: Option<usize>) -> PyResult<String> {
        let page = self
            .0
            .page(start, stop)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        serde_json::to_string(&page).map_err(py_serde_error)
    }

    #[getter]
    fn reservoir_seed(&self) -> u64 {
        self.0.reservoir_seed()
    }

    fn reservoir(&self, count: usize) -> Vec<usize> {
        self.0.reservoir(count)
    }
}

/// Describe stored scores. Presence in this list does not imply executable selection.
#[pyfunction]
fn score_metrics_json() -> PyResult<String> {
    let metrics: Vec<_> = dag_ml_core::score_metric_descriptors().collect();
    serde_json::to_string(&metrics).map_err(py_serde_error)
}

/// Project per-target scalar reports without serializing NaN or infinity through JSON.
#[pyfunction(signature = (reports, sample_count, metric=None))]
fn aggregate_regression_diagnostics(
    reports: Vec<std::collections::BTreeMap<String, f64>>,
    sample_count: usize,
    metric: Option<&str>,
) -> PyResult<std::collections::BTreeMap<String, f64>> {
    dag_ml_core::reduce_regression_diagnostics(&reports, sample_count, metric)
        .map_err(py_core_error)
}

#[pyfunction(signature = (branch_blocks_json, merge_node, *, weights=None))]
fn reduce_predictions_across_branches_from_json<'py>(
    py: Python<'py>,
    branch_blocks_json: &str,
    merge_node: &str,
    weights: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    use dag_ml_core::{NodeId, PredictionBlock};

    let blocks: Vec<PredictionBlock> =
        strict_json_input(branch_blocks_json).map_err(py_serde_error)?;
    let merge_node = NodeId::new(merge_node).map_err(py_core_error)?;
    let reduced =
        dag_ml_core::reduce_predictions_across_branches(&blocks, weights.as_deref(), &merge_node)
            .map_err(py_core_error)?;
    pythonize::pythonize(py, &reduced)
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
}

/// Choose the input to a reporting diagnostic independently of CV ranking.
#[pyfunction]
fn validation_diagnostic_plan(
    task: &str,
    metric: &str,
    fold_scores: Vec<Option<f64>>,
) -> PyResult<(&'static str, &'static str, Option<f64>)> {
    use dag_ml_core::ValidationOperand;
    let plan = dag_ml_core::validation_diagnostic_plan(task, metric, &fold_scores)
        .map_err(py_core_error)?;
    let operand = match plan.operand {
        ValidationOperand::TargetCells => "target_cells",
        ValidationOperand::Labels => "labels",
        ValidationOperand::Probabilities => "probabilities",
    };
    Ok((plan.metric, operand, plan.mean_fold_score))
}

/// Resolve an aligned C-contiguous float64 matrix without copying the input.
#[pyfunction]
fn probability_classes(
    py: Python<'_>,
    probabilities: pyo3::buffer::PyBuffer<f64>,
) -> PyResult<Vec<usize>> {
    let shape = probabilities.shape();
    let invalid = || {
        pyo3::exceptions::PyValueError::new_err(
            "expected a non-empty C-contiguous float64 probability matrix",
        )
    };
    if shape.len() != 2 || shape.contains(&0) {
        return Err(invalid());
    }
    probabilities
        .as_slice(py)
        .ok_or_else(invalid)?
        .chunks_exact(shape[1])
        .map(|row| {
            dag_ml_core::probability_class(row.iter().map(|value| value.get()))
                .map_err(py_core_error)
        })
        .collect()
}

/// Copy one 2-D input into owned rows. Float64 buffers are copied in one call;
/// other arrays and nested sequences are converted cell by cell. `invalid`
/// builds the error for an array that is not 2-D.
fn numeric_matrix(
    values: &Bound<'_, PyAny>,
    invalid: impl Fn() -> PyErr,
) -> PyResult<Vec<Vec<f64>>> {
    if let Ok(buffer) = pyo3::buffer::PyBuffer::<f64>::get(values) {
        let &[rows, width] = buffer.shape() else {
            return Err(invalid());
        };
        if rows == 0 || width == 0 {
            return Ok(vec![Vec::new(); rows]);
        }
        let cells = buffer.to_vec(values.py())?;
        return Ok(cells.chunks_exact(width).map(<[f64]>::to_vec).collect());
    }
    if let Some(dimensions) = values.getattr_opt("ndim")? {
        if dimensions.extract::<usize>()? != 2 {
            return Err(invalid());
        }
    }
    values.extract()
}

/// Reduce row-aligned model outputs with the native within-branch stacking reducers.
#[pyfunction(signature = (values, aggregate, weights=None, target_names=None))]
fn reduce_stacking_predictions(
    values: Vec<Bound<'_, PyAny>>,
    aggregate: &str,
    weights: Option<Vec<f64>>,
    target_names: Option<Vec<Vec<String>>>,
) -> PyResult<Vec<Vec<f64>>> {
    let model_values = values
        .iter()
        .map(|output| {
            numeric_matrix(output, || {
                pyo3::exceptions::PyValueError::new_err(
                    "each model output must be a 2-D numeric matrix",
                )
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    dag_ml_core::aggregation::reduce_aligned_stacking_predictions(
        model_values,
        aggregate,
        weights.as_deref(),
        target_names,
    )
    .map_err(py_core_error)
}

#[pyfunction(signature = (report, *, multiclass=false))]
fn project_classification_diagnostics(
    report: std::collections::BTreeMap<String, f64>,
    multiclass: bool,
) -> PyResult<std::collections::BTreeMap<String, f64>> {
    dag_ml_core::project_classification_diagnostics(report, multiclass).map_err(py_core_error)
}

/// Compute unnormalized weights from partial validation score reports.
///
/// With no producer ports, match reports whose producer port is absent.
/// A fold or variant filter only accepts reports in that scope.
#[pyfunction(signature = (producer_nodes, metric, reports, fold_ids=None, producer_ports=None, variant_id=None))]
fn stacking_weights(
    producer_nodes: Vec<String>,
    metric: &str,
    reports: Vec<Bound<'_, pyo3::types::PyDict>>,
    fold_ids: Option<Vec<String>>,
    producer_ports: Option<Vec<Option<String>>>,
    variant_id: Option<String>,
) -> PyResult<Option<Vec<f64>>> {
    use dag_ml_core::{
        stacking_weights_for_reports, FoldId, NodeId, PredictionLevel, PredictionPartition,
        RegressionMetricKind, StackingWeightReport, VariantId,
    };
    use std::collections::{BTreeMap, BTreeSet};

    if RegressionMetricKind::from_name(metric).is_none() {
        return Err(DagMlValidationError::new_err(format!(
            "unknown stacking metric `{metric}`"
        )));
    }
    let producers = producer_nodes
        .into_iter()
        .map(NodeId::new)
        .collect::<dag_ml_core::Result<Vec<_>>>()
        .map_err(py_core_error)?;
    let ports = producer_ports.unwrap_or_else(|| vec![None; producers.len()]);
    if ports.len() != producers.len() || ports.iter().flatten().any(|port| port.trim().is_empty()) {
        return Err(DagMlValidationError::new_err(
            "producer_ports must match producer_nodes and name nonempty ports",
        ));
    }
    let folds = fold_ids
        .map(|folds| {
            folds
                .into_iter()
                .map(FoldId::new)
                .collect::<dag_ml_core::Result<BTreeSet<_>>>()
        })
        .transpose()
        .map_err(py_core_error)?;
    let variant = variant_id
        .map(VariantId::new)
        .transpose()
        .map_err(py_core_error)?;
    let rows = reports
        .iter()
        .map(|report| {
            let required = |key| {
                report.get_item(key)?.ok_or_else(|| {
                    DagMlValidationError::new_err(format!("stacking report requires `{key}`"))
                })
            };
            let optional_text = |key| {
                report
                    .get_item(key)?
                    .map(|value| value.extract::<Option<String>>())
                    .transpose()
                    .map(Option::flatten)
            };
            let node = NodeId::new(required("producer_node")?.extract::<String>()?)
                .map_err(py_core_error)?;
            let port = optional_text("producer_port")?;
            if port.as_ref().is_some_and(|port| port.trim().is_empty()) {
                return Err(DagMlValidationError::new_err(
                    "producer_port must be nonempty",
                ));
            }
            let partition: PredictionPartition = serde_json::from_value(serde_json::Value::String(
                required("partition")?.extract()?,
            ))
            .map_err(py_serde_error)?;
            let level: Option<PredictionLevel> = optional_text("level")?
                .map(|name| serde_json::from_value(serde_json::Value::String(name)))
                .transpose()
                .map_err(py_serde_error)?;
            let fold = optional_text("fold_id")?
                .map(FoldId::new)
                .transpose()
                .map_err(py_core_error)?;
            let variant = optional_text("variant_id")?
                .map(VariantId::new)
                .transpose()
                .map_err(py_core_error)?;
            let metrics = report
                .get_item("metrics")?
                .map(|value| value.extract::<BTreeMap<String, f64>>())
                .transpose()?
                .unwrap_or_default();
            Ok((node, port, partition, level, fold, variant, metrics))
        })
        .collect::<PyResult<Vec<_>>>()?;
    stacking_weights_for_reports(
        producers.iter().zip(ports.iter().map(Option::as_deref)),
        rows.iter()
            .map(
                |(node, port, partition, level, fold, variant, metrics)| StackingWeightReport {
                    producer_node: node,
                    producer_port: port.as_deref(),
                    partition,
                    level: level.as_ref(),
                    fold_id: fold.as_ref(),
                    variant_id: variant.as_ref(),
                    metrics,
                },
            ),
        metric,
        folds.as_ref(),
        variant.as_ref(),
    )
    .map_err(py_core_error)
}

#[pyfunction]
fn stacking_fold_weights_json(request_json: &str) -> PyResult<String> {
    let request: StackingFoldSelectionRequest =
        crate::strict_json_input(request_json).map_err(py_serde_error)?;
    let weights = request.normalized_weights().map_err(py_core_error)?;
    serde_json::to_string(&weights).map_err(py_serde_error)
}

/// Plan feature-row permutations in the core without copying host feature buffers.
#[pyfunction]
fn align_named_source_rows_json(request_json: &str) -> PyResult<String> {
    let request: NamedSourceAlignmentRequest =
        crate::strict_json_input(request_json).map_err(py_serde_error)?;
    let alignment = align_named_source_rows(&request).map_err(py_core_error)?;
    serde_json::to_string(&alignment).map_err(py_serde_error)
}

#[pyfunction]
fn validate_portable_refit_package_v3_json(json: &str) -> PyResult<()> {
    PortableRefitPackageV3::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_initial_full_refit_package_json(json: &str) -> PyResult<()> {
    dag_ml_core::InitialFullRefitPackage::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

/// Validate a results-only terminal-procedure record on its own, and
/// optionally against its package and the record of a cold re-fit.
#[pyfunction]
#[pyo3(signature = (record_json, package_json=None, reproduction_json=None))]
fn validate_initial_full_refit_procedure_record_json(
    record_json: &str,
    package_json: Option<&str>,
    reproduction_json: Option<&str>,
) -> PyResult<()> {
    dag_ml_core::validate_initial_refit_procedure_record_json(
        record_json,
        package_json,
        reproduction_json,
    )
    .map(|_| ())
    .map_err(py_core_error)
}

/// Validate complete scope evidence in Rust, without execution.
#[pyfunction]
fn validate_native_fold_hpo_state_json(json: &str) -> PyResult<()> {
    validate_json::<dag_ml_core::NativeFoldHpoState>(
        json,
        dag_ml_core::NativeFoldHpoState::validate,
    )
}

/// Read scope evidence after complete containing-package validation.
#[pyfunction]
fn native_fold_hpo_state_from_package_json(package_json: &str) -> PyResult<String> {
    let state = dag_ml_core::native_fold_hpo_state_from_package_json(package_json)
        .map_err(py_core_error)?;
    serde_json::to_string(&state).map_err(py_serde_error)
}

#[pyfunction]
fn validate_training_outcome_json(json: &str) -> PyResult<()> {
    TrainingOutcome::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_training_replay_request_json(json: &str) -> PyResult<()> {
    TrainingReplayRequest::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_training_replay_outcome_json(json: &str) -> PyResult<()> {
    TrainingReplayOutcome::from_json(json)
        .map(|_| ())
        .map_err(py_core_error)
}

#[pyfunction]
fn validate_fold_set_json(json: &str) -> PyResult<()> {
    validate_json::<FoldSet>(json, FoldSet::validate)
}

#[pyfunction]
fn fold_set_fingerprint_json(json: &str) -> PyResult<String> {
    let fold_set = parse_and_validate::<FoldSet>(json, FoldSet::validate)?;
    fold_set_fingerprint(&fold_set).map_err(py_core_error)
}

#[pyfunction]
fn compile_pipeline_dsl_graph_json(json: &str) -> PyResult<String> {
    let spec = parse_pipeline_dsl_json(json.as_bytes()).map_err(py_core_error)?;
    let graph = compile_pipeline_dsl(&spec).map_err(py_core_error)?;
    serde_json::to_string(&graph).map_err(py_serde_error)
}

#[pyfunction]
fn compile_pipeline_dsl_artifact_json(json: &str) -> PyResult<String> {
    let spec = parse_pipeline_dsl_json(json.as_bytes()).map_err(py_core_error)?;
    let artifact = compile_pipeline_dsl_with_generation(&spec).map_err(py_core_error)?;
    serde_json::to_string(&artifact).map_err(py_serde_error)
}

#[pyfunction]
fn compile_pipeline_dsl_artifact_with_controllers_json(
    dsl_json: &str,
    controller_manifests_json: &str,
) -> PyResult<String> {
    let spec = parse_pipeline_dsl_json(dsl_json.as_bytes()).map_err(py_core_error)?;
    let registry = controller_registry_from_json(controller_manifests_json)?;
    let artifact = compile_pipeline_dsl_with_generation_and_controller_registry(&spec, &registry)
        .map_err(py_core_error)?;
    serde_json::to_string(&artifact).map_err(py_serde_error)
}

#[pyfunction]
fn fan_out_data_aware_branches_json(dsl_json: &str, envelope_json: &str) -> PyResult<String> {
    let spec = parse_pipeline_dsl_json(dsl_json.as_bytes()).map_err(py_core_error)?;
    let envelope: ExternalDataPlanEnvelope =
        crate::strict_json_input(envelope_json).map_err(py_serde_error)?;
    let expanded = fan_out_data_aware_branches(&spec, &envelope).map_err(py_core_error)?;
    serde_json::to_string(&expanded).map_err(py_serde_error)
}

/// Prepare sealed structural recipes using the native generator and compiler.
/// This entry point validates declarations/data identity and performs no fit.
#[pyfunction]
#[pyo3(signature = (dsl_json, envelope_json, controller_manifests_json, parameter_paths_json, selector_path="__recipe__"))]
fn prepare_host_hpo_structural_catalogue_json(
    dsl_json: &str,
    envelope_json: &str,
    controller_manifests_json: &str,
    parameter_paths_json: &str,
    selector_path: &str,
) -> PyResult<String> {
    let envelope: ExternalDataPlanEnvelope = dag_ml_core::canonical::deserialize_external_contract(
        envelope_json,
        "structural HPO envelope",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(py_core_error)?;
    envelope.validate().map_err(py_core_error)?;
    let dsl = parse_pipeline_dsl_json(dsl_json.as_bytes()).map_err(py_core_error)?;
    let dsl = fan_out_data_aware_branches(&dsl, &envelope).map_err(py_core_error)?;
    let registry = controller_registry_from_json(controller_manifests_json)?;
    let parameter_paths: std::collections::BTreeMap<String, String> =
        dag_ml_core::canonical::deserialize_external_contract(
            parameter_paths_json,
            "structural HPO parameter paths",
            CoreDagMlError::CampaignValidation,
        )
        .map_err(py_core_error)?;
    let catalogue = dag_ml_core::prepare_host_hpo_structural_catalogue(
        &dsl,
        &registry,
        parameter_paths,
        selector_path.to_owned(),
    )
    .map_err(py_core_error)?;
    let compiled = compile_pipeline_dsl_with_generation_and_controller_registry(
        &catalogue.source_dsl,
        &registry,
    )
    .map_err(py_core_error)?;
    let plan = build_execution_plan(
        format!("plan:{}:host_hpo", catalogue.source_dsl.id),
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
    .map_err(py_core_error)?;
    plan.campaign
        .validate_data_envelope_relations(&envelope)
        .map_err(py_core_error)?;
    serde_json::to_string(&catalogue).map_err(py_serde_error)
}

/// Prepare signed topology recipes without host fitting or optimizer work.
#[pyfunction]
#[pyo3(signature = (dsl_json, envelope_json, controller_manifests_json, parameter_bindings_json, scored_nodes_json, selector_path="__recipe__"))]
fn prepare_host_hpo_topology_catalogue_json(
    dsl_json: &str,
    envelope_json: &str,
    controller_manifests_json: &str,
    parameter_bindings_json: &str,
    scored_nodes_json: &str,
    selector_path: &str,
) -> PyResult<String> {
    let envelope: ExternalDataPlanEnvelope = dag_ml_core::canonical::deserialize_external_contract(
        envelope_json,
        "topology HPO envelope",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(py_core_error)?;
    envelope.validate().map_err(py_core_error)?;
    let dsl = parse_pipeline_dsl_json(dsl_json.as_bytes()).map_err(py_core_error)?;
    let dsl = fan_out_data_aware_branches(&dsl, &envelope).map_err(py_core_error)?;
    let registry = controller_registry_from_json(controller_manifests_json)?;
    let bindings = dag_ml_core::canonical::deserialize_external_contract(
        parameter_bindings_json,
        "topology HPO parameter bindings",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(py_core_error)?;
    let sinks = dag_ml_core::canonical::deserialize_external_contract(
        scored_nodes_json,
        "topology HPO scored nodes",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(py_core_error)?;
    let catalogue = dag_ml_core::prepare_host_hpo_topology_catalogue(
        &dsl,
        &registry,
        bindings,
        sinks,
        selector_path.to_owned(),
    )
    .map_err(py_core_error)?;
    let compiled = compile_pipeline_dsl_with_generation_and_controller_registry(
        &catalogue.source_dsl,
        &registry,
    )
    .map_err(py_core_error)?;
    let plan = build_execution_plan(
        format!("plan:{}:host_hpo", catalogue.source_dsl.id),
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
    .map_err(py_core_error)?;
    plan.campaign
        .validate_data_envelope_relations(&envelope)
        .map_err(py_core_error)?;
    serde_json::to_string(&catalogue).map_err(py_serde_error)
}

/// Resolve native SELECT to the winner's ordinary signed training request.
#[pyfunction]
fn resolve_host_hpo_structural_winner_json(
    request_json: &str,
    result_json: &str,
    training_request_json: &str,
) -> PyResult<String> {
    let request: dag_ml_core::HostHpoSearchRequest =
        dag_ml_core::canonical::deserialize_external_contract(
            request_json,
            "structural HPO search request",
            CoreDagMlError::CampaignValidation,
        )
        .map_err(py_core_error)?;
    let result: dag_ml_core::HostHpoSearchResult =
        dag_ml_core::canonical::deserialize_external_contract(
            result_json,
            "structural HPO search result",
            CoreDagMlError::CampaignValidation,
        )
        .map_err(py_core_error)?;
    let template: TrainingRequest = dag_ml_core::canonical::deserialize_external_contract(
        training_request_json,
        "structural HPO training template",
        CoreDagMlError::CampaignValidation,
    )
    .map_err(py_core_error)?;
    let winner = dag_ml_core::resolve_host_hpo_structural_winner(&request, &result, &template)
        .map_err(py_core_error)?;
    serde_json::to_string(&winner).map_err(py_serde_error)
}

#[pyfunction]
fn select_candidate_json(policy_json: &str, candidates_json: &str) -> PyResult<String> {
    let policy: SelectionPolicy = crate::strict_json_input(policy_json).map_err(py_serde_error)?;
    let candidates: Vec<CandidateScore> =
        crate::strict_json_input(candidates_json).map_err(py_serde_error)?;
    let decision = select_candidate(&policy, &candidates).map_err(py_core_error)?;
    serde_json::to_string(&decision).map_err(py_serde_error)
}

#[pyfunction]
fn build_execution_plan_json(
    plan_id: &str,
    graph_json: &str,
    campaign_json: &str,
    controller_manifests_json: &str,
) -> PyResult<String> {
    let graph = parse_and_validate::<GraphSpec>(graph_json, GraphSpec::validate)?;
    let campaign = parse_and_validate::<CampaignSpec>(campaign_json, CampaignSpec::validate)?;
    let registry = controller_registry_from_json(controller_manifests_json)?;
    let plan = build_execution_plan(plan_id.to_string(), graph, campaign, &registry)
        .map_err(py_core_error)?;
    serde_json::to_string(&plan).map_err(py_serde_error)
}

/// Compute the cross-language `variant_label` (hex sha256) of a lowered operator sub-sequence
/// (Phase 5). `steps_json` is a JSON array of `PipelineDslStep`s — the SAME shape a generator branch
/// carries. The nirs4all host calls THIS for each of its operator-choice configs so the fingerprint
/// is computed over the EXACT SAME canonicalization + `serde_json::to_vec` (ryu) codepath dag-ml
/// uses to stamp per-variant reports — making the host label byte-identical to the report label by
/// construction (rather than relying on Python `json.dumps`, whose float formatting diverges from
/// Rust's for common params like `1e-05` / `1e-7` / 1-ULP shortest decimals).
///
/// The canonical form (the contract): a JSON array of steps in step order, each
/// `{"kind": <step-kind str>, "class": <operator FQN str>, "params": {<sorted params>}}` — a
/// bare-string operator renders `class` to itself, an object operator to its compact canonical JSON
/// text, structural steps to `class:""` / `params:{}`; keys sorted everywhere; numbers finite-only;
/// value forms preserved (`1` is not `1.0`).
#[pyfunction]
fn canonical_operator_variant_label(steps_json: &str) -> PyResult<String> {
    operator_variant_label_from_steps_json(steps_json).map_err(py_core_error)
}

/// The canonical `{"kind", "class", "params"}` array (as JSON text) that
/// [`canonical_operator_variant_label`] hashes — exposed for host-side debugging / fixture
/// inspection so a mismatch can be diffed against the exact bytes dag-ml fingerprints.
#[pyfunction]
fn canonical_operator_variant_value_json(steps_json: &str) -> PyResult<String> {
    let steps: Vec<dag_ml_core::PipelineDslStep> =
        crate::strict_json_input(steps_json).map_err(py_serde_error)?;
    let canonical = operator_variant_canonical_value(&steps).map_err(py_core_error)?;
    serde_json::to_string(&canonical).map_err(py_serde_error)
}

#[pyfunction]
fn fold_local_target_domains_schema_version() -> u32 {
    1
}

#[pymodule]
fn _dag_ml(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        fold_local_target_domains_schema_version,
        module
    )?)?;
    module.add("DagMlError", py.get_type::<DagMlError>())?;
    module.add("OperatorFailure", py.get_type::<OperatorFailure>())?;
    module.add(
        "DagMlValidationError",
        py.get_type::<DagMlValidationError>(),
    )?;
    module.add("DagMlRuntimeError", py.get_type::<DagMlRuntimeError>())?;
    module.add("DagMlDataError", py.get_type::<DagMlDataError>())?;
    module.add(
        "DagMlControllerError",
        py.get_type::<DagMlControllerError>(),
    )?;
    module.add("DagMlBundleError", py.get_type::<DagMlBundleError>())?;
    module.add("DagMlLineageError", py.get_type::<DagMlLineageError>())?;
    module.add("DagMlReplayError", py.get_type::<DagMlReplayError>())?;
    module.add("DagMlSecurityError", py.get_type::<DagMlSecurityError>())?;
    module.add(
        "DagMlCompatibilityError",
        py.get_type::<DagMlCompatibilityError>(),
    )?;
    module.add("DagMlInternalError", py.get_type::<DagMlInternalError>())?;
    module.add_function(wrap_pyfunction!(version, module)?)?;
    module.add_function(wrap_pyfunction!(
        host_hpo_parallel_generated_views_supported,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(contract_manifest_json, module)?)?;
    module.add_function(wrap_pyfunction!(read_native_results_v2_json, module)?)?;
    module.add_function(wrap_pyfunction!(write_native_results_v2_json, module)?)?;
    module.add_function(wrap_pyfunction!(validate_graph_json, module)?)?;
    module.add_function(wrap_pyfunction!(validate_campaign_json, module)?)?;
    module.add_function(wrap_pyfunction!(validate_controller_manifest_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        validate_controller_manifest_list_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(derive_controller_manifest_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        derive_controller_manifest_list_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(validate_pipeline_dsl_json, module)?)?;
    module.add_function(wrap_pyfunction!(validate_execution_plan_json, module)?)?;
    module.add_function(wrap_pyfunction!(validate_execution_bundle_json, module)?)?;
    module.add_function(wrap_pyfunction!(validate_training_request_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        sample_relation_set_fingerprint_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        attach_predict_cohort_to_envelope_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sign_training_request_json, module)?)?;
    module.add_function(wrap_pyfunction!(sign_training_replay_request_json, module)?)?;
    module.add_function(wrap_pyfunction!(project_training_request_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        validate_training_contract_projection_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        validate_parameter_projection_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(validate_cache_namespace_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        validate_portable_predictor_package_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(select_portable_output_json, module)?)?;
    module.add_function(wrap_pyfunction!(select_stacking_producers_json, module)?)?;
    module.add_function(wrap_pyfunction!(select_stacking_fold_json, module)?)?;
    module.add_class::<PyOrderedTemplate>()?;
    module.add_function(wrap_pyfunction!(score_metrics_json, module)?)?;
    module.add_function(wrap_pyfunction!(validation_diagnostic_plan, module)?)?;
    module.add_function(wrap_pyfunction!(probability_classes, module)?)?;
    module.add_function(wrap_pyfunction!(reduce_stacking_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(
        grouped_predictions::aggregate_prediction_groups,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        aligned_conformal::conformal_score_quantiles,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        aligned_conformal::calibrate_aligned_conformal,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        aligned_conformal::apply_aligned_conformal,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        aligned_conformal::evaluate_aligned_conformal,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(stacking_weights, module)?)?;
    module.add_function(wrap_pyfunction!(
        project_classification_diagnostics,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(aggregate_regression_diagnostics, module)?)?;
    module.add_function(wrap_pyfunction!(
        reduce_predictions_across_branches_from_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(stacking_fold_weights_json, module)?)?;
    module.add_function(wrap_pyfunction!(align_named_source_rows_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        validate_portable_refit_package_v3_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        validate_initial_full_refit_package_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        validate_initial_full_refit_procedure_record_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        validate_native_fold_hpo_state_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        native_fold_hpo_state_from_package_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(validate_training_outcome_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        validate_training_replay_request_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        validate_training_replay_outcome_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(validate_fold_set_json, module)?)?;
    module.add_function(wrap_pyfunction!(fold_set_fingerprint_json, module)?)?;
    module.add_function(wrap_pyfunction!(compile_pipeline_dsl_graph_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        compile_pipeline_dsl_artifact_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        compile_pipeline_dsl_artifact_with_controllers_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(fan_out_data_aware_branches_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        prepare_host_hpo_structural_catalogue_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        prepare_host_hpo_topology_catalogue_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        resolve_host_hpo_structural_winner_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(select_candidate_json, module)?)?;
    module.add_function(wrap_pyfunction!(build_execution_plan_json, module)?)?;
    module.add_function(wrap_pyfunction!(canonical_operator_variant_label, module)?)?;
    module.add_function(wrap_pyfunction!(
        canonical_operator_variant_value_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        in_process::run_cv_refit_in_process,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        in_process::probe_data_view_in_process,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        in_process::validate_generated_view_manifest_in_process,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        in_process::execute_phase_in_process,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        in_process::replay_initial_full_refit_in_process,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(in_process::execute_data_provider, module)?)?;
    module.add_function(wrap_pyfunction!(
        in_process::run_host_hpo_search_in_process,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        in_process::validate_host_hpo_snapshot_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        in_process::recover_host_hpo_checkpoint_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        in_process::run_cv_refit_in_process_with_training_losses,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        in_process::run_cv_refit_predict_in_process,
        module
    )?)?;
    module.add_class::<local_implementation::PyLocalImplementationRegistry>()?;
    module.add_function(wrap_pyfunction!(
        local_implementation::loss_execution_attestation_json,
        module
    )?)?;
    module.add_class::<training::TrainingResult>()?;
    module.add_function(wrap_pyfunction!(training::execute_training_json, module)?)?;
    module.add_function(wrap_pyfunction!(
        staged_selection::execute_staged_selection_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        training::execute_loaded_predictor_replay_json,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        build_conformal_presentation_v1_json,
        module
    )?)?;
    Ok(())
}

fn contract_manifest() -> serde_json::Value {
    serde_json::json!({
        "schema_version": 1,
        "crate": "dag-ml",
        "package": "dag-ml",
        "version": env!("CARGO_PKG_VERSION"),
        "surface": "json-contract-bindings",
        "contracts": [
            {"id": "graph_spec", "version": 1},
            {"id": "target_domain_policy", "version": 1},
            {"id": "target_domain", "version": 1},
            {"id": "campaign_spec", "version": 1},
            {"id": "controller_manifest", "version": 1},
            {"id": "pipeline_dsl", "version": 1},
            {"id": "execution_plan", "version": 1},
            {"id": "execution_bundle", "version": dag_ml_core::EXECUTION_BUNDLE_SCHEMA_VERSION},
            {"id": "coordinator_data_plan_envelope", "version": 2},
            {"id": "fold_set", "version": 1},
            {"id": "training_request", "version": 1},
            {"id": "training_contract_projection", "version": 1},
            {"id": "parameter_projection", "version": 1},
            {"id": "cache_namespace", "version": 1},
            {"id": "portable_predictor_package", "version": dag_ml_core::PORTABLE_PREDICTOR_PACKAGE_SCHEMA_VERSION},
            {"id": "training_outcome", "version": dag_ml_core::TRAINING_OUTCOME_SCHEMA_VERSION},
            {"id": "native_fold_hpo_state", "version": 1},
            {"id": "training_replay_request", "version": 1},
            {"id": "training_replay_outcome", "version": dag_ml_core::TRAINING_REPLAY_OUTCOME_SCHEMA_VERSION},
            {"id": "conformal_presentation", "version": 1},
            {"id": "native_results", "version": 2}
        ],
        "capabilities": [
            "validate_json_contracts",
            "compile_pipeline_dsl",
            "compile_pipeline_dsl_with_generation",
            "compile_pipeline_dsl_with_controller_registry",
            "derive_controller_manifest_from_host_spec",
            "derive_controller_manifest_registry_from_host_specs",
            "build_execution_plan",
            "fold_set_fingerprint",
            "project_training_request",
            "validate_portable_predictor_package",
            "validate_native_fold_hpo_state",
            "read_native_fold_hpo_state",
            "execute_training",
            "execute_training_replay",
            "execute_loaded_predictor_replay",
            "owning_training_result",
            "structured_error_descriptors",
            "build_conformal_presentation",
            "terminal_prediction_relation_authority",
            "execute_cv_refit_terminal_predict",
            "read_native_results_v2",
            "write_native_results_v2"
        ],
        "shared": {
            "fold_set_fixture_fingerprint": SHARED_FOLD_SET_FINGERPRINT
        },
        "python_exports": [
            "version",
            "fold_local_target_domains_schema_version",
            "contract_manifest_json",
            "read_native_results_v2_json",
            "write_native_results_v2_json",
            "validate_graph_json",
            "validate_campaign_json",
            "validate_controller_manifest_json",
            "validate_controller_manifest_list_json",
            "derive_controller_manifest_json",
            "derive_controller_manifest_list_json",
            "validate_pipeline_dsl_json",
            "validate_execution_plan_json",
            "validate_execution_bundle_json",
            "validate_training_request_json",
            "sample_relation_set_fingerprint_json",
            "sign_training_request_json",
            "sign_training_replay_request_json",
            "build_conformal_presentation_v1_json",
            "project_training_request_json",
            "validate_training_contract_projection_json",
            "validate_parameter_projection_json",
            "validate_cache_namespace_json",
            "validate_portable_predictor_package_json",
            "align_named_source_rows_json",
            "validate_portable_refit_package_v3_json",
            "validate_initial_full_refit_package_json",
            "validate_initial_full_refit_procedure_record_json",
            "validate_training_outcome_json",
            "validate_native_fold_hpo_state_json",
            "native_fold_hpo_state_from_package_json",
            "validate_training_replay_request_json",
            "validate_training_replay_outcome_json",
            "validate_fold_set_json",
            "fold_set_fingerprint_json",
            "compile_pipeline_dsl_graph_json",
            "compile_pipeline_dsl_artifact_json",
            "compile_pipeline_dsl_artifact_with_controllers_json",
            "build_execution_plan_json",
            "canonical_operator_variant_label",
            "canonical_operator_variant_value_json",
            "run_cv_refit_in_process",
            "probe_data_view_in_process",
            "validate_generated_view_manifest_in_process",
            "execute_phase_in_process",
            "replay_initial_full_refit_in_process",
            "execute_data_provider",
            "run_cv_refit_in_process_with_training_losses",
            "run_cv_refit_predict_in_process",
            "TrainingResult",
            "execute_training_json",
            "execute_loaded_predictor_replay_json"
        ],
        "wasm_exports": [
            "dag_ml_version",
            "contract_manifest_json",
            "validate_graph_json",
            "validate_campaign_json",
            "validate_controller_manifest_json",
            "validate_controller_manifest_list_json",
            "derive_controller_manifest_json",
            "derive_controller_manifest_list_json",
            "validate_pipeline_dsl_json",
            "validate_execution_plan_json",
            "validate_execution_bundle_json",
            "validate_fold_set_json",
            "fold_set_fingerprint_json",
            "compile_pipeline_dsl_graph_json",
            "compile_pipeline_dsl_artifact_json",
            "compile_pipeline_dsl_artifact_with_controllers_json",
            "build_execution_plan_json"
        ]
    })
}

fn validate_json<T>(
    json: &str,
    validate: impl FnOnce(&T) -> dag_ml_core::Result<()>,
) -> PyResult<()>
where
    T: DeserializeOwned + serde::Serialize,
{
    parse_and_validate::<T>(json, validate).map(|_| ())
}

pub(crate) fn strict_json_input<T: DeserializeOwned + serde::Serialize>(
    json: &str,
) -> serde_json::Result<T> {
    dag_ml_core::deserialize_external_contract(
        json,
        "Python binding contract",
        dag_ml_core::DagMlError::RuntimeValidation,
    )
    .map_err(<serde_json::Error as serde::de::Error>::custom)
}

fn parse_and_validate<T>(
    json: &str,
    validate: impl FnOnce(&T) -> dag_ml_core::Result<()>,
) -> PyResult<T>
where
    T: DeserializeOwned + serde::Serialize,
{
    let value = crate::strict_json_input::<T>(json).map_err(py_serde_error)?;
    validate(&value).map_err(py_core_error)?;
    Ok(value)
}

fn controller_registry_from_json(json: &str) -> PyResult<ControllerRegistry> {
    let manifests =
        crate::strict_json_input::<Vec<ControllerManifest>>(json).map_err(py_serde_error)?;
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).map_err(py_core_error)?;
    }
    Ok(registry)
}

fn derive_controller_manifests(
    specs: Vec<HostControllerSpec>,
) -> PyResult<Vec<ControllerManifest>> {
    let mut registry = ControllerRegistry::new();
    let mut manifests = Vec::with_capacity(specs.len());
    for spec in specs {
        let manifest = spec.derive().map_err(py_core_error)?;
        registry.register(manifest.clone()).map_err(py_core_error)?;
        manifests.push(manifest);
    }
    Ok(manifests)
}

fn py_serde_error(error: serde_json::Error) -> PyErr {
    py_core_error(CoreDagMlError::Serialization(error))
}

fn py_native_results_error(error: dag_ml_results::NativeResultsError) -> PyErr {
    match error {
        dag_ml_results::NativeResultsError::Validation(message) => {
            DagMlValidationError::new_err(message)
        }
        dag_ml_results::NativeResultsError::Io(error) => DagMlDataError::new_err(error.to_string()),
    }
}

fn py_core_error(error: CoreDagMlError) -> PyErr {
    if let Some(interrupt) = in_process::take_python_interrupt(&error) {
        return interrupt;
    }
    Python::attach(|py| {
        let descriptor = error.descriptor();
        let instance: PyResult<Bound<'_, PyAny>> = (|| {
            let exc_type = dag_ml_error_type_for_category(py, descriptor.category.as_str());
            let instance = exc_type.call1((descriptor.message.clone(),))?;
            instance.setattr("category", descriptor.category.as_str())?;
            instance.setattr("code", descriptor.code.as_str())?;
            instance.setattr("severity", descriptor.severity.as_str())?;
            instance.setattr("remediation_hint", descriptor.remediation_hint.as_str())?;

            let context_json =
                serde_json::to_string(&descriptor.context).unwrap_or_else(|_| "{}".to_string());
            let descriptor_json =
                serde_json::to_string(&descriptor).unwrap_or_else(|_| descriptor.message.clone());
            let context = py.import("json")?.call_method1("loads", (&context_json,))?;
            instance.setattr("context", context)?;
            instance.setattr("context_json", context_json)?;
            instance.setattr("descriptor_json", descriptor_json)?;
            Ok(instance)
        })();

        match instance {
            Ok(instance) => PyErr::from_value(instance),
            Err(_) => DagMlError::new_err(error.to_string()),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_named_source_alignment_exposes_row_permutations() {
        let request = r#"{"sample_ids":["s1","s2"],"required_source_ids":["source_0","source_1"],"sources":[{"source_id":"source_1","sample_ids":["s1","s2"]},{"source_id":"source_0","sample_ids":["s2","s1"]}]}"#;
        let aligned: serde_json::Value =
            crate::strict_json_input(&align_named_source_rows_json(request).unwrap()).unwrap();
        assert_eq!(
            aligned["sources"][0]["row_indices"],
            serde_json::json!([1, 0])
        );
        assert_eq!(
            aligned["sources"][1]["row_indices"],
            serde_json::json!([0, 1])
        );
    }

    #[test]
    fn fingerprint_and_signing_helpers_reject_duplicate_json_keys() {
        Python::initialize();
        let relation_error = sample_relation_set_fingerprint_json(r#"{"records":[],"records":[]}"#)
            .expect_err("duplicate relation-set keys must be rejected");
        assert!(relation_error
            .to_string()
            .contains("duplicate JSON object key `records`"));

        let request_error =
            sign_training_request_json(r#"{"schema_version":1,"schema_version":1}"#)
                .expect_err("duplicate training-request keys must be rejected");
        assert!(request_error
            .to_string()
            .contains("duplicate JSON object key `schema_version`"));

        let replay_error =
            sign_training_replay_request_json(r#"{"schema_version":1,"schema_version":1}"#)
                .expect_err("duplicate replay-request keys must be rejected");
        assert!(replay_error
            .to_string()
            .contains("duplicate JSON object key `schema_version`"));
    }

    #[test]
    fn replay_request_signer_owns_the_tcv1_fingerprint() {
        let source = "a".repeat(64);
        let raw = format!(
            r#"{{"schema_version":1,"request_id":"replay:portable","source_outcome_fingerprint":"{source}","phase":"PREDICT","data_envelope_keys":["model:base.x"],"output_binding_ids":["output:prediction"],"request_fingerprint":"{}"}}"#,
            "0".repeat(64),
        );
        let signed = sign_training_replay_request_json(&raw).unwrap();
        let request = TrainingReplayRequest::from_json(&signed).unwrap();
        assert_ne!(request.request_fingerprint, "0".repeat(64));
    }

    #[test]
    fn error_subclasses_map_by_category() {
        Python::initialize();
        // Valid JSON but invalid graph -> "validation" -> DagMlValidationError.
        let validation_err =
            validate_graph_json(r#"{"id":"","interface":{},"nodes":[],"edges":[]}"#)
                .expect_err("invalid graph should fail");
        // Graph parsing errors retain the graph-validation category supplied by GraphSpec.
        let malformed_graph_err = validate_graph_json("{").expect_err("malformed JSON should fail");
        Python::attach(|py| {
            let validation_value = validation_err.value(py);
            assert!(validation_value.is_instance_of::<DagMlValidationError>());
            assert!(validation_value.is_instance_of::<DagMlError>());
            assert!(!validation_value.is_instance_of::<DagMlCompatibilityError>());

            let malformed_graph_value = malformed_graph_err.value(py);
            assert!(malformed_graph_value.is_instance_of::<DagMlValidationError>());
            assert!(malformed_graph_value.is_instance_of::<DagMlError>());
            assert_eq!(
                malformed_graph_value
                    .getattr("category")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "validation"
            );
            assert_eq!(
                malformed_graph_value
                    .getattr("code")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "graph_validation"
            );
        });
    }

    #[test]
    fn invalid_graph_raises_binding_error() {
        Python::initialize();
        let error = validate_graph_json(r#"{"id":"","interface":{},"nodes":[],"edges":[]}"#)
            .expect_err("invalid graph should fail");
        assert!(error.to_string().contains("graph"));
        Python::attach(|py| {
            let value = error.value(py);
            let category = value
                .getattr("category")
                .unwrap()
                .extract::<String>()
                .unwrap();
            let code = value.getattr("code").unwrap().extract::<String>().unwrap();
            let context_json = value
                .getattr("context_json")
                .unwrap()
                .extract::<String>()
                .unwrap();
            assert_eq!(category, "validation");
            assert_eq!(code, "graph_validation");
            assert!(context_json.contains("detail"));
        });
    }

    #[test]
    fn python_binding_rejects_d9_invalid_unit_join_plan() {
        Python::initialize();
        let error = validate_graph_json(include_str!(
            "../../../examples/fixtures/runtime/d9_invalid_unit_join_graph.json"
        ))
        .expect_err("D9 invalid unit-join graph should fail");

        assert!(
            error.to_string().contains("incompatible unit levels"),
            "unexpected D9 Python invalid unit join error: {error}"
        );
        Python::attach(|py| {
            let value = error.value(py);
            assert!(value.is_instance_of::<DagMlValidationError>());
            assert_eq!(
                value
                    .getattr("category")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "validation"
            );
        });
    }

    #[test]
    fn compiles_minimal_fixture_dsl() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("workspace root");
        let dsl = std::fs::read_to_string(root.join("examples/pipeline_dsl_generation.json"))
            .expect("read DSL fixture");
        let graph = compile_pipeline_dsl_graph_json(&dsl).expect("compile graph JSON");
        assert!(graph.contains("\"nodes\""));
    }

    #[test]
    fn native_predict_cohort_producer_derives_and_attaches_v2_envelope() {
        let envelope = include_str!(
            "../../dag-ml-core/tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
        );
        let request = r#"{
            "role":"external_test",
            "relations":{"records":[
                {"observation_id":"obs:holdout:1","sample_id":"sample:holdout:1"},
                {"observation_id":"obs:holdout:2","sample_id":"sample:holdout:2"}
            ]},
            "target_names":["classification:y"],
            "data_content_fingerprint":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc",
            "target_content_fingerprint":"dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
        }"#;

        let signed = attach_predict_cohort_to_envelope_json(envelope, request)
            .expect("native producer derives a V2 cohort");
        let parsed: ExternalDataPlanEnvelope = crate::strict_json_input(&signed).unwrap();
        parsed.validate().unwrap();
        assert_eq!(
            parsed.schema_version,
            EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V2
        );
        let cohort = parsed.predict_cohort.expect("V2 carries cohort");
        assert_eq!(
            cohort
                .physical_sample_ids
                .iter()
                .map(|sample_id| sample_id.as_str())
                .collect::<Vec<_>>(),
            vec!["sample:holdout:1", "sample:holdout:2"]
        );
        assert_eq!(cohort.cohort_fingerprint, cohort.fingerprint().unwrap());

        Python::initialize();
        let targetless_request = request.replace(
            r#""target_names":["classification:y"]"#,
            r#""target_names":[]"#,
        );
        let error = attach_predict_cohort_to_envelope_json(envelope, &targetless_request)
            .expect_err("the V2 producer must reject an unbound output width");
        assert!(error
            .to_string()
            .contains("target_names must be a non-empty list"));

        Python::attach(|py| {
            let module = PyModule::new(py, "_dag_ml_test").unwrap();
            _dag_ml(py, &module).unwrap();
            let helper = module
                .getattr("attach_predict_cohort_to_envelope_json")
                .unwrap();
            let via_python: String = helper
                .call1((envelope, request))
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(via_python, signed);
        });
    }

    #[test]
    fn canonical_operator_variant_label_matches_cross_repo_fixture() {
        // Phase 5 host contract: the PyO3 helper reproduces the pinned `variant_label` from the
        // cross-repo fixture's `steps_json`, over the SAME canonicalization + serde_json::to_vec
        // (ryu) path dag-ml uses to stamp reports. The host calls THIS (not Python json.dumps), so
        // its label is byte-identical to the report label by construction.
        let fixture: serde_json::Value = crate::strict_json_input(include_str!(
            "../../../docs/contracts/operator_variant_label.v1.json"
        ))
        .unwrap();
        let case = &fixture["case"];
        let steps_json = case["steps_json"].as_str().unwrap();
        let expected = case["variant_label"].as_str().unwrap();

        // Direct Rust call into the #[pyfunction].
        let label = canonical_operator_variant_label(steps_json).expect("helper computes label");
        assert_eq!(
            label, expected,
            "PyO3 helper must match the pinned fixture label"
        );

        // And through the Python module surface, proving the binding is registered and callable.
        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "_dag_ml_test").unwrap();
            _dag_ml(py, &module).unwrap();
            let helper = module.getattr("canonical_operator_variant_label").unwrap();
            let via_python: String = helper.call1((steps_json,)).unwrap().extract().unwrap();
            assert_eq!(
                via_python, expected,
                "the registered Python helper must match the pinned fixture label"
            );
        });
    }

    #[test]
    fn derives_controller_manifest_from_host_spec_json() {
        let spec_json = r#"{
            "controller_id": "controller:nirs4all.model",
            "controller_version": "0.10.0",
            "operator_kind": "model",
            "priority": 20,
            "added_capabilities": ["needs_python_gil"],
            "operator_selectors": [{"aliases": ["Ridge"]}]
        }"#;
        let manifest_json =
            derive_controller_manifest_json(spec_json).expect("host spec derives manifest JSON");
        validate_controller_manifest_json(&manifest_json).expect("derived manifest validates");
        let manifest: ControllerManifest =
            crate::strict_json_input(&manifest_json).expect("manifest JSON decodes");
        assert_eq!(manifest.controller_id.as_str(), "controller:nirs4all.model");
        assert_eq!(manifest.priority, 20);
        assert!(manifest
            .capabilities
            .contains(&dag_ml_core::ControllerCapability::NeedsPythonGil));

        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "_dag_ml_test").unwrap();
            _dag_ml(py, &module).unwrap();
            let helper = module.getattr("derive_controller_manifest_json").unwrap();
            let via_python: String = helper.call1((spec_json,)).unwrap().extract().unwrap();
            assert_eq!(via_python, manifest_json);
        });
    }

    #[test]
    fn derives_controller_manifest_list_and_validates_registry() {
        let specs_json = r#"[
            {
                "controller_id": "controller:nirs4all.transform",
                "controller_version": "0.10.0",
                "operator_kind": "transform"
            },
            {
                "controller_id": "controller:nirs4all.model",
                "controller_version": "0.10.0",
                "operator_kind": "model"
            }
        ]"#;
        let manifests_json = derive_controller_manifest_list_json(specs_json)
            .expect("host specs derive manifest list JSON");
        validate_controller_manifest_list_json(&manifests_json)
            .expect("derived manifest list validates");
        let manifests: Vec<ControllerManifest> =
            crate::strict_json_input(&manifests_json).expect("manifest list decodes");
        assert_eq!(manifests.len(), 2);
        assert_eq!(
            manifests[0].controller_id.as_str(),
            "controller:nirs4all.transform"
        );

        let duplicate_specs_json = r#"[
            {
                "controller_id": "controller:duplicate",
                "controller_version": "0.10.0",
                "operator_kind": "transform"
            },
            {
                "controller_id": "controller:duplicate",
                "controller_version": "0.10.0",
                "operator_kind": "model"
            }
        ]"#;
        let error = derive_controller_manifest_list_json(duplicate_specs_json)
            .expect_err("duplicate controller ids are rejected");
        assert!(error.to_string().contains("duplicate controller id"));
    }

    #[test]
    fn w10_training_contract_bindings_validate_and_project_fixtures() {
        Python::initialize();
        let request = include_str!(
            "../../../examples/fixtures/training/training_request_active_influence.v1.json"
        );
        validate_training_request_json(request).expect("training request validates");
        let projection = project_training_request_json(request).expect("training request projects");
        validate_training_contract_projection_json(&projection)
            .expect("native training projection validates");
        let projection_value: serde_json::Value = crate::strict_json_input(&projection).unwrap();
        assert_eq!(
            projection_value["request_id"],
            "training:fixture.active_influence"
        );
        let mut unknown_graph_field = projection_value.clone();
        unknown_graph_field["plan"]["graph_plan"]["graph"]["unknown_projection_field"] =
            serde_json::json!(true);
        let error = validate_training_contract_projection_json(
            &serde_json::to_string(&unknown_graph_field).unwrap(),
        )
        .expect_err("unknown nested graph fields are rejected");
        assert!(
            error
                .to_string()
                .contains("plan.graph_plan.graph.unknown_projection_field"),
            "{error}"
        );
        validate_parameter_projection_json(include_str!(
            "../../../examples/fixtures/training/parameter_projection_empty.v1.json"
        ))
        .expect("parameter projection validates");
        let duplicate_parameter_projection =
            include_str!("../../../examples/fixtures/training/parameter_projection_empty.v1.json")
                .replacen(
                    "\"schema_version\": 1",
                    "\"schema_version\": 1, \"schema_version\": 1",
                    1,
                );
        assert!(validate_parameter_projection_json(&duplicate_parameter_projection).is_err());
        let nfc_projection = projection.replacen('{', "{\"é\":1,\"e\\u0301\":2,", 1);
        assert!(validate_training_contract_projection_json(&nfc_projection).is_err());
        validate_cache_namespace_json(include_str!(
            "../../../examples/fixtures/training/cache_namespace_fit_cv.v1.json"
        ))
        .expect("cache namespace validates");
        validate_portable_predictor_package_json(include_str!(
            "../../../examples/fixtures/training/portable_predictor_package.v1.json"
        ))
        .expect("portable predictor package validates");
        validate_training_outcome_json(include_str!(
            "../../../examples/fixtures/training/training_outcome_refit.v1.json"
        ))
        .expect("training outcome validates");

        Python::attach(|py| {
            let module = PyModule::new(py, "_dag_ml_test").unwrap();
            _dag_ml(py, &module).unwrap();
            for export in [
                "validate_training_request_json",
                "project_training_request_json",
                "validate_training_contract_projection_json",
                "validate_parameter_projection_json",
                "validate_cache_namespace_json",
                "validate_portable_predictor_package_json",
                "align_named_source_rows_json",
                "validate_training_outcome_json",
                "execute_training_json",
                "build_conformal_presentation_v1_json",
                "run_cv_refit_predict_in_process",
                "read_native_results_v2_json",
                "write_native_results_v2_json",
                "TrainingResult",
            ] {
                assert!(
                    module.getattr(export).is_ok(),
                    "missing Python export {export}"
                );
            }
        });
    }

    #[test]
    fn contract_manifest_declares_binding_surface() {
        let manifest =
            crate::strict_json_input::<serde_json::Value>(&contract_manifest_json().unwrap())
                .unwrap();
        assert_eq!(manifest["crate"], "dag-ml");
        assert_eq!(manifest["version"], env!("CARGO_PKG_VERSION"));
        assert!(manifest["python_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("contract_manifest_json")));
        assert!(manifest["python_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("read_native_results_v2_json")));
        assert!(manifest["python_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("write_native_results_v2_json")));
        assert!(manifest["python_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("derive_controller_manifest_json")));
        assert!(manifest["python_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("project_training_request_json")));
        assert!(manifest["python_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("execute_training_json")));
        assert!(manifest["python_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("build_conformal_presentation_v1_json")));
        assert!(manifest["capabilities"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("build_conformal_presentation")));
        assert!(manifest["capabilities"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("terminal_prediction_relation_authority")));
        assert!(manifest["contracts"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!({
                "id": "coordinator_data_plan_envelope",
                "version": 2
            })));
        assert!(manifest["python_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("run_cv_refit_predict_in_process")));
        assert!(manifest["capabilities"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("read_native_results_v2")));
        assert!(manifest["capabilities"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("write_native_results_v2")));
        assert!(manifest["capabilities"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("owning_training_result")));
        assert!(manifest["wasm_exports"]
            .as_array()
            .unwrap()
            .contains(&serde_json::json!("derive_controller_manifest_list_json")));
        assert_eq!(
            manifest["shared"]["fold_set_fixture_fingerprint"],
            SHARED_FOLD_SET_FINGERPRINT
        );
    }
}
