// Auto-split from the former monolithic `runtime.rs` (pure refactor).
use std::collections::HashSet;
use std::hash::Hash;

use crate::Numbers;

use super::*;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DataMaterializationRequest {
    pub run_id: RunId,
    pub node_id: NodeId,
    pub input_name: String,
    pub phase: Phase,
    pub variant_id: Option<VariantId>,
    pub fold_id: Option<FoldId>,
    pub binding: crate::data::DataBinding,
    /// Separately attested cohort for top-level PREDICT, or an external-test
    /// companion read during FIT_CV or explicitly opted-in REFIT. It never
    /// contributes to a fitting view.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predict_cohort: Option<crate::data::PredictCohort>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DataProviderViewSpec {
    #[serde(default)]
    pub sample_ids: Option<Vec<SampleId>>,
    pub partition: DataRequestPartition,
    #[serde(default)]
    pub fold_id: Option<FoldId>,
    #[serde(default)]
    pub source_ids: Option<Vec<String>>,
    #[serde(default)]
    pub columns: Option<Vec<String>>,
    pub include_augmented: bool,
    pub include_excluded: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_view: Option<crate::data::BranchViewPlan>,
    #[serde(default)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

pub const DATA_OUTPUT_PROVENANCE_KEY: &str = "dag_ml_output";
pub const DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION: u32 = 1;
pub const DATA_OUTPUT_PROVENANCE_SCHEMA_ID: &str =
    "https://github.com/GBeurier/dag-ml/schemas/data_output_provenance.v1.schema.json";
pub const NODE_TASK_SCHEMA_VERSION: u32 = 1;
pub const NODE_TASK_SCHEMA_ID: &str =
    "https://github.com/GBeurier/dag-ml/schemas/node_task.v1.schema.json";
pub const NODE_RESULT_SCHEMA_VERSION: u32 = 1;
pub const NODE_RESULT_SCHEMA_ID: &str =
    "https://github.com/GBeurier/dag-ml/schemas/node_result.v1.schema.json";

pub(crate) fn default_data_output_provenance_schema_version() -> u32 {
    DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION
}

impl DataProviderViewSpec {
    pub fn validate(&self) -> Result<()> {
        validate_optional_ids("sample id", &self.sample_ids)?;
        validate_optional_strings("source id", &self.source_ids)?;
        validate_optional_strings("column", &self.columns)?;
        match self.partition {
            DataRequestPartition::FoldTrain | DataRequestPartition::FoldValidation => {
                if self.sample_ids.is_some() && self.fold_id.is_none() {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "data provider view {:?} with explicit sample ids requires a fold id",
                        self.partition
                    )));
                }
            }
            DataRequestPartition::FullTrain
            | DataRequestPartition::AllObservations
            | DataRequestPartition::Predict => {
                if self.fold_id.is_some() {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "data provider view {:?} must not carry a fold id",
                        self.partition
                    )));
                }
            }
        }
        for key in self.extra.keys() {
            if key.trim().is_empty() {
                return Err(DagMlError::RuntimeValidation(
                    "data provider view extra contains an empty key".to_string(),
                ));
            }
        }
        if let Some(branch_view) = &self.branch_view {
            branch_view.validate()?;
        }
        self.output_provenance()?;
        Ok(())
    }

    pub fn output_provenance(&self) -> Result<Option<DataOutputProvenance>> {
        let Some(value) = self.extra.get(DATA_OUTPUT_PROVENANCE_KEY) else {
            return Ok(None);
        };
        let provenance: DataOutputProvenance = serde_json::from_value(value.clone())?;
        provenance.validate()?;
        Ok(Some(provenance))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DataOutputProvenance {
    #[serde(default = "default_data_output_provenance_schema_version")]
    pub schema_version: u32,
    pub producer_node: NodeId,
    pub producer_port: String,
    pub producer_phase: Phase,
    #[serde(default)]
    pub variant_id: Option<VariantId>,
    #[serde(default)]
    pub fold_id: Option<FoldId>,
    #[serde(default)]
    pub shape_plan_fingerprint: Option<String>,
    #[serde(default)]
    pub aggregation_policy_fingerprint: Option<String>,
    #[serde(default)]
    pub feature_namespace: Option<String>,
    #[serde(default)]
    pub feature_schema_fingerprint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representation_plan: Option<RepresentationPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representation_replay_manifest: Option<RepresentationReplayManifest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representation_compatibility: Option<RepresentationCompatibilityReport>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relation_delta_fingerprint: Option<String>,
    #[serde(default)]
    pub shape_deltas: Vec<ShapeDelta>,
}

impl DataOutputProvenance {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION {
            return Err(DagMlError::RuntimeValidation(format!(
                "data output provenance for `{}` uses unsupported schema_version {}, expected {}",
                self.producer_node, self.schema_version, DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION
            )));
        }
        if self.producer_port.trim().is_empty() {
            return Err(DagMlError::RuntimeValidation(format!(
                "data output provenance for `{}` has empty producer_port",
                self.producer_node
            )));
        }
        validate_optional_fingerprint(
            "shape_plan_fingerprint",
            &self.shape_plan_fingerprint,
            &self.producer_node,
        )?;
        validate_optional_fingerprint(
            "aggregation_policy_fingerprint",
            &self.aggregation_policy_fingerprint,
            &self.producer_node,
        )?;
        validate_optional_fingerprint(
            "feature_schema_fingerprint",
            &self.feature_schema_fingerprint,
            &self.producer_node,
        )?;
        validate_optional_fingerprint(
            "relation_delta_fingerprint",
            &self.relation_delta_fingerprint,
            &self.producer_node,
        )?;
        if let Some(representation_plan) = &self.representation_plan {
            representation_plan.validate().map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "data output provenance for `{}` has invalid representation_plan: {error}",
                    self.producer_node
                ))
            })?;
        }
        if let Some(replay_manifest) = &self.representation_replay_manifest {
            replay_manifest.validate().map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "data output provenance for `{}` has invalid representation_replay_manifest: {error}",
                    self.producer_node
                ))
            })?;
        }
        if let Some(report) = &self.representation_compatibility {
            report.validate().map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "data output provenance for `{}` has invalid representation_compatibility: {error}",
                    self.producer_node
                ))
            })?;
        }
        if self
            .feature_namespace
            .as_ref()
            .is_some_and(|namespace| namespace.trim().is_empty())
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "data output provenance for `{}` has empty feature_namespace",
                self.producer_node
            )));
        }
        for delta in &self.shape_deltas {
            delta.validate()?;
            if delta.node_id != self.producer_node {
                return Err(DagMlError::RuntimeValidation(format!(
                    "data output provenance for `{}` contains shape delta for `{}`",
                    self.producer_node, delta.node_id
                )));
            }
        }
        if let Some(feature_schema_fingerprint) = &self.feature_schema_fingerprint {
            if let Some(last_feature_delta) = self
                .shape_deltas
                .iter()
                .rev()
                .find(|delta| delta.kind == ShapeDeltaKind::Feature)
            {
                if &last_feature_delta.after_fingerprint != feature_schema_fingerprint {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "data output provenance for `{}` has feature_schema_fingerprint `{feature_schema_fingerprint}` but last feature delta ends at `{}`",
                        self.producer_node, last_feature_delta.after_fingerprint
                    )));
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn validate_optional_fingerprint(
    label: &str,
    fingerprint: &Option<String>,
    producer_node: &NodeId,
) -> Result<()> {
    let Some(fingerprint) = fingerprint else {
        return Ok(());
    };
    if fingerprint.len() != 64
        || !fingerprint
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(DagMlError::RuntimeValidation(format!(
            "data output provenance for `{producer_node}` has invalid {label}"
        )));
    }
    Ok(())
}

/// Whether two identities are the same one. Most identities of a run are clones, which have
/// their text at one address: only the others are read.
pub(crate) fn same_id(left: &SampleId, right: &SampleId) -> bool {
    std::ptr::eq(left.as_str(), right.as_str()) || left == right
}

/// Whether two lists have the same samples in the same order.
pub(crate) fn same_ids(left: &[SampleId], right: &[SampleId]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| same_id(left, right))
}

/// Whether two lists without repetitions have the same samples, in any order.
pub(crate) fn same_samples(left: &[SampleId], right: &[SampleId]) -> bool {
    left.len() == right.len()
        && (same_ids(left, right)
            || left.iter().collect::<HashSet<_>>() == right.iter().collect::<HashSet<_>>())
}

pub(crate) fn validate_optional_ids<T>(label: &str, values: &Option<Vec<T>>) -> Result<()>
where
    T: Hash + Eq + ToString,
{
    let Some(values) = values else {
        return Ok(());
    };
    if values.is_empty() {
        return Err(DagMlError::RuntimeValidation(format!(
            "data provider view {label} list is empty"
        )));
    }
    let mut seen = HashSet::with_capacity(values.len());
    for value in values {
        if !seen.insert(value) {
            return Err(DagMlError::RuntimeValidation(format!(
                "data provider view has duplicate {label} `{}`",
                value.to_string()
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_optional_strings(label: &str, values: &Option<Vec<String>>) -> Result<()> {
    let Some(values) = values else {
        return Ok(());
    };
    if values.is_empty() {
        return Err(DagMlError::RuntimeValidation(format!(
            "data provider view {label} list is empty"
        )));
    }
    let mut seen = BTreeSet::new();
    for value in values {
        if value.trim().is_empty() {
            return Err(DagMlError::RuntimeValidation(format!(
                "data provider view contains an empty {label}"
            )));
        }
        if !seen.insert(value.as_str()) {
            return Err(DagMlError::RuntimeValidation(format!(
                "data provider view has duplicate {label} `{value}`"
            )));
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DataViewRequest {
    pub run_id: RunId,
    pub node_id: NodeId,
    pub input_name: String,
    pub phase: Phase,
    pub variant_id: Option<VariantId>,
    pub fold_id: Option<FoldId>,
    pub binding: crate::data::DataBinding,
    pub data_handle: HandleRef,
    pub view: DataProviderViewSpec,
    /// Stable identity of the selected provider view, independent of the
    /// estimator node, variant, and run id. Hosts may use it to detect a
    /// changed materialization when resuming the same data request.
    #[serde(default)]
    pub view_key: String,
    /// Scheduler-derived RNG stream for this view. A campaign without a root
    /// seed leaves it unset; dynamic providers must require one explicitly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view_seed: Option<u64>,
    /// The same separately attested cohort carried by the materialization
    /// request. The envelope-attested wrapper compares it exactly before a
    /// host provider can observe a data view.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predict_cohort: Option<crate::data::PredictCohort>,
}

/// Feature-content evidence for one scheduler-selected, host-owned view.
///
/// This receipt travels with the native task; it does not by itself prove that
/// an operator consumed the buffers. A dynamic controller must return matching
/// consumption evidence before its fit can be admitted.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataViewReceipt {
    pub handle: HandleRef,
    pub view_key: String,
    pub sample_ids: Vec<SampleId>,
    pub schema_fingerprint: String,
    pub content_fingerprint: String,
}

impl DataViewReceipt {
    pub fn validate_for(&self, request: &DataViewRequest, handle: &HandleRef) -> Result<()> {
        if self.sample_ids.is_empty() {
            return Err(DagMlError::RuntimeValidation(
                "data view receipt requires nonempty ordered sample IDs".to_string(),
            ));
        }
        if &self.handle != handle || self.view_key != request.view_key {
            return Err(DagMlError::RuntimeValidation(
                "data view receipt handle or key does not match the native request".to_string(),
            ));
        }
        if request.view.sample_ids.as_ref() != Some(&self.sample_ids) {
            return Err(DagMlError::RuntimeValidation(
                "data view receipt ordered sample IDs do not match the native request".to_string(),
            ));
        }
        for (label, fingerprint) in [
            ("schema", &self.schema_fingerprint),
            ("content", &self.content_fingerprint),
        ] {
            if fingerprint.len() != 64
                || !fingerprint
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "data view receipt {label} fingerprint must be lowercase SHA-256"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttestedDataView {
    pub handle: HandleRef,
    pub receipt: Option<DataViewReceipt>,
}

/// The measured targets of some training rows, row after row.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingTargets {
    pub sample_ids: Vec<SampleId>,
    pub values: Vec<f64>,
    /// Absent: every value is measured.
    pub mask: Option<Vec<bool>>,
    pub names: Vec<String>,
}

/// The workers of a run share its provider.
pub trait RuntimeDataProvider: Sync {
    fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef>;
    fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef>;
    /// Discard a view created for a callback/attestation that failed. Providers
    /// retaining view resources override this rollback hook.
    fn discard_view(&self, _handle: &HandleRef) -> Result<()> {
        Ok(())
    }
    /// Opt in before materialization so generated-view cohort guards can run
    /// without changing the historical static REFIT and FIT_CV paths.
    fn generated_views_enabled(&self) -> bool {
        false
    }
    /// Atomically return a view handle and its feature-content receipt.
    /// Existing fixed providers retain the handle-only contract by default.
    fn make_view_attested(&self, request: &DataViewRequest) -> Result<AttestedDataView> {
        Ok(AttestedDataView {
            handle: self.make_view(request)?,
            receipt: None,
        })
    }
    /// Snapshot the generated views attested by this provider so a durable
    /// host search can seal their content with each terminal candidate.
    fn generated_view_manifest(&self) -> Result<Option<serde_json::Value>> {
        Ok(None)
    }
    /// Preserve an explicit empty manifest when a candidate fails before its
    /// first successful generated-view receipt.
    fn generated_view_manifest_on_failure(&self) -> Result<Option<serde_json::Value>> {
        self.generated_view_manifest()
    }
    /// Attest the exact feature and target content bound to one training input.
    ///
    /// Legacy phase execution may return `None`; the native W1 training
    /// operation requires `Some` and compares it byte-for-byte with the signed
    /// [`TrainingDataIdentity`](crate::training::TrainingDataIdentity).
    fn training_data_identity(
        &self,
        _binding: &DataBinding,
    ) -> Result<Option<crate::training::TrainingDataIdentity>> {
        Ok(None)
    }
    fn coordinator_relations(&self, _binding: &DataBinding) -> Result<Option<Relations>> {
        Ok(None)
    }

    /// Explicit training universe for a REFIT-only campaign without folds.
    /// Providers opting in must derive these IDs from their attested training
    /// relations, never from an external PREDICT cohort. The default preserves
    /// historical provider-resolved views and all existing CV behavior.
    fn refit_sample_ids(&self, _binding: &DataBinding) -> Result<Option<Vec<SampleId>>> {
        Ok(None)
    }

    /// Return the separately attested cohort that may be consumed by one
    /// top-level PREDICT request. It is unavailable to every phase that can
    /// fit, validate, rank, or calibrate a model.
    fn predict_cohort(
        &self,
        _binding: &DataBinding,
        phase: Phase,
    ) -> Result<Option<crate::data::PredictCohort>> {
        validate_predict_cohort_phase(phase)?;
        Ok(None)
    }

    /// Optional separately attested external-test cohort for a non-fit FIT_CV or REFIT companion view.
    fn cv_test_cohort(&self, _binding: &DataBinding) -> Result<Option<crate::data::PredictCohort>> {
        Ok(None)
    }

    /// The rows to predict, in the order of their cohort, and whether `source` has each one:
    /// those of `predict_cohort` in PREDICT, else those of `cv_test_cohort`. None without such
    /// a cohort. This default reads `prediction_source_presence` of the relations. A provider
    /// that holds the presence beside the values reads it there.
    fn source_presence(
        &self,
        binding: &DataBinding,
        phase: Phase,
        source: &str,
    ) -> Result<Option<Vec<(SampleId, bool)>>> {
        let cohort = match phase {
            Phase::Predict => self.predict_cohort(binding, phase)?,
            _ => self.cv_test_cohort(binding)?,
        };
        let presence = cohort.map(|cohort| super::cohort_source_presence(&cohort, source));
        presence.transpose()
    }

    /// The measured targets of the training rows `samples`, for a score that needs their spread.
    /// No controller receives them. None when this provider has no numeric view or no target.
    /// This default reads the numeric view, and its features with it: a provider that reads the
    /// targets alone overrides it.
    fn training_targets(
        &self,
        binding: &DataBinding,
        samples: &[SampleId],
    ) -> Result<Option<TrainingTargets>> {
        targets_of_numeric_view(self, binding, samples)
    }

    /// Confirm that this provider can supply a numeric view to a numerical
    /// controller. The default refuses access to provider buffers.
    fn numeric_view_capability(&self) -> Result<()> {
        Err(DagMlError::RuntimeValidation(
            "runtime data provider does not implement the numeric view".to_string(),
        ))
    }

    /// Check the request, once, before [`Self::numeric_view`] gathers its rows.
    fn preflight_numeric_view(&self, request: &NumericViewRequest) -> Result<()> {
        request.validate()?;
        self.numeric_view_capability()
    }

    /// Return row-major numeric values for the scheduler-selected views. The
    /// provider resolves the identity-keyed views to rows and targets. It checks
    /// its features when it reads the dataset, not for each view. Views of the same
    /// rows can share their numbers: a clone of a [`NumericMatrix`] copies none.
    fn numeric_view(&self, _request: &NumericViewRequest) -> Result<NumericViewData> {
        Err(DagMlError::RuntimeValidation(
            "runtime data provider does not implement the numeric view".to_string(),
        ))
    }

    /// Fetch a second, separately scheduled prediction surface for an existing
    /// fit, after a check of its request. This default gathers the fit rows again:
    /// a provider with direct row access overrides it.
    /// The caller checks the returned rows with `validate_prediction`.
    fn numeric_prediction_view(&self, request: &NumericViewRequest) -> Result<NumericView> {
        self.preflight_numeric_view(request)?;
        self.numeric_view(request)?.prediction.ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "numeric provider omitted the requested prediction view".into(),
            )
        })
    }
}

fn validate_predict_cohort_phase(phase: Phase) -> Result<()> {
    if phase != Phase::Predict {
        return Err(DagMlError::RuntimeValidation(format!(
            "predict cohort may be requested only during PREDICT, got {phase:?}"
        )));
    }
    Ok(())
}

/// Row-major `f64` matrix passed from a capable provider to a numerical
/// controller within the Rust runtime. Its clones share the numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericMatrix {
    pub values: Numbers,
    pub rows: usize,
    pub cols: usize,
}

impl NumericMatrix {
    /// Check the dimensions and that every cell is a finite number.
    pub fn validate(&self, label: &str) -> Result<()> {
        self.check(label, f64::is_finite, "a non-finite value")
    }

    /// Check a matrix of features, where NaN is a missing value.
    pub fn validate_features(&self, label: &str) -> Result<()> {
        self.check(label, |value| !value.is_infinite(), "an infinite value")
    }

    fn check(&self, label: &str, valid: impl Fn(f64) -> bool, found: &str) -> Result<()> {
        self.validate_shape(label)?;
        if self.values.iter().any(|value| !valid(*value)) {
            return Err(DagMlError::RuntimeValidation(format!(
                "numeric view {label} matrix contains {found}"
            )));
        }
        Ok(())
    }

    /// Check the dimensions, without a look at the cells.
    fn validate_shape(&self, label: &str) -> Result<()> {
        if self.rows > 0 && self.cols == 0 && self.values.is_empty() {
            return Err(DagMlError::RuntimeValidation(format!(
                "numeric view {label} matrix has no column: the step before keeps none"
            )));
        }
        if self.rows == 0
            || self.cols == 0
            || self.rows.checked_mul(self.cols) != Some(self.values.len())
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "numeric view {label} matrix has invalid row-major dimensions"
            )));
        }
        Ok(())
    }
}

/// One identity-keyed dataset returned by the numeric view provider.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericView {
    /// Sample-major observed-target validity, absent means all cells observed.
    pub y_validity_masks: Option<Vec<Vec<bool>>>,
    pub sample_ids: Vec<SampleId>,
    /// The features. NaN is a missing value.
    pub x: NumericMatrix,
    /// Targets are required for fitting/CV scoring, but deliberately absent
    /// for production PREDICT.  A predictor must never require labels merely
    /// to materialize an inference cohort.
    pub y: Option<NumericMatrix>,
    pub target_names: Vec<String>,
}

impl NumericView {
    /// Check rows that no one checked before, such as the answer of a controller.
    pub fn validate(&self, label: &str, require_targets: bool) -> Result<()> {
        self.x.validate_features(&format!("{label}.x"))?;
        self.validate_rows(label, require_targets)?;
        self.validate_unique(label)
    }

    /// Check rows whose features were checked with their dataset: everything of
    /// [`Self::validate`] except the cells of `x` and the repeated samples.
    fn validate_rows(&self, label: &str, require_targets: bool) -> Result<()> {
        self.x.validate_shape(&format!("{label}.x"))?;
        if self.sample_ids.len() != self.x.rows {
            return Err(DagMlError::RuntimeValidation(format!(
                "numeric view {label} rows do not match sample identities"
            )));
        }
        if ((require_targets || self.y.is_some()) && self.target_names.is_empty())
            || self.target_names.iter().any(|name| name.trim().is_empty())
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "numeric view {label} has invalid target names"
            )));
        }
        match &self.y {
            Some(y) => {
                y.validate(&format!("{label}.y"))?;
                if self.sample_ids.len() != y.rows || self.target_names.len() != y.cols {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "numeric view {label} targets do not match sample identities or target names"
                    )));
                }
            }
            None if require_targets => {
                return Err(DagMlError::RuntimeValidation(format!(
                    "numeric view {label} requires targets for fitting or CV scoring"
                )))
            }
            None => {}
        }
        if let Some(masks) = &self.y_validity_masks {
            if self.y.is_none()
                || masks.len() != self.sample_ids.len()
                || masks.iter().any(|row| row.len() != self.target_names.len())
            {
                return Err(DagMlError::RuntimeValidation(format!(
                    "{label} target validity masks disagree with targets"
                )));
            }
        }
        Ok(())
    }

    fn validate_unique(&self, label: &str) -> Result<()> {
        let mut seen = HashSet::with_capacity(self.sample_ids.len());
        if !self.sample_ids.iter().all(|id| seen.insert(id)) {
            return Err(DagMlError::RuntimeValidation(format!(
                "numeric view {label} contains duplicate sample identities"
            )));
        }
        Ok(())
    }
}

/// Scheduler-owned view selection for a numeric view request.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericViewRequest {
    pub node_id: NodeId,
    pub phase: Phase,
    pub variant_id: Option<VariantId>,
    pub fold_id: Option<FoldId>,
    /// The exact signed data-plan binding selected by the scheduler.  Native
    /// numerical adapters must not manufacture a dataset from sample IDs.
    pub binding: DataBinding,
    /// Complete training identity attested by the provider for `binding`.
    ///
    /// FIT_CV and REFIT require this evidence because they fit or score against
    /// targets. A fresh PREDICT cohort may legitimately be X-only, in which
    /// case the scheduler's replay-envelope path carries the nullable target
    /// evidence and this field is `None`. No synthetic target fingerprint is
    /// permitted to fill that gap.
    pub identity: Option<crate::training::TrainingDataIdentity>,
    /// X-only PLAN or REFIT of a method that consumes no target.
    pub feature_only: bool,
    pub fit_view: DataProviderViewSpec,
    pub prediction_view: Option<DataProviderViewSpec>,
}

impl NumericViewRequest {
    pub fn validate(&self) -> Result<()> {
        self.binding.validate()?;
        match &self.identity {
            Some(identity) => {
                identity.validate()?;
                if identity.requirement_key
                    != crate::data::data_binding_requirement_key(
                        &self.binding.node_id,
                        &self.binding.input_name,
                    )
                {
                    return Err(DagMlError::RuntimeValidation(
                        "numeric view identity is not bound to its data binding".to_string(),
                    ));
                }
            }
            None if self.phase != Phase::Predict && !self.feature_only => {
                return Err(DagMlError::RuntimeValidation(
                    "numeric view FIT_CV/REFIT requires a target-bound training data identity"
                        .to_string(),
                ));
            }
            None => {}
        }
        self.fit_view.validate()?;
        if let Some(view) = &self.prediction_view {
            view.validate()?;
        }
        Ok(())
    }
}

/// Provider response to a numeric view request.
#[derive(Clone, Debug, PartialEq)]
pub struct NumericViewData {
    pub fit: NumericView,
    pub prediction: Option<NumericView>,
}

impl NumericViewData {
    /// Check the rows of a provider against their request, which
    /// [`RuntimeDataProvider::preflight_numeric_view`] checked.
    pub fn validate_for(&self, request: &NumericViewRequest) -> Result<()> {
        self.fit.validate_rows(
            "fit",
            request.phase != Phase::Predict && !request.feature_only,
        )?;
        if let Some(expected_sample_ids) = &request.fit_view.sample_ids {
            // A checked request names each sample once.
            if !same_ids(&self.fit.sample_ids, expected_sample_ids) {
                return Err(DagMlError::RuntimeValidation(
                    "numeric view fit rows do not exactly match the scheduler-selected identity view".to_string(),
                ));
            }
        } else if request.phase != Phase::Predict {
            return Err(DagMlError::RuntimeValidation(
                "numeric view fit view must carry scheduler-selected sample identities".to_string(),
            ));
        } else {
            self.fit.validate_unique("fit")?;
        }
        if let Some(prediction) = &self.prediction {
            request.validate_prediction(&self.fit, prediction)?;
        }
        if request.prediction_view.is_some() != self.prediction.is_some() {
            return Err(DagMlError::RuntimeValidation(
                "numeric view provider did not return exactly the requested prediction view"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

/// One host-materialized X-only cohort offered to the native numeric
/// controller for a fresh PREDICT replay.
///
/// The feature-content fingerprint is intentionally carried separately from
/// the numeric matrix: Core binds it to the signed external envelope, while
/// the production IO provider remains the authority that derives it from its
/// source bytes. This runtime layer neither synthesizes targets nor invents a
/// feature-content hash.
pub const NUMERIC_PREDICT_CONTENT_PROFILE: &str = "n4a-matrix-f64-le.v1";

/// Compute the published X-only content identity for a numeric cohort.
///
/// The preimage is the ASCII profile plus NUL, two little-endian `u64`
/// dimensions and each IEEE-754 `f64` bit-pattern in row-major order. A missing
/// value is the quiet NaN `0x7ff8000000000000`.
/// It deliberately does not include sample identities or targets: those have
/// their own signed envelope/relation proofs.
pub fn numeric_predict_feature_content_fingerprint(matrix: &NumericMatrix) -> Result<String> {
    matrix.validate_features("PREDICT feature fingerprint")?;
    let rows = u64::try_from(matrix.rows).map_err(|_| {
        DagMlError::RuntimeValidation(
            "portable numeric PREDICT matrix row count does not fit the content identity profile"
                .to_string(),
        )
    })?;
    let cols = u64::try_from(matrix.cols).map_err(|_| {
        DagMlError::RuntimeValidation(
            "portable numeric PREDICT matrix column count does not fit the content identity profile"
                .to_string(),
        )
    })?;
    let mut hasher = Sha256::new();
    hasher.update(NUMERIC_PREDICT_CONTENT_PROFILE.as_bytes());
    hasher.update([0]);
    hasher.update(rows.to_le_bytes());
    hasher.update(cols.to_le_bytes());
    for value in &matrix.values {
        let value = if value.is_nan() { f64::NAN } else { *value };
        hasher.update(value.to_bits().to_le_bytes());
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[derive(Clone, Debug, PartialEq)]
pub struct NumericPredictInput {
    /// Must be [`NUMERIC_PREDICT_CONTENT_PROFILE`].
    pub data_content_profile: String,
    pub data_content_fingerprint: String,
    pub dataset: NumericView,
}

/// Native, in-memory data provider for target-free numeric PREDICT.
///
/// It is deliberately PREDICT-only: training must use a provider that can
/// produce the complete target-bound [`crate::training::TrainingDataIdentity`]. The provider
/// owns only row-major values already materialized by the upstream IO layer;
/// it delegates data/view handles and envelope identity checks to the normal
/// runtime provider rather than bypassing the scheduler.
#[derive(Debug)]
pub struct NumericPredictDataProvider {
    inner: EnvelopeAttestedRuntimeDataProvider<crate::data::InMemoryDataProvider>,
    inputs: BTreeMap<String, NumericPredictInput>,
}

impl NumericPredictDataProvider {
    pub fn new<I>(
        owner_controller: ControllerId,
        bindings: I,
        envelopes: BTreeMap<String, ExternalDataPlanEnvelope>,
        inputs: BTreeMap<String, NumericPredictInput>,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = DataBinding>,
    {
        let bindings = bindings.into_iter().collect::<Vec<_>>();
        let expected_keys = bindings
            .iter()
            .map(|binding| data_binding_requirement_key(&binding.node_id, &binding.input_name))
            .collect::<BTreeSet<_>>();
        let input_keys = inputs.keys().cloned().collect::<BTreeSet<_>>();
        if input_keys.is_empty() || !input_keys.is_subset(&expected_keys) {
            return Err(DagMlError::RuntimeValidation(format!(
                "portable numeric PREDICT inputs must name registered runtime bindings (unexpected: [{}])",
                input_keys
                    .difference(&expected_keys)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", "),
            )));
        }
        for (key, input) in &inputs {
            input.dataset.validate("predict input", false)?;
            if input.data_content_profile != NUMERIC_PREDICT_CONTENT_PROFILE {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable numeric PREDICT input `{key}` has unsupported feature content profile `{}`",
                    input.data_content_profile,
                )));
            }
            let actual_fingerprint = numeric_predict_feature_content_fingerprint(&input.dataset.x)?;
            if input.data_content_fingerprint != actual_fingerprint {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable numeric PREDICT input `{key}` feature content fingerprint does not match its row-major f64 values"
                )));
            }
            if input.dataset.y.is_some() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable numeric PREDICT input `{key}` must not carry targets"
                )));
            }
            let envelope = envelopes.get(key).ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "portable numeric PREDICT input `{key}` has no external envelope"
                ))
            })?;
            envelope.validate()?;
            let expected_fingerprint =
                envelope
                    .data_content_fingerprint
                    .as_deref()
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation(format!(
                    "portable numeric PREDICT envelope `{key}` has no feature content fingerprint"
                ))
                    })?;
            if input.data_content_fingerprint != expected_fingerprint {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable numeric PREDICT input `{key}` feature content fingerprint does not match its envelope"
                )));
            }
            if envelope.target_content_fingerprint.is_some() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "portable numeric PREDICT input `{key}` requires a target-free envelope"
                )));
            }
        }

        let mut raw = crate::data::InMemoryDataProvider::new(owner_controller);
        for envelope in envelopes.values().cloned() {
            raw.register_envelope(envelope)?;
        }
        let inner = EnvelopeAttestedRuntimeDataProvider::new(raw, bindings, envelopes)?;
        Ok(Self { inner, inputs })
    }

    fn input_for(&self, request: &NumericViewRequest) -> Result<&NumericPredictInput> {
        request.validate()?;
        if request.phase != Phase::Predict || request.identity.is_some() {
            return Err(DagMlError::RuntimeValidation(
                "portable numeric target-free provider supports only PREDICT without a training identity"
                    .to_string(),
            ));
        }
        if request.prediction_view.is_some() {
            return Err(DagMlError::RuntimeValidation(
                "portable numeric target-free provider does not support FIT_CV validation views"
                    .to_string(),
            ));
        }
        let key =
            data_binding_requirement_key(&request.binding.node_id, &request.binding.input_name);
        let input = self.inputs.get(&key).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "portable numeric target-free provider has no input for `{key}`"
            ))
        })?;
        if let Some(expected_sample_ids) = &request.fit_view.sample_ids {
            if !same_ids(&input.dataset.sample_ids, expected_sample_ids) {
                return Err(DagMlError::RuntimeValidation(
                    "portable numeric target-free input rows do not match the scheduler-selected identity view"
                        .to_string(),
                ));
            }
        }
        Ok(input)
    }
}

impl RuntimeDataProvider for NumericPredictDataProvider {
    fn discard_view(&self, handle: &HandleRef) -> Result<()> {
        self.inner.discard_view(handle)
    }
    fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
        self.inner.materialize(request)
    }

    fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
        self.inner.make_view(request)
    }

    fn make_view_attested(&self, request: &DataViewRequest) -> Result<AttestedDataView> {
        self.inner.make_view_attested(request)
    }

    fn training_data_identity(
        &self,
        binding: &DataBinding,
    ) -> Result<Option<crate::training::TrainingDataIdentity>> {
        self.inner.training_data_identity(binding)
    }

    fn coordinator_relations(&self, binding: &DataBinding) -> Result<Option<Relations>> {
        self.inner.coordinator_relations(binding)
    }

    fn predict_cohort(
        &self,
        binding: &DataBinding,
        phase: Phase,
    ) -> Result<Option<crate::data::PredictCohort>> {
        self.inner.predict_cohort(binding, phase)
    }

    fn cv_test_cohort(&self, binding: &DataBinding) -> Result<Option<crate::data::PredictCohort>> {
        self.inner.cv_test_cohort(binding)
    }

    fn source_presence(
        &self,
        binding: &DataBinding,
        phase: Phase,
        source: &str,
    ) -> Result<Option<Vec<(SampleId, bool)>>> {
        self.inner.source_presence(binding, phase, source)
    }

    fn numeric_view_capability(&self) -> Result<()> {
        Ok(())
    }

    fn preflight_numeric_view(&self, request: &NumericViewRequest) -> Result<()> {
        self.input_for(request)?;
        Ok(())
    }

    fn numeric_view(&self, request: &NumericViewRequest) -> Result<NumericViewData> {
        let input = self.input_for(request)?;
        Ok(NumericViewData {
            fit: input.dataset.clone(),
            prediction: None,
        })
    }
}

impl NumericViewRequest {
    /// Check the exact scheduled identities and schema against the original
    /// fit for validation and independently materialized test cohorts alike.
    /// The request itself was checked before its rows were gathered.
    pub fn validate_prediction(&self, fit: &NumericView, prediction: &NumericView) -> Result<()> {
        prediction.validate_rows("prediction", self.phase == Phase::FitCv)?;
        if !same_ids(&prediction.sample_ids, self.prediction_view_sample_ids()?) {
            return Err(DagMlError::RuntimeValidation(
                "numeric view prediction rows do not exactly match the scheduler-selected identity view".to_string(),
            ));
        }
        if prediction.x.cols != fit.x.cols
            || prediction.target_names != fit.target_names
            || matches!((&prediction.y, &fit.y), (Some(left), Some(right)) if left.cols != right.cols)
        {
            return Err(DagMlError::RuntimeValidation(
                "numeric view prediction schema differs from fit schema".to_string(),
            ));
        }
        Ok(())
    }

    fn prediction_view_sample_ids(&self) -> Result<&[SampleId]> {
        self.prediction_view
            .as_ref()
            .and_then(|view| view.sample_ids.as_deref())
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "numeric view prediction view must carry scheduler-selected sample identities"
                        .to_string(),
                )
            })
    }
}

#[derive(Debug)]
struct EnvelopeAttestation {
    binding: DataBinding,
    envelope: ExternalDataPlanEnvelope,
    /// `None` is valid only for a target-free fresh PREDICT envelope. Training
    /// execution requests the identity through `RuntimeDataProvider` and
    /// rejects absence before any numerical controller is invoked.
    identity: Option<crate::training::TrainingDataIdentity>,
}

/// Owns a host data provider while supplying envelope-backed identities at the
/// runtime trust boundary. A complete training identity is available only
/// when the envelope carries feature, target and relation fingerprints.
///
/// Construction validates the complete binding/envelope set before the inner
/// provider can be invoked. Runtime calls are delegated only when their full
/// [`DataBinding`] is field-for-field equal to the binding registered for the
/// rendered V1 requirement key.
#[derive(Debug)]
pub struct EnvelopeAttestedRuntimeDataProvider<P> {
    inner: P,
    attestations: BTreeMap<String, EnvelopeAttestation>,
}

impl<P> EnvelopeAttestedRuntimeDataProvider<P> {
    pub fn new<I>(
        inner: P,
        bindings: I,
        mut envelopes: BTreeMap<String, ExternalDataPlanEnvelope>,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = DataBinding>,
    {
        let mut bindings_by_key: BTreeMap<String, DataBinding> = BTreeMap::new();
        for binding in bindings {
            binding.validate()?;
            let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
            if let Some(previous) = bindings_by_key.get(&key) {
                let detail = if previous.node_id == binding.node_id
                    && previous.input_name == binding.input_name
                {
                    "duplicates the same coordinates"
                } else {
                    "uses distinct coordinates that collide under the V1 node.input spelling"
                };
                return Err(DagMlError::RuntimeValidation(format!(
                    "data binding requirement key `{key}` {detail}"
                )));
            }
            bindings_by_key.insert(key, binding);
        }

        let expected_keys = bindings_by_key.keys().cloned().collect::<BTreeSet<_>>();
        let actual_keys = envelopes.keys().cloned().collect::<BTreeSet<_>>();
        if expected_keys != actual_keys {
            let missing = expected_keys
                .difference(&actual_keys)
                .cloned()
                .collect::<Vec<_>>();
            let unexpected = actual_keys
                .difference(&expected_keys)
                .cloned()
                .collect::<Vec<_>>();
            return Err(DagMlError::RuntimeValidation(format!(
                "attested data envelopes must exactly cover runtime bindings (missing: [{}]; unexpected: [{}])",
                missing.join(", "),
                unexpected.join(", ")
            )));
        }

        let mut attestations = BTreeMap::new();
        for (key, binding) in bindings_by_key {
            let envelope = envelopes
                .remove(&key)
                .expect("exact key coverage was checked above");
            let identity = if envelope.relation_fingerprint.is_some()
                && envelope.data_content_fingerprint.is_some()
                && envelope.target_content_fingerprint.is_some()
            {
                Some(
                    crate::training::TrainingDataIdentity::from_binding_envelope(
                        &binding, &envelope,
                    )?,
                )
            } else {
                binding.validate_envelope(&envelope)?;
                None
            };
            attestations.insert(
                key,
                EnvelopeAttestation {
                    binding,
                    envelope,
                    identity,
                },
            );
        }

        Ok(Self {
            inner,
            attestations,
        })
    }

    pub fn inner(&self) -> &P {
        &self.inner
    }

    pub fn into_inner(self) -> P {
        self.inner
    }

    fn attestation_for_binding(&self, binding: &DataBinding) -> Result<&EnvelopeAttestation> {
        binding.validate()?;
        let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
        let attestation = self.attestations.get(&key).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "runtime data binding `{key}` has no registered envelope attestation"
            ))
        })?;
        if attestation.binding != *binding {
            return Err(DagMlError::RuntimeValidation(format!(
                "runtime data binding `{key}` does not exactly match its attested binding"
            )));
        }
        Ok(attestation)
    }

    fn validate_request_binding(
        &self,
        node_id: &NodeId,
        input_name: &str,
        binding: &DataBinding,
    ) -> Result<()> {
        if node_id != &binding.node_id || input_name != binding.input_name {
            return Err(DagMlError::RuntimeValidation(format!(
                "runtime data request coordinates `{node_id}.{input_name}` do not match binding `{}`",
                data_binding_requirement_key(&binding.node_id, &binding.input_name)
            )));
        }
        self.attestation_for_binding(binding)?;
        Ok(())
    }

    fn validate_predict_cohort_request(
        &self,
        binding: &DataBinding,
        phase: Phase,
        supplied: &Option<crate::data::PredictCohort>,
    ) -> Result<()> {
        let attestation = self.attestation_for_binding(binding)?;
        match phase {
            Phase::Predict | Phase::FitCv => {
                if let Some(cohort) = supplied {
                    cohort.validate()?;
                    if phase == Phase::FitCv
                        && cohort.role != crate::data::PredictCohortRole::ExternalTest
                    {
                        return Err(DagMlError::RuntimeValidation(
                            "FIT_CV may read only an external_test cohort".to_string(),
                        ));
                    }
                }
                if (phase == Phase::Predict || supplied.is_some())
                    && supplied != &attestation.envelope.predict_cohort
                {
                    return Err(DagMlError::RuntimeValidation(format!(
                    "predict cohort for runtime binding `{}` does not exactly match its envelope attestation",
                        data_binding_requirement_key(&binding.node_id, &binding.input_name)
                    )));
                }
            }
            Phase::Refit if binding.view_policy.include_refit_test_view => {
                if let Some(cohort) = supplied {
                    cohort.validate()?;
                    if cohort.role != crate::data::PredictCohortRole::ExternalTest {
                        return Err(DagMlError::RuntimeValidation(
                            "REFIT may read only an external_test companion cohort".to_string(),
                        ));
                    }
                    if supplied != &attestation.envelope.predict_cohort {
                        return Err(DagMlError::RuntimeValidation(format!(
                            "predict cohort for runtime binding `{}` does not exactly match its envelope attestation",
                            data_binding_requirement_key(&binding.node_id, &binding.input_name)
                        )));
                    }
                }
            }
            _ if supplied.is_some() => {
                return Err(DagMlError::RuntimeValidation(format!(
                    "runtime binding `{}` carries a PREDICT cohort during non-PREDICT phase {phase:?}",
                    data_binding_requirement_key(&binding.node_id, &binding.input_name)
                )));
            }
            _ => {}
        }
        Ok(())
    }

    fn validate_refit_test_view_request(request: &DataViewRequest) -> Result<()> {
        if request.phase == Phase::Refit {
            if let Some(cohort) = request.predict_cohort.as_ref() {
                if request.view.partition != DataRequestPartition::Predict
                    || request.view.sample_ids.as_ref() != Some(&cohort.physical_sample_ids)
                    || request.view.include_augmented
                {
                    return Err(DagMlError::RuntimeValidation(
                        "REFIT external_test companion requires a PREDICT view with exact cohort sample IDs and no augmented rows"
                            .to_string(),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// The training targets of a provider that gives its numeric view.
fn targets_of_numeric_view<P: RuntimeDataProvider + ?Sized>(
    provider: &P,
    binding: &DataBinding,
    samples: &[SampleId],
) -> Result<Option<TrainingTargets>> {
    let identity = provider.training_data_identity(binding)?;
    if identity.is_none() || provider.numeric_view_capability().is_err() {
        return Ok(None);
    }
    let view = provider.numeric_view(&NumericViewRequest {
        node_id: binding.node_id.clone(),
        phase: Phase::Plan,
        variant_id: None,
        fold_id: None,
        binding: binding.clone(),
        identity,
        feature_only: false,
        fit_view: DataProviderViewSpec {
            sample_ids: Some(samples.to_vec()),
            partition: DataRequestPartition::FullTrain,
            fold_id: None,
            source_ids: None,
            columns: None,
            include_augmented: false,
            include_excluded: false,
            branch_view: None,
            extra: BTreeMap::new(),
        },
        prediction_view: None,
    })?;
    let NumericView {
        sample_ids,
        y,
        y_validity_masks,
        target_names,
        ..
    } = view.fit;
    Ok(y.map(|y| TrainingTargets {
        sample_ids,
        values: y.values.into_vec(),
        mask: y_validity_masks.map(|masks| masks.concat()),
        names: target_names,
    }))
}

impl<P: RuntimeDataProvider> RuntimeDataProvider for EnvelopeAttestedRuntimeDataProvider<P> {
    fn training_targets(
        &self,
        binding: &DataBinding,
        samples: &[SampleId],
    ) -> Result<Option<TrainingTargets>> {
        // The attestation knows the identity of the data, which the inner provider may not.
        match self.inner.training_targets(binding, samples)? {
            Some(targets) => Ok(Some(targets)),
            None => targets_of_numeric_view(self, binding, samples),
        }
    }

    fn discard_view(&self, handle: &HandleRef) -> Result<()> {
        self.inner.discard_view(handle)
    }
    fn generated_views_enabled(&self) -> bool {
        self.inner.generated_views_enabled()
    }

    fn generated_view_manifest(&self) -> Result<Option<serde_json::Value>> {
        self.inner.generated_view_manifest()
    }

    fn generated_view_manifest_on_failure(&self) -> Result<Option<serde_json::Value>> {
        self.inner.generated_view_manifest_on_failure()
    }

    fn refit_sample_ids(
        &self,
        binding: &crate::data::DataBinding,
    ) -> Result<Option<Vec<crate::SampleId>>> {
        self.inner.refit_sample_ids(binding)
    }

    fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
        self.validate_request_binding(&request.node_id, &request.input_name, &request.binding)?;
        self.validate_predict_cohort_request(
            &request.binding,
            request.phase,
            &request.predict_cohort,
        )?;
        self.inner.materialize(request)
    }

    fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
        request.view.validate()?;
        self.validate_request_binding(&request.node_id, &request.input_name, &request.binding)?;
        self.validate_predict_cohort_request(
            &request.binding,
            request.phase,
            &request.predict_cohort,
        )?;
        Self::validate_refit_test_view_request(request)?;
        self.inner.make_view(request)
    }

    fn make_view_attested(&self, request: &DataViewRequest) -> Result<AttestedDataView> {
        request.view.validate()?;
        self.validate_request_binding(&request.node_id, &request.input_name, &request.binding)?;
        self.validate_predict_cohort_request(
            &request.binding,
            request.phase,
            &request.predict_cohort,
        )?;
        Self::validate_refit_test_view_request(request)?;
        self.inner.make_view_attested(request)
    }

    fn training_data_identity(
        &self,
        binding: &DataBinding,
    ) -> Result<Option<crate::training::TrainingDataIdentity>> {
        Ok(self.attestation_for_binding(binding)?.identity.clone())
    }

    fn coordinator_relations(&self, binding: &DataBinding) -> Result<Option<Relations>> {
        Ok(self
            .attestation_for_binding(binding)?
            .envelope
            .coordinator_relations
            .clone())
    }

    fn predict_cohort(
        &self,
        binding: &DataBinding,
        phase: Phase,
    ) -> Result<Option<crate::data::PredictCohort>> {
        validate_predict_cohort_phase(phase)?;
        Ok(self
            .attestation_for_binding(binding)?
            .envelope
            .predict_cohort
            .clone())
    }

    fn cv_test_cohort(&self, binding: &DataBinding) -> Result<Option<crate::data::PredictCohort>> {
        let cohort = self
            .attestation_for_binding(binding)?
            .envelope
            .predict_cohort
            .clone();
        match cohort {
            Some(cohort) if cohort.role == crate::data::PredictCohortRole::ExternalTest => {
                Ok(Some(cohort))
            }
            _ => Ok(None),
        }
    }

    fn source_presence(
        &self,
        binding: &DataBinding,
        phase: Phase,
        source: &str,
    ) -> Result<Option<Vec<(SampleId, bool)>>> {
        self.inner.source_presence(binding, phase, source)
    }

    fn numeric_view_capability(&self) -> Result<()> {
        self.inner.numeric_view_capability()
    }

    fn preflight_numeric_view(&self, request: &NumericViewRequest) -> Result<()> {
        request.validate()?;
        self.inner.preflight_numeric_view(request)
    }

    fn numeric_view(&self, request: &NumericViewRequest) -> Result<NumericViewData> {
        self.inner.numeric_view(request)
    }

    fn numeric_prediction_view(&self, request: &NumericViewRequest) -> Result<NumericView> {
        request.validate()?;
        self.inner.numeric_prediction_view(request)
    }
}

pub trait RuntimeController: Send + Sync {
    /// Materialize owned training controls once per controller in the plan.
    /// Return the nodes whose Fit patches were consumed.
    fn admit_training_request(
        &self,
        _plan: &mut ExecutionPlan,
        _request: &crate::TrainingRequest,
    ) -> Result<BTreeSet<NodeId>> {
        Ok(BTreeSet::new())
    }

    /// Admit a native HPO operation before provider access.
    fn admit_native_hpo(
        &self,
        _plan: &ExecutionPlan,
        _operation: &serde_json::Value,
    ) -> Result<()> {
        Err(DagMlError::RuntimeValidation(
            "this controller does not implement native HPO".to_string(),
        ))
    }

    fn controller_id(&self) -> &ControllerId;
    fn invoke(&self, task: &NodeTask) -> Result<NodeResult>;
    /// A controller serving several operators can declare which ones ignore the task seed.
    fn trial_rng_policy(&self, node: &NodePlan) -> crate::RngPolicy {
        node.rng_policy
    }

    /// Make the same handles readable in the next trial before the previous run is released.
    /// Only controllers that keep data by run and variant need to bind them again.
    fn share_trial_output(
        &self,
        _from: (&RunId, &VariantId),
        _to: (&RunId, &VariantId),
        _outputs: &BTreeMap<String, HandleRef>,
    ) -> Result<()> {
        Ok(())
    }

    /// Retain transient buffers for this run and variant. Concurrent candidates
    /// share a run ID. Dropping the last context for one variant must not
    /// invalidate another variant's handles or retain abandoned fit buffers.
    fn retain_run_resources(
        &self,
        _run_id: &RunId,
        _variant_id: Option<&VariantId>,
    ) -> Result<Option<std::sync::Arc<dyn std::fmt::Debug + Send + Sync>>> {
        Ok(None)
    }

    /// What the calls on this thread since the last request noted beside their results,
    /// such as the facts behind a warning. The run gives it to [`Self::record_notes`]
    /// when it takes the results, which may be on another thread or in a later process.
    fn take_notes(&self) -> Result<Option<serde_json::Value>> {
        Ok(None)
    }

    fn record_notes(&self, _notes: serde_json::Value) -> Result<()> {
        Ok(())
    }

    /// Export a raw, portable artifact payload after REFIT.  The scheduler
    /// immediately transfers this into the durable bundle; implementations
    /// must not rely on the returned handle surviving a process boundary.
    fn export_artifact_payload(&self, _artifact_id: &ArtifactId) -> Result<Option<StateBytes>> {
        Ok(None)
    }

    /// Optional feature indices from a controller-owned REFIT artifact.
    fn refit_selected_feature_indices(&self, _payload: &[u8]) -> Result<Option<Vec<i64>>> {
        Ok(None)
    }

    /// Whether a data-only fit needs the target content attested by its input.
    fn requires_refit_target(&self, _node: &NodePlan) -> Result<bool> {
        Ok(false)
    }

    /// Materialize a durable raw artifact payload in this controller's fresh
    /// process-local runtime.  The payload is owned by the bundle; the
    /// returned handle is deliberately ephemeral and is only valid for the
    /// current replay invocation.  Controllers that do not publish raw
    /// portable artifacts keep the default fail-closed implementation.
    fn hydrate_artifact_payload(
        &self,
        _request: &ArtifactMaterializationRequest,
        _payload: &StateBytes,
    ) -> Result<HandleRef> {
        Err(DagMlError::RuntimeValidation(format!(
            "runtime controller `{}` cannot hydrate a raw portable artifact payload",
            self.controller_id()
        )))
    }

    /// Release an invocation-local handle previously returned by
    /// [`Self::hydrate_artifact_payload`]. Replay calls this exactly once when
    /// execution finishes or aborts; implementations must accept a handle
    /// that the controller already consumed during successful invocation.
    fn release_hydrated_artifact_payload(&self, _handle: &HandleRef) -> Result<()> {
        Err(DagMlError::RuntimeValidation(format!(
            "runtime controller `{}` cannot release a hydrated raw portable artifact payload",
            self.controller_id()
        )))
    }

    /// Class ids the most recent classifier fit of `node_id` in `phase` and
    /// `fold_id` actually learned (after its pipeline's intermediate roles and
    /// sample filters), recorded once at fit and taken once by the owner
    /// classification bank. Opt-in; other controllers report no class domain.
    fn take_fitted_class_domain(
        &self,
        _node_id: &NodeId,
        _phase: Phase,
        _fold_id: Option<&FoldId>,
    ) -> Result<Option<Vec<i64>>> {
        Ok(None)
    }

    /// Provider-aware execution is opt-in.  Existing controllers retain the
    /// opaque-handle path; native native controllers can only receive the
    /// narrow provider capability above when the scheduler has one.
    fn invoke_with_data_provider(
        &self,
        task: &NodeTask,
        _data_provider: &dyn RuntimeDataProvider,
    ) -> Result<NodeResult> {
        self.invoke(task)
    }

    /// Provider-aware execution with prediction output names taken from the
    /// execution graph. Existing controllers keep their original invocation;
    /// native controllers can bind results without assuming a port alias.
    fn invoke_with_data_provider_and_prediction_ports(
        &self,
        task: &NodeTask,
        data_provider: &dyn RuntimeDataProvider,
        _prediction_ports: &[String],
    ) -> Result<NodeResult> {
        self.invoke_with_data_provider(task, data_provider)
    }

    /// Create an execution-local tuner session for one scheduler-owned HPO
    /// campaign. The controller stays `Send + Sync` because it is only a
    /// factory; the returned session has no Send/Sync bound and may therefore
    /// own a thread-affine native context and optimizer.  The scheduler keeps
    /// this session on its calling thread and passes only portable proposal and
    /// evaluation values across the controller boundary.
    fn create_tuner_session(
        &self,
        task: &RuntimeHpoCampaignTask,
        _context: &RuntimeHpoExecutionContext,
    ) -> Result<Box<dyn RuntimeTunerSession>> {
        Err(DagMlError::RuntimeValidation(format!(
            "runtime controller `{}` does not implement an execution-local tuner session for HPO campaign `{}`",
            self.controller_id(), task.operation_id
        )))
    }

    fn invoke_aggregation(
        &self,
        task: &AggregationControllerTask,
    ) -> Result<AggregationControllerResult> {
        Err(DagMlError::RuntimeValidation(format!(
            "runtime controller `{}` does not implement aggregation task `{}`",
            self.controller_id(),
            task.task_id
        )))
    }

    /// Campaign split: return row indices into `task.sample_ids`. DAG-ML maps
    /// them to a validated FoldSet (see [`crate::materialize_training_split`]).
    fn invoke_split(
        &self,
        task: &crate::SplitControllerTask,
        _data_provider: &dyn RuntimeDataProvider,
    ) -> Result<crate::SplitControllerResult> {
        Err(DagMlError::RuntimeValidation(format!(
            "runtime controller `{}` does not implement campaign split `{}`",
            self.controller_id(),
            task.split_id
        )))
    }
}

/// Per-campaign tuner state. Deliberately no `Send` or `Sync` supertrait:
/// backend's Context and Optimizer are thread-affine.  The session proposes a
/// portable variant; the scheduler evaluates its FIT_CV/OOF evidence and
/// feeds the scalar intermediate/terminal state back here.  This avoids a
/// controller-owned CV loop and prevents native state from entering a `Send`
/// scheduler worker or registry.
pub trait RuntimeTunerSession {
    /// Return the complete native study history length, including restored
    /// completed, failed and pruned trials. Only the local controller can
    /// attest this opaque optimizer state.
    fn trial_history_len(&self) -> Result<u32>;

    fn ask(&mut self) -> Result<Option<RuntimeHpoProposal>>;

    fn report_intermediate(
        &mut self,
        intermediate: RuntimeHpoIntermediate,
    ) -> Result<RuntimeHpoIntermediateOutcome>;

    fn tell(&mut self, trial_id: i64, terminal: RuntimeHpoTerminal) -> Result<()>;

    /// Return the native optimizer incumbent after scheduler terminalization.
    /// Implementations must derive it from their optimizer's native `best()`;
    /// a coordinator ranking is not an acceptable substitute.
    fn incumbent(&self, variants: &BTreeMap<i64, VariantId>)
        -> Result<Option<RuntimeHpoIncumbent>>;

    /// Return the native trial ledger after terminalization.  This is the
    /// sole allowed observation of native status/intermediate/failure state;
    /// scheduler and bundle code must never decode optimizer bytes themselves.
    fn terminal_trial_snapshots(
        &self,
        variants: &BTreeMap<i64, VariantId>,
    ) -> Result<Vec<RuntimeHpoTerminalSnapshot>>;

    /// Export the current durable native checkpoint after all scheduler-owned
    /// trial transitions have completed. The scheduler validates its binding
    /// against the explicit HPO context before exposing it to training.
    fn checkpoint(&self) -> Result<crate::hpo::HpoCheckpointArtifact>;
}
#[derive(Default)]
pub(crate) struct CollectedInputs {
    pub(crate) handles: BTreeMap<String, HandleRef>,
    pub(crate) data_views: BTreeMap<String, DataProviderViewSpec>,
    pub(crate) data_view_receipts: BTreeMap<String, DataViewReceipt>,
    pub(crate) prediction_inputs: BTreeMap<String, PredictionInputSpec>,
    pub(crate) skip_node: bool,
}

impl CollectedInputs {
    /// The node does not run in this scope.
    pub(crate) fn skipped() -> Self {
        Self {
            skip_node: true,
            ..Self::default()
        }
    }
}

pub(crate) fn data_view_key(input_name: &str) -> String {
    format!("data:{input_name}")
}

/// A data handle can carry three identity scopes, even when both non-fit
/// surfaces belong to the same fold. Predict alone is a primary surface.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OutputView {
    Primary,
    Validation,
    Test,
}

impl OutputView {
    pub(crate) const ALL: [Self; 3] = [Self::Primary, Self::Validation, Self::Test];

    pub(crate) fn key(self, port: &str) -> String {
        match self {
            Self::Primary => port.to_owned(),
            Self::Validation => format!("{port}:validation"),
            Self::Test => format!("{port}:test"),
        }
    }

    fn from_input(key: &str, view: &DataProviderViewSpec) -> Self {
        if key.ends_with(":test") {
            Self::Test
        } else if key.ends_with(":validation")
            || view.partition == DataRequestPartition::FoldValidation
        {
            Self::Validation
        } else {
            Self::Primary
        }
    }
}

pub(crate) fn derive_output_data_views(
    plan: &ExecutionPlan,
    task: &NodeTask,
    result: &NodeResult,
) -> Result<BTreeMap<String, DataProviderViewSpec>> {
    let node = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| node.id == task.node_plan.node_id)
        .expect("execution plan was validated");
    let mut views = BTreeMap::new();
    for port in node
        .ports
        .outputs
        .iter()
        .filter(|port| port.kind == PortKind::Data)
    {
        let Some(handle) = result.outputs.get(&port.name) else {
            continue;
        };
        if !matches!(handle.kind, HandleKind::Data | HandleKind::DataView) {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{}` emitted data output `{}` with non-data/data-view handle kind {:?}",
                task.node_plan.node_id, port.name, handle.kind
            )));
        }
        let prediction_join = matches!(node.kind, NodeKind::PredictionJoin | NodeKind::MixedJoin)
            && node
                .metadata
                .get("prediction_feature_execution")
                .and_then(serde_json::Value::as_str)
                == Some("native_oof_v1");
        let concat = node.kind == NodeKind::FeatureJoin
            && node
                .metadata
                .get("merge_mode")
                .and_then(serde_json::Value::as_str)
                == Some("concat");
        for surface in OutputView::ALL {
            // OOF joins have explicit primary and off-fold matrices. A test
            // feature input alone cannot attest an extra prediction matrix.
            if prediction_join && surface == OutputView::Test {
                continue;
            }
            let derived = if prediction_join {
                prediction_feature_data_view(task, surface == OutputView::Validation)?
            } else if concat {
                joined_feature_partition_view(task, surface)?
            } else {
                None
            };
            let view = derived.as_ref().or_else(|| {
                task.data_views.iter().find_map(|(key, view)| {
                    (OutputView::from_input(key, view) == surface).then_some(view)
                })
            });
            if let Some(view) = view {
                views.insert(
                    surface.key(&port.name),
                    output_data_view_for_port(task, result, &port.name, view)?,
                );
            }
        }
    }
    Ok(views)
}

/// A feature handle may use another row order, but must describe exactly
/// the samples for which the scheduler assembled prediction columns.
pub(crate) fn validate_mixed_views(task: &NodeTask) -> Result<()> {
    if task.node_plan.kind != NodeKind::MixedJoin || task.prediction_feature_matrix.is_none() {
        return Ok(());
    }
    for (port, view) in &task.data_views {
        // An external-test feature view carries no prediction columns here and
        // the join emits no test surface (see `derive_output_data_views`), so
        // it is not joined. Comparing it to the fit matrix is meaningless.
        if OutputView::from_input(port, view) == OutputView::Test {
            continue;
        }
        let matrix = if view.partition == DataRequestPartition::FoldValidation {
            task.prediction_feature_off_fold_matrix.as_ref()
        } else {
            task.prediction_feature_matrix.as_ref()
        };
        let aligned = matrix
            .zip(view.sample_ids.as_ref())
            .is_some_and(|(matrix, ids)| same_samples(ids, &matrix.sample_ids));
        if !aligned {
            return Err(DagMlError::OofValidation(format!(
                "mixed join {} feature port {port} does not match prediction identities",
                task.node_plan.node_id
            )));
        }
    }
    Ok(())
}

pub(crate) fn prediction_feature_data_view(
    task: &NodeTask,
    validation: bool,
) -> Result<Option<DataProviderViewSpec>> {
    let matrix = if validation {
        task.prediction_feature_off_fold_matrix.as_ref()
    } else {
        task.prediction_feature_matrix.as_ref()
    };
    let Some(matrix) = matrix else {
        return Ok(None);
    };
    if validation && task.phase == Phase::FitCv {
        let train_ids = task
            .prediction_feature_matrix
            .as_ref()
            .map(|train| train.sample_ids.iter().collect::<HashSet<_>>())
            .unwrap_or_default();
        if matrix.sample_ids.iter().any(|id| train_ids.contains(id)) {
            return Err(DagMlError::OofValidation(format!(
                "prediction feature join `{}` has overlapping train/outer-validation identities",
                task.node_plan.node_id
            )));
        }
    }
    let sample_ids = matrix.sample_ids.clone();
    let partition = match (task.phase, validation) {
        (Phase::FitCv, false) => DataRequestPartition::FoldTrain,
        (Phase::FitCv, true) => DataRequestPartition::FoldValidation,
        (Phase::Refit, false) => DataRequestPartition::FullTrain,
        (Phase::Refit, true) => DataRequestPartition::Predict,
        (Phase::Predict, false) => DataRequestPartition::Predict,
        _ => return Ok(None),
    };
    let view = DataProviderViewSpec {
        sample_ids: Some(sample_ids),
        partition,
        fold_id: (task.phase == Phase::FitCv)
            .then(|| task.fold_id.clone())
            .flatten(),
        source_ids: None,
        columns: None,
        include_augmented: false,
        include_excluded: false,
        branch_view: None,
        extra: BTreeMap::new(),
    };
    view.validate()?;
    Ok(Some(view))
}

/// A row-partition feature join restores the full fold view after its branches.
/// The host applies each selector to its feature buffer; the core requires every
/// predecessor to describe the same identity universe and removes the branch
/// selector before a downstream consumer is scheduled.
pub(crate) fn joined_feature_partition_view(
    task: &NodeTask,
    surface: OutputView,
) -> Result<Option<DataProviderViewSpec>> {
    let branch_inputs = task
        .data_views
        .iter()
        .filter(|(key, view)| {
            key.starts_with("data:")
                && OutputView::from_input(key, view) == surface
                && view.branch_view.is_some()
        })
        .map(|(_, view)| view)
        .collect::<Vec<_>>();
    if branch_inputs.is_empty() {
        return Ok(None);
    }
    // The rows of one metadata group can be the whole population.
    let groups = |view: &&DataProviderViewSpec| {
        let branch = view.branch_view.as_ref();
        branch.is_some_and(|branch| !branch.selector.metadata.is_empty())
    };
    if branch_inputs.len() < 2 && !branch_inputs.iter().all(groups) {
        return Err(DagMlError::RuntimeValidation(format!(
            "feature join `{}` needs at least two branch views for partition concat",
            task.node_plan.node_id
        )));
    }
    let first = branch_inputs[0];
    let mut selectors = BTreeSet::new();
    for view in &branch_inputs {
        if view.partition != first.partition
            || view.fold_id != first.fold_id
            || view.sample_ids != first.sample_ids
            || view.include_augmented != first.include_augmented
            || view.include_excluded != first.include_excluded
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "feature join `{}` branch views disagree on the sample identity universe",
                task.node_plan.node_id
            )));
        }
        let branch = view.branch_view.as_ref().expect("filtered branch view");
        let selector = stable_json_fingerprint(&branch.selector)?;
        if !selectors.insert(selector) {
            return Err(DagMlError::RuntimeValidation(format!(
                "feature join `{}` repeats a branch selector",
                task.node_plan.node_id
            )));
        }
    }
    let mut output = first.clone();
    output.branch_view = None;
    output.validate()?;
    Ok(Some(output))
}

pub(crate) fn output_data_view_for_port(
    task: &NodeTask,
    result: &NodeResult,
    port_name: &str,
    base_view: &DataProviderViewSpec,
) -> Result<DataProviderViewSpec> {
    let mut view = base_view.clone();
    if let Some(upstream_provenance) = view.extra.remove(DATA_OUTPUT_PROVENANCE_KEY) {
        let provenance: DataOutputProvenance =
            serde_json::from_value(upstream_provenance).map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "node `{}` cannot propagate data output `{port_name}` because upstream data output provenance is invalid JSON: {error}",
                    task.node_plan.node_id
                ))
            })?;
        provenance.validate().map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "node `{}` cannot propagate data output `{port_name}` because upstream data output provenance is invalid: {error}",
                task.node_plan.node_id
            ))
        })?;
    }
    let shape_deltas = result
        .shape_deltas
        .iter()
        .filter(|delta| delta.node_id == task.node_plan.node_id)
        .cloned()
        .collect::<Vec<_>>();
    let relation_delta_fingerprint = match &result.lineage.fit_observation {
        Some(observation @ FitObservation::SampleFilter { removed_sample_ids })
            if matches!(
                view.partition,
                DataRequestPartition::FoldTrain | DataRequestPartition::FullTrain
            ) && !removed_sample_ids.is_empty() =>
        {
            let removed: HashSet<_> = removed_sample_ids.iter().collect();
            if let Some(ids) = view.sample_ids.as_mut() {
                ids.retain(|id| !removed.contains(id));
            }
            Some(stable_json_fingerprint(observation)?)
        }
        // Appended rows join the downstream fitting view after their origins,
        // under identities minted from those origins.
        Some(
            observation @ FitObservation::SampleAugmentation {
                generated_count,
                mixing,
                origins,
            },
        ) if matches!(
            view.partition,
            DataRequestPartition::FoldTrain | DataRequestPartition::FullTrain
        ) =>
        {
            let ids = view.sample_ids.as_mut().ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "augmenter `{}` appended rows to an unordered fit view",
                    task.node_plan.node_id
                ))
            })?;
            let originals = ids.iter().filter(|id| !is_generated_sample_id(id)).cloned();
            let origins = origins.clone().unwrap_or_else(|| originals.collect());
            if *generated_count != origins.len() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "augmenter `{}` must generate one row per fit-view origin",
                    task.node_plan.node_id
                )));
            }
            let generated =
                generated_sample_ids(&task.node_plan.node_id, &origins, mixing.as_deref())?;
            ids.extend(generated);
            Some(stable_json_fingerprint(observation)?)
        }
        _ => None,
    };
    let mut provenance = DataOutputProvenance {
        schema_version: DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION,
        producer_node: task.node_plan.node_id.clone(),
        producer_port: port_name.to_string(),
        producer_phase: task.phase,
        variant_id: task.variant_id.clone(),
        fold_id: task.fold_id.clone(),
        shape_plan_fingerprint: None,
        aggregation_policy_fingerprint: None,
        feature_namespace: None,
        feature_schema_fingerprint: None,
        representation_plan: None,
        representation_replay_manifest: None,
        representation_compatibility: None,
        relation_delta_fingerprint,
        shape_deltas,
    };
    if let Some(shape_plan) = &task.node_plan.shape_plan {
        provenance.shape_plan_fingerprint = Some(stable_json_fingerprint(shape_plan)?);
        provenance.aggregation_policy_fingerprint =
            Some(stable_json_fingerprint(&shape_plan.aggregation_policy)?);
        provenance.feature_namespace = shape_plan.feature_namespace.clone();
        provenance.feature_schema_fingerprint =
            output_feature_schema_fingerprint(shape_plan, result);
    }
    provenance.validate()?;

    view.extra.insert(
        DATA_OUTPUT_PROVENANCE_KEY.to_string(),
        serde_json::to_value(provenance)?,
    );
    view.validate()?;
    Ok(view)
}

pub(crate) fn output_feature_schema_fingerprint(
    shape_plan: &crate::policy::DataModelShapePlan,
    result: &NodeResult,
) -> Option<String> {
    result
        .shape_deltas
        .iter()
        .rev()
        .find(|delta| delta.kind == ShapeDeltaKind::Feature)
        .map(|delta| delta.after_fingerprint.clone())
        .or_else(|| shape_plan.feature_schema_fingerprint.clone())
}

/// Scheduler-selected provider inputs for one materialized data view.
pub(crate) struct DataViewHandleInput<'a> {
    pub(crate) data_handle: &'a HandleRef,
    pub(crate) view: &'a DataProviderViewSpec,
    pub(crate) predict_cohort: Option<&'a crate::data::PredictCohort>,
}

pub(crate) fn make_data_view_handle(
    data_provider: &dyn RuntimeDataProvider,
    ctx: &RunContext,
    node_plan: &NodePlan,
    scope: &PhaseScope,
    binding: &DataBinding,
    input: DataViewHandleInput<'_>,
) -> Result<AttestedDataView> {
    input.view.validate()?;
    let (view_key, view_seed) =
        data_view_identity(ctx.root_seed, binding, input.view, input.predict_cohort)?;
    let request = DataViewRequest {
        run_id: ctx.run_id.clone(),
        node_id: node_plan.node_id.clone(),
        input_name: binding.input_name.clone(),
        phase: scope.phase,
        variant_id: scope.variant_id.clone(),
        fold_id: scope.fold_id.clone(),
        binding: binding.clone(),
        data_handle: input.data_handle.clone(),
        view: input.view.clone(),
        view_key,
        view_seed,
        predict_cohort: input.predict_cohort.cloned(),
    };
    let attested = data_provider.make_view_attested(&request)?;
    // A data view is delivered to the controller as a data input, so the
    // provider must return a data-bearing handle. Refuse a model / artifact /
    // prediction / relation handle masquerading as a view across the ABI.
    if !matches!(
        attested.handle.kind,
        HandleKind::Data | HandleKind::DataView
    ) {
        return Err(DagMlError::RuntimeValidation(format!(
            "node `{}` data view `{}` resolved to a non-data/data-view handle kind {:?}",
            node_plan.node_id, binding.input_name, attested.handle.kind
        )));
    }
    if let Some(receipt) = &attested.receipt {
        receipt.validate_for(&request, &attested.handle)?;
    }
    Ok(attested)
}

fn data_view_identity(
    root_seed: Option<u64>,
    binding: &DataBinding,
    view: &DataProviderViewSpec,
    predict_cohort: Option<&crate::data::PredictCohort>,
) -> Result<(String, Option<u64>)> {
    // The content of the view is attested separately. This key identifies the
    // scheduler request, including its exact ordered IDs and selected sources.
    // A model node or HPO variant must not perturb the data RNG stream.
    let fingerprint = stable_json_fingerprint(&(
        "provider-view-v1",
        root_seed,
        &binding.schema_fingerprint,
        &binding.plan_fingerprint,
        &binding.relation_fingerprint,
        &binding.output_representation,
        &binding.request_id,
        &binding.input_name,
        binding.feature_set_id(),
        &binding.source_ids,
        &binding.metadata,
        view,
        predict_cohort,
    ))?;
    let key = format!("view:v1:{fingerprint}");
    let seed = root_seed.map(|root| {
        SeedContext::root(root)
            .child(&key)
            .derive_u64("materialize")
    });
    Ok((key, seed))
}

pub(crate) fn data_view_for_scope(
    binding: &DataBinding,
    fold_set: Option<&FoldSet>,
    scope: &PhaseScope,
    branch_view: Option<&crate::data::BranchViewPlan>,
    excluded_samples: &BTreeSet<SampleId>,
) -> Result<DataProviderViewSpec> {
    let partition = data_partition_for_scope(binding, scope);
    // During FIT_CV and REFIT this primary view IS the training input; during
    // PREDICT/EXPLAIN (and the planning phases) it is a non-fit read.
    let role = match scope.phase {
        Phase::FitCv | Phase::Refit => DataViewRole::Fit,
        _ => DataViewRole::NonFit,
    };
    data_view_for_partition(
        binding,
        fold_set,
        scope,
        partition,
        branch_view,
        role,
        excluded_samples,
    )
}

/// Check that a CV in-sample prediction opt-in names only augmented rows whose
/// physical origins are in this fold's fitted cohort. The declared list is
/// exact: controllers may emit a subset, but no other fold's child can be
/// smuggled into the result through `include_augmented=true` alone.
pub(crate) fn validate_cv_augmented_train_prediction_view(
    view: &DataProviderViewSpec,
    relations: &crate::relation::Relations,
) -> Result<()> {
    if view.extra.get("include_augmented_cv_train_predictions")
        != Some(&serde_json::Value::Bool(true))
    {
        return Ok(());
    }
    if view.partition != DataRequestPartition::FoldTrain
        || !view.include_augmented
        || view.fold_id.is_none()
    {
        return Err(DagMlError::RuntimeValidation(
            "augmented CV train prediction IDs require an augmented fold-train view".to_string(),
        ));
    }
    let base_ids = view
        .sample_ids
        .as_ref()
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "augmented CV train prediction view has no base sample IDs".to_string(),
            )
        })?
        .iter()
        .collect::<HashSet<_>>();
    let declared: Vec<SampleId> = serde_json::from_value(
        view.extra
            .get("augmented_cv_train_prediction_ids")
            .cloned()
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "augmented CV train prediction view has no child IDs".to_string(),
                )
            })?,
    )
    .map_err(|error| {
        DagMlError::RuntimeValidation(format!(
            "augmented CV train prediction IDs are malformed: {error}"
        ))
    })?;
    let index = relations.index();
    for child_id in declared {
        let relation = crate::ids::ObservationId::new(child_id.as_str())
            .ok()
            .and_then(|id| index.observation(&id))
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "augmented CV train prediction `{child_id}` has no coordinator relation"
                ))
            })?;
        let origin = relation
            .origin_sample_id
            .as_ref()
            .unwrap_or(&relation.sample_id);
        if !relation.is_augmented || relation.excluded || !base_ids.contains(origin) {
            return Err(DagMlError::RuntimeValidation(format!(
                "augmented CV train prediction `{child_id}` is not a permitted child of this fold's fitted cohort"
            )));
        }
    }
    Ok(())
}

/// Bind a separately attested cohort to a scheduler-created non-fit view.
///
/// This replaces, rather than merges with, ordinary partition-derived sample
/// identities. Those identities are CV-derived and must never expand a
/// held-out external-test cohort. The full cohort travels independently on
/// the provider request, where the envelope-attested wrapper verifies it
/// before host data is materialized or viewed.
pub(crate) fn bind_predict_cohort_to_view(
    view: &mut DataProviderViewSpec,
    cohort: &crate::data::PredictCohort,
) -> Result<()> {
    cohort.validate()?;
    if view.partition != DataRequestPartition::Predict || view.fold_id.is_some() {
        return Err(DagMlError::RuntimeValidation(
            "predict cohort may only bind a Predict data view without a fold id".to_string(),
        ));
    }
    view.sample_ids = Some(cohort.physical_sample_ids.clone());
    view.validate()
}

pub(crate) fn validation_data_view_for_scope(
    binding: &DataBinding,
    fold_set: Option<&FoldSet>,
    scope: &PhaseScope,
    branch_view: Option<&crate::data::BranchViewPlan>,
    excluded_samples: &BTreeSet<SampleId>,
) -> Result<Option<DataProviderViewSpec>> {
    if scope.phase != Phase::FitCv || scope.fold_id.is_none() {
        return Ok(None);
    }
    let partition = binding.view_policy.predict_partition;
    if partition == data_partition_for_scope(binding, scope) {
        return Ok(None);
    }
    // This is the validation companion read, never the training input.
    data_view_for_partition(
        binding,
        fold_set,
        scope,
        partition,
        branch_view,
        DataViewRole::NonFit,
        excluded_samples,
    )
    .map(Some)
}

#[cfg(test)]
mod envelope_attested_provider_tests {
    use crate::relation::SampleRelationSet;

    use super::*;

    #[derive(Debug, Default)]
    struct ProbeProvider {
        materialize_calls: std::sync::atomic::AtomicUsize,
        make_view_calls: std::sync::atomic::AtomicUsize,
    }

    impl RuntimeDataProvider for ProbeProvider {
        fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
            self.materialize_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(HandleRef {
                handle: 41,
                kind: HandleKind::Data,
                owner_controller: ControllerId::new("controller:data.probe").unwrap(),
            })
        }

        fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
            self.make_view_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(HandleRef {
                handle: 42,
                kind: HandleKind::DataView,
                owner_controller: ControllerId::new("controller:data.probe").unwrap(),
            })
        }
    }

    fn complete_envelope() -> ExternalDataPlanEnvelope {
        let mut envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
            "../../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
        ))
        .unwrap();
        envelope.data_content_fingerprint = Some("a".repeat(64));
        envelope.target_content_fingerprint = Some("b".repeat(64));
        envelope
    }

    fn inference_predict_cohort(envelope: &ExternalDataPlanEnvelope) -> crate::data::PredictCohort {
        let relations = envelope
            .coordinator_relations
            .clone()
            .expect("complete test envelope carries coordinator relations");
        let physical_sample_ids = relations
            .records
            .iter()
            .map(|record| record.sample_id.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let origin_sample_ids = relations
            .records
            .iter()
            .map(|record| {
                record
                    .origin_sample_id
                    .clone()
                    .unwrap_or_else(|| record.sample_id.clone())
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let mut cohort = crate::data::PredictCohort::from(dag_ml_data_core::PredictCohortFields {
            role: crate::data::PredictCohortRole::Inference,
            physical_sample_ids,
            origin_sample_ids,
            target_names: vec!["y".to_string()],
            relation_fingerprint: relations.fingerprint().unwrap(),
            relations,
            data_content_fingerprint: "c".repeat(64),
            target_content_fingerprint: None,
            cohort_fingerprint: String::new(),
        });
        cohort.cohort_fingerprint = cohort.fingerprint().unwrap();
        cohort
    }

    fn binding_for(
        node_id: &str,
        input_name: &str,
        envelope: &ExternalDataPlanEnvelope,
    ) -> DataBinding {
        DataBinding {
            node_id: NodeId::new(node_id).unwrap(),
            input_name: input_name.to_string(),
            request_id: "request:data.probe".to_string(),
            schema_fingerprint: envelope.schema_fingerprint.clone(),
            plan_fingerprint: envelope.plan_fingerprint.clone(),
            relation_fingerprint: envelope.relation_fingerprint.clone(),
            output_representation: "tabular_numeric".to_string(),
            feature_set_id: Some(input_name.to_string()),
            source_ids: vec!["source:probe".to_string()],
            require_relations: true,
            view_policy: Default::default(),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn provider_view_identity_tracks_selected_data_not_estimator_or_trial() {
        let envelope = complete_envelope();
        let binding = binding_for("model:first", "x", &envelope);
        let view = DataProviderViewSpec {
            sample_ids: Some(vec![SampleId::new("sample:1").unwrap()]),
            partition: DataRequestPartition::FoldTrain,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            source_ids: Some(vec!["source:probe".to_string()]),
            columns: None,
            include_augmented: false,
            include_excluded: false,
            branch_view: None,
            extra: BTreeMap::new(),
        };
        let (key, seed) = data_view_identity(Some(19), &binding, &view, None).unwrap();
        assert!(key.starts_with("view:v1:"));
        assert_eq!(
            seed,
            data_view_identity(Some(19), &binding, &view, None)
                .unwrap()
                .1
        );

        let other_node = binding_for("model:second", "x", &envelope);
        assert_eq!(
            (key.clone(), seed),
            data_view_identity(Some(19), &other_node, &view, None).unwrap()
        );
        let (different_key, different_seed) =
            data_view_identity(Some(20), &binding, &view, None).unwrap();
        assert_ne!(different_key, key);
        assert_ne!(different_seed, seed);

        let mut validation = view.clone();
        validation.partition = DataRequestPartition::FoldValidation;
        assert_ne!(
            data_view_identity(Some(19), &binding, &validation, None)
                .unwrap()
                .0,
            key
        );
        let mut different_ids = view;
        different_ids.sample_ids = Some(vec![SampleId::new("sample:2").unwrap()]);
        assert_ne!(
            data_view_identity(Some(19), &binding, &different_ids, None)
                .unwrap()
                .0,
            key
        );

        let mut implicit_first = binding;
        implicit_first.feature_set_id = None;
        let mut implicit_second = implicit_first.clone();
        implicit_second.input_name = "meta".to_string();
        assert_ne!(
            data_view_identity(Some(19), &implicit_first, &different_ids, None)
                .unwrap()
                .0,
            data_view_identity(Some(19), &implicit_second, &different_ids, None)
                .unwrap()
                .0
        );
    }

    fn envelopes_for(
        binding: &DataBinding,
        envelope: ExternalDataPlanEnvelope,
    ) -> BTreeMap<String, ExternalDataPlanEnvelope> {
        BTreeMap::from([(
            data_binding_requirement_key(&binding.node_id, &binding.input_name),
            envelope,
        )])
    }

    fn materialization_request(binding: &DataBinding) -> DataMaterializationRequest {
        DataMaterializationRequest {
            run_id: RunId::new("run:attested.provider").unwrap(),
            node_id: binding.node_id.clone(),
            input_name: binding.input_name.clone(),
            phase: Phase::Refit,
            variant_id: None,
            fold_id: None,
            binding: binding.clone(),
            predict_cohort: None,
        }
    }

    #[test]
    fn envelope_attested_provider_delegates_and_returns_exact_attestations() {
        let envelope = complete_envelope();
        let binding = binding_for("model:base", "x", &envelope);
        let expected_identity =
            crate::training::TrainingDataIdentity::from_binding_envelope(&binding, &envelope)
                .unwrap();
        let expected_relations = envelope.coordinator_relations.clone();
        let provider = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![binding.clone()],
            envelopes_for(&binding, envelope),
        )
        .unwrap();

        assert_eq!(
            provider.training_data_identity(&binding).unwrap(),
            Some(expected_identity)
        );
        assert_eq!(
            provider.coordinator_relations(&binding).unwrap(),
            expected_relations
        );

        let materialization = materialization_request(&binding);
        let data_handle = provider.materialize(&materialization).unwrap();
        assert_eq!(data_handle.handle, 41);
        let view_handle = provider
            .make_view(&DataViewRequest {
                run_id: materialization.run_id,
                node_id: binding.node_id.clone(),
                input_name: binding.input_name.clone(),
                phase: Phase::Refit,
                variant_id: None,
                fold_id: None,
                binding: binding.clone(),
                data_handle,
                view: DataProviderViewSpec {
                    sample_ids: None,
                    partition: DataRequestPartition::FullTrain,
                    fold_id: None,
                    source_ids: None,
                    columns: None,
                    include_augmented: true,
                    include_excluded: false,
                    branch_view: None,
                    extra: BTreeMap::new(),
                },
                view_key: String::new(),
                view_seed: None,
                predict_cohort: None,
            })
            .unwrap();
        assert_eq!(view_handle.handle, 42);
        assert_eq!(
            provider
                .inner()
                .materialize_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert_eq!(
            provider
                .inner()
                .make_view_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );

        let inner = provider.into_inner();
        assert_eq!(
            inner
                .materialize_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
        assert_eq!(
            inner
                .make_view_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
    }

    #[test]
    fn envelope_attested_provider_refuses_substituted_or_non_predict_cohorts() {
        let mut envelope = complete_envelope();
        envelope.schema_version = crate::data::EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V2;
        let expected = inference_predict_cohort(&envelope);
        envelope.predict_cohort = Some(expected.clone());
        envelope.validate().unwrap();
        let binding = binding_for("model:base", "x", &envelope);
        let provider = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![binding.clone()],
            envelopes_for(&binding, envelope),
        )
        .unwrap();

        let mut request = materialization_request(&binding);
        request.phase = Phase::Predict;
        request.predict_cohort = Some(expected.clone());
        provider.materialize(&request).unwrap();
        assert_eq!(
            provider
                .inner()
                .materialize_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );

        let mut substituted = expected.clone();
        substituted.data_content_fingerprint = "d".repeat(64);
        substituted.cohort_fingerprint = substituted.fingerprint().unwrap();
        request.predict_cohort = Some(substituted);
        let error = provider.materialize(&request).unwrap_err().to_string();
        assert!(error.contains("does not exactly match its envelope attestation"));
        assert_eq!(
            provider
                .inner()
                .materialize_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );

        request.phase = Phase::Refit;
        request.predict_cohort = Some(expected);
        let error = provider.materialize(&request).unwrap_err().to_string();
        assert!(error.contains("during non-PREDICT phase"));
        assert_eq!(
            provider
                .inner()
                .materialize_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            1
        );
    }

    #[test]
    fn envelope_attested_provider_delegates_opted_in_refit_test_companion() {
        let mut envelope = complete_envelope();
        envelope.schema_version = crate::data::EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V2;
        let expected = crate::data::PredictCohort::from_relations(
            crate::data::PredictCohortRole::ExternalTest,
            Relations::from(SampleRelationSet {
                records: vec![crate::relation::SampleRelation::new(
                    crate::ids::ObservationId::new("obs:external.test").unwrap(),
                    SampleId::new("sample:external.test").unwrap(),
                )],
            }),
            vec!["y".to_string()],
            "c".repeat(64),
            Some("d".repeat(64)),
        )
        .unwrap();
        envelope.predict_cohort = Some(expected.clone());
        envelope.validate().unwrap();
        let mut binding = binding_for("model:base", "x", &envelope);
        binding.view_policy.include_refit_test_view = true;
        let provider = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![binding.clone()],
            envelopes_for(&binding, envelope.clone()),
        )
        .unwrap();

        // The primary REFIT read remains target-cohort-free. The separately
        // attested companion is a second read through the same actual provider.
        let mut request = materialization_request(&binding);
        provider.materialize(&request).unwrap();
        request.predict_cohort = Some(expected.clone());
        let data_handle = provider.materialize(&request).unwrap();
        let view = DataViewRequest {
            run_id: request.run_id.clone(),
            node_id: binding.node_id.clone(),
            input_name: binding.input_name.clone(),
            phase: Phase::Refit,
            variant_id: None,
            fold_id: None,
            binding: binding.clone(),
            data_handle,
            view: DataProviderViewSpec {
                sample_ids: Some(expected.physical_sample_ids.clone()),
                partition: DataRequestPartition::Predict,
                fold_id: None,
                source_ids: Some(binding.source_ids.clone()),
                columns: None,
                include_augmented: false,
                include_excluded: true,
                branch_view: None,
                extra: BTreeMap::new(),
            },
            view_key: String::new(),
            view_seed: None,
            predict_cohort: Some(expected.clone()),
        };
        assert_eq!(provider.make_view(&view).unwrap().handle, 42);
        let attested = provider.make_view_attested(&view).unwrap();
        assert_eq!(attested.handle.handle, 42);
        assert!(attested.receipt.is_none());
        assert_eq!(
            provider
                .inner()
                .materialize_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            2
        );
        assert_eq!(
            provider
                .inner()
                .make_view_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            2
        );

        for mutation in ["full_train", "fold_train", "sample_ids", "augmented"] {
            let mut invalid_view = view.clone();
            match mutation {
                "full_train" => invalid_view.view.partition = DataRequestPartition::FullTrain,
                "fold_train" => {
                    invalid_view.view.partition = DataRequestPartition::FoldTrain;
                    invalid_view.view.fold_id = Some(FoldId::new("fold:0").unwrap());
                }
                "sample_ids" => {
                    invalid_view.view.sample_ids =
                        Some(vec![SampleId::new("sample:foreign.test").unwrap()]);
                }
                "augmented" => invalid_view.view.include_augmented = true,
                _ => unreachable!(),
            }
            let error = provider.make_view(&invalid_view).unwrap_err().to_string();
            assert!(
                error.contains("REFIT external_test companion requires"),
                "{mutation}: {error}"
            );
            let error = provider
                .make_view_attested(&invalid_view)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("REFIT external_test companion requires"),
                "{mutation}: {error}"
            );
            assert_eq!(
                provider
                    .inner()
                    .materialize_calls
                    .load(std::sync::atomic::Ordering::SeqCst),
                2
            );
            assert_eq!(
                provider
                    .inner()
                    .make_view_calls
                    .load(std::sync::atomic::Ordering::SeqCst),
                2
            );
        }

        let mut mismatch = expected.clone();
        mismatch.data_content_fingerprint = "e".repeat(64);
        mismatch.cohort_fingerprint = mismatch.fingerprint().unwrap();
        let inference = crate::data::PredictCohort::from_relations(
            crate::data::PredictCohortRole::Inference,
            expected.relations.clone(),
            expected.target_names.clone(),
            expected.data_content_fingerprint.clone(),
            None,
        )
        .unwrap();
        for (phase, cohort, diagnostic) in [
            (Phase::Refit, mismatch, "does not exactly match"),
            (Phase::Refit, inference.clone(), "external_test companion"),
            (Phase::Compile, expected.clone(), "during non-PREDICT phase"),
            (Phase::Select, expected.clone(), "during non-PREDICT phase"),
            (Phase::Explain, expected.clone(), "during non-PREDICT phase"),
        ] {
            let mut invalid_request = request.clone();
            invalid_request.phase = phase;
            invalid_request.predict_cohort = Some(cohort.clone());
            let error = provider
                .materialize(&invalid_request)
                .unwrap_err()
                .to_string();
            assert!(error.contains(diagnostic), "{error}");
            let mut invalid_view = view.clone();
            invalid_view.phase = phase;
            invalid_view.predict_cohort = Some(cohort);
            let error = provider.make_view(&invalid_view).unwrap_err().to_string();
            assert!(error.contains(diagnostic), "{error}");
            let error = provider
                .make_view_attested(&invalid_view)
                .unwrap_err()
                .to_string();
            assert!(error.contains(diagnostic), "{error}");
            assert_eq!(
                provider
                    .inner()
                    .materialize_calls
                    .load(std::sync::atomic::Ordering::SeqCst),
                2
            );
            assert_eq!(
                provider
                    .inner()
                    .make_view_calls
                    .load(std::sync::atomic::Ordering::SeqCst),
                2
            );
        }

        let mut unopted_binding = binding.clone();
        unopted_binding.view_policy.include_refit_test_view = false;
        let unopted = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![unopted_binding.clone()],
            envelopes_for(&unopted_binding, envelope.clone()),
        )
        .unwrap();
        let mut unopted_request = materialization_request(&unopted_binding);
        unopted_request.predict_cohort = Some(expected);
        let error = unopted
            .materialize(&unopted_request)
            .unwrap_err()
            .to_string();
        assert!(error.contains("during non-PREDICT phase"), "{error}");
        let mut unopted_view = view;
        unopted_view.binding = unopted_binding;
        let error = unopted
            .make_view_attested(&unopted_view)
            .unwrap_err()
            .to_string();
        assert!(error.contains("during non-PREDICT phase"), "{error}");
        assert_eq!(
            unopted
                .inner()
                .materialize_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
        assert_eq!(
            unopted
                .inner()
                .make_view_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );

        // An exactly attested inference cohort still cannot become a REFIT
        // companion merely because the binding opted in to external tests.
        envelope.predict_cohort = Some(inference.clone());
        envelope.validate().unwrap();
        let inference_provider = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![binding.clone()],
            envelopes_for(&binding, envelope),
        )
        .unwrap();
        request.predict_cohort = Some(inference);
        let error = inference_provider
            .materialize(&request)
            .unwrap_err()
            .to_string();
        assert!(error.contains("external_test companion"), "{error}");
        assert_eq!(
            inference_provider
                .inner()
                .materialize_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn envelope_attested_provider_preserves_target_free_predict_envelopes() {
        let mut envelope = complete_envelope();
        envelope.target_content_fingerprint = None;
        let binding = binding_for("model:base", "x", &envelope);
        let provider = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![binding.clone()],
            envelopes_for(&binding, envelope.clone()),
        )
        .unwrap();

        // An X-only PREDICT cohort deliberately has no training identity. It
        // remains fully envelope-bound for materialization and relation use;
        // FIT_CV/REFIT reject identity absence in their callers.
        assert_eq!(provider.training_data_identity(&binding).unwrap(), None);
        assert_eq!(
            provider.coordinator_relations(&binding).unwrap(),
            envelope.coordinator_relations
        );
        let mut request = materialization_request(&binding);
        request.phase = Phase::Predict;
        assert_eq!(provider.materialize(&request).unwrap().handle, 41);
    }

    #[test]
    fn envelope_attested_provider_requires_exact_envelope_coverage() {
        let envelope = complete_envelope();
        let binding = binding_for("model:base", "x", &envelope);

        let missing = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![binding.clone()],
            BTreeMap::new(),
        )
        .unwrap_err();
        assert!(missing.to_string().contains("exactly cover"));
        assert!(missing.to_string().contains("model:base.x"));

        let mut unexpected = envelopes_for(&binding, envelope.clone());
        unexpected.insert("model:other.x".to_string(), envelope);
        let extra = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![binding],
            unexpected,
        )
        .unwrap_err();
        assert!(extra.to_string().contains("exactly cover"));
        assert!(extra.to_string().contains("model:other.x"));
    }

    #[test]
    fn envelope_attested_provider_rejects_rendered_key_collisions() {
        let envelope = complete_envelope();
        let left = binding_for("a.b", "c", &envelope);
        let right = binding_for("a", "b.c", &envelope);
        assert_eq!(
            data_binding_requirement_key(&left.node_id, &left.input_name),
            data_binding_requirement_key(&right.node_id, &right.input_name)
        );

        let error = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![left.clone(), right],
            envelopes_for(&left, envelope),
        )
        .unwrap_err();
        assert!(error.to_string().contains("distinct coordinates"));
        assert!(error.to_string().contains("a.b.c"));
    }

    #[test]
    fn envelope_attested_provider_refuses_unattested_binding_before_delegation() {
        let envelope = complete_envelope();
        let binding = binding_for("model:base", "x", &envelope);
        let provider = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![binding.clone()],
            envelopes_for(&binding, envelope),
        )
        .unwrap();
        let mut changed = binding;
        changed.request_id = "request:data.changed".to_string();

        let error = provider
            .materialize(&materialization_request(&changed))
            .unwrap_err();
        assert!(error.to_string().contains("does not exactly match"));
        assert_eq!(
            provider
                .inner()
                .materialize_calls
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );
    }

    #[test]
    fn envelope_attested_provider_marks_incomplete_envelope_as_non_training() {
        let mut envelope = complete_envelope();
        envelope.data_content_fingerprint = None;
        let binding = binding_for("model:base", "x", &envelope);
        let provider = EnvelopeAttestedRuntimeDataProvider::new(
            ProbeProvider::default(),
            vec![binding.clone()],
            envelopes_for(&binding, envelope),
        )
        .unwrap();
        assert_eq!(provider.training_data_identity(&binding).unwrap(), None);
    }

    #[test]
    fn numeric_request_allows_target_free_predict_but_not_training() {
        let envelope = complete_envelope();
        let binding = binding_for("model:base", "x", &envelope);
        let predict_view = DataProviderViewSpec {
            sample_ids: Some(vec![SampleId::new("sample:1").unwrap()]),
            partition: DataRequestPartition::Predict,
            fold_id: None,
            source_ids: None,
            columns: None,
            include_augmented: false,
            include_excluded: false,
            branch_view: None,
            extra: BTreeMap::new(),
        };
        let request = NumericViewRequest {
            node_id: binding.node_id.clone(),
            phase: Phase::Predict,
            variant_id: None,
            fold_id: None,
            binding: binding.clone(),
            identity: None,
            feature_only: false,
            fit_view: predict_view.clone(),
            prediction_view: None,
        };
        request.validate().unwrap();

        let mut refit = request;
        refit.phase = Phase::Refit;
        refit.fit_view.partition = DataRequestPartition::FullTrain;
        let error = refit.validate().unwrap_err();
        assert!(error
            .to_string()
            .contains("FIT_CV/REFIT requires a target-bound training data identity"));
    }

    #[test]
    fn numeric_companion_requires_ordered_scheduler_ids_targets_and_matching_schema() {
        let binding = binding_for("model:base", "x", &complete_envelope());
        let view = |ids: &[&str]| DataProviderViewSpec {
            sample_ids: Some(ids.iter().map(|id| SampleId::new(*id).unwrap()).collect()),
            partition: DataRequestPartition::Predict,
            fold_id: None,
            source_ids: None,
            columns: None,
            include_augmented: false,
            include_excluded: false,
            branch_view: None,
            extra: BTreeMap::new(),
        };
        let fit_view = DataProviderViewSpec {
            partition: DataRequestPartition::FoldTrain,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            ..view(&["sample:1", "sample:2"])
        };
        let test = view(&["sample:9", "sample:3"]);
        let rows = |source: &DataProviderViewSpec| NumericView {
            sample_ids: source.sample_ids.clone().unwrap(),
            x: NumericMatrix {
                rows: 2,
                cols: 1,
                values: vec![1., 2.].into(),
            },
            y: Some(NumericMatrix {
                rows: 2,
                cols: 1,
                values: vec![3., 4.].into(),
            }),
            y_validity_masks: None,
            target_names: vec!["protein".into()],
        };
        let fit = rows(&fit_view);
        let mut held_out = rows(&test);
        let request = NumericViewRequest {
            node_id: binding.node_id.clone(),
            phase: Phase::FitCv,
            variant_id: None,
            fold_id: fit_view.fold_id.clone(),
            binding,
            identity: None,
            feature_only: true,
            fit_view,
            prediction_view: Some(test),
        };
        request.validate().unwrap();
        request.validate_prediction(&fit, &held_out).unwrap();
        held_out.sample_ids.reverse();
        assert!(request
            .validate_prediction(&fit, &held_out)
            .unwrap_err()
            .to_string()
            .contains("scheduler-selected"));
        held_out.sample_ids.reverse();
        held_out.target_names[0] = "fat".into();
        assert!(request
            .validate_prediction(&fit, &held_out)
            .unwrap_err()
            .to_string()
            .contains("schema"));
        held_out.target_names = fit.target_names.clone();
        held_out.y = None;
        assert!(request.validate_prediction(&fit, &held_out).is_err());
    }

    #[test]
    fn the_rows_of_a_provider_are_those_of_their_request() {
        let binding = binding_for("model:base", "x", &complete_envelope());
        let ids = |names: &[&str]| -> Vec<SampleId> {
            let names = names.iter().map(|name| SampleId::new(*name).unwrap());
            names.collect()
        };
        let mut request = NumericViewRequest {
            node_id: binding.node_id.clone(),
            phase: Phase::Predict,
            variant_id: None,
            fold_id: None,
            binding,
            identity: None,
            feature_only: false,
            fit_view: DataProviderViewSpec {
                sample_ids: Some(ids(&["sample:1", "sample:2"])),
                partition: DataRequestPartition::Predict,
                fold_id: None,
                source_ids: None,
                columns: None,
                include_augmented: false,
                include_excluded: false,
                branch_view: None,
                extra: BTreeMap::new(),
            },
            prediction_view: None,
        };
        request.validate().unwrap();
        let rows = |sample_ids: Vec<SampleId>, cols| NumericViewData {
            fit: NumericView {
                y_validity_masks: None,
                sample_ids,
                x: NumericMatrix {
                    values: vec![1.0, f64::NAN].into(),
                    rows: 2,
                    cols,
                },
                y: None,
                target_names: Vec::new(),
            },
            prediction: None,
        };
        let refused = |data: NumericViewData, request: &NumericViewRequest, reason: &str| {
            let error = data.validate_for(request).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
        };

        // The same samples, as clones of the identities and as texts of their own.
        let named = request.fit_view.sample_ids.clone().unwrap();
        rows(named, 1).validate_for(&request).unwrap();
        let read = ids(&["sample:1", "sample:2"]);
        rows(read, 1).validate_for(&request).unwrap();

        refused(
            rows(ids(&["sample:2", "sample:1"]), 1),
            &request,
            "scheduler-selected",
        );
        refused(
            rows(ids(&["sample:1", "sample:1"]), 1),
            &request,
            "scheduler-selected",
        );
        refused(rows(ids(&["sample:1"]), 1), &request, "sample identities");
        refused(
            rows(ids(&["sample:1", "sample:2"]), 2),
            &request,
            "row-major",
        );

        request.fit_view.sample_ids = None;
        refused(
            rows(ids(&["sample:1", "sample:1"]), 1),
            &request,
            "duplicate",
        );
        request.phase = Phase::Refit;
        request.feature_only = true;
        refused(
            rows(ids(&["sample:1", "sample:2"]), 1),
            &request,
            "must carry",
        );
    }

    #[test]
    fn samples_are_compared_with_and_without_their_order() {
        let ids = |names: &[&str]| -> Vec<SampleId> {
            let names = names.iter().map(|name| SampleId::new(*name).unwrap());
            names.collect()
        };
        let all = ids(&["a", "b", "c"]);
        for same in [all.clone(), ids(&["a", "b", "c"])] {
            assert!(same_ids(&all, &same) && same_samples(&all, &same));
        }
        let turned = ids(&["c", "a", "b"]);
        assert!(!same_ids(&all, &turned) && same_samples(&all, &turned));
        for other in [&["a", "b"][..], &["a", "b", "d"], &["a", "b", "b"]] {
            let other = ids(other);
            assert!(!same_ids(&all, &other) && !same_samples(&all, &other));
        }
    }

    #[test]
    fn numeric_predict_provider_binds_x_only_rows_to_the_envelope() {
        let mut envelope = complete_envelope();
        envelope.target_content_fingerprint = None;
        let binding = binding_for("model:base", "x", &envelope);
        let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
        let input = NumericPredictInput {
            data_content_profile: NUMERIC_PREDICT_CONTENT_PROFILE.to_string(),
            data_content_fingerprint: numeric_predict_feature_content_fingerprint(&NumericMatrix {
                values: vec![1.0, 2.0].into(),
                rows: 1,
                cols: 2,
            })
            .unwrap(),
            dataset: NumericView {
                y_validity_masks: None,
                sample_ids: vec![SampleId::new("sample:1").unwrap()],
                x: NumericMatrix {
                    values: vec![1.0, 2.0].into(),
                    rows: 1,
                    cols: 2,
                },
                y: None,
                target_names: vec!["protein".to_string()],
            },
        };
        let provider = NumericPredictDataProvider::new(
            ControllerId::new("controller:data.example.predict").unwrap(),
            vec![binding.clone()],
            envelopes_for(
                &binding,
                complete_envelope_with_target_free_fingerprint(
                    input.data_content_fingerprint.clone(),
                ),
            ),
            BTreeMap::from([(key, input.clone())]),
        )
        .unwrap();
        let request = NumericViewRequest {
            node_id: binding.node_id.clone(),
            phase: Phase::Predict,
            variant_id: None,
            fold_id: None,
            binding,
            identity: None,
            feature_only: false,
            fit_view: DataProviderViewSpec {
                sample_ids: Some(input.dataset.sample_ids.clone()),
                partition: DataRequestPartition::Predict,
                fold_id: None,
                source_ids: None,
                columns: None,
                include_augmented: false,
                include_excluded: false,
                branch_view: None,
                extra: BTreeMap::new(),
            },
            prediction_view: None,
        };
        let served = provider.numeric_view(&request).unwrap();
        served.validate_for(&request).unwrap();
        assert_eq!(served.fit, input.dataset);
        // The rows of the input and of its views are the same numbers in memory.
        let at = input.dataset.x.values.as_ptr();
        assert_eq!(served.fit.x.values.as_ptr(), at);

        let mut wrong_fingerprint = input;
        wrong_fingerprint.data_content_fingerprint = "f".repeat(64);
        let error = NumericPredictDataProvider::new(
            ControllerId::new("controller:data.example.predict").unwrap(),
            vec![request.binding.clone()],
            envelopes_for(
                &request.binding,
                complete_envelope_with_target_free_fingerprint(
                    numeric_predict_feature_content_fingerprint(&wrong_fingerprint.dataset.x)
                        .unwrap(),
                ),
            ),
            BTreeMap::from([(
                data_binding_requirement_key(&request.binding.node_id, &request.binding.input_name),
                wrong_fingerprint,
            )]),
        )
        .unwrap_err();
        assert!(error.to_string().contains("feature content fingerprint"));
    }

    #[test]
    fn numeric_predict_content_profile_matches_the_python_reference_vector() {
        let fingerprint = numeric_predict_feature_content_fingerprint(&NumericMatrix {
            values: vec![1.0, 2.0, 3.0, 4.0].into(),
            rows: 2,
            cols: 2,
        })
        .unwrap();
        assert_eq!(NUMERIC_PREDICT_CONTENT_PROFILE, "n4a-matrix-f64-le.v1");
        assert_eq!(
            fingerprint,
            "ca93722602866b81462d63044d1857ea9acb31ee9532e1a891dcb69a2fd41981"
        );
    }

    /// The expected text was computed with Python: `struct.pack("<QQ2d", 1, 2, 1.0, nan)`.
    #[test]
    fn a_missing_value_has_one_fingerprint_and_an_infinite_one_is_refused() {
        let matrix = |cell| NumericMatrix {
            values: vec![1.0, cell].into(),
            rows: 1,
            cols: 2,
        };
        let expected = "75e333902ebe327dc2efc844d7daa4d528a870826d835fd95caee1f3c0440c47";
        for nan in [f64::NAN, -f64::NAN] {
            let found = numeric_predict_feature_content_fingerprint(&matrix(nan)).unwrap();
            assert_eq!(found, expected);
        }
        let error = numeric_predict_feature_content_fingerprint(&matrix(f64::INFINITY));
        assert!(error.unwrap_err().to_string().contains("infinite"));
        let mut view = NumericView {
            y_validity_masks: None,
            sample_ids: vec![SampleId::new("sample:1").unwrap()],
            x: matrix(f64::NAN),
            y: Some(matrix(2.0)),
            target_names: vec!["a".into(), "b".into()],
        };
        view.validate("rows", true).unwrap();
        view.y = Some(matrix(f64::NAN));
        assert!(view.validate("rows", true).is_err());
        view.y = None;
        view.x = matrix(f64::INFINITY);
        let error = view.validate("rows", false).unwrap_err().to_string();
        assert!(error.contains("infinite"), "{error}");
    }

    fn complete_envelope_with_target_free_fingerprint(
        data_content_fingerprint: String,
    ) -> ExternalDataPlanEnvelope {
        let mut envelope = complete_envelope();
        envelope.data_content_fingerprint = Some(data_content_fingerprint);
        envelope.target_content_fingerprint = None;
        envelope
    }
}
