mod diagnostics;
pub use diagnostics::array_diagnostics;
mod descriptive;
pub(crate) use descriptive::first_maximum;
pub use descriptive::{
    aggregate_regression_diagnostics, probability_class, project_classification_diagnostics,
    reduce_regression_diagnostics, validation_diagnostic_plan, ValidationDiagnosticPlan,
    ValidationOperand,
};

mod discovery;
pub use discovery::*;

mod population_report;
mod probability;
mod scores;
pub use population_report::*;
pub(crate) use probability::probability_score;
pub use scores::ScoredRows;

use std::collections::{BTreeMap, BTreeSet};

/// A decision for each binary target of a sample. Aggregate scores are the
/// means of the target scores, which the suffixed components retain.
pub const BINARY_TARGETS_PROFILE: &str = "classification_report.binary_targets.v1";

use serde::{Deserialize, Serialize};

use crate::aggregation::{
    reduce_predictions_across_folds, AggregatedPredictionBlock, PredictionUnitId,
};
use crate::error::{DagMlError, Result};
use crate::fold::{FoldPartitionMode, FoldSet};
use crate::ids::{FoldId, NodeId, SampleId, VariantId};
use crate::metric_provider::{
    builtin_metric_reference, evaluate_builtin_metric, MetricEvaluationScope, MetricEvaluationTask,
    MetricUnitId, METRIC_EVALUATION_TASK_SCHEMA_VERSION,
};
use crate::oof::{validate_producer_oof_coverage, PredictionBlock, PredictionPartition};
use crate::policy::PredictionLevel;
use crate::runtime::ClassificationProbabilityBlock;
use crate::selection::{CandidateScore, MetricObjective};
use crate::{LearningTaskKind, PredictionKind};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegressionMetricKind {
    Mse,
    Rmse,
    Mae,
    R2,
    /// Classification accuracy: fraction of predictions whose label matches the target (integer
    /// label encoding, matched after rounding both labels). Explicit metric primitives accept this
    /// metric; training reports for bound outputs retain only the declared prediction family.
    Accuracy,
    /// Balanced classification accuracy: the macro-average of per-class recall (mean over the
    /// classes *present in `y_true`* of `correct_in_class / count_in_class`), matching scikit-learn's
    /// `balanced_accuracy_score`. This is nirs4all's DEFAULT classification ranking metric (its
    /// `_resolve_effective_metric` returns `balanced_accuracy` for a classification candidate), so it
    /// must be emitted natively for the dag-ml engine to reproduce the legacy classification
    /// `cv_best_score`. On a class-collapsed predictor it can be far below plain `accuracy`; on a
    /// continuous regression target it is meaningless; bound regression output reports omit it.
    BalancedAccuracy,
    /// Support-weighted per-class F1, matching sklearn's `average="weighted"`.
    F1,
    Mape,
    MedianAe,
    MaxError,
    ExplainedVariance,
    Sep,
    Rpd,
    PearsonR,
    SpearmanR,
    Nrmse,
    Nmse,
    Nmae,
    Consistency,
    Precision,
    PrecisionMicro,
    PrecisionMacro,
    Recall,
    RecallMicro,
    RecallMacro,
    F1Micro,
    F1Macro,
    Specificity,
    MatthewsCorrcoef,
    CohenKappa,
    Jaccard,
    HammingLoss,
    RocAuc,
    LogLoss,
}

impl RegressionMetricKind {
    /// Every metric that can select a model. A run stores the scores of the first seven; it
    /// computes another one when its selection or its search names it.
    pub const ALL: [Self; 34] = [
        Self::Mse,
        Self::Rmse,
        Self::Mae,
        Self::R2,
        Self::Accuracy,
        Self::BalancedAccuracy,
        Self::F1,
        Self::Mape,
        Self::MedianAe,
        Self::MaxError,
        Self::ExplainedVariance,
        Self::Sep,
        Self::Rpd,
        Self::PearsonR,
        Self::SpearmanR,
        Self::Nrmse,
        Self::Nmse,
        Self::Nmae,
        Self::Consistency,
        Self::Precision,
        Self::PrecisionMicro,
        Self::PrecisionMacro,
        Self::Recall,
        Self::RecallMicro,
        Self::RecallMacro,
        Self::F1Micro,
        Self::F1Macro,
        Self::Specificity,
        Self::MatthewsCorrcoef,
        Self::CohenKappa,
        Self::Jaccard,
        Self::HammingLoss,
        Self::RocAuc,
        Self::LogLoss,
    ];

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|metric| metric.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Mse => "mse",
            Self::Rmse => "rmse",
            Self::Mae => "mae",
            Self::R2 => "r2",
            Self::Accuracy => "accuracy",
            Self::BalancedAccuracy => "balanced_accuracy",
            Self::F1 => "f1",
            Self::Mape => "mape",
            Self::MedianAe => "median_ae",
            Self::MaxError => "max_error",
            Self::ExplainedVariance => "explained_variance",
            Self::Sep => "sep",
            Self::Rpd => "rpd",
            Self::PearsonR => "pearson_r",
            Self::SpearmanR => "spearman_r",
            Self::Nrmse => "nrmse",
            Self::Nmse => "nmse",
            Self::Nmae => "nmae",
            Self::Consistency => "consistency",
            Self::Precision => "precision",
            Self::PrecisionMicro => "precision_micro",
            Self::PrecisionMacro => "precision_macro",
            Self::Recall => "recall",
            Self::RecallMicro => "recall_micro",
            Self::RecallMacro => "recall_macro",
            Self::F1Micro => "f1_micro",
            Self::F1Macro => "f1_macro",
            Self::Specificity => "specificity",
            Self::MatthewsCorrcoef => "matthews_corrcoef",
            Self::CohenKappa => "cohen_kappa",
            Self::Jaccard => "jaccard",
            Self::HammingLoss => "hamming_loss",
            Self::RocAuc => "roc_auc",
            Self::LogLoss => "log_loss",
        }
    }

    /// Whether every run stores the score.
    pub fn is_always_scored(self) -> bool {
        crate::runtime::SCORE_METRICS.contains(&self)
    }

    /// Whether the score reads the probabilities of the classes, and not the predictions.
    pub fn needs_probabilities(self) -> bool {
        matches!(self, Self::RocAuc | Self::LogLoss)
    }

    /// Whether the metric measures the error of a number, and not the one of a class.
    pub fn is_regression(self) -> bool {
        use RegressionMetricKind::*;
        matches!(self, Mse | Rmse | Mae | R2)
            || matches!(
                self,
                Mape | MedianAe | MaxError | ExplainedVariance | Sep | Rpd
            )
            || matches!(
                self,
                PearsonR | SpearmanR | Nrmse | Nmse | Nmae | Consistency
            )
    }

    pub fn objective(self) -> MetricObjective {
        use RegressionMetricKind::*;
        match self {
            Mse | Rmse | Mae | Mape | MedianAe | MaxError | Sep | Nrmse | Nmse | Nmae
            | HammingLoss | LogLoss => MetricObjective::Minimize,
            _ => MetricObjective::Maximize,
        }
    }

    /// Resolve and validate the canonical metric/objective/output-kind matrix
    /// shared by training request projection, native execution, and standalone
    /// outcome verification.
    pub fn resolve_for_prediction_kind(
        name: &str,
        objective: MetricObjective,
        prediction_kind: crate::training::PredictionKind,
    ) -> Result<Self> {
        let metric = Self::from_name(name).ok_or_else(|| {
            DagMlError::CampaignValidation(format!("unsupported native selection metric `{name}`"))
        })?;
        let kind_compatible = match prediction_kind {
            crate::training::PredictionKind::RegressionPoint => metric.is_regression(),
            crate::training::PredictionKind::ClassLabel => !metric.is_regression(),
            crate::training::PredictionKind::ClassProbability
            | crate::training::PredictionKind::DecisionScore => false,
        };
        if objective != metric.objective() || !kind_compatible {
            return Err(DagMlError::CampaignValidation(format!(
                "selection metric `{name}` with objective {objective:?} is not supported for {prediction_kind:?} output"
            )));
        }
        Ok(metric)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegressionTargetBlock {
    pub level: PredictionLevel,
    pub unit_ids: Vec<PredictionUnitId>,
    pub values: Vec<Vec<f64>>,
    /// Sample-major validity: true means observed; absent means every cell is observed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validity_masks: Option<Vec<Vec<bool>>>,
    #[serde(default)]
    pub target_names: Vec<String>,
}

impl RegressionTargetBlock {
    /// Take the targets of these samples out.
    pub(crate) fn leave_out(&mut self, samples: &BTreeMap<SampleId, String>) {
        let kept = |unit: &PredictionUnitId| !matches!(unit, PredictionUnitId::Sample(row) if samples.contains_key(row));
        let mut units = self.unit_ids.iter();
        self.values.retain(|_| units.next().is_some_and(kept));
        let mut units = self.unit_ids.iter();
        if let Some(masks) = &mut self.validity_masks {
            masks.retain(|_| units.next().is_some_and(kept));
        }
        self.unit_ids.retain(kept);
    }

    pub fn validate_shape(&self) -> Result<usize> {
        if self.unit_ids.len() != self.values.len() {
            return Err(DagMlError::OofValidation(format!(
                "target block has {} unit ids but {} target rows",
                self.unit_ids.len(),
                self.values.len()
            )));
        }
        if self
            .unit_ids
            .iter()
            .any(|unit_id| unit_id.level() != self.level)
        {
            return Err(DagMlError::OofValidation(format!(
                "target block contains units outside level {:?}",
                self.level
            )));
        }
        let unique = self.unit_ids.iter().collect::<BTreeSet<_>>();
        if unique.len() != self.unit_ids.len() {
            return Err(DagMlError::OofValidation(
                "target block contains duplicate unit ids".to_string(),
            ));
        }
        let width = self.values.first().map_or(0, Vec::len);
        if width == 0 {
            return Err(DagMlError::OofValidation(
                "target block has empty target rows".to_string(),
            ));
        }
        if self.values.iter().any(|row| row.len() != width) {
            return Err(DagMlError::OofValidation(
                "target block has ragged target rows".to_string(),
            ));
        }
        if let Some(masks) = &self.validity_masks {
            if masks.len() != self.values.len() || masks.iter().any(|row| row.len() != width) {
                return Err(DagMlError::OofValidation(
                    "target validity_masks shape must match target values (sample-major)"
                        .to_string(),
                ));
            }
        }
        if self.values.iter().flatten().any(|value| !value.is_finite()) {
            return Err(DagMlError::OofValidation(
                "target block contains non-finite values".to_string(),
            ));
        }
        if !self.target_names.is_empty() && self.target_names.len() != width {
            return Err(DagMlError::OofValidation(format!(
                "target block has {} target names for width {}",
                self.target_names.len(),
                width
            )));
        }
        Ok(width)
    }

    pub(crate) fn has_missing_values(&self) -> bool {
        self.validity_masks
            .as_ref()
            .is_some_and(|masks| masks.iter().flatten().any(|observed| !observed))
    }

    /// Canonical finite transport for hidden labels, without changing identity or row coverage.
    pub(crate) fn canonicalized(&self) -> Result<Self> {
        self.validate_shape()?;
        let mut block = self.clone();
        if let Some(masks) = &block.validity_masks {
            for (row, mask) in block.values.iter_mut().zip(masks) {
                for (value, observed) in row.iter_mut().zip(mask) {
                    if !observed {
                        *value = 0.0;
                    }
                }
            }
        }
        Ok(block)
    }

    pub(crate) fn require_complete_targets(&self, operation: &str) -> Result<()> {
        self.validate_shape()?;
        if self.has_missing_values() {
            return Err(DagMlError::OofValidation(format!(
                "masked regression targets are unsupported for {operation}; use sample-level scoring without prediction merges"
            )));
        }
        Ok(())
    }
}

/// Mandatory, central *merge target-coverage* invariant — the single gate every merge reassembly
/// handler (separation/concat, fusion, off-fold) must pass through before emitting (or declining to
/// emit) a producer-level [`RegressionTargetBlock`] for a reassembled merge prediction. It closes
/// audit R-P1-9: a merge that *should* be scored must never silently produce **no** score.
///
/// A merge reassembles its output's `y_true` by collecting the per-branch validation/off-fold target
/// records into `by_sample_target`. The scoring path ([`super::runtime`]'s `apply_result_scoring`)
/// pairs a prediction block 1:1 with a target block that covers *exactly* its samples — so a partial
/// target block cannot be scored. There are exactly three legitimate outcomes:
///
/// 1. **No contributing branch emitted targets** (`by_sample_target` empty) — the merge is simply
///    unscored. Returns `Ok(None)`; the caller emits no [`RegressionTargetBlock`]. This is the common
///    "host never emitted `regression_targets`" case and stays a no-op (unchanged behavior).
/// 2. **Every merged sample is covered** — emit the 1:1 target block. Returns `Ok(Some(block))` in the
///    merge's declared `sample_id` order, ready to score.
/// 3. **At least one branch emitted targets but coverage is INCOMPLETE** — previously the partial
///    targets were silently dropped (`Vec::new()` → no score), so a merge that should have been scored
///    silently vanished from selection. This is now a hard validation **ERROR**: once ANY branch
///    contributes targets, the merge universe must be covered completely or the run fails loudly.
///
/// `merge_sample_ids` is the merge output's sample order (the universe to cover); `target_names` is the
/// reassembled target name vector (already unified across branches by the caller). The map is consumed
/// by `remove` on the success path so the caller need not clone it.
pub fn reassemble_merge_targets(
    producer_node: &NodeId,
    merge_sample_ids: &[SampleId],
    by_sample_target: &mut BTreeMap<SampleId, Vec<f64>>,
    target_names: Vec<String>,
) -> Result<Option<RegressionTargetBlock>> {
    if by_sample_target.is_empty() {
        return Ok(None);
    }
    let missing: Vec<String> = merge_sample_ids
        .iter()
        .filter(|sample_id| !by_sample_target.contains_key(*sample_id))
        .map(ToString::to_string)
        .collect();
    if !missing.is_empty() {
        return Err(DagMlError::OofValidation(format!(
            "merge node `{producer_node}` has partial target coverage: {} of {} merged sample(s) lack a y_true row ({}) while other contributing branch(es) emitted targets — a merge that some branch scores must have COMPLETE target coverage across the merge universe, never a silent no-score",
            missing.len(),
            merge_sample_ids.len(),
            missing.join(", ")
        )));
    }
    let values: Vec<Vec<f64>> = merge_sample_ids
        .iter()
        .map(|sample_id| {
            by_sample_target
                .remove(sample_id)
                .expect("target coverage was just verified complete")
        })
        .collect();
    Ok(Some(RegressionTargetBlock {
        validity_masks: None,
        level: PredictionLevel::Sample,
        unit_ids: merge_sample_ids
            .iter()
            .cloned()
            .map(PredictionUnitId::Sample)
            .collect(),
        values,
        target_names,
    }))
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RegressionMetricReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_domain: Option<crate::target_domain::TargetDomain>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grouping_key: Option<crate::policy::AggregationGroupingKey>,
    #[serde(default)]
    pub prediction_id: Option<String>,
    pub producer_node: NodeId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producer_port: Option<String>,
    /// Variant this score belongs to — distinguishes per-variant candidates when a generated
    /// campaign scores several variants, so native SELECT can pick the best. Skipped (None) for
    /// single-variant runs, so existing fixtures/fingerprints are byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_id: Option<VariantId>,
    /// Cross-language CONTENT fingerprint (hex sha256) of the operator-variant this score belongs to:
    /// the canonical form of the variant's LOWERED operator sub-sequence (Phase 5). The nirs4all host
    /// recomputes the SAME bytes from its own operator-choice config, so it can map a per-variant
    /// dag-ml report back to the config that produced it (replacing a brittle positional zip). Set
    /// only for operator-SELECT reports (the choice fingerprint from `OperatorVariantModel`'s
    /// `variant_labels`); skipped (None) for param-variant / single-variant runs, so existing
    /// fixtures/fingerprints stay byte-identical.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_label: Option<String>,
    pub partition: PredictionPartition,
    pub fold_id: Option<FoldId>,
    pub level: PredictionLevel,
    pub row_count: usize,
    pub target_width: usize,
    #[serde(default)]
    pub target_names: Vec<String>,
    pub metrics: BTreeMap<String, f64>,
    /// Opt-in reporting definitions; absent on every legacy/default report.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric_profile: Option<String>,
    /// Undefined values are omitted from metrics and carry a closed reason code.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub undefined_metrics: BTreeMap<String, String>,
}

impl RegressionMetricReport {
    pub fn validate(&self) -> Result<()> {
        if let Some(domain) = &self.target_domain {
            domain.validate()?;
            if self.level != PredictionLevel::Sample || self.target_width != 1 {
                return Err(DagMlError::OofValidation(
                    "categorical target domain requires mono-y sample score".into(),
                ));
            }
        }
        if let Some(key) = &self.grouping_key {
            key.validate()?;
            if self.level != PredictionLevel::Group {
                return Err(DagMlError::OofValidation(
                    "grouping_key requires a Group score report".into(),
                ));
            }
        }
        if self.row_count == 0 {
            return Err(DagMlError::OofValidation(
                "regression metric report has zero rows".to_string(),
            ));
        }
        if self.target_width == 0 {
            return Err(DagMlError::OofValidation(
                "regression metric report has zero target width".to_string(),
            ));
        }
        if !self.target_names.is_empty() && self.target_names.len() != self.target_width {
            return Err(DagMlError::OofValidation(format!(
                "regression metric report has {} target names for width {}",
                self.target_names.len(),
                self.target_width
            )));
        }
        if self.metrics.is_empty() {
            return Err(DagMlError::OofValidation(
                "regression metric report has no metrics".to_string(),
            ));
        }
        for (name, value) in &self.metrics {
            if name.trim().is_empty() {
                return Err(DagMlError::OofValidation(
                    "regression metric report contains an empty metric name".to_string(),
                ));
            }
            if !value.is_finite() {
                return Err(DagMlError::OofValidation(format!(
                    "regression metric `{name}` is not finite"
                )));
            }
        }
        if let Some(profile) = self.metric_profile.as_deref() {
            if profile == BINARY_TARGETS_PROFILE {
                let targets: BTreeSet<_> = self.target_names.iter().map(String::as_str).collect();
                if self.level != PredictionLevel::Sample
                    || self.target_width < 2
                    || targets.len() != self.target_width
                    || targets.iter().any(|name| name.trim().is_empty())
                    || self.target_domain.is_some()
                    || !self.undefined_metrics.is_empty()
                    || !self.metrics.contains_key("balanced_accuracy")
                    || self.metrics.keys().any(|key| {
                        let (name, suffix) = key.split_once(':').unwrap_or((key, ""));
                        !matches!(name, "accuracy" | "balanced_accuracy" | "f1")
                            || (name != key && !targets.contains(suffix))
                    })
                {
                    return Err(DagMlError::OofValidation(
                        "invalid binary target report".into(),
                    ));
                }
            } else if profile != POPULATION_RMSE_RATIOS_PROFILE {
                return Err(DagMlError::OofValidation(format!(
                    "unknown metric profile `{profile}`"
                )));
            } else if !self.metrics.contains_key("rmse") {
                return Err(DagMlError::OofValidation(
                    "profile report requires finite rmse".into(),
                ));
            }
        } else if !self.undefined_metrics.is_empty() {
            return Err(DagMlError::OofValidation(
                "undefined metrics require metric_profile".into(),
            ));
        }
        for (metric, reason) in &self.undefined_metrics {
            if self.metrics.contains_key(metric) {
                return Err(DagMlError::OofValidation(format!(
                    "metric `{metric}` is both defined and undefined"
                )));
            }
            if !matches!(
                (metric.as_str(), reason.as_str()),
                ("r2", "constant_target") | ("rpd" | "rpiq", "zero_rmse")
            ) {
                return Err(DagMlError::OofValidation(format!(
                    "unknown undefined metric/reason `{metric}` / `{reason}`"
                )));
            }
        }
        Ok(())
    }

    /// Remove the R2 of a validation fold in which the truth of a target has no variance, as with
    /// one scored row. Its value would only tell whether the predictions are exact. The R2 of
    /// several targets is the mean of theirs, so it is undefined with one of them.
    pub fn withhold_undefined_fold_r2(&mut self, targets: &RegressionTargetBlock) {
        if self.partition != PredictionPartition::Validation {
            return;
        }
        let r2 = RegressionMetricKind::R2.name();
        let names = target_metric_names(self.target_width, &self.target_names);
        for (column, name) in names.iter().enumerate() {
            let masks = targets.validity_masks.as_ref();
            let truth = targets
                .values
                .iter()
                .enumerate()
                .filter(|(row, _)| masks.is_none_or(|masks| masks[*row][column]))
                .map(|(_, values)| values[column])
                .collect::<Vec<_>>();
            if total_sum_of_squares(&truth) == 0.0 {
                self.metrics.remove(&format!("{r2}:{name}"));
                self.metrics.remove(r2);
            }
        }
    }

    /// Whether the R2 of this validation report is undefined. Reports of earlier versions hold a
    /// value for a single row, so the row count decides. A constant truth is known by the withheld
    /// R2: the scorer always computes the four numeric metrics together.
    pub(crate) fn fold_r2_is_undefined(&self) -> bool {
        self.partition == PredictionPartition::Validation
            && (self.row_count < MIN_R2_FOLD_ROWS || r2_is_withheld(&self.metrics))
    }

    /// Refuse to choose anything from the undefined R2 of this validation fold.
    pub(crate) fn refuse_undefined_fold_r2(&self, metric: &str) -> Result<()> {
        if is_r2(metric) && self.fold_r2_is_undefined() {
            return Err(undefined_fold_r2(
                self.fold_id.as_ref().map(FoldId::as_str),
                self.row_count,
            ));
        }
        Ok(())
    }

    pub fn into_candidate_score(self, candidate_id: impl Into<String>) -> Result<CandidateScore> {
        self.validate()?;
        let mut metadata = BTreeMap::from([
            (
                "producer_node".to_string(),
                serde_json::json!(self.producer_node),
            ),
            ("partition".to_string(), serde_json::json!(self.partition)),
            (
                "metric_level".to_string(),
                serde_json::json!(prediction_level_name(self.level)),
            ),
            ("row_count".to_string(), serde_json::json!(self.row_count)),
            (
                "target_width".to_string(),
                serde_json::json!(self.target_width),
            ),
        ]);
        if let Some(prediction_id) = self.prediction_id {
            metadata.insert(
                "prediction_id".to_string(),
                serde_json::json!(prediction_id),
            );
        }
        if let Some(producer_port) = self.producer_port {
            metadata.insert(
                "producer_port".to_string(),
                serde_json::json!(producer_port),
            );
        }
        if let Some(fold_id) = self.fold_id {
            metadata.insert("fold_id".to_string(), serde_json::json!(fold_id));
        }
        if let Some(variant_id) = self.variant_id {
            metadata.insert("variant_id".to_string(), serde_json::json!(variant_id));
        }
        if !self.target_names.is_empty() {
            metadata.insert(
                "target_names".to_string(),
                serde_json::json!(self.target_names),
            );
        }
        if let Some(key) = &self.grouping_key {
            metadata.insert("grouping_key".into(), serde_json::to_value(key)?);
        }
        let mut metrics = self.metrics;
        if let Some(profile) = self.metric_profile {
            metadata.insert("metric_profile".into(), serde_json::json!(profile));
            // The RMSE ratios are report-only: neither defined nor undefined
            // diagnostic values can become selectable objectives. The class
            // metrics of binary targets are the score of the model, so they stay selectable.
            if profile != BINARY_TARGETS_PROFILE {
                metrics.retain(|metric, _| metric == "rmse");
            }
        }
        if !self.undefined_metrics.is_empty() {
            metadata.insert(
                "undefined_metrics".into(),
                serde_json::json!(self.undefined_metrics),
            );
        }
        let score = CandidateScore {
            candidate_id: candidate_id.into(),
            metrics,
            metadata,
        };
        score.validate()?;
        Ok(score)
    }
}

pub fn regression_report_to_candidate_score(
    candidate_id: impl Into<String>,
    report: RegressionMetricReport,
) -> Result<CandidateScore> {
    report.into_candidate_score(candidate_id)
}

pub fn score_regression_prediction_block(
    predictions: &PredictionBlock,
    targets: &RegressionTargetBlock,
    metrics: &[RegressionMetricKind],
) -> Result<RegressionMetricReport> {
    score_sample_block(predictions, targets, metrics, false, None)
}

pub(crate) fn score_sample_block(
    predictions: &PredictionBlock,
    targets: &RegressionTargetBlock,
    metrics: &[RegressionMetricKind],
    binary_targets: bool,
    probabilities: Option<&ClassificationProbabilityBlock>,
) -> Result<RegressionMetricReport> {
    let width = validate_sample_prediction_block(predictions)?;
    let prediction_units = predictions
        .sample_ids
        .iter()
        .cloned()
        .map(PredictionUnitId::Sample)
        .collect::<Vec<_>>();
    let mut report = score_regression_rows(
        PredictionRows {
            classes: probabilities.map_or(&[], |p| p.class_labels.as_slice()),
            level: PredictionLevel::Sample,
            unit_ids: &prediction_units,
            values: &predictions.values,
            target_names: &predictions.target_names,
            width,
            origin: PredictionReportOrigin {
                prediction_id: predictions.prediction_id.clone(),
                producer_node: predictions.producer_node.clone(),
                producer_port: predictions.producer_port.clone(),
                partition: predictions.partition.clone(),
                fold_id: predictions.fold_id.clone(),
            },
        },
        targets,
        metrics,
        binary_targets,
    )?;
    if let Some(probabilities) = probabilities {
        add_probability_scores(&mut report, probabilities, targets, metrics);
    }
    Ok(report)
}

/// Score the emitted numeric feature as usual, but use an attested complete
/// class distribution for classification metrics. A projected one-column
/// probability is a valid stacking feature; it is not a multiclass label.
pub fn score_prediction_with_class_probabilities(
    predictions: &PredictionBlock,
    probabilities: &ClassificationProbabilityBlock,
    targets: &RegressionTargetBlock,
    metrics: &[RegressionMetricKind],
) -> Result<RegressionMetricReport> {
    probabilities.validate()?;
    if probabilities.producer_node != predictions.producer_node
        || probabilities.producer_port != predictions.producer_port
        || probabilities.partition != predictions.partition
        || probabilities.fold_id != predictions.fold_id
        || probabilities.sample_ids.iter().collect::<BTreeSet<_>>()
            != predictions.sample_ids.iter().collect::<BTreeSet<_>>()
    {
        return Err(DagMlError::OofValidation(
            "classification probabilities do not match their prediction block".to_string(),
        ));
    }
    if probabilities.point_is_class_label {
        if predictions
            .values
            .iter()
            .any(|row| row.len() != 1 || !probabilities.class_labels.contains(&row[0]))
        {
            return Err(DagMlError::OofValidation(
                "hard decisions must belong to the attested class axis".to_string(),
            ));
        }
        return score_sample_block(predictions, targets, metrics, false, Some(probabilities));
    }
    let by_sample = probabilities
        .sample_ids
        .iter()
        .zip(&probabilities.values)
        .collect::<BTreeMap<_, _>>();
    let class_values = predictions
        .sample_ids
        .iter()
        .map(|sample| {
            let row = by_sample
                .get(sample)
                .expect("matched probability identities");
            let selected = crate::runtime::class_id_of_distribution(row);
            vec![probabilities.class_labels[selected]]
        })
        .collect();
    let mut label_block = predictions.clone();
    label_block.values = class_values;
    let classification_metrics = metrics
        .iter()
        .copied()
        .filter(|metric| !metric.is_regression())
        .collect::<Vec<_>>();
    let class_report = score_sample_block(
        &label_block,
        targets,
        &classification_metrics,
        false,
        Some(probabilities),
    )?;
    let mut report = score_regression_prediction_block(predictions, targets, metrics)?;
    for (metric, value) in class_report.metrics {
        report.metrics.insert(metric, value);
    }
    Ok(report)
}

/// Add the requested scores that read the distribution of each row with a known class.
fn add_probability_scores(
    report: &mut RegressionMetricReport,
    probabilities: &ClassificationProbabilityBlock,
    targets: &RegressionTargetBlock,
    metrics: &[RegressionMetricKind],
) {
    let asked = metrics.iter().filter(|metric| metric.needs_probabilities());
    let asked = asked.collect::<Vec<_>>();
    if asked.is_empty() || report.target_width != 1 {
        return;
    }
    let rows = targets.unit_ids.iter().enumerate();
    let known = rows.filter(|(row, _)| {
        let masks = targets.validity_masks.as_ref();
        masks.is_none_or(|masks| masks[*row][0])
    });
    let truth = known.map(|(row, unit)| (unit, targets.values[row][0]));
    let truth = truth.collect::<BTreeMap<_, _>>();
    let rows = probabilities.sample_ids.iter().zip(&probabilities.values);
    let rows = rows.filter_map(|(sample, row)| {
        let class = truth.get(&PredictionUnitId::Sample(sample.clone()))?;
        Some((row.as_slice(), *class))
    });
    let rows = rows.collect::<Vec<_>>();
    for metric in asked {
        if let Some(score) = probability_score(metric.name(), &probabilities.class_labels, &rows) {
            report.metrics.insert(metric.name().into(), score);
        }
    }
}

/// The report of an average over folds, with the metrics that read its class probabilities.
pub(crate) fn score_average_block(
    average: &OofAverageBlock,
    metrics: &[RegressionMetricKind],
    binary_targets: bool,
) -> Result<RegressionMetricReport> {
    let (predictions, targets) = (&average.predictions, &average.y_true);
    let mut report = score_aggregate_block(
        predictions,
        targets,
        metrics,
        binary_targets,
        average.classification_probabilities.as_ref(),
    )?;
    if let Some(probabilities) = &average.classification_probabilities {
        add_probability_scores(&mut report, probabilities, targets, metrics);
    }
    Ok(report)
}

pub fn score_regression_aggregated_block(
    predictions: &AggregatedPredictionBlock,
    targets: &RegressionTargetBlock,
    metrics: &[RegressionMetricKind],
) -> Result<RegressionMetricReport> {
    score_aggregate_block(predictions, targets, metrics, false, None)
}

pub(crate) fn score_aggregate_block(
    predictions: &AggregatedPredictionBlock,
    targets: &RegressionTargetBlock,
    metrics: &[RegressionMetricKind],
    binary_targets: bool,
    probabilities: Option<&ClassificationProbabilityBlock>,
) -> Result<RegressionMetricReport> {
    let width = predictions.validate_shape()?;
    score_regression_rows(
        PredictionRows {
            classes: probabilities.map_or(&[], |p| p.class_labels.as_slice()),
            level: predictions.level,
            unit_ids: &predictions.unit_ids,
            values: &predictions.values,
            target_names: &predictions.target_names,
            width,
            origin: PredictionReportOrigin {
                prediction_id: predictions.prediction_id.clone(),
                producer_node: predictions.producer_node.clone(),
                producer_port: predictions.producer_port.clone(),
                partition: predictions.partition.clone(),
                fold_id: predictions.fold_id.clone(),
            },
        },
        targets,
        metrics,
        binary_targets,
    )
}

/// Current on-disk schema version for newly written [`ScoreSet`] documents.
pub const SCORE_SET_SCHEMA_VERSION: u32 = 2;
pub const LEGACY_SCORE_SET_SCHEMA_VERSION: u32 = 1;
pub const MIN_READABLE_SCORE_SET_SCHEMA_VERSION: u32 = 1;

fn default_score_set_schema_version() -> u32 {
    LEGACY_SCORE_SET_SCHEMA_VERSION
}

/// Exact identity of a report within a [`ScoreSet`]. An untagged summary
/// retains a null variant, even when displayed alongside a selected model.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreReportKey {
    pub producer_node: NodeId,
    pub producer_port: Option<String>,
    pub variant_id: Option<VariantId>,
    pub partition: PredictionPartition,
    pub fold_id: Option<FoldId>,
    pub level: PredictionLevel,
}

impl RegressionMetricReport {
    /// Return the identity used both for uniqueness and persisted references.
    pub fn key(&self) -> ScoreReportKey {
        ScoreReportKey {
            producer_node: self.producer_node.clone(),
            producer_port: self.producer_port.clone(),
            variant_id: self.variant_id.clone(),
            partition: self.partition.clone(),
            fold_id: self.fold_id.clone(),
            level: self.level,
        }
    }
}

/// A persisted collection of per-block regression metric reports — the native, cross-language
/// score record produced by a run (one report per [`ScoreReportKey`]).
///
/// Unlike the prediction-*value* cache (which is Validation-only and leakage-gated), scores are
/// scalars derived from `y_true` and carry no feature data, so they are safe to persist for
/// every partition (train / validation / test / final). This is the score half of "dag-ml owns
/// prediction/score persistence natively" — the Python (or any host) `RunResult` reads these
/// scalars by identity, with no recomputation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreSet {
    #[serde(default = "default_score_set_schema_version")]
    pub schema_version: u32,
    pub plan_id: String,
    /// The metric SELECT optimized for this run (e.g. `"rmse"`), if a selection ran. Metadata only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_metric: Option<String>,
    pub reports: Vec<RegressionMetricReport>,
    /// The variants that are not in the comparison because an operator failed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_variants: Vec<FailedVariant>,
}

/// A variant whose operator failed in cross-validation. It has no score.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FailedVariant {
    pub variant_id: VariantId,
    /// As in the variant catalogue.
    pub choices: BTreeMap<String, crate::generation::GenerationChoice>,
    /// Type and first line of the error, with the fold.
    pub error: String,
}

impl ScoreSet {
    /// Validate the version, plan id, every report, and report-key uniqueness.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version < MIN_READABLE_SCORE_SET_SCHEMA_VERSION
            || self.schema_version > SCORE_SET_SCHEMA_VERSION
        {
            return Err(DagMlError::OofValidation(format!(
                "score set schema version {} is unsupported (current {SCORE_SET_SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        if self.plan_id.trim().is_empty() {
            return Err(DagMlError::OofValidation(
                "score set has an empty plan_id".to_string(),
            ));
        }
        let mut failed = BTreeSet::new();
        for variant in &self.failed_variants {
            if !failed.insert(&variant.variant_id) {
                return Err(DagMlError::OofValidation(format!(
                    "score set has the failed variant `{}` twice",
                    variant.variant_id
                )));
            }
        }
        let mut seen: BTreeSet<ScoreReportKey> = BTreeSet::new();
        for report in &self.reports {
            report.validate()?;
            if let Some(metric) = &self.selection_metric {
                if let Some(reason) = report.undefined_metrics.get(metric) {
                    return Err(DagMlError::OofValidation(format!(
                        "selection metric `{metric}` is undefined: {reason}"
                    )));
                }
                if report.metric_profile.as_deref() == Some(POPULATION_RMSE_RATIOS_PROFILE)
                    && metric != "rmse"
                {
                    return Err(DagMlError::OofValidation(
                        "population RMSE ratio profile selects on rmse only".into(),
                    ));
                }
            }
            if self.schema_version == LEGACY_SCORE_SET_SCHEMA_VERSION
                && report.grouping_key.is_some()
            {
                return Err(DagMlError::OofValidation(
                    "score set V1 reports must not carry grouping_key".to_string(),
                ));
            }
            match (self.schema_version, report.producer_port.as_deref()) {
                (LEGACY_SCORE_SET_SCHEMA_VERSION, Some(_)) => {
                    return Err(DagMlError::OofValidation(
                        "score set V1 reports must not carry producer_port".to_string(),
                    ));
                }
                (SCORE_SET_SCHEMA_VERSION, Some(port)) if port.trim().is_empty() => {
                    return Err(DagMlError::OofValidation(
                        "score set V2 report has an empty producer_port".to_string(),
                    ));
                }
                (SCORE_SET_SCHEMA_VERSION, None) => {
                    return Err(DagMlError::OofValidation(
                        "score set V2 requires producer_port on every report".to_string(),
                    ));
                }
                _ => {}
            }
            if !seen.insert(report.key()) {
                return Err(DagMlError::OofValidation(format!(
                    "score set has a duplicate report for node `{}` port {:?} partition {:?} fold {:?} level {:?}",
                    report.producer_node,
                    report.producer_port,
                    report.partition,
                    report.fold_id,
                    report.level
                )));
            }
        }
        Ok(())
    }
}

/// Fewest rows of a validation fold for which R2 is defined.
const MIN_R2_FOLD_ROWS: usize = 2;

fn is_r2(metric: &str) -> bool {
    describe_score_metric(metric)
        .is_some_and(|known| known.canonical_name == RegressionMetricKind::R2.name())
}

fn r2_is_withheld(metrics: &BTreeMap<String, f64>) -> bool {
    let reports = |metric: RegressionMetricKind| metrics.contains_key(metric.name());
    !reports(RegressionMetricKind::R2)
        && reports(RegressionMetricKind::Mse)
        && reports(RegressionMetricKind::Rmse)
        && reports(RegressionMetricKind::Mae)
}

fn undefined_fold_r2(fold: Option<&str>, rows: usize) -> DagMlError {
    let fold = fold.map_or_else(String::new, |fold| format!(" `{fold}`"));
    let reason = match rows {
        1 => "which has 1 row: R2 needs at least two".to_string(),
        rows if rows < MIN_R2_FOLD_ROWS => format!("which has {rows} rows: R2 needs at least two"),
        rows => format!(
            "which has {rows} rows but a single true value of a target: R2 needs at least two different ones"
        ),
    };
    DagMlError::OofValidation(format!(
        "metric `r2` is undefined in validation fold{fold}, {reason}; use `rmse`, or select by the pooled out-of-fold score of several folds"
    ))
}

/// Refuse a search that would compare the R2 of single folds when a fold is too small for one.
pub(crate) fn refuse_undefined_r2_folds(
    metric: RegressionMetricKind,
    folds: &FoldSet,
) -> Result<()> {
    let small = folds
        .folds
        .iter()
        .find(|fold| fold.validation_sample_ids.len() < MIN_R2_FOLD_ROWS);
    match small {
        Some(fold) if metric == RegressionMetricKind::R2 => Err(undefined_fold_r2(
            Some(fold.fold_id.as_str()),
            fold.validation_sample_ids.len(),
        )),
        _ => Ok(()),
    }
}

/// Refuse to rank a candidate by an R2 that is undefined in its report.
pub(crate) fn refuse_undefined_candidate_r2(
    metric: &str,
    candidate: &CandidateScore,
) -> Result<()> {
    let text = |key: &str| {
        candidate
            .metadata
            .get(key)
            .and_then(serde_json::Value::as_str)
    };
    let rows = candidate
        .metadata
        .get("row_count")
        .and_then(serde_json::Value::as_u64)
        .and_then(|rows| usize::try_from(rows).ok());
    let withheld = text("partition") == Some("validation") && r2_is_withheld(&candidate.metrics);
    match rows {
        Some(rows) if is_r2(metric) && (rows < MIN_R2_FOLD_ROWS || withheld) => {
            Err(undefined_fold_r2(text("fold_id"), rows))
        }
        _ => Ok(()),
    }
}

#[derive(Clone, Debug)]
struct PredictionReportOrigin {
    prediction_id: Option<String>,
    producer_node: NodeId,
    producer_port: Option<String>,
    partition: PredictionPartition,
    fold_id: Option<FoldId>,
}

#[derive(Clone, Debug)]
struct PredictionRows<'a> {
    classes: &'a [f64],
    level: PredictionLevel,
    unit_ids: &'a [PredictionUnitId],
    values: &'a [Vec<f64>],
    target_names: &'a [String],
    width: usize,
    origin: PredictionReportOrigin,
}

fn score_regression_rows(
    predictions: PredictionRows<'_>,
    targets: &RegressionTargetBlock,
    metrics: &[RegressionMetricKind],
    binary_targets: bool,
) -> Result<RegressionMetricReport> {
    if metrics.is_empty() {
        return Err(DagMlError::OofValidation(
            "no regression metrics requested".to_string(),
        ));
    }
    let mut requested_metrics = BTreeSet::new();
    for metric in metrics {
        if !requested_metrics.insert(*metric) {
            return Err(DagMlError::OofValidation(format!(
                "duplicate regression metric `{}` requested",
                metric.name()
            )));
        }
    }

    let target_width = targets.validate_shape()?;
    if predictions.width != target_width {
        return Err(DagMlError::OofValidation(format!(
            "prediction width {} does not match target width {target_width}",
            predictions.width
        )));
    }
    if predictions.level != targets.level {
        return Err(DagMlError::OofValidation(format!(
            "prediction level {:?} does not match target level {:?}",
            predictions.level, targets.level
        )));
    }
    if !predictions.target_names.is_empty()
        && !targets.target_names.is_empty()
        && predictions.target_names != targets.target_names
    {
        return Err(DagMlError::OofValidation(
            "prediction target names do not match target block names".to_string(),
        ));
    }

    let target_by_unit = targets
        .unit_ids
        .iter()
        .zip(targets.values.iter().map(Vec::as_slice))
        .collect::<BTreeMap<_, _>>();
    let mut aligned_predictions = Vec::with_capacity(predictions.unit_ids.len());
    let mut aligned_targets = Vec::with_capacity(predictions.unit_ids.len());
    for (unit_id, prediction_row) in predictions.unit_ids.iter().zip(predictions.values.iter()) {
        let target_row = target_by_unit.get(unit_id).ok_or_else(|| {
            DagMlError::OofValidation(format!(
                "prediction unit `{unit_id}` is missing from target block"
            ))
        })?;
        aligned_predictions.push(prediction_row.as_slice());
        aligned_targets.push(*target_row);
    }
    if aligned_predictions.len() != target_by_unit.len() {
        return Err(DagMlError::OofValidation(
            "target block contains units not present in predictions".to_string(),
        ));
    }

    let target_names = if !predictions.target_names.is_empty() {
        predictions.target_names.to_vec()
    } else {
        targets.target_names.clone()
    };
    if binary_targets
        && (metrics.iter().any(|metric| {
            !matches!(
                metric,
                RegressionMetricKind::BalancedAccuracy
                    | RegressionMetricKind::Accuracy
                    | RegressionMetricKind::F1
            )
        }) || predictions.level != PredictionLevel::Sample
            || predictions.width < 2
            || predictions.target_names.len() != predictions.width
            || predictions.target_names != targets.target_names
            || targets.validity_masks.is_some()
            || aligned_predictions
                .iter()
                .chain(&aligned_targets)
                .any(|row| row.iter().any(|&v| v != 0.0 && v != 1.0)))
    {
        return Err(DagMlError::OofValidation(
            "binary target classification requires aligned named targets and observed hard decisions in {0, 1}".into(),
        ));
    }
    if targets.has_missing_values() {
        return score_masked_regression_rows(predictions, targets, metrics, target_names);
    }
    let metric_suffixes = target_metric_names(predictions.width, &target_names);
    let provider_output_ids = (0..predictions.width)
        .map(|index| format!("output:{index}"))
        .collect::<Vec<_>>();
    let metric_units = predictions
        .unit_ids
        .iter()
        .map(MetricUnitId::from)
        .collect::<Vec<_>>();
    let prediction_values = aligned_predictions
        .iter()
        .map(|row| row.to_vec())
        .collect::<Vec<_>>();
    let target_values = aligned_targets
        .iter()
        .map(|row| row.to_vec())
        .collect::<Vec<_>>();
    let scope = MetricEvaluationScope {
        producer_node: predictions.origin.producer_node.clone(),
        producer_port: predictions.origin.producer_port.clone(),
        prediction_id: predictions.origin.prediction_id.clone(),
        variant_id: None,
        partition: predictions.origin.partition.clone(),
        fold_id: predictions.origin.fold_id.clone(),
        level: predictions.level,
    };
    let mut values = BTreeMap::new();
    for metric in metrics {
        // The scores of the distributions come with them, in `add_probability_scores`.
        if metric.needs_probabilities() {
            continue;
        }
        let (task_kind, prediction_kind) = match metric.is_regression() {
            true => (
                LearningTaskKind::Regression,
                PredictionKind::RegressionPoint,
            ),
            false => (
                LearningTaskKind::MulticlassClassification,
                PredictionKind::ClassLabel,
            ),
        };
        let task = MetricEvaluationTask {
            schema_version: METRIC_EVALUATION_TASK_SCHEMA_VERSION,
            request_id: format!(
                "metric:{}:{}",
                predictions.origin.producer_node,
                metric.name()
            ),
            metric: builtin_metric_reference(*metric)?,
            task_kind,
            prediction_kind,
            scope: scope.clone(),
            unit_ids: metric_units.clone(),
            predictions: prediction_values.clone(),
            targets: target_values.clone(),
            output_ids: provider_output_ids.clone(),
            sample_weights: None,
            missing_mask: None,
            group_ids: None,
            task_fingerprint: String::new(),
        };
        let Some((aggregate, components)) =
            evaluate_builtin_metric(*metric, &task, predictions.classes)?
        else {
            continue;
        };
        values.insert(metric.name().to_string(), aggregate);
        for (component, suffix) in components.into_iter().zip(&metric_suffixes) {
            values.insert(format!("{}:{suffix}", metric.name()), component.value);
        }
    }

    let report = RegressionMetricReport {
        metric_profile: binary_targets.then(|| BINARY_TARGETS_PROFILE.to_owned()),
        undefined_metrics: BTreeMap::new(),
        target_domain: None,
        grouping_key: None,
        prediction_id: predictions.origin.prediction_id,
        producer_node: predictions.origin.producer_node,
        producer_port: predictions.origin.producer_port,
        variant_id: None,
        variant_label: None,
        partition: predictions.origin.partition,
        fold_id: predictions.origin.fold_id,
        level: predictions.level,
        row_count: predictions.unit_ids.len(),
        target_width: predictions.width,
        target_names,
        metrics: values,
    };
    report.validate()?;
    Ok(report)
}

/// Slice observed cells in the coordinator, then reuse the same native metric providers.
/// Each output is evaluated independently and the public scalar is their unweighted mean. An
/// output that no external test row observes has no part in it.
fn score_masked_regression_rows(
    predictions: PredictionRows<'_>,
    targets: &RegressionTargetBlock,
    metrics: &[RegressionMetricKind],
    target_names: Vec<String>,
) -> Result<RegressionMetricReport> {
    score_masked_regression_rows_with_grouping(predictions, targets, metrics, target_names, false)
}

pub(crate) fn score_independent_unit_block(
    predictions: &AggregatedPredictionBlock,
    targets: &RegressionTargetBlock,
    metrics: &[RegressionMetricKind],
    key: &crate::policy::AggregationGroupingKey,
) -> Result<RegressionMetricReport> {
    key.validate()?;
    if predictions.level != PredictionLevel::Group || targets.level != PredictionLevel::Group {
        return Err(DagMlError::OofValidation(
            "independent-unit score requires Group rows".into(),
        ));
    }
    let mut report = if targets.validity_masks.is_some() {
        predictions.validate_shape()?;
        targets.validate_shape()?;
        if predictions.unit_ids.iter().collect::<BTreeSet<_>>()
            != targets.unit_ids.iter().collect::<BTreeSet<_>>()
            || predictions.values[0].len() != targets.values[0].len()
        {
            return Err(DagMlError::OofValidation(
                "independent-unit score identity/width mismatch".into(),
            ));
        }
        score_masked_regression_rows_with_grouping(
            PredictionRows {
                classes: &[],
                level: predictions.level,
                unit_ids: &predictions.unit_ids,
                values: &predictions.values,
                target_names: &predictions.target_names,
                width: predictions.values[0].len(),
                origin: PredictionReportOrigin {
                    prediction_id: predictions.prediction_id.clone(),
                    producer_node: predictions.producer_node.clone(),
                    producer_port: predictions.producer_port.clone(),
                    partition: predictions.partition.clone(),
                    fold_id: predictions.fold_id.clone(),
                },
            },
            targets,
            metrics,
            predictions.target_names.clone(),
            true,
        )?
    } else {
        score_regression_aggregated_block(predictions, targets, metrics)?
    };
    report.grouping_key = Some(key.clone());
    report.validate()?;
    Ok(report)
}

fn score_masked_regression_rows_with_grouping(
    predictions: PredictionRows<'_>,
    targets: &RegressionTargetBlock,
    metrics: &[RegressionMetricKind],
    target_names: Vec<String>,
    independent_group: bool,
) -> Result<RegressionMetricReport> {
    if predictions.level != PredictionLevel::Sample && !independent_group {
        targets.require_complete_targets("group/target/observation scoring")?;
    }
    let masks = targets
        .validity_masks
        .as_ref()
        .expect("missing values have a mask");
    let target_rows = targets
        .unit_ids
        .iter()
        .enumerate()
        .map(|(index, unit)| (unit, index))
        .collect::<BTreeMap<_, _>>();
    let suffixes = target_metric_names(predictions.width, &target_names);
    let observed = |column: &usize| masks.iter().any(|row| row[*column]);
    let scored = (0..predictions.width).filter(observed).count();
    // A target without a value in the external test rows has no score there. The others do.
    let hidden = predictions.origin.partition == PredictionPartition::Test && scored > 0;
    let mut values = BTreeMap::new();
    let mut undefined = BTreeSet::new();
    for (column, suffix) in suffixes.iter().enumerate() {
        if hidden && !observed(&column) {
            continue;
        }
        let mut unit_ids = Vec::new();
        let mut observed_predictions = Vec::new();
        let mut observed_targets = Vec::new();
        for (unit, prediction) in predictions.unit_ids.iter().zip(predictions.values) {
            let row = target_rows[unit];
            if masks[row][column] {
                unit_ids.push(unit.clone());
                observed_predictions.push(vec![prediction[column]]);
                observed_targets.push(vec![targets.values[row][column]]);
            }
        }
        if unit_ids.is_empty() {
            return Err(DagMlError::OofValidation(format!(
                "masked regression target `{suffix}` has no observed values in scored partition {:?} fold {:?}",
                predictions.origin.partition, predictions.origin.fold_id
            )));
        }
        let observed = RegressionTargetBlock {
            level: predictions.level,
            unit_ids: unit_ids.clone(),
            values: observed_targets,
            validity_masks: None,
            target_names: Vec::new(),
        };
        let report = score_regression_rows(
            PredictionRows {
                classes: predictions.classes,
                level: predictions.level,
                unit_ids: &unit_ids,
                values: &observed_predictions,
                target_names: &[],
                width: 1,
                origin: predictions.origin.clone(),
            },
            &observed,
            metrics,
            false,
        )?;
        for metric in metrics {
            let Some(value) = report.metrics.get(metric.name()).copied() else {
                undefined.insert(metric.name());
                continue;
            };
            values.insert(format!("{}:{suffix}", metric.name()), value);
            *values.entry(metric.name().to_string()).or_insert(0.0) += value / scored as f64;
        }
    }
    values.retain(|name, _| !undefined.contains(name.as_str()));
    let report = RegressionMetricReport {
        metric_profile: None,
        undefined_metrics: BTreeMap::new(),
        target_domain: None,
        grouping_key: None,
        prediction_id: predictions.origin.prediction_id,
        producer_node: predictions.origin.producer_node,
        producer_port: predictions.origin.producer_port,
        variant_id: None,
        variant_label: None,
        partition: predictions.origin.partition,
        fold_id: predictions.origin.fold_id,
        level: predictions.level,
        row_count: predictions.unit_ids.len(),
        target_width: predictions.width,
        target_names,
        metrics: values,
    };
    report.validate()?;
    Ok(report)
}

fn validate_sample_prediction_block(block: &PredictionBlock) -> Result<usize> {
    block.validate_content()
}

pub(crate) fn compute_metric_per_target(
    metric: RegressionMetricKind,
    width: usize,
    predictions: &[&[f64]],
    targets: &[&[f64]],
    classes: &[f64],
) -> Vec<f64> {
    (0..width)
        .map(|target_idx| match metric {
            RegressionMetricKind::Mse => {
                predictions
                    .iter()
                    .zip(targets.iter())
                    .map(|(prediction, target)| {
                        let error = prediction[target_idx] - target[target_idx];
                        error * error
                    })
                    .sum::<f64>()
                    / predictions.len() as f64
            }
            RegressionMetricKind::Rmse => (predictions
                .iter()
                .zip(targets.iter())
                .map(|(prediction, target)| {
                    let error = prediction[target_idx] - target[target_idx];
                    error * error
                })
                .sum::<f64>()
                / predictions.len() as f64)
                .sqrt(),
            RegressionMetricKind::Mae => {
                predictions
                    .iter()
                    .zip(targets.iter())
                    .map(|(prediction, target)| (prediction[target_idx] - target[target_idx]).abs())
                    .sum::<f64>()
                    / predictions.len() as f64
            }
            RegressionMetricKind::R2 => r2_for_target(target_idx, predictions, targets),
            RegressionMetricKind::Accuracy
            | RegressionMetricKind::BalancedAccuracy
            | RegressionMetricKind::F1 => {
                let pairs = predictions
                    .iter()
                    .zip(targets)
                    .map(|(p, t)| (p[target_idx], t[target_idx]));
                classification_metric(metric, pairs, predictions.len())
            }
            _ => {
                let column = |rows: &[&[f64]]| rows.iter().map(|row| row[target_idx]).collect();
                let (predicted, truth): (Vec<f64>, Vec<f64>) =
                    (column(predictions), column(targets));
                let scores = match metric.is_regression() {
                    true => scores::regression_scores(&truth, &predicted),
                    false => scores::class_scores(&truth, &predicted, classes),
                };
                scores.get(metric.name()).copied().unwrap_or(f64::NAN)
            }
        })
        .collect()
}

fn classification_metric(
    metric: RegressionMetricKind,
    pairs: impl Iterator<Item = (f64, f64)>,
    count: usize,
) -> f64 {
    match metric {
        RegressionMetricKind::Accuracy => {
            pairs.filter(|(p, t)| p.round() == t.round()).count() as f64 / count as f64
        }
        RegressionMetricKind::BalancedAccuracy => balanced_accuracy(pairs),
        RegressionMetricKind::F1 => weighted_f1(pairs, count),
        _ => unreachable!("only classification metrics have a class reduction"),
    }
}

fn weighted_f1(pairs: impl Iterator<Item = (f64, f64)>, count: usize) -> f64 {
    let mut counts: BTreeMap<i64, (usize, usize, usize)> = BTreeMap::new();
    for (prediction, target) in pairs {
        let actual = target.round() as i64;
        let predicted = prediction.round() as i64;
        counts.entry(actual).or_default().2 += 1;
        if actual == predicted {
            counts.entry(actual).or_default().0 += 1;
        } else {
            counts.entry(predicted).or_default().1 += 1;
        }
    }
    let total = count as f64;
    counts
        .values()
        .map(|(true_positive, false_positive, support)| {
            let false_negative = support - true_positive;
            let denominator = 2 * true_positive + false_positive + false_negative;
            if denominator == 0 {
                0.0
            } else {
                (2 * true_positive) as f64 / denominator as f64 * (*support as f64 / total)
            }
        })
        .sum()
}

/// Macro-average of recalls for the classes present in the truth.
fn balanced_accuracy(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    let mut per_class: BTreeMap<i64, (usize, usize)> = BTreeMap::new();
    for (prediction, true_value) in pairs {
        let class = true_value.round() as i64;
        let entry = per_class.entry(class).or_insert((0, 0));
        entry.1 += 1;
        if prediction.round() == true_value.round() {
            entry.0 += 1;
        }
    }
    if per_class.is_empty() {
        return 0.0;
    }
    let recall_sum: f64 = per_class
        .values()
        .map(|(correct, count)| *correct as f64 / *count as f64)
        .sum();
    recall_sum / per_class.len() as f64
}

fn r2_for_target(target_idx: usize, predictions: &[&[f64]], targets: &[&[f64]]) -> f64 {
    let truth = targets
        .iter()
        .map(|row| row[target_idx])
        .collect::<Vec<_>>();
    let errors = predictions
        .iter()
        .zip(&truth)
        .map(|(prediction, target)| prediction[target_idx] - target)
        .collect::<Vec<_>>();
    let ss_tot = total_sum_of_squares(&truth);
    if ss_tot == 0.0 {
        // Without variance, the value only tells whether the predictions are exact.
        return if errors.iter().all(|error| *error == 0.0) {
            1.0
        } else {
            0.0
        };
    }
    1.0 - errors.iter().map(|error| error * error).sum::<f64>() / ss_tot
}

/// The denominator of R2: the sum of squares of a truth around its mean. It is exactly zero
/// for a constant truth, whose rounded mean can differ from it, as with 0.1.
fn total_sum_of_squares(truth: &[f64]) -> f64 {
    if truth.iter().all(|value| *value == truth[0]) {
        return 0.0;
    }
    let mean = truth.iter().sum::<f64>() / truth.len() as f64;
    truth
        .iter()
        .map(|value| {
            let centered = value - mean;
            centered * centered
        })
        .sum::<f64>()
}

fn target_metric_names(width: usize, target_names: &[String]) -> Vec<String> {
    if target_names.is_empty() {
        (0..width).map(|idx| format!("target_{idx}")).collect()
    } else {
        target_names.to_vec()
    }
}

fn prediction_level_name(level: PredictionLevel) -> &'static str {
    match level {
        PredictionLevel::Observation => "observation",
        PredictionLevel::Sample => "sample",
        PredictionLevel::Target => "target",
        PredictionLevel::Group => "group",
    }
}

/// A host-emitted `y_true` block tagged with the prediction it scores (producer/partition/fold), so
/// the runtime can aggregate ground truth across folds to score cross-fold ensembles natively.
#[derive(Clone, Debug, PartialEq)]
pub struct RegressionTargetRecord {
    pub producer_node: NodeId,
    pub producer_port: Option<String>,
    /// Variant that produced the scored block — lets the cross-fold OOF average be computed
    /// per-variant (for native SELECT) without tagging every PredictionBlock with a variant.
    pub variant_id: Option<VariantId>,
    pub partition: PredictionPartition,
    pub fold_id: Option<FoldId>,
    pub block: RegressionTargetBlock,
}

/// Combine a producer's per-fold targets into one block (dedup by unit id — a sample's
/// ground truth is fold-independent), aligned to the producer's predictions.
///
/// Defense-in-depth (audit R-P0-1): records are grouped only by `producer_node`, but each carries a
/// `variant_id`. A sample's ground truth is variant-independent, so the same unit seen again must
/// carry the SAME `y_true`. If two records (e.g. from two variants sharing one context) disagree on a
/// unit's target, the ground truth has been mixed and the combined block would silently score against
/// a corrupted reference — that is refused rather than keeping whichever value happened to be first.
fn combine_partition_targets(
    producer: &NodeId,
    producer_port: &Option<String>,
    records: &[RegressionTargetRecord],
    partition: PredictionPartition,
) -> Result<RegressionTargetBlock> {
    let mut seen: BTreeMap<PredictionUnitId, (Vec<f64>, Vec<bool>)> = BTreeMap::new();
    let mut unit_ids = Vec::new();
    let mut values = Vec::new();
    let mut validity_masks = Vec::new();
    let mut has_masks = false;
    let mut target_names = Vec::new();
    for record in records {
        if &record.producer_node != producer
            || &record.producer_port != producer_port
            || record.partition != partition
        {
            continue;
        }
        if target_names.is_empty() {
            target_names = record.block.target_names.clone();
        }
        let block = record.block.canonicalized()?;
        has_masks |= block.validity_masks.is_some();
        for (index, (unit_id, row)) in block.unit_ids.iter().zip(&block.values).enumerate() {
            let mask = block
                .validity_masks
                .as_ref()
                .map_or_else(|| vec![true; row.len()], |masks| masks[index].clone());
            match seen.get(unit_id) {
                None => {
                    seen.insert(unit_id.clone(), (row.clone(), mask.clone()));
                    unit_ids.push(unit_id.clone());
                    values.push(row.clone());
                    validity_masks.push(mask);
                }
                Some((existing, existing_mask)) if existing != row || existing_mask != &mask => {
                    return Err(DagMlError::OofValidation(format!(
                        "producer `{producer}` has conflicting ground truth for unit `{unit_id:?}` across partition records — the y_true reference is mixed (e.g. several variants in one context); refusing to score against a corrupted reference"
                    )));
                }
                Some(_) => {}
            }
        }
    }
    Ok(RegressionTargetBlock {
        validity_masks: has_masks.then_some(validity_masks),
        level: PredictionLevel::Sample,
        unit_ids,
        values,
        target_names,
    })
}

/// The per-sample cross-fold OOF average of one producer, surfaced alongside its scalar report so the
/// host can show each OOF sample's averaged prediction (nirs4all's `(validation, avg)` row y_pred),
/// not only the pooled scalar. The block is keyed by `producer_node` / `partition = Validation` /
/// `fold_id = "avg"` — identical to the scalar [`RegressionMetricReport`] this pairs with — and the
/// `y_true` covers exactly the block's samples (same id set), so the host pairs them by id. This is
/// REPORT-grade output: it carries no variant tag (the block has none; the variant is stamped on the
/// report downstream) and never feeds a training/feature path, so OOF/leakage invariants are
/// unaffected. For a projected probability feature, classification metrics may instead be
/// scored from the matching complete class distribution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OofAverageBlock {
    pub predictions: AggregatedPredictionBlock,
    pub y_true: RegressionTargetBlock,
    /// Sample-aligned distribution used by a soft ensemble or retained alongside hard OOF decisions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classification_probabilities: Option<ClassificationProbabilityBlock>,
}

impl OofAverageBlock {
    /// Validate the stored axis and the decision rule before accepting a persisted average.
    pub(crate) fn validate_classification_evidence(&self) -> Result<()> {
        let Some(probabilities) = &self.classification_probabilities else {
            return Ok(());
        };
        probabilities.validate()?;
        let points = &self.predictions;
        if points.level != PredictionLevel::Sample
            || probabilities.producer_node != points.producer_node
            || probabilities.producer_port != points.producer_port
            || probabilities.partition != points.partition
            || probabilities.fold_id != points.fold_id
            || !probabilities
                .class_labels
                .windows(2)
                .all(|pair| pair[0] < pair[1])
            || points.unit_ids.len() != probabilities.sample_ids.len()
            || !points.unit_ids.iter().zip(&probabilities.sample_ids).all(
                |(id, sample)| matches!(id, PredictionUnitId::Sample(value) if value == sample),
            )
        {
            return Err(DagMlError::OofValidation(
                "averaged class probabilities do not match the prediction scope".into(),
            ));
        }
        for (point, distribution) in points.values.iter().zip(&probabilities.values) {
            if point.len() != 1
                || (probabilities.point_is_class_label
                    && !probabilities.class_labels.contains(&point[0]))
                || (points.partition != PredictionPartition::Validation
                    && (!probabilities.point_is_class_label
                        || point[0]
                            != probabilities.class_labels
                                [crate::runtime::class_id_of_distribution(distribution)]))
            {
                return Err(DagMlError::OofValidation(
                    "averaged decision does not match the declared class rule".into(),
                ));
            }
        }
        Ok(())
    }
}

/// The output of [`cross_fold_validation_reports`]: the scalar cross-fold OOF average reports (one per
/// producer, `fold_id = "avg"`) plus — purely additively — the per-sample OOF average block + `y_true`
/// each report was computed from. Callers that only need the scalars read `reports` and ignore
/// `oof_averages`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrossFoldValidation {
    pub reports: Vec<RegressionMetricReport>,
    pub oof_averages: Vec<OofAverageBlock>,
    /// The part of each fold in the averages `w_avg` of train and test rows.
    pub fold_weights: Vec<FoldWeights>,
}

/// Key of the diagnostics of a training outcome with the [`FoldWeights`] of each of its
/// variants, by their identifiers. A run without `w_avg` predictions of its own does not have it.
pub const FOLD_WEIGHTS: &str = "fold_weights";

/// The part of each fold in one `w_avg`, by its validation score. They sum to 1.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FoldWeights {
    pub producer_node: NodeId,
    pub producer_port: Option<String>,
    pub partition: PredictionPartition,
    pub weights: BTreeMap<FoldId, f64>,
}

/// Score the cross-fold OOF average per producer port: concatenate each `(producer_node,
/// producer_port)` pair's per-fold VALIDATION predictions into one block and score it against the
/// matching combined `y_true`. Yields one report per producer port with `fold_id = "avg"` —
/// nirs4all's `cv_best_score` row — plus, additively, the per-sample OOF average block + `y_true`
/// each report was computed from (so the host can fill the `(validation, avg)` row's per-sample
/// y_pred, not only the scalar). The per-fold join is identity-keyed; producer ports with a single
/// fold are skipped (nothing to ensemble).
///
/// `partition_mode` mirrors the campaign [`FoldPartitionMode`]:
/// under `Partition` (KFold) the per-producer OOF must be unique (each sample scored exactly once);
/// under `Resampled` (ShuffleSplit / repeated CV) a sample may appear in several folds — those
/// predictions are averaged by [`reduce_predictions_across_folds`] — so the across-fold uniqueness
/// gate is relaxed accordingly.
pub fn cross_fold_validation_reports(
    prediction_blocks: &[PredictionBlock],
    target_records: &[RegressionTargetRecord],
    metrics: &[RegressionMetricKind],
    partition_mode: FoldPartitionMode,
) -> Result<CrossFoldValidation> {
    cross_fold_validation_reports_with_probabilities(
        prediction_blocks,
        &[],
        target_records,
        metrics,
        partition_mode,
    )
}

/// Retain the projected OOF prediction values while scoring class labels from
/// their complete probability distributions when a host supplies both.
pub fn cross_fold_validation_reports_with_probabilities(
    prediction_blocks: &[PredictionBlock],
    probability_blocks: &[ClassificationProbabilityBlock],
    target_records: &[RegressionTargetRecord],
    metrics: &[RegressionMetricKind],
    partition_mode: FoldPartitionMode,
) -> Result<CrossFoldValidation> {
    cross_fold_validation_reports_with_classification(
        prediction_blocks,
        probability_blocks,
        target_records,
        metrics,
        partition_mode,
        &BTreeSet::new(),
    )
}

/// Score explicitly typed classification producers by vote when probabilities
/// are unavailable, even when regression metrics are retained in the report.
pub fn cross_fold_validation_reports_with_classification(
    prediction_blocks: &[PredictionBlock],
    probability_blocks: &[ClassificationProbabilityBlock],
    target_records: &[RegressionTargetRecord],
    metrics: &[RegressionMetricKind],
    partition_mode: FoldPartitionMode,
    classification_producers: &BTreeSet<NodeId>,
) -> Result<CrossFoldValidation> {
    cross_fold_validation_reports_min_folds(
        2,
        prediction_blocks,
        probability_blocks,
        target_records,
        crate::runtime::ScoreMetrics::Requested(metrics),
        partition_mode,
        classification_producers,
    )
}

/// [`cross_fold_validation_reports_with_classification`] scoring producers
/// with at least `min_folds` validation blocks (one only for a declared
/// single-holdout REFIT scope).
pub(crate) fn cross_fold_validation_reports_min_folds(
    min_folds: usize,
    prediction_blocks: &[PredictionBlock],
    probability_blocks: &[ClassificationProbabilityBlock],
    target_records: &[RegressionTargetRecord],
    scoring: crate::runtime::ScoreMetrics<'_>,
    partition_mode: FoldPartitionMode,
    classification_producers: &BTreeSet<NodeId>,
) -> Result<CrossFoldValidation> {
    let mut producers: Vec<(NodeId, Option<String>)> = Vec::new();
    let mut by_producer: BTreeMap<(NodeId, Option<String>), Vec<PredictionBlock>> = BTreeMap::new();
    for block in prediction_blocks {
        if block.partition != PredictionPartition::Validation {
            continue;
        }
        let key = (block.producer_node.clone(), block.producer_port.clone());
        if !by_producer.contains_key(&key) {
            producers.push(key.clone());
        }
        by_producer.entry(key).or_default().push(block.clone());
    }
    let mut reports = Vec::new();
    let mut oof_averages = Vec::new();
    for (producer, producer_port) in &producers {
        let blocks = &by_producer[&(producer.clone(), producer_port.clone())];
        if blocks.len() < min_folds {
            continue;
        }
        // Mandatory OOF coverage gate (spec rule 3), mode-aware. Under `Partition` the producer's
        // per-fold validation blocks must be UNIQUE — exactly one validation prediction per sample; a
        // sample appearing in two blocks would be a duplicated fold or — since `PredictionBlock` carries
        // no variant tag — two variants' OOF in a shared context (audit R-P0-1), and is refused (the
        // scoring-path analogue of the runtime merge handler's "mixes several variants" guard, so
        // cross-variant CV scores can NEVER mix here). Under `Resampled` (ShuffleSplit / repeated CV) a
        // sample is legitimately validated in several folds and its predictions are averaged by
        // `reduce_predictions_across_folds` below, so across-fold multiplicity is allowed; the per-block
        // within-fold uniqueness still holds via `validate_content`.
        let block_refs = blocks.iter().collect::<Vec<_>>();
        validate_producer_oof_coverage(producer, &block_refs, partition_mode, None)?;
        let targets = combine_partition_targets(
            producer,
            producer_port,
            target_records,
            PredictionPartition::Validation,
        )?;
        if targets.unit_ids.is_empty() {
            // No y_true was emitted for this producer (e.g. mock controllers) — nothing to score.
            continue;
        }
        // Projected stacking features retain their scalar averages. Class decisions are reduced
        // to one class per sample.
        let (metrics, kind) = scoring.for_output(producer, producer_port);
        let classification = kind.map_or_else(
            || {
                classification_producers.contains(producer)
                    || (!metrics.is_empty() && metrics.iter().all(|metric| !metric.is_regression()))
                    || probability_blocks.iter().any(|candidate| {
                        candidate.producer_node == *producer
                            && candidate.producer_port == *producer_port
                            && candidate.partition == PredictionPartition::Validation
                    })
            },
            |kind| kind == crate::training::PredictionKind::ClassLabel,
        );
        let binary_targets = scoring.binary_targets(producer);
        let (average, probability_average) = if classification {
            reduce_classification_folds(
                blocks,
                probability_blocks,
                None,
                "avg",
                PredictionPartition::Validation,
                binary_targets,
            )?
        } else {
            (reduce_predictions_across_folds(blocks, None, "avg")?, None)
        };
        reports.push(if let Some(probabilities) = probability_average.as_ref() {
            score_prediction_with_class_probabilities(&average, probabilities, &targets, &metrics)?
        } else {
            score_sample_block(&average, &targets, &metrics, binary_targets, None)?
        });
        oof_averages.push(oof_average_block(&average, &targets, probability_average));
    }
    Ok(CrossFoldValidation {
        reports,
        oof_averages,
        fold_weights: Vec::new(),
    })
}

/// Match one complete distribution per contributing fold, or none for a hard vote.
/// When one fold has class decisions only, all folds vote: the mean of the other
/// distributions would leave this fold out of the ensemble.
fn fold_probabilities<'a>(
    blocks: &[PredictionBlock],
    probability_blocks: &'a [ClassificationProbabilityBlock],
) -> Result<Vec<&'a ClassificationProbabilityBlock>> {
    let mut matched = Vec::new();
    for block in blocks {
        let mut candidates = probability_blocks.iter().filter(|candidate| {
            candidate.producer_node == block.producer_node
                && candidate.producer_port == block.producer_port
                && candidate.partition == block.partition
                && candidate.fold_id == block.fold_id
        });
        let Some(candidate) = candidates.next() else {
            continue;
        };
        if candidates.next().is_some() {
            return Err(DagMlError::OofValidation(
                "cross-fold classification probabilities are ambiguous".into(),
            ));
        }
        candidate.validate()?;
        if candidate.sample_ids.iter().collect::<BTreeSet<_>>()
            != block.sample_ids.iter().collect::<BTreeSet<_>>()
        {
            return Err(DagMlError::OofValidation(
                "classification probability sample identities differ from predictions".into(),
            ));
        }
        if candidate.point_is_class_label
            && block
                .values
                .iter()
                .any(|row| row.len() != 1 || !candidate.class_labels.contains(&row[0]))
        {
            return Err(DagMlError::OofValidation(
                "hard decisions must belong to the attested class axis".into(),
            ));
        }
        matched.push(candidate);
    }
    let incomplete = matched.len() != blocks.len();
    if matched.iter().any(|block| {
        block.point_is_class_label != matched[0].point_is_class_label
            || incomplete && !block.point_is_class_label
    }) {
        return Err(DagMlError::OofValidation(
            "cross-fold classification probabilities are incomplete or mix point semantics".into(),
        ));
    }
    if incomplete {
        matched.clear();
    }
    Ok(matched)
}

/// Score the held-out test cohort with each CV estimator's predictions combined by an equal
/// mean and, when every fold has a validation score, a validation-score-weighted mean. Test
/// identities must be identical across folds; a partial fold cannot silently change the
/// population being evaluated. A sparse branch may predict test rows in a fold with no
/// validation rows, so it can contribute to `avg` but cannot be assigned a `w_avg` weight.
pub fn cross_fold_test_reports(
    prediction_blocks: &[PredictionBlock],
    probability_blocks: &[ClassificationProbabilityBlock],
    target_records: &[RegressionTargetRecord],
    validation_reports: &[RegressionMetricReport],
    selection_metric: RegressionMetricKind,
    metrics: &[RegressionMetricKind],
) -> Result<CrossFoldValidation> {
    cross_fold_ensemble_reports(
        PredictionPartition::Test,
        prediction_blocks,
        probability_blocks,
        target_records,
        validation_reports,
        selection_metric,
        crate::runtime::ScoreMetrics::Requested(metrics),
        &|_| false,
    )
}

/// Report the average prediction of CV estimators on the whole training pool.
/// Per-fold `Train` reports remain scoped to each estimator's fit rows; the
/// separate `TrainPool` blocks provide one prediction from every fold estimator
/// for every training sample. These are report-only and never enter OOF selection.
pub fn cross_fold_train_reports(
    prediction_blocks: &[PredictionBlock],
    probability_blocks: &[ClassificationProbabilityBlock],
    target_records: &[RegressionTargetRecord],
    validation_reports: &[RegressionMetricReport],
    selection_metric: RegressionMetricKind,
    metrics: &[RegressionMetricKind],
) -> Result<CrossFoldValidation> {
    cross_fold_ensemble_reports(
        PredictionPartition::TrainPool,
        prediction_blocks,
        probability_blocks,
        target_records,
        validation_reports,
        selection_metric,
        crate::runtime::ScoreMetrics::Requested(metrics),
        &|_| false,
    )
}

/// `partial` says which nodes have folds that do not predict every test row: the row then has
/// the average of the folds that predict it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cross_fold_ensemble_reports(
    partition: PredictionPartition,
    prediction_blocks: &[PredictionBlock],
    probability_blocks: &[ClassificationProbabilityBlock],
    target_records: &[RegressionTargetRecord],
    validation_reports: &[RegressionMetricReport],
    selection_metric: RegressionMetricKind,
    scoring: crate::runtime::ScoreMetrics<'_>,
    partial: &dyn Fn(&NodeId) -> bool,
) -> Result<CrossFoldValidation> {
    let test = partition == PredictionPartition::Test;
    let scope = if test { "test" } else { "train" };
    let default_classification = !selection_metric.is_regression();
    let mut by_producer: BTreeMap<(NodeId, Option<String>), Vec<PredictionBlock>> = BTreeMap::new();
    for block in prediction_blocks
        .iter()
        .filter(|block| block.partition == partition && block.fold_id.is_some())
    {
        by_producer
            .entry((block.producer_node.clone(), block.producer_port.clone()))
            .or_default()
            .push(block.clone());
    }
    let mut output = CrossFoldValidation::default();
    // A fold weighs by the score that selects: that of the independent units, when they count.
    let by_unit = |report: &RegressionMetricReport| report.grouping_key.is_some();
    let level = match validation_reports.iter().any(by_unit) {
        true => PredictionLevel::Group,
        false => PredictionLevel::Sample,
    };
    for ((producer, port), blocks) in by_producer {
        if blocks.len() < 2 {
            continue;
        }
        let expected: BTreeSet<_> = blocks[0].sample_ids.iter().cloned().collect();
        let mut folds = BTreeSet::new();
        for block in &blocks {
            block.validate_content()?;
            let fold = block.fold_id.as_ref().expect("filtered above");
            if !folds.insert(fold.clone()) {
                return Err(DagMlError::OofValidation(format!(
                    "producer `{producer}` has duplicate {scope} fold `{fold}`"
                )));
            }
            let whole = test && !partial(&producer);
            if whole && block.sample_ids.iter().cloned().collect::<BTreeSet<_>>() != expected {
                return Err(DagMlError::OofValidation(format!(
                    "producer `{producer}` has inconsistent test sample identities across CV folds"
                )));
            }
        }
        let targets =
            combine_partition_targets(&producer, &port, target_records, partition.clone())?;
        if targets.unit_ids.is_empty() {
            continue;
        }
        let (metrics, kind) = scoring.for_output(&producer, &port);
        let binary_targets = scoring.binary_targets(&producer);
        let classification = kind.map_or(default_classification, |kind| {
            kind == crate::training::PredictionKind::ClassLabel
        });
        let mut scores = Vec::with_capacity(blocks.len());
        // A metric for another output family cannot weight this ensemble.
        // Leave the unweighted estimate available as for a sparse fold.
        if classification == default_classification {
            for block in &blocks {
                let report = validation_reports.iter().find(|report| {
                    report.producer_node == producer
                        && report.producer_port == port
                        && report.partition == PredictionPartition::Validation
                        && report.fold_id == block.fold_id
                        && report.level == level
                });
                let Some(report) = report else {
                    continue;
                };
                // With a fold whose score is undefined, the folds count equally in this ensemble.
                let absent = !report.metrics.contains_key(selection_metric.name());
                if absent && !selection_metric.is_always_scored()
                    || selection_metric == RegressionMetricKind::R2 && report.fold_r2_is_undefined()
                {
                    scores.push(None);
                    continue;
                }
                let score = report.metrics.get(selection_metric.name()).ok_or_else(|| {
                    DagMlError::OofValidation(format!(
                        "producer `{producer}` {scope} fold {:?} has no validation score for `{}`",
                        block.fold_id,
                        selection_metric.name()
                    ))
                })?;
                scores.push(Some(*score));
            }
        }
        let weights = (scores.len() == blocks.len()).then(|| {
            scores.into_iter().collect::<Option<Vec<_>>>().map_or_else(
                || vec![1.0; blocks.len()],
                |scores| validation_score_weights(&scores, selection_metric.objective()),
            )
        });
        for (label, weights) in [("avg", None), ("w_avg", weights.as_deref())] {
            if label == "w_avg" && weights.is_none() {
                continue;
            }
            let (mut average, evidence) = if classification {
                reduce_classification_folds(
                    &blocks,
                    probability_blocks,
                    weights,
                    label,
                    partition.clone(),
                    binary_targets,
                )?
            } else {
                (
                    reduce_predictions_across_folds(&blocks, weights, label)?,
                    None,
                )
            };
            if !test {
                average.partition = PredictionPartition::Train;
            }
            if let Some(weights) = weights {
                let total = weights.iter().sum::<f64>();
                let folds = blocks.iter().filter_map(|block| block.fold_id.clone());
                output.fold_weights.push(FoldWeights {
                    producer_node: producer.clone(),
                    producer_port: port.clone(),
                    partition: average.partition.clone(),
                    weights: folds
                        .zip(weights)
                        .map(|(fold, weight)| (fold, weight / total))
                        .collect(),
                });
            }
            output.reports.push(score_sample_block(
                &average,
                &targets,
                &metrics,
                binary_targets,
                evidence.as_ref(),
            )?);
            output
                .oof_averages
                .push(oof_average_block(&average, &targets, evidence));
        }
    }
    Ok(output)
}

/// Each target has its own classes, so each one has its own vote.
fn vote_by_target(
    blocks: &[PredictionBlock],
    width: usize,
    vote: impl Fn(&[PredictionBlock]) -> Result<PredictionBlock>,
) -> Result<(PredictionBlock, Option<ClassificationProbabilityBlock>)> {
    let names = &blocks[0].target_names;
    let aligned = |block: &PredictionBlock| {
        block.target_names == *names && block.values.iter().all(|row| row.len() == width)
    };
    if !blocks.iter().all(aligned) {
        return Err(DagMlError::OofValidation(
            "the folds of a classification have different targets".into(),
        ));
    }
    let column = |target: usize| {
        let of = |block: &PredictionBlock| PredictionBlock {
            values: block.values.iter().map(|row| vec![row[target]]).collect(),
            target_names: vec![names[target].clone()],
            ..block.clone()
        };
        vote(&blocks.iter().map(of).collect::<Vec<_>>())
    };
    let mut voted = column(0)?;
    for target in 1..width {
        for (row, other) in voted.values.iter_mut().zip(column(target)?.values) {
            row.extend(other);
        }
    }
    voted.target_names.clone_from(names);
    Ok((voted, None))
}

/// Use the complete models' class order when they agree, otherwise the sorted union.
fn common_order<'a, T: PartialEq + 'a>(
    folds: impl Iterator<Item = &'a [T]>,
    width: usize,
) -> Option<&'a [T]> {
    let mut complete = folds.filter(|labels| labels.len() == width);
    let first = complete.next()?;
    complete.all(|labels| labels == first).then_some(first)
}

/// A sample that several folds predict gets the best class of its mean distribution, or the most
/// frequent decision when no distribution is supplied. A class that a fold lacks counts as zero.
/// A sample validated once keeps its decision. Weights include the confidence of each row.
fn reduce_classification_folds(
    blocks: &[PredictionBlock],
    probability_blocks: &[ClassificationProbabilityBlock],
    weights: Option<&[f64]>,
    fold_label: &str,
    partition: PredictionPartition,
    binary_targets: bool,
) -> Result<(PredictionBlock, Option<ClassificationProbabilityBlock>)> {
    let first = &blocks[0];
    let probabilities = fold_probabilities(blocks, probability_blocks)?;
    if binary_targets {
        if !probabilities.is_empty()
            || first.target_names.len() < 2
            || blocks.iter().any(|block| {
                block.target_names != first.target_names
                    || block.values.iter().flatten().any(|&v| v != 0.0 && v != 1.0)
            })
        {
            return Err(DagMlError::OofValidation(
                "binary indicator voting requires aligned hard decisions".into(),
            ));
        }
        // A weighted mean of 0/1 indicators is the share of votes for
        // label 1. A tie goes to the first label on the fixed [0, 1] axis.
        let mut vote = reduce_predictions_across_folds(blocks, weights, fold_label)?;
        for value in vote.values.iter_mut().flatten() {
            *value = if *value > 0.5 { 1.0 } else { 0.0 };
        }
        return Ok((vote, None));
    }
    let width = first.target_names.len();
    if width > 1 && probabilities.is_empty() {
        return vote_by_target(blocks, width, |column| {
            let label = fold_label;
            let (vote, _) =
                reduce_classification_folds(column, &[], weights, label, partition.clone(), false)?;
            Ok(vote)
        });
    }
    let validation = partition == PredictionPartition::Validation;
    let projected = validation
        && probabilities
            .first()
            .is_some_and(|p| !p.point_is_class_label);
    if blocks
        .iter()
        .any(|block| block.values.iter().any(|row| row.len() != 1))
    {
        return Err(DagMlError::OofValidation(
            "classification ensemble requires one target".into(),
        ));
    }
    let mut classes = if probabilities.is_empty() {
        blocks
            .iter()
            .flat_map(|block| block.values.iter().map(|row| row[0]))
            .collect::<Vec<_>>()
    } else {
        probabilities
            .iter()
            .flat_map(|p| p.class_labels.iter().copied())
            .collect::<Vec<_>>()
    };
    classes.sort_by(f64::total_cmp);
    classes.dedup();
    if classes.is_empty() || classes.iter().any(|value| !value.is_finite()) {
        return Err(DagMlError::OofValidation(
            "classification ensemble has invalid class labels".into(),
        ));
    }
    let index = |class: &f64| {
        classes
            .binary_search_by(|value| value.partial_cmp(class).expect("finite classes"))
            .expect("validated class is in the union")
    };
    let mut ids = Vec::new();
    let mut votes = BTreeMap::new();
    for (fold_index, block) in blocks.iter().enumerate() {
        for (position, sample_id) in block.sample_ids.iter().enumerate() {
            votes
                .entry(sample_id)
                .or_insert_with(|| {
                    ids.push(sample_id.clone());
                    Vec::new()
                })
                .push((fold_index, position));
        }
    }
    let probability_rows = probabilities
        .iter()
        .map(|p| {
            (
                p.sample_ids
                    .iter()
                    .zip(&p.values)
                    .collect::<BTreeMap<_, _>>(),
                p.class_labels.iter().map(index).collect::<Vec<_>>(),
            )
        })
        .collect::<Vec<_>>();
    let mut average = if projected {
        reduce_predictions_across_folds(blocks, weights, fold_label)?
    } else {
        PredictionBlock {
            prediction_id: None,
            producer_node: first.producer_node.clone(),
            producer_port: first.producer_port.clone(),
            partition: if partition == PredictionPartition::TrainPool {
                PredictionPartition::Train
            } else {
                partition.clone()
            },
            fold_id: Some(FoldId::new(fold_label)?),
            sample_ids: ids,
            values: Vec::with_capacity(votes.len()),
            target_names: first.target_names.clone(),
        }
    };
    let mut distributions = Vec::new();
    for sample_id in &average.sample_ids {
        let observations = &votes[sample_id];
        if partition == PredictionPartition::Test && observations.len() != blocks.len() {
            return Err(DagMlError::OofValidation(
                "classification test folds have inconsistent sample identities".into(),
            ));
        }
        let hard = probability_rows.is_empty() || (validation && observations.len() == 1);
        let mut scores = vec![0.0; classes.len()];
        let mut decisions = vec![0.0; classes.len()];
        let mut total = 0.0;
        for &(fold_index, position) in observations {
            let base_weight = weights.map_or(1.0, |weights| weights[fold_index]);
            if !base_weight.is_finite() || base_weight < 0.0 {
                return Err(DagMlError::OofValidation(
                    "classification fold weight must be finite and non-negative".into(),
                ));
            }
            if hard && !projected {
                decisions[index(&blocks[fold_index].values[position][0])] += base_weight;
            }
            if let Some((rows, columns)) = probability_rows.get(fold_index) {
                let row = rows[sample_id];
                let confidence = if weights.is_some() {
                    row.iter().copied().fold(0.0, f64::max)
                } else {
                    1.0
                };
                let weight = base_weight * confidence;
                for (&column, value) in columns.iter().zip(row) {
                    scores[column] += weight * value;
                }
                total += weight;
            } else {
                total += base_weight;
            }
        }
        if total <= 0.0 || !total.is_finite() {
            return Err(DagMlError::OofValidation(
                "classification ensemble has zero total fold weight".into(),
            ));
        }
        if !probability_rows.is_empty() {
            for value in &mut scores {
                *value /= total;
            }
        }
        if !projected {
            let winner =
                crate::runtime::class_id_of_distribution(if hard { &decisions } else { &scores });
            average.values.push(vec![classes[winner]]);
        }
        if !probability_rows.is_empty() {
            distributions.push(scores);
        }
    }
    let evidence = if probabilities.is_empty() {
        None
    } else {
        // Keep the vote and its tie break. Report binary probabilities in the
        // models' order so the negative class stays the same after pooling.
        let axes = probabilities.iter().map(|p| p.class_labels.as_slice());
        if classes.len() == 2 && common_order(axes, 2).is_some_and(|axis| axis != classes) {
            classes.swap(0, 1);
            for row in &mut distributions {
                row.swap(0, 1);
            }
        }
        let evidence = ClassificationProbabilityBlock {
            producer_node: average.producer_node.clone(),
            producer_port: average.producer_port.clone(),
            partition: average.partition.clone(),
            fold_id: average.fold_id.clone(),
            sample_ids: average.sample_ids.clone(),
            class_labels: classes,
            values: distributions,
            point_is_class_label: !projected,
        };
        evidence.validate()?;
        Some(evidence)
    };
    Ok((average, evidence))
}

pub(crate) fn validation_score_weights(scores: &[f64], objective: MetricObjective) -> Vec<f64> {
    let min = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if (max - min).abs() <= 1e-8 + 1e-5 * max.abs() {
        return vec![1.0; scores.len()];
    }
    match objective {
        MetricObjective::Maximize => {
            if min < 0.0 {
                scores.iter().map(|score| (score - min).max(1e-8)).collect()
            } else {
                scores.iter().map(|score| score.max(1e-8)).collect()
            }
        }
        MetricObjective::Minimize => scores
            .iter()
            .map(|score| {
                let positive = if min <= 0.0 {
                    score - min + 1e-8
                } else {
                    *score
                };
                1.0 / positive
            })
            .collect(),
    }
}

/// Build the per-sample OOF average surface (block + `y_true`) from the SAME `average`
/// [`PredictionBlock`] and combined `targets` the scalar report was computed from. The block is the
/// sample-level lift of `average` (its sample ids become `Sample` unit ids, values unchanged), keyed
/// identically (producer / `Validation` / `avg`). The `y_true` is `targets` realigned to the block's
/// sample order so a host pairs y_pred ↔ y_true per sample without re-sorting; every `average` sample
/// has a y_true row because [`combine_partition_targets`] pools every per-fold target record and
/// the OOF coverage gate guarantees each averaged sample was validated.
fn oof_average_block(
    average: &PredictionBlock,
    targets: &RegressionTargetBlock,
    classification_probabilities: Option<ClassificationProbabilityBlock>,
) -> OofAverageBlock {
    let unit_ids: Vec<PredictionUnitId> = average
        .sample_ids
        .iter()
        .cloned()
        .map(PredictionUnitId::Sample)
        .collect();
    let predictions = AggregatedPredictionBlock {
        prediction_id: None,
        producer_node: average.producer_node.clone(),
        producer_port: average.producer_port.clone(),
        partition: average.partition.clone(),
        fold_id: average.fold_id.clone(),
        level: PredictionLevel::Sample,
        unit_ids: unit_ids.clone(),
        values: average.values.clone(),
        target_names: average.target_names.clone(),
    };
    let target_by_unit: BTreeMap<&PredictionUnitId, &Vec<f64>> =
        targets.unit_ids.iter().zip(&targets.values).collect();
    let mask_by_unit = targets.validity_masks.as_ref().map(|masks| {
        targets
            .unit_ids
            .iter()
            .zip(masks)
            .collect::<BTreeMap<_, _>>()
    });
    let y_true = RegressionTargetBlock {
        validity_masks: mask_by_unit
            .map(|masks| unit_ids.iter().map(|unit| masks[unit].clone()).collect()),
        level: PredictionLevel::Sample,
        unit_ids: unit_ids.clone(),
        values: unit_ids
            .iter()
            .map(|unit_id| target_by_unit[unit_id].clone())
            .collect(),
        target_names: targets.target_names.clone(),
    };
    OofAverageBlock {
        predictions,
        y_true,
        classification_probabilities,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::{FoldId, GroupId, NodeId, SampleId, TargetId};
    use crate::oof::PredictionPartition;

    fn sid(value: &str) -> SampleId {
        SampleId::new(value).unwrap()
    }

    fn metric_bits(
        kind: RegressionMetricKind,
        predictions: &[[f64; 2]],
        targets: &[[f64; 2]],
    ) -> Vec<u64> {
        let predictions = predictions.iter().map(|row| &row[..]).collect::<Vec<_>>();
        let targets = targets.iter().map(|row| &row[..]).collect::<Vec<_>>();
        compute_metric_per_target(kind, 2, &predictions, &targets, &[])
            .into_iter()
            .map(f64::to_bits)
            .collect()
    }

    #[test]
    fn fold_weights_are_positive_for_zero_and_negative_scores() {
        use MetricObjective::{Maximize, Minimize};
        // Each expected weight is written by hand from the published formula.
        let cases: [(MetricObjective, &[f64], &[f64]); 9] = [
            // Equal scores weigh the same, also at zero and below.
            (Maximize, &[0.0, 0.0], &[1.0, 1.0]),
            (Maximize, &[-0.5, -0.5, -0.5], &[1.0, 1.0, 1.0]),
            (Minimize, &[0.0, 0.0], &[1.0, 1.0]),
            // Maximized: the excess over the lowest score, at least 1e-8.
            (Maximize, &[-0.25, -0.5], &[0.25, 1e-8]),
            (Maximize, &[-0.5, 0.0, 0.25], &[1e-8, 0.5, 0.75]),
            (Maximize, &[0.0, 0.5], &[1e-8, 0.5]),
            // Minimized: the inverse of the score, shifted above zero when needed.
            (Minimize, &[1.0, 2.0, 4.0], &[1.0, 0.5, 0.25]),
            (Minimize, &[0.0, 1.0], &[1e8, 1.0 / 1.000_000_01]),
            (Minimize, &[-1.0, 1.0], &[1e8, 1.0 / 2.000_000_01]),
        ];
        for (objective, scores, expected) in cases {
            let weights = validation_score_weights(scores, objective);
            assert_eq!(weights.len(), expected.len());
            for (weight, expected) in weights.iter().zip(expected) {
                assert!(
                    (weight - expected).abs() <= 1e-12 * expected,
                    "{objective:?} {scores:?}: {weights:?}"
                );
            }
        }
    }

    #[test]
    fn constant_targets_score_r2_by_exact_match_only() {
        let targets = [[0.1, 7.0], [0.1, 7.0], [0.1, 7.0]];
        assert_eq!(
            metric_bits(RegressionMetricKind::R2, &targets, &targets),
            vec![1.0f64.to_bits(), 1.0f64.to_bits()]
        );
        let near = [[0.1, 7.0], [0.1 + 1e-12, 7.0], [0.1, 7.5]];
        assert_eq!(
            metric_bits(RegressionMetricKind::R2, &near, &targets),
            vec![0.0f64.to_bits(), 0.0f64.to_bits()]
        );
    }

    #[test]
    fn non_constant_metric_values_are_bit_identical() {
        let targets = [[0.1, 3.0], [0.4, 1.0], [0.25, 2.0], [0.7, 1.0]];
        let predictions = [[0.12, 2.5], [0.35, 1.25], [0.3, 2.25], [0.66, 1.75]];
        // Bit patterns recorded on main before the constant-target R² fix.
        for (kind, expected) in [
            (
                RegressionMetricKind::Mse,
                [4565713273431189877, 4597612269591855104],
            ),
            (
                RegressionMetricKind::Rmse,
                [4586189591889769874, 4602392803095301850],
            ),
            (
                RegressionMetricKind::Mae,
                [4585925428558828665, 4601552919265804288],
            ),
            (
                RegressionMetricKind::R2,
                [4606862162826515506, 4604111782690446616],
            ),
            (
                RegressionMetricKind::Accuracy,
                [4607182418800017408, 4604930618986332160],
            ),
            (
                RegressionMetricKind::BalancedAccuracy,
                [4607182418800017408, 4605681218924227243],
            ),
            (
                RegressionMetricKind::F1,
                [4607182418800017408, 4604930618986332160],
            ),
        ] {
            assert_eq!(
                metric_bits(kind, &predictions, &targets),
                expected,
                "{kind:?}"
            );
        }
    }

    fn sample_unit(value: &str) -> PredictionUnitId {
        PredictionUnitId::Sample(sid(value))
    }

    fn target_unit(value: &str) -> PredictionUnitId {
        PredictionUnitId::Target(TargetId::new(value).unwrap())
    }

    fn group_unit(value: &str) -> PredictionUnitId {
        PredictionUnitId::Group(GroupId::new(value).unwrap())
    }

    // Exercise the emission filter on reports produced by the existing deterministic
    // scorers below. Full report equality checks identities, order and exact values.
    fn assert_training_emission_family(reports: &[RegressionMetricReport], kind: PredictionKind) {
        let first = reports.first().expect("fixture emits reports");
        let port = first.producer_port.as_deref().unwrap_or("prediction");
        let graph: crate::graph::GraphSpec = serde_json::from_value(serde_json::json!({
            "id": "graph:metric-family", "nodes": [{
                "id": first.producer_node, "kind": "model", "params": {},
                "ports": {"outputs": [{"name": port, "kind": "prediction",
                    "representation": null, "cardinality": "one", "description": ""}]}
            }], "edges": [], "metadata": {}
        }))
        .unwrap();
        let output = crate::training::ResolvedTrainingOutput {
            output_id: "output:metric-family".into(),
            node_id: first.producer_node.clone(),
            port_name: port.into(),
            prediction_level: first.level,
            unit_level: None,
            prediction_kind: kind,
            target_names: first.target_names.clone(),
            target_units: vec![None; first.target_width],
            class_labels: vec![Vec::new(); first.target_width],
            output_order: crate::training::OutputOrder::TargetOrder,
            target_space: "raw".into(),
        };
        assert!(reports.iter().all(|report| report.target_domain.is_none()));
        for report in reports {
            assert_eq!(
                report
                    .metrics
                    .keys()
                    .filter(|name| !name.contains(':'))
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                [
                    "accuracy",
                    "balanced_accuracy",
                    "f1",
                    "mae",
                    "mse",
                    "r2",
                    "rmse"
                ],
                "explicit primitive APIs still accept all seven requested metrics"
            );
        }
        let allowed: &[&str] = match kind {
            PredictionKind::RegressionPoint => &["mae", "mse", "r2", "rmse"],
            PredictionKind::ClassLabel => &["accuracy", "balanced_accuracy", "f1"],
            _ => unreachable!("these fixtures score points or labels"),
        };
        let mut expected = reports.to_vec();
        for report in &mut expected {
            report
                .metrics
                .retain(|name, _| allowed.contains(&name.split(':').next().unwrap()));
            assert_eq!(
                report
                    .metrics
                    .keys()
                    .filter(|name| !name.contains(':'))
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                allowed
            );
        }
        let mut actual = reports.to_vec();
        crate::runtime::retain_training_metric_families(&graph, &[output], &mut actual);
        assert_eq!(actual, expected);
        for (actual, expected) in actual.iter().zip(&expected) {
            for (name, value) in &actual.metrics {
                assert_eq!(value.to_bits(), expected.metrics[name].to_bits());
            }
        }
    }

    fn assert_close(left: f64, right: f64) {
        assert!((left - right).abs() < 1e-12, "expected {right}, got {left}");
    }

    #[test]
    fn weighted_f1_matches_sklearn_multiclass_oracle() {
        let predictions = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0].map(|value| [value]);
        let targets = [0.0, 0.0, 0.0, 1.0, 1.0, 2.0].map(|value| [value]);
        let prediction_rows = predictions
            .iter()
            .map(|row| row.as_slice())
            .collect::<Vec<_>>();
        let target_rows = targets.iter().map(|row| row.as_slice()).collect::<Vec<_>>();
        let scores = compute_metric_per_target(
            RegressionMetricKind::F1,
            1,
            &prediction_rows,
            &target_rows,
            &[],
        );
        assert_close(scores[0], 61.0 / 90.0);
        assert_eq!(
            RegressionMetricKind::F1.objective(),
            MetricObjective::Maximize
        );
        assert!(builtin_metric_reference(RegressionMetricKind::F1).is_ok());
    }

    #[test]
    fn multiclass_probability_scores_use_argmax_without_changing_stacking_feature() {
        let producer = NodeId::new("meta:first").unwrap();
        let sample_ids = vec![sid("s:0"), sid("s:1"), sid("s:2")];
        let projected = PredictionBlock {
            prediction_id: None,
            producer_node: producer.clone(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            sample_ids: sample_ids.clone(),
            values: vec![vec![0.1], vec![0.2], vec![0.7]],
            target_names: vec!["class".to_string()],
        };
        let probabilities = ClassificationProbabilityBlock {
            point_is_class_label: false,
            producer_node: producer,
            producer_port: None,
            partition: projected.partition.clone(),
            fold_id: projected.fold_id.clone(),
            sample_ids: sample_ids.clone(),
            class_labels: vec![0.0, 1.0, 2.0],
            values: vec![
                vec![0.1, 0.8, 0.1],
                vec![0.2, 0.1, 0.7],
                vec![0.7, 0.2, 0.1],
            ],
        };
        let targets = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: sample_ids
                .iter()
                .cloned()
                .map(PredictionUnitId::Sample)
                .collect(),
            values: vec![vec![1.0], vec![2.0], vec![0.0]],
            target_names: vec!["class".to_string()],
        };
        let metrics = [
            RegressionMetricKind::Accuracy,
            RegressionMetricKind::BalancedAccuracy,
        ];
        let old = score_regression_prediction_block(&projected, &targets, &metrics).unwrap();
        assert!(old.metrics["accuracy"] < 1.0);
        let scored = score_prediction_with_class_probabilities(
            &projected,
            &probabilities,
            &targets,
            &metrics,
        )
        .unwrap();
        assert_close(scored.metrics["accuracy"], 1.0);
        assert_close(scored.metrics["balanced_accuracy"], 1.0);
        assert_eq!(projected.values, vec![vec![0.1], vec![0.2], vec![0.7]]);
        let all_metrics = score_prediction_with_class_probabilities(
            &projected,
            &probabilities,
            &targets,
            crate::runtime::SCORE_METRICS,
        )
        .unwrap();
        assert_training_emission_family(&[all_metrics], PredictionKind::ClassLabel);
    }

    #[test]
    fn multiclass_oof_average_scores_attested_class_distributions() {
        let producer = NodeId::new("meta:first").unwrap();
        let blocks = [
            ("fold:0", "s:0", 0.1, [0.1, 0.8, 0.1], 1.0),
            ("fold:1", "s:1", 0.2, [0.2, 0.1, 0.7], 2.0),
        ]
        .into_iter()
        .map(|(fold, sample, scalar, row, label)| {
            let fold_id = Some(FoldId::new(fold).unwrap());
            let prediction = PredictionBlock {
                prediction_id: None,
                producer_node: producer.clone(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: fold_id.clone(),
                sample_ids: vec![sid(sample)],
                values: vec![vec![scalar]],
                target_names: vec!["class".to_string()],
            };
            let probabilities = ClassificationProbabilityBlock {
                point_is_class_label: false,
                producer_node: producer.clone(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: fold_id.clone(),
                sample_ids: vec![sid(sample)],
                class_labels: vec![0.0, 1.0, 2.0],
                values: vec![row.to_vec()],
            };
            let record = RegressionTargetRecord {
                producer_node: producer.clone(),
                producer_port: None,
                variant_id: None,
                partition: PredictionPartition::Validation,
                fold_id,
                block: RegressionTargetBlock {
                    validity_masks: None,
                    level: PredictionLevel::Sample,
                    unit_ids: vec![sample_unit(sample)],
                    values: vec![vec![label]],
                    target_names: vec!["class".to_string()],
                },
            };
            (prediction, probabilities, record)
        })
        .collect::<Vec<_>>();
        let result = cross_fold_validation_reports_with_probabilities(
            &blocks.iter().map(|row| row.0.clone()).collect::<Vec<_>>(),
            &blocks.iter().map(|row| row.1.clone()).collect::<Vec<_>>(),
            &blocks.iter().map(|row| row.2.clone()).collect::<Vec<_>>(),
            &[
                RegressionMetricKind::Accuracy,
                RegressionMetricKind::BalancedAccuracy,
            ],
            FoldPartitionMode::Partition,
        )
        .unwrap();
        assert_eq!(result.reports.len(), 1);
        assert_close(result.reports[0].metrics["accuracy"], 1.0);
        assert_close(result.reports[0].metrics["balanced_accuracy"], 1.0);
        assert_eq!(
            result.oof_averages[0].predictions.values,
            vec![vec![0.1], vec![0.2]]
        );
        let all_metrics = cross_fold_validation_reports_with_probabilities(
            &blocks.iter().map(|row| row.0.clone()).collect::<Vec<_>>(),
            &blocks.iter().map(|row| row.1.clone()).collect::<Vec<_>>(),
            &blocks.iter().map(|row| row.2.clone()).collect::<Vec<_>>(),
            crate::runtime::SCORE_METRICS,
            FoldPartitionMode::Partition,
        )
        .unwrap();
        assert_training_emission_family(&all_metrics.reports, PredictionKind::ClassLabel);
    }

    /// Each fold ranks its own rows perfectly, and the second one gives higher probabilities:
    /// the rows of all the folds together have another AUC than the mean of the folds.
    #[test]
    fn the_auc_of_the_folds_ranks_their_rows_together() {
        let node = NodeId::new("model:a").unwrap();
        let folds = [("fold:0", [0.1, 0.2]), ("fold:1", [0.6, 0.7])];
        let folds = folds.map(|(fold, of_seven)| {
            let fold_id = Some(FoldId::new(fold).unwrap());
            let ids = [3, 7].map(|class| format!("{fold}.{class}"));
            let sample_ids = ids.iter().map(|id| sid(id)).collect::<Vec<_>>();
            let predictions = PredictionBlock {
                prediction_id: None,
                producer_node: node.clone(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: fold_id.clone(),
                sample_ids: sample_ids.clone(),
                values: vec![vec![3.0]; 2],
                target_names: vec!["class".into()],
            };
            // No row has the class 10.
            let row = |seven: f64| vec![0.9 - seven, seven, 0.1];
            let probabilities = ClassificationProbabilityBlock {
                point_is_class_label: false,
                producer_node: node.clone(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: fold_id.clone(),
                sample_ids,
                class_labels: vec![3.0, 7.0, 10.0],
                values: of_seven.map(row).to_vec(),
            };
            let targets = RegressionTargetRecord {
                producer_node: node.clone(),
                producer_port: None,
                variant_id: None,
                partition: PredictionPartition::Validation,
                fold_id,
                block: RegressionTargetBlock {
                    validity_masks: None,
                    level: PredictionLevel::Sample,
                    unit_ids: ids.iter().map(|id| sample_unit(id)).collect(),
                    values: vec![vec![3.0], vec![7.0]],
                    target_names: vec!["class".into()],
                },
            };
            (predictions, probabilities, targets)
        });
        let auc = |folds: &[(
            PredictionBlock,
            ClassificationProbabilityBlock,
            RegressionTargetRecord,
        )]| {
            let found = cross_fold_validation_reports_with_probabilities(
                &folds.iter().map(|fold| fold.0.clone()).collect::<Vec<_>>(),
                &folds.iter().map(|fold| fold.1.clone()).collect::<Vec<_>>(),
                &folds.iter().map(|fold| fold.2.clone()).collect::<Vec<_>>(),
                &[RegressionMetricKind::Accuracy, RegressionMetricKind::RocAuc],
                FoldPartitionMode::Partition,
            );
            found.unwrap().reports[0].metrics["roc_auc"]
        };
        for fold in &folds {
            let (_, probabilities, targets) = fold;
            let rows = probabilities.values.iter().map(Vec::as_slice);
            let rows = rows.zip(targets.block.values.iter().map(|value| value[0]));
            let rows = rows.collect::<Vec<_>>();
            let alone = probability_score("roc_auc", &probabilities.class_labels, &rows);
            assert_eq!(alone, Some(1.0));
        }
        // For each of the two classes, 3 of the 4 pairs of rows are in the right order.
        assert_close(auc(&folds), 0.75);
    }

    /// Two targets of a validation fold. `truth` gives the values of the second one.
    fn fold_report(
        rows: usize,
        masks: Option<Vec<Vec<bool>>>,
        truth: fn(usize) -> f64,
    ) -> (RegressionMetricReport, RegressionTargetBlock) {
        let units = (0..rows).map(|row| format!("s:{row}")).collect::<Vec<_>>();
        let names = vec!["a".to_string(), "b".to_string()];
        let block = PredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:fold").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            sample_ids: units.iter().map(|id| sid(id)).collect(),
            values: (0..rows).map(|row| vec![row as f64, 1.0]).collect(),
            target_names: names.clone(),
        };
        let targets = RegressionTargetBlock {
            validity_masks: masks,
            level: PredictionLevel::Sample,
            unit_ids: units.iter().map(|id| sample_unit(id)).collect(),
            values: (0..rows).map(|row| vec![row as f64, truth(row)]).collect(),
            target_names: names,
        };
        let report =
            score_regression_prediction_block(&block, &targets, crate::runtime::SCORE_METRICS)
                .unwrap();
        (report, targets)
    }

    #[test]
    fn the_r2_of_a_validation_fold_needs_two_true_values_of_each_target() {
        let varying: fn(usize) -> f64 = |row| row as f64;
        let constant: fn(usize) -> f64 = |_| 0.1;
        let remaining = |rows, masks, truth: fn(usize) -> f64| {
            let (mut report, targets) = fold_report(rows, masks, truth);
            report.withhold_undefined_fold_r2(&targets);
            report.validate().unwrap();
            let names = report
                .metrics
                .keys()
                .filter(|name| name.starts_with("r2"))
                .cloned()
                .collect::<Vec<_>>();
            let error = report.refuse_undefined_fold_r2("r2");
            report.refuse_undefined_fold_r2("rmse").unwrap();
            assert!(report.metrics.contains_key("rmse:b"));
            (names, error.map_err(|error| error.to_string()))
        };
        let (names, error) = remaining(1, None, varying);
        assert!(names.is_empty());
        assert!(error.unwrap_err().contains(
            "validation fold `fold:0`, which has 1 row: R2 needs at least two; use `rmse`"
        ));
        assert_eq!(
            remaining(2, None, varying),
            (vec!["r2".into(), "r2:a".into(), "r2:b".into()], Ok(()))
        );
        // One target with a constant truth leaves the mean of the targets undefined. The rounded
        // mean of three values 0.1 is not 0.1.
        for (rows, masks, truth) in [
            (2, Some(vec![vec![true, true], vec![true, false]]), varying),
            (3, None, constant),
        ] {
            let (names, error) = remaining(rows, masks, truth);
            assert_eq!(names, ["r2:a"]);
            let message = format!("has {rows} rows but a single true value of a target");
            assert!(error.unwrap_err().contains(&message));
        }
    }

    #[test]
    fn a_stored_r2_of_one_row_is_refused_and_other_partitions_keep_theirs() {
        // Earlier versions stored 1.0 or 0.0 for one row.
        let (mut report, targets) = fold_report(1, None, |_| 0.0);
        assert!(report.metrics.contains_key("r2"));
        assert!(report.refuse_undefined_fold_r2("r2_score").is_err());
        report.partition = PredictionPartition::Test;
        let expected = report.clone();
        report.withhold_undefined_fold_r2(&targets);
        assert_eq!(report, expected);
        report.refuse_undefined_fold_r2("r2").unwrap();
    }

    #[test]
    fn folds_without_a_defined_r2_count_equally_in_a_test_ensemble() {
        let producer = NodeId::new("model:test-ensemble").unwrap();
        let target = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: vec![sample_unit("test:0"), sample_unit("test:1")],
            values: vec![vec![1.0], vec![3.0]],
            target_names: vec!["y".to_string()],
        };
        let blocks = [("fold:0", [0.0, 2.0]), ("fold:1", [2.0, 4.0])].map(|(fold, values)| {
            PredictionBlock {
                prediction_id: None,
                producer_node: producer.clone(),
                producer_port: None,
                partition: PredictionPartition::Test,
                fold_id: Some(FoldId::new(fold).unwrap()),
                sample_ids: vec![sid("test:0"), sid("test:1")],
                values: values.into_iter().map(|value| vec![value]).collect(),
                target_names: vec!["y".to_string()],
            }
        });
        let records = blocks
            .iter()
            .map(|block| RegressionTargetRecord {
                producer_node: producer.clone(),
                producer_port: None,
                variant_id: None,
                partition: PredictionPartition::Test,
                fold_id: block.fold_id.clone(),
                block: target.clone(),
            })
            .collect::<Vec<_>>();
        let weighted = |rows| {
            let reports = blocks
                .iter()
                .zip([0.0, 1.0])
                .map(|(block, score)| {
                    let metrics = [RegressionMetricKind::R2];
                    let mut report =
                        score_regression_prediction_block(block, &target, &metrics).unwrap();
                    report.partition = PredictionPartition::Validation;
                    report.row_count = rows;
                    report.metrics.insert("r2".to_string(), score);
                    report
                })
                .collect::<Vec<_>>();
            let metrics = [RegressionMetricKind::Rmse];
            cross_fold_test_reports(
                &blocks,
                &[],
                &records,
                &reports,
                RegressionMetricKind::R2,
                &metrics,
            )
            .unwrap()
            .oof_averages
            .remove(1)
            .predictions
            .values
        };
        assert_eq!(weighted(1), vec![vec![1.0], vec![3.0]]);
        // The second fold has almost the whole weight when both scores are defined.
        assert!((weighted(2)[0][0] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn held_out_test_ensembles_use_matching_fold_validation_scores() {
        let producer = NodeId::new("model:test-ensemble").unwrap();
        let target = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: vec![sample_unit("test:0"), sample_unit("test:1")],
            values: vec![vec![1.0], vec![3.0]],
            target_names: vec!["y".to_string()],
        };
        let blocks: Vec<_> = [("fold:0", [0.0, 2.0]), ("fold:1", [2.0, 4.0])]
            .into_iter()
            .map(|(fold, values)| PredictionBlock {
                prediction_id: None,
                producer_node: producer.clone(),
                producer_port: Some("prediction".to_string()),
                partition: PredictionPartition::Test,
                fold_id: Some(FoldId::new(fold).unwrap()),
                sample_ids: vec![sid("test:0"), sid("test:1")],
                values: values.into_iter().map(|value| vec![value]).collect(),
                target_names: vec!["y".to_string()],
            })
            .collect();
        let target_records: Vec<_> = blocks
            .iter()
            .map(|block| RegressionTargetRecord {
                producer_node: producer.clone(),
                producer_port: block.producer_port.clone(),
                variant_id: None,
                partition: PredictionPartition::Test,
                fold_id: block.fold_id.clone(),
                block: target.clone(),
            })
            .collect();
        let mut validation_reports = Vec::new();
        for (block, score) in blocks.iter().zip([1.0, 3.0]) {
            let mut report =
                score_regression_prediction_block(block, &target, &[RegressionMetricKind::Rmse])
                    .unwrap();
            report.partition = PredictionPartition::Validation;
            report.metrics.insert("rmse".to_string(), score);
            validation_reports.push(report);
        }
        let result = cross_fold_test_reports(
            &blocks,
            &[],
            &target_records,
            &validation_reports,
            RegressionMetricKind::Rmse,
            &[RegressionMetricKind::Rmse],
        )
        .unwrap();
        assert_eq!(result.reports.len(), 2);
        assert_eq!(result.reports[0].fold_id.as_ref().unwrap().as_str(), "avg");
        assert_close(result.reports[0].metrics["rmse"], 0.0);
        assert_eq!(
            result.reports[1].fold_id.as_ref().unwrap().as_str(),
            "w_avg"
        );
        assert_close(result.reports[1].metrics["rmse"], 0.5);
        assert_eq!(
            result.oof_averages[1].predictions.values,
            vec![vec![0.5], vec![2.5]]
        );
        // The inverse errors 1 and 1/3, which sum to 1.
        let [weights] = result.fold_weights.as_slice() else {
            panic!("only `w_avg` has weights")
        };
        assert_eq!(weights.partition, PredictionPartition::Test);
        assert_close(weights.weights[&FoldId::new("fold:0").unwrap()], 0.75);
        assert_close(weights.weights[&FoldId::new("fold:1").unwrap()], 0.25);
        let sparse_validation = cross_fold_test_reports(
            &blocks,
            &[],
            &target_records,
            &validation_reports[..1],
            RegressionMetricKind::Rmse,
            &[RegressionMetricKind::Rmse],
        )
        .unwrap();
        assert_eq!(sparse_validation.reports.len(), 1);
        assert_eq!(
            sparse_validation.reports[0]
                .fold_id
                .as_ref()
                .unwrap()
                .as_str(),
            "avg"
        );
        assert_close(sparse_validation.reports[0].metrics["rmse"], 0.0);
        let all_metrics = cross_fold_test_reports(
            &blocks,
            &[],
            &target_records,
            &validation_reports,
            RegressionMetricKind::Rmse,
            crate::runtime::SCORE_METRICS,
        )
        .unwrap();
        assert_training_emission_family(&all_metrics.reports, PredictionKind::RegressionPoint);
        let mut incomplete = blocks.clone();
        incomplete[1].sample_ids.pop();
        incomplete[1].values.pop();
        assert!(cross_fold_test_reports(
            &incomplete,
            &[],
            &target_records,
            &validation_reports,
            RegressionMetricKind::Rmse,
            &[RegressionMetricKind::Rmse]
        )
        .is_err());
        assert!(cross_fold_test_reports(
            &blocks,
            &[],
            &target_records,
            &validation_reports,
            RegressionMetricKind::BalancedAccuracy,
            &[RegressionMetricKind::BalancedAccuracy],
        )
        .is_err());
    }

    #[test]
    fn train_fold_ensembles_join_overlapping_training_ids_without_selection_leakage() {
        let producer = NodeId::new("model:train-ensemble").unwrap();
        let blocks: Vec<_> = [
            ("fold:0", vec!["s0", "s1"], vec![0.0, 2.0]),
            ("fold:1", vec!["s1", "s2"], vec![4.0, 6.0]),
        ]
        .into_iter()
        .map(|(fold, ids, values)| PredictionBlock {
            prediction_id: None,
            producer_node: producer.clone(),
            producer_port: Some("prediction".to_string()),
            partition: PredictionPartition::TrainPool,
            fold_id: Some(FoldId::new(fold).unwrap()),
            sample_ids: ids.into_iter().map(sid).collect(),
            values: values.into_iter().map(|value| vec![value]).collect(),
            target_names: vec!["y".to_string()],
        })
        .collect();
        let targets = blocks
            .iter()
            .map(|block| RegressionTargetRecord {
                producer_node: producer.clone(),
                producer_port: block.producer_port.clone(),
                variant_id: None,
                partition: PredictionPartition::TrainPool,
                fold_id: block.fold_id.clone(),
                block: RegressionTargetBlock {
                    validity_masks: None,
                    level: PredictionLevel::Sample,
                    unit_ids: block
                        .sample_ids
                        .iter()
                        .cloned()
                        .map(PredictionUnitId::Sample)
                        .collect(),
                    values: block
                        .sample_ids
                        .iter()
                        .map(|id| {
                            vec![match id.as_str() {
                                "s0" => 0.0,
                                "s1" => 3.0,
                                _ => 6.0,
                            }]
                        })
                        .collect(),
                    target_names: vec!["y".to_string()],
                },
            })
            .collect::<Vec<_>>();
        let validation = blocks
            .iter()
            .zip([1.0, 3.0])
            .map(|(block, rmse)| RegressionMetricReport {
                metric_profile: None,
                undefined_metrics: BTreeMap::new(),
                target_domain: None,
                grouping_key: None,
                prediction_id: None,
                producer_node: block.producer_node.clone(),
                producer_port: block.producer_port.clone(),
                variant_id: None,
                variant_label: None,
                partition: PredictionPartition::Validation,
                fold_id: block.fold_id.clone(),
                level: PredictionLevel::Sample,
                row_count: 1,
                target_width: 1,
                target_names: vec!["y".to_string()],
                metrics: BTreeMap::from([("rmse".to_string(), rmse)]),
            })
            .collect::<Vec<_>>();
        let result = cross_fold_train_reports(
            &blocks,
            &[],
            &targets,
            &validation,
            RegressionMetricKind::Rmse,
            &[RegressionMetricKind::Rmse],
        )
        .unwrap();
        assert_eq!(result.reports.len(), 2);
        assert_eq!(
            result.oof_averages[0].predictions.values,
            vec![vec![0.0], vec![3.0], vec![6.0]]
        );
        assert_eq!(
            result.oof_averages[1].predictions.values,
            vec![vec![0.0], vec![2.5], vec![6.0]]
        );
        assert_close(result.reports[0].metrics["rmse"], 0.0);
        assert_close(result.reports[1].metrics["rmse"], (0.25_f64 / 3.0).sqrt());
        let all_metrics = cross_fold_train_reports(
            &blocks,
            &[],
            &targets,
            &validation,
            RegressionMetricKind::Rmse,
            crate::runtime::SCORE_METRICS,
        )
        .unwrap();
        assert_training_emission_family(&all_metrics.reports, PredictionKind::RegressionPoint);
    }

    #[test]
    fn one_model_can_emit_both_a_class_decision_and_a_numeric_estimate() {
        let producer = NodeId::new("model:mixed").unwrap();
        let kinds = BTreeMap::from([
            (
                (producer.clone(), Some("class".to_string())),
                PredictionKind::ClassLabel,
            ),
            (
                (producer.clone(), Some("estimate".to_string())),
                PredictionKind::RegressionPoint,
            ),
        ]);
        let kinds = crate::runtime::TrainingScoreKinds {
            outputs: kinds,
            ..Default::default()
        };
        let scoring = crate::runtime::ScoreMetrics::Typed(&kinds);
        for partition in [
            PredictionPartition::Validation,
            PredictionPartition::TrainPool,
            PredictionPartition::Test,
        ] {
            let mut blocks = Vec::new();
            let mut targets = Vec::new();
            for (_, port) in kinds.outputs.keys() {
                for (fold, value) in [("fold:0", 2.0), ("fold:1", 0.0)] {
                    let fold_id = Some(FoldId::new(fold).unwrap());
                    blocks.push(PredictionBlock {
                        prediction_id: None,
                        producer_node: producer.clone(),
                        producer_port: port.clone(),
                        partition: partition.clone(),
                        fold_id: fold_id.clone(),
                        sample_ids: vec![sid("s0")],
                        values: vec![vec![value]],
                        target_names: vec!["y".into()],
                    });
                    targets.push(RegressionTargetRecord {
                        producer_node: producer.clone(),
                        producer_port: port.clone(),
                        variant_id: None,
                        partition: partition.clone(),
                        fold_id,
                        block: RegressionTargetBlock {
                            validity_masks: None,
                            level: PredictionLevel::Sample,
                            unit_ids: vec![sample_unit("s0")],
                            values: vec![vec![0.0]],
                            target_names: vec!["y".into()],
                        },
                    });
                }
            }
            let result = if partition == PredictionPartition::Validation {
                cross_fold_validation_reports_min_folds(
                    2,
                    &blocks,
                    &[],
                    &targets,
                    scoring,
                    FoldPartitionMode::Resampled,
                    &BTreeSet::from([producer.clone()]),
                )
            } else {
                cross_fold_ensemble_reports(
                    partition,
                    &blocks,
                    &[],
                    &targets,
                    &[],
                    RegressionMetricKind::Accuracy,
                    scoring,
                    &|_| false,
                )
            }
            .unwrap();
            assert_eq!(result.reports.len(), 2);
            assert_eq!(result.reports[0].producer_port.as_deref(), Some("class"));
            assert_eq!(result.reports[0].metrics["accuracy"], 1.0);
            assert!(!result.reports[0].metrics.contains_key("rmse"));
            assert_eq!(result.reports[1].metrics["rmse"], 1.0);
            // Tied hard votes choose the first ordered class, independent of fold order.
            assert_eq!(result.oof_averages[0].predictions.values, vec![vec![0.0]]);
            assert_eq!(result.oof_averages[1].predictions.values, vec![vec![1.0]]);
        }
    }

    #[test]
    fn held_out_classification_aligns_probabilities_and_never_averages_labels() {
        let producer = NodeId::new("model:classifier").unwrap();
        let target = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: vec![sample_unit("test:0")],
            values: vec![vec![0.0]],
            target_names: vec!["y".to_string()],
        };
        let blocks = [("fold:0", 0.0), ("fold:1", 2.0)]
            .into_iter()
            .map(|(fold, label)| PredictionBlock {
                prediction_id: None,
                producer_node: producer.clone(),
                producer_port: Some("prediction".to_string()),
                partition: PredictionPartition::Test,
                fold_id: Some(FoldId::new(fold).unwrap()),
                sample_ids: vec![sid("test:0")],
                values: vec![vec![label]],
                target_names: vec!["y".to_string()],
            })
            .collect::<Vec<_>>();
        let probabilities = [
            (vec![0.0, 2.0], vec![0.8, 0.2]),
            (vec![2.0, 0.0], vec![0.7, 0.3]),
        ]
        .into_iter()
        .zip(&blocks)
        .map(
            |((class_labels, values), block)| ClassificationProbabilityBlock {
                point_is_class_label: false,
                producer_node: producer.clone(),
                producer_port: block.producer_port.clone(),
                partition: PredictionPartition::Test,
                fold_id: block.fold_id.clone(),
                sample_ids: vec![sid("test:0")],
                class_labels,
                values: vec![values],
            },
        )
        .collect::<Vec<_>>();
        let targets = blocks
            .iter()
            .map(|block| RegressionTargetRecord {
                producer_node: producer.clone(),
                producer_port: block.producer_port.clone(),
                variant_id: None,
                partition: PredictionPartition::Test,
                fold_id: block.fold_id.clone(),
                block: target.clone(),
            })
            .collect::<Vec<_>>();
        let mut validation = blocks
            .iter()
            .map(|block| {
                let mut report = score_regression_prediction_block(
                    block,
                    &target,
                    &[RegressionMetricKind::BalancedAccuracy],
                )
                .unwrap();
                report.partition = PredictionPartition::Validation;
                report
            })
            .collect::<Vec<_>>();
        validation[0]
            .metrics
            .insert("balanced_accuracy".to_string(), 0.2);
        validation[1]
            .metrics
            .insert("balanced_accuracy".to_string(), 0.8);
        let result = cross_fold_test_reports(
            &blocks,
            &probabilities,
            &targets,
            &validation,
            RegressionMetricKind::BalancedAccuracy,
            &[RegressionMetricKind::BalancedAccuracy],
        )
        .unwrap();
        assert_eq!(result.oof_averages[0].predictions.values, vec![vec![0.0]]);
        assert_eq!(result.oof_averages[1].predictions.values, vec![vec![2.0]]);
        let hard = cross_fold_test_reports(
            &blocks,
            &[],
            &targets,
            &validation,
            RegressionMetricKind::BalancedAccuracy,
            &[RegressionMetricKind::BalancedAccuracy],
        )
        .unwrap();
        assert_eq!(hard.oof_averages[0].predictions.values, vec![vec![0.0]]);
        assert_eq!(hard.oof_averages[1].predictions.values, vec![vec![2.0]]);
        let all_metrics = cross_fold_test_reports(
            &blocks,
            &probabilities,
            &targets,
            &validation,
            RegressionMetricKind::BalancedAccuracy,
            crate::runtime::SCORE_METRICS,
        )
        .unwrap();
        assert_training_emission_family(&all_metrics.reports, PredictionKind::ClassLabel);
        let mut malformed = probabilities.clone();
        malformed[1].values[0] = vec![0.7, 0.7];
        assert!(cross_fold_test_reports(
            &blocks,
            &malformed,
            &targets,
            &validation,
            RegressionMetricKind::BalancedAccuracy,
            &[RegressionMetricKind::BalancedAccuracy],
        )
        .is_err());
    }

    fn masked_fixture() -> (PredictionBlock, RegressionTargetBlock) {
        let predictions = PredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:masked").unwrap(),
            producer_port: Some("prediction".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            sample_ids: vec![sid("s1"), sid("s2"), sid("s3")],
            values: vec![vec![2.0, 12.0], vec![4.0, 18.0], vec![6.0, 100.0]],
            target_names: vec!["first".to_string(), "second".to_string()],
        };
        // Target order differs from prediction order; a different subset is observed per output.
        let targets = RegressionTargetBlock {
            level: PredictionLevel::Sample,
            unit_ids: vec![sample_unit("s3"), sample_unit("s1"), sample_unit("s2")],
            values: vec![vec![5.0, 999.0], vec![1.0, 10.0], vec![-999.0, 20.0]],
            validity_masks: Some(vec![vec![true, false], vec![true, true], vec![false, true]]),
            target_names: predictions.target_names.clone(),
        };
        (predictions, targets)
    }

    #[test]
    fn masked_scores_observed_cells_per_target_and_macro_without_dropping_rows() {
        let (predictions, targets) = masked_fixture();
        let metrics = [
            RegressionMetricKind::Rmse,
            RegressionMetricKind::Mse,
            RegressionMetricKind::Mae,
            RegressionMetricKind::R2,
        ];
        let report = score_regression_prediction_block(&predictions, &targets, &metrics).unwrap();
        let all_metrics = score_regression_prediction_block(
            &predictions,
            &targets,
            crate::runtime::SCORE_METRICS,
        )
        .unwrap();
        assert_training_emission_family(&[all_metrics], PredictionKind::RegressionPoint);
        assert_eq!(report.row_count, 3);
        assert_eq!(report.target_width, 2);
        assert_close(report.metrics["rmse:first"], 1.0);
        assert_close(report.metrics["rmse:second"], 2.0);
        assert_close(report.metrics["rmse"], 1.5);
        assert_close(report.metrics["mse"], 2.5);
        assert_close(report.metrics["mae"], 1.5);
        assert_close(report.metrics["r2:first"], 0.75);
        assert_close(report.metrics["r2:second"], 0.84);
        assert_close(report.metrics["r2"], 0.795);
        let mut changed = targets.clone();
        changed.values[0][1] = -1e100;
        changed.values[2][0] = 1e100;
        assert_eq!(
            report,
            score_regression_prediction_block(&predictions, &changed, &metrics).unwrap()
        );
        assert_eq!(
            targets.canonicalized().unwrap(),
            changed.canonicalized().unwrap()
        );
        assert_eq!(
            targets.canonicalized().unwrap().values,
            vec![vec![5.0, 0.0], vec![1.0, 10.0], vec![0.0, 20.0]]
        );
    }

    #[test]
    fn masked_target_contract_rejects_shape_nonfinite_and_unobserved_output() {
        let (predictions, targets) = masked_fixture();
        for mask in [vec![], vec![vec![true]; 3], vec![vec![true, true]; 2]] {
            let mut invalid = targets.clone();
            invalid.validity_masks = Some(mask);
            assert!(invalid
                .validate_shape()
                .unwrap_err()
                .to_string()
                .contains("validity_masks shape"));
        }
        let mut invalid = targets.clone();
        invalid.values[0][1] = f64::NAN;
        assert!(invalid
            .validate_shape()
            .unwrap_err()
            .to_string()
            .contains("non-finite"));
        for mask in [vec![vec![false, false]; 3], vec![vec![true, false]; 3]] {
            let mut invalid = targets.clone();
            invalid.validity_masks = Some(mask);
            let error = score_regression_prediction_block(
                &predictions,
                &invalid,
                &[RegressionMetricKind::Rmse],
            )
            .unwrap_err();
            assert!(error.to_string().contains("no observed values"), "{error}");
        }
        // An external test cohort scores the target that it has.
        let mut held_out = predictions.clone();
        held_out.partition = PredictionPartition::Test;
        let mut hidden = targets.clone();
        hidden.validity_masks = Some(vec![vec![true, false]; 3]);
        let metrics = [RegressionMetricKind::Rmse];
        let report = score_regression_prediction_block(&held_out, &hidden, &metrics).unwrap();
        let [(_, whole), (name, own)] = report.metrics.iter().collect::<Vec<_>>()[..] else {
            panic!("{:?}", report.metrics)
        };
        assert!(name.starts_with("rmse:") && whole == own);
        let mut invalid = serde_json::to_value(&targets).unwrap();
        invalid["validity_masks"][0][0] = serde_json::json!(1);
        assert!(serde_json::from_value::<RegressionTargetBlock>(invalid).is_err());
    }

    #[test]
    fn absent_and_all_observed_masks_preserve_original_scores_and_wire_contract() {
        let (predictions, mut targets) = masked_fixture();
        targets.validity_masks = None;
        let legacy = serde_json::to_value(&targets).unwrap();
        assert!(legacy.get("validity_masks").is_none());
        assert_eq!(
            serde_json::from_value::<RegressionTargetBlock>(legacy.clone()).unwrap(),
            targets
        );
        let mut null = legacy;
        null["validity_masks"] = serde_json::Value::Null;
        assert_eq!(
            serde_json::from_value::<RegressionTargetBlock>(null).unwrap(),
            targets
        );
        let expected = score_regression_prediction_block(
            &predictions,
            &targets,
            &[RegressionMetricKind::Rmse],
        )
        .unwrap();
        targets.validity_masks = Some(vec![vec![true, true]; 3]);
        assert_eq!(
            score_regression_prediction_block(
                &predictions,
                &targets,
                &[RegressionMetricKind::Rmse]
            )
            .unwrap(),
            expected
        );
        assert_eq!(
            serde_json::from_value::<RegressionTargetBlock>(
                serde_json::to_value(&targets).unwrap()
            )
            .unwrap(),
            targets
        );
    }

    #[test]
    fn masked_oof_preserves_identity_masks_and_ignores_hidden_conflicts() {
        let (predictions, targets) = masked_fixture();
        let mut second = predictions.clone();
        second.fold_id = Some(FoldId::new("fold:1").unwrap());
        let record =
            |block: &PredictionBlock, targets: RegressionTargetBlock| RegressionTargetRecord {
                producer_node: block.producer_node.clone(),
                producer_port: block.producer_port.clone(),
                variant_id: None,
                partition: block.partition.clone(),
                fold_id: block.fold_id.clone(),
                block: targets,
            };
        let mut changed = targets.clone();
        changed.values[0][1] = -1000.0;
        let records = vec![
            record(&predictions, targets.clone()),
            record(&second, changed),
        ];
        let result = cross_fold_validation_reports(
            &[predictions.clone(), second.clone()],
            &records,
            &[RegressionMetricKind::Rmse],
            FoldPartitionMode::Resampled,
        )
        .unwrap();
        let average = &result.oof_averages[0];
        assert_eq!(
            average.predictions.unit_ids,
            vec![sample_unit("s1"), sample_unit("s2"), sample_unit("s3")]
        );
        assert_eq!(average.y_true.unit_ids, average.predictions.unit_ids);
        assert_eq!(
            average.y_true.validity_masks,
            Some(vec![vec![true, true], vec![false, true], vec![true, false]])
        );
        assert_eq!(
            average.y_true.values,
            vec![vec![1.0, 10.0], vec![0.0, 20.0], vec![5.0, 0.0]]
        );
        assert_eq!(average.predictions.values, predictions.values);
        assert_eq!(result.reports[0].row_count, 3);
        assert_close(result.reports[0].metrics["rmse"], 1.5);
        let mut conflicting = records;
        conflicting[1].block.validity_masks.as_mut().unwrap()[0][1] = true;
        assert!(cross_fold_validation_reports(
            &[predictions, second],
            &conflicting,
            &[RegressionMetricKind::Rmse],
            FoldPartitionMode::Resampled
        )
        .unwrap_err()
        .to_string()
        .contains("conflicting ground truth"));
    }

    #[test]
    fn masked_targets_refuse_group_scoring_and_merge_aggregation() {
        let (predictions, mut targets) = masked_fixture();
        let grouped = AggregatedPredictionBlock {
            prediction_id: None,
            producer_node: predictions.producer_node,
            producer_port: predictions.producer_port,
            partition: predictions.partition,
            fold_id: predictions.fold_id,
            level: PredictionLevel::Group,
            unit_ids: vec![group_unit("s1"), group_unit("s2"), group_unit("s3")],
            values: predictions.values,
            target_names: predictions.target_names,
        };
        targets.level = PredictionLevel::Group;
        targets.unit_ids = vec![group_unit("s3"), group_unit("s1"), group_unit("s2")];
        assert!(score_regression_aggregated_block(
            &grouped,
            &targets,
            &[RegressionMetricKind::Rmse]
        )
        .unwrap_err()
        .to_string()
        .contains("unsupported"));
        assert!(targets
            .require_complete_targets("prediction merge/late fusion")
            .unwrap_err()
            .to_string()
            .contains("prediction merge/late fusion"));
    }

    #[test]
    fn metric_objectives_match_selection_direction() {
        assert_eq!(
            RegressionMetricKind::Rmse.objective(),
            MetricObjective::Minimize
        );
        assert_eq!(
            RegressionMetricKind::Mae.objective(),
            MetricObjective::Minimize
        );
        assert_eq!(
            RegressionMetricKind::Mse.objective(),
            MetricObjective::Minimize
        );
        assert_eq!(
            RegressionMetricKind::R2.objective(),
            MetricObjective::Maximize
        );
    }

    #[test]
    fn reassemble_merge_targets_empty_map_is_unscored_none() {
        // No contributing branch emitted targets: the merge is legitimately unscored.
        let producer = NodeId::new("merge:m").unwrap();
        let mut by_sample: BTreeMap<SampleId, Vec<f64>> = BTreeMap::new();
        let block = reassemble_merge_targets(
            &producer,
            &[sid("s1"), sid("s2")],
            &mut by_sample,
            vec!["y".to_string()],
        )
        .unwrap();
        assert!(
            block.is_none(),
            "empty targets -> unscored None, not an error"
        );
    }

    #[test]
    fn reassemble_merge_targets_complete_coverage_emits_ordered_block() {
        let producer = NodeId::new("merge:m").unwrap();
        let mut by_sample: BTreeMap<SampleId, Vec<f64>> = BTreeMap::new();
        by_sample.insert(sid("s2"), vec![20.0]);
        by_sample.insert(sid("s1"), vec![10.0]);
        let block = reassemble_merge_targets(
            &producer,
            &[sid("s1"), sid("s2")],
            &mut by_sample,
            vec!["y".to_string()],
        )
        .unwrap()
        .expect("complete coverage -> a target block");
        // Emitted in the merge's declared sample order, not map order.
        assert_eq!(
            block.unit_ids,
            vec![sample_unit("s1"), sample_unit("s2")],
            "targets follow the merge sample order"
        );
        assert_eq!(block.values, vec![vec![10.0], vec![20.0]]);
        assert_eq!(block.level, PredictionLevel::Sample);
        block.validate_shape().unwrap();
    }

    #[test]
    fn reassemble_merge_targets_partial_coverage_is_validation_error() {
        // R-P1-9: one branch contributed a target (s1) but the merge universe also
        // covers s2, which has no y_true row. Previously this silently dropped the
        // targets (no score); it must now be a hard validation error.
        let producer = NodeId::new("merge:m").unwrap();
        let mut by_sample: BTreeMap<SampleId, Vec<f64>> = BTreeMap::new();
        by_sample.insert(sid("s1"), vec![10.0]);
        let err = reassemble_merge_targets(
            &producer,
            &[sid("s1"), sid("s2")],
            &mut by_sample,
            vec!["y".to_string()],
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("partial target coverage") && msg.contains("s2"),
            "partial coverage names the missing sample: {msg}"
        );
    }

    #[test]
    fn scores_sample_predictions_and_exports_candidate_metrics() {
        let predictions = PredictionBlock {
            prediction_id: Some("pred:sample".to_string()),
            producer_node: NodeId::new("model:pls").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: None,
            sample_ids: vec![sid("sample:1"), sid("sample:2")],
            values: vec![vec![2.0], vec![4.0]],
            target_names: vec!["y".to_string()],
        };
        let targets = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: vec![sample_unit("sample:2"), sample_unit("sample:1")],
            values: vec![vec![5.0], vec![1.0]],
            target_names: vec!["y".to_string()],
        };

        let report = score_regression_prediction_block(
            &predictions,
            &targets,
            &[
                RegressionMetricKind::Rmse,
                RegressionMetricKind::Mae,
                RegressionMetricKind::R2,
            ],
        )
        .unwrap();

        assert_eq!(report.level, PredictionLevel::Sample);
        assert_close(report.metrics["rmse"], 1.0);
        assert_close(report.metrics["rmse:y"], 1.0);
        assert_close(report.metrics["mae"], 1.0);
        assert_close(report.metrics["r2"], 0.75);
        let candidate = regression_report_to_candidate_score("model:pls", report).unwrap();
        assert_eq!(candidate.metrics["rmse"], 1.0);
        assert_eq!(candidate.metadata["metric_level"], "sample");
        assert_eq!(candidate.metadata["producer_node"], "model:pls");
        assert_eq!(candidate.metadata["partition"], "validation");
        assert_eq!(candidate.metadata["prediction_id"], "pred:sample");
        assert_eq!(candidate.metadata["target_names"], serde_json::json!(["y"]));
        // Reuse the same identity-aligned fixture on every direct scored surface.
        for partition in [
            PredictionPartition::Validation,
            PredictionPartition::Train,
            PredictionPartition::TrainPool,
            PredictionPartition::Test,
            PredictionPartition::Final,
        ] {
            let block = PredictionBlock {
                partition,
                ..predictions.clone()
            };
            let report =
                score_regression_prediction_block(&block, &targets, crate::runtime::SCORE_METRICS)
                    .unwrap();
            assert_training_emission_family(&[report], PredictionKind::RegressionPoint);
        }
    }

    #[test]
    fn provider_adapter_preserves_display_target_names_with_spaces() {
        let predictions = PredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:pls").unwrap(),
            producer_port: Some("prediction".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: None,
            sample_ids: vec![sid("sample:1"), sid("sample:2")],
            values: vec![vec![2.0], vec![4.0]],
            target_names: vec!["protein content".to_string()],
        };
        let targets = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: vec![sample_unit("sample:1"), sample_unit("sample:2")],
            values: vec![vec![1.0], vec![5.0]],
            target_names: vec!["protein content".to_string()],
        };

        let report = score_regression_prediction_block(
            &predictions,
            &targets,
            &[RegressionMetricKind::Rmse],
        )
        .unwrap();
        assert_close(report.metrics["rmse"], 1.0);
        assert_close(report.metrics["rmse:protein content"], 1.0);
    }

    #[test]
    fn scores_target_and_group_prediction_blocks() {
        let predictions = AggregatedPredictionBlock {
            prediction_id: Some("pred:target".to_string()),
            producer_node: NodeId::new("model:pls").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: None,
            level: PredictionLevel::Target,
            unit_ids: vec![target_unit("target:a"), target_unit("target:b")],
            values: vec![vec![1.0, 10.0], vec![3.0, 30.0]],
            target_names: vec!["y1".to_string(), "y2".to_string()],
        };
        let targets = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Target,
            unit_ids: vec![target_unit("target:b"), target_unit("target:a")],
            values: vec![vec![2.0, 28.0], vec![2.0, 12.0]],
            target_names: vec!["y1".to_string(), "y2".to_string()],
        };
        let report = score_regression_aggregated_block(
            &predictions,
            &targets,
            &[RegressionMetricKind::Mse, RegressionMetricKind::Rmse],
        )
        .unwrap();

        assert_eq!(report.level, PredictionLevel::Target);
        assert_close(report.metrics["mse:y1"], 1.0);
        assert_close(report.metrics["mse:y2"], 4.0);
        assert_close(report.metrics["mse"], 2.5);
        assert_close(report.metrics["rmse:y1"], 1.0);
        assert_close(report.metrics["rmse:y2"], 2.0);
        assert_close(report.metrics["rmse"], 1.5);

        let group_predictions = AggregatedPredictionBlock {
            prediction_id: Some("pred:group".to_string()),
            producer_node: NodeId::new("model:pls").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: None,
            level: PredictionLevel::Group,
            unit_ids: vec![group_unit("group:a")],
            values: vec![vec![3.0]],
            target_names: vec!["y".to_string()],
        };
        let group_targets = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Group,
            unit_ids: vec![group_unit("group:a")],
            values: vec![vec![1.0]],
            target_names: vec!["y".to_string()],
        };
        let group_report = score_regression_aggregated_block(
            &group_predictions,
            &group_targets,
            &[RegressionMetricKind::Mae],
        )
        .unwrap();
        assert_eq!(group_report.level, PredictionLevel::Group);
        assert_close(group_report.metrics["mae"], 2.0);
        for (predictions, targets) in [
            (&predictions, &targets),
            (&group_predictions, &group_targets),
        ] {
            let report = score_regression_aggregated_block(
                predictions,
                targets,
                crate::runtime::SCORE_METRICS,
            )
            .unwrap();
            assert_training_emission_family(&[report], PredictionKind::RegressionPoint);
        }
    }

    #[test]
    fn refuses_metric_alignment_and_contract_mismatches() {
        let predictions = AggregatedPredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:pls").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: None,
            level: PredictionLevel::Target,
            unit_ids: vec![target_unit("target:a")],
            values: vec![vec![1.0]],
            target_names: vec!["y".to_string()],
        };
        let missing_target = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Target,
            unit_ids: vec![target_unit("target:b")],
            values: vec![vec![1.0]],
            target_names: vec!["y".to_string()],
        };
        assert!(score_regression_aggregated_block(
            &predictions,
            &missing_target,
            &[RegressionMetricKind::Rmse],
        )
        .is_err());

        let wrong_level = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Group,
            unit_ids: vec![group_unit("group:a")],
            values: vec![vec![1.0]],
            target_names: vec!["y".to_string()],
        };
        assert!(score_regression_aggregated_block(
            &predictions,
            &wrong_level,
            &[RegressionMetricKind::Rmse],
        )
        .is_err());

        assert!(score_regression_aggregated_block(&predictions, &missing_target, &[]).is_err());
        assert!(score_regression_aggregated_block(
            &predictions,
            &RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Target,
                unit_ids: vec![target_unit("target:a")],
                values: vec![vec![1.0]],
                target_names: vec!["other".to_string()],
            },
            &[RegressionMetricKind::Rmse],
        )
        .is_err());
        assert!(score_regression_aggregated_block(
            &predictions,
            &RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Target,
                unit_ids: vec![target_unit("target:a")],
                values: vec![vec![1.0]],
                target_names: vec!["y".to_string()],
            },
            &[RegressionMetricKind::Rmse, RegressionMetricKind::Rmse],
        )
        .is_err());
    }

    #[test]
    fn refuses_duplicate_and_non_finite_sample_predictions() {
        let targets = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: vec![sample_unit("sample:1")],
            values: vec![vec![1.0]],
            target_names: vec!["y".to_string()],
        };
        let mut predictions = PredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:pls").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: None,
            sample_ids: vec![sid("sample:1")],
            values: vec![vec![f64::INFINITY]],
            target_names: vec!["y".to_string()],
        };
        assert!(score_regression_prediction_block(
            &predictions,
            &targets,
            &[RegressionMetricKind::Rmse],
        )
        .is_err());

        predictions.values = vec![vec![1.0], vec![1.0]];
        predictions.sample_ids = vec![sid("sample:1"), sid("sample:1")];
        assert!(score_regression_prediction_block(
            &predictions,
            &targets,
            &[RegressionMetricKind::Rmse],
        )
        .is_err());
    }

    #[test]
    fn constant_target_r2_is_finite_and_deterministic() {
        let targets = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: vec![sample_unit("sample:1"), sample_unit("sample:2")],
            values: vec![vec![2.0], vec![2.0]],
            target_names: vec!["y".to_string()],
        };
        let exact_predictions = PredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:exact").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: None,
            sample_ids: vec![sid("sample:1"), sid("sample:2")],
            values: vec![vec![2.0], vec![2.0]],
            target_names: vec!["y".to_string()],
        };
        let exact_report = score_regression_prediction_block(
            &exact_predictions,
            &targets,
            &[RegressionMetricKind::R2],
        )
        .unwrap();
        assert_close(exact_report.metrics["r2"], 1.0);

        let off_predictions = PredictionBlock {
            values: vec![vec![2.0], vec![3.0]],
            ..exact_predictions
        };
        let off_report = score_regression_prediction_block(
            &off_predictions,
            &targets,
            &[RegressionMetricKind::R2],
        )
        .unwrap();
        assert_close(off_report.metrics["r2"], 0.0);
    }

    fn score_report(
        partition: PredictionPartition,
        fold: Option<&str>,
        rmse: f64,
    ) -> RegressionMetricReport {
        RegressionMetricReport {
            metric_profile: None,
            undefined_metrics: BTreeMap::new(),
            target_domain: None,
            grouping_key: None,
            prediction_id: None,
            producer_node: NodeId::new("model:compat.0").unwrap(),
            producer_port: None,
            variant_id: None,
            variant_label: None,
            partition,
            fold_id: fold.map(|value| FoldId::new(value).unwrap()),
            level: PredictionLevel::Sample,
            row_count: 10,
            target_width: 1,
            target_names: vec!["y".to_string()],
            metrics: BTreeMap::from([("rmse".to_string(), rmse), ("r2".to_string(), 0.5)]),
        }
    }

    fn score_report_for_port(
        port: Option<&str>,
        partition: PredictionPartition,
        fold: Option<&str>,
        rmse: f64,
    ) -> RegressionMetricReport {
        RegressionMetricReport {
            metric_profile: None,
            undefined_metrics: BTreeMap::new(),
            target_domain: None,
            producer_port: port.map(ToString::to_string),
            ..score_report(partition, fold, rmse)
        }
    }

    #[test]
    fn score_set_round_trips_validates_and_rejects_duplicates() {
        let set = ScoreSet {
            schema_version: LEGACY_SCORE_SET_SCHEMA_VERSION,
            plan_id: "plan:demo".to_string(),
            selection_metric: Some("rmse".to_string()),
            reports: vec![
                score_report(PredictionPartition::Validation, Some("avg"), 18.75),
                score_report(PredictionPartition::Test, Some("final"), 13.28),
            ],
            failed_variants: Vec::new(),
        };
        set.validate().unwrap();

        // JSON round-trip is lossless.
        let json = serde_json::to_string(&set).unwrap();
        assert!(!json.contains("failed_variants"));
        let back: ScoreSet = serde_json::from_str(&json).unwrap();
        assert_eq!(back, set);

        // A failed variant is listed once, in the shape of the variant catalogue.
        let mut json = serde_json::to_value(&set).unwrap();
        let failed = serde_json::json!({"variant_id": "variant:1", "error": "ValueError: no",
            "choices": {"n": {"label": "n=35", "value": 35}}});
        json["failed_variants"] = serde_json::json!([failed]);
        let mut back: ScoreSet = serde_json::from_value(json.clone()).unwrap();
        back.validate().unwrap();
        assert_eq!(serde_json::to_value(&back).unwrap(), json);
        back.failed_variants.push(back.failed_variants[0].clone());
        assert!(back.validate().is_err());

        // schema_version defaults when omitted (forward-compatible read).
        let parsed: ScoreSet =
            serde_json::from_value(serde_json::json!({"plan_id": "p", "reports": []})).unwrap();
        assert_eq!(parsed.schema_version, LEGACY_SCORE_SET_SCHEMA_VERSION);

        // Sibling ports of the same node are distinct score identities.
        let siblings = ScoreSet {
            schema_version: SCORE_SET_SCHEMA_VERSION,
            reports: vec![
                score_report_for_port(Some("pred"), PredictionPartition::Test, Some("final"), 1.0),
                score_report_for_port(Some("aux"), PredictionPartition::Test, Some("final"), 2.0),
            ],
            ..set.clone()
        };
        siblings.validate().unwrap();

        // Duplicate (producer_node, producer_port, partition, fold_id, level) is rejected.
        let dup = ScoreSet {
            schema_version: SCORE_SET_SCHEMA_VERSION,
            reports: vec![
                score_report_for_port(Some("pred"), PredictionPartition::Test, Some("final"), 1.0),
                score_report_for_port(Some("pred"), PredictionPartition::Test, Some("final"), 2.0),
            ],
            ..set.clone()
        };
        assert!(dup.validate().is_err());

        // Families are all-or-nothing: V1 forbids ports; V2 requires them.
        let legacy_with_port = ScoreSet {
            reports: vec![score_report_for_port(
                Some("pred"),
                PredictionPartition::Test,
                Some("final"),
                1.0,
            )],
            ..set.clone()
        };
        assert!(legacy_with_port.validate().is_err());
        let v2_without_port = ScoreSet {
            schema_version: SCORE_SET_SCHEMA_VERSION,
            reports: vec![score_report(PredictionPartition::Test, Some("final"), 1.0)],
            ..set.clone()
        };
        assert!(v2_without_port.validate().is_err());

        // Empty plan_id is rejected.
        let blank = ScoreSet {
            plan_id: "  ".to_string(),
            reports: vec![score_report(PredictionPartition::Test, Some("final"), 1.0)],
            ..set
        };
        assert!(blank.validate().is_err());
    }

    #[test]
    fn binary_targets_score_the_mean_of_their_aligned_columns() {
        let names = vec!["a".to_owned(), "b".to_owned()];
        let mut predictions = PredictionBlock {
            prediction_id: Some("pred:indicators".to_owned()),
            producer_node: NodeId::new("model:indicators").unwrap(),
            producer_port: Some("oof".to_owned()),
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            sample_ids: vec![sid("u"), sid("v"), sid("w"), sid("x")],
            values: vec![vec![0.0, 1.0]; 4],
            target_names: names.clone(),
        };
        let mut targets = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: ["x", "v", "w", "u"].map(sample_unit).to_vec(),
            values: vec![
                vec![1.0, 0.0],
                vec![0.0, 1.0],
                vec![0.0, 1.0],
                vec![0.0, 1.0],
            ],
            target_names: names,
        };
        let metrics = &[
            RegressionMetricKind::BalancedAccuracy,
            RegressionMetricKind::Accuracy,
            RegressionMetricKind::F1,
        ];
        let default = score_regression_prediction_block(&predictions, &targets, metrics).unwrap();
        let report = score_sample_block(&predictions, &targets, metrics, true, None).unwrap();
        // Each column predicts a constant, so one of its two recalls is zero.
        // The weighted F1 of each column is 3/4 of 6/7.
        assert_eq!(report.metrics, default.metrics);
        assert_close(report.metrics["balanced_accuracy"], 0.5);
        assert_close(report.metrics["accuracy"], 0.75);
        assert_close(report.metrics["f1"], 9.0 / 14.0);
        let mut wrong_axis = report.clone();
        wrong_axis.metrics.insert("accuracy:c".to_owned(), 0.5);
        assert!(wrong_axis.validate().is_err());
        let mut duplicate = report.clone();
        duplicate.target_names[1] = "a".to_owned();
        assert!(duplicate.validate().is_err());
        assert_eq!(
            report.metric_profile.as_deref(),
            Some(BINARY_TARGETS_PROFILE)
        );
        for key in ["balanced_accuracy:a", "balanced_accuracy:b"] {
            assert_close(report.metrics[key], 0.5);
        }
        // Selection ranks a candidate by the same score.
        let candidate = report.into_candidate_score("candidate:binary").unwrap();
        assert_close(candidate.metrics["balanced_accuracy"], 0.5);
        predictions.values[3] = vec![1.0, 0.0];
        let perfect = score_sample_block(&predictions, &targets, metrics, true, None).unwrap();
        assert_close(perfect.metrics["balanced_accuracy"], 1.0);
        targets.target_names.swap(0, 1);
        assert!(score_sample_block(&predictions, &targets, metrics, true, None).is_err());
        targets.target_names.swap(0, 1);
        targets.values[0][0] = 2.0;
        assert!(score_sample_block(&predictions, &targets, metrics, true, None).is_err());
        targets.values[0][0] = 1.0;
        predictions.values[0][0] = 0.6;
        assert!(score_sample_block(&predictions, &targets, metrics, true, None).is_err());
    }

    #[test]
    fn a_constant_prediction_loses_when_binary_targets_differ_in_prevalence() {
        // Target `rare` is 1 in one row of ten and `frequent` in nine. A model
        // finds both odd rows, with two wrong rows for each target.
        let names = vec!["rare".to_owned(), "frequent".to_owned()];
        let ids = (0..10).map(|row| sid(&format!("s{row}")));
        let one = |set: bool| if set { 1.0 } else { 0.0 };
        let score = |values: Vec<Vec<f64>>| {
            let predictions = PredictionBlock {
                prediction_id: None,
                producer_node: NodeId::new("model:indicators").unwrap(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: Some(FoldId::new("fold:0").unwrap()),
                sample_ids: ids.clone().collect(),
                values,
                target_names: names.clone(),
            };
            let targets = RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                unit_ids: ids.clone().map(PredictionUnitId::Sample).collect(),
                values: (0..10)
                    .map(|row| vec![one(row == 0), one(row != 9)])
                    .collect(),
                target_names: names.clone(),
            };
            let metrics = &[RegressionMetricKind::BalancedAccuracy];
            score_sample_block(&predictions, &targets, metrics, true, None)
                .unwrap()
                .metrics["balanced_accuracy"]
        };
        let constant = score(vec![vec![0.0, 1.0]; 10]);
        let model = score(
            (0..10)
                .map(|row| vec![one(row < 3), one(row < 7)])
                .collect(),
        );
        // All twenty cells together would give 0.9 and 0.8.
        assert_close(constant, 0.5);
        assert_close(model, 8.0 / 9.0);
    }

    #[test]
    fn each_target_of_a_classification_has_its_own_vote() {
        let block = |fold: &str, values: [[f64; 2]; 2]| PredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:forest").unwrap(),
            producer_port: Some("oof".to_owned()),
            partition: PredictionPartition::Test,
            fold_id: Some(FoldId::new(fold).unwrap()),
            sample_ids: ["u", "v"].map(sid).to_vec(),
            values: values.map(|row| row.to_vec()).to_vec(),
            target_names: vec!["a".to_owned(), "b".to_owned()],
        };
        let blocks = [
            block("fold:0", [[0.0, 3.0], [2.0, 7.0]]),
            block("fold:1", [[2.0, 7.0], [2.0, 3.0]]),
            block("fold:2", [[2.0, 7.0], [1.0, 3.0]]),
        ];
        let test = PredictionPartition::Test;
        let (vote, _) =
            reduce_classification_folds(&blocks, &[], None, "avg", test, false).unwrap();
        assert_eq!(vote.values, vec![vec![2.0, 7.0], vec![2.0, 3.0]]);
        assert_eq!(vote.target_names, ["a", "b"]);
    }

    #[test]
    fn binary_indicator_votes_align_rows_and_break_ties_on_the_fixed_axis() {
        let block = |fold: &str, ordered: [&str; 2], values| PredictionBlock {
            prediction_id: Some(format!("pred:{fold}")),
            producer_node: NodeId::new("model:indicators").unwrap(),
            producer_port: Some("oof".to_owned()),
            partition: PredictionPartition::Test,
            fold_id: Some(FoldId::new(fold).unwrap()),
            sample_ids: ordered.map(sid).to_vec(),
            values,
            target_names: vec!["a".to_owned(), "b".to_owned()],
        };
        let mut blocks = [
            block("fold:0", ["u", "v"], vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
            block("fold:1", ["v", "u"], vec![vec![1.0, 1.0], vec![1.0, 1.0]]),
        ];
        let vote = |blocks: &[PredictionBlock], weights: Option<&[f64]>| {
            reduce_classification_folds(
                blocks,
                &[],
                weights,
                "fold:vote",
                PredictionPartition::Test,
                true,
            )
        };
        let (equal, probabilities) = vote(&blocks, None).unwrap();
        assert!(probabilities.is_none());
        assert_eq!(equal.sample_ids, blocks[0].sample_ids);
        assert_eq!(equal.values, blocks[0].values);
        let (weighted, _) = vote(&blocks, Some(&[1.0, 2.0])).unwrap();
        assert_eq!(weighted.values, vec![vec![1.0, 1.0]; 2]);
        blocks[1].values[1][0] = 0.0;
        let (permuted, _) = vote(&blocks, Some(&[1.0, 2.0])).unwrap();
        assert_eq!(permuted.values, vec![vec![0.0, 1.0], vec![1.0, 1.0]]);
        blocks[1].values[1][0] = -1.0;
        assert!(vote(&blocks, None).is_err());
    }

    #[test]
    fn accuracy_and_balanced_accuracy_match_sklearn_on_imbalanced_classification() {
        // #60 root-cause lock: dag-ml emits BOTH plain `accuracy` and `balanced_accuracy`. nirs4all's
        // DEFAULT classification ranking metric is balanced_accuracy (its `_resolve_effective_metric`),
        // so the legacy `cv_best_score` for a classification sweep is balanced_accuracy — NOT plain
        // accuracy. A class-collapsed predictor on imbalanced data makes the two diverge sharply (the
        // 0.32-vs-0.16 STOP report). Ground truth here is scikit-learn on the same labels:
        //   y    = [0,0,0,0,0,0, 1,1, 2,2]  (majority class 0)
        //   pred = [0,0,0,0,0,0, 1,0, 0,0]  (collapses wrong rows to class 0)
        //   accuracy_score          = 7/10 = 0.70
        //   balanced_accuracy_score = mean(recall(c0)=6/6, recall(c1)=1/2, recall(c2)=0/2) = 0.50
        let predictions = PredictionBlock {
            prediction_id: Some("pred:classif".to_string()),
            producer_node: NodeId::new("model:rf").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: None,
            sample_ids: (0..10).map(|i| sid(&format!("s{i}"))).collect(),
            values: vec![
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![1.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
            ],
            target_names: vec!["y".to_string()],
        };
        let targets = RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: (0..10).map(|i| sample_unit(&format!("s{i}"))).collect(),
            values: vec![
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![1.0],
                vec![1.0],
                vec![2.0],
                vec![2.0],
            ],
            target_names: vec!["y".to_string()],
        };

        let report = score_regression_prediction_block(
            &predictions,
            &targets,
            &[
                RegressionMetricKind::Accuracy,
                RegressionMetricKind::BalancedAccuracy,
            ],
        )
        .unwrap();

        assert_close(report.metrics["accuracy"], 0.70);
        assert_close(report.metrics["balanced_accuracy"], 0.50);
        // Both maximize — the host SELECT ranks them in the same direction.
        assert_eq!(
            RegressionMetricKind::BalancedAccuracy.objective(),
            MetricObjective::Maximize
        );
    }

    #[test]
    fn cross_fold_balanced_accuracy_pools_oof_and_matches_sklearn() {
        // The real #60 path: per-fold VALIDATION OOF blocks pooled into the `avg` report (nirs4all's
        // `cv_best_score` row), scored against the combined y_true. Two disjoint KFold folds carry the
        // same imbalanced class-collapse as the per-block lock above, so the POOLED OOF accuracy is
        // 0.70 and pooled balanced_accuracy is 0.50 — proving the cross-fold reduction + metric agree
        // with scikit-learn's `accuracy_score` / `balanced_accuracy_score` on the same labels, and that
        // dag-ml's `accuracy` (0.70) was never wrong: it is simply a DIFFERENT metric from the legacy's
        // default `balanced_accuracy` (0.50).
        let model = NodeId::new("model:rf").unwrap();
        let fold_block = |fold: &str, ids: &[usize], preds: &[f64]| PredictionBlock {
            prediction_id: Some(format!("pred:{fold}")),
            producer_node: model.clone(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new(fold).unwrap()),
            sample_ids: ids.iter().map(|i| sid(&format!("s{i}"))).collect(),
            values: preds.iter().map(|p| vec![*p]).collect(),
            target_names: vec!["y".to_string()],
        };
        let target_record = |fold: &str, ids: &[usize], trues: &[f64]| RegressionTargetRecord {
            producer_node: model.clone(),
            producer_port: None,
            variant_id: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new(fold).unwrap()),
            block: RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                unit_ids: ids.iter().map(|i| sample_unit(&format!("s{i}"))).collect(),
                values: trues.iter().map(|t| vec![*t]).collect(),
                target_names: vec!["y".to_string()],
            },
        };

        // Fold 0 (samples 0..5): preds [0,0,0,1,0] vs true [0,0,0,1,2]
        // Fold 1 (samples 5..10): preds [0,0,0,0,0] vs true [0,0,0,1,2]
        // Pooled: true=[0,0,0,1,2,0,0,0,1,2], pred=[0,0,0,1,0,0,0,0,0,0]
        //   accuracy          = 7/10 = 0.70
        //   balanced_accuracy = mean(recall0=6/6, recall1=1/2, recall2=0/2) = 0.50
        let f0 = (0..5).collect::<Vec<_>>();
        let f1 = (5..10).collect::<Vec<_>>();
        let blocks = vec![
            fold_block("0", &f0, &[0.0, 0.0, 0.0, 1.0, 0.0]),
            fold_block("1", &f1, &[0.0, 0.0, 0.0, 0.0, 0.0]),
        ];
        let targets = vec![
            target_record("0", &f0, &[0.0, 0.0, 0.0, 1.0, 2.0]),
            target_record("1", &f1, &[0.0, 0.0, 0.0, 1.0, 2.0]),
        ];

        let outcome = cross_fold_validation_reports(
            &blocks,
            &targets,
            &[
                RegressionMetricKind::Accuracy,
                RegressionMetricKind::BalancedAccuracy,
            ],
            FoldPartitionMode::Partition,
        )
        .unwrap();

        assert_eq!(
            outcome.reports.len(),
            1,
            "one pooled `avg` report for the producer"
        );
        let avg = &outcome.reports[0];
        assert_eq!(avg.fold_id, Some(FoldId::new("avg").unwrap()));
        assert_eq!(avg.row_count, 10, "all OOF samples pooled exactly once");
        assert_close(avg.metrics["accuracy"], 0.70);
        assert_close(avg.metrics["balanced_accuracy"], 0.50);

        // Additive per-sample OOF average surface: one block per scored producer, keyed identically to
        // the scalar report (producer / Validation / avg), with the SAME pooled values and one y_true
        // row per averaged sample (same id set), realigned to the block's sample order.
        assert_eq!(outcome.oof_averages.len(), 1, "one OOF average block");
        let oof = &outcome.oof_averages[0];
        assert_eq!(oof.predictions.partition, PredictionPartition::Validation);
        assert_eq!(oof.predictions.fold_id, Some(FoldId::new("avg").unwrap()));
        assert_eq!(oof.predictions.level, PredictionLevel::Sample);
        assert_eq!(oof.predictions.unit_ids.len(), 10);
        assert_eq!(oof.y_true.unit_ids, oof.predictions.unit_ids);
        // The pooled per-sample preds are the across-fold mean (each KFold sample validated once):
        // [0,0,0,1,0] ++ [0,0,0,0,0] against y_true [0,0,0,1,2] ++ [0,0,0,1,2].
        assert_eq!(
            oof.predictions.values,
            vec![
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![1.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
            ]
        );
        assert_eq!(
            oof.y_true.values,
            vec![
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![1.0],
                vec![2.0],
                vec![0.0],
                vec![0.0],
                vec![0.0],
                vec![1.0],
                vec![2.0],
            ]
        );
    }
}
