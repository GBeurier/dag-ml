//! Nested grouped selection over a finite, declared candidate list.
//!
//! The coordinator owns every loop: the outer grouped fold plan, one inner
//! grouped fold set built from each outer training pool, the FIT_CV of every
//! candidate on those inner folds, the selection from inner OOF only, the
//! FIT_CV of the selected candidate on the outer training pool and the
//! assembly of one outer OOF prediction per sample. Fitting and prediction
//! stay with the registered runtime controllers and the host data provider;
//! the core only sees sample identities, groups, predictions and targets.
//!
//! Outer validation targets never reach the inner selection. Version 1
//! refuses masked (unobserved) references: every scored target is complete.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::aggregation::PredictionUnitId;
use crate::controller::ControllerRegistry;
use crate::error::{DagMlError, Result};
use crate::fold::{
    FoldAssignment, FoldPartitionMode, FoldSet, GroupKFoldSpec, NestedCvSpec, NestedFoldSet,
};
use crate::graph::GraphSpec;
use crate::ids::{FoldId, GroupId, NodeId, RunId, SampleId};
use crate::metrics::{
    score_regression_prediction_block, RegressionMetricKind, RegressionTargetBlock,
};
use crate::oof::{
    join_oof_campaign_features, OofMatrix, PredictionBlock, PredictionJoinKey,
    PredictionJoinPolicy, PredictionPartition,
};
use crate::phase::Phase;
use crate::plan::{build_execution_plan, CampaignSpec, SplitInvocation};
use crate::policy::PredictionLevel;
use crate::runtime::{
    RunContext, RuntimeControllerRegistry, RuntimeDataProvider, SequentialScheduler,
};
use crate::selection::{
    select_candidate, CandidateScore, SelectionDecision, SelectionMetric, SelectionPolicy,
};

pub const NESTED_SELECTION_SCHEMA_VERSION: u32 = 1;

fn invalid(message: impl Into<String>) -> DagMlError {
    DagMlError::RuntimeValidation(format!("nested selection: {}", message.into()))
}

/// A caller-ordered source of candidates ranked by a completed scoring pass.
#[derive(Clone, Copy, Debug)]
pub struct CandidateRetentionGroup<'a> {
    /// Canonical candidate IDs in rank order. An ID may appear in several groups.
    pub ranked_ids: &'a [&'a str],
    /// Count of ranked entries to consider before deduplication.
    pub limit: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CandidateRetentionCount {
    pub considered: usize,
    pub added: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CandidateRetention<'a> {
    /// Candidate IDs in first-retained order across the supplied groups.
    pub candidate_ids: Vec<&'a str>,
    /// Retention counts in the same order as the supplied groups.
    pub groups: Vec<CandidateRetentionCount>,
}

/// Retain an ordered union of ranked prefixes for a later scoring pass.
///
/// Inputs are completed, policy-ranked candidate IDs. The caller decides which
/// scores produce each ranking and supplies IDs that describe the same
/// candidate across groups. Overlapping entries consume the group's quota
/// without inserting the candidate twice. A short group contributes its
/// available prefix.
pub fn retain_ranked_candidate_ids<'a>(
    groups: &[CandidateRetentionGroup<'a>],
) -> Result<CandidateRetention<'a>> {
    let mut retained = CandidateRetention {
        candidate_ids: Vec::new(),
        groups: Vec::with_capacity(groups.len()),
    };
    let mut seen = BTreeSet::new();
    for group in groups {
        let start = retained.candidate_ids.len();
        let considered = group.limit.min(group.ranked_ids.len());
        for &id in &group.ranked_ids[..considered] {
            if id.trim().is_empty() {
                return Err(DagMlError::CampaignValidation(
                    "retained candidate id is empty".to_string(),
                ));
            }
            if seen.insert(id) {
                retained.candidate_ids.push(id);
            }
        }
        retained.groups.push(CandidateRetentionCount {
            considered,
            added: retained.candidate_ids.len() - start,
        });
    }
    Ok(retained)
}

/// One declared candidate: parameters patched onto the target node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedSelectionCandidate {
    /// Selection ties resolve to the smallest candidate id.
    pub candidate_id: String,
    pub params: BTreeMap<String, Value>,
}

/// A complete nested grouped selection over one single-target regression node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedSelectionRequest {
    pub id: String,
    /// Graph template; `target_node` receives each candidate's parameters.
    pub graph: GraphSpec,
    /// Campaign template with data bindings; its split invocation is owned
    /// by this runtime and must be absent.
    pub campaign: CampaignSpec,
    pub target_node: NodeId,
    pub candidates: Vec<NestedSelectionCandidate>,
    /// Indivisible identity component of every sample.
    pub sample_groups: BTreeMap<SampleId, GroupId>,
    /// Samples (keys of `sample_groups`) whose selected target is missing. They are kept outside
    /// every outer and inner fold (see `FoldSet::target_missing_sample_ids`), so they are never
    /// fitted, validated or scored.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub target_missing_sample_ids: BTreeSet<SampleId>,
    pub outer: GroupKFoldSpec,
    pub inner: GroupKFoldSpec,
    pub selection_metric: RegressionMetricKind,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedCandidateEvaluation {
    pub candidate_id: String,
    /// Selection metric on the pooled inner OOF of the outer training pool.
    pub score: f64,
    pub n_samples: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedSelectionScope {
    pub outer_fold_id: FoldId,
    pub inner_fold_set: NestedFoldSet,
    pub candidates: Vec<NestedCandidateEvaluation>,
    pub decision: SelectionDecision,
}

/// An identity-aligned row of a joint multiple-response fit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedResponseOofRow {
    pub sample_id: SampleId,
    pub outer_fold_id: FoldId,
    pub selected_candidate_id: String,
    pub targets: Vec<f64>,
    pub predictions: Vec<f64>,
}

/// One base branch with joint responses from each fit of a single estimator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedResponseBranchSelection {
    pub scopes: Vec<NestedSelectionScope>,
    pub oof: Vec<NestedResponseOofRow>,
    pub model_metrics: BTreeMap<String, f64>,
    pub n_fits: usize,
    pub full_fit: FitOnlySelectionOutcome,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedResponseStackSelection {
    pub branches: BTreeMap<NodeId, NestedResponseBranchSelection>,
    pub calibration: NestedStackCalibration,
}

struct ResponseSelection {
    folds: FoldSet,
    scopes: Vec<NestedSelectionScope>,
    oof: Vec<NestedResponseOofRow>,
    model_metrics: BTreeMap<String, f64>,
    n_fits: usize,
}

impl ResponseSelection {
    fn into_single_response(self) -> NestedSelectionOutcome {
        NestedSelectionOutcome {
            schema_version: NESTED_SELECTION_SCHEMA_VERSION,
            outer_fold_set: self.folds,
            scopes: self.scopes,
            oof: self
                .oof
                .into_iter()
                .map(|row| NestedOofRow {
                    sample_id: row.sample_id,
                    outer_fold_id: row.outer_fold_id,
                    selected_candidate_id: row.selected_candidate_id,
                    y_true: row.targets[0],
                    prediction: row.predictions[0],
                })
                .collect(),
            model_metrics: self.model_metrics,
            n_fits: self.n_fits,
        }
    }
}

/// One outer OOF row: every sample is validated exactly once.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedOofRow {
    pub sample_id: SampleId,
    pub outer_fold_id: FoldId,
    pub selected_candidate_id: String,
    pub y_true: f64,
    pub prediction: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedSelectionOutcome {
    pub schema_version: u32,
    pub outer_fold_set: FoldSet,
    pub scopes: Vec<NestedSelectionScope>,
    /// Sorted by sample id.
    pub oof: Vec<NestedOofRow>,
    /// Pooled outer OOF metrics (`mse`, `rmse`, `mae`) of the selected
    /// models, computed by the metrics provider.
    pub model_metrics: BTreeMap<String, f64>,
    /// Controller FIT_CV invocations of the target node.
    pub n_fits: usize,
}

impl NestedSelectionOutcome {
    /// Project the selected branch's outer predictions into the existing OOF
    /// join contract. All held-out rows remain bound to their actual fold IDs.
    pub fn validation_blocks(
        &self,
        producer: &NodeId,
        target_name: &str,
    ) -> Result<Vec<PredictionBlock>> {
        self.outer_fold_set.validate()?;
        if self.outer_fold_set.partition_mode != FoldPartitionMode::Partition
            || target_name.trim().is_empty()
        {
            return Err(invalid(
                "branch predictions require a complete partition and target name",
            ));
        }
        let mut by_sample = BTreeMap::new();
        for row in &self.oof {
            if by_sample.insert(&row.sample_id, row).is_some() {
                return Err(invalid("branch OOF contains duplicate sample IDs"));
            }
        }
        let samples = self
            .outer_fold_set
            .sample_ids
            .iter()
            .collect::<BTreeSet<_>>();
        if by_sample.keys().copied().collect::<BTreeSet<_>>() != samples {
            return Err(invalid(
                "branch OOF samples differ from its declared partition",
            ));
        }
        self.outer_fold_set
            .folds
            .iter()
            .map(|fold| {
                let values = fold
                    .validation_sample_ids
                    .iter()
                    .map(|id| {
                        let row = by_sample[id];
                        if row.outer_fold_id != fold.fold_id {
                            return Err(invalid(format!(
                                "branch OOF sample `{id}` belongs to the wrong validation fold"
                            )));
                        }
                        Ok(vec![row.prediction])
                    })
                    .collect::<Result<Vec<_>>>()?;
                let block = PredictionBlock {
                    prediction_id: None,
                    producer_node: producer.clone(),
                    producer_port: None,
                    partition: PredictionPartition::Validation,
                    fold_id: Some(fold.fold_id.clone()),
                    sample_ids: fold.validation_sample_ids.clone(),
                    values,
                    target_names: vec![target_name.to_string()],
                };
                block.validate_content()?;
                Ok(block)
            })
            .collect()
    }
}

/// Meta-level calibration inputs in the requested sample order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedStackCalibration {
    pub features: OofMatrix,
    pub targets: RegressionTargetBlock,
}

/// Combine tuned branch predictions from a shared outer partition using
/// DAG-ML's ordinary sample-keyed OOF join. Every branch must predict the
/// same target in the same outer fold; query data are absent from this API.
pub fn join_nested_selection_branches(
    meta_node: NodeId,
    target_name: &str,
    branches: &[(&NodeId, &NestedSelectionOutcome)],
    sample_order: &[SampleId],
) -> Result<NestedStackCalibration> {
    let (_, first) = branches
        .first()
        .ok_or_else(|| invalid("a stack needs at least one branch"))?;
    let partition = &first.outer_fold_set;
    let targets: BTreeMap<_, _> = first
        .oof
        .iter()
        .map(|row| (&row.sample_id, row.y_true))
        .collect();
    let mut producer_ids = BTreeSet::new();
    let mut blocks = Vec::new();
    for &(producer, outcome) in branches {
        if !producer_ids.insert(producer) || producer == &meta_node {
            return Err(invalid(
                "stacking branch IDs must be distinct from each other and the meta node",
            ));
        }
        if &outcome.outer_fold_set != partition {
            return Err(invalid(
                "stacking branches do not share the declared outer partition",
            ));
        }
        if outcome
            .oof
            .iter()
            .any(|row| !row.y_true.is_finite() || targets.get(&row.sample_id) != Some(&row.y_true))
        {
            return Err(invalid("stacking branches disagree on calibration targets"));
        }
        blocks.extend(outcome.validation_blocks(producer, target_name)?);
    }
    let features = join_oof_campaign_features(
        &PredictionJoinPolicy {
            node_id: meta_node,
            join_on: PredictionJoinKey::SampleId,
            allow_train_predictions_as_features: false,
            include_partitions: vec![PredictionPartition::Validation],
        },
        &blocks,
        sample_order,
    )?;
    let targets = RegressionTargetBlock {
        level: PredictionLevel::Sample,
        unit_ids: sample_order
            .iter()
            .cloned()
            .map(PredictionUnitId::Sample)
            .collect(),
        values: sample_order.iter().map(|id| vec![targets[id]]).collect(),
        validity_masks: None,
        target_names: vec![target_name.to_string()],
    };
    Ok(NestedStackCalibration { features, targets })
}

fn contiguous_stack_fold_set(
    id: String,
    sample_ids: Vec<SampleId>,
    sample_groups: BTreeMap<SampleId, GroupId>,
    splits: usize,
    train_exclusion: crate::fold::FoldTrainExclusion,
) -> Result<FoldSet> {
    let n = sample_ids.len();
    if !(2..=n).contains(&splits) {
        return Err(invalid(format!(
            "ordered selection requires between two and {n} splits in `{id}`"
        )));
    }
    let end = |index: usize| ((index as u128 * n as u128).div_ceil(splits as u128)) as usize;
    let folds = (0..splits)
        .map(|index| {
            let start = end(index);
            let stop = end(index + 1);
            Ok(FoldAssignment {
                fold_id: FoldId::new(format!("{id}.{index}"))?,
                train_sample_ids: sample_ids[..start]
                    .iter()
                    .chain(&sample_ids[stop..])
                    .cloned()
                    .collect(),
                validation_sample_ids: sample_ids[start..stop].to_vec(),
                metadata: BTreeMap::new(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let fold_set = FoldSet {
        id,
        sample_ids,
        folds,
        sample_groups,
        partition_mode: FoldPartitionMode::Partition,
        train_exclusion,
        target_missing_sample_ids: Vec::new(),
    };
    fold_set.validate()?;
    Ok(fold_set)
}

/// Default outer partition for a single ordered cohort of individual samples.
pub fn contiguous_stack_folds(sample_ids: Vec<SampleId>, splits: usize) -> Result<FoldSet> {
    let sample_groups = sample_ids
        .iter()
        .map(|id| Ok((id.clone(), GroupId::new(id.as_str())?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    contiguous_stack_fold_set(
        "ordered-stack".into(),
        sample_ids,
        sample_groups,
        splits,
        Default::default(),
    )
}

/// Retain the declared sample order and partition each outer training pool
/// into contiguous folds using floor(index * splits / rows).
///
/// This is the ordered split used by Linear Ridge Stack's default inner CV.
/// If a group crosses one of those boundaries, the ordinary FoldSet contract
/// refuses it before any estimator fit.
pub fn contiguous_stack_training_scopes(
    outer: &FoldSet,
    splits: usize,
) -> Result<BTreeMap<FoldId, NestedFoldSet>> {
    outer.validate()?;
    if splits < 2 {
        return Err(invalid(
            "ordered inner selection requires at least two splits",
        ));
    }
    outer
        .folds
        .iter()
        .map(|fold| {
            let fit = fold.train_sample_ids.iter().collect::<BTreeSet<_>>();
            let sample_ids = outer
                .sample_ids
                .iter()
                .filter(|id| fit.contains(id))
                .cloned()
                .collect::<Vec<_>>();
            let sample_groups = sample_ids
                .iter()
                .filter_map(|id| {
                    outer
                        .sample_groups
                        .get(id)
                        .map(|group| (id.clone(), group.clone()))
                })
                .collect();
            let nested = NestedFoldSet {
                parent_outer_fold_id: fold.fold_id.clone(),
                inner_fold_set: contiguous_stack_fold_set(
                    format!("{}.inner", fold.fold_id),
                    sample_ids,
                    sample_groups,
                    splits,
                    outer.train_exclusion,
                )?,
            };
            nested.validate_for_outer(fold)?;
            Ok((fold.fold_id.clone(), nested))
        })
        .collect()
}

/// Fit-only inputs derived from one outer training scope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NestedStackScope {
    pub folds: NestedFoldSet,
    pub candidates: BTreeMap<NodeId, Vec<NestedSelectionCandidate>>,
}

/// Configuration for tuning independent stack branches on the same fit
/// cohort. Each branch owns its candidate set and final estimator parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NestedStackSelectionRequest {
    pub meta_node: NodeId,
    pub target_name: String,
    pub outer_folds: FoldSet,
    pub branches: Vec<NestedSelectionRequest>,
    /// A complete optional partition of the inner search policy by outer fold.
    /// Each branch with an override supplies a candidate set derived from the
    /// corresponding outer training rows. Full-fit candidates stay separate.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub scope_overrides: BTreeMap<FoldId, NestedStackScope>,
    /// Per-branch full-cohort selection partitions, when different from the outer OOF split.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub full_fit_folds: BTreeMap<NodeId, FoldSet>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedStackBranchSelection {
    pub outer: NestedSelectionOutcome,
    pub full_fit: FitOnlySelectionOutcome,
}

/// A CPU or host-neutral training receipt. The host can fit each selected
/// full-cohort branch and a meta estimator on the returned OOF calibration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NestedStackSelectionOutcome {
    pub branches: BTreeMap<NodeId, NestedStackBranchSelection>,
    pub calibration: NestedStackCalibration,
}

pub fn execute_nested_stack_selection(
    request: &NestedStackSelectionRequest,
    registry: &ControllerRegistry,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    metrics: &dyn NestedSelectionMetrics,
) -> Result<NestedStackSelectionOutcome> {
    let branches = execute_stack_branches(request, None, registry, controllers, provider, metrics)?
        .into_iter()
        .map(|(node, (outer, full_fit))| {
            (
                node,
                NestedStackBranchSelection {
                    outer: outer.into_single_response(),
                    full_fit,
                },
            )
        })
        .collect::<BTreeMap<_, _>>();
    let branch_oof = branches
        .iter()
        .map(|(id, selection)| (id, &selection.outer))
        .collect::<Vec<_>>();
    let calibration = join_nested_selection_branches(
        request.meta_node.clone(),
        &request.target_name,
        &branch_oof,
        &request.outer_folds.sample_ids,
    )?;
    Ok(NestedStackSelectionOutcome {
        branches,
        calibration,
    })
}

fn execute_stack_branches(
    request: &NestedStackSelectionRequest,
    response_names: Option<&[String]>,
    registry: &ControllerRegistry,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    metrics: &dyn NestedSelectionMetrics,
) -> Result<BTreeMap<NodeId, (ResponseSelection, FitOnlySelectionOutcome)>> {
    let mut ids = BTreeSet::new();
    if request.branches.is_empty() || request.target_name.trim().is_empty() {
        return Err(invalid(
            "nested stack needs at least one branch and a target",
        ));
    }
    for branch in &request.branches {
        if !ids.insert(&branch.target_node) || branch.target_node == request.meta_node {
            return Err(invalid(
                "stacking branch IDs must be distinct from each other and the meta node",
            ));
        }
        branch.validate()?;
        validate_selection_fold_set(branch, &request.outer_folds)?;
    }
    if !request.scope_overrides.is_empty() {
        if request.scope_overrides.len() != request.outer_folds.folds.len() {
            return Err(invalid("scoped selection must declare every outer fold"));
        }
        for fold in &request.outer_folds.folds {
            let scope = request
                .scope_overrides
                .get(&fold.fold_id)
                .ok_or_else(|| invalid("scoped selection must declare every outer fold"))?;
            scope.folds.validate_for_outer(fold)?;
            let inner = &scope.folds.inner_fold_set;
            if inner.partition_mode != FoldPartitionMode::Partition
                || inner.folds.len() < 2
                || inner.sample_ids.len() != fold.train_sample_ids.len()
                || inner.sample_ids.iter().any(|id| {
                    inner.sample_groups.get(id) != request.outer_folds.sample_groups.get(id)
                })
            {
                return Err(invalid("scoped inner folds must partition the complete outer training cohort with its declared groups"));
            }

            for (id, candidates) in &scope.candidates {
                if !ids.contains(id) {
                    return Err(invalid("scoped candidates must name a stack branch"));
                }
                validate_candidates(candidates)?;
            }
        }
    }
    for (node, folds) in &request.full_fit_folds {
        let branch = request
            .branches
            .iter()
            .find(|branch| &branch.target_node == node)
            .ok_or_else(|| invalid("full-cohort folds must name a stack branch"))?;
        validate_selection_fold_set(branch, folds)?;
    }
    let mut branches = BTreeMap::new();
    let full_scope_id = FoldId::new("full_fit")?;
    for branch in &request.branches {
        let outer = execute_nested_selection_with_scopes(
            branch,
            request.outer_folds.clone(),
            &request.scope_overrides,
            response_names,
            registry,
            controllers,
            provider,
            metrics,
        )?;
        let full_folds = request
            .full_fit_folds
            .get(&branch.target_node)
            .unwrap_or(&request.outer_folds);
        let full_fit = select_on_folds(
            branch,
            full_folds,
            &full_scope_id,
            response_names,
            registry,
            controllers,
            provider,
            metrics,
        )?;
        branches.insert(branch.target_node.clone(), (outer, full_fit));
    }
    Ok(branches)
}

/// Tune and join joint multi-response fits without splitting any target columns.
/// Selection uses pooled loss across the aligned sample and response dimensions.
pub fn execute_nested_response_stack_selection(
    request: &NestedStackSelectionRequest,
    response_names: &[String],
    registry: &ControllerRegistry,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    metrics: &dyn NestedSelectionMetrics,
) -> Result<NestedResponseStackSelection> {
    if response_names.len() < 2
        || response_names.iter().any(|name| name.trim().is_empty())
        || response_names.iter().collect::<BTreeSet<_>>().len() != response_names.len()
    {
        return Err(invalid(
            "joint selection needs at least two unique named responses",
        ));
    }
    let raw = execute_stack_branches(
        request,
        Some(response_names),
        registry,
        controllers,
        provider,
        metrics,
    )?;
    let mut references = BTreeMap::new();
    let mut blocks = Vec::new();
    let mut branches = BTreeMap::new();
    for (node, (outer, full_fit)) in raw {
        let rows = outer
            .oof
            .iter()
            .map(|row| (&row.sample_id, row))
            .collect::<BTreeMap<_, _>>();
        for row in &outer.oof {
            if references
                .insert(row.sample_id.clone(), row.targets.clone())
                .is_some_and(|target| target != row.targets)
            {
                return Err(invalid("stacking branches disagree on calibration targets"));
            }
        }
        for fold in &outer.folds.folds {
            let block = PredictionBlock {
                prediction_id: None,
                producer_node: node.clone(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: Some(fold.fold_id.clone()),
                sample_ids: fold.validation_sample_ids.clone(),
                values: fold
                    .validation_sample_ids
                    .iter()
                    .map(|id| rows[id].predictions.clone())
                    .collect(),
                target_names: response_names.to_vec(),
            };
            block.validate_content()?;
            blocks.push(block);
        }
        branches.insert(
            node,
            NestedResponseBranchSelection {
                scopes: outer.scopes,
                oof: outer.oof,
                model_metrics: outer.model_metrics,
                n_fits: outer.n_fits,
                full_fit,
            },
        );
    }
    let samples = &request.outer_folds.sample_ids;
    let features = join_oof_campaign_features(
        &PredictionJoinPolicy {
            node_id: request.meta_node.clone(),
            join_on: PredictionJoinKey::SampleId,
            allow_train_predictions_as_features: false,
            include_partitions: vec![PredictionPartition::Validation],
        },
        &blocks,
        samples,
    )?;
    let targets = RegressionTargetBlock {
        level: PredictionLevel::Sample,
        unit_ids: samples
            .iter()
            .cloned()
            .map(PredictionUnitId::Sample)
            .collect(),
        values: samples.iter().map(|id| references[id].clone()).collect(),
        validity_masks: None,
        target_names: response_names.to_vec(),
    };
    targets.validate_shape()?;
    Ok(NestedResponseStackSelection {
        branches,
        calibration: NestedStackCalibration { features, targets },
    })
}

fn validate_candidates(candidates: &[NestedSelectionCandidate]) -> Result<()> {
    if candidates.is_empty() {
        return Err(invalid("at least one candidate is required"));
    }
    let mut ids = BTreeSet::new();
    for candidate in candidates {
        if candidate.candidate_id.trim().is_empty() || !ids.insert(&candidate.candidate_id) {
            return Err(invalid("candidate ids must be nonempty and unique"));
        }
    }
    Ok(())
}

impl NestedSelectionRequest {
    pub fn validate(&self) -> Result<()> {
        RunId::new(format!("run:{}", self.id))?;
        if self.campaign.split_invocation.is_some() {
            return Err(invalid(
                "the campaign template must not declare its own split",
            ));
        }
        validate_candidates(&self.candidates)?;
        if !self
            .graph
            .nodes
            .iter()
            .any(|node| node.id == self.target_node)
        {
            return Err(invalid(format!(
                "unknown target node `{}`",
                self.target_node
            )));
        }
        if !matches!(
            self.selection_metric,
            RegressionMetricKind::Mse | RegressionMetricKind::Rmse | RegressionMetricKind::Mae
        ) {
            return Err(invalid("selection metric must be mse, rmse or mae"));
        }
        NestedCvSpec::GroupKFold(self.inner.clone()).validate()
    }

    fn plan(
        &self,
        candidate: &NestedSelectionCandidate,
        fold_set: FoldSet,
        registry: &ControllerRegistry,
    ) -> Result<crate::plan::ExecutionPlan> {
        let mut graph = self.graph.clone();
        let node = graph
            .nodes
            .iter_mut()
            .find(|node| node.id == self.target_node)
            .expect("validated target node");
        node.params.extend(candidate.params.clone());
        let mut campaign = self.campaign.clone();
        campaign.split_invocation = Some(SplitInvocation {
            split_record: None,
            refit_scope: Default::default(),
            id: format!("split:{}", fold_set.id),
            controller_id: None,
            leakage_policy: Default::default(),
            params: BTreeMap::new(),
            fold_set: Some(fold_set),
        });
        build_execution_plan(
            format!("plan:{}:{}", self.id, candidate.candidate_id),
            graph,
            campaign,
            registry,
        )
    }
}

/// Prefix an error with the outer fold and candidate it occurred in, keeping
/// its taxonomy variant.
fn in_scope(error: DagMlError, scope: &str) -> DagMlError {
    match error {
        DagMlError::GraphValidation(m) => DagMlError::GraphValidation(format!("{scope}: {m}")),
        DagMlError::ControllerValidation(m) => {
            DagMlError::ControllerValidation(format!("{scope}: {m}"))
        }
        DagMlError::CampaignValidation(m) => {
            DagMlError::CampaignValidation(format!("{scope}: {m}"))
        }
        DagMlError::Planning(m) => DagMlError::Planning(format!("{scope}: {m}")),
        DagMlError::RuntimeValidation(m) => DagMlError::RuntimeValidation(format!("{scope}: {m}")),
        DagMlError::OofValidation(m) => DagMlError::OofValidation(format!("{scope}: {m}")),
        other => other,
    }
}

/// Validation predictions and targets of the target node after one FIT_CV.
struct FitCvRows {
    predictions: BTreeMap<SampleId, (FoldId, Vec<f64>)>,
    targets: BTreeMap<SampleId, Vec<f64>>,
    n_fits: usize,
}

fn fit_cv(
    request: &NestedSelectionRequest,
    plan: &crate::plan::ExecutionPlan,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    run: &str,
    response_names: Option<&[String]>,
) -> Result<FitCvRows> {
    let mut ctx = RunContext::new(RunId::new(run)?, request.campaign.root_seed);
    ctx.variant_id = Some(plan.variants[0].variant_id.clone());
    let results = SequentialScheduler.execute_campaign_phase_with_data_provider(
        plan,
        controllers,
        provider,
        &mut ctx,
        Phase::FitCv,
    )?;
    let mut rows = FitCvRows {
        predictions: BTreeMap::new(),
        targets: BTreeMap::new(),
        n_fits: 0,
    };
    let width = response_names.map_or(1, <[String]>::len);
    let valid_names = |actual: &[String]| response_names.is_none_or(|names| names == actual);
    for result in results.iter().filter(|r| r.node_id == request.target_node) {
        rows.n_fits += 1;
        for block in &result.regression_targets {
            block.require_complete_targets("nested selection")?;
            if !valid_names(&block.target_names) {
                return Err(invalid("fit targets differ from the declared responses"));
            }
            for (unit, values) in block.unit_ids.iter().zip(&block.values) {
                let PredictionUnitId::Sample(id) = unit else {
                    return Err(invalid("targets must be at sample level"));
                };
                if values.len() != width {
                    return Err(invalid("target width differs from the declared responses"));
                }
                if rows
                    .targets
                    .insert(id.clone(), values.clone())
                    .is_some_and(|old| &old != values)
                {
                    return Err(invalid(format!("sample `{id}` has contradictory targets")));
                }
            }
        }
        for block in result
            .predictions
            .iter()
            .filter(|b| b.partition == PredictionPartition::Validation)
        {
            let fold = block
                .fold_id
                .clone()
                .ok_or_else(|| invalid("validation predictions lack their fold"))?;
            if !valid_names(&block.target_names) {
                return Err(invalid(
                    "fit predictions differ from the declared responses",
                ));
            }
            for (id, values) in block.sample_ids.iter().zip(&block.values) {
                if values.len() != width {
                    return Err(invalid(
                        "prediction width differs from the declared responses",
                    ));
                }
                if rows
                    .predictions
                    .insert(id.clone(), (fold.clone(), values.clone()))
                    .is_some()
                {
                    return Err(invalid(format!("sample `{id}` was validated twice")));
                }
            }
        }
    }
    Ok(rows)
}

/// Host computation of the regression metrics that decide the selection and
/// summarize the outer OOF. DAG-ML keeps the plans, the comparison of the
/// candidates and the tie rule; a host may route the arithmetic to its own
/// numerical library (for example Methods on CPU or a WASM callback).
pub trait NestedSelectionMetrics {
    /// `metric` is `mse`, `rmse` or `mae` of rows aligned by position; the
    /// value must be finite and nonnegative.
    fn regression_metric(
        &self,
        metric: RegressionMetricKind,
        y_true: &[f64],
        y_pred: &[f64],
    ) -> Result<f64>;
}

/// The DAG-ML metric registry, used when no host metrics are supplied.
pub struct BuiltinNestedSelectionMetrics;

impl NestedSelectionMetrics for BuiltinNestedSelectionMetrics {
    fn regression_metric(
        &self,
        metric: RegressionMetricKind,
        y_true: &[f64],
        y_pred: &[f64],
    ) -> Result<f64> {
        let ids = (0..y_true.len())
            .map(|i| SampleId::new(format!("row:{i:09}")))
            .collect::<Result<Vec<_>>>()?;
        let node = NodeId::new("model:nested_selection")?;
        let block = PredictionBlock {
            prediction_id: None,
            producer_node: node,
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: None,
            sample_ids: ids.clone(),
            values: y_pred.iter().map(|v| vec![*v]).collect(),
            target_names: vec!["y".into()],
        };
        let target_block = RegressionTargetBlock {
            level: PredictionLevel::Sample,
            unit_ids: ids.into_iter().map(PredictionUnitId::Sample).collect(),
            values: y_true.iter().map(|v| vec![*v]).collect(),
            validity_masks: None,
            target_names: vec!["y".into()],
        };
        let report = score_regression_prediction_block(&block, &target_block, &[metric])?;
        report
            .metrics
            .get(metric.name())
            .copied()
            .ok_or_else(|| invalid(format!("metric `{}` was not reported", metric.name())))
    }
}

/// Score rows keyed by sample through the metrics provider.
fn score(
    metrics: &dyn NestedSelectionMetrics,
    kind: RegressionMetricKind,
    rows: impl Iterator<Item = (f64, f64)>,
) -> Result<f64> {
    let (y_true, y_pred): (Vec<f64>, Vec<f64>) = rows.unzip();
    let value = metrics.regression_metric(kind, &y_true, &y_pred)?;
    if !(value.is_finite() && value >= 0.0) {
        return Err(invalid(format!(
            "metric `{}` must be finite and nonnegative, got {value}",
            kind.name()
        )));
    }
    Ok(value)
}

/// Selection evidence over a declared fit cohort, before fitting its winner.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FitOnlySelectionOutcome {
    pub candidates: Vec<NestedCandidateEvaluation>,
    pub decision: SelectionDecision,
    pub n_fits: usize,
}

/// Select a candidate from OOF scores over exactly the declared calibration
/// cohort. This is the selection step before fitting an entire stack branch
/// for deployment. No query or external labels are part of the call.
pub fn select_parameters_for_full_fit(
    request: &NestedSelectionRequest,
    folds: &FoldSet,
    registry: &ControllerRegistry,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    metrics: &dyn NestedSelectionMetrics,
) -> Result<FitOnlySelectionOutcome> {
    request.validate()?;
    validate_selection_fold_set(request, folds)?;
    select_on_folds(
        request,
        folds,
        &FoldId::new("full_fit")?,
        None,
        registry,
        controllers,
        provider,
        metrics,
    )
}

fn validate_selection_fold_set(request: &NestedSelectionRequest, folds: &FoldSet) -> Result<()> {
    folds.validate()?;
    let expected_groups = request
        .sample_groups
        .iter()
        .filter(|(id, _)| !request.target_missing_sample_ids.contains(*id))
        .map(|(id, group)| (id.clone(), group.clone()))
        .collect::<BTreeMap<_, _>>();
    if folds.partition_mode != FoldPartitionMode::Partition
        || folds.folds.len() < 2
        || folds
            .folds
            .iter()
            .any(|fold| fold.train_sample_ids.is_empty())
        || folds.sample_ids.iter().collect::<BTreeSet<_>>() != expected_groups.keys().collect()
        || folds.sample_groups != expected_groups
        || folds
            .target_missing_sample_ids
            .iter()
            .collect::<BTreeSet<_>>()
            != request.target_missing_sample_ids.iter().collect()
    {
        return Err(invalid(
            "selection requires a complete partition of the declared calibration cohort and groups",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn select_on_folds(
    request: &NestedSelectionRequest,
    folds: &FoldSet,
    scope_id: &FoldId,
    response_names: Option<&[String]>,
    registry: &ControllerRegistry,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    metrics: &dyn NestedSelectionMetrics,
) -> Result<FitOnlySelectionOutcome> {
    let metric_name = request.selection_metric.name().to_string();
    let policy = SelectionPolicy {
        id: format!("selection:{}", request.id),
        metric: SelectionMetric {
            name: metric_name.clone(),
            objective: request.selection_metric.objective(),
        },
        required_metric_level: None,
        require_finite: true,
        evaluation_scope: None,
        refit_slot_plan: None,
        requested_rank: None,
        stacking_fit_contract: None,
        reduction_id: None,
    };
    let mut candidates = Vec::new();
    let mut n_fits = 0;
    let expected_folds: BTreeMap<_, _> = folds
        .folds
        .iter()
        .flat_map(|fold| {
            fold.validation_sample_ids
                .iter()
                .map(|id| (id, &fold.fold_id))
        })
        .collect();
    let mut fit_targets = None;
    let mut scores = Vec::new();
    for candidate in &request.candidates {
        let scope = format!(
            "outer fold `{}` candidate `{}`",
            scope_id, candidate.candidate_id
        );
        let rows = request
            .plan(candidate, folds.clone(), registry)
            .and_then(|plan| {
                fit_cv(
                    request,
                    &plan,
                    controllers,
                    provider,
                    &format!("run:{}:{}:{}", request.id, scope_id, candidate.candidate_id),
                    response_names,
                )
            })
            .map_err(|e| in_scope(e, &scope))?;
        n_fits += rows.n_fits;
        if rows.predictions.len() != expected_folds.len()
            || rows
                .predictions
                .iter()
                .any(|(id, (fold, _))| expected_folds.get(id) != Some(&fold))
            || rows.targets.keys().ne(expected_folds.keys().copied())
        {
            return Err(invalid(format!(
                "fit-only OOF of `{scope_id}` must cover its training pool with the declared folds"
            )));
        }
        if fit_targets
            .as_ref()
            .is_some_and(|targets| targets != &rows.targets)
        {
            return Err(invalid(format!(
                "fit-only candidates in `{scope_id}` returned different calibration targets"
            )));
        }
        fit_targets.get_or_insert_with(|| rows.targets.clone());
        let value = score(
            metrics,
            request.selection_metric,
            rows.predictions.iter().flat_map(|(id, (_, prediction))| {
                rows.targets[id]
                    .iter()
                    .copied()
                    .zip(prediction.iter().copied())
            }),
        )
        .map_err(|e| in_scope(e, &scope))?;
        candidates.push(NestedCandidateEvaluation {
            candidate_id: candidate.candidate_id.clone(),
            score: value,
            n_samples: rows.predictions.len(),
        });
        scores.push(CandidateScore {
            candidate_id: candidate.candidate_id.clone(),
            metrics: BTreeMap::from([(metric_name.clone(), value)]),
            metadata: BTreeMap::new(),
        });
    }
    let decision = select_candidate(&policy, &scores)?;
    Ok(FitOnlySelectionOutcome {
        candidates,
        decision,
        n_fits,
    })
}

/// Execute a nested grouped selection with the DAG-ML metric registry.
pub fn execute_nested_selection(
    request: &NestedSelectionRequest,
    registry: &ControllerRegistry,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
) -> Result<NestedSelectionOutcome> {
    execute_nested_selection_with_metrics(
        request,
        registry,
        controllers,
        provider,
        &BuiltinNestedSelectionMetrics,
    )
}

/// Execute a nested grouped selection; see the module documentation. The
/// host `metrics` computes every selection and pooled metric.
pub fn execute_nested_selection_with_metrics(
    request: &NestedSelectionRequest,
    registry: &ControllerRegistry,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    metrics: &dyn NestedSelectionMetrics,
) -> Result<NestedSelectionOutcome> {
    request.validate()?;
    let samples = request.sample_groups.keys().cloned().collect::<Vec<_>>();
    let outer = request.outer.split_with_target_missing(
        format!("{}.outer", request.id),
        &samples,
        &request.sample_groups,
        &request.target_missing_sample_ids,
    )?;
    execute_nested_selection_on_folds(request, outer, registry, controllers, provider, metrics)
}

/// Run the nested search on an externally declared outer partition. Stack
/// branches can share this partition and align their OOF rows by sample ID.
pub fn execute_nested_selection_on_folds(
    request: &NestedSelectionRequest,
    outer: FoldSet,
    registry: &ControllerRegistry,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    metrics: &dyn NestedSelectionMetrics,
) -> Result<NestedSelectionOutcome> {
    execute_nested_selection_with_scopes(
        request,
        outer,
        &BTreeMap::new(),
        None,
        registry,
        controllers,
        provider,
        metrics,
    )
    .map(ResponseSelection::into_single_response)
}

#[allow(clippy::too_many_arguments)]
fn execute_nested_selection_with_scopes(
    request: &NestedSelectionRequest,
    outer: FoldSet,
    scope_overrides: &BTreeMap<FoldId, NestedStackScope>,
    response_names: Option<&[String]>,
    registry: &ControllerRegistry,
    controllers: &RuntimeControllerRegistry,
    provider: &dyn RuntimeDataProvider,
    metrics: &dyn NestedSelectionMetrics,
) -> Result<ResponseSelection> {
    request.validate()?;
    validate_selection_fold_set(request, &outer)?;
    let inner_spec = NestedCvSpec::GroupKFold(request.inner.clone());
    // Every inner fold set is built and validated before any controller call.
    let nested = outer
        .folds
        .iter()
        .map(|fold| match scope_overrides.get(&fold.fold_id) {
            Some(scope) => Ok(scope.folds.clone()),
            None => outer.nested_fold_set(&inner_spec, fold),
        })
        .collect::<Result<Vec<_>>>()?;
    let mut scopes = Vec::new();
    let mut oof = Vec::new();
    let mut n_fits = 0;
    for (fold, nested) in outer.folds.iter().zip(nested) {
        nested.validate_for_outer(fold)?;
        let scoped_request = scope_overrides
            .get(&fold.fold_id)
            .and_then(|scope| scope.candidates.get(&request.target_node))
            .map(|candidates| NestedSelectionRequest {
                candidates: candidates.clone(),
                ..request.clone()
            });
        let request = scoped_request.as_ref().unwrap_or(request);
        let selection = select_on_folds(
            request,
            &nested.inner_fold_set,
            &fold.fold_id,
            response_names,
            registry,
            controllers,
            provider,
            metrics,
        )?;
        let FitOnlySelectionOutcome {
            candidates,
            decision,
            n_fits: inner_fits,
        } = selection;
        n_fits += inner_fits;
        let winner = request
            .candidates
            .iter()
            .find(|c| c.candidate_id == decision.selected_candidate_id)
            .expect("selected candidate is declared");
        // The selected candidate is fitted once on the outer training pool and
        // predicts only that fold's validation rows.
        let evaluation = FoldSet {
            id: format!("{}.{}.evaluation", outer.id, fold.fold_id),
            sample_ids: outer.sample_ids.clone(),
            folds: vec![FoldAssignment {
                fold_id: fold.fold_id.clone(),
                train_sample_ids: fold.train_sample_ids.clone(),
                validation_sample_ids: fold.validation_sample_ids.clone(),
                metadata: BTreeMap::new(),
            }],
            sample_groups: outer.sample_groups.clone(),
            partition_mode: FoldPartitionMode::Resampled,
            train_exclusion: outer.train_exclusion,
            target_missing_sample_ids: outer.target_missing_sample_ids.clone(),
        };
        let scope = format!(
            "outer fold `{}` selected candidate `{}`",
            fold.fold_id, winner.candidate_id
        );
        let rows = request
            .plan(winner, evaluation, registry)
            .and_then(|plan| {
                fit_cv(
                    request,
                    &plan,
                    controllers,
                    provider,
                    &format!("run:{}:{}:selected", request.id, fold.fold_id),
                    response_names,
                )
            })
            .map_err(|e| in_scope(e, &scope))?;
        n_fits += rows.n_fits;
        let validation = fold.validation_sample_ids.iter().collect::<BTreeSet<_>>();
        if rows.predictions.keys().collect::<BTreeSet<_>>() != validation
            || rows.predictions.values().any(|(id, _)| id != &fold.fold_id)
        {
            return Err(invalid(format!(
                "outer predictions of `{}` must cover exactly its validation rows",
                fold.fold_id
            )));
        }
        for (id, (_, prediction)) in rows.predictions {
            let targets = rows
                .targets
                .get(&id)
                .ok_or_else(|| invalid(format!("validation sample `{id}` has no target")))?
                .clone();
            oof.push(NestedResponseOofRow {
                sample_id: id,
                outer_fold_id: fold.fold_id.clone(),
                selected_candidate_id: winner.candidate_id.clone(),
                targets,
                predictions: prediction,
            });
        }
        scopes.push(NestedSelectionScope {
            outer_fold_id: fold.fold_id.clone(),
            inner_fold_set: nested,
            candidates,
            decision,
        });
    }
    oof.sort_by(|a, b| a.sample_id.cmp(&b.sample_id));
    if oof.len() != outer.sample_ids.len()
        || oof.iter().map(|r| &r.sample_id).collect::<BTreeSet<_>>()
            != outer.sample_ids.iter().collect()
    {
        return Err(invalid("outer OOF must validate every sample exactly once"));
    }
    let model_metrics = [
        RegressionMetricKind::Mse,
        RegressionMetricKind::Rmse,
        RegressionMetricKind::Mae,
    ]
    .into_iter()
    .map(|kind| {
        Ok((
            kind.name().to_string(),
            score(
                metrics,
                kind,
                oof.iter().flat_map(|row| {
                    row.targets
                        .iter()
                        .copied()
                        .zip(row.predictions.iter().copied())
                }),
            )?,
        ))
    })
    .collect::<Result<BTreeMap<_, _>>>()?;
    Ok(ResponseSelection {
        folds: outer,
        scopes,
        oof,
        model_metrics,
        n_fits,
    })
}

#[cfg(all(test, feature = "methods-optimizer-local"))]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    use serde_json::json;

    use super::*;
    use crate::controller_adapter::derive_host_controller_registry;
    use crate::data::{DataBinding, ExternalDataPlanEnvelope};
    use crate::hpo::MethodsRuntime;
    use crate::methods_estimator::{
        methods_estimator_host_controller_specs, register_methods_estimator_controllers,
    };
    use crate::runtime::{
        DataMaterializationRequest, DataViewRequest, HandleKind, HandleRef, MethodsPlsData,
        MethodsPlsDataRequest, MethodsPlsDataset, MethodsPlsMatrix,
    };
    use crate::training::TrainingDataIdentity;
    use crate::ControllerId;

    const ENVELOPE: &str =
        include_str!("../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json");

    fn runtime() -> MethodsRuntime {
        let library = std::env::var_os("N4M_LIBRARY_PATH")
            .expect("native Methods tests require N4M_LIBRARY_PATH");
        MethodsRuntime::configure(library).unwrap()
    }

    fn sample(index: usize) -> SampleId {
        SampleId::new(format!("sample:{index:02}")).unwrap()
    }

    /// Fold, fit sample IDs and prediction sample IDs of one requested view.
    type View = (Option<FoldId>, Vec<SampleId>, Vec<SampleId>);

    /// Provider-owned rows; every requested view is recorded.
    struct Provider {
        rows: BTreeMap<SampleId, (Vec<f64>, f64)>,
        /// A sample whose reference is transported as 0 with a false mask.
        masked: Option<SampleId>,
        /// Coordinator relations attested for the binding, if any.
        relations: Option<crate::SampleRelationSet>,
        views: Mutex<Vec<View>>,
        next: AtomicU64,
    }

    impl Provider {
        fn dataset(&self, ids: &[SampleId]) -> MethodsPlsDataset {
            let rows = ids.iter().map(|id| &self.rows[id]).collect::<Vec<_>>();
            let masks = self
                .masked
                .as_ref()
                .map(|masked| ids.iter().map(|id| vec![id != masked]).collect::<Vec<_>>());
            MethodsPlsDataset {
                y_validity_masks: masks,
                sample_ids: ids.to_vec(),
                x: MethodsPlsMatrix {
                    values: rows.iter().flat_map(|(x, _)| x.clone()).collect(),
                    rows: rows.len(),
                    cols: rows[0].0.len(),
                },
                y: Some(MethodsPlsMatrix {
                    values: ids
                        .iter()
                        .zip(&rows)
                        .map(|(id, (_, y))| {
                            if Some(id) == self.masked.as_ref() {
                                0.0
                            } else {
                                *y
                            }
                        })
                        .collect(),
                    rows: rows.len(),
                    cols: 1,
                }),
                target_names: vec!["y".into()],
            }
        }
    }

    impl RuntimeDataProvider for Provider {
        fn materialize(&self, _: &DataMaterializationRequest) -> Result<HandleRef> {
            Ok(HandleRef {
                handle: self.next.fetch_add(1, Ordering::SeqCst) + 1,
                kind: HandleKind::Data,
                owner_controller: ControllerId::new("controller:data.provider")?,
            })
        }

        fn make_view(&self, _: &DataViewRequest) -> Result<HandleRef> {
            Ok(HandleRef {
                handle: self.next.fetch_add(1, Ordering::SeqCst) + 1,
                kind: HandleKind::DataView,
                owner_controller: ControllerId::new("controller:data.provider")?,
            })
        }

        fn training_data_identity(
            &self,
            binding: &DataBinding,
        ) -> Result<Option<TrainingDataIdentity>> {
            let mut identity = TrainingDataIdentity {
                requirement_key: crate::data::data_binding_requirement_key(
                    &binding.node_id,
                    &binding.input_name,
                ),
                schema_fingerprint: "a".repeat(64),
                plan_fingerprint: "b".repeat(64),
                relation_fingerprint: "c".repeat(64),
                data_content_fingerprint: "d".repeat(64),
                target_content_fingerprint: "e".repeat(64),
                identity_fingerprint: String::new(),
            };
            identity.identity_fingerprint = identity.compute_fingerprint()?;
            Ok(Some(identity))
        }

        fn methods_pls_capability(&self) -> Result<()> {
            Ok(())
        }

        fn coordinator_relations(
            &self,
            _binding: &DataBinding,
        ) -> Result<Option<crate::SampleRelationSet>> {
            Ok(self.relations.clone())
        }

        fn methods_pls_data(&self, request: &MethodsPlsDataRequest) -> Result<MethodsPlsData> {
            let fit = request.fit_view.sample_ids.clone().unwrap();
            let predict = request
                .prediction_view
                .as_ref()
                .and_then(|v| v.sample_ids.clone())
                .unwrap_or_default();
            self.views.lock().unwrap().push((
                request.fold_id.clone(),
                fit.clone(),
                predict.clone(),
            ));
            Ok(MethodsPlsData {
                fit: self.dataset(&fit),
                prediction: (!predict.is_empty()).then(|| self.dataset(&predict)),
            })
        }
    }

    /// 30 samples in 10 groups of 3, two latent directions plus small noise.
    fn provider(shift_samples: &[usize]) -> Provider {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let rows = (0..30)
            .map(|i| {
                let (a, b) = (next(), next());
                let x = (0..6)
                    .map(|j| a * (j as f64 + 1.0) + b * (6.0 - j as f64) + 0.01 * next())
                    .collect::<Vec<_>>();
                let mut y = 2.0 * a - b + 0.01 * next();
                if shift_samples.contains(&i) {
                    y += 100.0;
                }
                (sample(i), (x, y))
            })
            .collect();
        Provider {
            rows,
            masked: None,
            relations: None,
            views: Mutex::default(),
            next: AtomicU64::new(0),
        }
    }

    fn request() -> NestedSelectionRequest {
        let envelope: ExternalDataPlanEnvelope = serde_json::from_str(ENVELOPE).unwrap();
        let graph: GraphSpec = serde_json::from_value(json!({
            "id": "graph:probe", "interface": {"inputs": [], "outputs": []},
            "nodes": [{
                "id": "model:probe", "kind": "model",
                "operator": "n4m:models.pls.pls_regression",
                "params": {"method_id": "models.pls.pls_regression", "center_x": true,
                           "scale_x": false, "center_y": true, "scale_y": false},
                "ports": {
                    "inputs": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}],
                    "outputs": [{"name": "y_hat", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]
                },
                "metadata": {}, "seed_label": null
            }],
            "edges": [], "search_space_fingerprint": null, "metadata": {}
        }))
        .unwrap();
        let campaign: CampaignSpec = serde_json::from_value(json!({
            "id": "campaign:probe", "root_seed": 7,
            "data_bindings": {"model:probe": [{
                "node_id": "model:probe", "input_name": "x", "request_id": "probe-x",
                "schema_fingerprint": envelope.schema_fingerprint,
                "plan_fingerprint": envelope.plan_fingerprint,
                "relation_fingerprint": envelope.relation_fingerprint,
                "output_representation": "tabular_numeric", "feature_set_id": "x",
                "source_ids": ["nir"], "require_relations": false
            }]}
        }))
        .unwrap();
        NestedSelectionRequest {
            id: "probe".into(),
            graph,
            campaign,
            target_node: NodeId::new("model:probe").unwrap(),
            candidates: (1..=3)
                .map(|k| NestedSelectionCandidate {
                    candidate_id: format!("n_components:{k:03}"),
                    params: BTreeMap::from([("n_components".into(), json!(k))]),
                })
                .collect(),
            sample_groups: (0..30)
                .map(|i| (sample(i), GroupId::new(format!("group:{}", i / 3)).unwrap()))
                .collect(),
            target_missing_sample_ids: BTreeSet::new(),
            outer: GroupKFoldSpec { n_splits: 5 },
            inner: GroupKFoldSpec { n_splits: 3 },
            selection_metric: RegressionMetricKind::Rmse,
        }
    }

    fn run(provider: &Provider) -> NestedSelectionOutcome {
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        execute_nested_selection(&request(), &registry, &controllers, provider).unwrap()
    }

    #[test]
    fn explicit_stack_branch_partition_and_full_fit_select_multiple_native_pls_parameters() {
        native_stack(false);
    }

    #[test]
    fn native_linear_stack_selects_two_affine_views_and_meta_strength() {
        native_stack(true);
    }

    fn native_stack(linear_ridge: bool) {
        let mut request = request();
        let data = provider(&[]);
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        let samples = request.sample_groups.keys().cloned().collect::<Vec<_>>();
        let mut folds = request
            .outer
            .split_with_target_missing(
                "declared-stack-folds",
                &samples,
                &request.sample_groups,
                &request.target_missing_sample_ids,
            )
            .unwrap();
        // This is a declared partition, not a row-order convention.
        folds.sample_ids.reverse();
        let mut ridge_request = request.clone();
        ridge_request.id = "probe-ridge".into();
        ridge_request.graph.nodes[0].operator =
            serde_json::from_value(json!("n4m:models.regularized.ridge")).unwrap();
        ridge_request.graph.nodes[0].params = BTreeMap::from([
            ("method_id".into(), json!("models.regularized.ridge")),
            ("center_x".into(), json!(true)),
            ("scale_x".into(), json!(false)),
            ("center_y".into(), json!(true)),
        ]);
        ridge_request.candidates = [0.03, 0.3, 3.0]
            .into_iter()
            .enumerate()
            .map(|(i, alpha)| NestedSelectionCandidate {
                candidate_id: format!("ridge:{i}"),
                params: BTreeMap::from([("alpha".into(), json!(alpha))]),
            })
            .collect();
        if linear_ridge {
            request.graph.nodes[0] = ridge_request.graph.nodes[0].clone();
            request.candidates = ridge_request.candidates.clone();
            let detrend_id = NodeId::new("transform:detrend").unwrap();
            request.graph.nodes.push(serde_json::from_value(json!({
                "id": detrend_id, "kind": "transform", "operator": "n4m:preprocessing.baselines.detrend",
                "params": {"method_id": "preprocessing.baselines.detrend", "polyorder": 1},
                "ports": {
                    "inputs": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"}],
                    "outputs": [{"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"}]
                }
            })).unwrap());
            request.graph.edges.push(serde_json::from_value(json!({
                "source": {"node_id": detrend_id, "port_name": "x_out"},
                "target": {"node_id": request.target_node, "port_name": "x"},
                "contract": {"kind": "data", "representation": "tabular_numeric", "requires_oof": false,
                    "requires_fold_alignment": true, "propagates_lineage": true}
            })).unwrap());
            let mut bindings = request
                .campaign
                .data_bindings
                .remove(&request.target_node)
                .unwrap();
            bindings[0].node_id = detrend_id.clone();
            request.campaign.data_bindings.insert(detrend_id, bindings);
        }
        let pls_id = request.target_node.clone();
        let ridge_id = NodeId::new("base:ridge").unwrap();
        ridge_request.target_node = ridge_id.clone();
        ridge_request.graph.nodes[0].id = ridge_id.clone();
        let mut bindings = ridge_request
            .campaign
            .data_bindings
            .remove(&pls_id)
            .unwrap();
        bindings[0].node_id = ridge_id.clone();
        ridge_request
            .campaign
            .data_bindings
            .insert(ridge_id.clone(), bindings);
        let scope_overrides: BTreeMap<_, _> = if linear_ridge {
            folds
                .folds
                .iter()
                .enumerate()
                .map(|(index, fold)| {
                    let folds = folds
                        .nested_fold_set(&NestedCvSpec::GroupKFold(request.inner.clone()), fold)
                        .unwrap();
                    let candidates = ridge_request
                        .candidates
                        .iter()
                        .map(|candidate| {
                            let mut candidate = candidate.clone();
                            let alpha = candidate.params["alpha"].as_f64().unwrap();
                            candidate
                                .params
                                .insert("alpha".into(), json!(alpha * (index + 1) as f64));
                            candidate
                        })
                        .collect();
                    (
                        fold.fold_id.clone(),
                        NestedStackScope {
                            folds,
                            candidates: BTreeMap::from([(ridge_id.clone(), candidates)]),
                        },
                    )
                })
                .collect()
        } else {
            BTreeMap::new()
        };
        let meta = NodeId::new("meta:ridge").unwrap();
        let stack_request = NestedStackSelectionRequest {
            meta_node: meta.clone(),
            target_name: "y".into(),
            scope_overrides: scope_overrides.clone(),
            full_fit_folds: BTreeMap::new(),
            outer_folds: folds.clone(),
            branches: vec![ridge_request.clone(), request.clone()],
        };
        if linear_ridge {
            let mut invalid = stack_request.clone();
            let scope = invalid.scope_overrides.values_mut().next().unwrap();
            scope.folds.parent_outer_fold_id = FoldId::new("unrelated-parent").unwrap();
            let error = execute_nested_stack_selection(
                &invalid,
                &registry,
                &controllers,
                &data,
                &BuiltinNestedSelectionMetrics,
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("does not match outer fold"),
                "{error}"
            );
        }
        let result = execute_nested_stack_selection(
            &stack_request,
            &registry,
            &controllers,
            &data,
            &BuiltinNestedSelectionMetrics,
        )
        .unwrap();
        let outcome = &result.branches[&pls_id].outer;
        let ridge_outcome = &result.branches[&ridge_id].outer;
        let expected = &result.calibration;
        assert_eq!(outcome.outer_fold_set, folds);
        assert!(outcome
            .oof
            .windows(2)
            .all(|rows| rows[0].sample_id < rows[1].sample_id));
        for scope in &outcome.scopes {
            let outer = folds
                .folds
                .iter()
                .find(|f| f.fold_id == scope.outer_fold_id)
                .unwrap();
            scope.inner_fold_set.validate_for_outer(outer).unwrap();
            assert_eq!(scope.candidates.len(), request.candidates.len());
        }
        assert_eq!(expected.features.sample_ids, folds.sample_ids);
        assert_eq!(
            expected.features.columns,
            ["base:ridge__y", "model:probe__y"]
        );
        for (i, id) in folds.sample_ids.iter().enumerate() {
            let pls_row = outcome.oof.iter().find(|row| row.sample_id == *id).unwrap();
            let ridge_row = ridge_outcome
                .oof
                .iter()
                .find(|row| row.sample_id == *id)
                .unwrap();
            assert_eq!(
                expected.features.values[i],
                [ridge_row.prediction, pls_row.prediction]
            );
            assert_eq!(expected.targets.values[i], [pls_row.y_true]);
        }
        let mut wrong = ridge_outcome.clone();
        wrong.oof[0].outer_fold_id = FoldId::new("wrong_fold").unwrap();
        assert!(join_nested_selection_branches(
            meta,
            "y",
            &[(&ridge_id, &wrong), (&pls_id, outcome)],
            &folds.sample_ids,
        )
        .is_err());
        let full = &result.branches[&pls_id].full_fit;
        let ridge_full = &result.branches[&ridge_id].full_fit;
        assert_eq!(full.n_fits, folds.folds.len() * request.candidates.len());
        assert_eq!(
            ridge_full.n_fits,
            folds.folds.len() * ridge_request.candidates.len()
        );
        if !linear_ridge {
            assert_eq!(full.decision.selected_candidate_id, "n_components:003");
        }
        let context = n4m::Context::new().unwrap();
        let fit_native = |selection: &NestedSelectionRequest,
                          selected: &FitOnlySelectionOutcome| {
            let model_id = selection.graph.nodes[0].params["method_id"]
                .as_str()
                .unwrap();
            let candidate = selection
                .candidates
                .iter()
                .find(|candidate| candidate.candidate_id == selected.decision.selected_candidate_id)
                .unwrap();
            let mut params = n4m::roles::Params::new(&context, model_id).unwrap();
            for (name, value) in selection.graph.nodes[0]
                .params
                .iter()
                .filter(|(name, _)| name.as_str() != "method_id")
                .chain(candidate.params.iter())
            {
                let value = if let Some(value) = value.as_bool() {
                    n4m::roles::ParamValue::Bool(value)
                } else if let Some(value) = value.as_i64() {
                    n4m::roles::ParamValue::Int(value)
                } else {
                    n4m::roles::ParamValue::Double(value.as_f64().unwrap())
                };
                params.set(name, &value).unwrap();
            }
            let mut steps = Vec::new();
            if selection.graph.nodes.len() > 1 {
                steps.push(("preprocessing.baselines.detrend", None));
            }
            steps.push((model_id, Some(&params)));
            let mut model = n4m::roles::RolePipeline::new(&context, &steps).unwrap();
            let n_rows = folds.sample_ids.len();
            let spectra = folds
                .sample_ids
                .iter()
                .flat_map(|id| data.rows[id].0.iter().copied())
                .collect::<Vec<_>>();
            let targets = folds
                .sample_ids
                .iter()
                .map(|id| data.rows[id].1)
                .collect::<Vec<_>>();
            let x = n4m::MatrixRef::row_major(&spectra, n_rows, 6).unwrap();
            let y = n4m::MatrixRef::row_major(&targets, n_rows, 1).unwrap();
            model
                .fit(&context, &n4m::roles::FitInputs::new(x).y(y))
                .unwrap();
            model
        };
        let pls = fit_native(&request, full);
        let ridge = fit_native(&ridge_request, ridge_full);
        let mut meta_alpha = 0.01;
        let mut meta_selection = None;
        if linear_ridge {
            let mut meta_request = ridge_request.clone();
            meta_request.id = "probe-meta".into();
            meta_request.candidates = [0.001, 0.01, 0.1]
                .into_iter()
                .enumerate()
                .map(|(i, alpha)| NestedSelectionCandidate {
                    candidate_id: format!("meta:{i}"),
                    params: BTreeMap::from([("alpha".into(), json!(alpha))]),
                })
                .collect();
            let meta_data = Provider {
                rows: expected
                    .features
                    .sample_ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| {
                        (
                            id.clone(),
                            (
                                expected.features.values[i].clone(),
                                expected.targets.values[i][0],
                            ),
                        )
                    })
                    .collect(),
                masked: None,
                relations: None,
                views: Mutex::default(),
                next: AtomicU64::new(0),
            };
            let selected = select_parameters_for_full_fit(
                &meta_request,
                &folds,
                &registry,
                &controllers,
                &meta_data,
                &BuiltinNestedSelectionMetrics,
            )
            .unwrap();
            meta_alpha = meta_request
                .candidates
                .iter()
                .find(|candidate| candidate.candidate_id == selected.decision.selected_candidate_id)
                .unwrap()
                .params["alpha"]
                .as_f64()
                .unwrap();
            meta_selection = Some(selected.decision);
        }
        let mut meta_params =
            n4m::roles::Params::new(&context, "models.regularized.ridge").unwrap();
        meta_params
            .set("alpha", &n4m::roles::ParamValue::Double(meta_alpha))
            .unwrap();
        meta_params
            .set("scale_x", &n4m::roles::ParamValue::Bool(false))
            .unwrap();
        let mut meta =
            n4m::roles::Estimator::new(&context, "models.regularized.ridge", Some(&meta_params))
                .unwrap();
        let oof = expected
            .features
            .values
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let target = expected
            .targets
            .values
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let oof = n4m::MatrixRef::row_major(&oof, folds.sample_ids.len(), 2).unwrap();
        let target = n4m::MatrixRef::row_major(&target, folds.sample_ids.len(), 1).unwrap();
        meta.fit(&context, &n4m::roles::FitInputs::new(oof).y(target))
            .unwrap();
        let raw_query = [0.2, 0.1, 0.3, 0.5, 0.9, 1.2, -0.5, 0.4, 0.8, 1.1, 1.2, 1.6];
        let query = n4m::MatrixRef::row_major(&raw_query, 2, 6).unwrap();
        let left = pls.predict(&context, query, None).unwrap();
        let right = ridge.predict(&context, query, None).unwrap();
        let meta_query = [right.data[0], left.data[0], right.data[1], left.data[1]];
        let meta_query = n4m::MatrixRef::row_major(&meta_query, 2, 2).unwrap();
        let prediction = meta.predict(&context, meta_query).unwrap();
        assert_eq!((prediction.rows, prediction.cols), (2, 1));
        assert!(prediction.data.iter().all(|value| value.is_finite()));
        let mut evidence = serde_json::json!({
            "calibration": expected,
            "folds": folds,
            "pls_scopes": outcome.scopes,
            "ridge_scopes": ridge_outcome.scopes,
            "pls_final": full.decision,
            "ridge_final": ridge_full.decision,
            "q_raw": raw_query,
            "q_prediction": prediction.data,
            "x_train": folds.sample_ids.iter().map(|id| &data.rows[id].0).collect::<Vec<_>>(),
        });
        if linear_ridge {
            evidence["model"] = json!("linear_ridge_stack");
            let scope = evidence
                .as_object_mut()
                .unwrap()
                .remove("pls_scopes")
                .unwrap();
            let decision = evidence
                .as_object_mut()
                .unwrap()
                .remove("pls_final")
                .unwrap();
            evidence["detrend_scopes"] = scope;
            evidence["detrend_final"] = decision;
            evidence["meta_selection"] = json!(meta_selection);
            evidence["ridge_scope_candidates"] = json!(scope_overrides
                .iter()
                .map(|(id, scope)| { (id, &scope.candidates[&ridge_id]) })
                .collect::<BTreeMap<_, _>>());
        }
        println!("STACK_PORTABLE_NATIVE {evidence}");
        let mut unrelated = folds.clone();
        unrelated.sample_groups = BTreeMap::new();
        assert!(select_parameters_for_full_fit(
            &request,
            &unrelated,
            &registry,
            &controllers,
            &data,
            &BuiltinNestedSelectionMetrics,
        )
        .is_err());
    }

    #[test]
    fn nested_selection_owns_grouped_loops_without_leaking_outer_rows() {
        let provider = provider(&[]);
        let outcome = run(&provider);
        assert_eq!(outcome.scopes.len(), 5);
        assert_eq!(outcome.oof.len(), 30);
        // 5 outer folds x (3 candidates x 3 inner folds + 1 selected fit).
        assert_eq!(outcome.n_fits, 50);
        let groups = &request().sample_groups;
        for fold in &outcome.outer_fold_set.folds {
            let validation_groups = fold
                .validation_sample_ids
                .iter()
                .map(|id| &groups[id])
                .collect::<BTreeSet<_>>();
            assert!(fold
                .train_sample_ids
                .iter()
                .all(|id| !validation_groups.contains(&groups[id])));
        }
        for (fold_id, fit, predict) in provider.views.lock().unwrap().iter() {
            let fold_id = fold_id.as_ref().unwrap();
            assert!(fit.iter().all(|id| !predict.contains(id)));
            if let Some((outer, _)) = fold_id.as_str().split_once(".inner.") {
                let outer = outcome
                    .outer_fold_set
                    .folds
                    .iter()
                    .find(|f| f.fold_id.as_str() == outer)
                    .unwrap();
                assert!(fit
                    .iter()
                    .chain(predict)
                    .all(|id| outer.train_sample_ids.contains(id)));
            }
        }
        for (scope, fold) in outcome.scopes.iter().zip(&outcome.outer_fold_set.folds) {
            assert_eq!(scope.outer_fold_id, fold.fold_id);
            for row in outcome
                .oof
                .iter()
                .filter(|r| r.outer_fold_id == fold.fold_id)
            {
                assert_eq!(row.y_true, provider.rows[&row.sample_id].1);
            }
            // Two latent directions: one component is not enough.
            assert_ne!(scope.decision.selected_candidate_id, "n_components:001");
        }
        assert!(outcome.model_metrics["rmse"] < 0.05);
    }

    #[test]
    fn derived_selection_folds_take_their_groups_from_the_relations() {
        let groups = request().sample_groups;
        let relations = |moved: Option<usize>| crate::SampleRelationSet {
            records: groups
                .iter()
                .enumerate()
                .map(|(index, (id, group))| {
                    let mut record = crate::SampleRelation::new(
                        crate::ObservationId::new(format!("obs:{index:02}")).unwrap(),
                        id.clone(),
                    );
                    record.group_id = Some(if moved == Some(index) {
                        GroupId::new("group:moved").unwrap()
                    } else {
                        group.clone()
                    });
                    record
                })
                .collect(),
        };
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();

        let mut agreeing = provider(&[]);
        agreeing.relations = Some(relations(None));
        execute_nested_selection(&request(), &registry, &controllers, &agreeing).unwrap();

        // The declared groups disagree with the attested relation group of
        // one sample: every derived FoldSet is refused before any fit.
        let mut disagreeing = provider(&[]);
        disagreeing.relations = Some(relations(Some(4)));
        let error = execute_nested_selection(&request(), &registry, &controllers, &disagreeing)
            .expect_err("derived folds must follow the relation groups");
        assert!(error.to_string().contains("in relations but"), "{error}");
        assert!(disagreeing.views.lock().unwrap().is_empty());
    }

    /// Delegates to one native registration (whose controllers share their
    /// feature store) and records every node result it returns.
    struct Recording {
        id: ControllerId,
        inner: std::sync::Arc<RuntimeControllerRegistry>,
        results: std::sync::Arc<Mutex<Vec<crate::runtime::NodeResult>>>,
    }

    impl Recording {
        fn inner(&self) -> &dyn crate::runtime::RuntimeController {
            self.inner.get(&self.id).unwrap()
        }

        fn record(
            &self,
            result: Result<crate::runtime::NodeResult>,
        ) -> Result<crate::runtime::NodeResult> {
            if let Ok(result) = &result {
                self.results.lock().unwrap().push(result.clone());
            }
            result
        }
    }

    impl crate::runtime::RuntimeController for Recording {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }

        fn invoke(&self, task: &crate::runtime::NodeTask) -> Result<crate::runtime::NodeResult> {
            self.record(self.inner().invoke(task))
        }

        fn retain_run_resources(
            &self,
            run_id: &crate::RunId,
        ) -> Result<Option<std::sync::Arc<dyn std::fmt::Debug + Send + Sync>>> {
            self.inner().retain_run_resources(run_id)
        }

        fn requires_refit_target(&self, node: &crate::NodePlan) -> Result<bool> {
            self.inner().requires_refit_target(node)
        }

        fn take_fitted_class_domain(
            &self,
            node_id: &NodeId,
            phase: crate::Phase,
            fold_id: Option<&FoldId>,
        ) -> Result<Option<Vec<i64>>> {
            self.inner()
                .take_fitted_class_domain(node_id, phase, fold_id)
        }

        fn invoke_with_data_provider_and_prediction_ports(
            &self,
            task: &crate::runtime::NodeTask,
            data_provider: &dyn RuntimeDataProvider,
            prediction_ports: &[String],
        ) -> Result<crate::runtime::NodeResult> {
            self.record(self.inner().invoke_with_data_provider_and_prediction_ports(
                task,
                data_provider,
                prediction_ports,
            ))
        }
    }

    #[test]
    fn mixup_parents_share_their_group_safe_fit_scope_in_nested_selection() {
        let mut request = request();
        let augmenter = NodeId::new("augmentation:mixup").unwrap();
        let mut graph = serde_json::to_value(&request.graph).unwrap();
        let mut model = graph["nodes"][0].clone();
        let mut mixup = model.clone();
        mixup["id"] = json!(augmenter);
        mixup["kind"] = json!("augmentation");
        mixup["operator"] = json!("n4m:augmentation.mixup.mixup");
        mixup["params"] = json!({"method_id": "augmentation.mixup.mixup", "alpha": 0.4, "seed": 3});
        mixup["ports"]["outputs"] = json!([{"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}]);
        model["ports"]["inputs"][0]["name"] = json!("x");
        graph["nodes"] = json!([mixup, model]);
        graph["edges"] = json!([{
            "source": {"node_id": augmenter, "port_name": "x_out"},
            "target": {"node_id": "model:probe", "port_name": "x"},
            "contract": {"kind": "data", "representation": "tabular_numeric", "requires_oof": false, "requires_fold_alignment": true, "propagates_lineage": true}
        }]);
        request.graph = serde_json::from_value(graph).unwrap();
        let mut binding = request
            .campaign
            .data_bindings
            .remove(&request.target_node)
            .unwrap();
        binding[0].node_id = augmenter.clone();
        request
            .campaign
            .data_bindings
            .insert(augmenter.clone(), binding);
        request.campaign.shape_plans.insert(
            augmenter.clone(),
            serde_json::from_value(json!({"node_id": augmenter,
                "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"}}))
            .unwrap(),
        );

        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut native = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut native, runtime).unwrap();
        let native = std::sync::Arc::new(native);
        let results = std::sync::Arc::new(Mutex::new(Vec::new()));
        let mut controllers = RuntimeControllerRegistry::new();
        for id in ["controller:n4m.augmenter", "controller:n4m.regressor"] {
            controllers
                .register(Box::new(Recording {
                    id: ControllerId::new(id).unwrap(),
                    inner: native.clone(),
                    results: results.clone(),
                }))
                .unwrap();
        }
        let provider = provider(&[]);
        let outcome =
            execute_nested_selection(&request, &registry, &controllers, &provider).unwrap();
        assert_eq!(outcome.oof.len(), 30);

        let groups = &request.sample_groups;
        let views = provider.views.lock().unwrap();
        let mut checked = 0;
        for result in results
            .lock()
            .unwrap()
            .iter()
            .filter(|r| r.node_id == augmenter)
        {
            let Some(crate::runtime::FitObservation::SampleAugmentation {
                mixing: Some(mixing),
                ..
            }) = &result.lineage.fit_observation
            else {
                panic!("missing Mixup lineage")
            };
            let fold_id = result.lineage.fold_id.as_ref().unwrap();
            let (_, fit, predict) = views
                .iter()
                .find(|(view_fold, _, _)| view_fold.as_ref() == Some(fold_id))
                .unwrap();
            let validation_groups = predict
                .iter()
                .map(|id| &groups[id])
                .collect::<BTreeSet<_>>();
            assert_eq!(mixing.len(), fit.len());
            for mix in mixing {
                // Origin and partner: the same fit scope, no validation group.
                assert!(fit.contains(&mix.partner), "{fold_id}");
                assert!(
                    !validation_groups.contains(&groups[&mix.partner]),
                    "{fold_id}"
                );
            }
            if let Some((outer, _)) = fold_id.as_str().split_once(".inner.") {
                let outer = outcome
                    .outer_fold_set
                    .folds
                    .iter()
                    .find(|f| f.fold_id.as_str() == outer)
                    .unwrap();
                assert!(mixing
                    .iter()
                    .all(|mix| outer.train_sample_ids.contains(&mix.partner)));
            }
            checked += 1;
        }
        // 5 outer folds x (3 candidates x 3 inner folds + 1 selected fit).
        assert_eq!(checked, 50);
    }

    #[test]
    fn outer_validation_targets_never_reach_their_inner_selection() {
        let base = run(&provider(&[]));
        let fold = &base.outer_fold_set.folds[0];
        let shifted = fold
            .validation_sample_ids
            .iter()
            .map(|id| id.as_str()[7..].parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        let changed = run(&provider(&shifted));
        assert_eq!(base.scopes[0].candidates, changed.scopes[0].candidates);
        assert_eq!(base.scopes[0].decision, changed.scopes[0].decision);
        let prediction = |o: &NestedSelectionOutcome, id: &SampleId| {
            o.oof
                .iter()
                .find(|r| &r.sample_id == id)
                .unwrap()
                .prediction
        };
        for id in &fold.validation_sample_ids {
            assert_eq!(prediction(&base, id), prediction(&changed, id));
        }
    }

    #[test]
    fn target_missing_samples_never_reach_nested_fits_or_outer_oof() {
        let provider = provider(&[]);
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        let mut request = request();
        let missing = BTreeSet::from([sample(4), sample(17)]);
        request.target_missing_sample_ids = missing.clone();
        let outcome =
            execute_nested_selection(&request, &registry, &controllers, &provider).unwrap();
        let declared = missing.iter().cloned().collect::<Vec<_>>();
        assert_eq!(outcome.outer_fold_set.target_missing_sample_ids, declared);
        assert_eq!(outcome.oof.len(), 28);
        assert!(outcome
            .oof
            .iter()
            .all(|row| !missing.contains(&row.sample_id)));
        for scope in &outcome.scopes {
            assert_eq!(
                scope
                    .inner_fold_set
                    .inner_fold_set
                    .target_missing_sample_ids,
                declared
            );
        }
        let views = provider.views.lock().unwrap();
        assert!(!views.is_empty());
        for (_, fit, predict) in views.iter() {
            assert!(fit.iter().chain(predict).all(|id| !missing.contains(id)));
        }
    }

    #[test]
    fn refuses_more_outer_folds_than_groups_before_any_fit() {
        let provider = provider(&[]);
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        let mut request = request();
        request.outer = GroupKFoldSpec { n_splits: 11 };
        assert!(execute_nested_selection(&request, &registry, &controllers, &provider).is_err());
        request.outer = GroupKFoldSpec { n_splits: 5 };
        request.inner = GroupKFoldSpec { n_splits: 9 };
        assert!(execute_nested_selection(&request, &registry, &controllers, &provider).is_err());
        assert!(provider.views.lock().unwrap().is_empty());
    }

    #[test]
    fn masked_references_are_refused_rather_than_read_as_values() {
        let mut provider = provider(&[]);
        provider.masked = Some(sample(4));
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        let error = execute_nested_selection(&request(), &registry, &controllers, &provider)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("unsupported for nested selection"),
            "{error}"
        );
        assert!(
            error.contains("outer fold `fold0` candidate `n_components:001`"),
            "{error}"
        );
    }

    /// Host metrics that count their calls and score every candidate alike.
    struct Constant(Mutex<usize>);

    impl NestedSelectionMetrics for Constant {
        fn regression_metric(
            &self,
            _: RegressionMetricKind,
            y_true: &[f64],
            y_pred: &[f64],
        ) -> Result<f64> {
            assert_eq!(y_true.len(), y_pred.len());
            *self.0.lock().unwrap() += 1;
            Ok(1.0)
        }
    }

    #[test]
    fn host_metrics_decide_while_dag_ml_keeps_the_tie_rule() {
        let provider = provider(&[]);
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        let metrics = Constant(Mutex::new(0));
        let outcome = execute_nested_selection_with_metrics(
            &request(),
            &registry,
            &controllers,
            &provider,
            &metrics,
        )
        .unwrap();
        // 5 outer folds x 3 candidates, then mse, rmse and mae of the OOF.
        assert_eq!(*metrics.0.lock().unwrap(), 5 * 3 + 3);
        for scope in &outcome.scopes {
            assert!(scope.candidates.iter().all(|c| c.score == 1.0));
            assert_eq!(scope.decision.selected_candidate_id, "n_components:001");
        }
        assert_eq!(outcome.model_metrics["rmse"], 1.0);
        // The default provider selects two components on the same data.
        let builtin = run(&provider);
        assert!(builtin
            .scopes
            .iter()
            .all(|s| s.decision.selected_candidate_id != "n_components:001"));
    }
}

#[cfg(test)]
mod retention_tests {
    use super::*;
    use crate::selection::{select_candidate_groups, MetricObjective};

    fn rmse_policy() -> SelectionPolicy {
        SelectionPolicy {
            id: "select:rmse".into(),
            metric: SelectionMetric {
                name: "rmse".into(),
                objective: MetricObjective::Minimize,
            },
            required_metric_level: None,
            require_finite: true,
            evaluation_scope: None,
            refit_slot_plan: None,
            requested_rank: None,
            stacking_fit_contract: None,
            reduction_id: None,
        }
    }

    fn candidate(id: &str, rmse: f64) -> CandidateScore {
        CandidateScore {
            candidate_id: id.into(),
            metrics: BTreeMap::from([("rmse".into(), rmse)]),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn ordered_ranked_retention_counts_overlap_before_deduplication() {
        let retained = retain_ranked_candidate_ids(&[
            CandidateRetentionGroup {
                ranked_ids: &["ridge:a", "pls:b", "ridge:c"],
                limit: 2,
            },
            CandidateRetentionGroup {
                ranked_ids: &["pls:b", "pls:d"],
                limit: 1,
            },
            CandidateRetentionGroup {
                ranked_ids: &["ridge:a", "ridge:a", "ridge:c"],
                limit: 5,
            },
            CandidateRetentionGroup {
                ranked_ids: &["audit:e"],
                limit: 0,
            },
        ])
        .unwrap();
        assert_eq!(retained.candidate_ids, ["ridge:a", "pls:b", "ridge:c"]);
        assert_eq!(
            retained.groups,
            [
                CandidateRetentionCount {
                    considered: 2,
                    added: 2
                },
                CandidateRetentionCount {
                    considered: 1,
                    added: 0
                },
                CandidateRetentionCount {
                    considered: 3,
                    added: 1
                },
                CandidateRetentionCount {
                    considered: 0,
                    added: 0
                },
            ]
        );
    }

    #[test]
    fn retains_the_overlapping_prefixes_of_grouped_selection() {
        let candidates = [
            candidate("ridge:a", 0.9),
            candidate("ridge:b", 1.0),
            candidate("pls:a", 1.0),
            candidate("pls:b", 1.1),
        ];
        let policy = rmse_policy();
        let global = select_candidate(&policy, &candidates).unwrap();
        let by_head = select_candidate_groups(
            &policy,
            &candidates,
            &BTreeMap::from([
                (
                    "pls".to_string(),
                    vec!["pls:a".to_string(), "pls:b".to_string()],
                ),
                (
                    "ridge".to_string(),
                    vec!["ridge:a".to_string(), "ridge:b".to_string()],
                ),
            ]),
        )
        .unwrap();
        let ranks = [&global, &by_head["pls"], &by_head["ridge"]].map(|decision| {
            decision
                .ranked_candidates
                .iter()
                .map(|row| row.candidate_id.as_str())
                .collect::<Vec<_>>()
        });
        let retained = retain_ranked_candidate_ids(&[
            CandidateRetentionGroup {
                ranked_ids: &ranks[0],
                limit: 2,
            },
            CandidateRetentionGroup {
                ranked_ids: &ranks[1],
                limit: 2,
            },
            CandidateRetentionGroup {
                ranked_ids: &ranks[2],
                limit: 1,
            },
        ])
        .unwrap();
        assert_eq!(retained.candidate_ids, ["ridge:a", "pls:a", "pls:b"]);
    }

    #[test]
    fn ordered_ranked_retention_refuses_empty_selected_candidate_identity() {
        assert!(retain_ranked_candidate_ids(&[CandidateRetentionGroup {
            ranked_ids: &["  "],
            limit: 1,
        }])
        .is_err());
    }
}
