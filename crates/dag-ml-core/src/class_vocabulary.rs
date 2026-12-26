//! Signed class identities, training scopes and prediction surfaces.
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    DagMlError, ExecutionPlan, NodeId, PredictionBlock, PredictionPartition, Result, SampleId,
};
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassVocabulary {
    pub schema_version: u32,
    pub class_labels: Vec<usize>,
    pub label_names: Vec<Value>,
}

fn refuse<T>(message: &str) -> Result<T> {
    Err(DagMlError::RuntimeValidation(message.into()))
}

impl ClassVocabulary {
    pub fn validate(&self) -> Result<()> {
        let count = self.class_labels.len();
        if self.schema_version != 1
            || !(1..=65_536).contains(&count)
            || self.class_labels != (0..count).collect::<Vec<_>>()
            || self.label_names.len() != count
        {
            return refuse("classification requires a complete ordered contiguous vocabulary");
        }
        let strings = self
            .label_names
            .iter()
            .all(|v| v.as_str().is_some_and(|s| s.len() <= 1_048_576));
        let integers = self.label_names.iter().all(|v| v.as_i64().is_some());
        if (!strings && !integers)
            || self.label_names.windows(2).any(|pair| {
                if strings {
                    pair[0].as_str() >= pair[1].as_str()
                } else {
                    pair[0].as_i64() >= pair[1].as_i64()
                }
            })
        {
            return refuse("class names must be sorted unique homogeneous strings or int64 values");
        }
        Ok(())
    }

    pub fn probability_names(&self) -> Vec<String> {
        self.class_labels
            .iter()
            .map(|id| format!("class:{id}"))
            .collect()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClassificationTargets {
    schema_version: u32,
    class_labels: Vec<usize>,
    label_names: Vec<Value>,
    sample_labels: BTreeMap<SampleId, usize>,
}

impl ClassificationTargets {
    fn vocabulary(&self) -> ClassVocabulary {
        ClassVocabulary {
            schema_version: self.schema_version,
            class_labels: self.class_labels.clone(),
            label_names: self.label_names.clone(),
        }
    }
}

/// A top-level classification declaration binds the operator to its vocabulary.
pub fn operator_classification(operator: &Value) -> Result<Option<ClassVocabulary>> {
    let Some(value) = operator.get("classification") else {
        return Ok(None);
    };
    let vocabulary: ClassVocabulary = serde_json::from_value(value.clone())?;
    vocabulary.validate()?;
    Ok(Some(vocabulary))
}

pub(crate) fn classification_for_node(
    plan: &ExecutionPlan,
    node: &NodeId,
) -> Result<Option<ClassVocabulary>> {
    plan.graph_plan
        .graph
        .nodes
        .iter()
        .find(|n| &n.id == node)
        .and_then(|n| n.operator.as_ref())
        .map(operator_classification)
        .transpose()
        .map(Option::flatten)
}

/// Every row scope used to train this node, including nested and refit OOF fits.
pub fn classification_training_scopes<'a>(
    folds: &'a crate::FoldSet,
    nested: &'a [crate::runtime::NestedStackingCampaignPlan],
    node: &NodeId,
) -> Vec<&'a [SampleId]> {
    let mut scopes = vec![folds.sample_ids.as_slice()];
    scopes.extend(
        folds
            .folds
            .iter()
            .map(|fold| fold.train_sample_ids.as_slice()),
    );
    for campaign in nested
        .iter()
        .filter(|campaign| campaign.base_node_ids.contains(node))
    {
        for outer in &campaign.outer_scopes {
            scopes.extend(
                outer
                    .inner
                    .inner_fold_set
                    .folds
                    .iter()
                    .map(|fold| fold.train_sample_ids.as_slice()),
            );
        }
        if let Some(refit) = &campaign.refit_fold_set {
            scopes.extend(
                refit
                    .folds
                    .iter()
                    .map(|fold| fold.train_sample_ids.as_slice()),
            );
        }
    }

    scopes
}

/// Validate class targets and coverage before any training data is accessed.
pub fn validate_class_vocabulary_plan(plan: &ExecutionPlan) -> Result<()> {
    let mut classifiers = Vec::new();
    for node in &plan.graph_plan.graph.nodes {
        if let Some(operator) = &node.operator {
            if let Some(vocabulary) = operator_classification(operator)? {
                classifiers.push((&node.id, vocabulary));
            }
        }
    }
    let evidence = plan.graph_plan.graph.metadata.get("classification_targets");
    if classifiers.is_empty() {
        if evidence.is_some() {
            return refuse("classification targets require active classifiers");
        }
        return Ok(());
    }
    let targets: ClassificationTargets =
        serde_json::from_value(evidence.cloned().ok_or_else(|| {
            DagMlError::RuntimeValidation("classifiers require train-only class targets".into())
        })?)?;
    let vocabulary = targets.vocabulary();
    vocabulary.validate()?;
    let folds = plan.fold_set.as_ref().ok_or_else(|| {
        DagMlError::RuntimeValidation("classification requires grouped folds".into())
    })?;
    if folds.sample_groups.keys().collect::<BTreeSet<_>>()
        != folds.sample_ids.iter().collect::<BTreeSet<_>>()
        || targets.sample_labels.keys().collect::<BTreeSet<_>>()
            != folds.sample_ids.iter().collect::<BTreeSet<_>>()
        || targets
            .sample_labels
            .values()
            .any(|id| !vocabulary.class_labels.contains(id))
    {
        return refuse("classification target evidence must exactly cover the signed Train universe, never Test");
    }
    let nested = crate::runtime::nested_stacking_campaign_plans(plan)?;

    for (node, declared) in classifiers {
        if declared != vocabulary {
            return refuse("classifier vocabulary differs from signed train-only targets");
        }

        for samples in classification_training_scopes(folds, &nested, node) {
            let classes = samples
                .iter()
                .filter_map(|sample| targets.sample_labels.get(sample))
                .copied()
                .collect::<BTreeSet<_>>();
            if classes != vocabulary.class_labels.iter().copied().collect() {
                return refuse("classifier training scope is missing a declared class");
            }
        }
    }
    Ok(())
}

/// A complete distribution, from an estimator or as a mean of such rows.
///
/// Its sum may miss one by `sqrt(f32::EPSILON)`. Above it, the log loss of
/// scikit-learn warns about `f32` probabilities. A mean of `f32` rows, for
/// example over folds, keeps their distance to one and is no longer an exact
/// `f32` value, so one limit applies to every row. Rows are never normalized.
pub(crate) fn valid_probability_row(row: &[f64], class_count: usize) -> bool {
    row.len() == class_count
        && row.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p))
        && (row.iter().sum::<f64>() - 1.0).abs() <= probability_sum_tolerance()
}

pub(crate) fn probability_sum_tolerance() -> f64 {
    f64::from(f32::EPSILON).sqrt()
}

/// Check the declared class domain, order and prediction surface of a classifier.
pub fn validate_classification_block(plan: &ExecutionPlan, block: &PredictionBlock) -> Result<()> {
    let Some(vocabulary) = classification_for_node(plan, &block.producer_node)? else {
        return Ok(());
    };
    block.validate_shape()?;
    match block.producer_port.as_deref() {
        Some("y_hat") if block.target_names == ["y"] => {
            if block.values.iter().any(|row| row.len() != 1 || row[0].fract() != 0.0 || row[0] < 0.0 || row[0] >= vocabulary.class_labels.len() as f64) {
                return refuse("class-label output is outside its signed vocabulary");
            }
        }
        Some("probabilities") if block.target_names == vocabulary.probability_names() => {
            if block
                .values
                .iter()
                .any(|row| !valid_probability_row(row, vocabulary.class_labels.len()))
            {
                return refuse("signed class probability columns require complete normalized distributions");
            }
        }
        _ => return refuse("classifier prediction port or ordered class-column identity differs from its signed declaration"),
    }
    Ok(())
}

/// Validate complete paired label/distribution surfaces before persistence or OOF joins.
pub(crate) fn validate_classification_result(
    plan: &ExecutionPlan,
    task: &crate::NodeTask,
    result: &crate::NodeResult,
) -> Result<()> {
    let Some(vocabulary) = classification_for_node(plan, &result.node_id)? else {
        return Ok(());
    };
    let targets: ClassificationTargets =
        serde_json::from_value(plan.graph_plan.graph.metadata["classification_targets"].clone())?;
    for target in &result.regression_targets {
        target.validate_shape()?;
        if target.target_names != ["y"]
            || target.level != crate::PredictionLevel::Sample
            || target.validity_masks.is_some()
        {
            return refuse("classifier targets require complete observed sample-level class IDs");
        }
        for (unit, values) in target.unit_ids.iter().zip(&target.values) {
            let crate::PredictionUnitId::Sample(sample) = unit else {
                return refuse("classifier target unit must be a sample");
            };
            if values.len() != 1
                || !values[0].is_finite()
                || values[0].fract() != 0.0
                || values[0] < 0.0
                || values[0] >= vocabulary.class_labels.len() as f64
                || targets
                    .sample_labels
                    .get(sample)
                    .is_some_and(|signed| values[0] != *signed as f64)
                || !result.predictions.iter().any(|block| {
                    block.producer_port.as_deref() == Some("y_hat")
                        && block.sample_ids.contains(sample)
                })
            {
                return refuse("classifier target differs from signed training label or genuine prediction scope");
            }
        }
    }
    if result.predictions.is_empty() {
        let meta = plan
            .graph_plan
            .graph
            .edges
            .iter()
            .any(|edge| edge.target.node_id == result.node_id && edge.contract.requires_oof);
        if task.phase != crate::Phase::Refit
            || !meta
            || result.artifacts.len() != 1
            || !result.classification_probabilities.is_empty()
            || !result.regression_targets.is_empty()
        {
            return refuse(
                "only a selected OOF classifier REFIT may have an artifact-only surface",
            );
        }
        return Ok(());
    }
    let mut matched_evidence = 0;
    for block in &result.predictions {
        validate_classification_block(plan, block)?;
        if block.producer_port.as_deref() != Some("y_hat") {
            continue;
        }
        let paired = result
            .predictions
            .iter()
            .filter(|p| {
                p.producer_node == block.producer_node
                    && p.producer_port.as_deref() == Some("probabilities")
                    && p.partition == block.partition
                    && p.fold_id == block.fold_id
            })
            .collect::<Vec<_>>();
        if paired.len() != 1 || paired[0].sample_ids != block.sample_ids {
            return refuse(
                "classifier labels need one distribution with exact ordered sample scope",
            );
        }
        let evidence = result
            .classification_probabilities
            .iter()
            .filter(|p| {
                p.producer_node == block.producer_node
                    && p.producer_port == block.producer_port
                    && p.partition == block.partition
                    && p.fold_id == block.fold_id
            })
            .collect::<Vec<_>>();
        let marked = evidence.iter().any(|p| p.point_is_class_label);
        // PREDICT has no score evidence requirement. A hard decision that
        // differs from argmax still needs an exact distribution attestation.
        let requires_evidence = matches!(
            block.partition,
            PredictionPartition::Validation | PredictionPartition::Test
        ) && task.phase != crate::Phase::Predict;
        if (!evidence.is_empty() || requires_evidence)
            && (evidence.len() != 1
                || evidence[0].sample_ids != block.sample_ids
                || evidence[0].class_labels
                    != vocabulary
                        .class_labels
                        .iter()
                        .map(|id| *id as f64)
                        .collect::<Vec<_>>()
                || evidence[0].values != paired[0].values)
        {
            return refuse(
                "class score evidence must exactly attest the signed distribution and class order",
            );
        }
        matched_evidence += evidence.len();
        if !marked {
            for (label, distribution) in block.values.iter().zip(&paired[0].values) {
                let best = crate::runtime::class_id_of_distribution(distribution);
                if label[0] != best as f64 {
                    return refuse("class-label output differs from the signed probability argmax");
                }
            }
        }
    }
    if matched_evidence != result.classification_probabilities.len() {
        return refuse("orphan signed classification probability evidence");
    }
    for distribution in result
        .predictions
        .iter()
        .filter(|p| p.producer_port.as_deref() == Some("probabilities"))
    {
        if result
            .predictions
            .iter()
            .filter(|p| {
                p.producer_node == distribution.producer_node
                    && p.producer_port.as_deref() == Some("y_hat")
                    && p.partition == distribution.partition
                    && p.fold_id == distribution.fold_id
            })
            .count()
            != 1
        {
            return refuse("orphan classification probability surface");
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "class_vocabulary_tests.rs"]
mod tests;
