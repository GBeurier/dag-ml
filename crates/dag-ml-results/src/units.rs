//! Independent units are a second observation axis, never alternative IDs for
//! the physical rows. The run carries one membership table for every producer.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{
    aggregate_scored_sample_block, AggregationMethod, AggregationPolicy, GroupId, ObservationId,
    OofAverageBlock, PredictionBlock, PredictionLevel, PredictionPartition, PredictionUnitId,
    RegressionMetricReport, RegressionTargetBlock, SampleId, SampleRelation, SampleRelationSet,
    ScoreReportKey, ScoreSet,
};
use serde::Deserialize;
use serde_json::Value;

use super::{summaries::primary_link, validation, NativePredictionRow, Result};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Membership {
    policy: AggregationPolicy,
    unit_by_sample: BTreeMap<String, GroupId>,
}

#[derive(Debug)]
pub(super) struct UnitEvidence {
    membership: Membership,
    reports: BTreeMap<ScoreReportKey, RegressionMetricReport>,
}

fn invalid(error: impl std::fmt::Display) -> super::NativeResultsError {
    validation(format!("invalid independent-unit projection: {error}"))
}

impl UnitEvidence {
    pub(super) fn from_scores(manifest: &Value, scores: ScoreSet) -> Result<Option<Self>> {
        let Some(descriptor) = manifest.get("independent_units") else {
            if scores.reports.iter().any(|r| r.grouping_key.is_some()) {
                return Err(invalid("keyed group reports require membership"));
            }
            return Ok(None);
        };
        let membership = Membership::deserialize(descriptor).map_err(invalid)?;
        let policy = &membership.policy;
        policy.validate().map_err(invalid)?;
        if membership.unit_by_sample.is_empty()
            || policy.selection_metric_level != PredictionLevel::Group
            || policy.grouping_key.is_none()
            || !matches!(
                policy.method,
                AggregationMethod::Mean | AggregationMethod::Vote
            )
        {
            return Err(invalid(
                "expected explicit Group selection and mean or vote",
            ));
        }
        let mut reports = BTreeMap::new();
        for report in scores.reports {
            if report.level == PredictionLevel::Group && report.grouping_key != policy.grouping_key
            {
                return Err(invalid("grouping key disagrees with score report"));
            }
            reports.insert(report.key(), report);
        }
        Ok(Some(Self {
            membership,
            reports,
        }))
    }

    pub(super) fn group_id(&self, sample: &str) -> Option<&str> {
        self.membership
            .unit_by_sample
            .get(sample)
            .map(GroupId::as_str)
    }

    pub(super) fn method(&self) -> AggregationMethod {
        self.membership.policy.method
    }

    // The global OOF reducer measures validation ensembles. The accompanying
    // train and held-out ensemble rows can have only a physical measurement.
    fn physical_only(&self, row: &NativePredictionRow) -> Result<bool> {
        let mut key = primary_link(row)?.report.clone();
        key.level = PredictionLevel::Group;
        Ok(matches!(
            key.partition,
            PredictionPartition::Train | PredictionPartition::Test
        ) && key
            .fold_id
            .as_ref()
            .is_some_and(|id| matches!(id.as_str(), "avg" | "w_avg"))
            && !self.reports.contains_key(&key))
    }

    fn report(&self, row: &NativePredictionRow) -> Result<&RegressionMetricReport> {
        let mut key = primary_link(row)?.report.clone();
        key.level = PredictionLevel::Group;
        let report = self.reports.get(&key).ok_or_else(|| {
            let (partition, fold) = (&row.partition, &row.fold_id);
            invalid(format!(
                "the `{partition}` row of fold `{fold}` of `{}` has no group report",
                row.model_name
            ))
        })?;
        if report.target_names != row.target_names
            || report.target_width != row.target_names.len()
            || !matches!(
                (row.task_type.as_str(), self.method()),
                ("classification", AggregationMethod::Vote)
                    | ("regression", AggregationMethod::Mean)
            )
        {
            return Err(invalid(
                "group report target axis or task differs from the physical row",
            ));
        }
        Ok(report)
    }

    pub(super) fn selection_score(&self, row: &NativePredictionRow) -> Result<f64> {
        self.report(row)?
            .metrics
            .get(&row.metric)
            .copied()
            .ok_or_else(|| invalid("selection metric is absent from the group report"))
    }

    /// Project once on publication from the same owner primitive used in scoring.
    /// The sample population is already collapsed to one observation per sample.
    pub(super) fn attach(&self, rows: &mut [NativePredictionRow]) -> Result<()> {
        let mut relations = SampleRelationSet::default();
        for (sample, unit) in &self.membership.unit_by_sample {
            let mut relation = SampleRelation::new(
                ObservationId::new(sample).map_err(invalid)?,
                SampleId::new(sample).map_err(invalid)?,
            );
            relation.metadata.insert(
                "independent_unit_id".into(),
                Value::String(unit.to_string()),
            );
            relations.records.push(relation);
        }
        let relations = dag_ml_core::Relations::from(relations);
        let measured =
            |row: &&mut NativePredictionRow| row.arrays_present && !row.is_unscored_test();
        for row in rows.iter_mut().filter(measured) {
            if self.physical_only(row)? {
                continue;
            }
            let key = &primary_link(row)?.report;
            let sample = self
                .reports
                .get(key)
                .ok_or_else(|| invalid("missing physical report"))?;
            let ids = row
                .sample_ids
                .as_deref()
                .ok_or_else(|| invalid("missing sample IDs"))?;
            let width = row.target_names.len();
            if width == 0
                || ids.len().checked_mul(width) != Some(row.y_pred.len())
                || row.y_true.len() != row.y_pred.len()
            {
                return Err(invalid(
                    "expected one prediction and truth vector per sample",
                ));
            }
            let block = PredictionBlock {
                prediction_id: sample.prediction_id.clone(),
                producer_node: key.producer_node.clone(),
                producer_port: key.producer_port.clone(),
                partition: key.partition.clone(),
                fold_id: key.fold_id.clone(),
                sample_ids: ids
                    .iter()
                    .map(SampleId::new)
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(invalid)?,
                values: row.y_pred.chunks_exact(width).map(<[_]>::to_vec).collect(),
                target_names: row.target_names.clone(),
            };
            let truth = RegressionTargetBlock {
                level: PredictionLevel::Sample,
                unit_ids: block
                    .sample_ids
                    .iter()
                    .cloned()
                    .map(PredictionUnitId::Sample)
                    .collect(),
                values: row.y_true.chunks_exact(width).map(<[_]>::to_vec).collect(),
                validity_masks: row
                    .y_true_mask
                    .as_ref()
                    .map(|mask| mask.chunks_exact(width).map(<[_]>::to_vec).collect()),
                target_names: row.target_names.clone(),
            };
            let result =
                aggregate_scored_sample_block(&block, &truth, &relations, &self.membership.policy)
                    .map_err(invalid)?;
            if row
                .independent_units
                .as_ref()
                .is_some_and(|existing| existing != &result)
            {
                return Err(invalid(
                    "supplied points differ from the physical measurements",
                ));
            }
            row.independent_units = Some(result);
        }
        self.check_rows(rows)
    }

    /// Inspect stored points without running a reducer or estimating a score.
    pub(super) fn check_rows(&self, rows: &[NativePredictionRow]) -> Result<()> {
        let mut physical = BTreeSet::new();
        let mut held_out = BTreeMap::new();
        let mut partitions = BTreeMap::new();
        for row in rows {
            // Test rows without a target have predictions, and no score of rows or units.
            let unscored = row.is_unscored_test();
            let link = row.primary_score_link();
            let scope = &link
                .ok_or_else(|| invalid("missing primary score link"))?
                .report;
            let partition = match unscored {
                true => &PredictionPartition::Test,
                false => &scope.partition,
            };
            let test = *partition == PredictionPartition::Test;
            // Training and validation ensembles cover the same population,
            // whereas a concrete fold must keep both sets disjoint.
            let concrete = scope
                .fold_id
                .as_ref()
                .is_some_and(|id| !matches!(id.as_str(), "avg" | "w_avg" | "macro"));
            let mut seen = BTreeSet::new();
            let mut ordered = Vec::new();
            for sample in row.sample_ids.iter().flatten() {
                physical.insert(sample);
                let unit = self
                    .membership
                    .unit_by_sample
                    .get(sample)
                    .ok_or_else(|| invalid("unassigned sample"))?;
                if !seen.insert(unit) {
                    continue;
                }
                if held_out
                    .insert(unit, test)
                    .is_some_and(|previous| previous != test)
                    || (concrete
                        && partitions
                            .insert((&row.variant_id, &scope.fold_id, unit), partition)
                            .is_some_and(|previous| previous != partition))
                {
                    return Err(invalid("independent unit crosses partition boundaries"));
                }
                ordered.push(unit);
            }
            if unscored || !row.arrays_present || self.physical_only(row)? {
                if row.independent_units.is_some() {
                    return Err(invalid("no group measurement for these points"));
                }
                if row.partition == "val" {
                    self.report(row)?;
                }
                continue;
            }
            let report = self.report(row)?;
            let OofAverageBlock {
                predictions,
                y_true,
                classification_probabilities,
            } = row
                .independent_units
                .as_ref()
                .ok_or_else(|| invalid("missing stored group points"))?;
            let width = predictions.validate_shape().map_err(invalid)?;
            if classification_probabilities.is_some()
                || width != report.target_width
                || y_true.validate_shape().map_err(invalid)? != width
                || predictions.prediction_id != report.prediction_id
                || predictions.producer_node != report.producer_node
                || predictions.producer_port != report.producer_port
                || predictions.partition != report.partition
                || predictions.fold_id != report.fold_id
                || predictions.target_names != report.target_names
                || y_true.target_names != report.target_names
                || predictions.level != PredictionLevel::Group
                || y_true.level != PredictionLevel::Group
                || predictions.unit_ids != y_true.unit_ids
                || predictions.unit_ids.len() != report.row_count
            {
                return Err(invalid(
                    "stored group points disagree with the linked report",
                ));
            }
            if ordered.len() != report.row_count
                || ordered.into_iter().zip(&predictions.unit_ids).any(
                    |(unit, id)| !matches!(id, PredictionUnitId::Group(group) if group == unit),
                )
            {
                return Err(invalid(
                    "groups must follow first occurrence on the sample axis",
                ));
            }
        }
        if physical.len() != self.membership.unit_by_sample.len() {
            return Err(invalid("membership must cover exactly the physical rows"));
        }
        Ok(())
    }
}
