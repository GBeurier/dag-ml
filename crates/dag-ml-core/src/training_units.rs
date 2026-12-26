//! Rows of one independent unit count once in a training.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{DagMlError, Result};
use crate::ids::SampleId;
use crate::policy::{
    AggregationGroupingKey, AggregationMethod, AggregationPolicy, FitInfluencePolicy,
    PredictionLevel,
};
use crate::relation::{SampleRelationSet, INDEPENDENT_UNIT_KEY};
use crate::runtime::EXPERIMENTAL_UNIT;
use crate::training::{PredictionKind, TrainingRequest};

impl TrainingRequest {
    /// Count each independent unit of `relations` ([`INDEPENDENT_UNIT_KEY`]) once.
    ///
    /// The n rows of a unit weigh 1/n in every fit, see [`crate::equal_unit_weights`]. A score
    /// compares the mean prediction of a unit, or its most frequent class, with its target, and
    /// the search and the selection read these scores. No unit is on both sides of a fold. The
    /// models still learn and predict rows, and the results keep the scores of the rows beside.
    ///
    /// `targets` has the predicted targets of each training row: a class by its number, `None`
    /// for a missing value. The controllers of the steps that learn declare
    /// `SupportsSampleWeights`. The caller signs the request afterwards.
    pub fn count_units_once(
        &mut self,
        relations: &SampleRelationSet,
        targets: &BTreeMap<SampleId, Vec<Option<f64>>>,
    ) -> Result<()> {
        let invalid = |detail: &str| Err(DagMlError::RuntimeValidation(detail.into()));
        if self.campaign.aggregation_policy != AggregationPolicy::default() {
            return invalid(
                "the campaign has an aggregation policy, and the independent units give another one: keep one of them",
            );
        }
        let [output] = self.options.outputs.as_slice() else {
            return invalid("independent units need one training output");
        };
        let samples = relations.records.iter().map(|record| &record.sample_id);
        if !targets.keys().eq(samples.clone().collect::<BTreeSet<_>>())
            || targets
                .values()
                .any(|row| row.len() != output.target_names.len())
        {
            return invalid(
                "independent units need every target of each training row, and of no other",
            );
        }
        let key = AggregationGroupingKey::RelationMetadata {
            key: INDEPENDENT_UNIT_KEY.into(),
        };
        let index = key.index(relations)?;
        let units = samples.clone().map(|id| index.group_for_sample(id));
        let units = units.collect::<Result<Vec<_>>>()?;
        let (task, method) = match output.prediction_kind {
            PredictionKind::RegressionPoint => ("regression", AggregationMethod::Mean),
            _ => ("classification", AggregationMethod::Vote),
        };
        let units = serde_json::json!({
            "schema_version": 1,
            "sample_ids": samples.clone().collect::<Vec<_>>(),
            "independent_unit_ids": units,
            "fit_influence_policy": FitInfluencePolicy::EqualSampleInfluence,
            "task_type": task,
            "target_names": output.target_names,
            "target_values": samples.map(|id| &targets[id]).collect::<Vec<_>>(),
        });
        // The pipelines of a sweep, and the structures of a search, are compiled again from
        // their source.
        let source = self.graph.metadata.get_mut("training_operator_source_dsl");
        if let Some(source) = source {
            source["metadata"][EXPERIMENTAL_UNIT] = units.clone();
        }
        self.graph.metadata.insert(EXPERIMENTAL_UNIT.into(), units);
        self.options.selection.required_metric_level = Some(PredictionLevel::Group);
        self.campaign.aggregation_policy = AggregationPolicy {
            aggregation_level: PredictionLevel::Group,
            selection_metric_level: PredictionLevel::Group,
            grouping_key: Some(key),
            method,
            ..AggregationPolicy::default()
        };
        Ok(())
    }
}
