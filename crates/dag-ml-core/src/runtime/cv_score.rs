//! The score of folds that hold a row out several times, which ranks the models. Each held-out
//! prediction counts once. Repeated cross-validations have the mean of their scores. By unit, each
//! fold gives one prediction for each of its units.
//!
//! Folds that hold each row out once do not have this report: `avg` is their score.
use std::collections::btree_map::Entry;

use super::*;
use crate::ids::{GroupId, TargetId};
use crate::metrics::{
    cross_fold_validation_reports_min_folds, CrossFoldValidation, ScoreReportKey,
};

/// The fold name of this report. The report `avg` has the score of the mean prediction.
pub const CV_SCORE: &str = "cv";

/// The fold name of the validation report that ranks the models of a plan.
pub(crate) fn ranking_fold(plan: &ExecutionPlan) -> &'static str {
    let metadata = &plan.graph_plan.graph.metadata;
    if metadata.contains_key(crate::target_domain::TARGET_DOMAIN_POLICY_KEY) {
        "macro"
    } else if plan.fold_set.as_deref().is_some_and(FoldSet::repeats_rows) {
        CV_SCORE
    } else {
        "avg"
    }
}

impl RunContext {
    pub(crate) fn read_repetitions(&mut self, plan: &ExecutionPlan) {
        let set = plan.fold_set.as_deref().filter(|set| set.repeats_rows());
        self.cv_repetitions = set.map_or_else(BTreeMap::new, |set| {
            let folds = set.folds.iter().map(|fold| fold.fold_id.clone());
            folds.zip(set.repetitions()).collect()
        });
    }

    /// The report `cv` of each output, without the rows of `left`.
    pub(crate) fn cv_reports(
        &self,
        left: &BTreeSet<SampleId>,
        classification_producers: &BTreeSet<NodeId>,
    ) -> Result<Vec<RegressionMetricReport>> {
        let repetitions = self.scored_repetitions(left, classification_producers)?;
        let reports = repetitions.iter().flat_map(|one| &one.reports);
        let keys = reports.map(RegressionMetricReport::key);
        let keys = keys.collect::<BTreeSet<_>>();
        let of_key = |key: ScoreReportKey| {
            let own = repetitions.iter().map(|one| {
                let mut reports = one.reports.iter();
                reports.find(|report| report.key() == key)
            });
            mean_of_repetitions(&own.collect::<Vec<_>>())
        };
        keys.into_iter().map(of_key).collect()
    }

    /// The held-out predictions of each repetition, each one in its own row, with their scores.
    pub(crate) fn scored_repetitions(
        &self,
        left: &BTreeSet<SampleId>,
        classification_producers: &BTreeSet<NodeId>,
    ) -> Result<Vec<CrossFoldValidation>> {
        let repetitions = self.cv_repetitions.values().collect::<BTreeSet<_>>();
        // A single cross-validation that repeats rows: a shuffle split, a bootstrap.
        let resampled = repetitions.len() == 1;
        let scored = repetitions.into_iter().map(|repetition| {
            let own = |partition: &PredictionPartition, fold: &Option<FoldId>| {
                let place = fold.as_ref().and_then(|fold| self.cv_repetitions.get(fold));
                *partition == PredictionPartition::Validation && place == Some(repetition)
            };
            let blocks = self.prediction_store.blocks().iter();
            let blocks = blocks.filter(|one| own(&one.partition, &one.fold_id));
            let mut blocks = blocks.cloned().collect::<Vec<_>>();
            let probabilities = self.classification_probability_blocks.iter();
            let probabilities = probabilities.filter(|one| own(&one.partition, &one.fold_id));
            let mut probabilities = probabilities.cloned().collect::<Vec<_>>();
            let targets = self.regression_target_records.iter();
            let targets = targets.filter(|one| own(&one.partition, &one.fold_id));
            let mut targets = targets.cloned().collect::<Vec<_>>();
            if !left.is_empty() {
                let gone = |row: &SampleId| left.contains(row);
                blocks.retain_mut(|one| keep_rows(&mut one.sample_ids, &mut one.values, gone));
                probabilities
                    .retain_mut(|one| keep_rows(&mut one.sample_ids, &mut one.values, gone));
                targets.retain_mut(|one| {
                    one.block.leave_out(gone);
                    !one.block.unit_ids.is_empty()
                });
            }
            let specs = &self.global_oof_aggregation;
            let mut units = Vec::new();
            if resampled {
                units = score_units_by_fold(specs, &blocks, &targets)?;
                name_rows_by_fold(&mut blocks, &mut probabilities, &mut targets)?;
            }
            let mut scored = cross_fold_validation_reports_min_folds(
                1,
                &blocks,
                &probabilities,
                &targets,
                ScoreMetrics::Typed(&self.training_score_kinds),
                FoldPartitionMode::Partition,
                classification_producers,
            )?;
            if resampled {
                scored.reports.append(&mut units);
                return Ok(scored);
            }
            apply_global_oof_aggregation(scored, specs)
        });
        scored.collect()
    }
}

/// Give another name to a row in each fold that holds it out.
fn name_rows_by_fold(
    blocks: &mut [PredictionBlock],
    probabilities: &mut [ClassificationProbabilityBlock],
    targets: &mut [RegressionTargetRecord],
) -> Result<()> {
    let mut names = BTreeMap::<(Option<FoldId>, SampleId), SampleId>::new();
    let mut rename = |fold: &Option<FoldId>, row: &mut SampleId| -> Result<()> {
        let count = names.len();
        *row = match names.entry((fold.clone(), row.clone())) {
            Entry::Occupied(name) => name.get().clone(),
            Entry::Vacant(place) => place.insert(SampleId::new(format!("row:{count}"))?).clone(),
        };
        Ok(())
    };
    for block in blocks {
        for row in &mut block.sample_ids {
            rename(&block.fold_id, row)?;
        }
    }
    for block in probabilities {
        for row in &mut block.sample_ids {
            rename(&block.fold_id, row)?;
        }
    }
    for record in targets {
        for unit in &mut record.block.unit_ids {
            if let PredictionUnitId::Sample(row) = unit {
                rename(&record.fold_id, row)?;
            }
        }
    }
    Ok(())
}

/// The score of each output by unit: the units of every fold together.
fn score_units_by_fold(
    specs: &BTreeMap<NodeId, GlobalOofAggregationSpec>,
    blocks: &[PredictionBlock],
    targets: &[RegressionTargetRecord],
) -> Result<Vec<RegressionMetricReport>> {
    let mut outputs = BTreeMap::<(&NodeId, &Option<String>), Vec<OofAverageBlock>>::new();
    for block in blocks {
        let Some(spec) = specs.get(&block.producer_node) else {
            continue;
        };
        if let Some((units, _)) = units_of_block(spec, block, targets)? {
            let output = (&block.producer_node, &block.producer_port);
            outputs.entry(output).or_default().push(units);
        }
    }
    let scored = outputs
        .into_iter()
        .map(|((node, _), folds)| score_units(&specs[node], &together(&folds)?));
    scored.collect()
}

/// The units of several folds in one block. A unit of two folds is in two rows.
fn together(folds: &[OofAverageBlock]) -> Result<OofAverageBlock> {
    let mut all = folds[0].clone();
    let predicted = folds.iter().flat_map(|fold| fold.predictions.values.iter());
    all.predictions.values = predicted.collect();
    let measured = folds.iter().flat_map(|fold| fold.y_true.values.iter());
    all.y_true.values = measured.collect();
    let width = all.y_true.values.width();
    if folds
        .iter()
        .any(|fold| fold.y_true.validity_masks.is_some())
    {
        let masks = folds.iter().flat_map(|fold| {
            let masks = fold.y_true.validity_masks.clone();
            masks.unwrap_or_else(|| vec![vec![true; width]; fold.y_true.values.len()])
        });
        all.y_true.validity_masks = Some(masks.collect());
    }
    let level = all.predictions.level;
    let units = (0..all.predictions.values.len()).map(|row| {
        let name = format!("row:{row}");
        Ok(match level {
            PredictionLevel::Target => PredictionUnitId::Target(TargetId::new(name)?),
            PredictionLevel::Group => PredictionUnitId::Group(GroupId::new(name)?),
            _ => PredictionUnitId::Sample(SampleId::new(name)?),
        })
    });
    let units = units.collect::<Result<Vec<_>>>()?;
    all.predictions.unit_ids = units.clone();
    all.y_true.unit_ids = units;
    Ok(all)
}

/// The report `cv` from the reports of the repetitions, of which one at least exists. A repetition
/// without a score leaves the mean without one, and says why.
pub(crate) fn mean_of_repetitions(
    repetitions: &[Option<&RegressionMetricReport>],
) -> Result<RegressionMetricReport> {
    let mut reports = repetitions.iter().flatten();
    let first = reports.next().ok_or_else(|| {
        DagMlError::OofValidation("a cross-validation has no scored repetition".into())
    })?;
    let mut mean = RegressionMetricReport::clone(first);
    mean.fold_id = Some(FoldId::new(CV_SCORE)?);
    mean.prediction_id = None;
    if repetitions.len() > 1 {
        mean.row_count += reports.map(|report| report.row_count).sum::<usize>();
        mean.metrics.clear();
        mean.undefined_metrics.clear();
        for name in first.metrics.keys().chain(first.undefined_metrics.keys()) {
            let scores = repetitions.iter().enumerate().map(|(at, report)| {
                let score = report.and_then(|report| report.metrics.get(name));
                score.copied().ok_or_else(|| {
                    let why = match report {
                        Some(report) => report.undefined_metrics.get(name).map(String::as_str),
                        None => Some("the model predicts no row"),
                    };
                    let why = why.unwrap_or("no score was computed");
                    format!("repetition {}: {why}", at + 1)
                })
            });
            match scores.collect::<std::result::Result<Vec<_>, _>>() {
                Ok(scores) => {
                    let score = scores.iter().sum::<f64>() / scores.len() as f64;
                    mean.metrics.insert(name.clone(), score);
                }
                Err(why) => {
                    mean.undefined_metrics.insert(name.clone(), why);
                }
            }
        }
    }
    mean.validate()?;
    Ok(mean)
}

/// Whether a report `cv` follows from the reports of its folds, where every row is measured. The
/// errors and the accuracy pool by their rows. The other metrics need the predictions, which an
/// outcome does not have for each fold: they are not compared. Neither are units that several
/// folds of one cross-validation predict.
pub(crate) fn follows_from_folds(
    cv: &RegressionMetricReport,
    folds: &FoldSet,
    reports: &BTreeMap<ScoreReportKey, &RegressionMetricReport>,
) -> bool {
    let mut repetitions = BTreeMap::<u32, Vec<&RegressionMetricReport>>::new();
    for (fold, repetition) in folds.folds.iter().zip(folds.repetitions()) {
        let fold_id = Some(fold.fold_id.clone());
        let of_fold = reports.get(&ScoreReportKey {
            fold_id,
            ..cv.key()
        });
        let own = repetitions.entry(repetition).or_default();
        own.extend(of_fold.copied());
    }
    let rows = repetitions.values().flatten();
    if rows.map(|report| report.row_count).sum::<usize>() != cv.row_count {
        return cv.level != PredictionLevel::Sample;
    }
    cv.metrics.iter().all(|(name, score)| {
        let metric = name
            .split(':')
            .next()
            .and_then(RegressionMetricKind::from_name);
        let squared = match metric {
            Some(RegressionMetricKind::Rmse) => true,
            Some(
                RegressionMetricKind::Mse
                | RegressionMetricKind::Mae
                | RegressionMetricKind::Accuracy,
            ) => false,
            _ => return true,
        };
        let pooled = if squared && cv.target_width > 1 && !name.contains(':') {
            // The error of several targets is the mean of theirs.
            let of_target = |one: &(&String, &f64)| one.0.starts_with("rmse:");
            let targets = cv.metrics.iter().filter(of_target);
            Some(targets.map(|(_, error)| error).sum::<f64>() / cv.target_width as f64)
        } else {
            let scores = repetitions.values().map(|folds| {
                let rows = folds.iter().map(|fold| fold.row_count).sum::<usize>();
                let scores = folds.iter().map(|fold| {
                    let score = *fold.metrics.get(name)?;
                    let score = if squared { score * score } else { score };
                    Some(score * fold.row_count as f64)
                });
                let mean = scores.sum::<Option<f64>>()? / rows as f64;
                Some(if squared { mean.sqrt() } else { mean })
            });
            let sum = scores.sum::<Option<f64>>();
            sum.map(|sum| sum / repetitions.len() as f64)
        };
        pooled.is_some_and(|pooled| {
            (pooled - score).abs() <= 1.0e-12 + 1.0e-12 * pooled.abs().max(score.abs())
        })
    })
}
