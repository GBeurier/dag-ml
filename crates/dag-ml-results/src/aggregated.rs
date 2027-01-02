//! Rows with one prediction for each sample of repeated measurements, or for each unit of
//! another column. They stand after the scored rows and take no part in a selection.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{
    aggregate_prediction_groups, score_regression_prediction_block, FoldSet, PredictionBlock,
    PredictionLevel, PredictionUnitId, RegressionMetricKind, RegressionTargetBlock, SampleId,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{
    summaries::primary_link, validation, NativePredictionRow, NativeResultsView, Result, ScoreLink,
};

/// Confidence level of the modified z-score that leaves a prediction out.
const OUTLIER_LEVEL: f64 = 0.95;

/// How the rows of a unit become one.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RowReduction {
    /// The mean. For classes, the class with the largest mean probability, or the vote of a
    /// model without probabilities.
    #[default]
    Mean,
    /// The median, for a regression.
    Median,
    /// The most frequent decision; the lowest class of a tie.
    Vote,
}

/// What an aggregated row stands for. Its `sample_ids` name the units, and its `score_links`
/// are those of the row that it aggregates.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RowAggregation {
    /// The fold of the row that it aggregates.
    pub fold_id: String,
    pub level: PredictionLevel,
    /// The column that names the unit of each row.
    pub by: String,
    pub method: RowReduction,
    pub exclude_outliers: bool,
    /// The number of rows of each unit.
    pub unit_sizes: Vec<usize>,
    /// The predictions left out as outliers.
    pub outliers_excluded: usize,
}

/// The units of the rows of a run.
#[derive(Clone, Debug)]
pub struct AggregationUnits {
    pub by: String,
    pub unit_by_sample: BTreeMap<String, String>,
    pub method: RowReduction,
    pub exclude_outliers: bool,
}

/// The scored rows, before the aggregated ones.
pub(super) fn scored_rows(rows: &[NativePredictionRow]) -> Result<&[NativePredictionRow]> {
    let first = rows.iter().position(|row| row.aggregation.is_some());
    let (scored, aggregated) = rows.split_at(first.unwrap_or(rows.len()));
    let mut sources = BTreeMap::<_, Vec<_>>::new();
    for row in scored.iter().filter(|_| !aggregated.is_empty()) {
        let place = (row.fold_id.as_str(), &row.partition, &row.variant_id);
        sources.entry(place).or_default().push(&row.score_links);
    }
    for row in aggregated {
        let sizes = row.aggregation.as_ref().map(|by| by.unit_sizes.len());
        let links = sources.get(&(row.source_fold(), &row.partition, &row.variant_id));
        if sizes != Some(row.sample_ids.iter().flatten().count())
            || !links.is_some_and(|links| links.contains(&&row.score_links))
        {
            return Err(validation(
                "an aggregated row must follow the scored rows, name its units and link to the row that it aggregates",
            ));
        }
    }
    Ok(scored)
}

impl NativePredictionRow {
    /// The fold of the row, or of the row that it aggregates.
    pub fn source_fold(&self) -> &str {
        let aggregated = self.aggregation.as_ref();
        aggregated.map_or(&self.fold_id, |by| &by.fold_id)
    }
}

impl NativeResultsView {
    /// Add one row beside each scored row that has its predictions, with one prediction and one
    /// target for each unit, and their scores.
    pub fn aggregate(&mut self, units: &AggregationUnits) -> Result<()> {
        let mut added: Vec<NativePredictionRow> = Vec::new();
        for row in scored_rows(&self.predictions)? {
            if row.arrays_present && !row.y_true.is_empty() && !row.is_unscored_test() {
                added.push(units.row(row)?);
            }
        }
        // Beside its own score, a row shows those that the scored row links to, at the same level.
        let own = added.iter().map(|row| {
            let report = primary_link(row)?.report.clone();
            Ok((report, row.scores[&row.partition].clone()))
        });
        let own = own.collect::<Result<BTreeMap<_, _>>>()?;
        for row in &mut added {
            let links = row.score_links.clone();
            let [train, val, test] = links.map_or([None, None, None], |links| {
                [links.train, links.val, links.test]
            });
            let linked = |link: Option<ScoreLink>| link.and_then(|link| own.get(&link.report));
            for (role, scores, shown) in [
                ("train", linked(train), &mut row.train_score),
                ("val", linked(val), &mut row.val_score),
                ("test", linked(test), &mut row.test_score),
            ] {
                if let Some(scores) = scores {
                    *shown = scores[&row.metric].as_f64();
                    row.scores.insert(role.into(), scores.clone());
                }
            }
        }
        self.predictions.extend(added);
        Ok(())
    }
}

impl AggregationUnits {
    /// What to tell when rows of one unit are on both sides of a split: its score is then too
    /// good, because the model learned from other rows of the unit.
    pub fn notices<'a>(
        &self,
        folds: Option<&FoldSet>,
        tested: impl IntoIterator<Item = &'a SampleId>,
    ) -> Vec<String> {
        let units = |ids: &mut dyn Iterator<Item = &SampleId>| -> BTreeSet<&String> {
            ids.filter_map(|id| self.unit_by_sample.get(id.as_str()))
                .collect()
        };
        let by = &self.by;
        let mut found = Vec::new();
        let mut trained = BTreeSet::new();
        let (mut shared, mut validated) = (BTreeSet::new(), BTreeSet::new());
        for fold in folds.iter().flat_map(|folds| &folds.folds) {
            let train = units(&mut fold.train_sample_ids.iter());
            let validation = units(&mut fold.validation_sample_ids.iter());
            shared.extend(validation.intersection(&train).copied());
            validated.extend(validation);
            trained.extend(train);
        }
        if !shared.is_empty() {
            found.push(format!(
                "{} of {} units of `{by}` have rows in the training and in the validation rows of a fold, so their validation scores are too good; `group_by` in the split keeps the rows of a unit together",
                shared.len(),
                validated.len()
            ));
        }
        // The final model learns from the validation rows too.
        trained.extend(validated);
        let tested = units(&mut tested.into_iter());
        let shared = tested.intersection(&trained).count();
        if shared > 0 {
            found.push(format!(
                "{shared} of {} units of `{by}` have rows in the training and in the test rows, so their test scores are too good",
                tested.len()
            ));
        }
        found
    }

    fn row(&self, row: &NativePredictionRow) -> Result<NativePredictionRow> {
        let invalid = |error| validation(format!("aggregation by `{}`: {error}", self.by));
        let mut names: Vec<&String> = Vec::new();
        let mut place = BTreeMap::new();
        let mut groups = Vec::with_capacity(row.sample_indices.len());
        let mut first = Vec::new();
        for (sample, index) in row.sample_ids.iter().flatten().zip(&row.sample_indices) {
            let unit = self.unit_by_sample.get(sample);
            let unit = unit.ok_or_else(|| invalid(format!("the row `{sample}` has no unit")))?;
            let at = *place.entry(unit).or_insert(names.len());
            if at == names.len() {
                names.push(unit);
                first.push(*index);
            }
            groups.push(at);
        }
        let width = row.target_width as usize;
        let classes = row.task_type.contains("class");
        let decided = self.method == RowReduction::Vote;
        let probabilities = (!row.y_proba.is_empty() && !decided).then(|| {
            let columns = row
                .y_proba_shape
                .last()
                .map_or(1, |columns| *columns as usize);
            (row.y_proba.as_slice(), columns)
        });
        let method = json!(self.method);
        let mut columns = Vec::with_capacity(width);
        // For each target, whether the units have a true value. Empty when no value is missing.
        let mut masks = Vec::with_capacity(width);
        for target in 0..width {
            let column = |values: &[f64]| -> Vec<f64> {
                values.iter().skip(target).step_by(width).copied().collect()
            };
            let known = row.y_true_mask.as_ref().map(|mask| {
                let known = mask.iter().skip(target).step_by(width);
                known.copied().collect::<Vec<_>>()
            });
            let (predicted, truth) = (column(&row.y_pred), column(&row.y_true));
            let reduced = aggregate_prediction_groups(
                &predicted,
                &groups,
                known.is_none().then_some(&truth),
                probabilities,
                method.as_str().unwrap_or_default(),
                Some(classes),
                self.exclude_outliers.then_some(OUTLIER_LEVEL),
                None,
            );
            let mut reduced = reduced.map_err(|error| invalid(error.to_string()))?;
            if let Some(known) = &known {
                let truth = self.known_truth(&truth, known, &reduced.rows, classes);
                let truth = truth.map_err(|error| invalid(error.to_string()))?;
                masks.push(truth.iter().map(Option::is_some).collect::<Vec<_>>());
                let truth = truth.into_iter().map(Option::unwrap_or_default);
                reduced.truth = Some(truth.collect());
            }
            columns.push(reduced);
        }
        let rows = |cell: &dyn Fn(usize, usize) -> f64| -> Vec<Vec<f64>> {
            let units = 0..names.len();
            units
                .map(|unit| (0..width).map(|target| cell(target, unit)).collect())
                .collect()
        };
        let predicted = rows(&|target, unit| columns[target].predictions[unit]);
        let truth = columns
            .iter()
            .map(|column| column.truth.as_deref().unwrap_or_default());
        let truth = truth.collect::<Vec<_>>();
        let truth = rows(&|target, unit| truth[target][unit]);
        let mask = (!masks.is_empty()).then(|| {
            let units = 0..names.len();
            let mask = units.map(|unit| masks.iter().map(|known| known[unit]).collect());
            mask.collect::<Vec<Vec<bool>>>()
        });
        let scores = self.scores(row, classes, &predicted, &truth, mask.clone());
        let scores = scores.map_err(|error| invalid(error.to_string()))?;
        let mut sizes = vec![0; names.len()];
        groups.iter().for_each(|unit| sizes[*unit] += 1);
        let shape = vec![names.len() as i64, row.target_width];
        let (y_proba, y_proba_shape) = match columns[0].probabilities.take() {
            Some(means) => (
                means.concat(),
                vec![shape[0], probabilities.map_or(1, |p| p.1 as i64)],
            ),
            None => Default::default(),
        };
        let outliers = columns.iter().flat_map(|column| &column.outliers_excluded);
        let mut made = NativePredictionRow {
            fold_id: format!("{}_agg", row.fold_id),
            sample_indices: first,
            sample_ids: Some(names.into_iter().cloned().collect()),
            y_true: truth.concat(),
            y_true_mask: mask.map(|mask| mask.concat()),
            y_pred: predicted.concat(),
            y_proba,
            y_true_shape: shape.clone(),
            y_pred_shape: shape,
            y_proba_shape,
            weights: Vec::new(),
            val_score: None,
            test_score: None,
            train_score: None,
            scores: [(row.partition.clone(), json!(scores))]
                .into_iter()
                .collect(),
            independent_units: None,
            aggregation: Some(RowAggregation {
                fold_id: row.fold_id.clone(),
                level: PredictionLevel::Group,
                by: self.by.clone(),
                method: self.method,
                exclude_outliers: self.exclude_outliers,
                unit_sizes: sizes,
                outliers_excluded: outliers.sum(),
            }),
            ..row.clone()
        };
        // The metric that selected, when every run does not store its score.
        let given = row.scores[&row.partition].as_object();
        let further = crate::further::further_scores(&made, None);
        if let Some(shown) = made.scores[&row.partition].as_object_mut() {
            for (name, score) in further {
                if given.is_some_and(|given| given.contains_key(&name)) {
                    shown.insert(name, json!(score));
                }
            }
        }
        Ok(made)
    }

    /// The true value of each unit for one target, from its `rows` with a `known` value.
    fn known_truth(
        &self,
        truth: &[f64],
        known: &[bool],
        rows: &[Vec<usize>],
        classes: bool,
    ) -> dag_ml_core::Result<Vec<Option<f64>>> {
        let known = |rows: &Vec<usize>| {
            let rows = rows.iter().filter(|row| known[**row]);
            rows.map(|row| truth[*row]).collect::<Vec<_>>()
        };
        let units = rows.iter().map(known).collect::<Vec<_>>();
        let seen = units.iter().filter(|values| !values.is_empty());
        let groups = seen.enumerate();
        let groups = groups.flat_map(|(unit, values)| values.iter().map(move |_| unit));
        let groups = groups.collect::<Vec<_>>();
        let values = units.concat();
        let method = json!(self.method);
        let method = method.as_str().unwrap_or_default();
        let reduced = aggregate_prediction_groups(
            &values,
            &groups,
            Some(&values),
            None,
            method,
            Some(classes),
            None,
            None,
        )?;
        let mut reduced = reduced.truth.into_iter().flatten();
        let truth = units.iter().map(|values| match values.is_empty() {
            true => None,
            false => reduced.next(),
        });
        Ok(truth.collect())
    }

    /// The metrics of the aggregated row, over the units.
    fn scores(
        &self,
        row: &NativePredictionRow,
        classes: bool,
        predicted: &[Vec<f64>],
        truth: &[Vec<f64>],
        validity_masks: Option<Vec<Vec<bool>>>,
    ) -> dag_ml_core::Result<BTreeMap<String, f64>> {
        let given = row
            .scores
            .get(&row.partition)
            .and_then(|scores| scores.as_object());
        let given = given.into_iter().flat_map(|scores| scores.keys());
        let metrics = given.filter_map(|name| RegressionMetricKind::from_name(name));
        // Class numbers have no distance.
        let metrics = metrics
            .filter(|metric| metric.is_always_scored() && !(classes && metric.is_regression()));
        let metrics = metrics
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let link = primary_link(row).map(|link| &link.report);
        let link =
            link.map_err(|error| dag_ml_core::DagMlError::OofValidation(error.to_string()))?;
        let ids = (0..predicted.len()).map(|unit| SampleId::new(format!("unit:{unit}")));
        let sample_ids = ids.collect::<std::result::Result<Vec<_>, _>>()?;
        let units = sample_ids.iter().cloned().map(PredictionUnitId::Sample);
        let truth = RegressionTargetBlock {
            level: PredictionLevel::Sample,
            unit_ids: units.collect(),
            values: truth.to_vec().into(),
            validity_masks,
            target_names: row.target_names.clone(),
        };
        let block = PredictionBlock {
            prediction_id: None,
            producer_node: link.producer_node.clone(),
            producer_port: link.producer_port.clone(),
            partition: link.partition.clone(),
            fold_id: link.fold_id.clone(),
            sample_ids,
            values: predicted.to_vec().into(),
            target_names: row.target_names.clone(),
        };
        let mut report = score_regression_prediction_block(&block, &truth, &metrics)?;
        report.withhold_undefined_fold_r2(&truth);
        Ok(report.metrics)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{read_native_results, score_set_hash, write_native_results, SCORE_LINKS_SCHEMA};
    use serde_json::Value;

    /// One scored row for each partition, all with the scans `a0 b0 a1 a2 b1`.
    fn view(
        task: &str,
        y: [f64; 5],
        predicted: [f64; 5],
        proba: Option<[f64; 10]>,
    ) -> NativeResultsView {
        let ids = ["a0", "b0", "a1", "a2", "b1"];
        let (metric, metrics) = match task {
            "regression" => ("rmse", json!({"mae": 0.5, "rmse": 0.5, "rmse:y": 0.5})),
            _ => ("accuracy", json!({"accuracy": 0.5, "rmse": 0.5})),
        };
        let key = |partition: &str| {
            json!({"producer_node": "model", "producer_port": "oof", "partition": partition,
                   "variant_id": "v", "fold_id": "fold0", "level": "sample"})
        };
        let scopes = [("val", "validation"), ("test", "test")];
        let link = |partition: &str| json!({"report": key(partition), "purpose": "measurement"});
        let rows = scopes.map(|(role, _)| {
            json!({
                "dataset": "d", "config_name": "v", "variant_id": "v", "model_name": "m",
                "partition": role, "fold_id": "fold0", "refit_context": "",
                "sample_indices": [0, 1, 2, 3, 4], "sample_ids": ids, "arrays_present": true,
                "y_true": y, "y_true_shape": [5, 1], "y_pred": predicted, "y_pred_shape": [5, 1],
                "y_proba": proba.map_or(json!([]), |p| json!(p)),
                "y_proba_shape": proba.map_or(json!([]), |_| json!([5, 2])),
                "weights": [], "val_score": 0.5,
                "test_score": 0.5, "train_score": null,
                "scores": {"val": metrics, "test": metrics},
                "score_links": {"val": link("validation"), "test": link("test")},
                "metric": metric, "task_type": task, "target_width": 1, "target_names": ["y"],
            })
        });
        let reports = scopes.map(|(_, partition)| {
            let mut report = key(partition);
            report["row_count"] = json!(5);
            report["target_width"] = json!(1);
            report["target_names"] = json!(["y"]);
            report["metrics"] = metrics.clone();
            report
        });
        let score_set = json!({"plan_id": "p", "schema_version": 2, "reports": reports});
        let mut manifest = json!({
            "schema_version": 2, "engine": "dag-ml", "run_id": "r", "selected_variant_id": "v",
            "score_set_hash": score_set_hash(&score_set), "score_links": SCORE_LINKS_SCHEMA,
            "files": {"score_set": "score_set.json", "predictions": "predictions.parquet"},
        });
        if proba.is_some() {
            manifest["classification_axes"] = json!([{
                "schema_version": 1, "producer_node": "model", "producer_port": "oof",
                "variant_id": "v", "label_type": "str", "class_labels": [0, 1],
                "label_names": ["dry", "wet"], "ensemble": "mean_probability",
            }]);
        }
        NativeResultsView {
            manifest,
            score_set,
            predictions: serde_json::from_value(Value::from(rows.to_vec())).unwrap(),
        }
    }

    fn units(method: RowReduction, exclude_outliers: bool) -> AggregationUnits {
        let unit = |sample: &str| (sample.to_string(), sample[..1].to_string());
        AggregationUnits {
            by: "leaf".into(),
            unit_by_sample: ["a0", "b0", "a1", "a2", "b1"].map(unit).into(),
            method,
            exclude_outliers,
        }
    }

    #[test]
    fn a_reader_gets_every_score_that_the_predictions_give() {
        let mut numbers = view(
            "regression",
            [1.0, 5.0, 1.0, 1.0, 5.0],
            [1.0, 4.0, 2.0, 6.0, 5.0],
            None,
        );
        numbers
            .aggregate(&units(RowReduction::Mean, false))
            .unwrap();
        // The test row of a model shows the validation score that selected it.
        let kept = numbers.predictions[1].scores["val"]["rmse"].clone();
        numbers.add_further_scores();
        let [_, test, by_leaf, _] = numbers.predictions.as_slice() else {
            panic!("two scored rows and their aggregates")
        };
        // Errors 0, -1, 1, 5, 0 by row, and 2 and -0.5 by leaf.
        for role in ["val", "test"] {
            assert_eq!(test.scores[role]["bias"], json!(1.0));
            assert_eq!(test.scores[role]["max_error"], json!(5.0));
            assert_eq!(by_leaf.scores[role]["bias"], json!(0.75));
        }
        assert_eq!(test.scores["val"]["rmse"], kept);
        let proba = [0.2, 0.8, 0.9, 0.1, 0.6, 0.4, 0.7, 0.3, 0.4, 0.6];
        let mut classes = view(
            "classification",
            [0.0, 1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 1.0],
            Some(proba),
        );
        classes.predictions[0].y_proba = Vec::new();
        classes.predictions[0].y_proba_shape = Vec::new();
        classes.add_further_scores();
        let scores = |row: usize, role: &str| classes.predictions[row].scores[role].clone();
        // Of the six pairs of a wet and a dry row, 0.1 wins none and 0.6 wins two.
        assert_eq!(scores(1, "test")["roc_auc"], json!(2.0 / 6.0));
        assert_eq!(scores(1, "test")["specificity"], json!(2.0 / 3.0));
        assert!(scores(0, "val")["roc_auc"].is_null());
        assert_eq!(scores(0, "val")["specificity"], json!(2.0 / 3.0));
        // Without probabilities a row keeps the score of its run, and another row gets none.
        let mut stored = classes.clone();
        for (row, role) in stored.predictions.iter_mut().zip(["val", "test"]) {
            (row.y_proba, row.y_proba_shape) = (Vec::new(), Vec::new());
            row.scores = serde_json::from_value(json!({"val": {}, "test": {}})).unwrap();
            if role == "val" {
                row.scores[role]["roc_auc"] = json!(0.875);
            }
        }
        stored.add_further_scores();
        assert_eq!(stored.predictions[0].scores["val"]["roc_auc"], json!(0.875));
        assert!(stored.predictions[1].scores["test"]["roc_auc"].is_null());
    }

    #[test]
    fn the_pooled_error_counts_the_known_values_of_all_targets() {
        // Errors 2 and 6 among six values. The mean of the errors of the targets is another score.
        let mut row = view("regression", [0.0; 5], [0.0; 5], None).predictions[0].clone();
        (row.y_true, row.target_width) = (vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], 2);
        row.y_pred = vec![12.0, 20.0, 30.0, 40.0, 50.0, 66.0];
        assert_eq!(row.pooled_rmse(), Some((40.0_f64 / 6.0).sqrt()));
        row.y_true_mask = Some(vec![true, true, false, true, true, false]);
        assert_eq!(row.pooled_rmse(), Some(1.0));
        (row.y_true, row.y_pred) = (Vec::new(), Vec::new());
        assert_eq!(row.pooled_rmse(), None);
    }

    #[test]
    fn a_unit_on_both_sides_of_a_split_is_told() {
        let units = units(RowReduction::Mean, false);
        let id = |id: &str| SampleId::new(id).unwrap();
        let told = |train: [&str; 2], validation: [&str; 1], test: [&str; 2]| {
            let folds = json!({"id": "f", "sample_ids": [], "partition_mode": "resampled", "folds": [
                {"fold_id": "fold0", "train_sample_ids": train, "validation_sample_ids": validation}]});
            let folds: FoldSet = serde_json::from_value(folds).unwrap();
            units.notices(Some(&folds), &test.map(id))
        };
        assert!(told(["a0", "a1"], ["b0"], ["c0", "c1"]).is_empty());
        let found = told(["a0", "a1"], ["a2"], ["a2", "b0"]);
        assert!(found[0]
            .starts_with("1 of 1 units of `leaf` have rows in the training and in the validation"));
        assert!(found[1]
            .starts_with("1 of 2 units of `leaf` have rows in the training and in the test"));
        assert_eq!(found.len(), 2);
        // The validation rows of a holdout train the final model.
        let found = told(["b0", "b1"], ["a0"], ["a1", "a2"]);
        assert!(found[0].contains("in the training and in the test rows"));
        assert_eq!(found.len(), 1);
    }

    #[test]
    fn the_scans_of_a_sample_give_one_prediction() {
        let scans = view(
            "regression",
            [1.0, 5.0, 1.0, 1.0, 5.0],
            [1.0, 4.0, 2.0, 6.0, 5.0],
            None,
        );
        for (method, exclude, a) in [
            (RowReduction::Mean, false, 3.0),
            (RowReduction::Median, false, 2.0),
        ] {
            let mut view = scans.clone();
            view.aggregate(&units(method, exclude)).unwrap();
            assert_eq!(view.predictions.len(), 4);
            assert_eq!(view.predictions[..2], scans.predictions);
            let row = &view.predictions[2];
            assert_eq!(
                (row.fold_id.as_str(), row.partition.as_str()),
                ("fold0_agg", "val")
            );
            assert_eq!(
                (row.source_fold(), scans.predictions[0].source_fold()),
                ("fold0", "fold0")
            );
            assert_eq!(row.sample_ids.as_deref().unwrap(), ["a", "b"]);
            assert_eq!(row.sample_indices, [0, 1]);
            assert_eq!((&row.y_pred, &row.y_true), (&vec![a, 4.5], &vec![1.0, 5.0]));
            let rmse = (((a - 1.0).powi(2) + 0.25) / 2.0).sqrt();
            assert!((row.val_score.unwrap() - rmse).abs() < 1e-12);
            assert_eq!(row.val_score, row.test_score);
            assert_eq!(row.scores["val"]["mae"], json!((a - 1.0 + 0.5) / 2.0));
            assert_eq!(row.aggregation.as_ref().unwrap().unit_sizes, [3, 2]);
            // The scored rows alone give the summaries, and the files keep the new rows.
            let summaries = scans.linked_score_summaries().unwrap();
            assert_eq!(view.linked_score_summaries().unwrap(), summaries);
            let dir = std::env::temp_dir().join(format!("aggregated-{}-{a}", std::process::id()));
            std::fs::create_dir(&dir).unwrap();
            let NativeResultsView {
                manifest,
                score_set,
                predictions,
            } = view.clone();
            write_native_results(&dir, manifest, score_set, predictions).unwrap();
            assert_eq!(read_native_results(&dir).unwrap(), view);
            std::fs::remove_dir_all(&dir).unwrap();
            view.predictions.swap(1, 2);
            assert!(scored_rows(&view.predictions).is_err());
        }
        let mut far = view("regression", [1.0; 5], [1.0, 1.2, 1.1, 90.0, 0.9], None);
        for row in &mut far.predictions {
            row.sample_ids = Some(["a0", "a1", "a2", "a3", "a4"].map(String::from).into());
        }
        let mut one = units(RowReduction::Mean, true);
        one.unit_by_sample = (0..5).map(|i| (format!("a{i}"), "a".into())).collect();
        far.aggregate(&one).unwrap();
        assert!((far.predictions[2].y_pred[0] - 1.05).abs() < 1e-12);
        assert_eq!(
            far.predictions[2]
                .aggregation
                .as_ref()
                .unwrap()
                .outliers_excluded,
            1
        );
        one.unit_by_sample.remove("a3");
        let error = far.aggregate(&one).unwrap_err().to_string();
        assert!(error.contains("the row `a3` has no unit"), "{error}");
    }

    /// The scans of one sample have different targets, so the R2 of the fold has a value for them.
    #[test]
    fn one_sample_has_an_error_and_no_r2() {
        let mut scans = view(
            "regression",
            [1.0, 5.0, 1.0, 1.0, 5.0],
            [1.0, 4.0, 2.0, 6.0, 5.0],
            None,
        );
        scans.predictions[0].scores["val"]["r2"] = json!(0.5);
        let mut one = units(RowReduction::Mean, false);
        for unit in one.unit_by_sample.values_mut() {
            *unit = "a".into();
        }
        scans.aggregate(&one).unwrap();
        let scores = &scans.predictions[2].scores["val"];
        // The means are 3.6 and 2.6.
        assert!((scores["rmse"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        assert!(scores.get("r2").is_none(), "{scores}");
    }

    /// The scans `a1` and `b0` have no `fat`, and no scan of `b` has a `dry`. The missing cells
    /// hold numbers that would change every score.
    #[test]
    fn each_target_of_a_unit_counts_its_known_values() {
        let mut scans = view("regression", [0.0; 5], [0.0; 5], None);
        let two = |fat: [f64; 5], dry: [f64; 5]| {
            let cells = fat.into_iter().zip(dry);
            cells.flat_map(|(fat, dry)| [fat, dry]).collect::<Vec<_>>()
        };
        for row in &mut scans.predictions {
            row.target_width = 2;
            row.target_names = ["fat", "dry"].map(String::from).into();
            (row.y_true_shape, row.y_pred_shape) = (vec![5, 2], vec![5, 2]);
            // In the order of the rows: a0 b0 a1 a2 b1.
            row.y_true = two([1.0, 99.0, 99.0, 2.0, 5.0], [7.0, 99.0, 7.0, 7.0, 99.0]);
            row.y_pred = two([1.0, 4.0, 2.0, 6.0, 5.0], [8.0, 1.0, 8.0, 8.0, 1.0]);
            let known = two([1.0, 0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0, 0.0]);
            row.y_true_mask = Some(known.iter().map(|cell| *cell == 1.0).collect());
        }
        scans.aggregate(&units(RowReduction::Mean, false)).unwrap();
        let row = &scans.predictions[2];
        assert_eq!(row.y_true, [1.5, 7.0, 5.0, 0.0]);
        assert_eq!(row.y_true_mask, Some(vec![true, true, true, false]));
        assert_eq!(row.y_pred, [3.0, 8.0, 4.5, 1.0]);
        // Errors of 1.5 and 0.5 for `fat`, and of 1 for the one known `dry`.
        let fat = (1.5_f64.powi(2) / 2.0 + 0.5_f64.powi(2) / 2.0).sqrt();
        for (name, score) in [
            ("rmse:fat", fat),
            ("rmse:dry", 1.0),
            ("rmse", (fat + 1.0) / 2.0),
            ("mae", 1.0),
        ] {
            let found = row.scores["val"][name].as_f64().unwrap();
            assert!((found - score).abs() < 1e-12, "{name}: {found}");
        }
        assert_eq!(row.val_score, row.scores["val"]["rmse"].as_f64());
    }

    #[test]
    fn classes_give_a_mean_probability_or_a_vote() {
        // Two scans of `a` are nearly undecided for class 0, and one is sure of class 1.
        let proba = [0.51, 0.49, 0.2, 0.8, 0.51, 0.49, 0.03, 0.97, 0.4, 0.6];
        let scans = view(
            "classification",
            [1.0; 5],
            [0.0, 1.0, 0.0, 1.0, 1.0],
            Some(proba),
        );
        let aggregated = |method| {
            let mut view = scans.clone();
            view.aggregate(&units(method, true)).unwrap();
            view.predictions.swap_remove(2)
        };
        let mean = aggregated(RowReduction::Mean);
        assert_eq!(mean.y_pred, [1.0, 1.0]);
        assert!((mean.y_proba[0] - 0.35).abs() < 1e-12);
        assert_eq!(
            mean.scores["val"],
            json!({"accuracy": 1.0, "accuracy:y": 1.0})
        );
        let vote = aggregated(RowReduction::Vote);
        assert_eq!((vote.y_pred, vote.y_proba), (vec![0.0, 1.0], vec![]));
        assert_eq!(vote.val_score, Some(0.5));
    }
}
