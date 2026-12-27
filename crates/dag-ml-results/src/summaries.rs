//! Descriptive score summaries over a linked V2 projection. Values come from
//! the displayed primary scores; nothing is rescored, ranked or selected.
use std::collections::{BTreeMap, BTreeSet};

use super::units::UnitEvidence;
use dag_ml_core::oof::PredictionPartition;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{validation, NativePredictionRow, NativeResultsView, Result, ScoreLink, ScorePurpose};

/// Cross-validation and refit scores of one variant and prediction output.
///
/// Score maps go from partition (`train`, `val`, `test`) to metric name.
/// A fold mean requires a measurement on every fold. Auxiliary metrics
/// missing on some folds are absent from this summary, but stay in the rows.
/// So is a primary `r2` in `val`: a validation fold with one true value has none.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LinkedScoreSummary {
    /// Variant of the prediction rows, including rows whose report is untagged.
    pub variant_id: String,
    /// Node that produced the primary reports.
    pub producer_node: String,
    /// Output port of the primary reports, when the producer named one.
    pub producer_port: Option<String>,
    /// Metric displayed by every row of the group.
    pub metric: String,
    /// Task type of every row of the group.
    pub task_type: String,
    /// Distinct concrete folds; validation folds only for the `macro` basis.
    pub cv_fold_count: usize,
    /// Unweighted fold means, or the exact native macro validation scores.
    pub cv_scores: BTreeMap<String, BTreeMap<String, f64>>,
    /// Measurements of the refitted model, never its validation context.
    pub final_scores: BTreeMap<String, BTreeMap<String, f64>>,
    /// Origin of `cv_scores`: `fold_mean`, `macro` or `none`.
    pub cv_basis: &'static str,
    /// Validation score eligible for selection. A descriptive fold mean is never substituted.
    pub selection_val_score: Option<f64>,
    /// Origin of the selection score: `oof`, `macro`, `single_fold` or `none`.
    pub selection_basis: &'static str,
    /// Explicit statistical axis used for selection when it differs from the physical rows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selection_level: Option<dag_ml_core::PredictionLevel>,
    /// Ordered validation observations, targets and weights by fold, when recorded in full.
    pub validation_fingerprint: Option<String>,
}

impl NativeResultsView {
    /// Summarize linked scores by variant, producer node and producer port.
    ///
    /// Each row contributes only the score of its own partition, scoped by the
    /// linked report. `avg` and `w_avg` ensembles are not folds and are left
    /// out of the means. Selection uses the linked validation `avg`, a sole
    /// validation fold or an explicit `macro` report. The latter replaces the
    /// fold means when folds have different label definitions. Results are ordered by group key.
    /// Unlinked views and ambiguous or incompatible groups are refused.
    pub fn linked_score_summaries(&self) -> Result<Vec<LinkedScoreSummary>> {
        if self.manifest.get("score_links").is_none() {
            return Err(validation("score summaries require manifest.score_links"));
        }
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for row in super::aggregated::scored_rows(&self.predictions)? {
            let link = primary_link(row)?;
            let key = (
                row.variant_id.as_str(),
                link.report.producer_node.as_str(),
                link.report.producer_port.as_deref(),
            );
            groups.entry(key).or_default().push((row, link));
        }
        let units = if self.manifest.get("independent_units").is_some() {
            let scores = dag_ml_core::ScoreSet::deserialize(&self.score_set)
                .map_err(|error| validation(format!("invalid selection reports: {error}")))?;
            UnitEvidence::from_scores(&self.manifest, scores)?
        } else {
            None
        };
        groups
            .into_iter()
            .map(|(key, rows)| summarize(key, &rows, units.as_ref()))
            .collect()
    }
}

pub(super) fn primary_link(row: &NativePredictionRow) -> Result<&ScoreLink> {
    row.score_links
        .as_ref()
        .and_then(|links| match row.partition.as_str() {
            "train" => links.train.as_ref(),
            "val" => links.val.as_ref(),
            "test" => links.test.as_ref(),
            _ => None,
        })
        .ok_or_else(|| validation("score summaries require a primary score link on every row"))
}

fn primary_scores(row: &NativePredictionRow) -> BTreeMap<String, f64> {
    row.scores
        .get(&row.partition)
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(metric, value)| {
            let value = value.as_f64().filter(|value| value.is_finite())?;
            Some((metric.clone(), value))
        })
        .collect()
}

/// Fingerprint only the comparison population. Predictions and held-out labels
/// must never affect eligibility. Read each validation row once in fold order.
/// Without a hidden truth value the dense encoding is unchanged. Otherwise each
/// value records its validity, and a hidden placeholder is never hashed.
fn validation_fingerprint(
    folds: &BTreeMap<&str, &NativePredictionRow>,
    units: Option<&UnitEvidence>,
) -> Option<String> {
    fn text(hash: &mut Sha256, value: &str) {
        hash.update((value.len() as u64).to_le_bytes());
        hash.update(value.as_bytes());
    }

    let first = folds.first_key_value()?.1;
    let width = first.target_names.len();
    let hidden = folds.values().any(|row| {
        row.y_true_mask
            .as_ref()
            .is_some_and(|mask| mask.contains(&false))
    });
    let mut hash = Sha256::new();
    hash.update(if hidden {
        b"dag-ml.validation-observations.v2\0"
    } else {
        b"dag-ml.validation-observations.v1\0"
    });
    if let Some(units) = units {
        hash.update(b"independent_unit_id\0");
        hash.update([u8::from(
            units.method() == dag_ml_core::AggregationMethod::Vote,
        )]);
    }
    hash.update((width as u64).to_le_bytes());
    for name in &first.target_names {
        text(&mut hash, name);
    }
    for (fold, row) in folds {
        let ids = row.sample_ids.as_deref()?;
        if !row.arrays_present
            || ids.is_empty()
            || width == 0
            || row.y_true.len() != ids.len().checked_mul(width)?
            || (!row.weights.is_empty() && row.weights.len() != ids.len())
            || row
                .y_true_mask
                .as_ref()
                .is_some_and(|mask| mask.len() != row.y_true.len())
        {
            return None;
        }
        text(&mut hash, fold);
        hash.update((ids.len() as u64).to_le_bytes());
        hash.update([u8::from(!row.weights.is_empty())]);
        for (i, (id, values)) in ids.iter().zip(row.y_true.chunks_exact(width)).enumerate() {
            text(&mut hash, id);
            if let Some(units) = units {
                text(&mut hash, units.group_id(id)?);
            }
            for (j, value) in values.iter().enumerate() {
                if hidden {
                    let observed = row
                        .y_true_mask
                        .as_ref()
                        .is_none_or(|mask| mask[i * width + j]);
                    hash.update([u8::from(observed)]);
                    if !observed {
                        continue;
                    }
                }
                hash.update(value.to_le_bytes());
            }
            if let Some(weight) = row.weights.get(i) {
                hash.update(weight.to_le_bytes());
            }
        }
    }
    Some(format!("{:x}", hash.finalize()))
}

fn summarize(
    (variant_id, producer_node, producer_port): (&str, &str, Option<&str>),
    rows: &[(&NativePredictionRow, &ScoreLink)],
    units: Option<&UnitEvidence>,
) -> Result<LinkedScoreSummary> {
    let refuse = |reason: &str| {
        Err(validation(format!(
            "cannot summarize scores of variant {variant_id:?}, output {producer_node:?}.{producer_port:?}: {reason}"
        )))
    };
    let first = rows[0].0;
    // `fold.inner.0` serves the stack that reads this model. Its rows are rows of `fold` too.
    // `stacking.refit.inner.0` serves the final model of the stack, and belongs to no fold.
    let folds: BTreeSet<&str> = rows
        .iter()
        .filter_map(|(_, link)| Some(link.report.fold_id.as_ref()?.as_str()))
        .collect();
    let inner = |fold: &str| {
        let mut cuts = fold.match_indices(".inner.");
        fold.starts_with("stacking.refit") || cuts.any(|(end, _)| folds.contains(&fold[..end]))
    };
    let mut scopes = BTreeSet::new();
    let mut macro_scores = None;
    let mut validation = BTreeMap::new();
    let mut pooled = None;
    let mut final_scores = BTreeMap::new();
    // Partition -> metric -> fold, so that means do not depend on row order.
    let mut fold_scores = BTreeMap::<String, BTreeMap<String, BTreeMap<&str, f64>>>::new();
    for &(row, link) in rows {
        if row.metric != first.metric
            || row.task_type != first.task_type
            || row.target_width != first.target_width
            || row.target_names != first.target_names
        {
            return refuse("rows disagree on metric, task type or target axis");
        }
        let fold = link.report.fold_id.as_ref().map(|fold| fold.as_str());
        // Checked before uniqueness: a `w_avg` row may display the `avg` report.
        if matches!(fold, Some("avg" | "w_avg")) {
            if fold == Some("avg")
                && row.partition == "val"
                && row.fold_id == "avg"
                && pooled.replace(row).is_some()
            {
                return refuse("ambiguous validation average");
            }
            continue;
        }
        if !scopes.insert((row.partition.as_str(), fold)) {
            return refuse("several rows have the same primary partition and fold");
        }
        if fold.is_some_and(inner) {
            continue;
        }
        let scores = primary_scores(row);
        if fold == Some("macro") {
            if row.partition != "val"
                || row.arrays_present
                || link.purpose != ScorePurpose::ModelSelection
            {
                return refuse("a macro report must be a score-only validation selection");
            }
            macro_scores = Some(scores);
            continue;
        }
        if link.purpose != ScorePurpose::Measurement {
            return refuse("fold and refit scores must be measurements");
        }
        if (row.fold_id == "final") != fold.is_none() {
            return refuse("refit rows and refit reports disagree");
        }
        match (&link.report.partition, fold) {
            (
                PredictionPartition::Train
                | PredictionPartition::Validation
                | PredictionPartition::Test,
                Some(fold),
            ) => {
                if row.partition == "val" {
                    validation.insert(fold, row);
                }
                let metrics = fold_scores.entry(row.partition.clone()).or_default();
                for (metric, value) in scores {
                    metrics.entry(metric).or_default().insert(fold, value);
                }
            }
            (PredictionPartition::Final | PredictionPartition::Test, None) => {
                if !scores.is_empty() {
                    final_scores.insert(row.partition.clone(), scores);
                }
            }
            _ => return refuse("a primary report is neither a fold nor a refit measurement"),
        }
    }

    let cv_fold_count = scopes
        .iter()
        .filter(|(partition, _)| macro_scores.is_none() || *partition == "val")
        .filter_map(|(_, fold)| *fold)
        .filter(|fold| *fold != "macro" && !inner(fold))
        .collect::<BTreeSet<_>>()
        .len();
    let (cv_scores, cv_basis) = match macro_scores {
        Some(scores) => (BTreeMap::from([("val".to_owned(), scores)]), "macro"),
        None if fold_scores.is_empty() => (BTreeMap::new(), "none"),
        None => {
            // Each map is keyed by a subset of the union of observed folds.
            // Equal cardinality therefore proves identical fold identities.
            for (partition, metrics) in &mut fold_scores {
                metrics.retain(|_, folds| folds.len() == cv_fold_count);
                let undefined = partition == "val" && first.metric == "r2";
                if !undefined && !metrics.contains_key(&first.metric) {
                    return refuse("primary metric must cover the same folds in every partition");
                }
            }
            (
                fold_scores
                    .into_iter()
                    .map(|(partition, metrics)| {
                        let means = metrics
                            .into_iter()
                            .map(|(metric, folds)| {
                                let count = folds.len() as f64;
                                (metric, folds.values().map(|value| value / count).sum())
                            })
                            .collect();
                        (partition, means)
                    })
                    .collect(),
                "fold_mean",
            )
        }
    };
    let val_score = |row: &NativePredictionRow| match units {
        Some(units) => units.selection_score(row).map(Some),
        None => Ok(row.val_score),
    };
    let (selection_basis, selection_val_score) = match (cv_basis, pooled) {
        ("macro", Some(_)) => return refuse("validation cannot mix macro and pooled OOF scores"),
        ("macro", None) if units.is_some() => {
            return refuse("group selection requires validation measurements")
        }
        ("macro", None) => ("macro", cv_scores["val"].get(&first.metric).copied()),
        (_, Some(row)) => ("oof", val_score(row)?),
        (_, None) if validation.len() == 1 => (
            "single_fold",
            val_score(
                validation
                    .first_key_value()
                    .expect("single validation fold")
                    .1,
            )?,
        ),
        _ => ("none", None),
    };
    Ok(LinkedScoreSummary {
        variant_id: variant_id.to_owned(),
        producer_node: producer_node.to_owned(),
        producer_port: producer_port.map(str::to_owned),
        metric: first.metric.clone(),
        task_type: first.task_type.clone(),
        cv_fold_count,
        cv_scores,
        final_scores,
        cv_basis,
        selection_val_score,
        selection_basis,
        selection_level: units.map(|_| dag_ml_core::PredictionLevel::Group),
        validation_fingerprint: validation_fingerprint(&validation, units),
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{score_links, SCORE_LINKS_SCHEMA};

    /// A score-only row whose primary report has the given fold (`None` = refit).
    fn row(variant: &str, role: &str, fold: Option<&str>, rmse: f64) -> NativePredictionRow {
        let mut row = serde_json::from_value(json!({
            "dataset": "d", "config_name": "c", "variant_id": variant, "model_name": "m",
            "partition": role, "fold_id": fold.unwrap_or("final"), "refit_context": "",
            "sample_indices": [], "sample_ids": [], "y_true": [], "y_pred": [], "y_proba": [],
            "y_true_shape": [], "y_pred_shape": [], "y_proba_shape": [], "weights": [],
            "arrays_present": false, "scores": {}, "score_links": {},
            "metric": "rmse", "task_type": "regression", "target_width": 1, "target_names": ["y"]
        }))
        .unwrap();
        attach(&mut row, role, fold, rmse, ScorePurpose::Measurement);
        row
    }

    /// Display one score role, with cross-fold ensembles left untagged as in DAG reports.
    fn attach(
        row: &mut NativePredictionRow,
        role: &str,
        fold: Option<&str>,
        rmse: f64,
        purpose: ScorePurpose,
    ) {
        let partition = match (role, fold) {
            ("train", None) => "final",
            ("val", _) => "validation",
            _ => role,
        };
        let ensemble = matches!(fold, Some("avg" | "w_avg"));
        let report = serde_json::from_value(json!({
            "producer_node": "model", "producer_port": "oof", "partition": partition,
            "variant_id": (!ensemble).then_some(&row.variant_id),
            "fold_id": fold, "level": "sample"
        }))
        .unwrap();
        row.scores.insert(role.to_owned(), json!({"rmse": rmse}));
        let links = row.score_links.as_mut().unwrap();
        let (link, scalar) = match role {
            "train" => (&mut links.train, &mut row.train_score),
            "val" => (&mut links.val, &mut row.val_score),
            _ => (&mut links.test, &mut row.test_score),
        };
        *link = Some(ScoreLink { report, purpose });
        *scalar = Some(rmse);
    }

    fn macro_row(variant: &str, rmse: f64) -> NativePredictionRow {
        let mut row = row(variant, "val", Some("macro"), rmse);
        attach(
            &mut row,
            "val",
            Some("macro"),
            rmse,
            ScorePurpose::ModelSelection,
        );
        row
    }

    /// Build a view that satisfies the reader's own link validation.
    fn view(predictions: Vec<NativePredictionRow>) -> NativeResultsView {
        let mut reports = BTreeMap::new();
        for row in &predictions {
            let links = row.score_links.as_ref().unwrap();
            for (role, link) in [
                ("train", &links.train),
                ("val", &links.val),
                ("test", &links.test),
            ] {
                let Some(link) = link else { continue };
                let mut report = serde_json::to_value(&link.report).unwrap();
                report["row_count"] = json!(2);
                report["target_width"] = json!(row.target_width);
                report["target_names"] = json!(row.target_names);
                report["metrics"] = row.scores[role].clone();
                reports.insert(link.report.clone(), report);
            }
        }
        let reports = reports.into_values().collect::<Vec<_>>();
        let manifest = json!({"score_links": SCORE_LINKS_SCHEMA});
        let score_set = json!({"plan_id": "p", "schema_version": 2, "reports": reports});
        score_links::validate(&manifest, &score_set, &predictions).unwrap();
        NativeResultsView {
            manifest,
            score_set,
            predictions,
        }
    }

    fn assert_refused(view: &NativeResultsView, reason: &str) {
        let error = view.linked_score_summaries().unwrap_err().to_string();
        assert!(error.contains(reason), "{error} did not contain {reason}");
    }

    #[test]
    fn fold_means_exclude_ensembles_refits_and_contextual_scores() {
        // Counting this test context again would move the test mean away from 7.
        let mut first = row("v", "val", Some("fold0"), 1.0);
        attach(
            &mut first,
            "test",
            Some("fold0"),
            9.0,
            ScorePurpose::Measurement,
        );
        // Only one fold observes MAE.
        let mut second = row("v", "val", Some("fold1"), 3.0);
        second.scores["val"]["mae"] = json!(0.25);
        // The pooled OOF score of unequal folds differs from their mean, 2.
        let mut weighted = row("v", "val", Some("avg"), 2.5);
        weighted.fold_id = "w_avg".into();
        let mut refit = row("v", "test", None, 4.0);
        attach(
            &mut refit,
            "val",
            Some("avg"),
            2.5,
            ScorePurpose::ModelSelection,
        );
        let summaries = view(vec![
            first,
            second,
            row("v", "test", Some("fold0"), 9.0),
            row("v", "test", Some("fold1"), 5.0),
            // The inner folds of a stack are no folds of the cross-validation.
            row("v", "val", Some("fold0.inner.0"), 50.0),
            row("v", "val", Some("fold0.inner.1"), 70.0),
            row("v", "train", Some("stacking.refit.inner.fold0"), 80.0),
            row("v", "val", Some("avg"), 2.5),
            weighted,
            row("v", "test", Some("avg"), 6.5),
            row("v", "test", Some("w_avg"), 6.0),
            row("v", "train", None, 0.5),
            refit,
        ])
        .linked_score_summaries()
        .unwrap();
        assert_eq!(
            serde_json::to_value(summaries).unwrap(),
            json!([{
                "variant_id": "v", "producer_node": "model", "producer_port": "oof",
                "metric": "rmse", "task_type": "regression", "cv_fold_count": 2,
                "cv_scores": {"val": {"rmse": 2.0}, "test": {"rmse": 7.0}},
                "final_scores": {"train": {"rmse": 0.5}, "test": {"rmse": 4.0}},
                "cv_basis": "fold_mean", "selection_basis": "oof",
                "selection_val_score": 2.5, "validation_fingerprint": null
            }])
        );
    }

    /// DAG-ML withholds the R2 of a validation fold with one true value. The pooled score stays available.
    #[test]
    fn an_undefined_fold_r2_has_no_mean_and_keeps_the_pooled_selection_score() {
        let mut rows = vec![
            row("v", "val", Some("fold0"), 1.0),
            row("v", "val", Some("fold1"), 3.0),
            row("v", "val", Some("avg"), 2.5),
        ];
        for row in &mut rows {
            row.metric = "r2".into();
            row.val_score = None;
        }
        rows[2]
            .scores
            .insert("val".into(), json!({"rmse": 2.5, "r2": 0.75}));
        rows[2].val_score = Some(0.75);
        let summary = view(rows).linked_score_summaries().unwrap().remove(0);
        assert_eq!(
            serde_json::to_value(&summary.cv_scores).unwrap(),
            json!({"val": {"rmse": 2.0}})
        );
        assert_eq!(
            (summary.selection_basis, summary.selection_val_score),
            ("oof", Some(0.75))
        );
    }

    #[test]
    fn validation_scope_tracks_observations_and_targets_but_never_predictions_or_test() {
        let mut a = row("v", "val", Some("fold0"), 1.0);
        a.arrays_present = true;
        a.sample_ids = Some(vec!["s1".into(), "s2".into()]);
        a.sample_indices = vec![0, 1];
        a.y_true = vec![1.0, 3.0];
        a.y_pred = vec![2.0, 2.0];
        a.y_true_shape = vec![2];
        a.y_pred_shape = vec![2];
        let fingerprint = |rows| {
            view(rows).linked_score_summaries().unwrap()[0]
                .validation_fingerprint
                .clone()
                .unwrap()
        };
        let expected = fingerprint(vec![a.clone()]);
        let single = &view(vec![a.clone()]).linked_score_summaries().unwrap()[0];
        assert_eq!(
            (single.selection_basis, single.selection_val_score),
            ("single_fold", Some(1.0))
        );
        let test = row("v", "test", None, 1e5);
        a.y_pred = vec![0.0, 4.0];
        assert_eq!(fingerprint(vec![a.clone(), test]), expected);
        let mut changed = a.clone();
        changed.y_true[1] = -3.0;
        assert_ne!(fingerprint(vec![changed]), expected);
        let mut changed = a.clone();
        changed.weights = vec![1.0, 1.0];
        assert_ne!(fingerprint(vec![changed]), expected);
        let mut changed = a.clone();
        changed.sample_ids.as_mut().unwrap().reverse();
        assert_ne!(fingerprint(vec![changed]), expected);
        let mut other = a.clone();
        other.fold_id = "fold1".into();
        attach(
            &mut other,
            "val",
            Some("fold1"),
            1.0,
            ScorePurpose::Measurement,
        );
        assert_ne!(fingerprint(vec![other.clone()]), expected);
        let two = view(vec![a.clone(), other.clone()])
            .linked_score_summaries()
            .unwrap();
        assert_eq!(two[0].selection_val_score, None);
        assert_eq!(
            two[0].validation_fingerprint,
            Some(fingerprint(vec![other, a]))
        );
    }

    #[test]
    fn hidden_truth_is_never_fingerprinted_as_an_observation() {
        let mut a = row("v", "val", Some("fold0"), 1.0);
        a.arrays_present = true;
        a.sample_ids = Some(vec!["s1".into(), "s2".into()]);
        a.sample_indices = vec![0, 1];
        a.y_true = vec![1.0, 0.0];
        a.y_pred = vec![2.0, 2.0];
        a.y_true_shape = vec![2];
        a.y_pred_shape = vec![2];
        let fingerprint = |row: &NativePredictionRow| {
            validation_fingerprint(&BTreeMap::from([("fold0", row)]), None)
        };
        let dense = fingerprint(&a).unwrap();
        // An all-observed mask describes the dense population.
        let mut masked = a.clone();
        masked.y_true_mask = Some(vec![true, true]);
        assert_eq!(fingerprint(&masked), Some(dense.clone()));
        // A hidden placeholder differs from an observed 0.0.
        masked.y_true_mask = Some(vec![true, false]);
        let hidden = fingerprint(&masked).unwrap();
        assert_ne!(hidden, dense);
        masked.y_true_mask = Some(vec![false, true]);
        assert_ne!(fingerprint(&masked).unwrap(), hidden);
        masked.y_true_mask = Some(vec![true]);
        assert_eq!(fingerprint(&masked), None);
    }

    #[test]
    fn incomplete_metrics_and_misaligned_folds_never_claim_complete_means() {
        let mut a = row("v", "val", Some("fold0"), 1.0);
        let mut b = row("v", "val", Some("fold1"), 3.0);
        a.scores["val"]["mae"] = json!(0.75);
        b.scores["val"]["mae"] = json!(0.25);
        let complete = view(vec![a.clone(), b.clone()]);
        let scores = complete.linked_score_summaries().unwrap();
        assert_eq!(scores[0].cv_scores["val"]["mae"], 0.5);
        let incomplete = view(vec![
            a.clone(),
            b.clone(),
            row("v", "test", Some("fold0"), 2.0),
            row("v", "test", Some("fold2"), 4.0),
        ]);
        assert_refused(&incomplete, "same folds");
        b.scores["val"] = json!({"mae": 0.25});
        b.val_score = None;
        assert_refused(&view(vec![a, b]), "primary metric");
    }

    #[test]
    fn variants_and_ports_stay_separate_in_a_stable_order() {
        let mut other_port = row("v1", "val", Some("fold0"), 3.0);
        let links = other_port.score_links.as_mut().unwrap();
        links.val.as_mut().unwrap().report.producer_port = Some("other".into());
        let mut stored = view(vec![
            row("v3", "val", Some("avg"), 4.0),
            row("v2", "val", Some("fold0"), 2.0),
            other_port,
            row("v1", "val", Some("fold0"), 1.0),
        ]);
        let summaries = stored.linked_score_summaries().unwrap();
        let observed = summaries
            .iter()
            .map(|summary| {
                (
                    summary.variant_id.as_str(),
                    summary.producer_port.as_deref(),
                    summary.cv_scores.get("val").map(|scores| scores["rmse"]),
                    summary.cv_fold_count,
                    summary.cv_basis,
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            observed,
            [
                ("v1", Some("oof"), Some(1.0), 1, "fold_mean"),
                ("v1", Some("other"), Some(3.0), 1, "fold_mean"),
                ("v2", Some("oof"), Some(2.0), 1, "fold_mean"),
                ("v3", Some("oof"), None, 0, "none"),
            ]
        );
        stored.predictions.reverse();
        assert_eq!(stored.linked_score_summaries().unwrap(), summaries);
    }

    #[test]
    fn macro_report_replaces_fold_means_without_pooling() {
        let summaries = view(vec![
            row("v", "val", Some("fold0"), 0.2),
            row("v", "val", Some("fold1"), 0.4),
            row("v", "test", Some("fold0"), 0.6),
            row("v", "test", Some("fold2"), 0.6),
            macro_row("v", 0.9),
            row("v", "test", None, 0.7),
        ])
        .linked_score_summaries()
        .unwrap();
        assert_eq!(summaries.len(), 1);
        let summary = &summaries[0];
        assert_eq!((summary.cv_basis, summary.cv_fold_count), ("macro", 2));
        assert_eq!(json!(summary.cv_scores), json!({"val": {"rmse": 0.9}}));
        assert_eq!(json!(summary.final_scores), json!({"test": {"rmse": 0.7}}));
    }

    #[test]
    fn unlinked_views_are_refused() {
        let mut unlinked = view(vec![row("v", "val", Some("fold0"), 1.0)]);
        unlinked.manifest = json!({});
        unlinked.predictions[0].score_links = None;
        assert_refused(&unlinked, "require manifest.score_links");
    }

    #[test]
    fn ambiguous_or_incompatible_groups_are_refused() {
        let fold = |name, rmse| row("v", "val", Some(name), rmse);
        assert_refused(
            &view(vec![fold("fold0", 1.0), fold("fold0", 1.0)]),
            "same primary partition and fold",
        );
        assert_refused(
            &view(vec![macro_row("v", 1.0), macro_row("v", 1.0)]),
            "same primary partition and fold",
        );

        let mut metric = fold("fold1", 1.0);
        metric.metric = "mse".into();
        metric.val_score = None;
        let mut task = fold("fold1", 1.0);
        task.task_type = "classification".into();
        let mut axis = fold("fold1", 1.0);
        axis.target_names = vec!["other".into()];
        for changed in [metric, task, axis] {
            assert_refused(
                &view(vec![fold("fold0", 1.0), changed]),
                "metric, task type or target axis",
            );
        }

        assert_refused(
            &view(vec![fold("macro", 1.0)]),
            "score-only validation selection",
        );
        let mut selection = fold("fold0", 1.0);
        attach(
            &mut selection,
            "val",
            Some("fold0"),
            1.0,
            ScorePurpose::ModelSelection,
        );
        assert_refused(&view(vec![selection]), "must be measurements");
        let mut refit = row("v", "test", Some("fold0"), 1.0);
        refit.fold_id = "final".into();
        assert_refused(&view(vec![refit]), "refit reports disagree");
    }
}
