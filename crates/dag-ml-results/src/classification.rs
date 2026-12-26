//! An optional, fixed training vocabulary for a linked nominal output.
//! Integer names travel as canonical decimals to survive JSON bindings.
//! Schema 3 declares multi-target binary indicator decisions: every named
//! target column shares the one fixed int64 0/1 axis.

use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{metrics::probability_class, oof::PredictionPartition, ClassVocabulary};
use serde::{Deserialize, Deserializer};
use serde_json::Value;

use super::{validation, NativePredictionRow, NativeResultsView, Result};

/// Report profile required of every score linked from a schema 3 row, and
/// refused on any other row. Values are computed by DAG-ML core only.
pub(super) use dag_ml_core::BINARY_TARGETS_PROFILE;

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Ensemble {
    HardVote,
    MeanProbability,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Axis {
    schema_version: u32,
    producer_node: String,
    producer_port: Option<String>,
    variant_id: String,
    label_type: String,
    class_labels: Vec<usize>,
    label_names: Vec<String>,
    /// Schema 2 extends only the Test truth dictionary, after the last fitted ID.
    #[serde(default)]
    held_out_label_names: Vec<String>,
    /// Schema 3 only: the ordered target axis of every bound row.
    #[serde(default, deserialize_with = "present")]
    target_names: Option<Vec<String>>,
    ensemble: Ensemble,
}

/// An explicit `null` is refused instead of being read as an absent field.
fn present<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<Vec<String>>, D::Error> {
    Vec::deserialize(deserializer).map(Some)
}

type Scope<'a> = (&'a str, Option<&'a str>, &'a str);

impl Axis {
    fn scope(&self) -> Scope<'_> {
        (
            &self.producer_node,
            self.producer_port.as_deref(),
            &self.variant_id,
        )
    }

    fn vocabulary(&self) -> Result<ClassVocabulary> {
        if self.target_names.is_some() != (self.schema_version == 3) {
            return Err(validation(
                "ordered target names belong only to the binary indicator class axis",
            ));
        }
        if !matches!(
            (self.schema_version, self.held_out_label_names.is_empty()),
            (1, true) | (2, false) | (3, true)
        ) {
            return Err(validation(
                "invalid class axis version for the held-out dictionary",
            ));
        }
        if let Some(targets) = &self.target_names {
            if self.label_type != "int64"
                || self.class_labels != [0, 1]
                || self.label_names != ["0", "1"]
                || self.ensemble != Ensemble::HardVote
                || targets.len() < 2
                || targets.iter().any(|name| name.trim().is_empty())
                || targets.iter().collect::<BTreeSet<_>>().len() != targets.len()
            {
                return Err(validation(
                    "a binary indicator class axis requires int64 IDs [0, 1] named \"0\" and \"1\", hard votes and at least two unique named targets",
                ));
            }
        }
        let decode = |name: &String| match self.label_type.as_str() {
            "str" => Ok(Value::String(name.clone())),
            "int64" => name
                .parse::<i64>()
                .ok()
                .filter(|value| value.to_string() == *name)
                .map(Value::from)
                .ok_or_else(|| validation("class names require canonical signed int64 decimals")),
            _ => Err(validation("unknown class label type")),
        };
        if !self.held_out_label_names.is_empty() {
            let mut names = self.label_names.iter().collect::<BTreeSet<_>>();
            for name in &self.held_out_label_names {
                decode(name)?;
                if !names.insert(name) {
                    return Err(validation(
                        "held-out labels must be unique and absent from training",
                    ));
                }
            }
        }
        let vocabulary = ClassVocabulary {
            schema_version: 1,
            class_labels: self.class_labels.clone(),
            label_names: self
                .label_names
                .iter()
                .map(decode)
                .collect::<Result<Vec<_>>>()?,
        };
        vocabulary
            .validate()
            .map_err(|error| validation(format!("invalid class vocabulary: {error}")))?;
        Ok(vocabulary)
    }

    fn check(&self, row: &NativePredictionRow, observed: &mut BTreeSet<usize>) -> Result<()> {
        if let Some(targets) = &self.target_names {
            return check_indicator(row, targets);
        }
        let count = row.y_pred.len();
        let width = self.class_labels.len();
        if row.task_type != "classification"
            || row.target_width != 1
            || !row.arrays_present
            || count == 0
            || count != row.y_true.len()
            || row.y_true_mask.is_some() && row.partition != "test"
            || row
                .y_pred
                .iter()
                .any(|value| value.fract() != 0.0 || *value < 0.0 || *value >= width as f64)
        {
            return Err(validation(
                "class decisions and truth must be observed IDs on the declared axis",
            ));
        }
        let primary = row.primary_score_link().expect("checked linked row");
        let held_out =
            row.partition == "test" && primary.report.partition == PredictionPartition::Test;
        for &value in &row.y_true {
            if value.fract() != 0.0 || value < 0.0 {
                return Err(validation("class truth must contain observed class IDs"));
            }
            if value >= width as f64 {
                if !held_out || value >= (width + self.held_out_label_names.len()) as f64 {
                    return Err(validation("class truth is outside its measured vocabulary"));
                }
                observed.insert(value as usize);
            }
        }
        let soft = self.ensemble == Ensemble::MeanProbability;
        if !soft {
            if !row.y_proba.is_empty() || !row.y_proba_shape.is_empty() {
                return Err(validation("a hard-vote output has no probability columns"));
            }
            return Ok(());
        }
        let average = matches!(
            primary.report.fold_id.as_ref().map(|id| id.as_str()),
            Some("avg" | "w_avg")
        );
        // A host can send class decisions without probabilities for folds that validate a
        // sample several times. Their average is a vote and has no distribution.
        // The final model is in no average, so it can have class decisions only.
        if (average && primary.report.partition == PredictionPartition::Validation
            || primary.report.fold_id.is_none())
            && row.y_proba.is_empty()
            && row.y_proba_shape.is_empty()
        {
            return Ok(());
        }
        if row.y_proba_shape != [count as i64, width as i64] {
            return Err(validation(
                "class probabilities must cover the exact sample and vocabulary axes",
            ));
        }
        let ensemble = average
            && matches!(
                primary.report.partition,
                PredictionPartition::Train | PredictionPartition::Test
            );
        for (probabilities, point) in row.y_proba.chunks_exact(width).zip(&row.y_pred) {
            let best = probability_class(probabilities.iter().copied())
                .map_err(|error| validation(format!("invalid probability row: {error}")))?;
            // The column of a vocabulary of one class is this class, and not the second of two.
            let best = if width == 1 { 0 } else { best };
            if ensemble && *point != best as f64 {
                return Err(validation(
                    "soft class decision differs from the aligned probability mean",
                ));
            }
        }
        Ok(())
    }
}

/// Every truth and decision cell is an exact `0.0` or `1.0` on the declared
/// sample and target axes. Indicator rows carry neither masks nor probabilities.
fn check_indicator(row: &NativePredictionRow, targets: &[String]) -> Result<()> {
    let shape = [row.sample_indices.len() as i64, targets.len() as i64];
    let binary = |value: &f64| *value == 0.0 || *value == 1.0;
    if row.task_type != "classification"
        || !row.arrays_present
        || row.sample_indices.is_empty()
        || row.target_names != targets
        || row.y_true_shape != shape
        || row.y_pred_shape != shape
        || row.y_true_mask.is_some()
        || !row.y_proba.is_empty()
        || !row.y_proba_shape.is_empty()
        || !row.y_true.iter().chain(&row.y_pred).all(binary)
    {
        return Err(validation(
            "binary indicator decisions and truth must be exact 0/1 cells on the declared sample and target axes",
        ));
    }
    Ok(())
}

/// Is this linked row bound to the binary indicator axis of its exact
/// producer, output port and variant? Call after [`validate`] accepted the axes.
pub(super) fn is_indicator(manifest: &Value, row: &NativePredictionRow) -> bool {
    axis_for(manifest, row).is_some_and(|axis| axis["schema_version"] == 3)
}

fn axis_for<'a>(manifest: &'a Value, row: &NativePredictionRow) -> Option<&'a Value> {
    let (node, port, variant) = scope(row)?;
    manifest
        .get("classification_axes")?
        .as_array()?
        .iter()
        .find(|axis| {
            axis["producer_node"] == node
                && axis["producer_port"].as_str() == port
                && axis["variant_id"] == variant
        })
}

fn scope(row: &NativePredictionRow) -> Option<Scope<'_>> {
    let report = &row.primary_score_link()?.report;
    Some((
        report.producer_node.as_str(),
        report.producer_port.as_deref(),
        &row.variant_id,
    ))
}

impl NativeResultsView {
    /// Recover the typed vocabulary for the exact producer, output port and
    /// variant. Large int64 labels never pass through floating-point values.
    pub fn classification_vocabulary(
        &self,
        row: &NativePredictionRow,
    ) -> Result<Option<ClassVocabulary>> {
        self.classification_axis(row)
            .map(|axis| {
                Axis::deserialize(axis)
                    .map_err(|error| {
                        validation(format!("invalid fixed classification axis: {error}"))
                    })?
                    .vocabulary()
            })
            .transpose()
    }

    /// Resolve a linked prediction's fixed class axis without loading any estimator.
    /// A target-domain report has its own fold-specific interpretation instead.
    pub fn classification_axis(&self, row: &NativePredictionRow) -> Option<&Value> {
        axis_for(&self.manifest, row)
    }
}

pub(super) fn validate(manifest: &Value, rows: &[NativePredictionRow]) -> Result<()> {
    let Some(raw) = manifest.get("classification_axes") else {
        return Ok(());
    };
    let axes = Vec::<Axis>::deserialize(raw)
        .map_err(|error| validation(format!("invalid fixed classification axes: {error}")))?;
    let mut by_scope = BTreeMap::new();
    if axes.is_empty() {
        return Err(validation("empty classification axes"));
    }
    for axis in &axes {
        axis.vocabulary()?;
        if by_scope.insert(axis.scope(), axis).is_some() {
            return Err(validation("ambiguous classification axis"));
        }
    }
    let mut seen = BTreeMap::new();
    for row in rows {
        let key = scope(row)
            .ok_or_else(|| validation("classification axes require linked sample rows"))?;
        if let Some(axis) = by_scope.get(&key) {
            axis.check(row, seen.entry(key).or_default())?;
        } else if row.task_type == "classification" || !row.y_proba.is_empty() {
            return Err(validation("unbound classification output"));
        }
    }
    if seen.len() != by_scope.len() {
        return Err(validation(
            "classification axis has no matching sample rows",
        ));
    }
    if seen
        .iter()
        .any(|(key, labels)| labels.len() != by_scope[key].held_out_label_names.len())
    {
        return Err(validation(
            "unobserved labels in the held-out class dictionary",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{json, Value};

    use super::BINARY_TARGETS_PROFILE;
    use crate::{
        read_native_results, score_set_hash, write_native_results, NativePredictionRow,
        NativeResultsError, NativeResultsView, Result, SCORE_LINKS_SCHEMA,
    };

    /// Mean of the balanced accuracies of the two targets: (1 + 3/4) / 2.
    /// Only stored here; DAG-ML core owns the computation.
    const BALANCED: f64 = 7.0 / 8.0;

    /// One measured row and its linked report for producer `m` or `r`.
    fn measured(
        producer: &str,
        port: Option<&str>,
        (role, partition, fold): (&str, &str, Option<&str>),
        (metric, value): (&str, f64),
        body: Value,
    ) -> (Value, NativePredictionRow) {
        let key = json!({
            "producer_node":producer, "producer_port":port, "variant_id":"v",
            "partition":partition, "fold_id":fold, "level":"sample"
        });
        let mut row = json!({
            "dataset":"d", "config_name":"c", "variant_id":"v", "model_name":producer,
            "partition":role, "fold_id":fold.unwrap_or("final"), "refit_context":"",
            "y_proba":[], "y_proba_shape":[], "weights":[], "arrays_present":true,
            "val_score":null, "train_score":null, "test_score":null,
            "scores":{(role):{(metric):value}},
            "score_links":{(role):{"report":key.clone(), "purpose":"measurement"}},
            "metric":metric
        });
        row[format!("{role}_score")] = json!(value);
        let mut report = key;
        report["row_count"] = json!(body["sample_indices"].as_array().unwrap().len());
        report["target_width"] = body["target_width"].clone();
        report["target_names"] = body["target_names"].clone();
        report["metrics"] = json!({(metric): value});
        row.as_object_mut()
            .unwrap()
            .extend(body.as_object().unwrap().clone());
        (report, serde_json::from_value(row).unwrap())
    }

    fn fixture() -> (Value, Value, Vec<NativePredictionRow>) {
        let mut reports = Vec::new();
        let mut rows = Vec::new();
        for population in [("val", "validation", Some("fold0")), ("test", "test", None)] {
            let (mut report, row) = measured(
                "m",
                Some("oof"),
                population,
                ("balanced_accuracy", BALANCED),
                json!({
                    "task_type":"classification", "target_width":2, "target_names":["a","b"],
                    "sample_indices":[3,5,8], "sample_ids":["s3","s5","s8"],
                    "y_true":[0.0,1.0, 1.0,1.0, 0.0,0.0], "y_true_shape":[3,2],
                    "y_pred":[0.0,1.0, 1.0,0.0, 0.0,0.0], "y_pred_shape":[3,2]
                }),
            );
            report["metric_profile"] = json!(BINARY_TARGETS_PROFILE);
            reports.push(report);
            rows.push(row);
        }
        let scores = json!({"plan_id":"p", "schema_version":2, "reports":reports});
        let manifest = json!({
            "schema_version":2, "engine":"dag-ml", "score_links":SCORE_LINKS_SCHEMA,
            "files":{"score_set":"score_set.json", "predictions":"predictions.parquet"},
            "classification_axes":[{
                "schema_version":3, "variant_id":"v", "producer_node":"m", "producer_port":"oof",
                "label_type":"int64", "class_labels":[0,1], "label_names":["0","1"],
                "target_names":["a","b"], "ensemble":"hard_vote"
            }]
        });
        (manifest, scores, rows)
    }

    /// Write then read through the public surface in a fresh directory.
    fn publish(
        manifest: &Value,
        scores: &Value,
        rows: &[NativePredictionRow],
    ) -> Result<NativeResultsView> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dag-ml-indicator-axes-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&dir).unwrap();
        let mut manifest = manifest.clone();
        manifest["score_set_hash"] = json!(score_set_hash(scores));
        let result = write_native_results(&dir, manifest, scores.clone(), rows.to_vec())
            .and_then(|()| read_native_results(&dir));
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    fn refusal(result: Result<NativeResultsView>) -> String {
        match result {
            Err(NativeResultsError::Validation(message)) => message,
            other => panic!("expected a validation refusal, got {other:?}"),
        }
    }

    #[test]
    fn indicator_axis_round_trips_one_shared_binary_axis_for_every_target() {
        let (manifest, scores, mut rows) = fixture();
        // IEEE signed zero is still the numeric class zero in DAG scoring.
        rows[0].y_true[0] = -0.0;
        let view = publish(&manifest, &scores, &rows).unwrap();
        assert_eq!(view.predictions, rows);
        assert_eq!(view.score_set, scores);
        for row in &view.predictions {
            assert_eq!(
                view.classification_axis(row),
                Some(&manifest["classification_axes"][0])
            );
            let vocabulary = view.classification_vocabulary(row).unwrap().unwrap();
            assert_eq!(vocabulary.class_labels, vec![0, 1]);
            assert_eq!(vocabulary.label_names, vec![json!(0), json!(1)]);
        }
    }

    #[test]
    fn refuses_invalid_indicator_axes_and_cells() {
        let indicator_axis = "binary indicator class axis";
        let cells = "binary indicator decisions";
        for (case, expected) in [
            ("schema_one_with_targets", "target names belong only"),
            ("schema_two_with_targets", "target names belong only"),
            ("missing_targets", "target names belong only"),
            ("null_targets", "invalid fixed classification axes"),
            ("single_target", indicator_axis),
            ("duplicate_targets", indicator_axis),
            ("blank_target", indicator_axis),
            ("string_labels", indicator_axis),
            ("wide_axis", indicator_axis),
            ("renamed_classes", indicator_axis),
            ("soft_vote", indicator_axis),
            ("held_out", "held-out dictionary"),
            ("reordered_targets", cells),
            ("row_targets", cells),
            ("regression_row", cells),
            ("flat_decisions", cells),
            ("missing_sample", cells),
            ("masked_truth", cells),
            ("probabilities", cells),
            ("class_two_truth", cells),
            ("fractional_decision", cells),
            ("negative_truth", cells),
        ] {
            let (mut manifest, scores, mut rows) = fixture();
            let axis = &mut manifest["classification_axes"][0];
            match case {
                "schema_one_with_targets" => axis["schema_version"] = json!(1),
                "schema_two_with_targets" => {
                    axis["schema_version"] = json!(2);
                    axis["held_out_label_names"] = json!(["2"]);
                }
                "missing_targets" => {
                    axis.as_object_mut().unwrap().remove("target_names");
                }
                "null_targets" => axis["target_names"] = Value::Null,
                "single_target" => axis["target_names"] = json!(["a"]),
                "duplicate_targets" => axis["target_names"] = json!(["a", "a"]),
                "blank_target" => axis["target_names"] = json!(["a", " "]),
                "string_labels" => axis["label_type"] = json!("str"),
                "wide_axis" => {
                    axis["class_labels"] = json!([0, 1, 2]);
                    axis["label_names"] = json!(["0", "1", "2"]);
                }
                "renamed_classes" => axis["label_names"] = json!(["1", "0"]),
                "soft_vote" => axis["ensemble"] = json!("mean_probability"),
                "held_out" => axis["held_out_label_names"] = json!(["2"]),
                "reordered_targets" => axis["target_names"] = json!(["b", "a"]),
                "row_targets" => rows[0].target_names = vec!["a".into(), "c".into()],
                "regression_row" => rows[1].task_type = "regression".into(),
                "flat_decisions" => rows[0].y_pred_shape = vec![6],
                "missing_sample" => {
                    rows[0].sample_indices = vec![3, 5];
                    rows[0].sample_ids = Some(vec!["s3".into(), "s5".into()]);
                }
                "masked_truth" => rows[0].y_true_mask = Some(vec![true; 6]),
                "probabilities" => {
                    rows[0].y_proba = vec![0.5; 6];
                    rows[0].y_proba_shape = vec![3, 2];
                }
                "class_two_truth" => rows[0].y_true[1] = 2.0,
                "fractional_decision" => rows[1].y_pred[0] = 0.5,
                "negative_truth" => rows[0].y_true[0] = -f64::EPSILON,
                _ => unreachable!(),
            }
            let message = refusal(publish(&manifest, &scores, &rows));
            assert!(message.contains(expected), "{case}: {message}");
        }
    }

    #[test]
    fn binary_targets_profile_links_exactly_the_indicator_scope() {
        let expected = "binary target classification reports";
        let (manifest, scores, rows) = fixture();
        // An unbound mono regression output in the same run keeps its
        // ordinary profile-free report: the rule is per concrete scope.
        let (report, regression) = measured(
            "r",
            Some("output"),
            ("val", "validation", Some("fold0")),
            ("rmse", 0.5),
            json!({
                "task_type":"regression", "target_width":1, "target_names":["y"],
                "sample_indices":[1,2], "sample_ids":["s1","s2"],
                "y_true":[1.5,2.5], "y_true_shape":[2,1],
                "y_pred":[1.0,2.0], "y_pred_shape":[2,1]
            }),
        );
        let mut mixed_scores = scores.clone();
        mixed_scores["reports"].as_array_mut().unwrap().push(report);
        let mut mixed_rows = rows.clone();
        mixed_rows.push(regression);
        let view = publish(&manifest, &mixed_scores, &mixed_rows).unwrap();
        assert_eq!(view.predictions, mixed_rows);
        assert_eq!(view.classification_axis(&view.predictions[2]), None);

        let mut missing = scores.clone();
        missing["reports"][1]
            .as_object_mut()
            .unwrap()
            .remove("metric_profile");
        let message = refusal(publish(&manifest, &missing, &rows));
        assert!(message.contains(expected), "{message}");

        // Inverse: profiled reports without a declared indicator axis.
        let mut unbound = manifest.clone();
        unbound
            .as_object_mut()
            .unwrap()
            .remove("classification_axes");
        let message = refusal(publish(&unbound, &scores, &rows));
        assert!(message.contains(expected), "{message}");

        // Inverse on another scope of an otherwise valid indicator run.
        let mut borrowed = mixed_scores;
        borrowed["reports"][2]["metric_profile"] = json!(BINARY_TARGETS_PROFILE);
        refusal(publish(&manifest, &borrowed, &mixed_rows));
    }
}
