use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use dag_ml_results::{
    read_native_results, score_set_hash, write_native_results, NativePredictionRow,
    NativeResultsError, MANIFEST_FILENAME, SCORE_LINKS_SCHEMA,
};
use serde_json::{json, Value};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let name = format!(
            "dag-ml-classification-axes-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(name);
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixture() -> (Value, Value, Vec<NativePredictionRow>) {
    measured_rows(false)
}

fn measured_rows(held_out: bool) -> (Value, Value, Vec<NativePredictionRow>) {
    let mut reports = Vec::new();
    let mut rows = Vec::new();
    for (role, partition, fold) in [
        ("val", "validation", Some("fold0")),
        ("train", "train", Some("fold0")),
        ("test", "test", Some("fold0")),
        ("train", "final", None),
        ("test", "test", None),
        ("train", "train", Some("avg")),
        ("train", "train", Some("w_avg")),
        ("test", "test", Some("avg")),
        ("test", "test", Some("w_avg")),
    ] {
        let soft = matches!(fold, Some("avg" | "w_avg"));
        let (points, accuracy) = if soft { ([1, 0], 0) } else { ([0, 1], 1) };
        let unseen = held_out && role == "test";
        let truth = if unseen { [2, 3] } else { [0, 1] };
        let accuracy = if unseen { 0 } else { accuracy };
        let key = json!({
            "producer_node":"m", "producer_port":"oof", "variant_id":"v",
            "partition":partition, "fold_id":fold, "level":"sample"
        });
        let mut report = key.clone();
        report["row_count"] = json!(2);
        report["target_width"] = json!(1);
        report["target_names"] = json!(["y"]);
        report["metrics"] = json!({"accuracy":accuracy});
        reports.push(report);
        rows.push(
            serde_json::from_value(json!({
                "dataset":"d", "config_name":"config", "variant_id":"v", "model_name":"classifier",
                "partition":role, "fold_id":fold.unwrap_or("final"), "refit_context":"",
                "sample_indices":[11,7], "sample_ids":["s11","s7"],
                "y_true":truth, "y_true_shape":[2,1], "y_pred":points, "y_pred_shape":[2,1],
                "y_proba":[0.25,0.75,0.9,0.1], "y_proba_shape":[2,2],
                "weights":[], "arrays_present":true,
                "val_score":(role == "val").then_some(accuracy),
                "train_score":(role == "train").then_some(accuracy),
                "test_score":(role == "test").then_some(accuracy),
                "scores":{(role):{"accuracy":accuracy}},
                "score_links":{(role):{"report":key,"purpose":"measurement"}},
                "metric":"accuracy", "task_type":"classification", "target_width":1,
                "target_names":["y"]
            }))
            .unwrap(),
        );
    }
    let scores = json!({"plan_id":"p", "schema_version":2, "reports":reports});
    let manifest = json!({
        "schema_version":2, "engine":"dag-ml", "score_links":SCORE_LINKS_SCHEMA,
        "score_set_hash":score_set_hash(&scores),
        "files":{"score_set":"score_set.json","predictions":"predictions.parquet"},
        "classification_axes":[{
            "schema_version":1, "variant_id":"v", "producer_node":"m", "producer_port":"oof",
            "label_type":"int64", "class_labels":[0,1],
            "label_names":["9007199254740993","9007199254740997"], "ensemble":"mean_probability"
        }]
    });
    (manifest, scores, rows)
}

#[test]
fn the_probability_of_a_single_class_is_the_one_of_this_class() {
    let (mut manifest, scores, mut rows) = fixture();
    for row in &mut rows {
        (row.y_true, row.y_pred) = (vec![0.0; 2], vec![0.0; 2]);
        (row.y_proba, row.y_proba_shape) = (vec![1.0; 2], vec![2, 1]);
    }
    let axis = &mut manifest["classification_axes"][0];
    axis["class_labels"] = json!([0]);
    axis["label_names"] = json!(["3"]);
    let output = Scratch::new();
    write_native_results(output.path(), manifest, scores, rows.clone()).unwrap();
    assert_eq!(
        read_native_results(output.path()).unwrap().predictions,
        rows
    );
}

#[test]
fn test_only_truth_has_distinct_names_without_widening_the_fitted_vocabulary() {
    let (mut manifest, scores, rows) = measured_rows(true);
    let axis = &mut manifest["classification_axes"][0];
    axis["schema_version"] = json!(2);
    axis["held_out_label_names"] = json!(["9007199254740996", "-5"]);
    let output = Scratch::new();
    write_native_results(
        output.path(),
        manifest.clone(),
        scores.clone(),
        rows.clone(),
    )
    .unwrap();
    let view = read_native_results(output.path()).unwrap();
    assert_eq!(view.predictions, rows);
    for row in &view.predictions {
        let learned = view.classification_vocabulary(row).unwrap().unwrap();
        assert_eq!(learned.schema_version, 1);
        assert_eq!(learned.class_labels, [0, 1]);
        assert_eq!(
            view.classification_axis(row),
            Some(&manifest["classification_axes"][0])
        );
        assert_eq!(row.y_proba_shape, [2, 2]);
    }

    for case in [
        "older",
        "empty",
        "overlap",
        "duplicate",
        "noncanonical",
        "unused",
        "train",
        "validation",
        "refit",
        "point",
        "unknown",
        "fractional",
    ] {
        let mut candidate = manifest.clone();
        let axis = &mut candidate["classification_axes"][0];
        let mut changed = rows.clone();
        match case {
            "older" => axis["schema_version"] = json!(1),
            "empty" => axis["held_out_label_names"] = json!([]),
            "overlap" => axis["held_out_label_names"][0] = json!("9007199254740993"),
            "duplicate" => axis["held_out_label_names"][0] = json!("-5"),
            "noncanonical" => axis["held_out_label_names"][1] = json!("01"),
            "unused" => axis["held_out_label_names"] = json!(["3", "4", "5"]),
            "train" => changed[1].y_true[0] = 2.0,
            "validation" => changed[0].y_true[0] = 2.0,
            "refit" => changed[3].y_true[0] = 2.0,
            "point" => changed[2].y_pred[0] = 2.0,
            "unknown" => changed[2].y_true[0] = 4.0,
            "fractional" => changed[2].y_true[0] = 2.5,
            _ => unreachable!(),
        }
        let output = Scratch::new();
        assert!(
            matches!(
                write_native_results(output.path(), candidate, scores.clone(), changed),
                Err(NativeResultsError::Validation(_))
            ),
            "{case}"
        );
    }
}

#[test]
fn round_trips_exact_class_names_and_scope_specific_decisions() {
    for ensemble in ["mean_probability", "hard_vote", "legacy"] {
        let (mut manifest, scores, mut rows) = fixture();
        if ensemble == "hard_vote" {
            let axis = &mut manifest["classification_axes"][0];
            axis["label_type"] = json!("str");
            axis["label_names"] = json!(["café", "水🧬"]);
            axis["ensemble"] = json!(ensemble);
            for row in &mut rows {
                row.y_proba.clear();
                row.y_proba_shape.clear();
            }
        } else if ensemble == "legacy" {
            manifest
                .as_object_mut()
                .unwrap()
                .remove("classification_axes");
        }
        let output = Scratch::new();
        write_native_results(
            output.path(),
            manifest.clone(),
            scores.clone(),
            rows.clone(),
        )
        .unwrap();
        let view = read_native_results(output.path()).unwrap();
        assert_eq!(view.predictions, rows);
        assert_eq!(view.score_set, scores);
        for row in &view.predictions {
            let axis = view.classification_axis(row);
            assert_eq!(axis, manifest["classification_axes"].get(0));
            let names = view
                .classification_vocabulary(row)
                .unwrap()
                .map(|value| value.label_names);
            assert_eq!(
                names,
                match ensemble {
                    "legacy" => None,
                    "hard_vote" => Some(vec![json!("café"), json!("水🧬")]),
                    _ => Some(vec![
                        json!(9007199254740993_i64),
                        json!(9007199254740997_i64)
                    ]),
                }
            );
        }
    }
}

#[test]
fn refuses_invalid_class_axes_and_probability_surfaces() {
    for case in [
        "permute_names",
        "permute_ids",
        "duplicate_names",
        "noncanonical_integer",
        "float_name",
        "undeclared_point",
        "missing_probability",
        "wrong_width",
        "unnormalized",
        "hard_vote_with_probability",
        "wrong_train_ensemble_winner",
        "wrong_test_ensemble_winner",
        "orphan",
        "mixed_task",
        "duplicate_scope",
    ] {
        let (mut manifest, scores, mut rows) = fixture();
        let axis = &mut manifest["classification_axes"][0];
        match case {
            "permute_names" => axis["label_names"].as_array_mut().unwrap().swap(0, 1),
            "permute_ids" => axis["class_labels"] = json!([1, 0]),
            "duplicate_names" => axis["label_names"][1] = axis["label_names"][0].clone(),
            "noncanonical_integer" => axis["label_names"][0] = json!("09007199254740993"),
            "float_name" => axis["label_names"][0] = json!(9007199254740992.0),
            "undeclared_point" => rows[0].y_pred[0] = 2.0,
            "missing_probability" => {
                rows[0].y_proba.clear();
                rows[0].y_proba_shape.clear();
            }
            "wrong_width" => {
                rows[0].y_proba = vec![1.0, 1.0];
                rows[0].y_proba_shape = vec![2, 1];
            }
            "unnormalized" => rows[0].y_proba[0] = 0.5,
            "hard_vote_with_probability" => axis["ensemble"] = json!("hard_vote"),
            "wrong_train_ensemble_winner" => rows[5].y_pred.swap(0, 1),
            "wrong_test_ensemble_winner" => rows[8].y_pred.swap(0, 1),
            "orphan" => axis["producer_port"] = json!("other"),
            "mixed_task" => rows[1].task_type = "regression".into(),
            "duplicate_scope" => {
                let duplicate = axis.clone();
                manifest["classification_axes"]
                    .as_array_mut()
                    .unwrap()
                    .push(duplicate);
            }
            _ => unreachable!(),
        }
        let output = Scratch::new();
        let result = write_native_results(output.path(), manifest, scores, rows);
        assert!(
            matches!(result, Err(NativeResultsError::Validation(_))),
            "{case}: {result:?}"
        );
    }
}

/// Folds that validate a sample several times are reduced by vote when the
/// host sends no probabilities for them. The other rows keep theirs.
#[test]
fn a_vote_over_repeated_validations_has_no_probabilities() {
    let (mut manifest, mut scores, mut rows) = fixture();
    for fold in ["avg", "w_avg"] {
        let mut report = scores["reports"][0].clone();
        report["fold_id"] = json!(fold);
        scores["reports"].as_array_mut().unwrap().push(report);
        let mut row = serde_json::to_value(&rows[0]).unwrap();
        row["fold_id"] = json!(fold);
        row["score_links"]["val"]["report"]["fold_id"] = json!(fold);
        row["y_proba"] = json!([]);
        row["y_proba_shape"] = json!([]);
        rows.push(serde_json::from_value(row).unwrap());
    }
    manifest["score_set_hash"] = json!(score_set_hash(&scores));
    let output = Scratch::new();
    write_native_results(
        output.path(),
        manifest.clone(),
        scores.clone(),
        rows.clone(),
    )
    .unwrap();
    let view = read_native_results(output.path()).unwrap();
    assert_eq!(view.predictions, rows);

    // Rows 0 to 2 are one fold, 3 and 4 the final model, 5 to 8 the held-out and
    // training averages, 9 and 10 the votes added above.
    let mut decided = rows.clone();
    for row in &mut decided[3..5] {
        row.y_proba.clear();
        row.y_proba_shape.clear();
    }
    let output = Scratch::new();
    write_native_results(
        output.path(),
        manifest.clone(),
        scores.clone(),
        decided.clone(),
    )
    .unwrap();
    assert_eq!(
        read_native_results(output.path()).unwrap().predictions,
        decided
    );
    for index in [0, 1, 2, 5, 6, 7, 8] {
        let mut changed = rows.clone();
        changed[index].y_proba.clear();
        changed[index].y_proba_shape.clear();
        let output = Scratch::new();
        let result = write_native_results(output.path(), manifest.clone(), scores.clone(), changed);
        assert!(
            matches!(result, Err(NativeResultsError::Validation(_))),
            "row {index}: {result:?}"
        );
    }
    for case in ["undeclared_point", "empty_width", "unnormalized"] {
        let mut changed = rows.clone();
        match case {
            "undeclared_point" => changed[9].y_pred[0] = 2.0,
            "empty_width" => changed[9].y_proba_shape = vec![2, 0],
            "unnormalized" => {
                changed[9].y_proba = vec![0.5, 0.75, 0.9, 0.1];
                changed[9].y_proba_shape = vec![2, 2];
            }
            _ => unreachable!(),
        }
        let output = Scratch::new();
        let result = write_native_results(output.path(), manifest.clone(), scores.clone(), changed);
        assert!(
            matches!(result, Err(NativeResultsError::Validation(_))),
            "{case}: {result:?}"
        );
    }
}

#[test]
fn reader_rejects_replaced_class_axis_even_with_intact_scores_and_parquet() {
    let (mut manifest, scores, rows) = fixture();
    let output = Scratch::new();
    write_native_results(output.path(), manifest.clone(), scores, rows).unwrap();
    manifest["classification_axes"][0]["label_names"] =
        json!(["9007199254740997", "9007199254740993"]);
    fs::write(
        output.path().join(MANIFEST_FILENAME),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        read_native_results(output.path()),
        Err(NativeResultsError::Validation(_))
    ));
}
