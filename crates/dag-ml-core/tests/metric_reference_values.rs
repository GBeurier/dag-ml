//! Metric values against scikit-learn.
//!
//! `parity/criteria/generate_metric_reference_values.py` writes the fixture.

use std::collections::BTreeMap;

use dag_ml_core::*;
use serde::Deserialize;

// The crate keeps this score private. The module depends on the standard library alone.
#[path = "../src/metrics/probability.rs"]
mod probability;
use probability::probability_score;

#[derive(Deserialize)]
struct Fixture {
    relative_tolerance: f64,
    regression: Vec<RegressionCase>,
    labels: Vec<LabelCase>,
    probabilities: Vec<ProbabilityCase>,
}

#[derive(Deserialize)]
struct RegressionCase {
    name: String,
    truth: Vec<Vec<f64>>,
    predicted: Vec<Vec<f64>>,
    per_target: BTreeMap<String, Vec<f64>>,
    expected: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct LabelCase {
    name: String,
    truth: Vec<f64>,
    predicted: Vec<f64>,
    expected: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct ProbabilityCase {
    name: String,
    class_labels: Vec<f64>,
    truth: Vec<f64>,
    rows: Vec<Vec<f64>>,
    expected: BTreeMap<String, f64>,
    roc_auc: Option<f64>,
    log_loss: f64,
}

fn fixture() -> Fixture {
    serde_json::from_str(include_str!("fixtures/metric_reference_values.v1.json")).unwrap()
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{context}: {actual} instead of {expected}"
    );
}

fn columns(values: &[f64]) -> Vec<Vec<f64>> {
    values.iter().map(|&value| vec![value]).collect()
}

/// The targets are listed in reverse order: rows are paired by identity.
fn blocks(truth: &[Vec<f64>], predicted: &[Vec<f64>]) -> (PredictionBlock, RegressionTargetBlock) {
    let sample_ids = (0..truth.len())
        .map(|index| SampleId::new(format!("sample:{index}")).unwrap())
        .collect::<Vec<_>>();
    let target_names = (0..truth[0].len())
        .map(|index| format!("target{index}"))
        .collect::<Vec<_>>();
    let targets = RegressionTargetBlock {
        level: PredictionLevel::Sample,
        unit_ids: sample_ids
            .iter()
            .rev()
            .cloned()
            .map(PredictionUnitId::Sample)
            .collect(),
        values: truth.iter().rev().cloned().collect(),
        validity_masks: None,
        target_names: target_names.clone(),
    };
    let predictions = PredictionBlock {
        prediction_id: None,
        producer_node: NodeId::new("model:reference").unwrap(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        sample_ids,
        values: predicted.to_vec().into(),
        target_names,
    };
    (predictions, targets)
}

/// The reference gives 0 by convention where these scores have no divisor. They are absent here.
const UNDEFINED: [(&str, &str); 3] = [
    ("one_predicted_class", "matthews_corrcoef"),
    ("endpoints_and_one_observed_class", "matthews_corrcoef"),
    ("endpoints_and_one_observed_class", "specificity"),
];

fn assert_score(
    report: &RegressionMetricReport,
    case: &str,
    metric: &str,
    expected: f64,
    tolerance: f64,
) {
    if UNDEFINED.contains(&(case, metric)) {
        assert!(
            report.undefined_metrics.contains_key(metric),
            "{case} {metric}"
        );
        assert!(!report.metrics.contains_key(metric), "{case} {metric}");
    } else {
        let context = format!("{case} {metric}");
        assert_close(report.metrics[metric], expected, tolerance, &context);
    }
}

fn kinds(names: &BTreeMap<String, f64>) -> Vec<RegressionMetricKind> {
    names
        .keys()
        .map(|name| RegressionMetricKind::from_name(name).unwrap())
        .collect()
}

#[test]
fn regression_metrics_equal_scikit_learn_for_each_target_and_their_mean() {
    let fixture = fixture();
    for case in &fixture.regression {
        let (predictions, targets) = blocks(&case.truth, &case.predicted);
        let report =
            score_regression_prediction_block(&predictions, &targets, &kinds(&case.expected))
                .unwrap();
        for (metric, expected) in &case.expected {
            let context = format!("{} {metric}", case.name);
            assert_close(
                report.metrics[metric],
                *expected,
                fixture.relative_tolerance,
                &context,
            );
            let per_target = &case.per_target[metric];
            assert_eq!(per_target.len(), case.truth[0].len(), "{context}");
            for (index, expected) in per_target.iter().enumerate() {
                assert_close(
                    report.metrics[&format!("{metric}:target{index}")],
                    *expected,
                    fixture.relative_tolerance,
                    &format!("{context} of target {index}"),
                );
            }
        }
    }
}

#[test]
fn label_metrics_equal_scikit_learn() {
    let fixture = fixture();
    for case in &fixture.labels {
        let (predictions, targets) = blocks(&columns(&case.truth), &columns(&case.predicted));
        let report =
            score_regression_prediction_block(&predictions, &targets, &kinds(&case.expected))
                .unwrap();
        for (metric, expected) in &case.expected {
            let tolerance = fixture.relative_tolerance;
            assert_score(&report, &case.name, metric, *expected, tolerance);
        }
    }
}

#[test]
fn decisions_from_probabilities_equal_scikit_learn_in_any_column_order() {
    let fixture = fixture();
    for case in &fixture.probabilities {
        // One projected column, as a stack receives it. It is not a class label.
        let projected = case.rows.iter().map(|row| vec![row[0]]).collect::<Vec<_>>();
        let (predictions, targets) = blocks(&columns(&case.truth), &projected);
        let probabilities = ClassificationProbabilityBlock {
            point_is_class_label: false,
            producer_node: predictions.producer_node.clone(),
            producer_port: None,
            partition: predictions.partition.clone(),
            fold_id: predictions.fold_id.clone(),
            sample_ids: predictions.sample_ids.clone(),
            class_labels: case.class_labels.clone(),
            values: case.rows.clone().into(),
        };
        let report = score_prediction_with_class_probabilities(
            &predictions,
            &probabilities,
            &targets,
            &kinds(&case.expected),
        )
        .unwrap();
        for (metric, expected) in &case.expected {
            let tolerance = fixture.relative_tolerance;
            assert_score(&report, &case.name, metric, *expected, tolerance);
        }
    }
}

#[test]
fn auc_and_log_loss_equal_scikit_learn() {
    let fixture = fixture();
    for case in &fixture.probabilities {
        let rows = case
            .rows
            .iter()
            .map(Vec::as_slice)
            .zip(case.truth.iter().copied())
            .collect::<Vec<_>>();
        let score = |metric: &str| probability_score(metric, &case.class_labels, &rows);
        let loss = score("log_loss").unwrap();
        assert_close(
            loss,
            case.log_loss,
            fixture.relative_tolerance,
            &format!("{} log_loss", case.name),
        );
        match (score("roc_auc"), case.roc_auc) {
            (Some(auc), Some(expected)) => assert_close(
                auc,
                expected,
                fixture.relative_tolerance,
                &format!("{} roc_auc", case.name),
            ),
            // One observed class has no ranking.
            (auc, expected) => assert_eq!(auc, expected, "{} roc_auc", case.name),
        }
    }
}

#[test]
fn a_prediction_with_another_width_or_other_rows_is_not_scored() {
    let truth = vec![vec![1.0; 3]; 4];
    let (narrow, targets) = {
        let (mut predictions, targets) = blocks(&truth, &truth);
        predictions.values = vec![vec![1.0]; 4].into();
        predictions.target_names.truncate(1);
        (predictions, targets)
    };
    let metrics = [RegressionMetricKind::Rmse];
    assert!(score_regression_prediction_block(&narrow, &targets, &metrics).is_err());

    let (mut predictions, targets) = blocks(&truth, &truth);
    assert_eq!(
        score_regression_prediction_block(&predictions, &targets, &metrics)
            .unwrap()
            .metrics["rmse"],
        0.0
    );
    predictions.sample_ids[3] = SampleId::new("sample:other").unwrap();
    assert!(score_regression_prediction_block(&predictions, &targets, &metrics).is_err());
}
