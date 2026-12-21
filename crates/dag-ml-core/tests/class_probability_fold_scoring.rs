use dag_ml_core::*;

const METRICS: [RegressionMetricKind; 1] = [RegressionMetricKind::Accuracy];

fn point(partition: PredictionPartition, fold: &str, rows: &[(&str, f64)]) -> PredictionBlock {
    PredictionBlock {
        prediction_id: None,
        producer_node: NodeId::new("classifier").unwrap(),
        producer_port: Some("y_hat".into()),
        partition,
        fold_id: Some(FoldId::new(fold).unwrap()),
        sample_ids: rows
            .iter()
            .map(|(id, _)| SampleId::new(*id).unwrap())
            .collect(),
        values: rows.iter().map(|(_, label)| vec![*label]).collect(),
        target_names: vec!["y".into()],
    }
}

fn evidence(
    point: &PredictionBlock,
    classes: [f64; 2],
    rows: &[(&str, [f64; 2])],
) -> ClassificationProbabilityBlock {
    ClassificationProbabilityBlock {
        producer_node: point.producer_node.clone(),
        producer_port: point.producer_port.clone(),
        partition: point.partition.clone(),
        fold_id: point.fold_id.clone(),
        sample_ids: rows
            .iter()
            .map(|(id, _)| SampleId::new(*id).unwrap())
            .collect(),
        class_labels: classes.to_vec(),
        values: rows
            .iter()
            .map(|(_, distribution)| distribution.to_vec())
            .collect(),
        point_is_class_label: true,
    }
}

fn targets(point: &PredictionBlock, labels: &[f64]) -> RegressionTargetRecord {
    RegressionTargetRecord {
        producer_node: point.producer_node.clone(),
        producer_port: point.producer_port.clone(),
        variant_id: None,
        partition: point.partition.clone(),
        fold_id: point.fold_id.clone(),
        block: RegressionTargetBlock {
            level: PredictionLevel::Sample,
            unit_ids: point
                .sample_ids
                .iter()
                .cloned()
                .map(PredictionUnitId::Sample)
                .collect(),
            values: labels.iter().map(|label| vec![*label]).collect(),
            target_names: point.target_names.clone(),
            validity_masks: None,
        },
    }
}

fn assert_average(block: &OofAverageBlock, expected: &[(&str, f64, f64)]) {
    let probabilities = block.classification_probabilities.as_ref().unwrap();
    assert!(probabilities.point_is_class_label);
    assert_eq!(probabilities.class_labels, [0.0, 1.0]);
    assert_eq!(probabilities.partition, block.predictions.partition);
    assert_eq!(probabilities.fold_id, block.predictions.fold_id);
    assert_eq!(block.predictions.unit_ids.len(), expected.len());
    assert_eq!(probabilities.sample_ids.len(), expected.len());
    for (sample, label, p0) in expected {
        let id = SampleId::new(*sample).unwrap();
        let index = block
            .predictions
            .unit_ids
            .iter()
            .position(|unit| unit == &PredictionUnitId::Sample(id.clone()))
            .unwrap();
        assert_eq!(block.predictions.values[index], [*label]);
        assert_eq!(probabilities.sample_ids[index], id);
        assert!((probabilities.values[index][0] - p0).abs() < 1e-12);
        assert!((probabilities.values[index][1] - (1.0 - p0)).abs() < 1e-12);
    }
}

#[test]
fn marked_validation_reports_score_hard_points_and_preserve_mean_probabilities() {
    use PredictionPartition::Validation;
    let blocks = [
        point(Validation, "f0", &[("a", 0.0), ("b", 1.0)]),
        point(Validation, "f1", &[("b", 0.0), ("a", 1.0)]),
        point(Validation, "f2", &[("a", 1.0), ("b", 0.0)]),
    ];
    let probabilities = [
        evidence(
            &blocks[0],
            [1.0, 0.0],
            &[("b", [0.9, 0.1]), ("a", [0.1, 0.9])],
        ),
        evidence(
            &blocks[1],
            [0.0, 1.0],
            &[("a", [0.8, 0.2]), ("b", [0.2, 0.8])],
        ),
        evidence(
            &blocks[2],
            [0.0, 1.0],
            &[("a", [0.7, 0.3]), ("b", [0.3, 0.7])],
        ),
    ];
    let y = [
        targets(&blocks[0], &[1.0, 0.0]),
        targets(&blocks[1], &[0.0, 1.0]),
        targets(&blocks[2], &[1.0, 0.0]),
    ];
    let fold = score_prediction_with_class_probabilities(
        &blocks[1],
        &probabilities[1],
        &y[1].block,
        &METRICS,
    )
    .unwrap();
    assert_eq!(fold.metrics["accuracy"], 1.0);
    let report = |evidence: &[ClassificationProbabilityBlock]| {
        cross_fold_validation_reports_with_probabilities(
            &blocks,
            evidence,
            &y,
            &METRICS,
            FoldPartitionMode::Resampled,
        )
    };
    let result = report(&probabilities).unwrap();
    assert_eq!(result.reports.len(), 1);
    assert_eq!(result.reports[0].metrics["accuracy"], 1.0);
    assert_average(&result.oof_averages[0], &[("a", 1.0, 0.8), ("b", 0.0, 0.2)]);
    assert!(report(&probabilities[..2]).is_err());
    let mut mixed = probabilities.clone();
    mixed[0].point_is_class_label = false;
    assert!(report(&mixed).is_err());
    let mut partial = probabilities;
    partial[0].class_labels.push(2.0);
    for row in &mut partial[0].values {
        row.push(0.0);
    }
    assert!(report(&partial).is_err());
}

#[test]
fn held_out_soft_ensembles_align_axes_and_use_row_confidence_for_weights() {
    use PredictionPartition::{Test, Validation};
    let blocks = [
        point(Test, "f0", &[("a", 0.0), ("b", 0.0)]),
        point(Test, "f1", &[("b", 1.0), ("a", 1.0)]),
    ];
    let probabilities = [
        evidence(
            &blocks[0],
            [0.0, 1.0],
            &[("a", [0.9, 0.1]), ("b", [0.65, 0.35])],
        ),
        evidence(
            &blocks[1],
            [1.0, 0.0],
            &[("b", [0.9, 0.1]), ("a", [0.8, 0.2])],
        ),
    ];
    let validation_reports = [
        point(
            Validation,
            "f0",
            &[("c", 1.0), ("d", 0.0), ("e", 1.0), ("f", 0.0)],
        ),
        point(
            Validation,
            "f1",
            &[("c", 1.0), ("d", 1.0), ("e", 0.0), ("f", 1.0)],
        ),
    ]
    .map(|block| {
        score_regression_prediction_block(&block, &targets(&block, &[1.0; 4]).block, &METRICS)
            .unwrap()
    });
    assert_eq!(validation_reports[0].metrics["accuracy"], 0.5);
    assert_eq!(validation_reports[1].metrics["accuracy"], 0.75);
    let y = [
        targets(&blocks[0], &[0.0, 1.0]),
        targets(&blocks[1], &[1.0, 0.0]),
    ];
    let report = |evidence: &[ClassificationProbabilityBlock]| {
        cross_fold_test_reports(
            &blocks,
            evidence,
            &y,
            &validation_reports,
            METRICS[0],
            &METRICS,
        )
    };
    let result = report(&probabilities).unwrap();
    assert_eq!(result.reports.len(), 2);
    assert_eq!(result.reports[0].metrics["accuracy"], 1.0);
    assert_eq!(result.reports[1].metrics["accuracy"], 0.5);
    assert_average(
        &result.oof_averages[0],
        &[("a", 0.0, 0.55), ("b", 1.0, 0.375)],
    );
    let weighted_p0 = |p0, confidence0, p1, confidence1| {
        let first = 0.5 * confidence0;
        let second = 0.75 * confidence1;
        (first * p0 + second * p1) / (first + second)
    };
    assert_average(
        &result.oof_averages[1],
        &[
            ("a", 1.0, weighted_p0(0.9, 0.9, 0.2, 0.8)),
            ("b", 1.0, weighted_p0(0.65, 0.65, 0.1, 0.9)),
        ],
    );
    assert!(report(&probabilities[..1]).is_err());
    let mut mixed = probabilities;
    mixed[1].point_is_class_label = false;
    assert!(report(&mixed).is_err());
}
