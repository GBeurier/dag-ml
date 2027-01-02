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
fn a_fold_scores_its_decisions_and_repeats_average_the_probabilities() {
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
    assert_eq!(result.reports[0].metrics["accuracy"], 0.0);
    assert_average(&result.oof_averages[0], &[("a", 0.0, 0.8), ("b", 1.0, 0.2)]);
    // Without the distributions of f2, the three folds vote: a has 0, 1, 1 and b has 1, 0, 0.
    let voted = report(&probabilities[..2]).unwrap();
    assert_eq!(voted.reports[0].metrics["accuracy"], 1.0);
    assert!(voted.oof_averages[0].classification_probabilities.is_none());
    let mut mixed = probabilities.clone();
    mixed[0].point_is_class_label = false;
    assert!(report(&mixed).is_err());
    // A scalar projection is no class decision, so it cannot vote.
    assert!(report(&mixed[..1]).is_err());
}

/// Version 0.12.1 gives accuracy 1.0 here. One vote per repeat would give 0.25.
#[test]
fn repeated_validations_select_the_class_of_the_mean_probability() {
    use PredictionPartition::Validation;
    let class_one = [
        ("a", [0.05, 0.6, 0.6]),
        ("b", [0.95, 0.4, 0.4]),
        ("c", [0.05, 0.6, 0.6]),
        ("d", [0.9, 0.8, 0.7]),
    ];
    let mut blocks = Vec::new();
    let mut probabilities = Vec::new();
    let mut y = Vec::new();
    for repeat in 0..3 {
        let rows = class_one.map(|(id, p)| (id, [1.0 - p[repeat], p[repeat]]));
        let decisions = rows.map(|(id, p)| (id, f64::from(u8::from(p[1] > p[0]))));
        let block = point(Validation, &format!("f{repeat}"), &decisions);
        probabilities.push(evidence(&block, [0.0, 1.0], &rows));
        y.push(targets(&block, &[0.0, 1.0, 0.0, 1.0]));
        blocks.push(block);
    }
    let result = cross_fold_validation_reports_with_probabilities(
        &blocks,
        &probabilities,
        &y,
        &METRICS,
        FoldPartitionMode::Resampled,
    )
    .unwrap();
    assert_eq!(result.reports[0].metrics["accuracy"], 1.0);
    assert_average(
        &result.oof_averages[0],
        &[
            ("a", 0.0, 1.75 / 3.0),
            ("b", 1.0, 1.25 / 3.0),
            ("c", 0.0, 1.75 / 3.0),
            ("d", 1.0, 0.2),
        ],
    );
}

/// The training rows of a fold can lack a rare class: its probability is zero there.
#[test]
fn a_fold_without_one_class_is_averaged_with_the_others() {
    use PredictionPartition::Validation;
    let blocks = [
        point(Validation, "f0", &[("a", 2.0), ("b", 0.0)]),
        point(Validation, "f1", &[("a", 1.0), ("b", 1.0)]),
    ];
    let mut complete = evidence(
        &blocks[0],
        [0.0, 1.0],
        &[("a", [0.2, 0.3]), ("b", [0.7, 0.2])],
    );
    complete.class_labels.push(2.0);
    complete.values = [[0.2, 0.3, 0.5], [0.7, 0.2, 0.1]].iter().collect();
    let partial = evidence(
        &blocks[1],
        [0.0, 1.0],
        &[("a", [0.4, 0.6]), ("b", [0.4, 0.6])],
    );
    let y = [
        targets(&blocks[0], &[1.0, 0.0]),
        targets(&blocks[1], &[1.0, 0.0]),
    ];
    let result = cross_fold_validation_reports_with_probabilities(
        &blocks,
        &[complete, partial],
        &y,
        &METRICS,
        FoldPartitionMode::Resampled,
    )
    .unwrap();
    assert_eq!(result.reports[0].metrics["accuracy"], 1.0);
    let average = &result.oof_averages[0];
    assert_eq!(average.predictions.values, [[1.0], [0.0]]);
    let distribution = average.classification_probabilities.as_ref().unwrap();
    assert_eq!(distribution.class_labels, [0.0, 1.0, 2.0]);
    for (row, expected) in distribution
        .values
        .iter()
        .zip([[0.3, 0.45, 0.25], [0.55, 0.4, 0.05]])
    {
        for (value, expected) in row.iter().zip(expected) {
            assert!((value - expected).abs() < 1e-12);
        }
    }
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
    // Without the distributions of f1, both folds vote. A tie takes the first class, and
    // the weights 0.5 and 0.75 give the class of f1.
    let voted = report(&probabilities[..1]).unwrap();
    for (average, class) in voted.oof_averages.iter().zip([0.0, 1.0]) {
        assert_eq!(average.predictions.values, [[class], [class]]);
        assert!(average.classification_probabilities.is_none());
    }
    let mut mixed = probabilities;
    mixed[1].point_is_class_label = false;
    assert!(report(&mixed).is_err());
}

/// GaussianNB of scikit-learn on `f32` spectra returns rows such as these.
#[test]
fn five_folds_average_single_precision_probabilities() {
    use PredictionPartition::{Test, Validation};
    let first = [0.1_f32, 0.2, 0.3, 0.4, 0.15];
    let folds = ["f0", "f1", "f2", "f3", "f4"];
    let rows = first.map(|p| [f64::from(p), f64::from(1.000_002 - p)]);
    let mean = [0, 1].map(|class| rows.iter().map(|row| row[class]).sum::<f64>() / 5.0);
    assert!((mean[0] + mean[1] - 1.0).abs() > 1e-6);
    assert!(mean.iter().any(|p| f64::from(*p as f32) != *p));

    let blocks = folds.map(|fold| point(Test, fold, &[("a", 1.0)]));
    let probabilities: Vec<_> = blocks
        .iter()
        .zip(rows)
        .map(|(block, row)| evidence(block, [0.0, 1.0], &[("a", row)]))
        .collect();
    let y: Vec<_> = blocks.iter().map(|block| targets(block, &[1.0])).collect();
    let validation_reports: Vec<_> = folds
        .iter()
        .map(|fold| {
            let block = point(Validation, fold, &[("b", 1.0)]);
            score_regression_prediction_block(&block, &targets(&block, &[1.0]).block, &METRICS)
                .unwrap()
        })
        .collect();
    let result = cross_fold_test_reports(
        &blocks,
        &probabilities,
        &y,
        &validation_reports,
        METRICS[0],
        &METRICS,
    )
    .unwrap();
    assert_eq!(result.reports[0].metrics["accuracy"], 1.0);
    let average = result.oof_averages[0]
        .classification_probabilities
        .as_ref()
        .unwrap();
    for (value, expected) in average.values[0].iter().zip(mean) {
        assert!((value - expected).abs() < 1e-12);
    }
}
