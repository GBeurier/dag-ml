use super::*;

#[test]
fn native_scoring_collects_reports_and_builds_score_set() {
    use crate::aggregation::PredictionUnitId;
    use crate::ids::SampleId;
    use crate::metrics::RegressionTargetBlock;
    use crate::policy::PredictionLevel;

    let node = NodeId::new("model:pls").unwrap();
    let predictions = PredictionBlock {
        prediction_id: None,
        producer_node: node.clone(),
        producer_port: Some("pred".to_string()),
        partition: PredictionPartition::Validation,
        fold_id: None,
        sample_ids: vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()],
        values: vec![vec![2.0], vec![4.0]].into(),
        target_names: vec!["y".to_string()],
    };
    let targets = RegressionTargetBlock {
        validity_masks: None,
        level: PredictionLevel::Sample,
        unit_ids: vec![
            PredictionUnitId::Sample(SampleId::new("s1").unwrap()),
            PredictionUnitId::Sample(SampleId::new("s2").unwrap()),
        ],
        values: vec![vec![2.0], vec![4.0]].into(),
        target_names: vec!["y".to_string()],
    };
    let make = |regression_targets: Vec<RegressionTargetBlock>| NodeResult {
        schema_version: None,
        classification_probabilities: Vec::new(),
        consumed_data_views: std::collections::BTreeMap::new(),
        node_id: node.clone(),
        outputs: BTreeMap::new(),
        predictions: vec![predictions.clone()],
        observation_predictions: Vec::new(),
        aggregated_predictions: Vec::new(),
        explanations: Vec::new(),
        shape_deltas: Vec::new(),
        artifacts: Vec::new(),
        artifact_handles: BTreeMap::new(),
        fit_influence_diagnostics: Vec::new(),
        regression_targets,
        procedure_results: Vec::new(),
        operator_elapsed_ns: None,
        rows_without_prediction: Default::default(),
        lineage: LineageRecord {
            record_id: LineageId::new("lineage:t").unwrap(),
            run_id: RunId::new("run:t").unwrap(),
            node_id: node.clone(),
            phase: Phase::FitCv,
            controller_id: ControllerId::new("controller:pls").unwrap(),
            controller_version: "1".to_string(),
            variant_id: None,
            fold_id: None,
            branch_path: Vec::new(),
            input_lineage: Vec::new(),
            artifact_refs: Vec::new(),
            params_fingerprint: "fp".to_string(),
            data_model_shape_fingerprint: None,
            aggregation_policy_fingerprint: None,
            seed: None,
            unsafe_flags: BTreeSet::new(),
            metrics: BTreeMap::new(),
            loss_attestations: Vec::new(),
            early_stopping_records: Vec::new(),
            fit_observation: None,
            target_domain: None,
        },
    };

    // A constant truth has no variance to explain: the fold reports its errors without an R2.
    let mut constant = targets.clone();
    constant.values = vec![vec![2.0], vec![2.0]].into();
    for (truth, defined) in [(&targets, true), (&constant, false)] {
        let mut reports = Vec::new();
        apply_result_scoring(
            &make(vec![truth.clone()]),
            &BTreeSet::new(),
            ScoreMetrics::Requested(SCORE_METRICS),
            &mut reports,
            &mut Vec::new(),
        )
        .unwrap();
        assert!(reports[0].metrics.contains_key("rmse"));
        for name in ["r2", "r2:y"] {
            assert_eq!(reports[0].metrics.contains_key(name), defined);
        }
    }

    // Targets present -> the result is scored natively and collectable into a ScoreSet.
    let mut ctx = RunContext::new(RunId::new("run:t").unwrap(), None);
    apply_result_scoring(
        &make(vec![targets]),
        &BTreeSet::new(),
        ScoreMetrics::Requested(SCORE_METRICS),
        &mut ctx.score_collector,
        &mut ctx.regression_target_records,
    )
    .unwrap();
    assert_eq!(ctx.score_collector.len(), 1);
    assert_eq!(ctx.regression_target_records.len(), 1);
    assert!(ctx.score_collector[0].metrics.contains_key("rmse"));
    let set = ctx
        .build_score_set("plan:t", Some("rmse".to_string()))
        .unwrap();
    assert_eq!(set.reports.len(), 1);
    set.validate().unwrap();

    // Reuse this result's deterministic values on every directly scored surface.
    // The operation supplies the output kind, even with no categorical target domain.
    let truth = make(vec![RegressionTargetBlock {
        validity_masks: None,
        level: PredictionLevel::Sample,
        unit_ids: predictions
            .sample_ids
            .iter()
            .cloned()
            .map(PredictionUnitId::Sample)
            .collect(),
        values: predictions.values.clone(),
        target_names: predictions.target_names.clone(),
    }]);
    for partition in [
        PredictionPartition::Validation,
        PredictionPartition::Train,
        PredictionPartition::TrainPool,
        PredictionPartition::Test,
        PredictionPartition::Final,
    ] {
        let mut result = truth.clone();
        result.predictions[0].partition = partition;
        let mut bound = RunContext::new(RunId::new("run:t.bound").unwrap(), None);
        std::sync::Arc::make_mut(&mut bound.training_score_kinds.outputs).insert(
            (node.clone(), Some("pred".to_string())),
            crate::training::PredictionKind::RegressionPoint,
        );
        apply_result_scoring(
            &result,
            &BTreeSet::new(),
            ScoreMetrics::Requested(SCORE_METRICS),
            &mut bound.score_collector,
            &mut bound.regression_target_records,
        )
        .unwrap();
        retain_metric_families(&bound.training_score_kinds, &mut bound.score_collector);
        let mut expected = score_regression_prediction_block(
            &result.predictions[0],
            &result.regression_targets[0],
            &[
                RegressionMetricKind::Mse,
                RegressionMetricKind::Rmse,
                RegressionMetricKind::Mae,
                RegressionMetricKind::R2,
            ],
        )
        .unwrap();
        expected.variant_id = result.lineage.variant_id.clone();
        assert_eq!(bound.score_collector, vec![expected]);
        assert!(bound.score_collector[0].target_domain.is_none());
        assert_eq!(bound.regression_target_records.len(), 1);
        assert_eq!(
            bound.regression_target_records[0].partition,
            result.predictions[0].partition
        );
        for kind in [
            crate::training::PredictionKind::ClassProbability,
            crate::training::PredictionKind::DecisionScore,
        ] {
            let mut generic = RunContext::new(RunId::new("run:t.generic").unwrap(), None);
            std::sync::Arc::make_mut(&mut generic.training_score_kinds.outputs)
                .insert((node.clone(), Some("pred".into())), kind);
            apply_result_scoring(
                &result,
                &BTreeSet::new(),
                ScoreMetrics::Requested(SCORE_METRICS),
                &mut generic.score_collector,
                &mut generic.regression_target_records,
            )
            .unwrap();
            retain_metric_families(&generic.training_score_kinds, &mut generic.score_collector);
            let mut expected = Vec::new();
            apply_result_scoring(
                &result,
                &BTreeSet::new(),
                ScoreMetrics::Requested(SCORE_METRICS),
                &mut expected,
                &mut Vec::new(),
            )
            .unwrap();
            assert_eq!(generic.score_collector, expected);
            assert!(!generic.score_collector[0].metrics.is_empty());
        }
    }

    // No targets -> nothing collected, no ScoreSet (existing runs are unaffected).
    let mut empty = RunContext::new(RunId::new("run:t").unwrap(), None);
    apply_result_scoring(
        &make(Vec::new()),
        &BTreeSet::new(),
        ScoreMetrics::Requested(SCORE_METRICS),
        &mut empty.score_collector,
        &mut empty.regression_target_records,
    )
    .unwrap();
    assert!(empty.score_collector.is_empty());
    assert!(empty.build_score_set("plan:t", None).is_none());
}

#[test]
fn auxiliary_prediction_port_matches_primary_cohort_and_does_not_score() {
    use crate::aggregation::PredictionUnitId;

    let mut plan = fixture_plan("plan:dual-prediction-output");
    let node_id = NodeId::new("model:base").unwrap();
    let node = plan
        .graph_plan
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id == node_id)
        .unwrap();
    node.ports.outputs.push(port("proba", PortKind::Prediction));
    node.metadata
        .insert("auxiliary_prediction_ports".to_string(), json!(["proba"]));
    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    task.node_plan = plan.node_plans[&node_id].clone();
    let ids = vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()];
    let primary = PredictionBlock {
        prediction_id: None,
        producer_node: node_id.clone(),
        producer_port: Some("oof".to_string()),
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        sample_ids: ids.clone(),
        values: vec![vec![0.0], vec![1.0]].into(),
        target_names: vec!["y".to_string()],
    };
    let auxiliary = PredictionBlock {
        producer_port: Some("proba".to_string()),
        values: vec![vec![0.8, 0.2], vec![0.1, 0.9]].into(),
        target_names: vec!["0".to_string(), "1".to_string()],
        ..primary.clone()
    };
    let mut result = NodeResult {
        schema_version: None,
        classification_probabilities: Vec::new(),
        consumed_data_views: std::collections::BTreeMap::new(),
        node_id: node_id.clone(),
        outputs: BTreeMap::new(),
        predictions: vec![primary, auxiliary],
        observation_predictions: Vec::new(),
        aggregated_predictions: Vec::new(),
        explanations: Vec::new(),
        shape_deltas: Vec::new(),
        artifacts: Vec::new(),
        artifact_handles: BTreeMap::new(),
        fit_influence_diagnostics: Vec::new(),
        regression_targets: vec![RegressionTargetBlock {
            level: PredictionLevel::Sample,
            unit_ids: ids.into_iter().map(PredictionUnitId::Sample).collect(),
            values: vec![vec![0.0], vec![1.0]].into(),
            target_names: vec!["y".to_string()],
            validity_masks: None,
        }],
        procedure_results: Vec::new(),
        operator_elapsed_ns: None,
        rows_without_prediction: Default::default(),
        lineage: LineageRecord {
            record_id: LineageId::new("lineage:dual.prediction").unwrap(),
            run_id: task.run_id.clone(),
            node_id,
            phase: task.phase,
            controller_id: task.node_plan.controller_id.clone(),
            controller_version: task.node_plan.controller_version.clone(),
            variant_id: None,
            fold_id: task.fold_id.clone(),
            branch_path: Vec::new(),
            input_lineage: Vec::new(),
            artifact_refs: Vec::new(),
            params_fingerprint: task.node_plan.params_fingerprint.clone(),
            data_model_shape_fingerprint: None,
            aggregation_policy_fingerprint: None,
            seed: None,
            unsafe_flags: BTreeSet::new(),
            metrics: BTreeMap::new(),
            loss_attestations: Vec::new(),
            early_stopping_records: Vec::new(),
            fit_observation: None,
            target_domain: None,
        },
    };
    normalize_result_prediction_ports(&plan, &task, &mut result).unwrap();
    let mut ctx = RunContext::new(task.run_id.clone(), None);
    apply_result_scoring(
        &result,
        &BTreeSet::from(["proba".to_string()]),
        ScoreMetrics::Requested(SCORE_METRICS),
        &mut ctx.score_collector,
        &mut ctx.regression_target_records,
    )
    .unwrap();
    assert_eq!(ctx.score_collector.len(), 1);
    assert_eq!(ctx.regression_target_records.len(), 1);
    assert_eq!(ctx.score_collector[0].producer_port.as_deref(), Some("oof"));

    result.predictions[1].sample_ids.reverse();
    assert!(normalize_result_prediction_ports(&plan, &task, &mut result)
        .unwrap_err()
        .to_string()
        .contains("ordered sample IDs"));

    // A test row that the node cannot compute leaves the predictions, the targets and the score.
    let mut tested = result.clone();
    for block in &mut tested.predictions {
        block.partition = PredictionPartition::Test;
    }
    tested.predictions[0].values = vec![vec![0.5], vec![9.0]].into();
    let failed = SampleId::new("s2").unwrap();
    tested.rows_without_prediction = BTreeMap::from([(failed.clone(), "a logarithm".to_string())]);
    let mut ctx = RunContext::new(task.run_id.clone(), None);
    for block in tested.predictions.clone() {
        ctx.prediction_store.append(block).unwrap();
    }
    collect_result_scores(&mut ctx, &plan, &tested).unwrap();
    let error = ctx.collect_cross_fold_test_scores(&RegressionMetricKind::Rmse.into());
    assert!(error.unwrap_err().to_string().contains("leaves out"));
    let rows = ctx.leave_out_failed_rows(&plan, std::iter::once(&mut tested));
    assert_eq!(rows.unwrap(), 2);
    assert_eq!(ctx.prediction_store.blocks(), tested.predictions);
    for block in &tested.predictions {
        assert_eq!(block.sample_ids, [SampleId::new("s1").unwrap()]);
    }
    assert_eq!(tested.predictions[1].values, [[0.1, 0.9]]);
    let [report] = ctx.score_collector.as_slice() else {
        panic!("one score for each block")
    };
    assert_eq!((report.row_count, report.metrics["rmse"]), (1, 0.5));
    let [truth] = ctx.regression_target_records.as_slice() else {
        panic!("one target for each block")
    };
    assert_eq!(truth.block.values, [[0.0]]);
    let reason = &ctx.rows_without_prediction[&failed];
    assert_eq!(reason, "`model:base`: a logarithm");

    // Group/target-level outputs obey the same primary-only scoring rule.
    let target_id = PredictionUnitId::Target(TargetId::new("target:one").unwrap());
    result.predictions.clear();
    result.aggregated_predictions = vec![
        crate::aggregation::AggregatedPredictionBlock {
            prediction_id: None,
            producer_node: result.node_id.clone(),
            producer_port: Some("oof".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: task.fold_id.clone(),
            level: PredictionLevel::Target,
            unit_ids: vec![target_id.clone()],
            values: vec![vec![1.0]].into(),
            target_names: vec!["y".to_string()],
        },
        crate::aggregation::AggregatedPredictionBlock {
            prediction_id: None,
            producer_node: result.node_id.clone(),
            producer_port: Some("proba".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: task.fold_id.clone(),
            level: PredictionLevel::Target,
            unit_ids: vec![target_id.clone()],
            values: vec![vec![0.2, 0.8]].into(),
            target_names: vec!["0".to_string(), "1".to_string()],
        },
    ];
    result.regression_targets = vec![RegressionTargetBlock {
        level: PredictionLevel::Target,
        unit_ids: vec![target_id],
        values: vec![vec![1.0]].into(),
        target_names: vec!["y".to_string()],
        validity_masks: None,
    }];
    let mut aggregated = RunContext::new(task.run_id.clone(), None);
    apply_result_scoring(
        &result,
        &BTreeSet::from(["proba".to_string()]),
        ScoreMetrics::Requested(SCORE_METRICS),
        &mut aggregated.score_collector,
        &mut aggregated.regression_target_records,
    )
    .unwrap();
    assert_eq!(aggregated.score_collector.len(), 1);
    assert_eq!(
        aggregated.score_collector[0].producer_port.as_deref(),
        Some("oof")
    );
}

#[test]
fn cross_fold_validation_reports_scores_the_oof_average() {
    use crate::aggregation::PredictionUnitId;
    use crate::ids::SampleId;
    use crate::metrics::{
        cross_fold_validation_reports, RegressionTargetBlock, RegressionTargetRecord,
    };
    use crate::policy::PredictionLevel;

    let node = NodeId::new("model:pls").unwrap();
    let pred = |fold: &str, rows: &[(&str, f64)]| PredictionBlock {
        prediction_id: None,
        producer_node: node.clone(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new(fold).unwrap()),
        sample_ids: rows
            .iter()
            .map(|(s, _)| SampleId::new(*s).unwrap())
            .collect(),
        values: rows.iter().map(|(_, v)| vec![*v]).collect(),
        target_names: vec!["y".to_string()],
    };
    let record = |fold: &str, rows: &[(&str, f64)]| RegressionTargetRecord {
        producer_node: node.clone(),
        producer_port: None,
        variant_id: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new(fold).unwrap()),
        block: RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: rows
                .iter()
                .map(|(s, _)| PredictionUnitId::Sample(SampleId::new(*s).unwrap()))
                .collect(),
            values: rows.iter().map(|(_, v)| vec![*v]).collect(),
            target_names: vec!["y".to_string()],
        },
    };

    // Two disjoint folds -> OOF concat scored over all 4 samples; residual only on s4 (5 vs 4).
    let blocks = [
        pred("fold0", &[("s1", 1.0), ("s2", 2.0)]),
        pred("fold1", &[("s3", 3.0), ("s4", 5.0)]),
    ];
    let records = [
        record("fold0", &[("s1", 1.0), ("s2", 2.0)]),
        record("fold1", &[("s3", 3.0), ("s4", 4.0)]),
    ];
    let outcome = cross_fold_validation_reports(
        &blocks,
        &records,
        SCORE_METRICS,
        FoldPartitionMode::Partition,
    )
    .unwrap();
    let reports = &outcome.reports;
    assert_eq!(reports.len(), 1);
    assert_eq!(reports[0].fold_id, Some(FoldId::new("avg").unwrap()));
    assert_eq!(reports[0].partition, PredictionPartition::Validation);
    assert_eq!(reports[0].row_count, 4);
    assert!((reports[0].metrics["rmse"] - 0.5).abs() < 1e-9); // sqrt((0+0+0+1)/4)

    // Additive per-sample OOF average surface: one block, keyed identically to the scalar report
    // (Validation / avg), pooled per-sample values + a y_true row per averaged sample (same id set).
    assert_eq!(outcome.oof_averages.len(), 1);
    let oof = &outcome.oof_averages[0];
    assert_eq!(oof.predictions.partition, PredictionPartition::Validation);
    assert_eq!(oof.predictions.fold_id, Some(FoldId::new("avg").unwrap()));
    assert_eq!(oof.predictions.level, PredictionLevel::Sample);
    assert_eq!(oof.predictions.unit_ids.len(), 4);
    assert_eq!(oof.y_true.unit_ids, oof.predictions.unit_ids);
}

#[test]
fn cross_fold_validation_reports_rejects_cross_variant_mixed_oof() {
    // R-P0-1 scoring-path guard: a producer whose two "fold" blocks both claim sample s1 (the
    // signature of two variants accumulated in one context, since PredictionBlock has no variant tag)
    // must be REFUSED rather than silently averaged into one cv score. Without the guard,
    // `reduce_predictions_across_folds` would average the two s1 rows and mix the variants.
    use crate::ids::SampleId;

    let node = NodeId::new("model:pls").unwrap();
    let pred = |fold: &str, rows: &[(&str, f64)]| PredictionBlock {
        prediction_id: None,
        producer_node: node.clone(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new(fold).unwrap()),
        sample_ids: rows
            .iter()
            .map(|(s, _)| SampleId::new(*s).unwrap())
            .collect(),
        values: rows.iter().map(|(_, v)| vec![*v]).collect(),
        target_names: vec!["y".to_string()],
    };
    // Both blocks claim s1 -> non-unique OOF for this producer.
    let blocks = [
        pred("fold0", &[("s1", 1.0), ("s2", 2.0)]),
        pred("fold1", &[("s1", 9.0), ("s3", 3.0)]),
    ];
    let err =
        cross_fold_validation_reports(&blocks, &[], SCORE_METRICS, FoldPartitionMode::Partition)
            .unwrap_err();
    assert!(
        err.to_string().contains("not unique")
            && err.to_string().contains("mixed several variants"),
        "got: {err}"
    );
}

#[test]
fn combine_validation_targets_rejects_conflicting_ground_truth() {
    // R-P0-1 target-recombination guard: two validation records for the same producer disagree on
    // s1's y_true (4.0 vs 5.0) — the ground-truth reference was mixed (e.g. two variants in one
    // context). Scoring against a corrupted reference is refused. (Exercised through the public
    // `cross_fold_validation_reports`, which calls `combine_validation_targets`.)
    use crate::aggregation::PredictionUnitId;
    use crate::ids::SampleId;
    use crate::metrics::{RegressionTargetBlock, RegressionTargetRecord};

    let node = NodeId::new("model:pls").unwrap();
    let pred = |fold: &str, rows: &[(&str, f64)]| PredictionBlock {
        prediction_id: None,
        producer_node: node.clone(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new(fold).unwrap()),
        sample_ids: rows
            .iter()
            .map(|(s, _)| SampleId::new(*s).unwrap())
            .collect(),
        values: rows.iter().map(|(_, v)| vec![*v]).collect(),
        target_names: vec!["y".to_string()],
    };
    let record = |fold: &str, rows: &[(&str, f64)]| RegressionTargetRecord {
        producer_node: node.clone(),
        producer_port: None,
        variant_id: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new(fold).unwrap()),
        block: RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: rows
                .iter()
                .map(|(s, _)| PredictionUnitId::Sample(SampleId::new(*s).unwrap()))
                .collect(),
            values: rows.iter().map(|(_, v)| vec![*v]).collect(),
            target_names: vec!["y".to_string()],
        },
    };
    // Predictions are unique (s1, s2) so they pass the coverage gate; the y_true records conflict.
    let blocks = [pred("fold0", &[("s1", 1.0)]), pred("fold1", &[("s2", 2.0)])];
    let records = [
        record("fold0", &[("s1", 4.0)]),
        record("fold1", &[("s1", 5.0), ("s2", 2.0)]),
    ];
    let err = cross_fold_validation_reports(
        &blocks,
        &records,
        SCORE_METRICS,
        FoldPartitionMode::Partition,
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("conflicting ground truth"),
        "got: {err}"
    );
}

/// Emit the final decisions of a model with two binary targets.
struct IndicatorRefitController(OofEdgeController);

impl RuntimeController for IndicatorRefitController {
    fn controller_id(&self) -> &ControllerId {
        self.0.controller_id()
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let mut result = self.0.invoke(task)?;
        let target_names = vec!["a".to_string(), "b".to_string()];
        let block = &mut result.predictions[0];
        block.sample_ids = ["s1", "s2"].map(|id| SampleId::new(id).unwrap()).to_vec();
        block.values = vec![vec![0.0, 1.0], vec![0.0, 1.0]].into();
        block.target_names = target_names.clone();
        result.regression_targets = vec![crate::metrics::RegressionTargetBlock {
            level: PredictionLevel::Sample,
            unit_ids: block
                .sample_ids
                .iter()
                .cloned()
                .map(crate::aggregation::PredictionUnitId::Sample)
                .collect(),
            values: vec![vec![0.0, 1.0], vec![1.0, 1.0]].into(),
            target_names,
            validity_masks: None,
        }];
        Ok(result)
    }
}

#[test]
fn a_separate_refit_reads_the_declared_binary_targets() {
    let mut graph = oof_edge_graph();
    graph.nodes.truncate(1);
    graph.edges.clear();
    graph.metadata.insert(
        "classification_report".to_string(),
        json!({"profile": crate::metrics::BINARY_TARGETS_PROFILE, "node_id": "model:base"}),
    );
    let plan = build_execution_plan(
        "plan:indicators.refit",
        graph,
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit])),
    )
    .unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(IndicatorRefitController(OofEdgeController {
            id: ControllerId::new("controller:model").unwrap(),
            base_partition: Some(PredictionPartition::Final),
            sample_mode: OofSampleMode::Aligned,
        })))
        .unwrap();
    let provider = InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap());
    let parallel = ParallelScheduler::new(2).unwrap();
    for entry in 0..4 {
        let mut ctx = RunContext::new(RunId::new("run:indicators.refit").unwrap(), Some(11));
        let mut store = InMemoryArtifactStore::new();
        match entry {
            0 => SequentialScheduler.execute_campaign_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut ctx,
                Phase::Refit,
            ),
            1 => SequentialScheduler.execute_campaign_phase_with_data_provider_and_artifact_store(
                &plan,
                &controllers,
                &provider,
                &mut store,
                &mut ctx,
                Phase::Refit,
            ),
            2 => parallel.execute_campaign_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut ctx,
                Phase::Refit,
            ),
            _ => parallel.execute_campaign_phase_with_data_provider_and_artifact_store(
                &plan,
                &controllers,
                &provider,
                &mut store,
                &mut ctx,
                Phase::Refit,
            ),
        }
        .unwrap();
        let [report] = ctx.score_collector.as_slice() else {
            panic!("one final report is expected");
        };
        // Target `a` scores 0.5. Target `b` has one class and scores its recall, 1.
        assert!((report.metrics["balanced_accuracy"] - 0.75).abs() < 1e-12);
        assert_eq!(
            report.metric_profile.as_deref(),
            Some(crate::metrics::BINARY_TARGETS_PROFILE)
        );
    }
}

#[test]
fn a_declared_regression_reports_no_class_metric() {
    let samples = ["s1", "s2", "s3"].map(|id| SampleId::new(id).unwrap());
    let scored = |port: &str| {
        crate::metrics::score_regression_prediction_block(
            &PredictionBlock {
                prediction_id: None,
                producer_node: NodeId::new("model:base").unwrap(),
                producer_port: Some(port.to_string()),
                partition: PredictionPartition::Validation,
                fold_id: None,
                sample_ids: samples.to_vec(),
                values: vec![vec![1.0], vec![2.0], vec![2.0]].into(),
                target_names: vec!["y".to_string()],
            },
            &crate::metrics::RegressionTargetBlock {
                validity_masks: None,
                level: crate::policy::PredictionLevel::Sample,
                unit_ids: samples
                    .iter()
                    .cloned()
                    .map(crate::aggregation::PredictionUnitId::Sample)
                    .collect(),
                values: vec![vec![1.0], vec![2.0], vec![4.0]].into(),
                target_names: vec!["y".to_string()],
            },
            SCORE_METRICS,
        )
        .unwrap()
    };
    let reports = |task: Option<&str>| {
        let mut graph = oof_edge_graph();
        if let Some(task) = task {
            graph
                .metadata
                .insert("prediction_task".to_string(), json!(task));
        }
        let mut ctx = RunContext::new(RunId::new("run:task").unwrap(), None);
        // A classifier inside the graph keeps the scores of its decisions.
        bind_class_score_kind(
            &mut ctx.training_score_kinds,
            &NodeId::new("model:base").unwrap(),
            &Some("class".to_string()),
        )?;
        ctx.training_score_kinds
            .bind_classification_report(&graph)?;
        ctx.score_collector = vec![scored("pred"), scored("class")];
        Ok::<_, DagMlError>(ctx.build_score_set("plan:task", None).unwrap().reports)
    };

    // Two of the three rows are exact and one is wrong by 2: accuracy 2/3, RMSE sqrt(4/3).
    let undeclared = reports(None).unwrap();
    assert!((undeclared[0].metrics["accuracy"] - 2.0 / 3.0).abs() < 1e-12);
    let declared = reports(Some("regression")).unwrap();
    let names = |report: &RegressionMetricReport| {
        report
            .metrics
            .keys()
            .map(|name| name.split(':').next().unwrap().to_string())
            .collect::<BTreeSet<_>>()
    };
    assert_eq!(
        names(&declared[0]),
        BTreeSet::from(["mae", "mse", "r2", "rmse"].map(String::from))
    );
    assert!((declared[0].metrics["rmse"] - (4.0f64 / 3.0).sqrt()).abs() < 1e-12);
    assert!(declared[1].metrics.contains_key("accuracy"));

    let error = reports(Some("ranking")).unwrap_err().to_string();
    assert!(
        error.contains("prediction_task accepts `regression`"),
        "{error}"
    );
}
