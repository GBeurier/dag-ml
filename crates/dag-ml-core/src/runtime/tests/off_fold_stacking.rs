use super::*;

/// A stacking base + meta controller for the off-fold (REFIT) meta-feature
/// delivery test. `model:base` emits a Validation OOF block per fold in FIT_CV
/// AND a `Test` block (no fold, both samples, value 0.9) in REFIT. `model:meta`,
/// in REFIT, asserts it received BOTH the Validation-OOF `model:base.pred` input
/// (cross-fold, Validation partition) AND the SEPARATE off-fold `model:base.pred:refit`
/// input carrying the Test values — never mixing them.
struct StackingOffFoldController {
    id: ControllerId,
}

impl RuntimeController for StackingOffFoldController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        if task.node_plan.node_id.as_str() == "model:meta" {
            // The Validation OOF input is always present and Validation-only.
            let oof = task
                .prediction_inputs
                .get("model:base.pred")
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation("meta missing Validation OOF input".to_string())
                })?;
            if oof.partition != PredictionPartition::Validation {
                return Err(DagMlError::RuntimeValidation(format!(
                    "meta Validation OOF input has partition {:?}, expected Validation",
                    oof.partition
                )));
            }
            if task.phase == Phase::Refit {
                // The SEPARATE off-fold input carries the base Test predictions.
                let test = task
                    .prediction_inputs
                    .get("model:base.pred:refit")
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation(
                            "meta missing off-fold (test) prediction input".to_string(),
                        )
                    })?;
                if test.partition != PredictionPartition::Test
                    || test.fold_id.is_some()
                    || test.sample_ids
                        != vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()]
                    || test.values != vec![vec![0.9], vec![0.9]]
                    || test.prediction_width != 1
                {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "meta off-fold test input is malformed: partition={:?} fold={:?} samples={:?} values={:?}",
                        test.partition, test.fold_id, test.sample_ids, test.values
                    )));
                }
            }
        }

        let predictions = if task.node_plan.node_id.as_str() == "model:base" {
            match task.phase {
                Phase::FitCv => {
                    let samples = aligned_validation_samples(task);
                    vec![PredictionBlock {
                        prediction_id: Some("pred:model:base".to_string()),
                        producer_node: task.node_plan.node_id.clone(),
                        producer_port: None,
                        partition: PredictionPartition::Validation,
                        fold_id: task.fold_id.clone(),
                        sample_ids: samples.clone(),
                        values: vec![vec![0.5]; samples.len()].into(),
                        target_names: vec!["y".to_string()],
                    }]
                }
                Phase::Refit => {
                    let samples = vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()];
                    vec![PredictionBlock {
                        prediction_id: Some("pred:model:base:test".to_string()),
                        producer_node: task.node_plan.node_id.clone(),
                        producer_port: None,
                        partition: PredictionPartition::Test,
                        fold_id: None,
                        sample_ids: samples.clone(),
                        values: vec![vec![0.9]; samples.len()].into(),
                        target_names: vec!["y".to_string()],
                    }]
                }
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };

        let handle_id = if task.node_plan.node_id.as_str() == "model:base" {
            301
        } else {
            302
        };
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: Vec::new(),
            consumed_data_views: std::collections::BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([(
                "pred".to_string(),
                HandleRef {
                    handle: handle_id,
                    kind: HandleKind::Data,
                    owner_controller: self.id.clone(),
                },
            )]),
            predictions,
            observation_predictions: Vec::new(),
            aggregated_predictions: Vec::new(),
            explanations: Vec::new(),
            shape_deltas: Vec::new(),
            artifacts: Vec::new(),
            artifact_handles: BTreeMap::new(),
            fit_influence_diagnostics: Vec::new(),
            regression_targets: Vec::new(),
            procedure_results: Vec::new(),
            operator_elapsed_ns: None,
            rows_without_prediction: Default::default(),
            lineage: LineageRecord {
                record_id: LineageId::new(format!(
                    "lineage:stack:{}:{}:{}",
                    task.node_plan.node_id,
                    task.phase.as_str(),
                    task.fold_id
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "nofold".to_string())
                ))
                .unwrap(),
                run_id: task.run_id.clone(),
                node_id: task.node_plan.node_id.clone(),
                phase: task.phase,
                controller_id: self.id.clone(),
                controller_version: task.node_plan.controller_version.clone(),
                variant_id: task.variant_id.clone(),
                fold_id: task.fold_id.clone(),
                branch_path: task.branch_path.clone(),
                input_lineage: Vec::new(),
                artifact_refs: Vec::new(),
                params_fingerprint: task.node_plan.params_fingerprint.clone(),
                data_model_shape_fingerprint: None,
                aggregation_policy_fingerprint: None,
                seed: task.seed,
                unsafe_flags: BTreeSet::new(),
                metrics: BTreeMap::new(),
                loss_attestations: Vec::new(),
                early_stopping_records: Vec::new(),
                fit_observation: None,
                target_domain: None,
            },
        })
    }
}

#[test]
fn stacking_meta_node_receives_base_test_predictions_in_refit() {
    // Backlog #16 (b): a stacking meta-node receives the base node's REFIT test
    // predictions as a SEPARATE prediction input (`model:base.pred:refit`,
    // partition Test, carrying values), alongside the unchanged Validation-OOF
    // input (`model:base.pred`). The host meta-model predicts the test set from
    // the off-fold input; the Validation OOF stays the FIT_CV training feature.
    let plan = build_execution_plan(
        "plan:stack.offfold",
        oof_edge_graph(),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit])),
    )
    .unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(StackingOffFoldController {
            id: ControllerId::new("controller:model").unwrap(),
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:stack.offfold").unwrap(), Some(11));

    // FIT_CV populates Validation OOF for the base (2 folds).
    SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::FitCv)
        .unwrap();
    assert_eq!(
        ctx.prediction_store
            .blocks()
            .iter()
            .filter(|block| block.partition == PredictionPartition::Validation)
            .count(),
        2,
        "FIT_CV recorded the base Validation OOF (Validation-only)"
    );

    // REFIT: the base emits a Test block; the meta-node's invoke asserts it
    // received both inputs correctly (the controller errors otherwise).
    let refit_results = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::Refit)
        .unwrap();
    assert_eq!(
        refit_results
            .iter()
            .filter(|result| result.node_id.as_str() == "model:meta")
            .count(),
        1,
        "the meta-node ran in REFIT and accepted the off-fold test input"
    );
}

#[test]
fn stacking_best_fold_refit_reads_selected_cv_test_block() {
    let mut plan = build_execution_plan(
        "plan:stack.best.fold",
        oof_edge_graph(),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit])),
    )
    .unwrap();
    let meta = plan
        .graph_plan
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:meta")
        .unwrap();
    meta.metadata
        .insert("stacking_test_aggregation".to_string(), json!("best_fold"));
    meta.metadata
        .insert("stacking_test_metric".to_string(), json!("rmse"));
    let mut ctx = RunContext::new(RunId::new("run:stack.best.fold").unwrap(), Some(11));
    for (fold, value, rmse) in [("fold:0", 0.4, 4.0), ("fold:1", 0.2, 2.0)] {
        ctx.prediction_store
            .append(PredictionBlock {
                prediction_id: None,
                producer_node: NodeId::new("model:base").unwrap(),
                producer_port: None,
                partition: PredictionPartition::Test,
                fold_id: Some(FoldId::new(fold).unwrap()),
                sample_ids: vec![SampleId::new("test:0").unwrap()],
                values: vec![vec![value]].into(),
                target_names: vec!["y".to_string()],
            })
            .unwrap();
        ctx.score_collector.push(
            serde_json::from_value(json!({
                "producer_node": "model:base", "partition": "validation", "fold_id": fold,
                "level": "sample", "row_count": 1, "target_width": 1,
                "metrics": {"rmse": rmse}
            }))
            .unwrap(),
        );
    }
    ctx.prediction_store
        .append(PredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:base").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Test,
            fold_id: None,
            sample_ids: vec![SampleId::new("test:0").unwrap()],
            values: vec![vec![0.9]].into(),
            target_names: vec!["y".to_string()],
        })
        .unwrap();
    let edge = &plan.graph_plan.graph.edges[0];
    let input = collect_off_fold_prediction_input(
        &plan,
        edge,
        &ctx,
        &PhaseScope {
            phase: Phase::Refit,
            variant_id: None,
            variant: None,
            fold_id: None,
            seed_root: None,
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(input.spec.values, vec![vec![0.2]]);
    assert_eq!(input.spec.fold_id, None);
    plan.graph_plan
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:meta")
        .unwrap()
        .metadata
        .insert(
            "stacking_test_aggregation".to_string(),
            json!("weighted_mean"),
        );
    let weighted = collect_off_fold_prediction_input(
        &plan,
        &plan.graph_plan.graph.edges[0],
        &ctx,
        &PhaseScope {
            phase: Phase::Refit,
            variant_id: None,
            variant: None,
            fold_id: None,
            seed_root: None,
        },
    )
    .unwrap()
    .unwrap();
    assert!(
        (weighted.spec.values[0][0] - (0.4 / 4.0 + 0.2 / 2.0) / (1.0 / 4.0 + 1.0 / 2.0)).abs()
            < 1e-9,
        "weighted feature was {}",
        weighted.spec.values[0][0]
    );
    let nodes = &mut plan.graph_plan.graph.nodes;
    let meta = nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:meta");
    let meta = &mut meta.unwrap().metadata;
    meta.insert("stacking_test_aggregation".to_string(), json!("mean"));
    let mut scope = PhaseScope {
        phase: Phase::Refit,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };
    let edge = &plan.graph_plan.graph.edges[0];
    let mean = collect_off_fold_prediction_input(&plan, edge, &ctx, &scope);
    let mean = mean.unwrap().unwrap().spec.values[0][0];
    assert!((mean - 0.3).abs() < 1e-12, "mean feature was {mean}");
    // The final model never stands in for the models of the folds.
    scope.phase = Phase::Predict;
    let refused = collect_off_fold_prediction_input(&plan, edge, &ctx, &scope);
    let refused = refused.err().unwrap().to_string();
    assert!(refused.contains("has none of them"), "{refused}");
}

#[test]
fn stacking_cv_test_input_selects_only_current_fold_and_never_validation() {
    let plan = build_execution_plan(
        "plan:stack.cv.fold.test",
        oof_edge_graph(),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv])),
    )
    .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:stack.cv.fold.test").unwrap(), Some(11));
    for (fold, partition, value) in [
        ("fold:0", PredictionPartition::Test, 0.2),
        ("fold:1", PredictionPartition::Test, 0.8),
        ("fold:0", PredictionPartition::Validation, 99.0),
    ] {
        ctx.prediction_store
            .append(PredictionBlock {
                prediction_id: None,
                producer_node: NodeId::new("model:base").unwrap(),
                producer_port: None,
                partition,
                fold_id: Some(FoldId::new(fold).unwrap()),
                sample_ids: vec![SampleId::new("external:test").unwrap()],
                values: vec![vec![value]].into(),
                target_names: vec!["y".to_string()],
            })
            .unwrap();
    }
    let input = collect_cv_fold_test_prediction_input(
        &plan,
        &plan.graph_plan.graph.edges[0],
        &ctx,
        &PhaseScope {
            phase: Phase::FitCv,
            variant_id: None,
            variant: None,
            fold_id: Some(FoldId::new("fold:1").unwrap()),
            seed_root: None,
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(input.spec.partition, PredictionPartition::Test);
    assert_eq!(input.spec.fold_id, Some(FoldId::new("fold:1").unwrap()));
    assert_eq!(input.spec.values, vec![vec![0.8]]);
    assert_ne!(
        input.handle.handle,
        deterministic_oof_handle(
            &plan,
            &plan.graph_plan.graph.edges[0],
            &ctx,
            &PhaseScope {
                phase: Phase::FitCv,
                variant_id: None,
                variant: None,
                fold_id: Some(FoldId::new("fold:1").unwrap()),
                seed_root: None,
            },
        )
        .unwrap(),
    );
}

pub(super) fn sample_relations_envelope(rows: &[(&str, &str)]) -> ExternalDataPlanEnvelope {
    let records = rows
        .iter()
        .map(|(sample, site)| {
            let mut relation = SampleRelation::new(
                ObservationId::new(format!("obs:{}", sample.replace(':', "."))).unwrap(),
                SampleId::new(*sample).unwrap(),
            );
            relation
                .metadata
                .insert("site".to_string(), serde_json::json!(site));
            relation
        })
        .collect::<Vec<_>>();
    let relations = Relations::from(SampleRelationSet { records });
    relations.validate().unwrap();
    // Match the data_binding() helper's fingerprints so the provider accepts the
    // binding; require_relations is satisfied by coordinator_relations presence.
    ExternalDataPlanEnvelope {
        schema_version: crate::data::EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION,
        schema_fingerprint: "f97b37872fa22134b508f98fd8e207e5b776b52594fb8f6f5c3e15bee212246b"
            .to_string(),
        plan_fingerprint: "7c5431d85574b3f337022fa5d25971d5b5cf445b90331b49938f573ff6901e4d"
            .to_string(),
        relation_fingerprint: Some(
            "a3a7e329df35db9f2883a17b8611b7fae6dcaa031875e3ec2c9be1b9e29cbe10".to_string(),
        ),
        data_content_fingerprint: None,
        target_content_fingerprint: None,
        coordinator_relations: Some(relations),
        predict_cohort: None,
    }
}

/// R-P2-22 (REFIT-EXCLUDES-TEST): the REFIT final-fit universe (`DataRequestPartition::FullTrain`)
/// is exactly the fold set's train pool (`fold_set.sample_ids`), which the splitter partitioned into
/// train/validation folds. A held-out TEST sample is never passed to the splitter — it is requested
/// separately via `DataRequestPartition::Predict` (host-resolved, `sample_ids == None`) — so it can
/// never appear in the refit universe. This pins both halves of that invariant.
#[test]
fn refit_full_train_universe_excludes_held_out_test_partition() {
    let train: Vec<SampleId> = ["sample:1", "sample:2", "sample:3", "sample:4"]
        .iter()
        .map(|s| SampleId::new(*s).unwrap())
        .collect();
    let fold_set = FoldSet {
        id: "folds:refit.universe".to_string(),
        sample_ids: train.clone(),
        folds: vec![
            FoldAssignment {
                fold_id: FoldId::new("fold:0").unwrap(),
                train_sample_ids: vec![train[2].clone(), train[3].clone()],
                validation_sample_ids: vec![train[0].clone(), train[1].clone()],
                metadata: BTreeMap::new(),
            },
            FoldAssignment {
                fold_id: FoldId::new("fold:1").unwrap(),
                train_sample_ids: vec![train[0].clone(), train[1].clone()],
                validation_sample_ids: vec![train[2].clone(), train[3].clone()],
                metadata: BTreeMap::new(),
            },
        ],
        sample_groups: BTreeMap::new(),
        partition_mode: FoldPartitionMode::Partition,
        train_exclusion: FoldTrainExclusion::Relations,
        target_missing_sample_ids: Vec::new(),
    };
    fold_set.validate().unwrap();

    // REFIT resolves to FullTrain; its universe is exactly the fold (train) pool.
    let refit_universe =
        sample_ids_for_partition(DataRequestPartition::FullTrain, Some(&fold_set), None)
            .expect("FullTrain yields the fold-set universe");
    assert_eq!(
        refit_universe, train,
        "REFIT FullTrain universe is exactly the splitter's train pool"
    );

    // A held-out test sample — present in NEITHER fold and NOT in fold_set.sample_ids — is
    // structurally absent from the refit universe (the splitter never saw it).
    let held_out_test = SampleId::new("sample:test_only").unwrap();
    assert!(
        !refit_universe.contains(&held_out_test),
        "the held-out test partition can never enter the refit training universe"
    );

    // The TEST/PREDICT partition is host-resolved: the core enumerates no sample ids for it,
    // so it cannot be conflated with the fold universe.
    assert!(
        sample_ids_for_partition(DataRequestPartition::Predict, Some(&fold_set), None).is_none(),
        "Predict (test/final) is host-resolved, never enumerated from the fold set"
    );
}
