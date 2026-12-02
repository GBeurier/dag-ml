use super::*;

#[test]
fn requires_oof_prediction_edge_supplies_validated_prediction_handle() {
    let plan = build_execution_plan(
        "plan:oof.edge.success",
        oof_edge_graph(),
        oof_edge_campaign(),
        &manifests(),
    )
    .unwrap();
    let controllers = oof_edge_runtime_controllers(
        Some(PredictionPartition::Validation),
        OofSampleMode::Aligned,
    );
    let mut ctx = RunContext::new(RunId::new("run:oof.edge.success").unwrap(), Some(11));

    let results = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::FitCv)
        .unwrap();

    assert_eq!(results.len(), 4);
    assert_eq!(ctx.prediction_store.blocks().len(), 2);
    assert_eq!(
        results
            .iter()
            .filter(|result| result.node_id.as_str() == "model:meta")
            .count(),
        2
    );
}

#[test]
fn requires_oof_prediction_edge_rejects_missing_validation_predictions() {
    let plan = build_execution_plan(
        "plan:oof.edge.missing",
        oof_edge_graph(),
        oof_edge_campaign(),
        &manifests(),
    )
    .unwrap();
    let controllers = oof_edge_runtime_controllers(None, OofSampleMode::Aligned);
    let mut ctx = RunContext::new(RunId::new("run:oof.edge.missing").unwrap(), Some(11));

    let error = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::FitCv)
        .unwrap_err();

    assert!(matches!(&error, DagMlError::OofValidation(_)));
    assert_eq!(error.category(), "validation");
    assert_eq!(error.code(), "oof_validation");
    assert_eq!(error.error_code(), 4);
    let message = error.to_string();
    assert!(message.contains("requires OOF validation predictions"));
    assert!(message.contains("model:base"));
}

#[test]
fn requires_oof_prediction_edge_rejects_train_predictions_as_features() {
    let plan = build_execution_plan(
        "plan:oof.edge.train",
        oof_edge_graph(),
        oof_edge_campaign(),
        &manifests(),
    )
    .unwrap();
    let controllers =
        oof_edge_runtime_controllers(Some(PredictionPartition::Train), OofSampleMode::Aligned);
    let mut ctx = RunContext::new(RunId::new("run:oof.edge.train").unwrap(), Some(11));

    let error = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::FitCv)
        .unwrap_err()
        .to_string();

    assert!(error.contains("requires OOF validation predictions"));
}

#[test]
fn requires_oof_prediction_edge_carries_validation_oof_values_in_fit_cv() {
    // Option A: the meta-node `PredictionInputSpec` carries the Validation OOF
    // value rows so a host can build the stacking matrix during FIT_CV.
    let plan = build_execution_plan(
        "plan:oof.edge.values",
        oof_edge_graph(),
        oof_edge_campaign(),
        &manifests(),
    )
    .unwrap();

    let captured = Arc::new(Mutex::new(Vec::new()));
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(CaptureOofValuesController {
            id: ControllerId::new("controller:model").unwrap(),
            captured: Arc::clone(&captured),
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:oof.edge.values").unwrap(), Some(11));

    SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::FitCv)
        .unwrap();

    let observed = captured.lock().unwrap();
    // One meta-node invocation per fold (fold:0 -> s1, fold:1 -> s2).
    assert_eq!(observed.len(), 2);
    let by_sample = observed
        .iter()
        .map(|(sample_ids, values, width)| {
            // Values stay aligned 1:1 with sample_ids at the declared width.
            assert_eq!(values.len(), sample_ids.len());
            assert_eq!(*width, 1);
            assert!(values.iter().all(|row| row.len() == *width));
            (sample_ids[0].to_string(), values[0][0])
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(by_sample.get("s1"), Some(&0.25));
    assert_eq!(by_sample.get("s2"), Some(&0.75));
}

#[test]
fn requires_oof_prediction_edge_rejects_fold_misalignment() {
    let plan = build_execution_plan(
        "plan:oof.edge.misaligned",
        oof_edge_graph(),
        oof_edge_campaign(),
        &manifests(),
    )
    .unwrap();
    let controllers = oof_edge_runtime_controllers(
        Some(PredictionPartition::Validation),
        OofSampleMode::Swapped,
    );
    let mut ctx = RunContext::new(RunId::new("run:oof.edge.misaligned").unwrap(), Some(11));

    let error = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::FitCv)
        .unwrap_err();

    assert!(matches!(&error, DagMlError::OofValidation(_)));
    assert!(error
        .to_string()
        .contains("do not match validation samples"));
}

#[test]
fn requires_oof_edge_exact_coverage_is_mandatory_even_without_fold_alignment_flag() {
    // R-P0-2: exact OOF coverage used to be gated by `requires_fold_alignment`, making completeness
    // CONDITIONAL — a `requires_oof` edge that left the flag unset admitted blocks that merely exist.
    // The check is now mandatory for every `requires_oof` stacking edge reaching the runtime, so a
    // fold-misaligned OOF block is rejected even with `requires_fold_alignment: false`.
    let mut graph = oof_edge_graph();
    graph.id = "g:oof.edge.no.align".to_string();
    graph.edges[0].contract.requires_fold_alignment = false;
    assert!(graph.edges[0].contract.requires_oof);

    let plan = build_execution_plan(
        "plan:oof.edge.no.align",
        graph,
        oof_edge_campaign(),
        &manifests(),
    )
    .unwrap();
    let controllers = oof_edge_runtime_controllers(
        Some(PredictionPartition::Validation),
        OofSampleMode::Swapped,
    );
    let mut ctx = RunContext::new(RunId::new("run:oof.edge.no.align").unwrap(), Some(11));

    let error = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::FitCv)
        .unwrap_err()
        .to_string();

    assert!(
        error.contains("do not match validation samples"),
        "exact OOF coverage must fire without the fold-alignment flag: {error}"
    );
}

#[test]
fn requires_oof_prediction_edge_refit_uses_cv_oof_coverage() {
    let plan = build_execution_plan(
        "plan:oof.edge.refit",
        oof_edge_graph(),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit])),
    )
    .unwrap();
    let fit_controllers = oof_edge_runtime_controllers(
        Some(PredictionPartition::Validation),
        OofSampleMode::Aligned,
    );
    let mut ctx = RunContext::new(RunId::new("run:oof.edge.refit").unwrap(), Some(11));
    SequentialScheduler
        .execute_campaign_phase(&plan, &fit_controllers, &mut ctx, Phase::FitCv)
        .unwrap();
    assert_eq!(ctx.prediction_store.blocks().len(), 2);

    let refit_controllers = oof_edge_runtime_controllers(None, OofSampleMode::Aligned);
    let refit_results = SequentialScheduler
        .execute_campaign_phase(&plan, &refit_controllers, &mut ctx, Phase::Refit)
        .unwrap();

    assert_eq!(refit_results.len(), 2);
    assert_eq!(
        refit_results
            .iter()
            .filter(|result| result.node_id.as_str() == "model:meta")
            .count(),
        1
    );
}

#[test]
fn d9_golden_oof_refit_and_predict_replay_mock_run() {
    #[derive(serde::Deserialize)]
    struct D9GoldenFixture {
        golden_scenarios: Vec<D9GoldenScenario>,
    }

    #[derive(serde::Deserialize)]
    struct D9GoldenScenario {
        scenario_id: String,
        mock_phase_path: Vec<String>,
    }

    let fixture: D9GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/data/d9_golden_multisource_scenarios.json"
    ))
    .unwrap();
    assert_eq!(fixture.golden_scenarios.len(), 7);

    for (index, scenario) in fixture.golden_scenarios.iter().enumerate() {
        assert_eq!(scenario.mock_phase_path, ["fit_cv", "refit", "predict"]);
        let oof_plan = build_execution_plan(
            format!("plan:d9.oof.refit.{index}"),
            oof_edge_graph(),
            oof_edge_campaign(),
            &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit])),
        )
        .unwrap();
        let mut oof_ctx = RunContext::new(
            RunId::new(format!("run:d9.oof.refit.{index}")).unwrap(),
            Some(11),
        );
        let fit_controllers = oof_edge_runtime_controllers(
            Some(PredictionPartition::Validation),
            OofSampleMode::Aligned,
        );
        let fit_results = SequentialScheduler
            .execute_campaign_phase(&oof_plan, &fit_controllers, &mut oof_ctx, Phase::FitCv)
            .unwrap();
        assert_eq!(
            fit_results.len(),
            4,
            "{} did not mock-run fit_cv through OOF",
            scenario.scenario_id
        );
        assert_eq!(
            oof_ctx.prediction_store.blocks().len(),
            2,
            "{} did not emit complete validation OOF",
            scenario.scenario_id
        );

        let refit_controllers = oof_edge_runtime_controllers(None, OofSampleMode::Aligned);
        let refit_results = SequentialScheduler
            .execute_campaign_phase(&oof_plan, &refit_controllers, &mut oof_ctx, Phase::Refit)
            .unwrap();
        assert_eq!(
            refit_results
                .iter()
                .filter(|result| result.node_id.as_str() == "model:meta")
                .count(),
            1,
            "{} did not mock-run refit with full OOF coverage",
            scenario.scenario_id
        );

        let replay_plan = fixture_plan(&format!("plan:d9.predict.replay.{index}"));
        let bundle = replay_bundle(&replay_plan);
        let request = replay_request(&bundle, Phase::Predict);
        let envelopes = replay_envelopes();
        let provider = replay_data_provider();
        let store = replay_artifact_store(&bundle);
        let controllers = replay_runtime_controllers();
        let mut replay_ctx = RunContext::new(
            RunId::new(format!("run:d9.predict.replay.{index}")).unwrap(),
            Some(11),
        );
        let replay_results = SequentialScheduler
            .execute_bundle_replay(
                BundleReplayExecution {
                    plan: &replay_plan,
                    bundle: &bundle,
                    replay_request: &request,
                    prediction_cache_store: None,
                    controllers: &controllers,
                    data_provider: &provider,
                    artifact_store: &store,
                    data_envelopes: &envelopes,
                },
                &mut replay_ctx,
            )
            .unwrap();

        assert_eq!(
            replay_results.len(),
            2,
            "{} did not mock-run predict replay",
            scenario.scenario_id
        );
        assert_eq!(provider.view_records().len(), 1);
        assert_eq!(
            provider.view_records()[0].view.partition,
            DataRequestPartition::Predict
        );
        assert_eq!(replay_ctx.prediction_store.blocks().len(), 1);
        assert_eq!(
            replay_ctx.prediction_store.blocks()[0].partition,
            PredictionPartition::Final
        );
    }
}

#[test]
fn requires_oof_prediction_edge_feeds_live_group_units_to_fit_cv_and_refit() {
    let plan = live_group_oof_runtime_plan();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(GroupAggregatedOofController {
            id: ControllerId::new("controller:model").unwrap(),
        }))
        .unwrap();
    let envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
    ))
    .unwrap();
    let data_provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data").unwrap(),
        envelope,
    )
    .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:live.group.oof").unwrap(), Some(19));

    let fit_results = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &data_provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();

    assert_eq!(fit_results.len(), 4);
    assert!(ctx.prediction_store.blocks().is_empty());
    assert_eq!(ctx.aggregated_prediction_store.blocks().len(), 2);
    assert_eq!(
        ctx.aggregated_prediction_store
            .blocks()
            .iter()
            .map(|block| (&block.fold_id, block.level, block.unit_ids.clone()))
            .collect::<Vec<_>>(),
        vec![
            (
                &Some(FoldId::new("fold:0").unwrap()),
                PredictionLevel::Group,
                vec![PredictionUnitId::Group(GroupId::new("plant.A").unwrap())],
            ),
            (
                &Some(FoldId::new("fold:1").unwrap()),
                PredictionLevel::Group,
                vec![PredictionUnitId::Group(GroupId::new("plant.B").unwrap())],
            ),
        ]
    );

    let refit_results = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &data_provider,
            &mut ctx,
            Phase::Refit,
        )
        .unwrap();

    assert_eq!(refit_results.len(), 2);
    assert_eq!(
        refit_results
            .iter()
            .filter(|result| result.node_id.as_str() == "model:meta")
            .count(),
        1
    );
}

#[test]
fn aggregated_oof_edge_rejects_relation_level_train_validation_overlap() {
    let plan = live_group_oof_runtime_plan();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(GroupAggregatedOofController {
            id: ControllerId::new("controller:model").unwrap(),
        }))
        .unwrap();
    let mut envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
    ))
    .unwrap();
    for record in &mut envelope
        .coordinator_relations
        .as_mut()
        .expect("fixture carries coordinator relations")
        .records
    {
        if record.sample_id.as_str() == "sample:2" {
            record.group_id = Some(GroupId::new("plant.A").unwrap());
        }
    }
    let data_provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data").unwrap(),
        envelope,
    )
    .unwrap();
    let mut ctx = RunContext::new(
        RunId::new("run:live.group.oof.relation-overlap").unwrap(),
        Some(19),
    );

    let error = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &data_provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap_err();

    assert!(matches!(&error, DagMlError::OofValidation(_)));
    let message = error.to_string();
    assert!(
        message.contains("both train and validation partitions"),
        "unexpected overlap error: {message}"
    );
}

#[test]
fn refit_oof_accepts_grouped_repeated_aggregation_and_refuses_origin_leakage() {
    let fold_set = grouped_repetition_fold_set();
    let relations = grouped_repetition_relations();
    let leakage_policy = grouped_leakage_policy();
    relations
        .validate_against_fold_set(&fold_set, &leakage_policy)
        .unwrap();

    let mut leaky_relations = relations.clone();
    leaky_relations.records.push(sample_relation(
        "obs:s1:leaky_aug",
        "s1",
        "target:product1",
        "group:product1",
        Some("s2"),
        true,
    ));
    let leak_error = leaky_relations
        .validate_against_fold_set(&fold_set, &leakage_policy)
        .unwrap_err()
        .to_string();
    assert!(
        leak_error.contains("leaks origin sample"),
        "unexpected leakage error: {leak_error}"
    );

    let plan = build_execution_plan(
        "plan:oof.edge.grouped-repetition.refit",
        oof_edge_graph(),
        grouped_oof_campaign(fold_set.clone()),
        &oof_edge_manifests(BTreeSet::from([Phase::Refit])),
    )
    .unwrap();
    let mut ctx = RunContext::new(
        RunId::new("run:oof.edge.grouped-repetition.refit").unwrap(),
        Some(11),
    );

    let fold0 = aggregate_observation_predictions(
        &ObservationPredictionBlock {
            prediction_id: Some("pred:model:base:fold0:obs".to_string()),
            producer_node: NodeId::new("model:base").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            observation_ids: vec![
                ObservationId::new("obs:s1:a").unwrap(),
                ObservationId::new("obs:s1:b").unwrap(),
                ObservationId::new("obs:s1rep:a").unwrap(),
            ],
            values: vec![vec![1.0], vec![3.0], vec![4.0]],
            weights: Vec::new(),
            target_names: vec!["y".to_string()],
        },
        &relations,
        &AggregationPolicy::default(),
        &[
            SampleId::new("s1").unwrap(),
            SampleId::new("s1_rep").unwrap(),
        ],
    )
    .unwrap();
    assert_eq!(fold0.values, vec![vec![2.0], vec![4.0]]);
    ctx.prediction_store.append(fold0).unwrap();

    let fold1 = aggregate_observation_predictions(
        &ObservationPredictionBlock {
            prediction_id: Some("pred:model:base:fold1:obs".to_string()),
            producer_node: NodeId::new("model:base").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:1").unwrap()),
            observation_ids: vec![
                ObservationId::new("obs:s2:a").unwrap(),
                ObservationId::new("obs:s2:b").unwrap(),
            ],
            values: vec![vec![10.0], vec![14.0]],
            weights: Vec::new(),
            target_names: vec!["y".to_string()],
        },
        &relations,
        &AggregationPolicy::default(),
        &[SampleId::new("s2").unwrap()],
    )
    .unwrap();
    assert_eq!(fold1.values, vec![vec![12.0]]);
    ctx.prediction_store.append(fold1).unwrap();

    let fold2 = aggregate_observation_predictions(
        &ObservationPredictionBlock {
            prediction_id: Some("pred:model:base:fold2:obs".to_string()),
            producer_node: NodeId::new("model:base").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:2").unwrap()),
            observation_ids: vec![ObservationId::new("obs:s3:a").unwrap()],
            values: vec![vec![20.0]],
            weights: Vec::new(),
            target_names: vec!["y".to_string()],
        },
        &relations,
        &AggregationPolicy::default(),
        &[SampleId::new("s3").unwrap()],
    )
    .unwrap();
    assert_eq!(fold2.values, vec![vec![20.0]]);
    ctx.prediction_store.append(fold2).unwrap();
    assert_eq!(ctx.prediction_store.blocks().len(), 3);

    let controllers = expected_refit_oof_runtime_controllers(
        vec![
            FoldId::new("fold:0").unwrap(),
            FoldId::new("fold:1").unwrap(),
            FoldId::new("fold:2").unwrap(),
        ],
        vec![
            SampleId::new("s1").unwrap(),
            SampleId::new("s1_rep").unwrap(),
            SampleId::new("s2").unwrap(),
            SampleId::new("s3").unwrap(),
        ],
        vec!["y".to_string()],
    );
    let refit_results = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::Refit)
        .unwrap();

    assert_eq!(refit_results.len(), 2);
    assert_eq!(
        refit_results
            .iter()
            .filter(|result| result.node_id.as_str() == "model:meta")
            .count(),
        1
    );
}

#[test]
fn requires_oof_prediction_edge_refit_rejects_incomplete_oof_coverage() {
    let plan = build_execution_plan(
        "plan:oof.edge.refit.incomplete",
        oof_edge_graph(),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit])),
    )
    .unwrap();
    let mut ctx = RunContext::new(
        RunId::new("run:oof.edge.refit.incomplete").unwrap(),
        Some(11),
    );
    ctx.prediction_store
        .append(PredictionBlock {
            prediction_id: Some("pred:model:base:fold0".to_string()),
            producer_node: NodeId::new("model:base").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            sample_ids: vec![SampleId::new("s1").unwrap()],
            values: vec![vec![0.5]],
            target_names: vec!["y".to_string()],
        })
        .unwrap();
    let controllers = oof_edge_runtime_controllers(None, OofSampleMode::Aligned);

    let error = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::Refit)
        .unwrap_err()
        .to_string();

    assert!(error.contains("do not cover the refit sample universe"));
    assert!(error.contains("cause=partial_oof_without_policy"));
}

#[test]
fn requires_oof_prediction_edge_refit_skips_incomplete_oof_when_explicit() {
    let plan = build_execution_plan(
        "plan:oof.edge.refit.incomplete.skip",
        oof_edge_graph_with_refit_policy("skip_refit_on_incomplete_oof"),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit])),
    )
    .unwrap();
    let mut ctx = RunContext::new(
        RunId::new("run:oof.edge.refit.incomplete.skip").unwrap(),
        Some(11),
    );
    ctx.prediction_store
        .append(PredictionBlock {
            prediction_id: Some("pred:model:base:fold0".to_string()),
            producer_node: NodeId::new("model:base").unwrap(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            sample_ids: vec![SampleId::new("s1").unwrap()],
            values: vec![vec![0.5]],
            target_names: vec!["y".to_string()],
        })
        .unwrap();
    let controllers = oof_edge_runtime_controllers(None, OofSampleMode::Aligned);

    let results = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::Refit)
        .unwrap();

    assert_eq!(
        results
            .iter()
            .filter(|result| result.node_id.as_str() == "model:meta")
            .count(),
        0
    );
    assert_eq!(
        results
            .iter()
            .filter(|result| result.node_id.as_str() == "model:base")
            .count(),
        1
    );
}

#[test]
fn requires_oof_prediction_edge_refit_cv_only_skips_without_oof() {
    let plan = build_execution_plan(
        "plan:oof.edge.refit.cv_only",
        oof_edge_graph_with_refit_policy("cv_only"),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit])),
    )
    .unwrap();
    let controllers = oof_edge_runtime_controllers(None, OofSampleMode::Aligned);
    let mut ctx = RunContext::new(RunId::new("run:oof.edge.refit.cv_only").unwrap(), Some(11));

    let results = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::Refit)
        .unwrap();

    assert_eq!(
        results
            .iter()
            .filter(|result| result.node_id.as_str() == "model:meta")
            .count(),
        0
    );
    assert_eq!(
        results
            .iter()
            .filter(|result| result.node_id.as_str() == "model:base")
            .count(),
        1
    );
}

#[test]
fn requires_oof_prediction_edge_refit_rejects_missing_validation_predictions() {
    // REGRESSION (0681cc6 dropped the empty-OOF guard from `validate_refit_oof_edge`): a direct REFIT
    // with NO validation OOF at all — the FIT_CV phase was never run for the producer — must report the
    // missing-OOF edge ("requires OOF validation predictions"), the same contract `validate_fit_cv_oof_edge`
    // and `validate_refit_aggregated_oof_edge` enforce, instead of mislabeling zero coverage as
    // `partial_oof_without_policy`. Only the default full-coverage policy turns empty into this error;
    // `cv_only` / `skip_refit_on_incomplete_oof` still skip REFIT with zero OOF (see the two tests above).
    let plan = build_execution_plan(
        "plan:oof.edge.refit.missing",
        oof_edge_graph(),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit])),
    )
    .unwrap();
    let controllers = oof_edge_runtime_controllers(None, OofSampleMode::Aligned);
    let mut ctx = RunContext::new(RunId::new("run:oof.edge.refit.missing").unwrap(), Some(11));

    let error = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut ctx, Phase::Refit)
        .unwrap_err()
        .to_string();

    assert!(
        error.contains("requires OOF validation predictions"),
        "got: {error}"
    );
    assert!(error.contains("model:base"), "got: {error}");
    assert!(
        !error.contains("partial_oof_without_policy"),
        "empty OOF must not be reported as partial coverage, got: {error}"
    );
}

#[test]
fn refit_oof_cover_is_partition_mode_aware() {
    // REGRESSION (8dd4c6e over-rejected ShuffleSplit): the refit OOF-coverage edge validator must be
    // FoldPartitionMode-aware. Under Partition (KFold) a sample covered by two folds is a duplicated
    // fold and stays REJECTED; under Resampled (ShuffleSplit / repeated CV) a sample is legitimately
    // validated in several folds (its predictions are averaged), so the across-fold multiplicity PASSES.
    let edge = EdgeSpec {
        source: PortRef {
            node_id: NodeId::new("model:base").unwrap(),
            port_name: "pred".to_string(),
        },
        target: PortRef {
            node_id: NodeId::new("model:meta").unwrap(),
            port_name: "pred".to_string(),
        },
        contract: EdgeContract {
            requires_oof: true,
            requires_fold_alignment: true,
            ..EdgeContract::new(PortKind::Prediction, None)
        },
    };
    let val_block = |fold: &str, samples: &[&str]| PredictionBlock {
        prediction_id: None,
        producer_node: NodeId::new("model:base").unwrap(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new(fold).unwrap()),
        sample_ids: samples.iter().map(|s| SampleId::new(*s).unwrap()).collect(),
        values: samples.iter().map(|_| vec![0.5]).collect(),
        target_names: vec!["y".to_string()],
    };

    // Resampled fold set: two ShuffleSplit folds both validate s1 (legitimate cross-fold overlap), and
    // together cover the universe {s1, s2, s3}.
    let resampled = FoldSet {
        id: "resampled".to_string(),
        sample_ids: ["s1", "s2", "s3"]
            .iter()
            .map(|s| SampleId::new(*s).unwrap())
            .collect(),
        folds: vec![
            FoldAssignment {
                fold_id: FoldId::new("fold:0").unwrap(),
                train_sample_ids: vec![SampleId::new("s3").unwrap()],
                validation_sample_ids: ["s1", "s2"]
                    .iter()
                    .map(|s| SampleId::new(*s).unwrap())
                    .collect(),
                metadata: BTreeMap::new(),
            },
            FoldAssignment {
                fold_id: FoldId::new("fold:1").unwrap(),
                train_sample_ids: vec![SampleId::new("s2").unwrap()],
                validation_sample_ids: ["s1", "s3"]
                    .iter()
                    .map(|s| SampleId::new(*s).unwrap())
                    .collect(),
                metadata: BTreeMap::new(),
            },
        ],
        sample_groups: BTreeMap::new(),
        partition_mode: FoldPartitionMode::Resampled,
        train_exclusion: FoldTrainExclusion::Relations,
        target_missing_sample_ids: Vec::new(),
    };
    resampled
        .validate()
        .expect("resampled fold set is well-formed");
    let mut resampled_blocks = [
        val_block("fold:0", &["s1", "s2"]),
        val_block("fold:1", &["s1", "s3"]),
    ];
    resampled_blocks[0].values[0] = vec![0.25];
    resampled_blocks[1].values[0] = vec![0.75];
    let resampled_refs = resampled_blocks.iter().collect::<Vec<_>>();
    validate_oof_blocks_cover_fold_set(&edge, &resampled, &resampled_refs)
        .expect("Resampled multiply-validated sample must pass refit OOF coverage");
    let refit_scope = PhaseScope {
        phase: Phase::Refit,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: Some(11),
    };
    let resampled_spec = prediction_input_spec(&edge, &refit_scope, &resampled_refs, true)
        .expect("resampled refit spec should average repeated OOF rows");
    assert_eq!(
        resampled_spec.sample_ids,
        vec![
            SampleId::new("s1").unwrap(),
            SampleId::new("s2").unwrap(),
            SampleId::new("s3").unwrap()
        ]
    );
    assert_eq!(resampled_spec.values[0], vec![0.5]);
    assert!(prediction_input_spec(&edge, &refit_scope, &resampled_refs, false).is_err());

    // Partition fold set with the SAME cross-fold duplicate (s1 in both folds): still rejected.
    let partition = FoldSet {
        partition_mode: FoldPartitionMode::Partition,
        train_exclusion: FoldTrainExclusion::Relations,
        target_missing_sample_ids: Vec::new(),
        ..resampled.clone()
    };
    let err = validate_oof_blocks_cover_fold_set(&edge, &partition, &resampled_refs).unwrap_err();
    assert!(
        err.to_string().contains("duplicate OOF prediction")
            || err.to_string().contains("do not match validation samples"),
        "Partition cross-fold duplicate must still be rejected: {err}"
    );
}

// R-P1-7: a node only sees upstream handles for ports it DECLARES an edge to.
// An extra handle a producer emitted on an undeclared port (which a sibling
// consumer might use) must not leak into this node's input contract; the
// declared port still arrives.
#[test]
fn collect_input_handles_forwards_only_declared_source_ports() {
    let producer = NodeId::new("transform:snv").unwrap();
    let consumer = NodeId::new("model:pls").unwrap();
    let plan = build_execution_plan(
        "plan:declared.ports",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:declared.ports".to_string(),
            root_seed: Some(11),
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: None,
            generation: Default::default(),
            shape_plans: BTreeMap::new(),
            data_bindings: BTreeMap::new(),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &manifests(),
    )
    .unwrap();
    let node_plan = plan.node_plans.get(&consumer).unwrap().clone();
    let owner = node_plan.controller_id.clone();
    // The producer emitted TWO output handles: the declared `x` (edge to
    // `model:pls.x`) and an undeclared `extra` port no edge references.
    let output_handles = BTreeMap::from([(
        producer.clone(),
        BTreeMap::from([
            (
                "x".to_string(),
                HandleRef {
                    handle: 1,
                    kind: HandleKind::Data,
                    owner_controller: owner.clone(),
                },
            ),
            (
                "extra".to_string(),
                HandleRef {
                    handle: 2,
                    kind: HandleKind::Data,
                    owner_controller: owner.clone(),
                },
            ),
        ]),
    )]);
    let ctx = RunContext::new(RunId::new("run:declared.ports").unwrap(), Some(11));
    let scope = PhaseScope {
        phase: Phase::FitCv,
        variant_id: Some(VariantId::new("variant:base").unwrap()),
        variant: None,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        seed_root: Some(11),
    };
    let resources = PhaseScopeResources {
        data_provider: None,
        fold_set_override: None,
        node_filter: None,
        cached_data_node_ids: None,
        suppress_inner_cv: false,
        nested_stacking: None,
        replay_artifact_handles: None,
        replay_artifact_inputs: None,
        replay_bundle_id: None,
        data_envelopes: None,
        prediction_cache_store: None,
        prediction_cache_contracts: None,
        direct_sample_prediction_only: false,
        artifact_store: None,
    };
    let collected = collect_input_handles(
        &plan,
        &node_plan,
        &output_handles,
        &BTreeMap::new(),
        &resources,
        &ctx,
        &scope,
    )
    .unwrap();

    // The declared source port arrives; the undeclared one is filtered out.
    assert!(
        collected.handles.contains_key("transform:snv.x"),
        "declared source port handle missing: {:?}",
        collected.handles.keys().collect::<Vec<_>>()
    );
    assert!(
        !collected.handles.contains_key("transform:snv.extra"),
        "undeclared source port handle leaked: {:?}",
        collected.handles.keys().collect::<Vec<_>>()
    );
}

#[test]
fn collect_input_handles_masks_only_the_exact_oof_source_port_in_training() {
    let plan = build_execution_plan(
        "plan:oof.exact.port.training",
        oof_edge_graph_with_auxiliary_port(),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit, Phase::Predict])),
    )
    .unwrap();
    let base = NodeId::new("model:base").unwrap();
    let meta = NodeId::new("model:meta").unwrap();
    let node_plan = plan.node_plans.get(&meta).unwrap();
    let owner = ControllerId::new("controller:model").unwrap();
    let raw_prediction = HandleRef {
        handle: 10,
        kind: HandleKind::Prediction,
        owner_controller: owner.clone(),
    };
    let auxiliary = HandleRef {
        handle: 20,
        kind: HandleKind::Artifact,
        owner_controller: owner,
    };
    let output_handles = BTreeMap::from([(
        base.clone(),
        BTreeMap::from([
            ("pred".to_string(), raw_prediction.clone()),
            ("aux".to_string(), auxiliary.clone()),
        ]),
    )]);
    let mut ctx = RunContext::new(RunId::new("run:oof.exact.port.training").unwrap(), Some(11));
    for (fold_id, sample_id, value) in [("fold:0", "s1", 0.25), ("fold:1", "s2", 0.75)] {
        ctx.prediction_store
            .append(PredictionBlock {
                prediction_id: Some(format!("pred:model:base:{fold_id}")),
                producer_node: base.clone(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: Some(FoldId::new(fold_id).unwrap()),
                sample_ids: vec![SampleId::new(sample_id).unwrap()],
                values: vec![vec![value]],
                target_names: vec!["y".to_string()],
            })
            .unwrap();
    }

    for (phase, fold_id, expected_samples) in [
        (
            Phase::FitCv,
            Some(FoldId::new("fold:0").unwrap()),
            vec![SampleId::new("s1").unwrap()],
        ),
        (
            Phase::Refit,
            None,
            vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()],
        ),
    ] {
        let collected = collect_input_handles(
            &plan,
            node_plan,
            &output_handles,
            &BTreeMap::new(),
            &PhaseScopeResources::default(),
            &ctx,
            &PhaseScope {
                phase,
                variant_id: Some(VariantId::new("variant:base").unwrap()),
                variant: None,
                fold_id,
                seed_root: Some(11),
            },
        )
        .unwrap();

        assert_eq!(
            collected.handles.keys().cloned().collect::<BTreeSet<_>>(),
            BTreeSet::from(["model:base.aux".to_string(), "model:base.pred".to_string()]),
            "unexpected inputs in {phase:?}"
        );
        assert_eq!(collected.handles["model:base.aux"], auxiliary);
        assert_ne!(
            collected.handles["model:base.pred"], raw_prediction,
            "the raw OOF source handle leaked in {phase:?}"
        );
        assert_eq!(
            collected.prediction_inputs["model:base.pred"].sample_ids,
            expected_samples
        );
    }
}

#[test]
fn collect_input_handles_predict_uses_only_the_suffixed_off_fold_port() {
    let plan = build_execution_plan(
        "plan:oof.exact.port.predict",
        oof_edge_graph_with_auxiliary_port(),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit, Phase::Predict])),
    )
    .unwrap();
    let base = NodeId::new("model:base").unwrap();
    let meta = NodeId::new("model:meta").unwrap();
    let node_plan = plan.node_plans.get(&meta).unwrap();
    let owner = ControllerId::new("controller:model").unwrap();
    let raw_prediction = HandleRef {
        handle: 30,
        kind: HandleKind::Prediction,
        owner_controller: owner.clone(),
    };
    let auxiliary = HandleRef {
        handle: 40,
        kind: HandleKind::Artifact,
        owner_controller: owner,
    };
    let output_handles = BTreeMap::from([(
        base.clone(),
        BTreeMap::from([
            ("pred".to_string(), raw_prediction),
            ("aux".to_string(), auxiliary.clone()),
        ]),
    )]);
    let mut ctx = RunContext::new(RunId::new("run:oof.exact.port.predict").unwrap(), Some(11));
    let sample_ids = vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()];
    let values = vec![vec![0.4], vec![0.6]];
    ctx.prediction_store
        .append(PredictionBlock {
            prediction_id: Some("pred:model:base:final".to_string()),
            producer_node: base,
            producer_port: None,
            partition: PredictionPartition::Final,
            fold_id: None,
            sample_ids: sample_ids.clone(),
            values: values.clone(),
            target_names: vec!["y".to_string()],
        })
        .unwrap();

    let collected = collect_input_handles(
        &plan,
        node_plan,
        &output_handles,
        &BTreeMap::new(),
        &PhaseScopeResources::default(),
        &ctx,
        &PhaseScope {
            phase: Phase::Predict,
            variant_id: Some(VariantId::new("variant:base").unwrap()),
            variant: None,
            fold_id: None,
            seed_root: Some(11),
        },
    )
    .unwrap();

    assert_eq!(
        collected.handles.keys().cloned().collect::<BTreeSet<_>>(),
        BTreeSet::from([
            "model:base.aux".to_string(),
            "model:base.pred:predict".to_string()
        ])
    );
    assert_eq!(collected.handles["model:base.aux"], auxiliary);
    assert!(!collected.handles.contains_key("model:base.pred"));
    assert_eq!(
        collected
            .prediction_inputs
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["model:base.pred:predict".to_string()])
    );
    let spec = &collected.prediction_inputs["model:base.pred:predict"];
    assert_eq!(spec.producer_node, NodeId::new("model:base").unwrap());
    assert_eq!(spec.source_port, "pred");
    assert_eq!(spec.target_port, "pred");
    assert_eq!(spec.partition, PredictionPartition::Final);
    assert_eq!(spec.fold_id, None);
    assert!(spec.fold_ids.is_empty());
    assert_eq!(spec.sample_ids, sample_ids);
    assert_eq!(spec.values, values);
    assert_eq!(spec.prediction_width, 1);
    assert_eq!(spec.target_names, vec!["y".to_string()]);
}

fn ambiguous_prediction_source_port_error(
    phase: Phase,
    partition: PredictionPartition,
    fold_id: Option<FoldId>,
    sample_ids: Vec<SampleId>,
    producer_port: Option<&str>,
) -> DagMlError {
    let plan = build_execution_plan(
        format!(
            "plan:oof.ambiguous.port.{}",
            phase.as_str().to_ascii_lowercase()
        ),
        oof_edge_graph_with_ambiguous_prediction_port(),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit, Phase::Predict])),
    )
    .unwrap();
    let base = NodeId::new("model:base").unwrap();
    let meta = NodeId::new("model:meta").unwrap();
    let owner = ControllerId::new("controller:model").unwrap();
    let output_handles = BTreeMap::from([(
        base.clone(),
        BTreeMap::from([
            (
                "pred".to_string(),
                HandleRef {
                    handle: 50,
                    kind: HandleKind::Prediction,
                    owner_controller: owner.clone(),
                },
            ),
            (
                "aux".to_string(),
                HandleRef {
                    handle: 60,
                    kind: HandleKind::Prediction,
                    owner_controller: owner,
                },
            ),
        ]),
    )]);
    let mut ctx = RunContext::new(
        RunId::new(format!(
            "run:oof.ambiguous.port.{}",
            phase.as_str().to_ascii_lowercase()
        ))
        .unwrap(),
        Some(11),
    );
    // This is the only stored block. When it is tagged as sibling `aux`, the
    // port-aware lookup must not relabel it as edge source `pred`. When the
    // port is absent, the multi-output producer must still fail closed.
    ctx.prediction_store
        .append(PredictionBlock {
            prediction_id: Some("pred:model:base:aux-only".to_string()),
            producer_node: base,
            producer_port: producer_port.map(str::to_string),
            partition,
            fold_id: fold_id.clone(),
            values: vec![vec![0.5]; sample_ids.len()],
            sample_ids,
            target_names: vec!["y".to_string()],
        })
        .unwrap();

    collect_input_handles(
        &plan,
        plan.node_plans.get(&meta).unwrap(),
        &output_handles,
        &BTreeMap::new(),
        &PhaseScopeResources::default(),
        &ctx,
        &PhaseScope {
            phase,
            variant_id: Some(VariantId::new("variant:base").unwrap()),
            variant: None,
            fold_id,
            seed_root: Some(11),
        },
    )
    .err()
    .expect("ambiguous prediction-port provenance must fail closed")
}

#[test]
fn fit_cv_refuses_ambiguous_multi_prediction_source_port() {
    let error = ambiguous_prediction_source_port_error(
        Phase::FitCv,
        PredictionPartition::Validation,
        Some(FoldId::new("fold:0").unwrap()),
        vec![SampleId::new("s1").unwrap()],
        None,
    );

    assert!(matches!(&error, DagMlError::OofValidation(_)));
    let message = error.to_string();
    assert!(message.contains("without producer_port"));
    assert!(message.contains("2 Prediction output ports"));
    assert!(message.contains("[\"aux\", \"pred\"]"));
}

#[test]
fn predict_refuses_sibling_prediction_source_port() {
    let error = ambiguous_prediction_source_port_error(
        Phase::Predict,
        PredictionPartition::Final,
        None,
        vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()],
        Some("aux"),
    );

    assert!(matches!(&error, DagMlError::OofValidation(_)));
    let message = error.to_string();
    assert!(message.contains("none for source port `pred`"));
}

#[test]
fn predict_routes_both_explicit_prediction_ports_from_one_producer() {
    let plan = build_execution_plan(
        "plan:oof.dual.port.predict",
        oof_edge_graph_with_ambiguous_prediction_port(),
        oof_edge_campaign(),
        &oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit, Phase::Predict])),
    )
    .unwrap();
    let base = NodeId::new("model:base").unwrap();
    let meta = NodeId::new("model:meta").unwrap();
    let owner = ControllerId::new("controller:model").unwrap();
    let handles = BTreeMap::from([(
        base.clone(),
        BTreeMap::from([
            (
                "pred".to_string(),
                HandleRef {
                    handle: 50,
                    kind: HandleKind::Prediction,
                    owner_controller: owner.clone(),
                },
            ),
            (
                "aux".to_string(),
                HandleRef {
                    handle: 60,
                    kind: HandleKind::Prediction,
                    owner_controller: owner,
                },
            ),
        ]),
    )]);
    let mut ctx = RunContext::new(RunId::new("run:oof.dual.port.predict").unwrap(), Some(11));
    let ids = vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()];
    for (port_name, values) in [
        ("pred", vec![vec![0.0], vec![1.0]]),
        ("aux", vec![vec![0.8, 0.2], vec![0.1, 0.9]]),
    ] {
        ctx.prediction_store
            .append(PredictionBlock {
                prediction_id: Some(format!("pred:model:base:{port_name}:final")),
                producer_node: base.clone(),
                producer_port: Some(port_name.to_string()),
                partition: PredictionPartition::Final,
                fold_id: None,
                sample_ids: ids.clone(),
                target_names: if port_name == "aux" {
                    vec!["0".to_string(), "1".to_string()]
                } else {
                    vec!["y".to_string()]
                },
                values,
            })
            .unwrap();
    }
    let collected = collect_input_handles(
        &plan,
        plan.node_plans.get(&meta).unwrap(),
        &handles,
        &BTreeMap::new(),
        &PhaseScopeResources::default(),
        &ctx,
        &PhaseScope {
            phase: Phase::Predict,
            variant_id: Some(VariantId::new("variant:base").unwrap()),
            variant: None,
            fold_id: None,
            seed_root: Some(11),
        },
    )
    .unwrap();
    assert_eq!(
        collected.prediction_inputs["model:base.pred:predict"].prediction_width,
        1
    );
    assert_eq!(
        collected.prediction_inputs["model:base.aux:predict"].prediction_width,
        2
    );
    assert_eq!(
        collected.prediction_inputs["model:base.aux:predict"].values[0],
        vec![0.8, 0.2]
    );
}
