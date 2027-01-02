use super::*;
use crate::fold::KFoldSpec;
use crate::policy::{AggregationGroupingKey, AggregationMethod};
use crate::Relations;
use crate::SampleRelationSet;

fn base() -> ExecutionPlan {
    let ids = (1..=12)
        .map(|index| SampleId::new(format!("s{index}")).unwrap())
        .collect::<Vec<_>>();
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("units.outer", &ids)
    .unwrap();
    let mut plan = nested_stacking_test_plan(outer, true);
    plan.campaign.inner_cv = Some(crate::fold::NestedCvSpec::KFold(KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(13),
    }));
    build_execution_plan(
        "plan:unit.base",
        plan.graph_plan.graph.clone(),
        plan.campaign.clone(),
        &manifests(),
    )
    .unwrap()
}

fn descriptor(plan: &ExecutionPlan) -> serde_json::Value {
    let samples = &plan.fold_set.as_ref().unwrap().sample_ids;
    json!({"schema_version":1,"sample_ids":samples,
        "independent_unit_ids":samples.iter().map(|id| format!("unit_{}",id.as_str())).collect::<Vec<_>>(),
        "fit_influence_policy":"equal_sample_influence","task_type":"regression",
        "target_names":["y","z"],"target_values":vec![vec![Some(0.0),Some(0.0)];samples.len()]})
}

fn signed(base: &ExecutionPlan, descriptor: serde_json::Value) -> ExecutionPlan {
    let mut graph = base.graph_plan.graph.clone();
    graph
        .metadata
        .insert("experimental_unit".into(), descriptor);
    let mut campaign = base.campaign.clone();
    campaign.aggregation_policy = AggregationPolicy {
        aggregation_level: PredictionLevel::Group,
        selection_metric_level: PredictionLevel::Group,
        grouping_key: Some(AggregationGroupingKey::RelationMetadata {
            key: "independent_unit_id".into(),
        }),
        method: AggregationMethod::Mean,
        ..Default::default()
    };
    let mut registry = ControllerRegistry::new();
    for mut manifest in manifests().manifests().cloned() {
        if manifest.operator_kind == NodeKind::Model {
            manifest
                .capabilities
                .insert(ControllerCapability::SupportsSampleWeights);
        }
        registry.register(manifest).unwrap();
    }
    build_execution_plan("plan:independent.units", graph, campaign, &registry).unwrap()
}

#[test]
fn equal_unit_weights_follow_selected_scope_order_and_observed_target_counts() {
    let base = base();
    let mut desc = descriptor(&base);
    for index in 0..3 {
        desc["independent_unit_ids"][index] = json!("unit_a");
    }
    desc["target_values"][0] = json!([1.0, null]);
    desc["target_values"][1] = json!([1.0, 7.0]);
    desc["target_values"][2] = json!([1.0, 7.0]);
    desc["target_values"][3] = json!([2.0, 9.0]);
    // Use the real native task resolver; no Python recomputation or resampling.
    let mut plan = signed(&base, descriptor(&base));
    let mut presence = vec![true; 12];
    presence[1] = false;
    plan.graph_plan.graph.metadata.insert("prediction_availability".into(),json!({
        "schema_version":1,"sample_ids":desc["sample_ids"],"source_presence":{"nir":presence,"image":vec![true;12]},
        "target_names":["y","z"],"target_validity_masks":desc["target_values"].as_array().unwrap().iter()
            .map(|row|row.as_array().unwrap().iter().map(|value|!value.is_null()).collect::<Vec<_>>()).collect::<Vec<_>>() }));
    for node in &mut plan.graph_plan.graph.nodes {
        match node.id.as_str() {
            "model:base.a" => {
                node.metadata
                    .insert("prediction_availability_source".into(), json!("nir"));
            }
            "model:base.b" => {
                node.metadata
                    .insert("prediction_availability_source".into(), json!("image"));
            }
            "model:meta" => {
                node.metadata
                    .insert("prediction_availability_meta".into(), json!(true));
            }
            _ => unreachable!(),
        }
    }
    plan.graph_plan
        .graph
        .metadata
        .insert("experimental_unit".into(), desc);
    let ids = &base.fold_set.as_ref().unwrap().sample_ids;
    let requested = vec![
        ids[3].clone(),
        ids[2].clone(),
        ids[1].clone(),
        ids[0].clone(),
    ];
    let view = DataProviderViewSpec {
        sample_ids: Some(requested.clone()),
        partition: DataRequestPartition::FoldTrain,
        fold_id: Some(FoldId::new("scope.actual").unwrap()),
        source_ids: None,
        columns: None,
        include_augmented: false,
        include_excluded: false,
        branch_view: None,
        extra: BTreeMap::new(),
    };
    let node = &plan.node_plans[&NodeId::new("model:base.a").unwrap()];
    let task = fit_influence_task_for_node(
        &plan,
        node,
        &BTreeMap::from([("data:x".into(), view)]),
        &BTreeMap::new(),
        Phase::FitCv,
    )
    .unwrap();
    assert_eq!(
        task.fit_sample_ids,
        vec![ids[3].clone(), ids[2].clone(), ids[0].clone()]
    );
    assert_eq!(task.row_weights, vec![1.0, 0.5, 0.5]);
    assert_eq!(
        task.target_row_weights,
        Some(vec![vec![1.0, 1.0], vec![0.5, 1.0], vec![0.5, 0.0]])
    );
    assert_eq!(
        task.independent_unit_ids,
        vec![
            format!("unit_{}", ids[3].as_str()),
            "unit_a".to_owned(),
            "unit_a".to_owned()
        ]
    );
    let mut tampered = task.clone();
    tampered.row_weights[1] = 1.0;
    assert!(tampered.validate().is_err());
    let mut tampered = task.clone();
    tampered.target_row_weights.as_mut().unwrap()[1][1] = 0.5;
    assert!(tampered.validate().is_err());
    assert_eq!(
        fit_influence_task_for_node(
            &plan,
            node,
            &BTreeMap::new(),
            &BTreeMap::new(),
            Phase::Predict
        )
        .unwrap(),
        FitInfluenceTask::default()
    );
}

#[test]
fn fully_observed_regression_scopes_still_carry_native_target_weights() {
    let base = base();
    let ids = &base.fold_set.as_ref().unwrap().sample_ids;
    for partial_elsewhere in [false, true] {
        let mut plan = signed(&base, descriptor(&base));
        let mut desc = descriptor(&base);
        for index in 0..3 {
            desc["independent_unit_ids"][index] = json!("unit_a");
        }
        if partial_elsewhere {
            desc["target_values"][10] = json!([0.0, null]);
        }
        plan.graph_plan
            .graph
            .metadata
            .insert("experimental_unit".into(), desc);
        let requested = vec![
            ids[3].clone(),
            ids[2].clone(),
            ids[1].clone(),
            ids[0].clone(),
        ];
        for phase in [Phase::FitCv, Phase::Refit] {
            let view = DataProviderViewSpec {
                sample_ids: Some(requested.clone()),
                partition: if phase == Phase::FitCv {
                    DataRequestPartition::FoldTrain
                } else {
                    DataRequestPartition::FullTrain
                },
                fold_id: (phase == Phase::FitCv).then(|| FoldId::new("scope.actual").unwrap()),
                source_ids: None,
                columns: None,
                include_augmented: false,
                include_excluded: false,
                branch_view: None,
                extra: BTreeMap::new(),
            };
            let node = &plan.node_plans[&NodeId::new("model:base.a").unwrap()];
            let task = fit_influence_task_for_node(
                &plan,
                node,
                &BTreeMap::from([("data:x".into(), view)]),
                &BTreeMap::new(),
                phase,
            )
            .unwrap();
            assert_eq!(task.fit_sample_ids, requested);
            assert_eq!(task.row_weights, vec![1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
            assert_eq!(
                task.target_row_weights,
                Some(
                    task.row_weights
                        .iter()
                        .map(|weight| vec![*weight; 2])
                        .collect()
                )
            );
            task.validate().unwrap();
        }
    }
}

#[test]
fn meta_native_fit_excludes_all_masked_rows_without_shrinking_oof_inputs() {
    let base = base();
    let mut plan = signed(&base, descriptor(&base));
    let samples = base.fold_set.as_ref().unwrap().sample_ids.clone();
    let mut desc = descriptor(&base);
    desc["target_values"][0] = json!([null, null]);
    desc["target_values"][1] = json!([0.0, null]);
    plan.graph_plan
        .graph
        .metadata
        .insert("experimental_unit".into(), desc);
    let input = PredictionInputSpec {
        producer_node: NodeId::new("model:base.a").unwrap(),
        source_port: "oof".into(),
        target_port: "a".into(),
        partition: PredictionPartition::Validation,
        prediction_level: PredictionLevel::Sample,
        fold_id: None,
        fold_ids: Vec::new(),
        unit_ids: samples
            .iter()
            .cloned()
            .map(PredictionUnitId::Sample)
            .collect(),
        sample_ids: samples.clone(),
        values: vec![vec![1.0, 2.0]; samples.len()].into(),
        feature_validity_masks: Some(vec![vec![true, true]; samples.len()]),
        source_presence: Some(vec![true; samples.len()]),
        prediction_width: 2,
        target_names: vec!["y".into(), "z".into()],
    };
    let inputs = BTreeMap::from([("model:base.a.oof".into(), input)]);
    let node = &plan.node_plans[&NodeId::new("model:meta").unwrap()];
    for phase in [Phase::FitCv, Phase::Refit] {
        let task =
            fit_influence_task_for_node(&plan, node, &BTreeMap::new(), &inputs, phase).unwrap();
        assert_eq!(task.fit_sample_ids, samples[1..]);
        let target_weights = task.target_row_weights.as_ref().unwrap();
        assert_eq!(target_weights.len(), samples.len() - 1);
        assert_eq!(target_weights[0], vec![1.0, 0.0]);
        assert!(target_weights[1..].iter().all(|row| row == &[1.0, 1.0]));
        assert_eq!(inputs["model:base.a.oof"].sample_ids, samples);
        assert_eq!(inputs["model:base.a.oof"].values.len(), samples.len());
        task.validate().unwrap();
    }
}

#[test]
fn true_nested_inner_unit_leak_refuses_before_any_numerical_callback() {
    let base = base();
    let mut desc = descriptor(&base);
    let nested = nested_stacking_campaign_plan(&base).unwrap().unwrap();
    let outer = base.fold_set.as_ref().unwrap();
    let mut pair = None;
    for scope in &nested.outer_scopes {
        for fold in &scope.inner.inner_fold_set.folds {
            for train in &fold.train_sample_ids {
                for validation in &fold.validation_sample_ids {
                    if outer.folds.iter().all(|outer| {
                        outer.validation_sample_ids.contains(train)
                            == outer.validation_sample_ids.contains(validation)
                    }) {
                        pair = Some((train.clone(), validation.clone()));
                        break;
                    }
                }
                if pair.is_some() {
                    break;
                }
            }
            if pair.is_some() {
                break;
            }
        }
        if pair.is_some() {
            break;
        }
    }
    let (train, validation) =
        pair.expect("fixture includes a real inner-only split of one outer unit");
    for id in [train, validation] {
        let position = outer
            .sample_ids
            .iter()
            .position(|sample| sample == &id)
            .unwrap();
        desc["independent_unit_ids"][position] = json!("unit_repeat");
    }
    let mut plan = signed(&base, descriptor(&base));
    plan.graph_plan
        .graph
        .metadata
        .insert("experimental_unit".into(), desc);
    plan.graph_fingerprint = stable_json_fingerprint(&plan.graph_plan.graph).unwrap();
    struct Sentinel(ControllerId, Arc<AtomicUsize>);
    impl RuntimeController for Sentinel {
        fn controller_id(&self) -> &ControllerId {
            &self.0
        }
        fn invoke(&self, _: &NodeTask) -> Result<NodeResult> {
            self.1.fetch_add(1, Ordering::SeqCst);
            Err(DagMlError::RuntimeValidation("callback reached".into()))
        }
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(Sentinel(
            ControllerId::new("controller:model").unwrap(),
            calls.clone(),
        )))
        .unwrap();
    let mut context = RunContext::new(RunId::new("run:unit.leak").unwrap(), Some(7));
    let error = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut context, Phase::FitCv)
        .unwrap_err()
        .to_string();
    assert!(error.contains("leaks an independent unit"), "{error}");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(context.lineage.records().next().is_none());
}

#[test]
fn unit_truth_missing_class_and_weight_capability_are_preflight_contracts() {
    let base = base();
    let mut plan = signed(&base, descriptor(&base));
    let mut desc = descriptor(&base);
    desc["independent_unit_ids"][1] = desc["independent_unit_ids"][0].clone();
    desc["target_values"][1][0] = json!(2.0);
    plan.graph_plan
        .graph
        .metadata
        .insert("experimental_unit".into(), desc);
    assert!(plan
        .validate_experimental_units()
        .unwrap_err()
        .to_string()
        .contains("conflicting observed targets"));
    let mut desc = descriptor(&base);
    desc["independent_unit_ids"][0] = json!("unit\u{7}");
    plan.graph_plan
        .graph
        .metadata
        .insert("experimental_unit".into(), desc);
    assert!(plan.validate_experimental_units().is_err());
    let mut desc = descriptor(&base);
    desc["task_type"] = json!("classification");
    desc["target_names"] = json!(["y"]);
    desc["target_values"] = json!(vec![vec![Some(0.0)]; 12]);
    desc["target_values"][0][0] = json!(1.0);
    plan.graph_plan
        .graph
        .metadata
        .insert("experimental_unit".into(), desc);
    plan.campaign.aggregation_policy.method = AggregationMethod::Vote;
    assert!(plan
        .validate_experimental_units()
        .unwrap_err()
        .to_string()
        .contains("missing a declared class"));
    plan = signed(&base, descriptor(&base));
    plan.node_plans
        .get_mut(&NodeId::new("model:base.a").unwrap())
        .unwrap()
        .controller_capabilities
        .remove(&ControllerCapability::SupportsSampleWeights);
    assert!(plan
        .validate_experimental_units()
        .unwrap_err()
        .to_string()
        .contains("takes no sample weights"));
}

#[test]
fn independent_units_refuse_a_step_that_learns_without_weights() {
    let base = base();
    for fit_scope in [
        crate::controller::ControllerFitScope::FoldTrain,
        crate::controller::ControllerFitScope::FullTrain,
    ] {
        let mut plan = signed(&base, descriptor(&base));
        let id = NodeId::new("model:base.a").unwrap();
        plan.graph_plan
            .graph
            .nodes
            .iter_mut()
            .find(|node| node.id == id)
            .unwrap()
            .kind = NodeKind::Transform;
        plan.node_plans.get_mut(&id).unwrap().fit_scope = fit_scope;
        plan.validate_experimental_units().unwrap();
        let node = plan.node_plans.get_mut(&id).unwrap();
        node.controller_capabilities
            .remove(&ControllerCapability::SupportsSampleWeights);
        let error = plan.validate_experimental_units().unwrap_err().to_string();
        assert!(error.contains("`model:base.a` learns"), "{error}");
    }
}

#[test]
fn absent_statistical_contract_keeps_legacy_wire_and_oof_sample_grain() {
    let task = FitInfluenceTask::default();
    let wire = serde_json::to_value(task).unwrap();
    for field in [
        "fit_sample_ids",
        "independent_unit_ids",
        "target_names",
        "target_row_weights",
    ] {
        assert!(wire.get(field).is_none());
    }
    assert!(serde_json::to_value(AggregationPolicy::default())
        .unwrap()
        .get("grouping_key")
        .is_none());
    let plan = signed(&base(), descriptor(&base()));
    assert!(plan.node_plans.values().all(|node| {
        node.shape_plan.as_ref().is_none_or(|shape| {
            shape.aggregation_policy.aggregation_level == PredictionLevel::Sample
        })
    }));
}

#[test]
fn actual_test_cohort_unit_identity_is_attested_and_excluded_rows_are_not_test() {
    use crate::data::{PredictCohort, PredictCohortRole};
    use crate::ids::ObservationId;
    use crate::relation::SampleRelation;
    let base = base();
    let plan = signed(&base, descriptor(&base));
    let units = experimental_units(&plan).unwrap().unwrap();
    let mut relations = Relations::from(SampleRelationSet {
        records: base
            .fold_set
            .as_ref()
            .unwrap()
            .sample_ids
            .iter()
            .map(|sample| {
                let mut row = SampleRelation::new(
                    ObservationId::new(format!("obs_{}", sample.as_str())).unwrap(),
                    sample.clone(),
                );
                row.metadata.insert(
                    "independent_unit_id".into(),
                    json!(format!("unit_{}", sample.as_str())),
                );
                row
            })
            .collect(),
    });
    let mut excluded = SampleRelation::new(
        ObservationId::new("obs_excluded").unwrap(),
        SampleId::new("excluded").unwrap(),
    );
    excluded.excluded = true;
    excluded
        .metadata
        .insert("independent_unit_id".into(), json!("unit_s1"));
    relations.records.push(excluded);
    units.validate_relations(&relations).unwrap();
    let cohort = |unit: &str| {
        let mut row = SampleRelation::new(
            ObservationId::new("obs_test").unwrap(),
            SampleId::new("test_only").unwrap(),
        );
        row.metadata
            .insert("independent_unit_id".into(), json!(unit));
        PredictCohort::from_relations(
            PredictCohortRole::ExternalTest,
            Relations::from(SampleRelationSet { records: vec![row] }),
            vec!["y".into(), "z".into()],
            "a".repeat(64),
            Some("b".repeat(64)),
        )
        .unwrap()
    };
    assert!(units
        .validate_test_cohort(&cohort("unit_s1"))
        .unwrap_err()
        .to_string()
        .contains("leaks between Train and external Test"));
    let valid = cohort("unit_external");
    units.validate_test_cohort(&valid).unwrap();
    let mut tampered = valid;
    tampered.relations.records[0]
        .metadata
        .insert("independent_unit_id".into(), json!("unit_other"));
    assert!(
        units.validate_test_cohort(&tampered).is_err(),
        "actual cohort fingerprint must reject metadata mutation"
    );
}

/// Measure native fit-task construction for five fixed grouped training
/// scopes. The ignored workload can also be run in isolation under a peak
/// memory sampler. Its setup and assertions are outside the timed interval.
#[test]
#[ignore = "release-mode scheduling benchmark"]
fn grouped_fit_scope_scaling() {
    let groups = std::env::var("DAG_ML_BENCH_GROUPS")
        .map_or(Ok(2_000usize), |value| value.parse())
        .unwrap();
    assert!(groups >= 5);
    let sparse = std::env::var_os("DAG_ML_BENCH_SPARSE").is_some();
    let mut plan = base();
    let node_id = NodeId::new("model:base.a").unwrap();
    plan.node_plans
        .get_mut(&node_id)
        .unwrap()
        .controller_capabilities
        .insert(ControllerCapability::SupportsSampleWeights);

    let ids = (0..groups * 2)
        .map(|index| SampleId::new(format!("sample:{index:08}")).unwrap())
        .collect::<Vec<_>>();
    let units = (0..groups * 2)
        .map(|index| format!("unit:{}", index / 2))
        .collect::<Vec<_>>();
    let target_values = (0..groups * 2)
        .map(|index| [Some((index / 2) as f64), (index % 2 == 0).then_some(1.0)])
        .collect::<Vec<_>>();
    let presence = (0..groups * 2)
        .map(|index| !sparse || index % 4 != 3)
        .collect::<Vec<_>>();
    plan.graph_plan.graph.metadata.insert(
        "experimental_unit".into(),
        json!({
            "schema_version": 1, "sample_ids": ids, "independent_unit_ids": units,
            "fit_influence_policy": "equal_sample_influence", "task_type": "regression",
            "target_names": ["y", "z"], "target_values": target_values
        }),
    );
    // The availability contract uses the reverse row order. Any positional
    // alignment between the two contracts changes the expected fit rows.
    plan.graph_plan.graph.metadata.insert(
        "prediction_availability".into(),
        json!({
            "schema_version": 1, "sample_ids": ids.iter().rev().collect::<Vec<_>>(),
            "source_presence": {"nir": presence.iter().rev().collect::<Vec<_>>()},
            "target_names": ["y", "z"],
            "target_validity_masks": target_values
                .iter()
                .rev()
                .map(|row| row.map(|value| value.is_some()))
                .collect::<Vec<_>>()
        }),
    );
    plan.graph_plan
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id == node_id)
        .unwrap()
        .metadata
        .insert("prediction_availability_source".into(), json!("nir"));
    let scopes = (0..5)
        .map(|fold| {
            let train = (0..ids.len())
                .rev()
                .filter(|index| index / 2 % 5 != fold)
                .map(|index| ids[index].clone())
                .collect::<Vec<_>>();
            let view = DataProviderViewSpec {
                sample_ids: Some(train),
                partition: DataRequestPartition::FoldTrain,
                fold_id: Some(FoldId::new(format!("fold:{fold}")).unwrap()),
                source_ids: None,
                columns: None,
                include_augmented: false,
                include_excluded: false,
                branch_view: None,
                extra: BTreeMap::new(),
            };
            BTreeMap::from([("data:x".into(), view)])
        })
        .collect::<Vec<_>>();

    let node = &plan.node_plans[&node_id];
    let start = std::time::Instant::now();
    let tasks = scopes
        .iter()
        .map(|scope| {
            fit_influence_task_for_node(&plan, node, scope, &BTreeMap::new(), Phase::FitCv).unwrap()
        })
        .collect::<Vec<_>>();
    let elapsed = start.elapsed();

    for (fold, task) in tasks.iter().enumerate() {
        let expected = (0..ids.len())
            .rev()
            .filter(|index| index / 2 % 5 != fold && presence[*index])
            .collect::<Vec<_>>();
        assert_eq!(
            task.fit_sample_ids,
            expected
                .iter()
                .map(|index| ids[*index].clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            task.row_weights,
            expected
                .iter()
                .map(|index| if presence[*index ^ 1] { 0.5 } else { 1.0 })
                .collect::<Vec<_>>()
        );
        assert_eq!(
            task.target_row_weights.as_ref().unwrap(),
            &expected
                .iter()
                .zip(&task.row_weights)
                .map(|(index, weight)| vec![*weight, if *index % 2 == 0 { 1.0 } else { 0.0 }])
                .collect::<Vec<_>>()
        );
    }
    eprintln!(
        "grouped fit scope: {groups} groups, {} rows, sparse={sparse}, 5 folds, 1 worker, {elapsed:?}",
        ids.len()
    );
}
