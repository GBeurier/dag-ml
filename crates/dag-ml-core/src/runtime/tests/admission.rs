//! FoldSet admission at the FIT_CV campaign entries: a supplied FoldSet is
//! checked against the attested relations and every declared leakage policy
//! before any data is materialized or any controller runs.

use super::*;

type Run = fn(
    &ExecutionPlan,
    &RuntimeControllerRegistry,
    &InMemoryDataProvider,
    &mut RunContext,
) -> Result<Vec<NodeResult>>;

const FIT_CV_ROUTES: &[(&str, Run)] = &[
    ("sequential FIT_CV", |p, c, d, x| {
        SequentialScheduler.execute_campaign_phase_with_data_provider(p, c, d, x, Phase::FitCv)
    }),
    ("parallel FIT_CV", |p, c, d, x| {
        ParallelScheduler::new(2)?.execute_campaign_phase_with_data_provider(
            p,
            c,
            d,
            x,
            Phase::FitCv,
        )
    }),
    ("sequential FIT_CV with artifact store", |p, c, d, x| {
        SequentialScheduler.execute_campaign_phase_with_data_provider_and_artifact_store(
            p,
            c,
            d,
            &mut InMemoryArtifactStore::new(),
            x,
            Phase::FitCv,
        )
    }),
    ("parallel FIT_CV with artifact store", |p, c, d, x| {
        ParallelScheduler::new(2)?.execute_campaign_phase_with_data_provider_and_artifact_store(
            p,
            c,
            d,
            &mut InMemoryArtifactStore::new(),
            x,
            Phase::FitCv,
        )
    }),
];

fn sid(value: &str) -> SampleId {
    SampleId::new(value).unwrap()
}

fn admission_registry() -> ControllerRegistry {
    let mut registry = ControllerRegistry::new();
    for (id, kind) in [
        ("controller:transform", NodeKind::Transform),
        ("controller:model", NodeKind::Model),
    ] {
        registry.register(controller_manifest(id, kind)).unwrap();
    }
    registry
}

fn admission_controllers() -> RuntimeControllerRegistry {
    let mut controllers = RuntimeControllerRegistry::new();
    for (id, handle) in [("controller:transform", 1), ("controller:model", 2)] {
        controllers
            .register(Box::new(MockController {
                id: ControllerId::new(id).unwrap(),
                handle,
                emit_prediction: false,
            }))
            .unwrap();
    }
    controllers
}

/// One resampled fold over three samples: `sample:2` trains, `sample:1`
/// validates and `sample:3` is scheduled but absent from the fold.
fn admission_fold_set(relations: &Relations) -> FoldSet {
    let mut folds = two_fold_set();
    folds.sample_ids = vec![sid("sample:1"), sid("sample:2"), sid("sample:3")];
    folds.folds.truncate(1);
    folds.folds[0].train_sample_ids = vec![sid("sample:2")];
    folds.folds[0].validation_sample_ids = vec![sid("sample:1")];
    folds.partition_mode = FoldPartitionMode::Resampled;
    folds.sample_groups = relations.sample_groups();
    folds
}

fn admission_plan(
    relations: &Relations,
    folds: FoldSet,
    campaign_policy: LeakageUnitPolicy,
    split_policy: LeakageUnitPolicy,
) -> (ExecutionPlan, ExternalDataPlanEnvelope) {
    let model = NodeId::new("model:pls").unwrap();
    let digest = relations.fingerprint().unwrap();
    let mut binding = data_binding(&model);
    binding.relation_fingerprint = Some(digest.clone());
    let mut envelope = replay_envelopes().remove("model:base.x").unwrap();
    envelope.relation_fingerprint = Some(digest);
    envelope.coordinator_relations = Some(relations.clone());
    let mut campaign = oof_edge_campaign();
    campaign.leakage_policy = campaign_policy;
    let split = campaign.split_invocation.as_mut().unwrap();
    split.leakage_policy = split_policy;
    split.fold_set = Some(folds.into());
    campaign.data_bindings = BTreeMap::from([(model, vec![binding])]);
    let plan = build_execution_plan(
        "plan:admission",
        simple_graph(),
        campaign,
        &admission_registry(),
    )
    .unwrap();
    (plan, envelope)
}

fn default_relations() -> Relations {
    Relations::from(SampleRelationSet {
        records: vec![
            sample_relation("obs:a", "sample:1", "target:a", "group:a", None, false),
            sample_relation("obs:b", "sample:2", "target:b", "group:b", None, false),
            sample_relation("obs:c", "sample:3", "target:c", "group:c", None, false),
        ],
    })
}

#[test]
fn fit_cv_routes_admit_the_fold_set_before_materialization() {
    let defaults = default_relations();
    let absent_origin = sid("sample:3");
    for (case, expected) in [
        ("clean", None),
        ("target", Some("leaks target")),
        ("campaign_target", Some("leaks target")),
        ("group", Some("in relations but")),
        ("missing", Some("has no relation record")),
        ("origin", Some("leaks origin sample `sample:3`")),
    ] {
        let mut relations = defaults.clone();
        let folds = admission_fold_set(&defaults);
        let mut campaign_policy = LeakageUnitPolicy::default();
        let mut split_policy = LeakageUnitPolicy::default();
        match case {
            "target" => {
                split_policy.split_unit = SplitUnit::Target;
                relations.records[1].target_id = defaults.records[0].target_id.clone();
            }
            // The campaign declares the stricter unit; the split does not.
            "campaign_target" => {
                campaign_policy.split_unit = SplitUnit::Target;
                relations.records[1].target_id = defaults.records[0].target_id.clone();
            }
            "group" => {
                split_policy.split_unit = SplitUnit::Group;
                relations.records[1].group_id = defaults.records[0].group_id.clone();
            }
            "missing" => {
                relations.records.remove(1);
            }
            "origin" => {
                relations.records[0].origin_sample_id = Some(absent_origin.clone());
                relations.records[1].origin_sample_id = Some(absent_origin.clone());
                relations.records[1].is_augmented = true;
            }
            "clean" => {}
            _ => unreachable!(),
        }
        let (plan, envelope) = admission_plan(&relations, folds, campaign_policy, split_policy);
        let controllers = admission_controllers();
        for (route, run) in FIT_CV_ROUTES {
            let provider = InMemoryDataProvider::with_envelope(
                ControllerId::new("controller:data").unwrap(),
                envelope.clone(),
            )
            .unwrap();
            let mut context = RunContext::new(RunId::new("run:admission").unwrap(), Some(11));
            let result = run(&plan, &controllers, &provider, &mut context);
            if let Some(expected) = expected {
                let error = result
                    .err()
                    .unwrap_or_else(|| panic!("{route}, {case}: leaking fold set was admitted"))
                    .to_string();
                assert!(error.contains(expected), "{route}, {case}: {error}");
                assert!(provider.handle_records().is_empty(), "{route}, {case}");
                assert!(
                    context.lineage.records().next().is_none(),
                    "{route}, {case}"
                );
            } else {
                assert!(!result
                    .unwrap_or_else(|error| panic!("{route}: {error}"))
                    .is_empty());
                assert!(!provider.handle_records().is_empty(), "{route}");
            }
        }
    }
}

#[test]
fn host_hpo_entry_admits_the_fold_set_before_any_proposal() {
    struct NeverAsked;
    impl HostHpoProposalSource for NeverAsked {
        fn ask(&mut self, _: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            panic!("a leaking fold set must be refused before the first proposal")
        }
        fn tell(&mut self, _: u32, _: f64) -> Result<()> {
            unreachable!()
        }
    }
    let mut relations = default_relations();
    relations.records[1].target_id = relations.records[0].target_id.clone();
    let target = LeakageUnitPolicy {
        split_unit: SplitUnit::Target,
        ..LeakageUnitPolicy::default()
    };
    let folds = admission_fold_set(&default_relations());
    let (plan, envelope) = admission_plan(&relations, folds, target, LeakageUnitPolicy::default());
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data").unwrap(),
        envelope,
    )
    .unwrap();
    let request = HostHpoSearchRequest {
        parameter_bindings: BTreeMap::new(),
        structural_catalogue: None,
        intervals: None,
        phase_trial_budgets: Vec::new(),
        progressive_pruning: false,
        fold_score_reduction: None,
        target_node: NodeId::new("model:pls").unwrap(),
        trial_budget: 1,
        metric: RegressionMetricKind::Rmse,
        direction: crate::selection::MetricObjective::Minimize,
        optimizer_descriptor: BTreeMap::from([("owner".into(), json!("test-host"))]),
    };
    let error = SequentialScheduler
        .execute_host_hpo_search(
            &plan,
            &admission_controllers(),
            &provider,
            &request,
            &mut NeverAsked,
        )
        .expect_err("host HPO must admit its fold set");
    assert!(error.to_string().contains("leaks target"), "{error}");
    assert!(provider.handle_records().is_empty());
}
