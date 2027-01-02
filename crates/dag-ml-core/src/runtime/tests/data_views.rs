use super::*;

#[test]
fn data_bindings_require_runtime_provider_and_materialize_handles() {
    let model_id = NodeId::new("model:pls").unwrap();
    let plan = build_execution_plan(
        "plan:data",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:data".to_string(),
            root_seed: Some(11),
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: None,
            generation: Default::default(),
            shape_plans: BTreeMap::new(),
            data_bindings: BTreeMap::from([(model_id.clone(), vec![data_binding(&model_id)])]),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &manifests(),
    )
    .unwrap();
    let controllers = runtime_controllers();
    let mut ctx = RunContext::new(RunId::new("run:data").unwrap(), Some(11));

    assert!(SequentialScheduler
        .execute_phase(&plan, &controllers, &mut ctx, Phase::FitCv)
        .is_err());

    let envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
    ))
    .unwrap();
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data.provider").unwrap(),
        envelope,
    )
    .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:data.provider").unwrap(), Some(11));
    let results = SequentialScheduler
        .execute_phase_with_data_provider(&plan, &controllers, &provider, &mut ctx, Phase::FitCv)
        .unwrap();

    assert_eq!(results.len(), 2);
    assert_eq!(provider.handle_records().len(), 1);
    assert_eq!(provider.view_records().len(), 1);
    assert_eq!(provider.handle_records()[0].input_name, "x");
    assert_eq!(provider.handle_records()[0].relation_record_count, Some(4));
    assert_eq!(provider.view_records()[0].handle.kind, HandleKind::DataView);
    assert_eq!(
        provider.view_records()[0].parent_handle,
        provider.handle_records()[0].handle
    );
}

#[test]
fn campaign_data_bindings_create_fold_train_views() {
    let model_id = NodeId::new("model:pls").unwrap();
    let plan = build_execution_plan(
        "plan:data.folds",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:data.folds".to_string(),
            root_seed: Some(11),
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: Some(SplitInvocation {
                split_record: None,
                refit_scope: Default::default(),
                id: "split:outer".to_string(),
                controller_id: None,
                leakage_policy: Default::default(),
                params: BTreeMap::new(),
                fold_set: Some(attested_data_fold_set().into()),
            }),
            generation: Default::default(),
            shape_plans: BTreeMap::new(),
            data_bindings: BTreeMap::from([(
                model_id,
                vec![data_binding(&NodeId::new("model:pls").unwrap())],
            )]),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &manifests(),
    )
    .unwrap();
    let envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
    ))
    .unwrap();
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data.provider").unwrap(),
        envelope,
    )
    .unwrap();
    let controllers = runtime_controllers();
    let mut ctx = RunContext::new(RunId::new("run:data.folds").unwrap(), Some(11));

    let results = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();

    assert_eq!(results.len(), 4);
    assert_eq!(provider.handle_records().len(), 2);
    let views = provider.view_records();
    assert_eq!(views.len(), 4);
    assert!(views
        .iter()
        .all(|view| view.handle.kind == HandleKind::DataView));
    let train_views = views
        .iter()
        .filter(|view| view.view.partition == DataRequestPartition::FoldTrain)
        .collect::<Vec<_>>();
    let validation_views = views
        .iter()
        .filter(|view| view.view.partition == DataRequestPartition::FoldValidation)
        .collect::<Vec<_>>();
    assert_eq!(train_views.len(), 2);
    assert_eq!(validation_views.len(), 2);
    assert_eq!(
        train_views[0].view.sample_ids,
        Some(vec![SampleId::new("sample:2").unwrap()])
    );
    assert_eq!(
        validation_views[0].view.sample_ids,
        Some(vec![SampleId::new("sample:1").unwrap()])
    );
    assert_eq!(
        train_views[1].view.sample_ids,
        Some(vec![SampleId::new("sample:1").unwrap()])
    );
    assert_eq!(
        validation_views[1].view.sample_ids,
        Some(vec![SampleId::new("sample:2").unwrap()])
    );
}

#[test]
fn data_edges_propagate_fold_views_from_data_producing_nodes() {
    let augment_id = NodeId::new("augment:noise").unwrap();
    let model_id = NodeId::new("model:branch").unwrap();
    let before_feature_schema = "a".repeat(64);
    let after_feature_schema = "b".repeat(64);
    let shape_plan = DataModelShapePlan {
        node_id: augment_id.clone(),
        input_granularity: Granularity::Sample,
        target_granularity: Granularity::Sample,
        fit_rows: FitBoundary::FoldTrain,
        predict_rows: FitBoundary::FoldValidation,
        feature_namespace: Some("augmented.noise".to_string()),
        feature_schema_fingerprint: Some(before_feature_schema.clone()),
        target_space: "raw".to_string(),
        aggregation_policy: AggregationPolicy::default(),
        augmentation_policy: Default::default(),
        selection_policy: Default::default(),
    };
    let shape_plan_fingerprint = stable_json_fingerprint(&shape_plan).unwrap();
    let graph = GraphSpec {
        id: "g:data.edge.views".to_string(),
        interface: GraphInterface::default(),
        nodes: vec![
            node(
                augment_id.as_str(),
                NodeKind::Augmentation,
                vec![port("x", PortKind::Data)],
                vec![port("x_out", PortKind::Data)],
            ),
            node(
                model_id.as_str(),
                NodeKind::Model,
                vec![port("x", PortKind::Data)],
                vec![port("oof", PortKind::Prediction)],
            ),
        ],
        edges: vec![EdgeSpec {
            source: PortRef {
                node_id: augment_id.clone(),
                port_name: "x_out".to_string(),
            },
            target: PortRef {
                node_id: model_id.clone(),
                port_name: "x".to_string(),
            },
            contract: EdgeContract {
                requires_oof: false,
                requires_fold_alignment: false,
                ..EdgeContract::new(PortKind::Data, None)
            },
        }],
        search_space_fingerprint: None,
        metadata: BTreeMap::new(),
    };
    let mut manifest_registry = ControllerRegistry::new();
    manifest_registry
        .register(controller_manifest(
            "controller:augmentation",
            NodeKind::Augmentation,
        ))
        .unwrap();
    manifest_registry
        .register(controller_manifest(
            "controller:model.probe",
            NodeKind::Model,
        ))
        .unwrap();
    let plan = build_execution_plan(
        "plan:data.edge.views",
        graph,
        CampaignSpec {
            inner_cv: None,
            id: "campaign:data.edge.views".to_string(),
            root_seed: Some(11),
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: Some(SplitInvocation {
                split_record: None,
                refit_scope: Default::default(),
                id: "split:outer".to_string(),
                controller_id: None,
                leakage_policy: Default::default(),
                params: BTreeMap::new(),
                fold_set: Some(attested_data_fold_set().into()),
            }),
            generation: Default::default(),
            shape_plans: BTreeMap::from([(augment_id.clone(), shape_plan)]),
            data_bindings: BTreeMap::from([(augment_id.clone(), vec![data_binding(&augment_id)])]),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &manifest_registry,
    )
    .unwrap();
    let envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
    ))
    .unwrap();
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data.provider").unwrap(),
        envelope,
    )
    .unwrap();
    let observed_views = Arc::new(Mutex::new(Vec::new()));
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(ShapeDataController {
            id: ControllerId::new("controller:augmentation").unwrap(),
            handle: 3,
            before_feature_schema: before_feature_schema.clone(),
            after_feature_schema: after_feature_schema.clone(),
        }))
        .unwrap();
    controllers
        .register(Box::new(DataViewProbeController {
            id: ControllerId::new("controller:model.probe").unwrap(),
            observed_views: observed_views.clone(),
            prediction_sample_ids: None,
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:data.edge.views").unwrap(), Some(11));

    let results = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();

    assert_eq!(results.len(), 4);
    assert_eq!(provider.view_records().len(), 4);
    let observed_views = observed_views.lock().unwrap();
    assert_eq!(observed_views.len(), 2);
    for views in observed_views.iter() {
        let primary = views.get("data:x").expect("primary propagated data view");
        let validation = views
            .get("data:x:validation")
            .expect("validation propagated data view");
        for view in [primary, validation] {
            let provenance = view
                .output_provenance()
                .unwrap()
                .expect("output data provenance metadata");
            assert_eq!(
                provenance.producer_node,
                NodeId::new("augment:noise").unwrap()
            );
            assert_eq!(provenance.producer_port, "x_out");
            assert_eq!(
                provenance.shape_plan_fingerprint,
                Some(shape_plan_fingerprint.clone())
            );
            assert_eq!(
                provenance.feature_schema_fingerprint,
                Some(after_feature_schema.clone())
            );
            assert_eq!(provenance.shape_deltas.len(), 1);
        }
    }
    let samples_by_fold = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| block.producer_node == model_id)
        .map(|block| {
            (
                block.fold_id.as_ref().unwrap().to_string(),
                block.sample_ids.clone(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(
        samples_by_fold["fold:0"],
        vec![SampleId::new("sample:1").unwrap()]
    );
    assert_eq!(
        samples_by_fold["fold:1"],
        vec![SampleId::new("sample:2").unwrap()]
    );

    let mut bad_controllers = RuntimeControllerRegistry::new();
    bad_controllers
        .register(Box::new(ShapeDataController {
            id: ControllerId::new("controller:augmentation").unwrap(),
            handle: 5,
            before_feature_schema,
            after_feature_schema,
        }))
        .unwrap();
    bad_controllers
        .register(Box::new(DataViewProbeController {
            id: ControllerId::new("controller:model.probe").unwrap(),
            observed_views: Arc::new(Mutex::new(Vec::new())),
            prediction_sample_ids: Some(vec![SampleId::new("s-outside").unwrap()]),
        }))
        .unwrap();
    let mut bad_ctx = RunContext::new(
        RunId::new("run:data.edge.views.bad-prediction").unwrap(),
        Some(11),
    );
    let error = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &bad_controllers,
            &provider,
            &mut bad_ctx,
            Phase::FitCv,
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("outside its validation view"),
        "unexpected propagated-view validation error: {error}"
    );
}

#[test]
fn data_edge_keeps_attested_external_test_separate_from_fit_and_validation() {
    struct RecordingModel {
        controller: MockController,
        tasks: Arc<Mutex<Vec<NodeTask>>>,
    }

    impl RuntimeController for RecordingModel {
        fn controller_id(&self) -> &ControllerId {
            self.controller.controller_id()
        }

        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            self.tasks.lock().unwrap().push(task.clone());
            self.controller.invoke(task)
        }
    }

    let transform_id = NodeId::new("transform:snv").unwrap();
    let mut binding = data_binding(&transform_id);
    binding.view_policy.include_refit_test_view = true;
    let mut campaign = oof_edge_campaign();
    let folds = attested_data_fold_set();
    campaign.split_invocation.as_mut().unwrap().fold_set = Some(folds.clone().into());
    campaign.data_bindings = BTreeMap::from([(transform_id.clone(), vec![binding])]);

    let mut graph = simple_graph();
    graph.nodes[0].ports.inputs = vec![port("x", PortKind::Data)];
    let mut manifests = ControllerRegistry::new();
    for (id, kind) in [
        ("controller:transform", NodeKind::Transform),
        ("controller:model", NodeKind::Model),
    ] {
        let mut manifest = controller_manifest(id, kind);
        manifest.supported_phases.insert(Phase::Refit);
        manifests.register(manifest).unwrap();
    }
    let plan =
        build_execution_plan("plan:data.edge.external.test", graph, campaign, &manifests).unwrap();

    let mut envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
    ))
    .unwrap();
    // The CV envelope includes an augmented observation. The separate signed
    // test cohort contains only its own physical identities, in canonical order.
    let test_ids = ["external:a", "external:z"].map(|id| SampleId::new(id).unwrap());
    envelope.schema_version = crate::data::EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V2;
    envelope.predict_cohort = Some(
        PredictCohort::from_relations(
            PredictCohortRole::ExternalTest,
            Relations::from(SampleRelationSet {
                records: test_ids
                    .iter()
                    .rev()
                    .map(|id| {
                        SampleRelation::new(
                            ObservationId::new(format!("obs:{id}")).unwrap(),
                            id.clone(),
                        )
                    })
                    .collect(),
            }),
            vec!["y".to_string()],
            "c".repeat(64),
            Some("d".repeat(64)),
        )
        .unwrap(),
    );
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data.provider").unwrap(),
        envelope,
    )
    .unwrap();

    let transform_controller = ControllerId::new("controller:transform").unwrap();
    let tasks = Arc::new(Mutex::new(Vec::new()));
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: transform_controller.clone(),
            handle: 41,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(RecordingModel {
            controller: MockController {
                id: ControllerId::new("controller:model").unwrap(),
                handle: 42,
                emit_prediction: false,
            },
            tasks: tasks.clone(),
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:data.edge.external.test").unwrap(), Some(11));

    for phase in [Phase::FitCv, Phase::Refit] {
        let results = SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut ctx,
                phase,
            )
            .unwrap();
        assert_eq!(results.len(), if phase == Phase::FitCv { 4 } else { 2 });
    }

    let tasks = tasks.lock().unwrap();
    assert_eq!(tasks.len(), 3);
    for task in tasks.iter() {
        let input = &task.input_handles["data:x"];
        assert_eq!(input.owner_controller, transform_controller);
        assert_eq!(input.handle, 41);
        let fit = &task.data_views["data:x"];
        if task.phase == Phase::FitCv {
            let assignment = folds
                .folds
                .iter()
                .find(|fold| Some(&fold.fold_id) == task.fold_id.as_ref())
                .unwrap();
            let validation = &task.data_views["data:x:validation"];
            assert_eq!(fit.partition, DataRequestPartition::FoldTrain);
            assert_eq!(
                fit.sample_ids.as_deref(),
                Some(assignment.train_sample_ids.as_slice())
            );
            assert_eq!(validation.partition, DataRequestPartition::FoldValidation);
            assert_eq!(validation.fold_id, task.fold_id);
            assert_eq!(
                validation.sample_ids.as_deref(),
                Some(assignment.validation_sample_ids.as_slice())
            );
            assert!(!validation.include_augmented);
        } else {
            assert_eq!(task.phase, Phase::Refit);
            assert_eq!(fit.partition, DataRequestPartition::FullTrain);
            assert_eq!(fit.sample_ids.as_deref(), Some(folds.sample_ids.as_slice()));
            assert!(!task.data_views.contains_key("data:x:validation"));
        }

        let test = task
            .data_views
            .get("data:x:test")
            .expect("external-test view propagated from the transform data port");
        assert_eq!(test.partition, DataRequestPartition::Predict);
        assert_eq!(test.sample_ids.as_deref(), Some(test_ids.as_slice()));
        assert!(test.fold_id.is_none());
        assert!(!test.include_augmented);
        let provenance = test.output_provenance().unwrap().unwrap();
        assert_eq!(provenance.producer_node, transform_id);
        assert_eq!(provenance.producer_port, "x");
        assert_eq!(provenance.producer_phase, task.phase);
        assert_eq!(provenance.fold_id, task.fold_id);
    }
}

#[test]
fn data_provider_view_validates_typed_output_provenance() {
    let producer = NodeId::new("augment:noise").unwrap();
    let before_feature_schema = "a".repeat(64);
    let after_feature_schema = "b".repeat(64);
    let provenance = DataOutputProvenance {
        schema_version: DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION,
        producer_node: producer.clone(),
        producer_port: "x_out".to_string(),
        producer_phase: Phase::FitCv,
        variant_id: Some(VariantId::new("variant:base").unwrap()),
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        shape_plan_fingerprint: Some("c".repeat(64)),
        aggregation_policy_fingerprint: Some("d".repeat(64)),
        feature_namespace: Some("augmented.noise".to_string()),
        feature_schema_fingerprint: Some(after_feature_schema.clone()),
        representation_plan: None,
        representation_replay_manifest: None,
        representation_compatibility: None,
        relation_delta_fingerprint: None,
        shape_deltas: vec![ShapeDelta {
            node_id: producer.clone(),
            kind: ShapeDeltaKind::Feature,
            before_fingerprint: before_feature_schema,
            after_fingerprint: after_feature_schema,
            metadata: BTreeMap::new(),
        }],
    };
    let mut view = DataProviderViewSpec {
        sample_ids: Some(vec![SampleId::new("s1").unwrap()]),
        partition: DataRequestPartition::FoldTrain,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        source_ids: None,
        columns: None,
        include_augmented: true,
        include_excluded: false,
        branch_view: None,
        extra: BTreeMap::from([(
            DATA_OUTPUT_PROVENANCE_KEY.to_string(),
            serde_json::to_value(&provenance).unwrap(),
        )]),
    };

    assert_eq!(view.output_provenance().unwrap(), Some(provenance.clone()));
    view.validate().unwrap();

    let mut empty_port = provenance.clone();
    empty_port.producer_port.clear();
    view.extra.insert(
        DATA_OUTPUT_PROVENANCE_KEY.to_string(),
        serde_json::to_value(empty_port).unwrap(),
    );
    let error = view.validate().unwrap_err().to_string();
    assert!(
        error.contains("empty producer_port"),
        "unexpected empty-port provenance error: {error}"
    );

    let mut wrong_delta_node = provenance.clone();
    wrong_delta_node.shape_deltas[0].node_id = NodeId::new("augment:other").unwrap();
    view.extra.insert(
        DATA_OUTPUT_PROVENANCE_KEY.to_string(),
        serde_json::to_value(wrong_delta_node).unwrap(),
    );
    let error = view.validate().unwrap_err().to_string();
    assert!(
        error.contains("contains shape delta"),
        "unexpected wrong-delta-node provenance error: {error}"
    );

    let mut wrong_feature_fingerprint = provenance.clone();
    wrong_feature_fingerprint.feature_schema_fingerprint = Some("e".repeat(64));
    view.extra.insert(
        DATA_OUTPUT_PROVENANCE_KEY.to_string(),
        serde_json::to_value(wrong_feature_fingerprint).unwrap(),
    );
    let error = view.validate().unwrap_err().to_string();
    assert!(
        error.contains("last feature delta"),
        "unexpected feature-fingerprint provenance error: {error}"
    );

    let mut unsupported_schema = provenance;
    unsupported_schema.schema_version = DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION + 1;
    view.extra.insert(
        DATA_OUTPUT_PROVENANCE_KEY.to_string(),
        serde_json::to_value(unsupported_schema).unwrap(),
    );
    let error = view.validate().unwrap_err().to_string();
    assert!(
        error.contains("unsupported schema_version"),
        "unexpected provenance schema-version error: {error}"
    );
}

#[test]
fn data_provider_view_spec_propagates_branch_view_validation() {
    use crate::data::{BranchViewMode, BranchViewPlan, DataViewSelector};

    let view = DataProviderViewSpec {
        sample_ids: None,
        partition: DataRequestPartition::FullTrain,
        fold_id: None,
        source_ids: None,
        columns: None,
        include_augmented: true,
        include_excluded: false,
        branch_view: Some(BranchViewPlan {
            view_id: "branch_view:nir_only".to_string(),
            branch_id: "branch:nir".to_string(),
            mode: BranchViewMode::BySource,
            selector: DataViewSelector {
                source_ids: vec!["nir".to_string()],
                ..Default::default()
            },
            allow_overlap: false,
            metadata: BTreeMap::new(),
        }),
        extra: BTreeMap::new(),
    };
    view.validate().unwrap();

    let invalid = DataProviderViewSpec {
        branch_view: Some(BranchViewPlan {
            view_id: "branch_view:bad".to_string(),
            branch_id: "branch:bad".to_string(),
            mode: BranchViewMode::BySource,
            selector: DataViewSelector::default(),
            allow_overlap: false,
            metadata: BTreeMap::new(),
        }),
        ..view
    };
    let error = invalid.validate().unwrap_err().to_string();
    assert!(
        error.contains("selector must constrain source_ids, metadata, tags or filter"),
        "unexpected: {error}"
    );
}

#[test]
fn scheduler_extracts_branch_view_from_node_metadata() {
    use crate::data::{BranchViewMode, BranchViewPlan, DataViewSelector};
    use crate::graph::NodeSpec;

    let plan_with_branch = BranchViewPlan {
        view_id: "branch_view:nir_only".to_string(),
        branch_id: "branch:nir".to_string(),
        mode: BranchViewMode::BySource,
        selector: DataViewSelector {
            source_ids: vec!["nir".to_string()],
            ..Default::default()
        },
        allow_overlap: false,
        metadata: BTreeMap::new(),
    };

    let node_id = NodeId::new("model:branched").unwrap();
    let mut node_spec_metadata = BTreeMap::new();
    node_spec_metadata.insert(
        "dsl_branch_view_plan".to_string(),
        serde_json::to_value(&plan_with_branch).unwrap(),
    );
    let node_spec = NodeSpec {
        id: node_id.clone(),
        kind: crate::graph::NodeKind::Model,
        operator: None,
        params: BTreeMap::new(),
        ports: Default::default(),
        metadata: node_spec_metadata,
        seed_label: None,
    };

    let other_node = NodeSpec {
        id: NodeId::new("model:plain").unwrap(),
        kind: crate::graph::NodeKind::Model,
        operator: None,
        params: BTreeMap::new(),
        ports: Default::default(),
        metadata: BTreeMap::new(),
        seed_label: None,
    };

    let graph = crate::graph::GraphSpec {
        id: "g".to_string(),
        interface: Default::default(),
        nodes: vec![node_spec, other_node],
        edges: Vec::new(),
        metadata: BTreeMap::new(),
        search_space_fingerprint: None,
    };
    let plan = ExecutionPlan {
        id: "plan:test".to_string(),
        graph_plan: crate::plan::GraphPlan {
            graph,
            topological_order: vec![node_id.clone(), NodeId::new("model:plain").unwrap()],
            parallel_levels: Vec::new(),
        },
        campaign: crate::plan::CampaignSpec {
            inner_cv: None,
            id: "campaign:test".to_string(),
            root_seed: None,
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: None,
            generation: Default::default(),
            shape_plans: BTreeMap::new(),
            data_bindings: BTreeMap::new(),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        }
        .into(),
        node_plans: BTreeMap::new(),
        controller_manifests: BTreeMap::new(),
        variants: Vec::new(),
        fold_set: None,
        graph_fingerprint: String::new(),
        campaign_fingerprint: String::new(),
        controller_fingerprint: String::new(),
    };

    let resolved = super::super::branch_view_from_node_metadata(&plan, &node_id).unwrap();
    assert_eq!(resolved.as_ref(), Some(&plan_with_branch));

    let plain_resolved =
        super::super::branch_view_from_node_metadata(&plan, &NodeId::new("model:plain").unwrap())
            .unwrap();
    assert_eq!(plain_resolved, None);

    let missing_resolved =
        super::super::branch_view_from_node_metadata(&plan, &NodeId::new("model:unknown").unwrap())
            .unwrap();
    assert_eq!(missing_resolved, None);
}

#[test]
fn campaign_data_bindings_require_unsafe_flags_for_full_train_cv_views() {
    let model_id = NodeId::new("model:pls").unwrap();
    let mut unsafe_binding = data_binding(&model_id);
    unsafe_binding.view_policy.fit_partition = DataRequestPartition::FullTrain;
    unsafe_binding.view_policy.unsafe_flags =
        BTreeSet::from([DataViewPolicy::ALLOW_FIT_CV_FULL_TRAIN_VIEW.to_string()]);

    let mut unsafe_campaign = oof_edge_campaign();
    unsafe_campaign.split_invocation.as_mut().unwrap().fold_set =
        Some(attested_data_fold_set().into());
    unsafe_campaign.data_bindings =
        BTreeMap::from([(model_id.clone(), vec![unsafe_binding.clone()])]);
    let plan = build_execution_plan(
        "plan:data.full-train.unsafe",
        simple_graph(),
        unsafe_campaign,
        &manifests(),
    )
    .unwrap();

    let mut missing_flag = unsafe_binding;
    missing_flag.view_policy.unsafe_flags.clear();
    let mut invalid_campaign = oof_edge_campaign();
    invalid_campaign.data_bindings = BTreeMap::from([(model_id.clone(), vec![missing_flag])]);
    assert!(build_execution_plan(
        "plan:data.full-train.missing-flag",
        simple_graph(),
        invalid_campaign,
        &manifests(),
    )
    .is_err());

    let envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
    ))
    .unwrap();
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data.provider").unwrap(),
        envelope,
    )
    .unwrap();
    let controllers = runtime_controllers();
    let mut ctx = RunContext::new(RunId::new("run:data.full-train.unsafe").unwrap(), Some(11));

    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();

    let full_train_ids = plan.fold_set.as_ref().unwrap().sample_ids.clone();
    let views = provider.view_records();
    let full_train_views = views
        .iter()
        .filter(|view| view.view.partition == DataRequestPartition::FullTrain)
        .collect::<Vec<_>>();
    let validation_views = views
        .iter()
        .filter(|view| view.view.partition == DataRequestPartition::FoldValidation)
        .collect::<Vec<_>>();
    assert_eq!(full_train_views.len(), 2);
    assert_eq!(validation_views.len(), 2);
    assert!(full_train_views.iter().all(|view| {
        view.view.sample_ids == Some(full_train_ids.clone())
            && view.view.fold_id.is_none()
            && view.view.extra["unsafe_flags"]
                .as_array()
                .unwrap()
                .iter()
                .any(|flag| flag.as_str() == Some(DataViewPolicy::ALLOW_FIT_CV_FULL_TRAIN_VIEW))
    }));
    assert!(validation_views
        .iter()
        .all(|view| !view.view.include_augmented));
}

#[test]
fn all_observations_fit_scope_is_explicit_and_visible_in_cv_and_refit_views() {
    let model_id = NodeId::new("model:pls").unwrap();
    let mut binding = data_binding(&model_id);
    binding.view_policy.fit_partition = DataRequestPartition::AllObservations;
    let mut invalid_campaign = oof_edge_campaign();
    invalid_campaign.data_bindings = BTreeMap::from([(model_id.clone(), vec![binding.clone()])]);
    let error = build_execution_plan(
        "plan:data.all-observations.missing-flag",
        simple_graph(),
        invalid_campaign,
        &manifests(),
    )
    .unwrap_err();
    assert!(error
        .to_string()
        .contains("allow_fit_cv_all_observations_view"));

    binding.view_policy.unsafe_flags =
        BTreeSet::from([DataViewPolicy::ALLOW_FIT_CV_ALL_OBSERVATIONS_VIEW.to_string()]);
    let mut campaign = oof_edge_campaign();
    campaign.split_invocation.as_mut().unwrap().fold_set = Some(attested_data_fold_set().into());
    campaign.data_bindings = BTreeMap::from([(model_id, vec![binding.clone()])]);
    let plan = build_execution_plan(
        "plan:data.all-observations.opt-in",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    let envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
    ))
    .unwrap();
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data.provider").unwrap(),
        envelope,
    )
    .unwrap();
    let mut ctx = RunContext::new(
        RunId::new("run:data.all-observations.opt-in").unwrap(),
        Some(11),
    );
    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &runtime_controllers(),
            &provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();
    let views = provider.view_records();
    let all_views = views
        .iter()
        .filter(|record| record.view.partition == DataRequestPartition::AllObservations)
        .collect::<Vec<_>>();
    assert_eq!(all_views.len(), 2);
    assert!(all_views.iter().all(|record| {
        record.view.sample_ids.is_none()
            && record.view.fold_id.is_none()
            && record.view.include_augmented
            && record.view.extra["unsafe_flags"]
                .as_array()
                .unwrap()
                .iter()
                .any(|flag| {
                    flag.as_str() == Some(DataViewPolicy::ALLOW_FIT_CV_ALL_OBSERVATIONS_VIEW)
                })
    }));
    let refit_scope = PhaseScope {
        phase: Phase::Refit,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: Some(11),
    };
    let refit_view = data_view_for_scope(
        &binding,
        plan.fold_set.as_deref(),
        &refit_scope,
        None,
        &BTreeSet::new(),
    )
    .unwrap();
    assert_eq!(refit_view.partition, DataRequestPartition::AllObservations);
    assert!(refit_view.sample_ids.is_none());
}

#[test]
fn campaign_refit_data_bindings_create_full_train_views() {
    let plan = fixture_plan("plan:refit.views");
    let provider = replay_data_provider();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(ReplayMockController {
            id: ControllerId::new("controller:transform.mock").unwrap(),
            handle: 11,
            require_artifact: false,
            emit_prediction: false,
            emit_refit_artifact: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(ReplayMockController {
            id: ControllerId::new("controller:model.mock").unwrap(),
            handle: 22,
            require_artifact: false,
            emit_prediction: true,
            emit_refit_artifact: false,
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:refit.views").unwrap(), Some(11));
    ctx.variant_id = Some(plan.variants[0].variant_id.clone());

    let results = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        )
        .unwrap();

    assert!(!results.is_empty());
    let views = provider.view_records();
    assert_eq!(views.len(), 1);
    let full_train_ids = plan.fold_set.as_ref().unwrap().sample_ids.clone();
    assert!(views.iter().all(|view| {
        view.view.partition == DataRequestPartition::FullTrain
            && view.view.sample_ids == Some(full_train_ids.clone())
            && view.fold_id.is_none()
    }));
}

// The parallel scheduler retains the same scope-keyed data-output views as the
// sequential one; initial full-refit terminal data outputs are collected from
// this cache, so a parallel REFIT must not drop it.
#[test]
fn parallel_refit_retains_sequential_data_output_cache() {
    // The fixture binds data only to the model; also bind the transform so its
    // data output derives an attested view.
    let transform_id = NodeId::new("transform:snv").unwrap();
    let mut campaign: CampaignSpec = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/campaign_oof_generation.json"
    ))
    .unwrap();
    campaign
        .data_bindings
        .insert(transform_id.clone(), vec![data_binding(&transform_id)]);
    let mut registry = ControllerRegistry::new();
    for manifest in serde_json::from_str::<Vec<ControllerManifest>>(include_str!(
        "../../../tests/fixtures/package/controller_manifests.json"
    ))
    .unwrap()
    {
        registry.register(manifest).unwrap();
    }
    let plan = build_execution_plan(
        "plan:refit.parallel.cache",
        serde_json::from_str(include_str!(
            "../../../tests/fixtures/package/minimal_graph.json"
        ))
        .unwrap(),
        campaign,
        &registry,
    )
    .unwrap();
    // The mock emits its handle as `out`; publish it on the declared port.
    struct DeclaredPortController(ReplayMockController);
    impl RuntimeController for DeclaredPortController {
        fn controller_id(&self) -> &ControllerId {
            self.0.controller_id()
        }

        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            let mut result = self.0.invoke(task)?;
            let handle = result.outputs.remove("out").expect("mock data output");
            result.outputs.insert("x_out".to_string(), handle);
            Ok(result)
        }
    }
    let mock = |id: &str, handle, emit_prediction| ReplayMockController {
        id: ControllerId::new(id).unwrap(),
        handle,
        require_artifact: false,
        emit_prediction,
        emit_refit_artifact: false,
    };
    let controllers = || {
        let mut controllers = RuntimeControllerRegistry::new();
        controllers
            .register(Box::new(DeclaredPortController(mock(
                "controller:transform.mock",
                11,
                false,
            ))))
            .unwrap();
        controllers
            .register(Box::new(mock("controller:model.mock", 22, true)))
            .unwrap();
        controllers
    };
    let cached = |ctx: &RunContext| {
        ctx.data_output_cache
            .iter()
            .map(|(key, cached)| {
                (
                    key.clone(),
                    cached.handles.clone(),
                    cached.views.clone(),
                    cached.lineage_id.clone(),
                )
            })
            .collect::<Vec<_>>()
    };
    let run = |parallel: bool| {
        let mut ctx = RunContext::new(RunId::new("run:refit.parallel.cache").unwrap(), Some(11));
        ctx.variant_id = Some(plan.variants[0].variant_id.clone());
        let provider = replay_data_provider();
        let controllers = controllers();
        let results = if parallel {
            ParallelScheduler::new(2)
                .unwrap()
                .execute_campaign_phase_with_data_provider(
                    &plan,
                    &controllers,
                    &provider,
                    &mut ctx,
                    Phase::Refit,
                )
        } else {
            SequentialScheduler.execute_campaign_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut ctx,
                Phase::Refit,
            )
        }
        .unwrap();
        assert!(!results.is_empty());
        cached(&ctx)
    };
    let sequential = run(false);
    assert!(!sequential.is_empty(), "REFIT data views must be cached");
    assert_eq!(run(true), sequential);
}

// R-P1-8: a binding that REQUIRES coordinator relations must resolve them. With
// no envelope and no provider the relations are unresolvable, which must be a
// hard error (not a silent empty exclusion set); a provider that supplies the
// relations resolves them unchanged.
#[test]
fn coordinator_relations_required_but_unresolved_is_refused() {
    let model_id = NodeId::new("model:pls").unwrap();
    let mut campaign = oof_edge_campaign();
    campaign.data_bindings = BTreeMap::from([(model_id.clone(), vec![data_binding(&model_id)])]);
    let plan = build_execution_plan(
        "plan:relations.required",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    let node_plan = plan.node_plans.get(&model_id).unwrap().clone();
    assert!(node_plan.data_bindings.iter().any(|b| b.require_relations));

    // Malformed: relations are required but neither envelope nor provider supplies them.
    let empty_resources = PhaseScopeResources {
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
    let error = coordinator_relations_for_node(&node_plan, &empty_resources)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("requires coordinator relations but none were resolved"),
        "unexpected unresolved-relations error: {error}"
    );

    // Valid: a provider carrying the binding's relations resolves them.
    let envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
        "../../../tests/fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
    ))
    .unwrap();
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data.provider").unwrap(),
        envelope,
    )
    .unwrap();
    let provider_resources = PhaseScopeResources {
        data_provider: Some(&provider),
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
    let relations = coordinator_relations_for_node(&node_plan, &provider_resources).unwrap();
    assert!(
        relations.is_some(),
        "expected the provider to supply relations"
    );
}

// R-P1-8: a data view handle is delivered to the controller as a data input, so
// a provider that returns a non-data/data-view handle (e.g. a model handle)
// across the ABI must be refused.
#[test]
fn make_data_view_handle_refuses_non_data_handle_kind() {
    struct WrongKindViewProvider {
        owner: ControllerId,
    }
    impl RuntimeDataProvider for WrongKindViewProvider {
        fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
            Ok(HandleRef {
                handle: 1,
                kind: HandleKind::Data,
                owner_controller: self.owner.clone(),
            })
        }
        fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
            // A misbehaving provider hands back a MODEL handle as if it were a view.
            Ok(HandleRef {
                handle: 2,
                kind: HandleKind::Model,
                owner_controller: self.owner.clone(),
            })
        }
    }

    let owner = ControllerId::new("controller:data.provider").unwrap();
    let provider = WrongKindViewProvider {
        owner: owner.clone(),
    };
    let model_id = NodeId::new("model:pls").unwrap();
    let mut campaign = oof_edge_campaign();
    campaign.data_bindings = BTreeMap::from([(model_id.clone(), vec![data_binding(&model_id)])]);
    let plan = build_execution_plan(
        "plan:view.handle.kind",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    let node_plan = plan.node_plans.get(&model_id).unwrap().clone();
    let binding = node_plan.data_bindings[0].clone();
    let ctx = RunContext::new(RunId::new("run:view.handle.kind").unwrap(), Some(11));
    let scope = PhaseScope {
        phase: Phase::FitCv,
        variant_id: Some(VariantId::new("variant:base").unwrap()),
        variant: None,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        seed_root: Some(11),
    };
    let data_handle = HandleRef {
        handle: 1,
        kind: HandleKind::Data,
        owner_controller: owner.clone(),
    };
    let view = DataProviderViewSpec {
        sample_ids: Some(vec![SampleId::new("s1").unwrap()]),
        partition: DataRequestPartition::FoldTrain,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        source_ids: None,
        columns: None,
        include_augmented: false,
        include_excluded: false,
        branch_view: None,
        extra: BTreeMap::new(),
    };
    let error = make_data_view_handle(
        &provider,
        &ctx,
        &node_plan,
        &scope,
        &binding,
        DataViewHandleInput {
            data_handle: &data_handle,
            view: &view,
            predict_cohort: None,
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("non-data/data-view handle kind"),
        "unexpected handle-kind error: {error}"
    );
}

// ADR-26: a top-level PREDICT uses only its separately attested cohort.  It
// must not touch the CV relation authority, even when the binding requires it
// for FIT_CV/REFIT.  The exact cohort also reaches both provider boundaries.
#[test]
fn predict_uses_attested_cohort_without_resolving_cv_relations() {
    struct PredictCohortProbe {
        owner: ControllerId,
        cohort: PredictCohort,
        materialize_calls: std::sync::atomic::AtomicUsize,
        make_view_calls: std::sync::atomic::AtomicUsize,
        relation_calls: std::sync::atomic::AtomicUsize,
    }

    impl RuntimeDataProvider for PredictCohortProbe {
        fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
            self.materialize_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            assert_eq!(request.phase, Phase::Predict);
            assert_eq!(request.predict_cohort.as_ref(), Some(&self.cohort));
            Ok(HandleRef {
                handle: 81,
                kind: HandleKind::Data,
                owner_controller: self.owner.clone(),
            })
        }

        fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
            self.make_view_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            assert_eq!(request.phase, Phase::Predict);
            assert!(request.view_key.starts_with("view:v1:"));
            assert!(request.view_seed.is_some());
            assert_eq!(request.predict_cohort.as_ref(), Some(&self.cohort));
            assert_eq!(request.view.partition, DataRequestPartition::Predict);
            assert_eq!(request.view.fold_id, None);
            assert_eq!(
                request.view.sample_ids,
                Some(self.cohort.physical_sample_ids.clone())
            );
            Ok(HandleRef {
                handle: 82,
                kind: HandleKind::DataView,
                owner_controller: self.owner.clone(),
            })
        }

        fn make_view_attested(&self, request: &DataViewRequest) -> Result<AttestedDataView> {
            let handle = self.make_view(request)?;
            Ok(AttestedDataView {
                receipt: Some(DataViewReceipt {
                    handle: handle.clone(),
                    view_key: request.view_key.clone(),
                    sample_ids: request
                        .view
                        .sample_ids
                        .clone()
                        .expect("explicit PREDICT IDs"),
                    schema_fingerprint: "a".repeat(64),
                    content_fingerprint: "b".repeat(64),
                }),
                handle,
            })
        }

        fn coordinator_relations(
            &self,
            _binding: &crate::data::DataBinding,
        ) -> Result<Option<Relations>> {
            self.relation_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(DagMlError::RuntimeValidation(
                "PREDICT must not resolve CV coordinator relations".to_string(),
            ))
        }

        fn predict_cohort(
            &self,
            _binding: &crate::data::DataBinding,
            phase: Phase,
        ) -> Result<Option<PredictCohort>> {
            assert_eq!(phase, Phase::Predict);
            Ok(Some(self.cohort.clone()))
        }
    }

    let held_out = SampleId::new("heldout:1").unwrap();
    let relations = Relations::from(SampleRelationSet {
        records: vec![crate::relation::SampleRelation::new(
            ObservationId::new("obs:heldout.1").unwrap(),
            held_out.clone(),
        )],
    });
    let relation_fingerprint = relations.fingerprint().unwrap();
    let mut cohort = PredictCohort::from(dag_ml_data_core::PredictCohortFields {
        role: PredictCohortRole::ExternalTest,
        physical_sample_ids: vec![held_out.clone()],
        origin_sample_ids: vec![held_out.clone()],
        target_names: vec!["y".to_string()],
        relation_fingerprint,
        relations,
        data_content_fingerprint: "a".repeat(64),
        target_content_fingerprint: Some("b".repeat(64)),
        cohort_fingerprint: String::new(),
    });
    cohort.cohort_fingerprint = cohort.fingerprint().unwrap();

    let model_id = NodeId::new("model:pls").unwrap();
    let mut campaign = oof_edge_campaign();
    campaign.data_bindings = BTreeMap::from([(model_id.clone(), vec![data_binding(&model_id)])]);
    let plan = build_execution_plan(
        "plan:predict.cohort.only",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    crate::data::validate_cohort_against_folds(&cohort, plan.fold_set.as_ref().unwrap()).unwrap();
    let node_plan = plan.node_plans.get(&model_id).unwrap();
    let provider = PredictCohortProbe {
        owner: ControllerId::new("controller:data.predict-cohort").unwrap(),
        cohort: cohort.clone(),
        materialize_calls: std::sync::atomic::AtomicUsize::new(0),
        make_view_calls: std::sync::atomic::AtomicUsize::new(0),
        relation_calls: std::sync::atomic::AtomicUsize::new(0),
    };
    let resources = PhaseScopeResources {
        data_provider: Some(&provider),
        ..Default::default()
    };
    let ctx = RunContext::new(RunId::new("run:predict.cohort.only").unwrap(), Some(11));
    let collected = collect_input_handles(
        &plan,
        node_plan,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &resources,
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
        provider
            .materialize_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(
        provider
            .make_view_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(
        provider
            .relation_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        0
    );
    let receipt = &collected.data_view_receipts["data:x"];
    assert_eq!(receipt.handle, collected.handles["data:x"]);
    assert_eq!(receipt.sample_ids, vec![held_out.clone()]);
    assert!(receipt.view_key.starts_with("view:v1:"));
    assert_eq!(receipt.content_fingerprint, "b".repeat(64));
    assert_eq!(
        collected.data_views["data:x"].sample_ids,
        Some(vec![held_out])
    );
}

#[test]
fn refit_issues_an_attested_external_test_companion_view() {
    struct RefitTestProvider {
        owner: ControllerId,
        train_relations: Relations,
        omit_relations: bool,
        generated: bool,
        cohort: Option<PredictCohort>,
        refit_ids: Option<Vec<SampleId>>,
        refit_id_calls: std::sync::atomic::AtomicUsize,
        materializations: std::sync::RwLock<Vec<DataMaterializationRequest>>,
        views: std::sync::RwLock<Vec<DataViewRequest>>,
    }

    impl RuntimeDataProvider for RefitTestProvider {
        fn generated_views_enabled(&self) -> bool {
            self.generated
        }

        fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
            self.materializations.write().unwrap().push(request.clone());
            Ok(HandleRef {
                handle: if request.predict_cohort.is_some() {
                    91
                } else {
                    90
                },
                kind: HandleKind::Data,
                owner_controller: self.owner.clone(),
            })
        }

        fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
            Ok(HandleRef {
                handle: if request.view.partition == DataRequestPartition::Predict {
                    93
                } else {
                    92
                },
                kind: HandleKind::DataView,
                owner_controller: self.owner.clone(),
            })
        }

        fn make_view_attested(&self, request: &DataViewRequest) -> Result<AttestedDataView> {
            self.views.write().unwrap().push(request.clone());
            let handle = self.make_view(request)?;
            Ok(AttestedDataView {
                receipt: self.generated.then(|| DataViewReceipt {
                    handle: handle.clone(),
                    view_key: request.view_key.clone(),
                    sample_ids: request.view.sample_ids.clone().expect("selected IDs"),
                    schema_fingerprint: "a".repeat(64),
                    content_fingerprint: "b".repeat(64),
                }),
                handle,
            })
        }

        fn coordinator_relations(&self, _binding: &DataBinding) -> Result<Option<Relations>> {
            Ok((!self.omit_relations).then(|| self.train_relations.clone()))
        }

        fn cv_test_cohort(&self, _binding: &DataBinding) -> Result<Option<PredictCohort>> {
            Ok(self.cohort.clone())
        }

        fn refit_sample_ids(&self, _binding: &DataBinding) -> Result<Option<Vec<SampleId>>> {
            let calls = self
                .refit_id_calls
                .load(std::sync::atomic::Ordering::SeqCst)
                + 1;
            self.refit_id_calls
                .store(calls, std::sync::atomic::Ordering::SeqCst);
            if calls > 1 {
                return Ok(self
                    .cohort
                    .as_ref()
                    .map(|cohort| cohort.physical_sample_ids.clone()));
            }
            Ok(self.refit_ids.clone())
        }
    }

    let model_id = NodeId::new("model:pls").unwrap();
    let mut campaign = oof_edge_campaign();
    campaign.data_bindings = BTreeMap::from([(model_id.clone(), vec![data_binding(&model_id)])]);
    let plan = build_execution_plan(
        "plan:refit.external.test.view",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    let training_ids = plan.fold_set.as_ref().unwrap().sample_ids.clone();
    let train_relations = Relations::from(SampleRelationSet {
        records: training_ids
            .iter()
            .enumerate()
            .map(|(index, id)| {
                SampleRelation::new(
                    ObservationId::new(format!("obs:train:{index}")).unwrap(),
                    id.clone(),
                )
            })
            .collect(),
    });
    let test_id = SampleId::new("external:test").unwrap();
    let test_relations = Relations::from(SampleRelationSet {
        records: vec![SampleRelation::new(
            ObservationId::new("obs:external.test").unwrap(),
            test_id.clone(),
        )],
    });
    let mut cohort = PredictCohort::from(dag_ml_data_core::PredictCohortFields {
        role: PredictCohortRole::ExternalTest,
        physical_sample_ids: vec![test_id.clone()],
        origin_sample_ids: vec![test_id.clone()],
        target_names: vec!["y".to_string()],
        relation_fingerprint: test_relations.fingerprint().unwrap(),
        relations: test_relations,
        data_content_fingerprint: "c".repeat(64),
        target_content_fingerprint: Some("d".repeat(64)),
        cohort_fingerprint: String::new(),
    });
    cohort.cohort_fingerprint = cohort.fingerprint().unwrap();
    crate::data::validate_cohort_against_folds(&cohort, plan.fold_set.as_ref().unwrap()).unwrap();
    let provider = RefitTestProvider {
        owner: ControllerId::new("controller:refit.test.provider").unwrap(),
        train_relations,
        omit_relations: false,
        generated: true,
        cohort: Some(cohort.clone()),
        refit_ids: None,
        refit_id_calls: std::sync::atomic::AtomicUsize::new(0),
        materializations: std::sync::RwLock::new(Vec::new()),
        views: std::sync::RwLock::new(Vec::new()),
    };
    let ctx = RunContext::new(
        RunId::new("run:refit.external.test.view").unwrap(),
        Some(11),
    );
    let scope = PhaseScope {
        phase: Phase::Refit,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: Some(11),
    };
    let collected = collect_input_handles(
        &plan,
        plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &PhaseScopeResources {
            data_provider: Some(&provider),
            ..Default::default()
        },
        &ctx,
        &scope,
    )
    .unwrap();

    assert_eq!(
        collected.data_views["data:x"].partition,
        DataRequestPartition::FullTrain
    );
    assert_eq!(
        collected.data_views["data:x"].sample_ids,
        Some(training_ids.clone())
    );
    assert_eq!(
        collected.data_views["data:x:test"].partition,
        DataRequestPartition::Predict
    );
    assert_eq!(
        collected.data_views["data:x:test"].sample_ids,
        Some(vec![test_id.clone()])
    );
    assert_eq!(
        collected.data_view_receipts["data:x:test"].sample_ids,
        vec![test_id.clone()]
    );
    assert_eq!(
        collected.data_view_receipts["data:x:test"].handle,
        collected.handles["data:x:test"]
    );
    assert_eq!(provider.materializations.read().unwrap().len(), 2);
    assert!(provider.materializations.read().unwrap()[0]
        .predict_cohort
        .is_none());
    assert_eq!(
        provider.materializations.read().unwrap()[1].predict_cohort,
        Some(cohort.clone())
    );
    assert_eq!(
        provider.views.read().unwrap()[1].predict_cohort,
        Some(cohort.clone())
    );

    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    task.node_plan = plan.node_plans.get(&model_id).unwrap().clone();
    task.phase = Phase::Refit;
    task.fold_id = None;
    task.input_handles = collected.handles.clone();
    task.data_views = collected.data_views.clone();
    task.data_view_receipts = collected.data_view_receipts.clone();
    task.validate_dynamic_view_training_gate().unwrap();

    let make_candidate = |candidate: PredictCohort, relations: Relations| RefitTestProvider {
        owner: provider.owner.clone(),
        train_relations: relations,
        omit_relations: false,
        generated: true,
        cohort: Some(candidate),
        refit_ids: None,
        refit_id_calls: std::sync::atomic::AtomicUsize::new(0),
        materializations: std::sync::RwLock::new(Vec::new()),
        views: std::sync::RwLock::new(Vec::new()),
    };
    let make_cohort = |sample: SampleId, origin: Option<SampleId>| {
        let mut relation =
            SampleRelation::new(ObservationId::new("obs:overlap.candidate").unwrap(), sample);
        relation.origin_sample_id = origin;
        PredictCohort::from_relations(
            PredictCohortRole::ExternalTest,
            Relations::from(SampleRelationSet {
                records: vec![relation],
            }),
            vec!["y".to_string()],
            "c".repeat(64),
            Some("d".repeat(64)),
        )
        .unwrap()
    };
    let physical_overlap = make_candidate(
        make_cohort(training_ids[0].clone(), None),
        provider.train_relations.clone(),
    );
    let cv_scope = PhaseScope {
        phase: Phase::FitCv,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        ..scope.clone()
    };
    let error = collect_input_handles(
        &plan,
        plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &PhaseScopeResources {
            data_provider: Some(&physical_overlap),
            ..Default::default()
        },
        &ctx,
        &cv_scope,
    )
    .err()
    .expect("invalid external test must fail")
    .to_string();
    assert!(
        error.contains("overlaps CV fold sample or origin"),
        "{error}"
    );
    assert!(physical_overlap.materializations.read().unwrap().is_empty());

    let origin_overlap = make_candidate(
        make_cohort(test_id.clone(), Some(training_ids[0].clone())),
        provider.train_relations.clone(),
    );
    let error = collect_input_handles(
        &plan,
        plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &PhaseScopeResources {
            data_provider: Some(&origin_overlap),
            ..Default::default()
        },
        &ctx,
        &scope,
    )
    .err()
    .expect("invalid external test must fail")
    .to_string();
    assert!(
        error.contains("overlaps CV fold sample or origin"),
        "{error}"
    );
    assert!(origin_overlap.materializations.read().unwrap().is_empty());

    let mut aliased_relations = provider.train_relations.clone();
    aliased_relations.records[0].origin_sample_id = Some(test_id.clone());
    let relation_overlap = make_candidate(cohort.clone(), aliased_relations);
    let error = collect_input_handles(
        &plan,
        plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &PhaseScopeResources {
            data_provider: Some(&relation_overlap),
            ..Default::default()
        },
        &ctx,
        &scope,
    )
    .err()
    .expect("invalid external test must fail")
    .to_string();
    assert!(
        error.contains("overlaps CV relation identity closure"),
        "{error}"
    );
    assert!(relation_overlap.materializations.read().unwrap().is_empty());

    let mut override_fold_set = two_fold_set();
    let replaced_id = SampleId::new("s2").unwrap();
    for id in &mut override_fold_set.sample_ids {
        if *id == replaced_id {
            *id = test_id.clone();
        }
    }
    for fold in &mut override_fold_set.folds {
        for id in fold
            .train_sample_ids
            .iter_mut()
            .chain(fold.validation_sample_ids.iter_mut())
        {
            if *id == replaced_id {
                *id = test_id.clone();
            }
        }
    }
    override_fold_set.validate().unwrap();
    // The override relations cover its samples, so the external-test overlap
    // itself is what refuses the view.
    let mut override_relations = provider.train_relations.clone();
    override_relations.records[1].sample_id = test_id.clone();
    let override_provider = make_candidate(cohort.clone(), override_relations);
    let error = collect_input_handles(
        &plan,
        plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &PhaseScopeResources {
            data_provider: Some(&override_provider),
            fold_set_override: Some(&override_fold_set),
            ..Default::default()
        },
        &ctx,
        &scope,
    )
    .err()
    .expect("invalid external test must fail")
    .to_string();
    assert!(
        error.contains("overlaps CV fold sample or origin"),
        "{error}"
    );
    assert!(override_provider
        .materializations
        .read()
        .unwrap()
        .is_empty());

    let mut no_fold_plan = plan.clone();
    no_fold_plan.fold_set = None;
    let no_fold_provider = make_candidate(cohort.clone(), provider.train_relations.clone());
    let error = collect_input_handles(
        &no_fold_plan,
        no_fold_plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &PhaseScopeResources {
            data_provider: Some(&no_fold_provider),
            ..Default::default()
        },
        &ctx,
        &scope,
    )
    .err()
    .expect("invalid external test must fail")
    .to_string();
    assert!(error.contains("without attested training IDs"), "{error}");
    assert!(no_fold_provider.materializations.read().unwrap().is_empty());

    let mut no_fold_attested = make_candidate(cohort.clone(), provider.train_relations.clone());
    no_fold_attested.refit_ids = Some(training_ids.clone());
    let no_fold = collect_input_handles(
        &no_fold_plan,
        no_fold_plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &PhaseScopeResources {
            data_provider: Some(&no_fold_attested),
            ..Default::default()
        },
        &ctx,
        &scope,
    )
    .unwrap();
    assert_eq!(
        no_fold_attested
            .refit_id_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(
        no_fold.data_views["data:x"].sample_ids,
        Some(training_ids.clone())
    );

    // A static REFIT-only host does not request or validate a generated test
    // companion, even when its envelope has an external-test cohort.
    let mut no_fold_static = make_candidate(cohort.clone(), provider.train_relations.clone());
    no_fold_static.generated = false;
    let static_refit = collect_input_handles(
        &no_fold_plan,
        no_fold_plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &PhaseScopeResources {
            data_provider: Some(&no_fold_static),
            ..Default::default()
        },
        &ctx,
        &scope,
    )
    .unwrap();
    assert_eq!(
        no_fold_static
            .refit_id_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert!(!static_refit.data_views.contains_key("data:x:test"));

    let mut no_relations_provider =
        make_candidate(cohort.clone(), provider.train_relations.clone());
    no_relations_provider.omit_relations = true;
    let mut optional_relation_node_plan = plan.node_plans.get(&model_id).unwrap().clone();
    optional_relation_node_plan.data_bindings[0].require_relations = false;
    optional_relation_node_plan.data_bindings[0].relation_fingerprint = None;
    let error = collect_input_handles(
        &plan,
        &optional_relation_node_plan,
        &BTreeMap::new(),
        &BTreeMap::new(),
        &PhaseScopeResources {
            data_provider: Some(&no_relations_provider),
            ..Default::default()
        },
        &ctx,
        &scope,
    )
    .err()
    .expect("invalid external test must fail")
    .to_string();
    assert!(
        error.contains("without CV coordinator relations"),
        "{error}"
    );
    assert!(no_relations_provider
        .materializations
        .read()
        .unwrap()
        .is_empty());

    let without_test = RefitTestProvider {
        owner: provider.owner.clone(),
        train_relations: provider.train_relations.clone(),
        omit_relations: false,
        generated: true,
        cohort: None,
        refit_ids: None,
        refit_id_calls: std::sync::atomic::AtomicUsize::new(0),
        materializations: std::sync::RwLock::new(Vec::new()),
        views: std::sync::RwLock::new(Vec::new()),
    };
    let collected_without_test = collect_input_handles(
        &plan,
        plan.node_plans.get(&model_id).unwrap(),
        &BTreeMap::new(),
        &BTreeMap::new(),
        &PhaseScopeResources {
            data_provider: Some(&without_test),
            ..Default::default()
        },
        &ctx,
        &scope,
    )
    .unwrap();
    assert!(!collected_without_test
        .data_views
        .contains_key("data:x:test"));
    assert_eq!(without_test.materializations.read().unwrap().len(), 1);

    // Raw hosts opt in to the same external-test isolation without claiming
    // generated buffers or manufacturing dynamic-view receipts.
    let mut raw_campaign = oof_edge_campaign();
    let mut raw_binding = data_binding(&model_id);
    assert!(!raw_binding.view_policy.include_refit_test_view);
    raw_binding.view_policy.include_refit_test_view = true;
    raw_campaign.data_bindings = BTreeMap::from([(model_id.clone(), vec![raw_binding])]);
    let raw_plan = build_execution_plan(
        "plan:refit.raw.external.test.view",
        simple_graph(),
        raw_campaign,
        &manifests(),
    )
    .unwrap();
    let make_raw_candidate = |candidate: PredictCohort, relations: Relations| {
        let mut candidate = make_candidate(candidate, relations);
        candidate.generated = false;
        candidate
    };
    let collect_raw = |candidate_plan: &ExecutionPlan,
                       candidate: &RefitTestProvider,
                       override_folds: Option<&FoldSet>| {
        collect_input_handles(
            candidate_plan,
            candidate_plan.node_plans.get(&model_id).unwrap(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &PhaseScopeResources {
                data_provider: Some(candidate),
                fold_set_override: override_folds,
                ..Default::default()
            },
            &ctx,
            &scope,
        )
    };
    let raw_provider = make_raw_candidate(cohort.clone(), provider.train_relations.clone());
    let raw = collect_raw(&raw_plan, &raw_provider, None).unwrap();
    assert_eq!(raw.data_views.len(), 2);
    assert_eq!(
        raw.data_views["data:x"].partition,
        DataRequestPartition::FullTrain
    );
    assert_eq!(
        raw.data_views["data:x"].sample_ids,
        Some(training_ids.clone())
    );
    let raw_test_view = &raw.data_views["data:x:test"];
    assert_eq!(raw_test_view.partition, DataRequestPartition::Predict);
    assert_eq!(raw_test_view.sample_ids, Some(vec![test_id.clone()]));
    assert!(raw_test_view.fold_id.is_none());
    assert!(!raw_test_view.include_augmented);
    assert!(!raw_test_view
        .extra
        .contains_key("include_augmented_refit_predictions"));
    assert!(raw.data_view_receipts.is_empty());
    assert_eq!(raw_provider.materializations.read().unwrap().len(), 2);
    assert!(raw_provider.materializations.read().unwrap()[0]
        .predict_cohort
        .is_none());
    assert_eq!(
        raw_provider.materializations.read().unwrap()[1].predict_cohort,
        Some(cohort.clone())
    );
    assert!(raw_provider.views.read().unwrap()[0]
        .predict_cohort
        .is_none());
    assert_eq!(
        raw_provider.views.read().unwrap()[1].predict_cohort,
        Some(cohort.clone())
    );
    let mut raw_task = task.clone();
    raw_task.node_plan = raw_plan.node_plans.get(&model_id).unwrap().clone();
    raw_task.input_handles = raw.handles;
    raw_task.data_views = raw.data_views;
    raw_task.data_view_receipts = raw.data_view_receipts;
    raw_task.validate_dynamic_view_training_gate().unwrap();

    let mut raw_no_fold_plan = raw_plan.clone();
    raw_no_fold_plan.fold_set = None;
    let mut raw_no_fold_provider =
        make_raw_candidate(cohort.clone(), provider.train_relations.clone());
    raw_no_fold_provider.refit_ids = Some(training_ids.clone());
    let raw_no_fold = collect_raw(&raw_no_fold_plan, &raw_no_fold_provider, None).unwrap();
    assert_eq!(
        raw_no_fold_provider
            .refit_id_calls
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    assert_eq!(
        raw_no_fold.data_views["data:x"].sample_ids,
        Some(training_ids.clone())
    );
    assert_eq!(
        raw_no_fold.data_views["data:x:test"].sample_ids,
        Some(vec![test_id.clone()])
    );
    assert!(raw_no_fold.data_view_receipts.is_empty());
    assert!(raw_no_fold_provider.materializations.read().unwrap()[0]
        .predict_cohort
        .is_none());
    assert_eq!(
        raw_no_fold_provider.materializations.read().unwrap()[1].predict_cohort,
        Some(cohort.clone())
    );

    let inference_cohort = PredictCohort::from_relations(
        PredictCohortRole::Inference,
        cohort.relations.clone(),
        vec!["y".to_string()],
        "c".repeat(64),
        None,
    )
    .unwrap();
    let mut raw_aliased_relations = provider.train_relations.clone();
    raw_aliased_relations.records[0].origin_sample_id = Some(test_id.clone());
    for (label, candidate_cohort, candidate_relations, expected_error) in [
        (
            "physical overlap",
            make_cohort(training_ids[0].clone(), None),
            provider.train_relations.clone(),
            "overlaps CV fold sample or origin",
        ),
        (
            "origin overlap",
            make_cohort(test_id.clone(), Some(training_ids[0].clone())),
            provider.train_relations.clone(),
            "overlaps CV fold sample or origin",
        ),
        (
            "relation overlap",
            cohort.clone(),
            raw_aliased_relations,
            "overlaps CV relation identity closure",
        ),
        (
            "inference cohort",
            inference_cohort,
            provider.train_relations.clone(),
            "non-external-test cohort",
        ),
    ] {
        let candidate = make_raw_candidate(candidate_cohort, candidate_relations);
        let error = collect_raw(&raw_plan, &candidate, None)
            .err()
            .expect("invalid raw external test must fail")
            .to_string();
        assert!(error.contains(expected_error), "{label}: {error}");
        assert!(
            candidate.materializations.read().unwrap().is_empty(),
            "{label}"
        );
        assert!(candidate.views.read().unwrap().is_empty(), "{label}");
    }
    let mut raw_override_relations = provider.train_relations.clone();
    raw_override_relations.records[1].sample_id = test_id.clone();
    let raw_override_provider = make_raw_candidate(cohort.clone(), raw_override_relations);
    let error = collect_raw(&raw_plan, &raw_override_provider, Some(&override_fold_set))
        .err()
        .expect("raw external test overlapping the effective FoldSet must fail")
        .to_string();
    assert!(
        error.contains("overlaps CV fold sample or origin"),
        "{error}"
    );
    assert!(raw_override_provider
        .materializations
        .read()
        .unwrap()
        .is_empty());
    assert!(raw_override_provider.views.read().unwrap().is_empty());

    let raw_missing_ids = make_raw_candidate(cohort.clone(), provider.train_relations.clone());
    let error = collect_raw(&raw_no_fold_plan, &raw_missing_ids, None)
        .err()
        .expect("raw REFIT external test needs explicit training IDs")
        .to_string();
    assert!(error.contains("without attested training IDs"), "{error}");
    assert!(raw_missing_ids.materializations.read().unwrap().is_empty());
    assert!(raw_missing_ids.views.read().unwrap().is_empty());

    let mut raw_overlap_ids = make_raw_candidate(cohort.clone(), provider.train_relations.clone());
    raw_overlap_ids.refit_ids = Some(vec![test_id]);
    let error = collect_raw(&raw_no_fold_plan, &raw_overlap_ids, None)
        .err()
        .expect("raw REFIT training IDs must exclude external test identities")
        .to_string();
    assert!(error.contains("overlaps REFIT training IDs"), "{error}");
    assert!(raw_overlap_ids.materializations.read().unwrap().is_empty());
    assert!(raw_overlap_ids.views.read().unwrap().is_empty());
}
