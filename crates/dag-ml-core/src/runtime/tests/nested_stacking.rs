use super::*;

#[test]
fn fit_cv_node_with_inner_cv_carries_inner_fold_set_subset_of_outer_train() {
    use crate::fold::{KFoldSpec, NestedCvSpec};
    use crate::ids::SampleId;

    // Reuse a real plan's campaign + a node plan, but drive nesting with a fresh
    // outer fold set that has enough train samples for an inner KFold.
    let plan = live_group_oof_runtime_plan();
    let mut campaign = plan.campaign.clone();
    let node_plan = plan
        .node_plans
        .values()
        .next()
        .expect("plan has at least one node")
        .clone();
    assert!(
        node_plan.inner_cv.is_none(),
        "node falls back to campaign default"
    );

    let samples = ["s1", "s2", "s3", "s4"]
        .into_iter()
        .map(|s| SampleId::new(s).unwrap())
        .collect::<Vec<_>>();
    let outer = KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: Some(0),
    }
    .split("outer", &samples)
    .unwrap();
    let outer_fold = outer.folds[0].clone();
    let fit_scope = PhaseScope {
        phase: Phase::FitCv,
        variant_id: None,
        variant: None,
        fold_id: Some(outer_fold.fold_id.clone()),
        seed_root: None,
    };

    // With a campaign-level inner CV and no node override, the node gets an inner
    // fold set built from this outer fold's TRAIN samples (⊆ outer-train).
    campaign.inner_cv = Some(NestedCvSpec::KFold(KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: Some(1),
    }));
    let inner = inner_fold_set_for_scope(&campaign, Some(&outer), &node_plan, &fit_scope)
        .expect("inner fold set builds")
        .expect("inner fold set present for FIT_CV node with inner_cv");
    let outer_train = outer_fold
        .train_sample_ids
        .iter()
        .collect::<std::collections::BTreeSet<_>>();
    for sample_id in &inner.sample_ids {
        assert!(
            outer_train.contains(sample_id),
            "inner sample escapes outer-train"
        );
    }
    assert_eq!(
        inner
            .sample_ids
            .iter()
            .collect::<std::collections::BTreeSet<_>>(),
        outer_train
    );

    // No effective inner CV → no inner fold set.
    campaign.inner_cv = None;
    assert!(
        inner_fold_set_for_scope(&campaign, Some(&outer), &node_plan, &fit_scope)
            .unwrap()
            .is_none()
    );

    // Non-FIT_CV phases never carry an inner fold set, even with inner_cv declared.
    campaign.inner_cv = Some(NestedCvSpec::KFold(KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: Some(1),
    }));
    let predict_scope = PhaseScope {
        phase: Phase::Predict,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };
    assert!(
        inner_fold_set_for_scope(&campaign, Some(&outer), &node_plan, &predict_scope)
            .unwrap()
            .is_none()
    );
}

pub(super) fn nested_stacking_test_plan(
    outer: FoldSet,
    partitioned_refit_oof: bool,
) -> ExecutionPlan {
    use crate::fold::{KFoldSpec, NestedCvSpec};
    let mut campaign = oof_edge_campaign();
    campaign.inner_cv = Some(NestedCvSpec::KFold(KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: Some(13),
    }));
    campaign.split_invocation.as_mut().unwrap().fold_set = Some(outer.clone().into());

    let meta_id = NodeId::new("model:meta").unwrap();
    let base_a = NodeId::new("model:base.a").unwrap();
    let base_b = NodeId::new("model:base.b").unwrap();
    let mut meta = node(
        meta_id.as_str(),
        NodeKind::Model,
        vec![
            port("a", PortKind::Prediction),
            port("b", PortKind::Prediction),
        ],
        vec![port("pred", PortKind::Prediction)],
    );
    meta.metadata.insert(
        NESTED_STACKING_EXECUTION_METADATA_KEY.to_string(),
        json!(NESTED_STACKING_EXECUTION_V1),
    );
    if partitioned_refit_oof {
        meta.metadata.insert(
            STACKING_REFIT_OOF_METADATA_KEY.to_string(),
            json!(STACKING_REFIT_PARTITIONED_INNER_V1),
        );
    }
    let graph = GraphSpec {
        id: "graph:nested.stacking.plan".to_string(),
        interface: GraphInterface::default(),
        nodes: vec![
            node(
                base_a.as_str(),
                NodeKind::Model,
                Vec::new(),
                vec![port("pred", PortKind::Prediction)],
            ),
            node(
                base_b.as_str(),
                NodeKind::Model,
                Vec::new(),
                vec![port("pred", PortKind::Prediction)],
            ),
            meta,
        ],
        edges: vec![
            EdgeSpec {
                source: PortRef {
                    node_id: base_a.clone(),
                    port_name: "pred".to_string(),
                },
                target: PortRef {
                    node_id: meta_id.clone(),
                    port_name: "a".to_string(),
                },
                contract: EdgeContract {
                    requires_oof: true,
                    requires_fold_alignment: true,
                    ..EdgeContract::new(PortKind::Prediction, None)
                },
            },
            EdgeSpec {
                source: PortRef {
                    node_id: base_b.clone(),
                    port_name: "pred".to_string(),
                },
                target: PortRef {
                    node_id: meta_id.clone(),
                    port_name: "b".to_string(),
                },
                contract: EdgeContract {
                    requires_oof: true,
                    requires_fold_alignment: true,
                    ..EdgeContract::new(PortKind::Prediction, None)
                },
            },
        ],
        search_space_fingerprint: None,
        metadata: BTreeMap::new(),
    };
    build_execution_plan("plan:nested.stacking", graph, campaign, &manifests()).unwrap()
}

#[test]
fn independent_terminal_meta_nodes_keep_distinct_report_grade_oof() {
    use crate::fold::KFoldSpec;

    struct IndependentModel {
        inner: VariantScoringController,
        folds: BTreeMap<FoldId, FoldAssignment>,
    }
    impl RuntimeController for IndependentModel {
        fn controller_id(&self) -> &ControllerId {
            self.inner.controller_id()
        }

        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            if task.phase == Phase::Refit {
                if task.node_plan.node_id.as_str().starts_with("model:meta") {
                    assert_eq!(task.prediction_inputs.len(), 1);
                    assert_eq!(
                        task.prediction_inputs
                            .values()
                            .next()
                            .unwrap()
                            .sample_ids
                            .len(),
                        12
                    );
                }
                return self.inner.invoke(task);
            }
            let fold = &self.folds[task.fold_id.as_ref().expect("FIT_CV fold")];
            if task.node_plan.node_id.as_str().starts_with("model:meta") {
                assert_eq!(task.prediction_inputs.len(), 2);
                for (key, input) in &task.prediction_inputs {
                    let expected = if key.ends_with(":outer") {
                        &fold.validation_sample_ids
                    } else {
                        &fold.train_sample_ids
                    };
                    assert_eq!(
                        input.sample_ids.iter().collect::<BTreeSet<_>>(),
                        expected.iter().collect::<BTreeSet<_>>()
                    );
                }
            }
            let mut result = self.inner.invoke(task)?;
            result.predictions = vec![PredictionBlock {
                prediction_id: Some(format!("pred:{}:{}", task.node_plan.node_id, fold.fold_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: Some("pred".into()),
                partition: PredictionPartition::Validation,
                fold_id: Some(fold.fold_id.clone()),
                sample_ids: fold.validation_sample_ids.clone(),
                values: vec![vec![1.0]; fold.validation_sample_ids.len()].into(),
                target_names: vec!["y".into()],
            }];
            result.regression_targets = vec![RegressionTargetBlock {
                level: PredictionLevel::Sample,
                unit_ids: fold
                    .validation_sample_ids
                    .iter()
                    .cloned()
                    .map(crate::aggregation::PredictionUnitId::Sample)
                    .collect(),
                values: vec![vec![0.0]; fold.validation_sample_ids.len()].into(),
                validity_masks: None,
                target_names: vec!["y".into()],
            }];
            Ok(result)
        }
    }

    let samples = (1..=12)
        .map(|index| SampleId::new(format!("s{index}")).unwrap())
        .collect::<Vec<_>>();
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("outer", &samples)
    .unwrap();
    let original = nested_stacking_test_plan(outer.clone(), true);
    let mut graph = original.graph_plan.graph;
    let first = NodeId::new("model:meta").unwrap();
    let second = NodeId::new("model:meta.b").unwrap();
    graph
        .nodes
        .iter_mut()
        .find(|node| node.id == first)
        .unwrap()
        .ports
        .inputs
        .retain(|port| port.name == "a");
    graph
        .edges
        .iter_mut()
        .find(|edge| edge.source.node_id.as_str() == "model:base.b")
        .unwrap()
        .target = PortRef {
        node_id: second.clone(),
        port_name: "b".into(),
    };
    let mut second_node = node(
        second.as_str(),
        NodeKind::Model,
        vec![port("b", PortKind::Prediction)],
        vec![port("pred", PortKind::Prediction)],
    );
    second_node.metadata.insert(
        NESTED_STACKING_EXECUTION_METADATA_KEY.into(),
        json!(NESTED_STACKING_EXECUTION_V1),
    );
    second_node.metadata.insert(
        STACKING_REFIT_OOF_METADATA_KEY.into(),
        json!(STACKING_REFIT_PARTITIONED_INNER_V1),
    );
    graph.nodes.push(second_node);
    let registry = oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit]));
    let plan =
        build_execution_plan("plan:independent.meta", graph, original.campaign, &registry).unwrap();
    let campaigns = nested_stacking_campaign_plans(&plan).unwrap();
    assert_eq!(
        campaigns
            .iter()
            .map(|campaign| &campaign.meta_node_id)
            .collect::<Vec<_>>(),
        vec![&first, &second]
    );
    assert!(campaigns[0]
        .base_node_ids
        .is_disjoint(&campaigns[1].base_node_ids));

    let folds = outer
        .folds
        .iter()
        .chain(campaigns.iter().flat_map(|campaign| {
            campaign
                .outer_scopes
                .iter()
                .flat_map(|scope| &scope.inner.inner_fold_set.folds)
        }))
        .chain(
            campaigns
                .iter()
                .flat_map(|campaign| campaign.refit_fold_set.as_ref().unwrap().folds.iter()),
        )
        .map(|fold| (fold.fold_id.clone(), fold.clone()))
        .collect();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(IndependentModel {
            inner: VariantScoringController {
                id: ControllerId::new("controller:model").unwrap(),
                handle: 1,
                emit_targets: true,
            },
            folds,
        }))
        .unwrap();
    let provider = InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap());
    let mut ctx = RunContext::new(RunId::new("run:independent.meta").unwrap(), Some(7));
    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();
    for producer in [&first, &second] {
        for fold in &outer.folds {
            assert_eq!(
                ctx.prediction_store
                    .find(
                        Some(producer),
                        Some(&PredictionPartition::Validation),
                        Some(&fold.fold_id)
                    )
                    .len(),
                1
            );
        }
    }
    let score_set = ctx.build_score_set(plan.id.clone(), None).unwrap();
    for producer in [&first, &second] {
        assert!(score_set
            .reports
            .iter()
            .any(|report| report.producer_node == *producer && report.fold_id.is_some()));
    }
    let refit = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        )
        .unwrap();
    for producer in [&first, &second] {
        assert!(refit
            .iter()
            .any(|result| result.node_id == *producer && result.lineage.phase == Phase::Refit));
    }
}

// Contract for a second OOF stage. The first meta-model must be fitted from
// inner OOF predictions before it can itself produce OOF predictions for a
// downstream residual learner. A single global inner fold set cannot attest
// both. The independent Data edge here keeps the residual learner valid; the
// full prediction-feature merge topology is covered by the DSL test.
#[test]
fn nested_stacking_then_residual_accepts_dependent_meta_models() {
    use crate::fold::KFoldSpec;

    let samples = (1..=6)
        .map(|index| SampleId::new(format!("s{index}")).unwrap())
        .collect::<Vec<_>>();
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("outer", &samples)
    .unwrap();
    let plan = nested_stacking_test_plan(outer, false);
    let upstream_id = NodeId::new("model:meta").unwrap();
    let downstream_id = NodeId::new("model:meta.downstream").unwrap();
    let feature_id = NodeId::new("transform:features").unwrap();
    let mut downstream = node(
        downstream_id.as_str(),
        NodeKind::Model,
        vec![
            port("upstream", PortKind::Prediction),
            port("x_original", PortKind::Data),
        ],
        vec![port("pred", PortKind::Prediction)],
    );
    downstream.metadata.insert(
        RESIDUAL_TARGET_EXECUTION_METADATA_KEY.to_string(),
        json!(RESIDUAL_TARGET_EXECUTION_V1),
    );
    downstream.metadata.insert(
        STACKING_REFIT_OOF_METADATA_KEY.to_string(),
        json!(STACKING_REFIT_PARTITIONED_INNER_V1),
    );
    let mut graph = plan.graph_plan.graph.clone();
    graph.nodes.push(node(
        feature_id.as_str(),
        NodeKind::Transform,
        Vec::new(),
        vec![port("x_out", PortKind::Data)],
    ));
    graph.nodes.push(downstream);
    graph.edges.push(EdgeSpec {
        source: PortRef {
            node_id: upstream_id,
            port_name: "pred".to_string(),
        },
        target: PortRef {
            node_id: downstream_id.clone(),
            port_name: "upstream".to_string(),
        },
        contract: EdgeContract {
            requires_oof: true,
            requires_fold_alignment: true,
            ..EdgeContract::new(PortKind::Prediction, None)
        },
    });
    graph.edges.push(EdgeSpec {
        source: PortRef {
            node_id: feature_id,
            port_name: "x_out".to_string(),
        },
        target: PortRef {
            node_id: downstream_id,
            port_name: "x_original".to_string(),
        },
        contract: EdgeContract::new(PortKind::Data, None),
    });
    let plan = build_execution_plan("plan:dependent.meta", graph, plan.campaign, &manifests())
        .expect("valid two-stage prediction and residual topology");

    let terminal = nested_stacking_campaign_plan(&plan)
        .expect("dependent OOF stages need separate nested fold scopes")
        .expect("terminal meta node");
    assert_eq!(
        terminal.meta_node_id,
        NodeId::new("model:meta.downstream").unwrap()
    );
    let upstream =
        nested_stacking_campaign_plan_for_node(&plan, NodeId::new("model:meta").unwrap())
            .unwrap()
            .unwrap();
    assert!(!upstream.base_node_ids.contains(&terminal.meta_node_id));
}

// `model:base.c` is no part of the first stack, and it reads the step on the data of the first stack.
#[test]
fn a_base_model_beside_a_stack_keeps_the_step_that_both_read() {
    let samples = ["s1", "s2", "s3", "s4", "s5", "s6"].map(|name| SampleId::new(name).unwrap());
    let spec = crate::fold::KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    };
    let plan = nested_stacking_test_plan(spec.split("outer", &samples).unwrap(), false);
    let mut graph = plan.graph_plan.graph.clone();
    let output = || vec![port("pred", PortKind::Prediction)];
    let data = || vec![port("x", PortKind::Data)];
    for base in &mut graph.nodes {
        if base.id.as_str().starts_with("model:base") {
            base.ports.inputs = data();
        }
    }
    let mut top = node(
        "model:top",
        NodeKind::Model,
        vec![
            port("c", PortKind::Prediction),
            port("meta", PortKind::Prediction),
        ],
        output(),
    );
    top.metadata.insert(
        NESTED_STACKING_EXECUTION_METADATA_KEY.to_string(),
        json!(NESTED_STACKING_EXECUTION_V1),
    );
    graph.nodes.extend([
        node("transform:x", NodeKind::Transform, Vec::new(), data()),
        node("model:base.c", NodeKind::Model, data(), output()),
        top,
    ]);
    let edge = |source: (&str, &str), target: (&str, &str), contract| EdgeSpec {
        source: PortRef {
            node_id: NodeId::new(source.0).unwrap(),
            port_name: source.1.to_string(),
        },
        target: PortRef {
            node_id: NodeId::new(target.0).unwrap(),
            port_name: target.1.to_string(),
        },
        contract,
    };
    for base in ["model:base.a", "model:base.b", "model:base.c"] {
        let contract = EdgeContract::new(PortKind::Data, None);
        (graph.edges).push(edge(("transform:x", "x"), (base, "x"), contract));
    }
    for (source, target) in [("model:base.c", "c"), ("model:meta", "meta")] {
        let contract = EdgeContract {
            requires_oof: true,
            requires_fold_alignment: true,
            ..EdgeContract::new(PortKind::Prediction, None)
        };
        (graph.edges).push(edge((source, "pred"), ("model:top", target), contract));
    }
    let mut plan = build_execution_plan("plan:beside", graph, plan.campaign, &manifests()).unwrap();
    let top = nested_stacking_campaign_plan(&plan).unwrap().unwrap();
    assert_eq!(top.meta_node_id.as_str(), "model:top");
    let own = ["model:base.c", "transform:x"].map(|name| NodeId::new(name).unwrap());
    for kind in [
        NodeKind::Transform,
        NodeKind::Exclude,
        NodeKind::Tag,
        NodeKind::FeatureJoin,
    ] {
        plan.node_plans.get_mut(&own[1]).unwrap().kind = kind;
        let found = own_base_node_ids(&plan, &top).unwrap();
        assert_eq!(found, own.clone().into());
    }
}

#[test]
fn dependent_stacking_executes_parent_bound_oof_at_both_levels() {
    use crate::fold::{KFoldSpec, NestedCvSpec};

    struct LayeredModel {
        inner: VariantScoringController,
        folds: BTreeMap<FoldId, FoldAssignment>,
        require_original_data: bool,
    }
    impl RuntimeController for LayeredModel {
        fn controller_id(&self) -> &ControllerId {
            self.inner.controller_id()
        }

        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            if task.node_plan.node_id.as_str().starts_with("transform:") {
                let mut result = self.inner.invoke(task)?;
                result.outputs = BTreeMap::from([(
                    "x_out".into(),
                    HandleRef {
                        handle: 2,
                        kind: HandleKind::Data,
                        owner_controller: self.inner.id.clone(),
                    },
                )]);
                return Ok(result);
            }
            if self.require_original_data && task.node_plan.node_id.as_str() == "model:meta.second"
            {
                assert!(task.input_handles.contains_key("data:x_original"));
            }
            if task.phase == Phase::Refit {
                return self.inner.invoke(task);
            }
            let fold = &self.folds[task.fold_id.as_ref().expect("fold scope")];
            if task.node_plan.node_id.as_str().starts_with("model:meta") {
                for (key, input) in &task.prediction_inputs {
                    let expected = if key.ends_with(":outer") {
                        &fold.validation_sample_ids
                    } else {
                        &fold.train_sample_ids
                    };
                    assert_eq!(
                        input.sample_ids.iter().cloned().collect::<BTreeSet<_>>(),
                        expected.iter().cloned().collect::<BTreeSet<_>>()
                    );
                }
            }
            let mut result = self.inner.invoke(task)?;
            result.predictions = vec![PredictionBlock {
                prediction_id: Some(format!("pred:{}:{}", task.node_plan.node_id, fold.fold_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: Some("pred".into()),
                partition: PredictionPartition::Validation,
                fold_id: Some(fold.fold_id.clone()),
                sample_ids: fold.validation_sample_ids.clone(),
                values: vec![vec![1.0]; fold.validation_sample_ids.len()].into(),
                target_names: vec!["y".into()],
            }];
            result.regression_targets = vec![RegressionTargetBlock {
                level: PredictionLevel::Sample,
                unit_ids: fold
                    .validation_sample_ids
                    .iter()
                    .cloned()
                    .map(crate::aggregation::PredictionUnitId::Sample)
                    .collect(),
                values: vec![vec![0.0]; fold.validation_sample_ids.len()].into(),
                validity_masks: None,
                target_names: vec!["y".into()],
            }];
            Ok(result)
        }
    }

    let samples = (1..=24)
        .map(|i| SampleId::new(format!("s{i}")).unwrap())
        .collect::<Vec<_>>();
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("outer", &samples)
    .unwrap();
    let original = nested_stacking_test_plan(outer.clone(), true);
    let mut graph = original.graph_plan.graph;
    let first = NodeId::new("model:meta").unwrap();
    let second = NodeId::new("model:meta.second").unwrap();
    let mut node_second = node(
        second.as_str(),
        NodeKind::Model,
        vec![port("first", PortKind::Prediction)],
        vec![port("pred", PortKind::Prediction)],
    );
    node_second.metadata.insert(
        NESTED_STACKING_EXECUTION_METADATA_KEY.into(),
        json!(NESTED_STACKING_EXECUTION_V1),
    );
    node_second.metadata.insert(
        STACKING_REFIT_OOF_METADATA_KEY.into(),
        json!(STACKING_REFIT_PARTITIONED_INNER_V1),
    );
    graph.nodes.push(node_second);
    graph.edges.push(EdgeSpec {
        source: PortRef {
            node_id: first.clone(),
            port_name: "pred".into(),
        },
        target: PortRef {
            node_id: second.clone(),
            port_name: "first".into(),
        },
        contract: EdgeContract {
            requires_oof: true,
            requires_fold_alignment: true,
            ..EdgeContract::new(PortKind::Prediction, None)
        },
    });
    let registry = oof_edge_manifests(BTreeSet::from([Phase::FitCv, Phase::Refit]));
    let plan = build_execution_plan("plan:two.meta", graph, original.campaign, &registry).unwrap();
    let spec = NestedCvSpec::KFold(KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: Some(13),
    });
    let mut folds = BTreeMap::new();
    for outer_fold in &outer.folds {
        folds.insert(outer_fold.fold_id.clone(), outer_fold.clone());
        let inner = spec
            .build_nested_fold_set(outer_fold, &outer.sample_groups)
            .unwrap();
        for inner_fold in &inner.inner_fold_set.folds {
            folds.insert(inner_fold.fold_id.clone(), inner_fold.clone());
            let deeper = spec
                .build_nested_fold_set(inner_fold, &inner.inner_fold_set.sample_groups)
                .unwrap();
            for deep_fold in deeper.inner_fold_set.folds {
                folds.insert(deep_fold.fold_id.clone(), deep_fold.clone());
            }
        }
    }
    let refit_folds = nested_stacking_campaign_plan(&plan)
        .unwrap()
        .unwrap()
        .refit_fold_set
        .unwrap();
    for refit_fold in &refit_folds.folds {
        folds.insert(refit_fold.fold_id.clone(), refit_fold.clone());
        let inner = spec
            .build_nested_fold_set(refit_fold, &refit_folds.sample_groups)
            .unwrap();
        for inner_fold in &inner.inner_fold_set.folds {
            folds.insert(inner_fold.fold_id.clone(), inner_fold.clone());
        }
    }
    let transform_folds = folds.clone();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(LayeredModel {
            inner: VariantScoringController {
                id: ControllerId::new("controller:model").unwrap(),
                handle: 1,
                emit_targets: true,
            },
            folds,
            require_original_data: false,
        }))
        .unwrap();
    let provider = InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap());
    let mut ctx = RunContext::new(RunId::new("run:two.meta").unwrap(), Some(7));
    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();
    for fold in &outer.folds {
        assert_eq!(
            ctx.prediction_store
                .find(
                    Some(&second),
                    Some(&PredictionPartition::Validation),
                    Some(&fold.fold_id)
                )
                .len(),
            1
        );
    }
    let refit = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        )
        .unwrap();
    assert!(refit.iter().any(|result| result.node_id == second));

    let mut residual_graph = plan.graph_plan.graph.clone();
    let residual = residual_graph
        .nodes
        .iter_mut()
        .find(|node| node.id == second)
        .unwrap();
    residual
        .metadata
        .remove(NESTED_STACKING_EXECUTION_METADATA_KEY);
    residual.metadata.insert(
        RESIDUAL_TARGET_EXECUTION_METADATA_KEY.into(),
        json!(RESIDUAL_TARGET_EXECUTION_V1),
    );
    residual
        .ports
        .inputs
        .push(port("x_original", PortKind::Data));
    let transform_id = NodeId::new("transform:original").unwrap();
    residual_graph.nodes.push(node(
        transform_id.as_str(),
        NodeKind::Transform,
        Vec::new(),
        vec![port("x_out", PortKind::Data)],
    ));
    residual_graph.edges.push(EdgeSpec {
        source: PortRef {
            node_id: transform_id,
            port_name: "x_out".into(),
        },
        target: PortRef {
            node_id: second.clone(),
            port_name: "x_original".into(),
        },
        contract: EdgeContract::new(PortKind::Data, None),
    });
    let fusion_id = NodeId::new("model:meta.second.residual_fusion").unwrap();
    let mut fusion = node(
        fusion_id.as_str(),
        NodeKind::PredictionJoin,
        vec![
            port("base", PortKind::Prediction),
            port("learner", PortKind::Prediction),
        ],
        vec![port("prediction", PortKind::Prediction)],
    );
    fusion.metadata.extend(BTreeMap::from([
        ("merge_mode".into(), json!("residual_fusion")),
        ("residual_fusion_for".into(), json!(second.as_str())),
        ("residual_base".into(), json!(first.as_str())),
        ("residual_learner".into(), json!(second.as_str())),
        ("residual_gate".into(), json!(false)),
    ]));
    residual_graph.nodes.push(fusion);
    for (source, port_name) in [(first.clone(), "base"), (second.clone(), "learner")] {
        residual_graph.edges.push(EdgeSpec {
            source: PortRef {
                node_id: source,
                port_name: "pred".into(),
            },
            target: PortRef {
                node_id: fusion_id.clone(),
                port_name: port_name.into(),
            },
            contract: EdgeContract {
                requires_oof: true,
                requires_fold_alignment: true,
                ..EdgeContract::new(PortKind::Prediction, None)
            },
        });
    }
    let mut residual_registry = registry;
    let mut transform_manifest = controller_manifest("controller:transform", NodeKind::Transform);
    transform_manifest.supported_phases.insert(Phase::Refit);
    residual_registry.register(transform_manifest).unwrap();
    let mut join_manifest =
        controller_manifest("controller:prediction.join", NodeKind::PredictionJoin);
    join_manifest
        .capabilities
        .insert(ControllerCapability::EmitsPredictions);
    join_manifest
        .capabilities
        .insert(ControllerCapability::ConsumesOofPredictions);
    join_manifest.supported_phases.insert(Phase::Refit);
    residual_registry.register(join_manifest).unwrap();
    let residual_plan = build_execution_plan(
        "plan:two.meta.residual",
        residual_graph,
        plan.campaign.clone(),
        &residual_registry,
    )
    .unwrap();
    let mut residual_controllers = RuntimeControllerRegistry::new();
    residual_controllers
        .register(Box::new(LayeredModel {
            inner: VariantScoringController {
                id: ControllerId::new("controller:model").unwrap(),
                handle: 1,
                emit_targets: true,
            },
            folds: transform_folds.clone(),
            require_original_data: true,
        }))
        .unwrap();
    residual_controllers
        .register(Box::new(LayeredModel {
            inner: VariantScoringController {
                id: ControllerId::new("controller:transform").unwrap(),
                handle: 2,
                emit_targets: false,
            },
            folds: transform_folds,
            require_original_data: false,
        }))
        .unwrap();
    let mut residual_ctx = RunContext::new(RunId::new("run:two.meta.residual").unwrap(), Some(7));
    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &residual_plan,
            &residual_controllers,
            &provider,
            &mut residual_ctx,
            Phase::FitCv,
        )
        .unwrap();
    for fold in &outer.folds {
        assert_eq!(
            residual_ctx
                .prediction_store
                .find(
                    Some(&fusion_id),
                    Some(&PredictionPartition::Validation),
                    Some(&fold.fold_id)
                )
                .len(),
            1
        );
    }
    let residual_refit = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &residual_plan,
            &residual_controllers,
            &provider,
            &mut residual_ctx,
            Phase::Refit,
        )
        .unwrap();
    assert!(residual_refit.iter().any(|result| result.node_id == second));
}

#[test]
fn prediction_feature_specs_join_in_graph_order_by_sample_identity() {
    let sample = |name: &str| SampleId::new(name).unwrap();
    let source = |name: &str, ids: Vec<SampleId>, values: Vec<Vec<f64>>| PredictionInputSpec {
        producer_node: NodeId::new(name).unwrap(),
        source_port: "pred".to_string(),
        target_port: "oof".to_string(),
        partition: PredictionPartition::Validation,
        prediction_level: PredictionLevel::Sample,
        fold_id: None,
        fold_ids: Vec::new(),
        unit_ids: Vec::new(),
        sample_ids: ids,
        values: values.into(),
        feature_validity_masks: None,
        source_presence: None,
        prediction_width: 1,
        target_names: vec!["y".to_string()],
    };
    let a = source(
        "model:a",
        vec![sample("s2"), sample("s1")],
        vec![vec![2.0], vec![1.0]],
    );
    let b = source(
        "model:b",
        vec![sample("s1"), sample("s2")],
        vec![vec![10.0], vec![20.0]],
    );
    let join_id = NodeId::new("merge:features").unwrap();
    let matrix =
        join_prediction_feature_specs(&join_id, &[&b, &a], &[sample("s1"), sample("s2")]).unwrap();
    assert_eq!(matrix.columns, vec!["model:b.pred__y", "model:a.pred__y"]);
    assert_eq!(matrix.values, vec![vec![10.0, 1.0], vec![20.0, 2.0]]);

    let mut short = a.clone();
    short.values = short.values.at(0..short.values.len() - 1);
    assert!(
        join_prediction_feature_specs(&join_id, &[&short], &matrix.sample_ids)
            .unwrap_err()
            .to_string()
            .contains("malformed rows")
    );
    let mut leaked = a.clone();
    leaked.partition = PredictionPartition::Train;
    assert!(
        join_prediction_feature_specs(&join_id, &[&leaked], &matrix.sample_ids)
            .unwrap_err()
            .to_string()
            .contains("validation OOF")
    );
    let mut incomplete = a;
    incomplete.sample_ids.pop();
    incomplete.values = incomplete.values.at(0..incomplete.values.len() - 1);
    assert!(
        join_prediction_feature_specs(&join_id, &[&incomplete], &matrix.sample_ids)
            .unwrap_err()
            .to_string()
            .contains("exactly cover")
    );
    let mut duplicate = b;
    duplicate.sample_ids.push(sample("s2"));
    duplicate.values.push(vec![20.0]);
    assert!(
        join_prediction_feature_specs(&join_id, &[&duplicate], &matrix.sample_ids)
            .unwrap_err()
            .to_string()
            .contains("exactly cover")
    );
}

#[test]
fn prediction_feature_views_keep_train_and_outer_validation_separate() {
    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    let train = vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()];
    let validation = vec![SampleId::new("s3").unwrap()];
    task.prediction_feature_matrix = Some(crate::oof::OofMatrix {
        sample_ids: train.clone(),
        columns: vec!["model:a.pred__y".to_string()],
        values: vec![vec![1.0], vec![2.0]].into(),
    });
    task.prediction_feature_off_fold_matrix = Some(crate::oof::OofMatrix {
        sample_ids: validation.clone(),
        columns: vec!["model:a.pred__y".to_string()],
        values: vec![vec![3.0]].into(),
    });
    let primary = prediction_feature_data_view(&task, false).unwrap().unwrap();
    let outer = prediction_feature_data_view(&task, true).unwrap().unwrap();
    assert_eq!(primary.sample_ids, Some(train));
    assert_eq!(primary.partition, DataRequestPartition::FoldTrain);
    assert_eq!(outer.sample_ids, Some(validation));
    assert_eq!(outer.partition, DataRequestPartition::FoldValidation);
    task.prediction_feature_off_fold_matrix
        .as_mut()
        .unwrap()
        .sample_ids = vec![SampleId::new("s2").unwrap()];
    assert!(prediction_feature_data_view(&task, true)
        .unwrap_err()
        .to_string()
        .contains("overlapping train/outer-validation"));
}

#[test]
fn mixed_join_aligns_fit_and_validation_features_but_does_not_join_external_test() {
    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    task.node_plan.kind = NodeKind::MixedJoin;
    let ids = |names: &[&str]| {
        names
            .iter()
            .map(|id| SampleId::new(*id).unwrap())
            .collect::<Vec<_>>()
    };
    let matrix = |sample_ids: Vec<SampleId>| crate::oof::OofMatrix {
        values: sample_ids.iter().map(|_| vec![1.0]).collect(),
        sample_ids,
        columns: vec!["model:a.pred__y".to_string()],
    };
    task.prediction_feature_matrix = Some(matrix(ids(&["s1", "s2"])));
    task.prediction_feature_off_fold_matrix = Some(matrix(ids(&["s3"])));
    let view =
        |sample_ids: Vec<SampleId>, partition, fold_id: Option<FoldId>| DataProviderViewSpec {
            sample_ids: Some(sample_ids),
            partition,
            fold_id,
            source_ids: None,
            columns: None,
            include_augmented: false,
            include_excluded: false,
            branch_view: None,
            extra: BTreeMap::new(),
        };
    let fold = task.fold_id.clone();
    task.data_views = BTreeMap::from([
        (
            "data:branch_0_x".to_string(),
            view(
                ids(&["s2", "s1"]),
                DataRequestPartition::FoldTrain,
                fold.clone(),
            ),
        ),
        (
            "data:branch_0_x:validation".to_string(),
            view(
                ids(&["s3"]),
                DataRequestPartition::FoldValidation,
                fold.clone(),
            ),
        ),
        (
            "data:branch_0_x:test".to_string(),
            view(ids(&["t1", "t2"]), DataRequestPartition::Predict, None),
        ),
    ]);
    validate_mixed_views(&task).unwrap();
    task.data_views
        .get_mut("data:branch_0_x:validation")
        .unwrap()
        .sample_ids = Some(ids(&["s1"]));
    assert!(validate_mixed_views(&task)
        .unwrap_err()
        .to_string()
        .contains("feature port data:branch_0_x:validation does not match"));
}

/// Nested residual stack whose base reads a native OOF prediction-feature join.
fn residual_feature_plan(outer: FoldSet, holdout: bool) -> ExecutionPlan {
    let mut original = nested_stacking_test_plan(outer, true);
    if holdout {
        original
            .campaign
            .split_invocation
            .as_mut()
            .unwrap()
            .refit_scope = crate::plan::RefitScope::HoldoutTrain;
    }
    let mut graph = original.graph_plan.graph;
    let join_id = NodeId::new("merge:prediction.features").unwrap();
    let base_id = NodeId::new("model:base.a").unwrap();
    graph
        .nodes
        .iter_mut()
        .find(|node| node.id == base_id)
        .unwrap()
        .ports
        .inputs
        .push(port("x", PortKind::Data));
    let mut join = node(
        join_id.as_str(),
        NodeKind::PredictionJoin,
        vec![
            port("a", PortKind::Prediction),
            port("b", PortKind::Prediction),
        ],
        vec![port("x_out", PortKind::Data)],
    );
    join.metadata.insert(
        "prediction_feature_execution".to_string(),
        json!("native_oof_v1"),
    );
    graph.nodes.push(join);
    for (name, port_name) in [("model:source.a", "a"), ("model:source.b", "b")] {
        let source_id = NodeId::new(name).unwrap();
        graph.nodes.push(node(
            name,
            NodeKind::Model,
            Vec::new(),
            vec![port("pred", PortKind::Prediction)],
        ));
        graph.edges.push(EdgeSpec {
            source: PortRef {
                node_id: source_id,
                port_name: "pred".to_string(),
            },
            target: PortRef {
                node_id: join_id.clone(),
                port_name: port_name.to_string(),
            },
            contract: EdgeContract {
                requires_oof: true,
                requires_fold_alignment: true,
                ..EdgeContract::new(PortKind::Prediction, None)
            },
        });
    }
    graph.edges.push(EdgeSpec {
        source: PortRef {
            node_id: join_id.clone(),
            port_name: "x_out".to_string(),
        },
        target: PortRef {
            node_id: base_id.clone(),
            port_name: "x".to_string(),
        },
        contract: EdgeContract::new(PortKind::Data, None),
    });
    let mut registry = manifests();
    let mut join_manifest =
        controller_manifest("controller:prediction.join", NodeKind::PredictionJoin);
    join_manifest
        .capabilities
        .insert(ControllerCapability::ConsumesOofPredictions);
    registry.register(join_manifest).unwrap();
    build_execution_plan(
        "plan:prediction.feature.residual",
        graph,
        original.campaign,
        &registry,
    )
    .unwrap()
}

#[test]
fn holdout_refit_readers_keep_holdout_rows_out_of_every_refit_fit() {
    let samples = (1..=8)
        .map(|index| SampleId::new(format!("s{index}")).unwrap())
        .collect::<Vec<_>>();
    let (train, holdout) = samples.split_at(6);
    let outer: FoldSet = serde_json::from_value(json!({
        "id": "holdout", "sample_ids": samples, "partition_mode": "resampled",
        "folds": [{"fold_id": "fold:holdout", "train_sample_ids": train,
                   "validation_sample_ids": holdout, "metadata": {}}],
        "sample_groups": {}
    }))
    .unwrap();
    let plan = residual_feature_plan(outer, true);
    assert_eq!(plan.refit_sample_ids().as_deref(), Some(train));

    // Stacking reader: the partitioned REFIT folds cover the training rows only.
    let nested = nested_stacking_campaign_plan(&plan).unwrap().unwrap();
    let refit = nested.refit_fold_set.as_ref().unwrap();
    assert_eq!(refit.sample_ids, train);
    for fold in &refit.folds {
        assert!(fold
            .train_sample_ids
            .iter()
            .chain(&fold.validation_sample_ids)
            .all(|id| !holdout.contains(id)));
    }

    // OOF-join reader: the REFIT feature matrix the meta-model fits on is
    // keyed by the training rows; OOF rows that include the holdout are
    // refused rather than silently joined.
    let join_id = NodeId::new("merge:prediction.features").unwrap();
    let inputs = |rows: &[SampleId]| {
        ["model:source.a", "model:source.b"]
            .into_iter()
            .map(|name| {
                (
                    format!("{name}.pred"),
                    PredictionInputSpec {
                        producer_node: NodeId::new(name).unwrap(),
                        source_port: "pred".to_string(),
                        target_port: "x".to_string(),
                        partition: PredictionPartition::Validation,
                        prediction_level: PredictionLevel::Sample,
                        fold_id: None,
                        fold_ids: Vec::new(),
                        unit_ids: Vec::new(),
                        sample_ids: rows.to_vec(),
                        values: (0..rows.len()).map(|i| vec![i as f64]).collect(),
                        feature_validity_masks: None,
                        source_presence: None,
                        prediction_width: 1,
                        target_names: vec!["y".to_string()],
                    },
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    let scope = PhaseScope {
        phase: Phase::Refit,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };
    let join = |rows: &[SampleId]| {
        prediction_feature_matrix_for_task(
            &plan,
            plan.node_plans.get(&join_id).unwrap(),
            &inputs(rows),
            &scope,
            None,
            None,
        )
    };
    let error = join(&samples).unwrap_err().to_string();
    assert!(
        error.contains("does not exactly cover the training samples"),
        "{error}"
    );
    let matrix = join(train).unwrap().unwrap();
    assert_eq!(matrix.sample_ids, train);
    assert_eq!(
        matrix.values,
        (0..6).map(|i| vec![i as f64, i as f64]).collect::<Vec<_>>()
    );
}

#[test]
fn nested_residual_prediction_feature_plan_separates_source_and_base_scopes() {
    use crate::fold::KFoldSpec;

    let samples = (1..=6)
        .map(|index| SampleId::new(format!("s{index}")).unwrap())
        .collect::<Vec<_>>();
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("outer", &samples)
    .unwrap();
    let plan = residual_feature_plan(outer, false);
    let join_id = NodeId::new("merge:prediction.features").unwrap();
    let base_id = NodeId::new("model:base.a").unwrap();
    let nested = nested_stacking_campaign_plan(&plan).unwrap().unwrap();
    let feature = prediction_feature_join_plan(&plan, &nested)
        .unwrap()
        .unwrap();
    assert_eq!(feature.join_node_id, join_id);
    assert_eq!(
        feature.source_node_ids,
        BTreeSet::from([
            NodeId::new("model:source.a").unwrap(),
            NodeId::new("model:source.b").unwrap(),
        ])
    );
    assert!(feature.downstream_node_ids.contains(&base_id));
    assert!(!feature.downstream_node_ids.contains(&join_id));

    let final_sample = SampleId::new("external:1").unwrap();
    let mut inputs = BTreeMap::new();
    for (name, value) in [("model:source.a", 1.0), ("model:source.b", 2.0)] {
        inputs.insert(
            format!("{name}.pred:predict"),
            PredictionInputSpec {
                producer_node: NodeId::new(name).unwrap(),
                source_port: "pred".to_string(),
                target_port: "x".to_string(),
                partition: PredictionPartition::Final,
                prediction_level: PredictionLevel::Sample,
                fold_id: None,
                fold_ids: Vec::new(),
                unit_ids: Vec::new(),
                sample_ids: vec![final_sample.clone()],
                values: vec![vec![value]].into(),
                feature_validity_masks: None,
                source_presence: None,
                prediction_width: 1,
                target_names: vec!["y".to_string()],
            },
        );
    }
    let scope = PhaseScope {
        phase: Phase::Predict,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: None,
    };
    let matrix = prediction_feature_matrix_for_task(
        &plan,
        plan.node_plans.get(&join_id).unwrap(),
        &inputs,
        &scope,
        None,
        None,
    )
    .unwrap()
    .unwrap();
    assert_eq!(matrix.sample_ids, vec![final_sample]);
    assert_eq!(matrix.values, vec![vec![1.0, 2.0]]);

    let refit = nested.refit_fold_set.as_ref().unwrap();
    let edge = plan
        .graph_plan
        .graph
        .edges
        .iter()
        .find(|edge| {
            edge.target.node_id == join_id
                && edge.source.node_id == NodeId::new("model:source.a").unwrap()
        })
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:prediction.feature.refit").unwrap(), None);
    for fold in plan
        .fold_set
        .as_ref()
        .unwrap()
        .folds
        .iter()
        .chain(&refit.folds)
    {
        ctx.prediction_store
            .append(PredictionBlock {
                prediction_id: None,
                producer_node: edge.source.node_id.clone(),
                producer_port: Some(edge.source.port_name.clone()),
                partition: PredictionPartition::Validation,
                fold_id: Some(fold.fold_id.clone()),
                sample_ids: fold.validation_sample_ids.clone(),
                values: vec![vec![1.0]; fold.validation_sample_ids.len()].into(),
                target_names: vec!["y".to_string()],
            })
            .unwrap();
    }
    let refit_blocks = validate_refit_oof_edge(&plan, edge, &ctx).unwrap().unwrap();
    assert_eq!(refit_blocks.len(), refit.folds.len());
    assert!(refit_blocks.iter().all(|block| refit
        .folds
        .iter()
        .any(|fold| block.fold_id.as_ref() == Some(&fold.fold_id))));
}

#[test]
fn nested_stacking_accepts_one_oof_base_producer() {
    use crate::fold::KFoldSpec;

    let samples = (1..=6)
        .map(|index| SampleId::new(format!("s{index}")).unwrap())
        .collect::<Vec<_>>();
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("outer", &samples)
    .unwrap();
    let mut plan = nested_stacking_test_plan(outer, false);
    let base_b = NodeId::new("model:base.b").unwrap();
    plan.graph_plan.graph.nodes.retain(|node| node.id != base_b);
    plan.graph_plan
        .graph
        .edges
        .retain(|edge| edge.source.node_id != base_b);
    plan.node_plans.remove(&base_b);

    let nested = nested_stacking_campaign_plan(&plan)
        .unwrap()
        .expect("one base producer is a valid nested OOF meta input");
    assert_eq!(
        nested.base_node_ids,
        BTreeSet::from([NodeId::new("model:base.a").unwrap()])
    );
}

#[test]
fn nested_stacking_campaign_requires_explicit_marker_and_parent_bound_inner_oof() {
    use crate::fold::KFoldSpec;
    let samples = (1..=6)
        .map(|index| SampleId::new(format!("s{index}")).unwrap())
        .collect::<Vec<_>>();
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("outer", &samples)
    .unwrap();
    let plan = nested_stacking_test_plan(outer.clone(), false);
    let meta_id = NodeId::new("model:meta").unwrap();
    let base_a = NodeId::new("model:base.a").unwrap();
    let base_b = NodeId::new("model:base.b").unwrap();
    let nested = nested_stacking_campaign_plan(&plan)
        .unwrap()
        .expect("explicit nested marker produces a campaign plan");
    assert_eq!(nested.meta_node_id, meta_id.clone());
    assert_eq!(
        nested.base_node_ids,
        BTreeSet::from([base_a.clone(), base_b.clone()])
    );
    assert_eq!(nested.outer_scopes.len(), 3);
    assert!(
        nested.refit_fold_set.is_none(),
        "existing KFold execution remains unchanged"
    );
    for scope in &nested.outer_scopes {
        let parent = outer
            .folds
            .iter()
            .find(|fold| fold.fold_id == scope.outer_fold_id)
            .unwrap();
        scope.inner.validate_for_outer(parent).unwrap();
    }

    // The scheduler-side input replacement is the non-leakage boundary: base
    // inner folds become the unsuffixed fit matrix, while outer validation is
    // retained only under `:outer` for the meta-model prediction call.
    let selected_outer = &nested.outer_scopes[0];
    let scope = PhaseScope {
        phase: Phase::FitCv,
        variant_id: Some(plan.variants[0].variant_id.clone()),
        variant: Some(VariantExecutionSpec::from_plan(&plan.variants[0])),
        fold_id: Some(selected_outer.outer_fold_id.clone()),
        seed_root: Some(11),
    };
    let mut ctx = RunContext::new(RunId::new("run:nested.stacking.inputs").unwrap(), Some(11));
    let meta_plan = plan.node_plans.get(&meta_id).unwrap();
    let mut handles = BTreeMap::new();
    let mut prediction_inputs = BTreeMap::new();
    for source in [&base_a, &base_b] {
        let edge = plan
            .graph_plan
            .graph
            .edges
            .iter()
            .find(|edge| edge.source.node_id == *source)
            .unwrap();
        for inner_fold in &selected_outer.inner.inner_fold_set.folds {
            ctx.prediction_store
                .append(PredictionBlock {
                    prediction_id: Some(format!("pred:{source}:{}", inner_fold.fold_id)),
                    producer_node: source.clone(),
                    producer_port: Some("pred".to_string()),
                    partition: PredictionPartition::Validation,
                    fold_id: Some(inner_fold.fold_id.clone()),
                    sample_ids: inner_fold.validation_sample_ids.clone(),
                    values: vec![vec![1.0]; inner_fold.validation_sample_ids.len()].into(),
                    target_names: vec!["y".to_string()],
                })
                .unwrap();
        }
        let parent = outer
            .folds
            .iter()
            .find(|fold| fold.fold_id == selected_outer.outer_fold_id)
            .unwrap();
        ctx.prediction_store
            .append(PredictionBlock {
                prediction_id: Some(format!("pred:{source}:{}", parent.fold_id)),
                producer_node: source.clone(),
                producer_port: Some("pred".to_string()),
                partition: PredictionPartition::Validation,
                fold_id: Some(parent.fold_id.clone()),
                sample_ids: parent.validation_sample_ids.clone(),
                values: vec![vec![2.0]; parent.validation_sample_ids.len()].into(),
                target_names: vec!["y".to_string()],
            })
            .unwrap();
        let outer_blocks = ctx.prediction_store.find(
            Some(source),
            Some(&PredictionPartition::Validation),
            Some(&parent.fold_id),
        );
        let outer_spec = prediction_input_spec(edge, &scope, &outer_blocks, false).unwrap();
        let key = format!("{source}.pred");
        prediction_inputs.insert(key.clone(), outer_spec);
        handles.insert(
            key,
            HandleRef {
                handle: 42,
                kind: HandleKind::Prediction,
                owner_controller: ControllerId::new("controller:model").unwrap(),
            },
        );
    }
    replace_nested_stacking_fit_cv_inputs(
        &plan,
        meta_plan,
        &ctx,
        &scope,
        &NestedStackingInput {
            meta_node_id: &meta_id,
            inner: &selected_outer.inner,
            parent_fold_set: &outer,
            kind: NestedMetaKind::Stacking,
        },
        &mut handles,
        &mut prediction_inputs,
    )
    .unwrap();
    let parent = outer
        .folds
        .iter()
        .find(|fold| fold.fold_id == selected_outer.outer_fold_id)
        .unwrap();
    for source in [&base_a, &base_b] {
        let inner = prediction_inputs.get(&format!("{source}.pred")).unwrap();
        let outer = prediction_inputs
            .get(&format!("{source}.pred:outer"))
            .unwrap();
        assert_eq!(
            inner.sample_ids, parent.train_sample_ids,
            "inner OOF covers exactly outer training rows"
        );
        assert_eq!(outer.sample_ids, parent.validation_sample_ids);
        assert!(
            inner
                .sample_ids
                .iter()
                .all(|sample| !outer.sample_ids.contains(sample)),
            "a meta training row cannot be an outer evaluation row"
        );
    }
}

#[test]
fn nested_residual_campaign_delivers_only_parent_train_targets() {
    use crate::fold::KFoldSpec;
    let samples = (1..=6)
        .map(|index| SampleId::new(format!("s{index}")).unwrap())
        .collect::<Vec<_>>();
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("outer", &samples)
    .unwrap();
    let stacking = nested_stacking_test_plan(outer.clone(), true);
    let mut graph = stacking.graph_plan.graph.clone();
    let meta_id = NodeId::new("model:meta").unwrap();
    let base_id = NodeId::new("model:base.a").unwrap();
    graph
        .nodes
        .retain(|node| node.id != NodeId::new("model:base.b").unwrap());
    graph.edges.retain(|edge| edge.source.node_id == base_id);
    let meta = graph
        .nodes
        .iter_mut()
        .find(|node| node.id == meta_id)
        .unwrap();
    meta.ports.inputs.retain(|port| port.name == "a");
    meta.metadata.remove(NESTED_STACKING_EXECUTION_METADATA_KEY);
    meta.metadata.insert(
        RESIDUAL_TARGET_EXECUTION_METADATA_KEY.to_string(),
        json!(RESIDUAL_TARGET_EXECUTION_V1),
    );
    let plan = build_execution_plan(
        "plan:nested.residual",
        graph,
        stacking.campaign,
        &manifests(),
    )
    .unwrap();
    let nested = nested_stacking_campaign_plan(&plan).unwrap().unwrap();
    assert_eq!(nested.kind, NestedMetaKind::Residual);
    assert_eq!(nested.base_node_ids, BTreeSet::from([base_id.clone()]));
    let selected = &nested.outer_scopes[0];
    let scope = PhaseScope {
        phase: Phase::FitCv,
        variant_id: Some(plan.variants[0].variant_id.clone()),
        variant: Some(VariantExecutionSpec::from_plan(&plan.variants[0])),
        fold_id: Some(selected.outer_fold_id.clone()),
        seed_root: Some(11),
    };
    let nested_input = NestedStackingInput {
        meta_node_id: &meta_id,
        inner: &selected.inner,
        parent_fold_set: plan.fold_set.as_ref().expect("outer folds"),
        kind: NestedMetaKind::Residual,
    };
    let mut ctx = RunContext::new(RunId::new("run:nested.residual.inputs").unwrap(), Some(11));
    for fold in &selected.inner.inner_fold_set.folds {
        let ids = fold.validation_sample_ids.clone();
        ctx.prediction_store
            .append(PredictionBlock {
                prediction_id: Some(format!("pred:base:{}", fold.fold_id)),
                producer_node: base_id.clone(),
                producer_port: Some("pred".to_string()),
                partition: PredictionPartition::Validation,
                fold_id: Some(fold.fold_id.clone()),
                sample_ids: ids.clone(),
                values: vec![vec![1.0]; ids.len()].into(),
                target_names: vec!["y".to_string()],
            })
            .unwrap();
        ctx.regression_target_records
            .push(crate::metrics::RegressionTargetRecord {
                producer_node: base_id.clone(),
                producer_port: Some("pred".to_string()),
                variant_id: scope.variant_id.clone(),
                partition: PredictionPartition::Validation,
                fold_id: Some(fold.fold_id.clone()),
                block: RegressionTargetBlock {
                    level: PredictionLevel::Sample,
                    unit_ids: ids.iter().cloned().map(PredictionUnitId::Sample).collect(),
                    values: ids
                        .iter()
                        .map(|sample| vec![sample.as_str()[1..].parse::<f64>().unwrap() * 10.0])
                        .collect(),
                    validity_masks: None,
                    target_names: vec!["y".to_string()],
                },
            });
    }
    let target = nested_residual_targets(
        &plan,
        plan.node_plans.get(&meta_id).unwrap(),
        &ctx,
        &scope,
        Some(&nested_input),
    )
    .unwrap()
    .unwrap();
    let parent = outer
        .folds
        .iter()
        .find(|fold| fold.fold_id == selected.outer_fold_id)
        .unwrap();
    assert_eq!(target.sample_ids, parent.train_sample_ids);
    assert!(target
        .sample_ids
        .iter()
        .all(|sample| !parent.validation_sample_ids.contains(sample)));
    for (sample, row) in target.sample_ids.iter().zip(&target.values) {
        assert_eq!(
            row,
            &vec![sample.as_str()[1..].parse::<f64>().unwrap() * 10.0 - 1.0]
        );
    }
    ctx.regression_target_records.clear();
    assert!(nested_residual_targets(
        &plan,
        plan.node_plans.get(&meta_id).unwrap(),
        &ctx,
        &scope,
        Some(&nested_input),
    )
    .is_err());
}

#[test]
fn nested_stacking_resampled_refit_has_separate_exact_partitioned_oof() {
    use crate::fold::KFoldSpec;
    let samples = (1..=6)
        .map(|i| SampleId::new(format!("s{i}")).unwrap())
        .collect::<Vec<_>>();
    let mut outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("outer", &samples)
    .unwrap();
    outer.folds.pop(); // Two samples have never been validated externally.
    let mut repeated = outer.folds[0].clone();
    repeated.fold_id = FoldId::new("repeat0").unwrap();
    outer.folds.push(repeated); // Two others have multiple external occurrences.
    outer.partition_mode = FoldPartitionMode::Resampled;
    outer.validate().unwrap();
    let ordinary = nested_stacking_test_plan(outer.clone(), false);
    let plan = nested_stacking_test_plan(outer.clone(), true);
    assert_ne!(
        ordinary.graph_fingerprint, plan.graph_fingerprint,
        "explicit refit policy is fingerprinted"
    );
    let nested = nested_stacking_campaign_plan(&plan).unwrap().unwrap();
    for scope in &nested.outer_scopes {
        let parent = outer
            .folds
            .iter()
            .find(|fold| fold.fold_id == scope.outer_fold_id)
            .unwrap();
        scope.inner.validate_for_outer(parent).unwrap();
    }
    let refit = nested.refit_fold_set.unwrap();
    assert_eq!(refit.partition_mode, FoldPartitionMode::Partition);
    assert_eq!(refit.sample_ids, samples);
    let mut seen = BTreeSet::new();
    for fold in &refit.folds {
        assert!(fold.fold_id.as_str().starts_with("stacking.refit.inner."));
        for id in &fold.validation_sample_ids {
            assert!(
                seen.insert(id.clone()),
                "exactly one REFIT OOF contribution per sample"
            );
            assert!(!fold.train_sample_ids.contains(id));
        }
    }
    assert_eq!(seen, samples.into_iter().collect());
    assert_eq!(
        refit,
        nested_stacking_campaign_plan(&plan)
            .unwrap()
            .unwrap()
            .refit_fold_set
            .unwrap()
    );

    let source = NodeId::new("model:base.a").unwrap();
    let edge = plan
        .graph_plan
        .graph
        .edges
        .iter()
        .find(|edge| edge.source.node_id == source)
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:resampled.refit").unwrap(), Some(11));
    for (folds, value) in [(&outer.folds, 100.0), (&refit.folds, 1.0)] {
        for fold in folds {
            ctx.prediction_store
                .append(PredictionBlock {
                    prediction_id: Some(format!("pred:{}", fold.fold_id)),
                    producer_node: source.clone(),
                    producer_port: Some("pred".to_string()),
                    partition: PredictionPartition::Validation,
                    fold_id: Some(fold.fold_id.clone()),
                    sample_ids: fold.validation_sample_ids.clone(),
                    values: vec![vec![value]; fold.validation_sample_ids.len()].into(),
                    target_names: vec!["y".to_string()],
                })
                .unwrap();
        }
    }
    let selected = validate_refit_oof_edge(&plan, edge, &ctx).unwrap().unwrap();
    assert_eq!(selected.len(), refit.folds.len());
    assert!(selected
        .iter()
        .all(|block| block.values.iter().all(|row| row == [1.0])));
    let scope = PhaseScope {
        phase: Phase::Refit,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: Some(11),
    };
    let joined = prediction_input_spec(edge, &scope, &selected, false).unwrap();
    assert_eq!(joined.sample_ids, refit.sample_ids);
    assert_eq!(joined.values, vec![vec![1.0]; refit.sample_ids.len()]);

    let empty = RunContext::new(RunId::new("run:missing.refit.oof").unwrap(), Some(11));
    assert!(
        validate_refit_oof_edge(&plan, edge, &empty).is_err(),
        "no imputed or train predictions accepted"
    );
    // Scope BOTH predictions and target records. Preparation covers samples
    // absent from the resampled evaluation union and must not widen its truth
    // universe (nor contaminate the outer scores with its different values).
    ctx.validation_scoring_fold_ids = Some(
        outer
            .folds
            .iter()
            .map(|fold| fold.fold_id.clone())
            .collect(),
    );
    for block in ctx.prediction_store.blocks() {
        ctx.regression_target_records
            .push(crate::metrics::RegressionTargetRecord {
                producer_node: source.clone(),
                producer_port: Some("pred".to_string()),
                variant_id: None,
                partition: PredictionPartition::Validation,
                fold_id: block.fold_id.clone(),
                block: crate::metrics::RegressionTargetBlock {
                    validity_masks: None,
                    level: crate::policy::PredictionLevel::Sample,
                    unit_ids: block
                        .sample_ids
                        .iter()
                        .cloned()
                        .map(crate::aggregation::PredictionUnitId::Sample)
                        .collect(),
                    values: block.values.clone(),
                    target_names: vec!["y".to_string()],
                },
            });
    }
    ctx.collect_cross_fold_validation_scores(FoldPartitionMode::Resampled)
        .unwrap();
    assert_eq!(ctx.oof_average_blocks.len(), 2);
    assert_eq!(ctx.oof_average_blocks[0].predictions.unit_ids.len(), 4);
    assert_eq!(
        ctx.oof_average_blocks[0].predictions.values,
        vec![vec![100.0]; 4]
    );
    assert_eq!(
        ctx.oof_average_blocks[0].y_true.values,
        vec![vec![100.0]; 4]
    );
    assert_eq!(
        ctx.oof_average_blocks[1].predictions.values,
        ctx.oof_average_blocks[0].predictions.values
    );
    assert_eq!(
        ctx.oof_average_blocks[1]
            .predictions
            .fold_id
            .as_ref()
            .unwrap()
            .as_str(),
        "w_avg"
    );

    // The mean over the training rows reads the outer models only, too.
    let blocks = ctx.prediction_store.blocks().to_vec();
    let targets = ctx.regression_target_records.clone();
    for (mut block, mut record) in blocks.into_iter().zip(targets) {
        block.prediction_id = block.prediction_id.map(|id| format!("{id}:pool"));
        block.partition = PredictionPartition::TrainPool;
        record.partition = PredictionPartition::TrainPool;
        ctx.prediction_store.append(block).unwrap();
        ctx.regression_target_records.push(record);
    }
    ctx.collect_cross_fold_train_scores(&RegressionMetricKind::Rmse.into())
        .unwrap();
    assert!(!ctx.train_ensemble_blocks.is_empty());
    for average in &ctx.train_ensemble_blocks {
        assert_eq!(average.predictions.values, vec![vec![100.0]; 4]);
    }
}

#[test]
fn mixed_selection_uses_inner_scores_and_freezes_the_order_for_refit() {
    let ids = (0..12)
        .map(|i| SampleId::new(format!("s{i}")).unwrap())
        .collect::<Vec<_>>();
    let folds = crate::fold::KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: None,
    }
    .split("outer", &ids)
    .unwrap();
    let mut plan = nested_stacking_test_plan(folds, false);
    let join = NodeId::new("model:meta").unwrap();
    for node in &mut plan.graph_plan.graph.nodes {
        if node.id == join {
            node.metadata.insert(
                "selectors".into(),
                json!([{"branch":"a","select":{"top_k":2},"metric":"r2"}]),
            );
        } else {
            node.metadata.insert("dsl_branch".into(), json!("a"));
        }
    }
    let variant = VariantId::new("v").unwrap();
    let inner = BTreeSet::from([FoldId::new("inner").unwrap()]);
    let score = |producer: &str,
                 fold: &str,
                 partition: &str,
                 value: f64|
     -> RegressionMetricReport {
        serde_json::from_value(json!({"producer_node":producer,"variant_id":"v","partition":partition,"fold_id":fold,"level":"sample","row_count":4,"target_width":1,"metrics":{"r2":value}})).unwrap()
    };
    let mut reports = vec![
        score("model:base.a", "inner", "validation", 0.1),
        score("model:base.b", "inner", "validation", 0.8),
        score("model:base.a", "outer", "validation", 1.0),
        score("model:base.a", "inner", "test", 1.0),
    ];
    let order = rank_mixed_columns(&plan, &join, &reports, &inner, &variant).unwrap();
    assert_eq!(order[0].as_str(), "model:base.b");
    assert_eq!(order[1].as_str(), "model:base.a");
    let mut unranked = plan.clone();
    let metadata = &mut unranked
        .graph_plan
        .graph
        .nodes
        .iter_mut()
        .find(|n| n.id == join)
        .unwrap()
        .metadata;
    metadata.get_mut("selectors").unwrap()[0]["select"] = json!("all");
    metadata.insert("on_missing".into(), json!("warn"));
    let declared = rank_mixed_columns(&unranked, &join, &reports, &inner, &variant).unwrap();
    assert_eq!(declared, [order[1].clone(), order[0].clone()]);
    unranked.graph_plan.graph.edges.reverse();
    let reversed = rank_mixed_columns(&unranked, &join, &reports, &inner, &variant).unwrap();
    assert_eq!(reversed, order);
    // The R2 of one row ranks nothing. An unranked join takes every column and stays valid.
    let mut one_row = reports.clone();
    for report in &mut one_row {
        report.row_count = 1;
        report.metrics = BTreeMap::from([("rmse".to_string(), 1.0)]);
        let reason = crate::metrics::reason::CONSTANT_TRUTH;
        report.undefined_metrics = BTreeMap::from([("r2".to_string(), reason.to_string())]);
    }
    let error = rank_mixed_columns(&plan, &join, &one_row, &inner, &variant)
        .unwrap_err()
        .to_string();
    assert!(error.contains("in the fold `inner`"), "{error}");
    assert_eq!(
        rank_mixed_columns(&unranked, &join, &one_row, &inner, &variant).unwrap(),
        order
    );
    reports.remove(1);
    assert!(rank_mixed_columns(&unranked, &join, &reports, &inner, &variant).is_err());
    assert!(rank_mixed_columns(&plan, &join, &reports, &inner, &variant).is_err());
    let mut ctx = RunContext::new(RunId::new("run:mixed").unwrap(), None);
    let node = plan.node_plans.get_mut(&join).unwrap();
    node.kind = NodeKind::MixedJoin;
    let scope = PhaseScope {
        phase: Phase::Refit,
        variant_id: Some(variant.clone()),
        variant: None,
        fold_id: None,
        seed_root: None,
    };
    let frozen = |ctx: &RunContext| {
        mixed_column_order(
            &plan,
            &plan.node_plans[&join],
            ctx,
            &scope,
            &PhaseScopeResources::default(),
        )
    };
    assert!(frozen(&ctx).is_err());
    ctx.mixed_columns
        .entry(variant)
        .or_default()
        .insert(join.clone(), order.clone());
    ctx.score_collector = reports;
    assert_eq!(frozen(&ctx).unwrap().unwrap(), order);
}

#[test]
fn stacking_coordinates_align_every_delivery_without_repeating_values() {
    use crate::fold::KFoldSpec;
    use StackingDelivery::*;
    let samples: Vec<_> = (0..6)
        .map(|i| SampleId::new(format!("s{i}")).unwrap())
        .collect();
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("outer", &samples)
    .unwrap();
    let mut plan = nested_stacking_test_plan(outer.clone(), false);
    let meta = NodeId::new("model:meta").unwrap();
    let a = "model:base.a";
    let b = "model:base.b";
    for node in &mut plan.graph_plan.graph.nodes {
        if node.id == meta {
            node.metadata
                .insert("stacking_features".into(), json!("ordered_v1"));
            node.metadata.insert(
                "stacking_column_projection".into(),
                json!("binary_second_multiclass_first"),
            );
            node.metadata
                .insert("prediction_source_order".into(), json!([a, b]));
            node.metadata.insert(
                "prediction_source_ports".into(),
                json!({(a):"pred",(b):"pred"}),
            );
            node.metadata
                .insert("stacking_branch_order".into(), json!(["right", "left"]));
        } else {
            node.metadata.insert(
                "dsl_branch".into(),
                json!(if node.id.as_str() == a {
                    "left"
                } else {
                    "right"
                }),
            );
        }
    }
    let nested = nested_stacking_campaign_plan(&plan).unwrap().unwrap();
    let inner = &nested.outer_scopes[0].inner;
    let fold = outer
        .folds
        .iter()
        .find(|f| f.fold_id == inner.parent_outer_fold_id)
        .unwrap();
    let external = [
        SampleId::new("new:1").unwrap(),
        SampleId::new("new:2").unwrap(),
    ];
    let build = |phase: Phase, inputs: &BTreeMap<String, PredictionInputSpec>| {
        let fit_cv = phase == Phase::FitCv;
        let scope = PhaseScope {
            phase,
            variant_id: None,
            variant: None,
            fold_id: fit_cv.then(|| fold.fold_id.clone()),
            seed_root: None,
        };
        let resources = PhaseScopeResources {
            nested_stacking: fit_cv.then_some(NestedStackingInput {
                meta_node_id: &meta,
                inner,
                parent_fold_set: &outer,
                kind: NestedMetaKind::Stacking,
            }),
            ..Default::default()
        };
        stacking_features_for_task(
            &plan,
            &plan.node_plans[&meta],
            inputs,
            &scope,
            &resources,
            Default::default(),
        )
    };
    let deliver = |inputs: &mut BTreeMap<String, PredictionInputSpec>,
                   suffix: &str,
                   partition: PredictionPartition,
                   ids: &[SampleId]| {
        for (producer, width) in [(a, 2), (b, 3)] {
            let mut rows = ids.to_vec();
            if producer == a {
                rows.reverse();
            }
            let spec = PredictionInputSpec {
                producer_node: NodeId::new(producer).unwrap(),
                source_port: "pred".into(),
                target_port: "oof".into(),
                partition: partition.clone(),
                prediction_level: PredictionLevel::Sample,
                fold_id: None,
                fold_ids: Vec::new(),
                unit_ids: Vec::new(),
                sample_ids: rows,
                values: vec![vec![1.0 / width as f64; width]; ids.len()].into(),
                feature_validity_masks: None,
                source_presence: None,
                prediction_width: width,
                target_names: (0..width).map(|i| i.to_string()).collect(),
            };
            inputs.insert(format!("{producer}.pred{suffix}"), spec);
        }
    };
    let mut fit = BTreeMap::new();
    deliver(
        &mut fit,
        "",
        PredictionPartition::Validation,
        &fold.train_sample_ids,
    );
    assert!(build(Phase::FitCv, &fit)
        .unwrap_err()
        .to_string()
        .contains("outer validation"));
    deliver(
        &mut fit,
        ":outer",
        PredictionPartition::Validation,
        &fold.validation_sample_ids,
    );
    deliver(&mut fit, ":test", PredictionPartition::Test, &external);
    let coordinates = build(Phase::FitCv, &fit).unwrap();
    let groups = stacking_deliveries(&meta, &Phase::FitCv, &fit).unwrap();
    let dense = dense_stacking_matrix(&meta, Oof, &groups[&Oof], &fold.train_sample_ids).unwrap();
    assert_eq!((dense.rows, dense.cols), (4, 5));
    assert!(dense_stacking_matrix(&meta, Refit, &groups[&Oof], &fold.train_sample_ids).is_err());
    let mut masked = fit.clone();
    for spec in masked.values_mut() {
        spec.feature_validity_masks =
            Some(vec![vec![true; spec.prediction_width]; spec.values.len()]);
        spec.source_presence = Some(vec![true; spec.values.len()]);
    }
    let groups = stacking_deliveries(&meta, &Phase::FitCv, &masked).unwrap();
    assert!(
        dense_stacking_matrix(&meta, Oof, &groups[&Oof], &fold.train_sample_ids)
            .unwrap_err()
            .to_string()
            .contains("masked")
    );

    for (delivery, suffix, count) in [(Oof, "", 4), (Outer, ":outer", 2), (Test, ":test", 2)] {
        assert_eq!(
            json!(coordinates[&delivery]),
            json!([
                {"key":format!("{b}.pred{suffix}"), "column":0},
                {"key":format!("{a}.pred{suffix}"), "column":1, "row_indices":(0..count).rev().collect::<Vec<_>>()}
            ])
        );
    }
    let mut altered = fit.clone();
    altered
        .get_mut(&format!("{a}.pred:outer"))
        .unwrap()
        .target_names
        .reverse();
    assert!(build(Phase::FitCv, &altered)
        .unwrap_err()
        .to_string()
        .contains("schema"));
    let mut missing = fit.clone();
    missing.remove(&format!("{a}.pred:test"));
    assert!(build(Phase::FitCv, &missing)
        .unwrap_err()
        .to_string()
        .contains("source set"));
    deliver(
        &mut fit,
        "",
        PredictionPartition::Validation,
        &fold.validation_sample_ids,
    );
    assert!(build(Phase::FitCv, &fit)
        .unwrap_err()
        .to_string()
        .contains("scheduled sample set"));

    let mut refit = BTreeMap::new();
    deliver(&mut refit, "", PredictionPartition::Validation, &samples);
    deliver(&mut refit, ":refit", PredictionPartition::Test, &external);
    assert_eq!(
        build(Phase::Refit, &refit).unwrap()[&Refit][0].key,
        format!("{b}.pred:refit")
    );
    deliver(
        &mut refit,
        ":refit",
        PredictionPartition::Test,
        &samples[..2],
    );
    assert!(build(Phase::Refit, &refit)
        .unwrap_err()
        .to_string()
        .contains("overlaps"));

    let mut predict = BTreeMap::new();
    deliver(
        &mut predict,
        ":predict",
        PredictionPartition::Final,
        &external,
    );
    let features = build(Phase::Predict, &predict).unwrap();
    assert_eq!(
        json!(features),
        json!({"predict":[
            {"key":format!("{b}.pred:predict"),"column":0},
            {"key":format!("{a}.pred:predict"),"column":1,"row_indices":[1,0]}
        ]})
    );
    deliver(
        &mut predict,
        ":predict",
        PredictionPartition::Train,
        &external,
    );
    assert!(build(Phase::Predict, &predict)
        .unwrap_err()
        .to_string()
        .contains("final prediction"));
    deliver(
        &mut predict,
        ":future",
        PredictionPartition::Final,
        &external,
    );
    assert!(build(Phase::Predict, &predict)
        .unwrap_err()
        .to_string()
        .contains("unsupported suffix"));
}

#[test]
fn dense_stacking_preserves_producer_order_and_sample_identity() {
    fn sample_ids() -> Vec<SampleId> {
        vec![
            SampleId::new("sample:1").unwrap(),
            SampleId::new("sample:2").unwrap(),
        ]
    }

    fn prediction(producer: &str, values: Vec<Vec<f64>>) -> PredictionInputSpec {
        PredictionInputSpec {
            producer_node: NodeId::new(producer).unwrap(),
            source_port: "oof".to_string(),
            target_port: "oof".to_string(),
            partition: PredictionPartition::Validation,
            prediction_level: PredictionLevel::Sample,
            fold_id: None,
            fold_ids: Vec::new(),
            unit_ids: sample_ids()
                .into_iter()
                .map(PredictionUnitId::Sample)
                .collect(),
            sample_ids: sample_ids(),
            values: values.into(),
            feature_validity_masks: None,
            source_presence: None,
            prediction_width: 1,
            target_names: vec!["y".to_string()],
        }
    }

    let node = NodeId::new("model:meta").unwrap();
    let a = prediction("model:a", vec![vec![10.0], vec![20.0]]);
    let z = prediction("model:z", vec![vec![30.0], vec![40.0]]);
    let matrix = |a: &PredictionInputSpec| {
        let inputs = BTreeMap::from([("model:z.oof", &z), ("model:a.oof", a)]);
        dense_stacking_matrix(&node, StackingDelivery::Oof, &inputs, &sample_ids())
    };
    let aligned = matrix(&a).unwrap();
    assert_eq!(aligned.rows, 2);
    assert_eq!(aligned.cols, 2);
    assert_eq!(aligned.values, vec![10.0, 30.0, 20.0, 40.0]);

    let mut masked = a.clone();
    masked.values[1][0] = 0.0;
    masked.feature_validity_masks = Some(vec![vec![true], vec![false]]);
    masked.source_presence = Some(vec![true, false]);
    assert!(matrix(&masked).unwrap_err().to_string().contains("masked"));

    // Both refit deliveries coexist. Only the Test delivery is sent to the
    // refitted predictor. Its row order may differ between base predictors.
    let mut held_a = a.clone();
    let mut held_z = z.clone();
    for source in [&mut held_a, &mut held_z] {
        source.partition = PredictionPartition::Test;
        source.sample_ids = ["h2", "h1"].map(|s| SampleId::new(s).unwrap()).to_vec();
        source.unit_ids = source
            .sample_ids
            .iter()
            .cloned()
            .map(PredictionUnitId::Sample)
            .collect();
    }
    held_a.values = vec![vec![1.0], vec![2.0]].into();
    held_z.values = vec![vec![4.0], vec![3.0]].into();
    held_z.sample_ids.reverse();
    held_z.unit_ids.reverse();
    let inputs = BTreeMap::from([
        ("model:a.oof".to_owned(), a.clone()),
        ("model:z.oof".to_owned(), z.clone()),
        ("model:a.oof:refit".to_owned(), held_a),
        ("model:z.oof:refit".to_owned(), held_z),
    ]);
    let groups = stacking_deliveries(&node, &Phase::Refit, &inputs).unwrap();
    let refit = &groups[&StackingDelivery::Refit];
    let ids = &refit.values().next().unwrap().sample_ids;
    let matrix_test = dense_stacking_matrix(&node, StackingDelivery::Refit, refit, ids).unwrap();
    assert_eq!(matrix_test.values, vec![1.0, 3.0, 2.0, 4.0]);

    // A bare ID swap contradicts the supplied unit identities.
    let mut permuted = a;
    permuted.sample_ids.reverse();
    assert!(matrix(&permuted).is_err());
    // A consistent permutation is valid and must preserve coefficients.
    permuted.unit_ids.reverse();
    permuted.values = permuted.values.at((0..permuted.values.len()).rev());
    assert_eq!(matrix(&permuted).unwrap(), aligned);
    permuted.sample_ids[1] = SampleId::new("foreign").unwrap();
    permuted.unit_ids[1] = PredictionUnitId::Sample(permuted.sample_ids[1].clone());
    assert!(matrix(&permuted).is_err());
}
