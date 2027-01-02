use super::*;
use crate::plan::prune_plan_to_active;

// ===========================================================================================
// C Phase 4 (EXECUTION) — native operator-level generators: prune_plan_to_active +
// select_best_operator_variant_by_cv. The union is a STACKING graph
// (`filter -> choice_i(transform -> model) -> merge:gen (oof) -> model:meta`); operator `_or_` is
// SELECT, so each candidate is the union PRUNED to one choice (merge + meta + sibling choices
// elided) and scored on its own pruned plan. The winner = the lower-RMSE choice.
// ===========================================================================================

/// Scores a model node by `node_id` -> RMSE offset: `model:choice0__pls` predicts y_true exactly
/// (offset 0 -> RMSE 0, the winner), `model:choice1__ridge` predicts y_true + 1 (offset 1). Mirrors
/// `VariantScoringController` but keys the offset off the operator-choice's model NODE rather than a
/// param override, which is how operator `_or_` distinguishes choices.
struct OperatorScoringController {
    id: ControllerId,
    handle: u64,
    offsets: BTreeMap<NodeId, f64>,
}

impl OperatorScoringController {
    fn fold_sample(task: &NodeTask) -> Option<(SampleId, f64)> {
        match task.fold_id.as_ref()?.as_str() {
            "fold:0" => Some((SampleId::new("s1").unwrap(), 1.0)),
            "fold:1" => Some((SampleId::new("s2").unwrap(), 2.0)),
            _ => None,
        }
    }
}

impl RuntimeController for OperatorScoringController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let output = HandleRef {
            handle: self.handle,
            kind: HandleKind::Prediction,
            owner_controller: self.id.clone(),
        };
        let mut predictions = Vec::new();
        let mut regression_targets = Vec::new();
        if let Some((sample_id, y_true)) = Self::fold_sample(task) {
            let offset = self
                .offsets
                .get(&task.node_plan.node_id)
                .copied()
                .unwrap_or(0.0);
            predictions.push(PredictionBlock {
                prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: task.fold_id.clone(),
                sample_ids: vec![sample_id.clone()],
                values: vec![vec![y_true + offset]].into(),
                target_names: vec!["y".to_string()],
            });
            regression_targets.push(crate::metrics::RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                unit_ids: vec![crate::aggregation::PredictionUnitId::Sample(sample_id)],
                values: vec![vec![y_true]].into(),
                target_names: vec!["y".to_string()],
            });
        }
        let variant_label = task
            .variant_id
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_else(|| "base".to_string());
        let fold_label = task
            .fold_id
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_else(|| "nofold".to_string());
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: Vec::new(),
            consumed_data_views: std::collections::BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([("oof".to_string(), output)]),
            predictions,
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
                record_id: LineageId::new(format!(
                    "lineage:{}:{:?}:{variant_label}:{fold_label}",
                    task.node_plan.node_id, task.phase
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

/// Build the operator-SELECT UNION fixture: a hand-built STACKING graph mirroring the parity DSL —
/// `filter:y_outlier` (shared prefix) feeds two operator choices, each `transform -> model`, whose
/// models fan into `merge:gen` (OOF) -> `model:meta` — plus the matching `OperatorVariantModel`
/// (one `active_subsequence`-only choice per sub-sequence). The plan validates as a full union; the
/// model's active_nodes name exactly each choice's `{transform, model}`.
fn operator_select_union() -> (ExecutionPlan, OperatorVariantModel) {
    let filter = "filter:y_outlier";
    let (t0, m0) = ("transform:choice0__snv", "model:choice0__pls");
    let (t1, m1) = ("transform:choice1__msc", "model:choice1__ridge");
    let merge = "merge:gen";
    let meta = "model:meta";

    let data_edge = |source: &str, sport: &str, target: &str| EdgeSpec {
        source: PortRef {
            node_id: NodeId::new(source).unwrap(),
            port_name: sport.to_string(),
        },
        target: PortRef {
            node_id: NodeId::new(target).unwrap(),
            port_name: "x".to_string(),
        },
        contract: EdgeContract {
            requires_oof: false,
            requires_fold_alignment: false,
            ..EdgeContract::new(PortKind::Data, None)
        },
    };
    let oof_edge = |source: &str, target_port: &str| EdgeSpec {
        source: PortRef {
            node_id: NodeId::new(source).unwrap(),
            port_name: "oof".to_string(),
        },
        target: PortRef {
            node_id: NodeId::new(merge).unwrap(),
            port_name: target_port.to_string(),
        },
        contract: EdgeContract {
            requires_oof: true,
            requires_fold_alignment: false,
            ..EdgeContract::new(PortKind::Prediction, None)
        },
    };

    let graph = GraphSpec {
        id: "g:operator.select".to_string(),
        interface: GraphInterface::default(),
        nodes: vec![
            node(
                filter,
                NodeKind::Exclude,
                vec![port("x", PortKind::Data)],
                vec![port("x", PortKind::Data)],
            ),
            node(
                t0,
                NodeKind::Transform,
                vec![port("x", PortKind::Data)],
                vec![port("x", PortKind::Data)],
            ),
            node(
                m0,
                NodeKind::Model,
                vec![port("x", PortKind::Data)],
                vec![port("oof", PortKind::Prediction)],
            ),
            node(
                t1,
                NodeKind::Transform,
                vec![port("x", PortKind::Data)],
                vec![port("x", PortKind::Data)],
            ),
            node(
                m1,
                NodeKind::Model,
                vec![port("x", PortKind::Data)],
                vec![port("oof", PortKind::Prediction)],
            ),
            node(
                merge,
                NodeKind::PredictionJoin,
                vec![
                    port("c0", PortKind::Prediction),
                    port("c1", PortKind::Prediction),
                ],
                vec![port("x", PortKind::Data)],
            ),
            node(
                meta,
                NodeKind::Model,
                vec![port("x", PortKind::Data)],
                vec![port("oof", PortKind::Prediction)],
            ),
        ],
        edges: vec![
            data_edge(filter, "x", t0),
            data_edge(t0, "x", m0),
            data_edge(filter, "x", t1),
            data_edge(t1, "x", m1),
            oof_edge(m0, "c0"),
            oof_edge(m1, "c1"),
            data_edge(merge, "x", meta),
        ],
        search_space_fingerprint: None,
        metadata: BTreeMap::new(),
    };

    let campaign = CampaignSpec {
        inner_cv: None,
        id: "campaign:operator.select".to_string(),
        root_seed: Some(7),
        leakage_policy: Default::default(),
        aggregation_policy: Default::default(),
        split_invocation: Some(SplitInvocation {
            split_record: None,
            refit_scope: Default::default(),
            id: "split:outer".to_string(),
            controller_id: None,
            leakage_policy: Default::default(),
            params: BTreeMap::new(),
            fold_set: Some(two_fold_set().into()),
        }),
        generation: Default::default(),
        shape_plans: BTreeMap::new(),
        data_bindings: BTreeMap::new(),
        branch_view_plans: Vec::new(),
        metadata: BTreeMap::new(),
    };

    let plan = build_execution_plan(
        "plan:operator.select",
        graph,
        campaign,
        &operator_select_manifests(),
    )
    .unwrap();

    let active_nodes = BTreeMap::from([
        (
            "choice0".to_string(),
            BTreeSet::from([NodeId::new(t0).unwrap(), NodeId::new(m0).unwrap()]),
        ),
        (
            "choice1".to_string(),
            BTreeSet::from([NodeId::new(t1).unwrap(), NodeId::new(m1).unwrap()]),
        ),
    ]);
    let model = OperatorVariantModel {
        generator_id: NodeId::new("generator:preproc_model").unwrap(),
        dimension: GenerationDimension {
            name: "generator:preproc_model.operators".to_string(),
            choices: vec![
                GenerationChoice {
                    label: "choice0".to_string(),
                    value: json!("choice0"),
                    param_overrides: Vec::new(),
                    active_subsequence: Some("choice0".to_string()),
                },
                GenerationChoice {
                    label: "choice1".to_string(),
                    value: json!("choice1"),
                    param_overrides: Vec::new(),
                    active_subsequence: Some("choice1".to_string()),
                },
            ],
        },
        active_nodes,
        variant_labels: BTreeMap::new(),
    };
    model.validate().unwrap();
    (plan, model)
}

fn operator_select_manifests() -> crate::controller::ControllerRegistry {
    let mut manifests = crate::controller::ControllerRegistry::new();
    manifests
        .register(controller_manifest(
            "controller:transform",
            NodeKind::Transform,
        ))
        .unwrap();
    manifests
        .register(controller_manifest("controller:model", NodeKind::Model))
        .unwrap();
    // The shared-prefix filter and the stacking merge get their own manifests so the union plan
    // validates (the OOF edge target must declare consumes_oof_predictions).
    let mut filter_manifest = controller_manifest("controller:filter", NodeKind::Exclude);
    filter_manifest.supported_phases = BTreeSet::from([Phase::FitCv, Phase::Refit, Phase::Predict]);
    manifests.register(filter_manifest).unwrap();
    let mut merge_manifest = controller_manifest("controller:merge", NodeKind::PredictionJoin);
    merge_manifest
        .capabilities
        .insert(ControllerCapability::EmitsPredictions);
    merge_manifest
        .capabilities
        .insert(ControllerCapability::ConsumesOofPredictions);
    merge_manifest.supported_phases = BTreeSet::from([Phase::FitCv, Phase::Refit, Phase::Predict]);
    manifests.register(merge_manifest).unwrap();
    manifests
}

fn operator_select_controllers() -> RuntimeControllerRegistry {
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:filter").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 2,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(OperatorScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 3,
            offsets: BTreeMap::from([
                (NodeId::new("model:choice0__pls").unwrap(), 0.0),
                (NodeId::new("model:choice1__ridge").unwrap(), 1.0),
            ]),
        }))
        .unwrap();
    controllers
}

/// Re-enumerate the model's variants and return `(variant, active_nodes, all_choice_nodes)` for the
/// choice whose `active_subsequence` matches `choice_key`.
fn operator_variant_for_choice<'a>(
    model: &'a OperatorVariantModel,
    choice_key: &str,
) -> (VariantPlan, &'a BTreeSet<NodeId>, BTreeSet<NodeId>) {
    let variants = enumerate_variants(&model.generation_spec(), Some(7)).unwrap();
    let variant = variants
        .into_iter()
        .find(|variant| {
            variant
                .choices
                .get(&model.dimension.name)
                .and_then(|choice| choice.active_subsequence.as_deref())
                == Some(choice_key)
        })
        .unwrap();
    let active_nodes = model.active_nodes.get(choice_key).unwrap();
    let all_choice_nodes = model
        .active_nodes
        .values()
        .flatten()
        .cloned()
        .collect::<BTreeSet<_>>();
    (variant, active_nodes, all_choice_nodes)
}

#[test]
fn prune_plan_to_active_elides_merge_meta_and_sibling_choices() {
    // Pruning correctness: each pruned candidate's node_plans keys == shared_prefix ∪
    // active_nodes[choice]; merge:gen + model:meta + the sibling choice are ELIDED (absent); every
    // surviving edge has both endpoints in keep.
    let (plan, model) = operator_select_union();
    let (variant, active_nodes, all_choice_nodes) = operator_variant_for_choice(&model, "choice0");

    let pruned = prune_plan_to_active(&plan, active_nodes, &all_choice_nodes, &variant).unwrap();

    let filter = NodeId::new("filter:y_outlier").unwrap();
    let t0 = NodeId::new("transform:choice0__snv").unwrap();
    let m0 = NodeId::new("model:choice0__pls").unwrap();
    let expected_keep: BTreeSet<NodeId> = BTreeSet::from([filter.clone(), t0.clone(), m0.clone()]);

    let keep: BTreeSet<NodeId> = pruned.node_plans.keys().cloned().collect();
    assert_eq!(
        keep, expected_keep,
        "kept set must be shared_prefix (filter) ∪ active_nodes[choice0] (transform+model)"
    );
    // The graph nodes mirror the node_plans exactly.
    let graph_nodes: BTreeSet<NodeId> = pruned
        .graph_plan
        .graph
        .nodes
        .iter()
        .map(|node| node.id.clone())
        .collect();
    assert_eq!(graph_nodes, expected_keep);

    // The stacking merge + meta-model + the sibling choice are ELIDED.
    for elided in [
        "merge:gen",
        "model:meta",
        "transform:choice1__msc",
        "model:choice1__ridge",
    ] {
        let id = NodeId::new(elided).unwrap();
        assert!(
            !pruned.node_plans.contains_key(&id),
            "`{elided}` must be elided from the pruned SELECT candidate"
        );
    }

    // Surviving edges only within keep — no dangling edge into the elided merge.
    for edge in &pruned.graph_plan.graph.edges {
        assert!(
            keep.contains(&edge.source.node_id) && keep.contains(&edge.target.node_id),
            "edge {} -> {} escapes the kept set",
            edge.source.node_id,
            edge.target.node_id
        );
    }
    // No surviving edge targets the elided merge.
    assert!(
        !pruned
            .graph_plan
            .graph
            .edges
            .iter()
            .any(|edge| edge.target.node_id.as_str() == "merge:gen"),
        "no OOF edge into the elided merge may survive"
    );
    // The chosen model's rebuilt input_nodes point at the chosen transform only (the scheduler reads
    // this; a stale union entry would reintroduce an inactive edge).
    assert_eq!(pruned.node_plans[&m0].input_nodes, vec![t0.clone()]);
    assert_eq!(pruned.node_plans[&t0].input_nodes, vec![filter.clone()]);
    assert_eq!(pruned.variants, vec![variant]);
    pruned.validate().unwrap();
}

#[test]
fn prune_plan_to_active_is_deterministic() {
    // Determinism: two prunes of the same choice are byte-identical.
    let (plan, model) = operator_select_union();
    let (variant, active_nodes, all_choice_nodes) = operator_variant_for_choice(&model, "choice1");
    let left = prune_plan_to_active(&plan, active_nodes, &all_choice_nodes, &variant).unwrap();
    let right = prune_plan_to_active(&plan, active_nodes, &all_choice_nodes, &variant).unwrap();
    assert_eq!(
        serde_json::to_string(&left).unwrap(),
        serde_json::to_string(&right).unwrap(),
        "two prunes of the same choice must be byte-identical"
    );
}

#[test]
fn validate_active_inputs_rejects_a_dangling_prune() {
    // A deliberately-dangling prune: keep the model but DROP its feeding transform from the active
    // set, so the model's required `x` input port has zero surviving sources. P4-1 must reject it.
    let (plan, model) = operator_select_union();
    let (variant, _active_nodes, all_choice_nodes) = operator_variant_for_choice(&model, "choice0");
    // active = model only (transform omitted) -> model:choice0__pls.x dangles.
    let dangling_active = BTreeSet::from([NodeId::new("model:choice0__pls").unwrap()]);
    let error = prune_plan_to_active(&plan, &dangling_active, &all_choice_nodes, &variant)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("dangling") || error.contains("zero surviving sources"),
        "P4-1 must reject a dangling prune: {error}"
    );
}

#[test]
fn operator_selection_validates_the_union_once() {
    let (plan, model) = operator_select_union();
    let mut nodes = plan.node_plans.len();
    crate::plan::VALIDATED_NODES.set(0);
    select_best_operator_variant_outcome_by_cv(
        &plan,
        &model,
        &RunId::new("run:operator.select").unwrap(),
        Some(7),
        crate::metrics::RegressionMetricKind::Rmse,
        |candidate, _| {
            nodes += candidate.node_plans.len();
            Ok(())
        },
    )
    .unwrap();
    // One validation of the union and one of each pruned graph.
    assert_eq!(crate::plan::VALIDATED_NODES.get(), nodes);
}

#[test]
fn select_best_operator_variant_runs_both_pruned_candidates_and_picks_winner() {
    use crate::metrics::RegressionMetricKind;

    // (1) A 2-variant operator `_or_` runs BOTH pruned SELECT candidates; the winner is the
    // lower-RMSE choice (choice0, offset 0); both Validation reports are present and variant-tagged;
    // and the winner refits on its pruned plan (see the dedicated pruning/CLI tests for refit).
    let (plan, model) = operator_select_union();
    let controllers = operator_select_controllers();
    let run_id = RunId::new("run:operator.select").unwrap();

    let selected = select_best_operator_variant_outcome_by_cv(
        &plan,
        &model,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |pruned_plan, ctx| {
            // The candidate is the PRUNED plan, not the union: the merge + meta + sibling choice are
            // gone, so exactly one terminal producer remains.
            assert!(
                !pruned_plan
                    .node_plans
                    .contains_key(&NodeId::new("merge:gen").unwrap()),
                "the scored plan must be the pruned candidate, not the stacking union"
            );
            SequentialScheduler
                .execute_campaign_phase(pruned_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap();

    let outcome = selected.expect("operator scoring is on (targets emitted)");
    let ranking = &outcome.decision.ranked_candidates;
    assert_eq!(ranking.len(), 2);
    assert_eq!(ranking[0].rank, 1);
    assert_eq!(ranking[1].rank, 2);
    let selection = outcome.selection;
    // The winner is choice0 (RMSE 0) — recover its variant id from the model's enumeration.
    let (winner_variant, _, _) = operator_variant_for_choice(&model, "choice0");
    assert_eq!(selection.selected_variant_id, winner_variant.variant_id);
    assert_eq!(
        ranking[0].candidate_id,
        winner_variant.variant_id.to_string()
    );

    // Both choices' Validation reports are present and tagged with their own variant ids.
    let scored: BTreeSet<VariantId> = selection
        .validation_reports
        .iter()
        .filter_map(|report| report.variant_id.clone())
        .collect();
    let expected: BTreeSet<VariantId> = enumerate_variants(&model.generation_spec(), Some(7))
        .unwrap()
        .into_iter()
        .map(|variant| variant.variant_id)
        .collect();
    assert_eq!(
        scored, expected,
        "every operator choice must be scored+tagged"
    );
    assert!(
        selection
            .validation_reports
            .iter()
            .all(|report| report.partition == PredictionPartition::Validation),
        "operator-SELECT retains only Validation (OOF) reports"
    );
}

#[test]
fn bound_operator_union_filters_every_candidate_by_declared_source_and_port() {
    let spec: crate::PipelineDslSpec = serde_json::from_value(json!({
        "id": "family:operator-union",
        "metadata": {"by_source_source_order": ["spectra"]},
        "steps": [{"kind": "generator", "id": "generator:choices", "mode": "or", "pick": 1,
            "branches": [
                {"id": "pls", "steps": [{"kind": "model", "id": "model:pls",
                    "operator": {"class": "PLS"}, "metadata": {"source_index": 0}}]},
                {"id": "ridge", "steps": [{"kind": "model", "id": "model:ridge",
                    "operator": {"class": "Ridge"}, "metadata": {"source_index": 0}}]}
            ]}]
    }))
    .unwrap();
    let mut graph =
        crate::compile_pipeline_dsl_with_controller_registry(&spec, &operator_select_manifests())
            .unwrap();
    graph.metadata.insert(
        "training_operator_source_dsl".into(),
        serde_json::to_value(&spec).unwrap(),
    );
    let models = crate::compile_operator_variant_models(&spec).unwrap();
    let producers = graph
        .nodes
        .iter()
        .filter(|node| node.kind == NodeKind::Model)
        .map(|node| node.id.clone())
        .collect::<Vec<_>>();
    assert_eq!(producers.len(), 2);
    let output = crate::training::TrainingOutputRequest {
        output_id: "output:source_0".into(),
        node_id: producers[0].clone(),
        port_name: None,
        prediction_level: PredictionLevel::Sample,
        unit_level: Some(crate::relation::EntityUnitLevel::PhysicalSample),
        prediction_kind: crate::training::PredictionKind::RegressionPoint,
        target_names: vec!["y".into()],
        target_units: vec![None],
        class_labels: vec![vec![]],
        output_order: crate::training::OutputOrder::TargetOrder,
        target_space: "raw".into(),
    }
    .resolve(&graph)
    .unwrap();
    let kinds = training_score_kinds(&graph, std::slice::from_ref(&output));
    let mut multiple_ports = graph.clone();
    multiple_ports
        .nodes
        .iter_mut()
        .find(|node| node.id == output.node_id)
        .unwrap()
        .ports
        .outputs
        .push(port("auxiliary", PortKind::Prediction));
    let explicit = training_score_kinds(&multiple_ports, std::slice::from_ref(&output));
    assert!(!explicit
        .outputs
        .contains_key(&(output.node_id.clone(), None)));
    assert!(explicit
        .outputs
        .contains_key(&(output.node_id.clone(), Some(output.port_name.clone()))));
    for kind in [
        crate::training::PredictionKind::ClassProbability,
        crate::training::PredictionKind::DecisionScore,
    ] {
        let mut unsupported = output.clone();
        unsupported.prediction_kind = kind;
        assert!(training_score_kinds(&graph, &[unsupported])
            .outputs
            .is_empty());
    }
    for producer in &producers {
        assert_eq!(
            kinds
                .outputs
                .get(&(producer.clone(), Some(output.port_name.clone()))),
            Some(&crate::training::PredictionKind::RegressionPoint)
        );
        assert_eq!(
            kinds.outputs.get(&(producer.clone(), None)),
            Some(&crate::training::PredictionKind::RegressionPoint)
        );
        assert!(!kinds
            .outputs
            .contains_key(&(producer.clone(), Some("other".into()))));
    }
    let (base, _) = operator_select_union();
    let plan = build_execution_plan(
        "plan:family.union",
        graph.clone(),
        base.campaign,
        &operator_select_manifests(),
    )
    .unwrap();
    crate::training::training_operator_union_plan(&plan)
        .unwrap()
        .unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    // Reuse the existing operator fixture's exact 0/1 residuals and controller.
    controllers
        .register(Box::new(OperatorScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 3,
            offsets: producers.iter().cloned().zip([0.0, 1.0]).collect(),
        }))
        .unwrap();
    let outcome = select_best_operator_variant_outcome_by_cv(
        &plan,
        &models[0],
        &RunId::new("run:family.union").unwrap(),
        Some(7),
        RegressionMetricKind::Rmse,
        |pruned, ctx| {
            ctx.training_score_kinds = kinds.clone();
            SequentialScheduler.execute_campaign_phase(pruned, &controllers, ctx, Phase::FitCv)?;
            assert!(
                ctx.score_collector.iter().all(|report| {
                    report.metrics.contains_key("accuracy") && report.metrics.contains_key("rmse")
                }),
                "calculation reports stay generic before report retention"
            );
            Ok(())
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(outcome.decision.selected_score.to_bits(), 0.0_f64.to_bits());
    let seen = outcome
        .selection
        .validation_reports
        .iter()
        .map(|report| {
            assert_eq!(
                report.producer_port.as_deref(),
                Some(output.port_name.as_str())
            );
            // Each fold validates one row, so only the pooled reports have an R2.
            let pooled = matches!(report.fold_id.as_ref().unwrap().as_str(), "avg" | "w_avg");
            let expected = [
                "mae", "mae:y", "mse", "mse:y", "r2", "r2:y", "rmse", "rmse:y",
            ]
            .into_iter()
            .filter(|name| pooled || !name.starts_with("r2"))
            .collect::<Vec<_>>();
            assert_eq!(
                report
                    .metrics
                    .keys()
                    .map(String::as_str)
                    .collect::<Vec<_>>(),
                expected
            );
            report.producer_node.clone()
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(seen, producers.into_iter().collect());
}

/// Phase 5: when the operator model carries `variant_labels`, `select_best_operator_variant_by_cv`
/// STAMPS each choice's content fingerprint on EVERY validation report — the WINNER's and the
/// losers' — keyed by the choice the report belongs to (resolved the SAME way `variant_id` is). This
/// is the cross-language mapping the nirs4all host relies on (report -> operator-choice config).
#[test]
fn select_best_operator_variant_stamps_variant_label_on_winner_and_loser_reports() {
    use crate::metrics::RegressionMetricKind;

    let (plan, mut model) = operator_select_union();
    // Inject two distinct, valid 64-hex content fingerprints (the derivation is contract-tested in
    // dag-ml-core's dsl tests; here we assert PROPAGATION onto the reports).
    let choice0_label = "a".repeat(64);
    let choice1_label = "b".repeat(64);
    model.variant_labels = BTreeMap::from([
        ("choice0".to_string(), choice0_label.clone()),
        ("choice1".to_string(), choice1_label.clone()),
    ]);
    model.validate().unwrap();
    let controllers = operator_select_controllers();
    let run_id = RunId::new("run:operator.label").unwrap();

    let selection = select_best_operator_variant_by_cv(
        &plan,
        &model,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |pruned_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase(pruned_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap()
    .expect("operator scoring is on");

    // The winner is choice0 (RMSE 0).
    let (winner_variant, _, _) = operator_variant_for_choice(&model, "choice0");
    let (loser_variant, _, _) = operator_variant_for_choice(&model, "choice1");

    // Every report carries the label of the choice its variant belongs to (winner AND loser).
    let mut saw_winner_label = false;
    let mut saw_loser_label = false;
    for report in &selection.validation_reports {
        let variant_id = report.variant_id.as_ref().unwrap();
        let expected = if variant_id == &winner_variant.variant_id {
            saw_winner_label = true;
            &choice0_label
        } else if variant_id == &loser_variant.variant_id {
            saw_loser_label = true;
            &choice1_label
        } else {
            panic!("unexpected variant id {variant_id}");
        };
        assert_eq!(
            report.variant_label.as_ref(),
            Some(expected),
            "each report must carry its own choice's variant_label"
        );
    }
    assert!(
        saw_winner_label,
        "the WINNER report must carry variant_label, not just the losers"
    );
    assert!(saw_loser_label, "the loser report must carry variant_label");
}

/// operator-SELECT additively surfaces EACH variant's per-fold VALIDATION (OOF) PREDICTIONS (not just
/// the scalar reports), each re-tagged with the variant's id + content fingerprint, so a host can fill
/// a non-selected variant's per-sample prediction rows. The blocks are the variant's OWN validation
/// predictions (re-tagged by variant id — no cross-variant mixing), are `Validation`-only, and pair
/// with their id-matched y_true — the leakage-safe contract.
#[test]
fn select_best_operator_variant_surfaces_per_variant_validation_predictions() {
    use crate::metrics::RegressionMetricKind;

    let (plan, mut model) = operator_select_union();
    let choice0_label = "a".repeat(64);
    let choice1_label = "b".repeat(64);
    model.variant_labels = BTreeMap::from([
        ("choice0".to_string(), choice0_label.clone()),
        ("choice1".to_string(), choice1_label.clone()),
    ]);
    model.validate().unwrap();
    let controllers = operator_select_controllers();
    let run_id = RunId::new("run:operator.predictions").unwrap();

    let selection = select_best_operator_variant_by_cv(
        &plan,
        &model,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |pruned_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase(pruned_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap()
    .expect("operator scoring is on");

    let (winner_variant, _, _) = operator_variant_for_choice(&model, "choice0");
    let (loser_variant, _, _) = operator_variant_for_choice(&model, "choice1");

    // Both variants surface captured validation predictions, each tagged with its OWN id + label.
    let captured: BTreeSet<VariantId> = selection
        .variant_validation_predictions
        .iter()
        .map(|captured| captured.variant_id.clone())
        .collect();
    assert_eq!(
        captured,
        BTreeSet::from([
            winner_variant.variant_id.clone(),
            loser_variant.variant_id.clone()
        ]),
        "every operator choice must surface its captured validation predictions"
    );

    for captured in &selection.variant_validation_predictions {
        let expected_label = if captured.variant_id == winner_variant.variant_id {
            &choice0_label
        } else {
            &choice1_label
        };
        assert_eq!(
            captured.variant_label.as_ref(),
            Some(expected_label),
            "captured predictions carry the variant's own content fingerprint"
        );
        // Every captured block is a Validation (OOF) block — never Final/Test/refit (the transient run
        // is FIT_CV-only), the leakage-safe contract.
        assert!(
            !captured.predictions.is_empty(),
            "the variant's per-fold validation blocks are captured"
        );
        assert!(
            captured
                .predictions
                .iter()
                .all(|block| block.partition == PredictionPartition::Validation),
            "only Validation (OOF) predictions are surfaced — no refit/train/test"
        );
        // Each prediction block is paired POSITION-FOR-POSITION with an id-matched y_true block.
        assert_eq!(
            captured.predictions.len(),
            captured.regression_targets.len(),
            "every captured prediction block has its paired y_true"
        );
        for (block, target) in captured
            .predictions
            .iter()
            .zip(captured.regression_targets.iter())
        {
            let pred_ids: BTreeSet<_> = block.sample_ids.iter().cloned().collect();
            let target_ids: BTreeSet<_> = target
                .unit_ids
                .iter()
                .map(|unit| match unit {
                    crate::aggregation::PredictionUnitId::Sample(sample_id) => sample_id.clone(),
                    other => panic!("unexpected non-sample unit id {other:?}"),
                })
                .collect();
            assert_eq!(
                pred_ids, target_ids,
                "the per-fold y_true covers exactly the prediction block's samples (id-matched)"
            );
        }
    }
}

/// A host controller may VALIDLY emit its `regression_targets` rows in a DIFFERENT order than the
/// PredictionBlock's `sample_ids` (the scoring path realigns by unit id before computing metrics). But
/// the host surfaces a captured loser block POSITIONALLY — y_pred from `block.sample_ids`/`values`
/// paired ROW-FOR-ROW with `regression_targets.values`. So the captured y_true must be REBUILT in
/// `sample_ids` order; `target_block_aligned_to_samples` does that. This pins the per-sample y_true is
/// aligned to y_pred by id even when the target block arrives shuffled.
#[test]
fn captured_validation_y_true_is_realigned_to_prediction_sample_order() {
    use crate::aggregation::PredictionUnitId;

    let sample_order = [
        SampleId::new("s1").unwrap(),
        SampleId::new("s2").unwrap(),
        SampleId::new("s3").unwrap(),
    ];
    // The y_true block arrives in a DIFFERENT order than `sample_order` (s3, s1, s2), each row a
    // distinct value tied to its sample so a misalignment would be observable.
    let shuffled_targets = RegressionTargetBlock {
        validity_masks: None,
        level: PredictionLevel::Sample,
        unit_ids: vec![
            PredictionUnitId::Sample(SampleId::new("s3").unwrap()),
            PredictionUnitId::Sample(SampleId::new("s1").unwrap()),
            PredictionUnitId::Sample(SampleId::new("s2").unwrap()),
        ],
        values: vec![vec![30.0], vec![10.0], vec![20.0]].into(),
        target_names: vec!["y".to_string()],
    };

    let aligned = target_block_aligned_to_samples(&sample_order, &shuffled_targets);

    // The realigned block is in `sample_order` (s1, s2, s3) with each sample's OWN value, so a
    // positional zip of y_pred[i] (sample_order[i]) with y_true[i] pairs the right sample.
    assert_eq!(
        aligned.unit_ids,
        vec![
            PredictionUnitId::Sample(SampleId::new("s1").unwrap()),
            PredictionUnitId::Sample(SampleId::new("s2").unwrap()),
            PredictionUnitId::Sample(SampleId::new("s3").unwrap()),
        ],
        "y_true unit ids are realigned to the prediction block's sample order"
    );
    assert_eq!(
        aligned.values,
        vec![vec![10.0], vec![20.0], vec![30.0]],
        "each y_true row moves with its sample id (s1->10, s2->20, s3->30), not its arrival position"
    );
    assert_eq!(aligned.target_names, vec!["y".to_string()]);
}

/// END-TO-END through `capture_variant_validation_predictions`: a fold's multi-sample VALIDATION
/// `PredictionBlock` whose paired `RegressionTargetRecord` arrives in a DIFFERENT row order (the
/// `sample_targets_match_block` precondition only requires the same sample SET) must be captured with
/// its y_true REALIGNED to the prediction block's `sample_ids`, so a host that pairs y_pred ↔ y_true by
/// row position reads the right per-sample ground truth — no cross-sample y_true misalignment.
#[test]
fn capture_variant_validation_predictions_realigns_shuffled_fold_targets() {
    use crate::aggregation::PredictionUnitId;

    let producer = NodeId::new("model:choice0__pls").unwrap();
    let variant_id = VariantId::new("variant:probe").unwrap();
    let mut ctx = RunContext::new(RunId::new("run:capture.shuffle").unwrap(), Some(7));
    ctx.variant_id = Some(variant_id.clone());

    // A 3-sample validation block in s1,s2,s3 order — y_pred = y_true + 100 so each value is
    // distinguishable per sample.
    ctx.prediction_store
        .append(PredictionBlock {
            prediction_id: Some("pred:fold0".to_string()),
            producer_node: producer.clone(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            sample_ids: vec![
                SampleId::new("s1").unwrap(),
                SampleId::new("s2").unwrap(),
                SampleId::new("s3").unwrap(),
            ],
            values: vec![vec![110.0], vec![120.0], vec![130.0]].into(),
            target_names: vec!["y".to_string()],
        })
        .unwrap();
    // The matching y_true record arrives SHUFFLED (s3, s1, s2) — a valid host ordering.
    ctx.regression_target_records.push(RegressionTargetRecord {
        producer_node: producer.clone(),
        producer_port: None,
        variant_id: Some(variant_id.clone()),
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        block: RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: vec![
                PredictionUnitId::Sample(SampleId::new("s3").unwrap()),
                PredictionUnitId::Sample(SampleId::new("s1").unwrap()),
                PredictionUnitId::Sample(SampleId::new("s2").unwrap()),
            ],
            values: vec![vec![30.0], vec![10.0], vec![20.0]].into(),
            target_names: vec!["y".to_string()],
        },
    });

    let captured = capture_variant_validation_predictions(&variant_id, None, &ctx);
    assert_eq!(captured.predictions.len(), 1);
    assert_eq!(captured.regression_targets.len(), 1);

    // The surfaced y_true is realigned to the prediction block's sample order (s1,s2,s3), so a
    // POSITIONAL zip of y_pred[i] ↔ y_true[i] pairs the SAME sample: s1->(110,10), s2->(120,20),
    // s3->(130,30). A misalignment (the raw shuffled order) would pair s1's y_pred with s3's y_true.
    let block = &captured.predictions[0];
    let target = &captured.regression_targets[0];
    for (position, sample_id) in block.sample_ids.iter().enumerate() {
        assert_eq!(
            target.unit_ids[position],
            PredictionUnitId::Sample(sample_id.clone()),
            "y_true row {position} is aligned to the prediction block's sample at that position"
        );
    }
    assert_eq!(
        target.values,
        vec![vec![10.0], vec![20.0], vec![30.0]],
        "y_true values follow their sample id into prediction order, not their shuffled arrival order"
    );
}

#[test]
fn select_best_operator_variant_is_leakage_safe_inactive_choice_writes_no_validation() {
    use crate::metrics::RegressionMetricKind;

    // (5) Leakage: when scoring choice0, the inactive choice1's model is ABSENT from the pruned
    // graph, so it is never fit and writes NO Validation block into that context. We assert this by
    // inspecting each per-variant context's prediction store from inside the scoring closure.
    let (plan, model) = operator_select_union();
    let controllers = operator_select_controllers();
    let run_id = RunId::new("run:operator.leakage").unwrap();

    let c0_model = NodeId::new("model:choice0__pls").unwrap();
    let c1_model = NodeId::new("model:choice1__ridge").unwrap();

    select_best_operator_variant_by_cv(
        &plan,
        &model,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |pruned_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase(pruned_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())?;
            // Exactly ONE of the two choice models produced blocks in this context; the other is
            // physically absent from the pruned graph, so no inactive choice's OOF can leak.
            let producers: BTreeSet<NodeId> = ctx
                .prediction_store
                .blocks()
                .iter()
                .map(|block| block.producer_node.clone())
                .collect();
            let has_c0 = producers.contains(&c0_model);
            let has_c1 = producers.contains(&c1_model);
            assert!(
                has_c0 ^ has_c1,
                "exactly one choice model may write Validation blocks in a pruned context (c0={has_c0}, c1={has_c1})"
            );
            Ok(())
        },
    )
    .unwrap();
}

#[test]
fn select_best_operator_variant_from_models_enumerates_multiple_generators() {
    use crate::metrics::RegressionMetricKind;

    // Independent operator generators form a Cartesian product. No host targets
    // means SELECT is off, so the run keeps its default variant.
    let (plan, model) = operator_select_union();
    let mut second = model.clone();
    second.generator_id = NodeId::new("generator:other").unwrap();
    second.dimension.name = "generator:other.operators".to_string();
    let models = vec![model, second];
    let run_id = RunId::new("run:operator.multi").unwrap();

    let variants = enumerate_operator_variants(&models, Some(7)).unwrap();
    assert_eq!(variants.len(), 4);
    assert!(variants.iter().all(|variant| variant.choices.len() == 2));

    let selected = select_best_operator_variant_from_models(
        &plan,
        &models,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |_plan, _ctx| Ok(()),
    )
    .unwrap();
    assert!(selected.is_none());

    // An empty model slice is a no-op (no operator generator to SELECT): returns Ok(None).
    let none = select_best_operator_variant_from_models(
        &plan,
        &[],
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |_plan, _ctx| Ok(()),
    )
    .unwrap();
    assert!(none.is_none());
}

#[test]
fn multi_operator_select_pools_oof_rows_with_branch_scoped_ids() {
    let (_, mut left) = operator_select_union();
    let mut right = left.clone();
    right.generator_id = NodeId::new("generator:right").unwrap();
    right.dimension.name = "generator:right.operators".to_string();
    left.active_nodes.insert(
        "choice0".into(),
        BTreeSet::from([NodeId::new("model:left").unwrap()]),
    );
    right.active_nodes.insert(
        "choice0".into(),
        BTreeSet::from([NodeId::new("model:right").unwrap()]),
    );
    let models = [left, right];
    let variant = enumerate_operator_variants(&models, Some(7))
        .unwrap()
        .into_iter()
        .find(|variant| {
            variant
                .choices
                .values()
                .all(|choice| choice.label == "choice0")
        })
        .unwrap();
    let average = |producer: &str, predictions: Vec<f64>| {
        let units = (0..predictions.len())
            .map(|index| PredictionUnitId::Sample(SampleId::new(format!("same:{index}")).unwrap()))
            .collect::<Vec<_>>();
        OofAverageBlock {
            classification_probabilities: None,
            predictions: AggregatedPredictionBlock {
                prediction_id: None,
                producer_node: NodeId::new(producer).unwrap(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: Some(FoldId::new("avg").unwrap()),
                level: PredictionLevel::Sample,
                unit_ids: units.clone(),
                values: predictions.into_iter().map(|value| vec![value]).collect(),
                target_names: Vec::new(),
            },
            y_true: RegressionTargetBlock {
                level: PredictionLevel::Sample,
                unit_ids: units.clone(),
                values: vec![vec![0.0]; units.len()].into(),
                validity_masks: None,
                target_names: Vec::new(),
            },
        }
    };
    let left_average = average("model:left", vec![0.0]);
    let right_average = average("model:right", vec![2.0, 2.0, 2.0]);
    let mut left_weighted = left_average.clone();
    left_weighted.predictions.fold_id = Some(FoldId::new("w_avg").unwrap());
    let mut right_weighted = right_average.clone();
    right_weighted.predictions.fold_id = Some(FoldId::new("w_avg").unwrap());
    let mut ctx = RunContext::new(RunId::new("run:operator.pool").unwrap(), Some(7));
    ctx.oof_average_blocks = vec![left_average, right_average, left_weighted, right_weighted];
    let score = pooled_operator_candidate_score(
        &variant,
        &models,
        &ctx,
        &RegressionMetricKind::Rmse.into(),
    )
    .unwrap();
    assert!((score.metrics["rmse"] - 3.0_f64.sqrt()).abs() < 1e-12);
    assert_eq!(score.metadata["row_count"], 4);
    assert_eq!(score.metadata["operator_branch_count"], 2);
}

#[test]
fn multi_operator_select_scores_each_pruned_combination_and_refits_winner() {
    let (base, left) = operator_select_union();
    let mut graph = base.graph_plan.graph.clone();
    let template = graph
        .nodes
        .iter()
        .find(|node| node.id.as_str() == "model:choice0__pls")
        .unwrap()
        .clone();
    let prefix_edge = graph
        .edges
        .iter()
        .find(|edge| {
            edge.source.node_id.as_str() == "filter:y_outlier" && edge.target.port_name == "x"
        })
        .unwrap()
        .clone();
    for id in ["model:right0", "model:right1"] {
        let mut node = template.clone();
        node.id = NodeId::new(id).unwrap();
        graph.nodes.push(node);
        let mut edge = prefix_edge.clone();
        edge.target.node_id = NodeId::new(id).unwrap();
        graph.edges.push(edge);
    }
    let plan = build_execution_plan(
        "plan:multi.operator.select",
        graph,
        base.campaign.clone(),
        &operator_select_manifests(),
    )
    .unwrap();
    let right = OperatorVariantModel {
        generator_id: NodeId::new("generator:right").unwrap(),
        dimension: GenerationDimension {
            name: "generator:right.operators".into(),
            choices: ["right0", "right1"]
                .into_iter()
                .map(|label| GenerationChoice {
                    label: label.into(),
                    value: json!(label),
                    param_overrides: Vec::new(),
                    active_subsequence: Some(label.into()),
                })
                .collect(),
        },
        active_nodes: BTreeMap::from([
            (
                "right0".into(),
                BTreeSet::from([NodeId::new("model:right0").unwrap()]),
            ),
            (
                "right1".into(),
                BTreeSet::from([NodeId::new("model:right1").unwrap()]),
            ),
        ]),
        variant_labels: BTreeMap::new(),
    };
    let models = [left, right];
    let run_id = RunId::new("run:multi.operator.select").unwrap();
    let mut seen = BTreeSet::new();
    let selection = select_best_operator_variant_from_models(
        &plan,
        &models,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |pruned, ctx| {
            let active_left = ["model:choice0__pls", "model:choice1__ridge"]
                .into_iter()
                .filter(|id| pruned.node_plans.contains_key(&NodeId::new(*id).unwrap()))
                .collect::<Vec<_>>();
            let active_right = ["model:right0", "model:right1"]
                .into_iter()
                .filter(|id| pruned.node_plans.contains_key(&NodeId::new(*id).unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(
                active_left.len(),
                1,
                "inactive left choice leaked into candidate"
            );
            assert_eq!(
                active_right.len(),
                1,
                "inactive right choice leaked into candidate"
            );
            assert!(!pruned
                .node_plans
                .contains_key(&NodeId::new("merge:gen").unwrap()));
            seen.insert((active_left[0].to_string(), active_right[0].to_string()));
            for (branch_index, (producer, offset, count)) in [
                (
                    active_left[0],
                    if active_left[0].contains("choice0") {
                        1.0
                    } else {
                        0.0
                    },
                    1,
                ),
                (
                    active_right[0],
                    if active_right[0].ends_with('0') {
                        0.0
                    } else {
                        2.0
                    },
                    3,
                ),
            ]
            .into_iter()
            .enumerate()
            {
                let unit_ids = (0..count)
                    .map(|i| {
                        PredictionUnitId::Sample(SampleId::new(format!("shared:{i}")).unwrap())
                    })
                    .collect::<Vec<_>>();
                let block = AggregatedPredictionBlock {
                    prediction_id: None,
                    producer_node: NodeId::new(producer).unwrap(),
                    producer_port: None,
                    partition: PredictionPartition::Validation,
                    fold_id: Some(FoldId::new("avg").unwrap()),
                    level: PredictionLevel::Sample,
                    unit_ids: unit_ids.clone(),
                    values: vec![vec![offset]; count].into(),
                    target_names: Vec::new(),
                };
                let truth = RegressionTargetBlock {
                    level: PredictionLevel::Sample,
                    unit_ids,
                    values: vec![vec![0.0]; count].into(),
                    validity_masks: None,
                    target_names: Vec::new(),
                };
                let report = crate::metrics::score_regression_aggregated_block(
                    &block,
                    &truth,
                    &[RegressionMetricKind::Rmse],
                )?;
                assert_eq!(branch_index, ctx.oof_average_blocks.len());
                ctx.score_collector.push(report);
                ctx.oof_average_blocks.push(OofAverageBlock {
                    classification_probabilities: None,
                    predictions: block,
                    y_true: truth,
                });
            }
            Ok(())
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        seen.len(),
        4,
        "every Cartesian candidate must run exactly once"
    );
    let variants = enumerate_operator_variants(&models, Some(7)).unwrap();
    let winner = variants
        .iter()
        .find(|variant| {
            variant.choices["generator:preproc_model.operators"].label == "choice1"
                && variant.choices["generator:right.operators"].label == "right0"
        })
        .unwrap();
    assert_eq!(selection.selected_variant_id, winner.variant_id);
    assert_eq!(selection.validation_reports.len(), 8);
    assert_eq!(selection.variant_validation_predictions.len(), 4);
    for captured in &selection.variant_validation_predictions {
        assert_eq!(
            captured.oof_averages.len(),
            2,
            "both independent branch producers retain their OOF arrays"
        );
        assert_ne!(
            captured.oof_averages[0].predictions.producer_node,
            captured.oof_averages[1].predictions.producer_node
        );
    }
    let refit = pruned_plan_for_operator_models(&plan, &models, winner).unwrap();
    assert!(refit
        .node_plans
        .contains_key(&NodeId::new("model:choice1__ridge").unwrap()));
    assert!(refit
        .node_plans
        .contains_key(&NodeId::new("model:right0").unwrap()));
    assert!(!refit
        .node_plans
        .contains_key(&NodeId::new("model:right1").unwrap()));
}

#[test]
fn an_error_in_an_operator_variant_names_the_steps_of_its_choice() {
    use crate::metrics::RegressionMetricKind;

    let (plan, model) = operator_select_union();
    let mut graph = plan.graph_plan.graph;
    for node in &mut graph.nodes {
        node.operator = match node.id.as_str() {
            "transform:choice1__msc" => Some(json!({"class": "MSC"})),
            "model:choice1__ridge" => Some(json!("Ridge")),
            _ => Some(json!("Other")),
        };
        if node.id.as_str() == "model:choice1__ridge" {
            node.params.insert("alpha".to_string(), json!(0.5));
        }
    }
    let manifests = operator_select_manifests();
    let plan = build_execution_plan(plan.id, graph, plan.campaign, &manifests).unwrap();
    let controllers = operator_select_controllers();
    let error = select_best_operator_variant_outcome_by_cv(
        &plan,
        &model,
        &RunId::new("run:operator.error").unwrap(),
        Some(7),
        RegressionMetricKind::Rmse,
        |pruned_plan, ctx| {
            let ridge = NodeId::new("model:choice1__ridge").unwrap();
            if pruned_plan.node_plans.contains_key(&ridge) {
                return Err(DagMlError::RuntimeValidation("no fit".to_string()));
            }
            SequentialScheduler
                .execute_campaign_phase(pruned_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("no fit\nThis error occurred in variant `"),
        "{error}"
    );
    assert!(
        error.ends_with(r#"("MSC", "Ridge" {"alpha":0.5})"#),
        "{error}"
    );
}
