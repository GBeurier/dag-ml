use super::*;

/// Model controller for the native-variant-SELECT test. For each FIT_CV fold it emits one VALIDATION
/// prediction plus (when `emit_targets`) the matching `y_true`, keyed by `fold_id` (fold:0 -> s1,
/// fold:1 -> s2). The predicted value is `y_true + offset`, where `offset` is read from the variant's
/// `n_components` param override — so different variants yield different OOF residuals (hence different
/// OOF RMSE). With `emit_targets = false` the OOF predictions are still well-formed and disjoint across
/// folds, but no ground truth is emitted, so native scoring is genuinely off.
pub(super) struct VariantScoringController {
    pub(super) id: ControllerId,
    pub(super) handle: u64,
    pub(super) emit_targets: bool,
}

impl VariantScoringController {
    pub(super) fn fold_sample(task: &NodeTask) -> Option<(SampleId, f64)> {
        // (validation sample, its y_true) per fold of `two_fold_set`.
        match task.fold_id.as_ref()?.as_str() {
            "fold:0" => Some((SampleId::new("s1").unwrap(), 1.0)),
            "fold:1" => Some((SampleId::new("s2").unwrap(), 2.0)),
            _ => None,
        }
    }
}

impl RuntimeController for VariantScoringController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let output = HandleRef {
            handle: self.handle,
            kind: HandleKind::Data,
            owner_controller: self.id.clone(),
        };
        let mut predictions = Vec::new();
        let mut regression_targets = Vec::new();
        if let Some((sample_id, y_true)) = Self::fold_sample(task) {
            // Prediction = y_true + offset(variant). offset is the variant's `n_components` override.
            let offset = task
                .node_plan
                .params
                .get("n_components")
                .and_then(serde_json::Value::as_f64)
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
            if self.emit_targets {
                regression_targets.push(crate::metrics::RegressionTargetBlock {
                    validity_masks: None,
                    level: PredictionLevel::Sample,
                    unit_ids: vec![crate::aggregation::PredictionUnitId::Sample(sample_id)],
                    values: vec![vec![y_true]].into(),
                    target_names: vec!["y".to_string()],
                });
            }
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
            outputs: BTreeMap::from([("pred".to_string(), output)]),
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

pub(super) fn variant_scoring_campaign(offsets: Vec<(&str, f64)>) -> CampaignSpec {
    let choices = offsets
        .into_iter()
        .map(|(label, offset)| GenerationChoice {
            label: label.to_string(),
            value: json!(label),
            param_overrides: vec![crate::generation::GenerationParamOverride {
                node_id: NodeId::new("model:pls").unwrap(),
                params: BTreeMap::from([("n_components".to_string(), json!(offset))]),
            }],
            active_subsequence: None,
        })
        .collect::<Vec<_>>();
    let max_variants = Some(choices.len());
    CampaignSpec {
        inner_cv: None,
        id: "campaign:variant.select".to_string(),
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
        generation: GenerationSpec {
            strategy: GenerationStrategy::Cartesian,
            dimensions: vec![GenerationDimension {
                name: "model_offset".to_string(),
                choices,
            }],
            max_variants,
            constraints: GenerationConstraints::default(),
        },
        shape_plans: BTreeMap::new(),
        data_bindings: BTreeMap::new(),
        branch_view_plans: Vec::new(),
        metadata: BTreeMap::new(),
    }
}

pub(super) fn variant_scoring_controllers() -> RuntimeControllerRegistry {
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(VariantScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 2,
            emit_targets: true,
        }))
        .unwrap();
    controllers
}

fn multi_port_model_graph() -> GraphSpec {
    let mut graph = simple_graph();
    graph.id = "g:multi.port.model".to_string();
    let model = graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:pls")
        .unwrap();
    model.ports.outputs = vec![
        port("pred", PortKind::Prediction),
        port("aux", PortKind::Prediction),
    ];
    graph
}

struct MultiPortVariantScoringController {
    id: ControllerId,
    handle: u64,
}

impl RuntimeController for MultiPortVariantScoringController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let output = HandleRef {
            handle: self.handle,
            kind: HandleKind::Data,
            owner_controller: self.id.clone(),
        };
        let mut predictions = Vec::new();
        let mut regression_targets = Vec::new();
        if let Some((sample_id, y_true)) = VariantScoringController::fold_sample(task) {
            let pred_offset = task
                .node_plan
                .params
                .get("n_components")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0);
            let aux_offset = if pred_offset == 0.0 { 10.0 } else { 0.0 };
            for (port_name, offset) in [("pred", pred_offset), ("aux", aux_offset)] {
                predictions.push(PredictionBlock {
                    prediction_id: Some(format!("pred:{}:{port_name}", task.node_plan.node_id)),
                    producer_node: task.node_plan.node_id.clone(),
                    producer_port: Some(port_name.to_string()),
                    partition: PredictionPartition::Validation,
                    fold_id: task.fold_id.clone(),
                    sample_ids: vec![sample_id.clone()],
                    values: vec![vec![y_true + offset]].into(),
                    target_names: vec!["y".to_string()],
                });
            }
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
            outputs: BTreeMap::from([
                ("pred".to_string(), output.clone()),
                ("aux".to_string(), output),
            ]),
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
                    "lineage:{}:{:?}:{variant_label}:{fold_label}:multiport",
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

fn multi_port_variant_scoring_controllers() -> RuntimeControllerRegistry {
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(MultiPortVariantScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 2,
        }))
        .unwrap();
    controllers
}

fn one_fold_set() -> FoldSet {
    // Single fold, train/validation disjoint (s2 trains, s1 validates). `Resampled` mode drops the
    // OOF-completeness requirement (s2 never validated) while keeping per-fold disjointness.
    FoldSet {
        id: "outer.single".to_string(),
        sample_ids: vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()],
        folds: vec![FoldAssignment {
            fold_id: FoldId::new("fold:0").unwrap(),
            train_sample_ids: vec![SampleId::new("s2").unwrap()],
            validation_sample_ids: vec![SampleId::new("s1").unwrap()],
            metadata: BTreeMap::new(),
        }],
        sample_groups: BTreeMap::new(),
        partition_mode: FoldPartitionMode::Resampled,
        train_exclusion: FoldTrainExclusion::Relations,
        target_missing_sample_ids: Vec::new(),
    }
}

pub(super) fn single_fold_variant_scoring_campaign(offsets: Vec<(&str, f64)>) -> CampaignSpec {
    let mut campaign = variant_scoring_campaign(offsets);
    campaign.id = "campaign:variant.select.single.fold".to_string();
    if let Some(split) = campaign.split_invocation.as_mut() {
        split.fold_set = Some(one_fold_set().into());
    }
    campaign
}

// --- Multi-producer (two independent model nodes) fixtures for the >1-OOF-average refusal. ---

fn two_model_graph() -> GraphSpec {
    let data_edge = |target: &str| EdgeSpec {
        source: PortRef {
            node_id: NodeId::new("transform:snv").unwrap(),
            port_name: "x".to_string(),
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
    GraphSpec {
        id: "g:two.model".to_string(),
        interface: GraphInterface::default(),
        nodes: vec![
            node(
                "transform:snv",
                NodeKind::Transform,
                vec![],
                vec![port("x", PortKind::Data)],
            ),
            node(
                "model:a",
                NodeKind::Model,
                vec![port("x", PortKind::Data)],
                vec![port("pred", PortKind::Prediction)],
            ),
            node(
                "model:b",
                NodeKind::Model,
                vec![port("x", PortKind::Data)],
                vec![port("pred", PortKind::Prediction)],
            ),
        ],
        edges: vec![data_edge("model:a"), data_edge("model:b")],
        search_space_fingerprint: None,
        metadata: BTreeMap::new(),
    }
}

fn two_model_manifests() -> crate::controller::ControllerRegistry {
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
    manifests
}

fn two_model_variant_scoring_campaign(offsets: Vec<(&str, f64)>) -> CampaignSpec {
    let choices = offsets
        .into_iter()
        .map(|(label, offset)| GenerationChoice {
            label: label.to_string(),
            value: json!(label),
            param_overrides: vec![crate::generation::GenerationParamOverride {
                node_id: NodeId::new("model:a").unwrap(),
                params: BTreeMap::from([("n_components".to_string(), json!(offset))]),
            }],
            active_subsequence: None,
        })
        .collect::<Vec<_>>();
    let max_variants = Some(choices.len());
    CampaignSpec {
        inner_cv: None,
        id: "campaign:variant.select.multi.producer".to_string(),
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
        generation: GenerationSpec {
            strategy: GenerationStrategy::Cartesian,
            dimensions: vec![GenerationDimension {
                name: "model_offset".to_string(),
                choices,
            }],
            max_variants,
            constraints: GenerationConstraints::default(),
        },
        shape_plans: BTreeMap::new(),
        data_bindings: BTreeMap::new(),
        branch_view_plans: Vec::new(),
        metadata: BTreeMap::new(),
    }
}

fn two_model_variant_scoring_controllers() -> RuntimeControllerRegistry {
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(VariantScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 2,
            emit_targets: true,
        }))
        .unwrap();
    controllers
}

#[test]
fn select_best_variant_by_cv_picks_lowest_oof_rmse_variant() {
    use crate::metrics::RegressionMetricKind;

    // Two variants over a 2-fold OOF CV: variant `accurate` predicts y_true exactly (offset 0 ->
    // RMSE 0); variant `biased` predicts y_true + 1 (offset 1 -> RMSE 1). Native SELECT must pick the
    // accurate one by its cross-fold OOF average RMSE.
    let plan = build_execution_plan(
        "plan:variant.select",
        simple_graph(),
        variant_scoring_campaign(vec![("accurate", 0.0), ("biased", 1.0)]),
        &manifests(),
    )
    .unwrap();
    assert_eq!(plan.variants.len(), 2);
    let controllers = variant_scoring_controllers();
    let run_id = RunId::new("run:variant.select").unwrap();

    let selected = select_best_variant_by_cv(
        &plan,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |variant_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase(variant_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap();

    let accurate_variant = plan
        .variants
        .iter()
        .find(|variant| variant.choices["model_offset"].label == "accurate")
        .unwrap();
    let selection = selected.unwrap();
    assert_eq!(selection.selected_variant_id, accurate_variant.variant_id);

    // ADDITIVE per-variant reports: the bundle-bound `validation_reports` carry EVERY variant's CV
    // (the loser `biased` too), each tagged its own variant_id — not just the winner's. This is the
    // dag-ml-side surfacing that lets a generated sweep's num_predictions match legacy.
    let scored_variants: BTreeSet<VariantId> = selection
        .validation_reports
        .iter()
        .filter_map(|report| report.variant_id.clone())
        .collect();
    let expected_variants: BTreeSet<VariantId> = plan
        .variants
        .iter()
        .map(|variant| variant.variant_id.clone())
        .collect();
    assert_eq!(
        scored_variants, expected_variants,
        "validation reports must cover ALL variants, not just the winner"
    );
    // Every report is a Validation (OOF) report — never Final/Test — preserving the report-only,
    // OOF-safe guarantee for the non-selected variants.
    assert!(
        selection
            .validation_reports
            .iter()
            .all(|report| report.partition == PredictionPartition::Validation),
        "selection must only retain Validation (OOF) reports"
    );
    // The cross-fold OOF average per variant is present and tagged with the variant id (its native
    // form has variant_id = None), so each loser's headline CV score is recoverable.
    for variant in &plan.variants {
        let has_avg = selection.validation_reports.iter().any(|report| {
            report.variant_id.as_ref() == Some(&variant.variant_id)
                && report
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| fold.as_str() == "avg")
        });
        assert!(
            has_avg,
            "variant `{}` is missing its cross-fold OOF average report",
            variant.variant_id
        );
    }

    // ADDITIVE per-variant PREDICTIONS: alongside the scalar reports, EVERY variant's per-fold
    // VALIDATION (OOF) predictions are captured + re-tagged with the variant's id, so a host can fill a
    // non-selected variant's per-sample rows (not just its score). Param-variant SELECT carries no
    // operator-variant fingerprint, so `variant_label` is None.
    let predicted_variants: BTreeSet<VariantId> = selection
        .variant_validation_predictions
        .iter()
        .map(|captured| captured.variant_id.clone())
        .collect();
    assert_eq!(
        predicted_variants, expected_variants,
        "captured validation predictions must cover ALL variants, not just the winner"
    );
    assert!(
        selection
            .variant_validation_predictions
            .iter()
            .all(|captured| captured.variant_label.is_none()
                && !captured.predictions.is_empty()
                && captured
                    .predictions
                    .iter()
                    .all(|block| block.partition == PredictionPartition::Validation)),
        "captured param-variant predictions are Validation-only with no operator fingerprint"
    );
}

#[test]
fn select_best_variant_for_target_ignores_better_sibling_port() {
    use crate::metrics::RegressionMetricKind;

    // Same producer node, two prediction ports:
    // - `pred` makes variant `accurate` perfect and `biased` bad.
    // - `aux` intentionally does the opposite.
    //
    // Training SELECT resolves an OutputBinding to one concrete port. Targeting `pred` must therefore
    // pick `accurate` even though sibling port `aux` gives `biased` the better score.
    let plan = build_execution_plan(
        "plan:variant.select.multi.port",
        multi_port_model_graph(),
        variant_scoring_campaign(vec![("accurate", 0.0), ("biased", 10.0)]),
        &manifests(),
    )
    .unwrap();
    assert_eq!(plan.variants.len(), 2);
    let controllers = multi_port_variant_scoring_controllers();
    let run_id = RunId::new("run:variant.select.multi.port").unwrap();
    let target = NodeId::new("model:pls").unwrap();

    let outcome = select_best_variant_outcome_by_cv_for_target(
        &plan,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        &target,
        Some("pred"),
        PredictionLevel::Sample,
        |variant_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase(variant_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap()
    .unwrap();

    let accurate_variant = plan
        .variants
        .iter()
        .find(|variant| variant.choices["model_offset"].label == "accurate")
        .unwrap();
    let biased_variant = plan
        .variants
        .iter()
        .find(|variant| variant.choices["model_offset"].label == "biased")
        .unwrap();
    assert_eq!(
        outcome.selection.selected_variant_id,
        accurate_variant.variant_id
    );

    let avg_rmse = |variant_id: &VariantId, port_name: &str| {
        outcome
            .selection
            .validation_reports
            .iter()
            .find(|report| {
                report.variant_id.as_ref() == Some(variant_id)
                    && report.producer_node == target
                    && report.producer_port.as_deref() == Some(port_name)
                    && report.partition == PredictionPartition::Validation
                    && report
                        .fold_id
                        .as_ref()
                        .is_some_and(|fold| fold.as_str() == "avg")
            })
            .map(|report| report.metrics["rmse"])
            .unwrap()
    };
    assert_eq!(avg_rmse(&accurate_variant.variant_id, "pred"), 0.0);
    assert_eq!(avg_rmse(&biased_variant.variant_id, "aux"), 0.0);
    assert!(
        avg_rmse(&biased_variant.variant_id, "pred")
            > avg_rmse(&accurate_variant.variant_id, "pred")
    );
}

/// One model whose units count once, and its data. A row has a name, a unit and a measured value.
pub(super) fn independent_unit_plan(
    mut campaign: CampaignSpec,
    rows: &[(&str, &str, f64)],
) -> (ExecutionPlan, ExcludedRelationProvider) {
    let node = NodeId::new("model:pls").unwrap();
    let records = rows.iter().map(|(row, unit, _)| {
        let mut relation = SampleRelation::new(
            ObservationId::new(format!("obs:{row}")).unwrap(),
            SampleId::new(*row).unwrap(),
        );
        let unit = json!(unit);
        relation.metadata.insert("independent_unit_id".into(), unit);
        relation
    });
    let relations = Relations::from(SampleRelationSet {
        records: records.collect(),
    });
    campaign.aggregation_policy = AggregationPolicy {
        aggregation_level: PredictionLevel::Group,
        selection_metric_level: PredictionLevel::Group,
        grouping_key: Some(crate::policy::AggregationGroupingKey::RelationMetadata {
            key: "independent_unit_id".into(),
        }),
        method: AggregationMethod::Mean,
        ..Default::default()
    };
    let mut graph = simple_graph();
    graph.nodes.retain(|node| node.kind == NodeKind::Model);
    graph.edges.clear();
    graph.metadata.insert(
        "experimental_unit".into(),
        json!({
            "schema_version": 1,
            "sample_ids": rows.iter().map(|row| row.0).collect::<Vec<_>>(),
            "independent_unit_ids": rows.iter().map(|row| row.1).collect::<Vec<_>>(),
            "fit_influence_policy": "equal_sample_influence", "task_type": "regression",
            "target_names": ["y"],
            "target_values": rows.iter().map(|row| [row.2]).collect::<Vec<_>>()
        }),
    );
    let mut weighted_manifests = ControllerRegistry::new();
    for mut manifest in manifests().manifests().cloned() {
        if manifest.operator_kind == NodeKind::Model {
            manifest
                .capabilities
                .insert(ControllerCapability::SupportsSampleWeights);
        }
        weighted_manifests.register(manifest).unwrap();
    }
    let mut binding = data_binding(&node);
    binding.relation_fingerprint =
        Some(crate::relation::relation_set_fingerprint(&relations).unwrap());
    campaign.data_bindings.insert(node, vec![binding]);
    let plan = build_execution_plan(
        "plan:group.select.port",
        graph,
        campaign,
        &weighted_manifests,
    )
    .unwrap();
    let provider = ExcludedRelationProvider {
        owner: ControllerId::new("controller:data.excluded").unwrap(),
        relations,
    };
    (plan, provider)
}

#[test]
fn independent_unit_group_select_preserves_the_declared_port_and_refuses_another_port() {
    struct ExplicitPredictionPort(VariantScoringController);
    impl RuntimeController for ExplicitPredictionPort {
        fn controller_id(&self) -> &ControllerId {
            self.0.controller_id()
        }
        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            let influence = &task.fit_influence;
            assert_eq!(influence.fit_sample_ids.len(), 1);
            assert_eq!(influence.row_weights, vec![1.0]);
            let mut result = self.0.invoke(task)?;
            for block in &mut result.predictions {
                block.producer_port = Some("pred".into());
            }
            Ok(result)
        }
    }
    let node = NodeId::new("model:pls").unwrap();
    let (plan, provider) = independent_unit_plan(
        variant_scoring_campaign(vec![("accurate", 0.0), ("biased", 1.0)]),
        &[("s1", "unit:s1", 1.0), ("s2", "unit:s2", 2.0)],
    );
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(ExplicitPredictionPort(VariantScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 2,
            emit_targets: true,
        })))
        .unwrap();
    let mut run_cv = |variant_plan: &ExecutionPlan, ctx: &mut RunContext| {
        SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                variant_plan,
                &controllers,
                &provider,
                ctx,
                Phase::FitCv,
            )
            .map(|_| ())
    };
    let run = RunId::new("run:group.select.port").unwrap();
    let selected = select_best_variant_outcome_by_cv_for_target(
        &plan,
        &run,
        Some(7),
        RegressionMetricKind::Rmse,
        &node,
        Some("pred"),
        PredictionLevel::Group,
        &mut run_cv,
    )
    .unwrap()
    .unwrap();
    let accurate = plan
        .variants
        .iter()
        .find(|v| v.choices["model_offset"].label == "accurate")
        .unwrap();
    assert_eq!(selected.selection.selected_variant_id, accurate.variant_id);
    assert_eq!(selected.decision.selected_score, 0.0);
    // The generic SELECT helper keeps its legacy optional decision metadata;
    // the training-operation profile binds Group separately. Its explicit
    // score-target filter must still rank the genuine Group/port reports here.
    assert_eq!(selected.decision.metric_level, None);
    assert!(selected
        .selection
        .validation_reports
        .iter()
        .any(|r| r.level == PredictionLevel::Group
            && r.fold_id.as_ref().is_some_and(|id| id.as_str() == "avg")));
    assert!(selected
        .selection
        .validation_reports
        .iter()
        .filter(|r| r.level == PredictionLevel::Group)
        .all(|r| r.producer_port.as_deref() == Some("pred")
            && r.grouping_key == plan.campaign.aggregation_policy.grouping_key));
    let error = select_best_variant_outcome_by_cv_for_target(
        &plan,
        &run,
        Some(7),
        RegressionMetricKind::Rmse,
        &node,
        Some("other_prediction"),
        PredictionLevel::Group,
        &mut run_cv,
    )
    .unwrap_err();
    assert!(
        error.to_string().contains("no cross-fold OOF average"),
        "{error}"
    );
}

#[test]
fn select_best_variant_by_cv_single_variant_returns_that_variant() {
    use crate::metrics::RegressionMetricKind;

    let plan = build_execution_plan(
        "plan:variant.select.single",
        simple_graph(),
        variant_scoring_campaign(vec![("only", 1.0)]),
        &manifests(),
    )
    .unwrap();
    assert_eq!(plan.variants.len(), 1);
    let controllers = variant_scoring_controllers();
    let run_id = RunId::new("run:variant.select.single").unwrap();

    let selected = select_best_variant_by_cv(
        &plan,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |variant_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase(variant_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap();

    let selection = selected.unwrap();
    assert_eq!(selection.selected_variant_id, plan.variants[0].variant_id);
    // The single variant's own CV reports are still surfaced (tagged with its id).
    assert!(selection
        .validation_reports
        .iter()
        .all(|report| report.variant_id.as_ref() == Some(&plan.variants[0].variant_id)));
}

#[test]
fn select_best_variant_by_cv_picks_highest_accuracy_variant() {
    use crate::metrics::RegressionMetricKind;

    // Accuracy maximizes (metrics.rs objective): the `accurate` variant matches the integer label
    // exactly (accuracy 1.0), `biased` is off by 1 (accuracy 0.0). Native SELECT with Accuracy must
    // pick `accurate` — proving the metric (not just RMSE) drives direction.
    let plan = build_execution_plan(
        "plan:variant.select.accuracy",
        simple_graph(),
        variant_scoring_campaign(vec![("accurate", 0.0), ("biased", 1.0)]),
        &manifests(),
    )
    .unwrap();
    assert_eq!(plan.variants.len(), 2);
    let controllers = variant_scoring_controllers();
    let run_id = RunId::new("run:variant.select.accuracy").unwrap();

    let selected = select_best_variant_by_cv(
        &plan,
        &run_id,
        Some(7),
        RegressionMetricKind::Accuracy,
        |variant_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase(variant_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap();

    let accurate_variant = plan
        .variants
        .iter()
        .find(|variant| variant.choices["model_offset"].label == "accurate")
        .unwrap();
    assert_eq!(
        selected.unwrap().selected_variant_id,
        accurate_variant.variant_id
    );
}

#[test]
fn select_best_variant_by_cv_no_targets_returns_none() {
    use crate::metrics::RegressionMetricKind;

    // The model emits well-formed, fold-disjoint validation OOF (s1 for fold:0, s2 for fold:1) but NO
    // regression_targets, so native scoring is genuinely off. The function returns Ok(None) so the
    // caller keeps its default variant. (A dedicated `emit_targets = false` controller is used rather
    // than the generic mock, whose binding-less fallback would emit the same sample in both folds — a
    // non-unique OOF set the mandatory coverage gate now rejects.)
    let plan = build_execution_plan(
        "plan:variant.select.no.targets",
        simple_graph(),
        variant_scoring_campaign(vec![("a", 0.0), ("b", 1.0)]),
        &manifests(),
    )
    .unwrap();
    assert_eq!(plan.variants.len(), 2);
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(VariantScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 2,
            emit_targets: false,
        }))
        .unwrap();
    let run_id = RunId::new("run:variant.select.no.targets").unwrap();

    let selected = select_best_variant_by_cv(
        &plan,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |variant_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase(variant_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap();

    assert!(selected.is_none());

    let mut fits = Vec::new();
    let prepared = crate::cv_refit::prepare_refit_with_scheduler(
        &plan,
        &[],
        &run_id,
        7,
        RegressionMetricKind::Rmse,
        None,
        1,
        |candidate, ctx| {
            fits.push(ctx.variant_id.clone().unwrap());
            SequentialScheduler.execute_campaign_phase(candidate, &controllers, ctx, Phase::FitCv)
        },
    )
    .unwrap();
    assert_eq!(
        fits,
        plan.variants
            .iter()
            .map(|v| v.variant_id.clone())
            .collect::<Vec<_>>()
    );
    assert_eq!(prepared.context.variant_id.as_ref(), fits.first());
    assert!(prepared.resolved.ranked_variant_ids.is_empty());
    assert!(!prepared.results.is_empty());
}

#[test]
fn select_best_variant_by_cv_single_fold_scores_but_no_average_errors() {
    use crate::metrics::RegressionMetricKind;

    // Scoring IS on (targets emitted) but the fold set has a single fold, so `cross_fold_validation
    // _reports` skips the OOF average. Per-fold scores exist (any_scores_seen) yet no average can rank
    // the variants -> an error, distinct from the no-targets Ok(None) case.
    let plan = build_execution_plan(
        "plan:variant.select.single.fold",
        simple_graph(),
        single_fold_variant_scoring_campaign(vec![("a", 0.0), ("b", 1.0)]),
        &manifests(),
    )
    .unwrap();
    assert_eq!(plan.variants.len(), 2);
    let controllers = variant_scoring_controllers();
    let run_id = RunId::new("run:variant.select.single.fold").unwrap();

    let error = select_best_variant_by_cv(
        &plan,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |variant_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase(variant_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap_err()
    .to_string();

    assert!(
        error.contains("no cross-fold OOF average"),
        "unexpected single-fold error: {error}"
    );
}

#[test]
fn select_best_variant_by_cv_rejects_multiple_prediction_producers() {
    use crate::metrics::RegressionMetricKind;

    // Two model producers each emit a cross-fold OOF average per variant, so a variant has >1 average.
    // Native SELECT needs a single score target -> it refuses to silently rank on one producer.
    let plan = build_execution_plan(
        "plan:variant.select.multi.producer",
        two_model_graph(),
        two_model_variant_scoring_campaign(vec![("a", 0.0), ("b", 1.0)]),
        &two_model_manifests(),
    )
    .unwrap();
    assert_eq!(plan.variants.len(), 2);
    let controllers = two_model_variant_scoring_controllers();
    let run_id = RunId::new("run:variant.select.multi.producer").unwrap();

    let error = select_best_variant_by_cv(
        &plan,
        &run_id,
        Some(7),
        RegressionMetricKind::Rmse,
        |variant_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase(variant_plan, &controllers, ctx, Phase::FitCv)
                .map(|_| ())
        },
    )
    .unwrap_err()
    .to_string();

    assert!(
        error.contains("multiple prediction producers"),
        "unexpected multi-producer error: {error}"
    );
}

#[test]
fn an_error_names_its_variant_and_the_choices_after_the_cause() {
    use crate::metrics::RegressionMetricKind;

    let mut campaign = variant_scoring_campaign(vec![("good", 0.0), ("bad", 1.0)]);
    // The second dimension has labels only.
    campaign.generation.dimensions.push(GenerationDimension {
        name: "tag".to_string(),
        choices: vec![GenerationChoice {
            label: "one".to_string(),
            value: serde_json::json!(1),
            param_overrides: Vec::new(),
            active_subsequence: None,
        }],
    });
    let plan =
        build_execution_plan("plan:variant.error", simple_graph(), campaign, &manifests()).unwrap();
    let bad = plan
        .variants
        .iter()
        .find(|variant| variant.choices["model_offset"].label == "bad")
        .unwrap();
    let controllers = variant_scoring_controllers();
    let run = |error: fn() -> DagMlError| {
        select_best_variant_by_cv(
            &plan,
            &RunId::new("run:variant.error").unwrap(),
            Some(7),
            RegressionMetricKind::Rmse,
            |variant_plan, ctx| {
                if ctx.variant_id.as_ref() == Some(&bad.variant_id) {
                    return Err(error());
                }
                SequentialScheduler
                    .execute_campaign_phase(variant_plan, &controllers, ctx, Phase::FitCv)
                    .map(|_| ())
            },
        )
        .unwrap_err()
    };

    let error = run(|| DagMlError::RuntimeValidation("too many components\n".to_string()));
    let message = match error {
        DagMlError::RuntimeValidation(message) => message,
        other => panic!("the kind of the error changed: {other}"),
    };
    let (cause, variant) = message.split_once('\n').unwrap();
    assert_eq!(cause, "too many components");
    assert_eq!(
        variant,
        format!(
            "This error occurred in variant `{}` (n_components=1.0, tag=\"one\")",
            bad.variant_id
        )
    );

    // Other kinds keep their own report.
    let error = run(|| DagMlError::OofValidation("no prediction".to_string()));
    assert!(matches!(error, DagMlError::OofValidation(message) if message == "no prediction"));
}

struct FailingOperator(ControllerId);

impl RuntimeController for FailingOperator {
    fn controller_id(&self) -> &ControllerId {
        &self.0
    }

    fn invoke(&self, _task: &NodeTask) -> Result<NodeResult> {
        Err(DagMlError::operator_failure(
            "no fit",
            "ValueError: no fit.",
        ))
    }
}

/// A fold can be left out of a comparison, and a refit can fail alone. Nothing else can.
#[test]
fn an_operator_failure_keeps_its_kind_in_a_training_only() {
    let mut manifests = crate::controller::ControllerRegistry::new();
    let mut controllers = RuntimeControllerRegistry::new();
    for (id, kind) in [
        ("controller:transform", NodeKind::Transform),
        ("controller:model", NodeKind::Model),
    ] {
        let mut manifest = controller_manifest(id, kind);
        manifest.supported_phases = BTreeSet::from([Phase::FitCv, Phase::Refit, Phase::Predict]);
        manifests.register(manifest).unwrap();
        let id = ControllerId::new(id).unwrap();
        controllers.register(Box::new(FailingOperator(id))).unwrap();
    }
    let run = |folds: bool, phase: Phase, parallel: bool| {
        let mut campaign = variant_scoring_campaign(vec![("only", 0.0)]);
        if !folds {
            campaign.split_invocation = None;
        }
        let plan = build_execution_plan("plan:kind", simple_graph(), campaign, &manifests);
        let mut ctx = RunContext::new(RunId::new("run:kind").unwrap(), Some(7));
        let plan = plan.unwrap();
        if parallel {
            ParallelScheduler::new(2).unwrap().execute_campaign_phase(
                &plan,
                &controllers,
                &mut ctx,
                phase,
            )
        } else {
            SequentialScheduler.execute_campaign_phase(&plan, &controllers, &mut ctx, phase)
        }
        .unwrap_err()
    };
    for parallel in [false, true] {
        let error = run(true, Phase::FitCv, parallel);
        assert_eq!(error.context()["error"], "ValueError: no fit, fold 0");
        // A refit, a refit without a splitter, a prediction and a full train.
        for (folds, phase, code) in [
            (true, Phase::Refit, "operator_failure"),
            (false, Phase::Refit, "operator_failure"),
            (false, Phase::Predict, "runtime_validation"),
            (false, Phase::FitCv, "runtime_validation"),
        ] {
            let error = run(folds, phase, parallel);
            assert_eq!(error.code(), code, "{phase:?}");
            assert_eq!(error.to_string(), "runtime validation failed: no fit");
        }
    }
}

/// Without targets the caller refits its default variant, so a failure of
/// another one cannot be left out.
#[test]
fn a_failed_variant_stops_a_search_without_targets() {
    let campaign = variant_scoring_campaign(vec![("good", 0.0), ("bad", 1.0)]);
    let plan =
        build_execution_plan("plan:no.targets", simple_graph(), campaign, &manifests()).unwrap();
    for failing in &plan.variants {
        let error = select_best_variant_by_cv(
            &plan,
            &RunId::new("run:no.targets").unwrap(),
            Some(7),
            crate::metrics::RegressionMetricKind::Rmse,
            |_, ctx| match ctx.variant_id.as_ref() == Some(&failing.variant_id) {
                true => Err(DagMlError::operator_failure("no fit", "ValueError: no fit")),
                false => Ok(()),
            },
        )
        .unwrap_err();
        assert_eq!(error.code(), "operator_failure");
    }
}
