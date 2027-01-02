use super::*;

/// A `PredictionJoin` *fusion* (late-fusion averaging) merge node over N
/// duplication branches. `merge_mode="fusion"` marks it for the native fusion
/// reassembly that averages each sample's branch predictions (vs concat's
/// disjoint reassembly).
pub(super) fn fusion_merge_node(node_id: &str, branch_ids: &[&str], merge_mode: &str) -> NodeSpec {
    let mut node = node(
        node_id,
        NodeKind::PredictionJoin,
        branch_ids
            .iter()
            .map(|branch| port(&format!("oof_{branch}"), PortKind::Prediction))
            .collect(),
        vec![port("oof", PortKind::Prediction)],
    );
    node.metadata.insert(
        "merge_mode".to_string(),
        serde_json::Value::String(merge_mode.to_string()),
    );
    node
}

/// A duplication-branch model node: a plain Model node (no branch_view, so it
/// covers the FULL fold validation set — the duplication shape `[[A],[B]]`).
pub(super) fn duplication_model_node(node_id: &str) -> NodeSpec {
    node(
        node_id,
        NodeKind::Model,
        vec![port("x", PortKind::Data)],
        vec![port("oof", PortKind::Prediction)],
    )
}

/// A duplication-branch controller for the fusion tests: it emits ONE full-fold
/// `Validation` OOF block over the fold's validation set (read from the
/// validation data view — duplication branches see the whole fold), with a
/// per-node constant value `offsets[node_id]`, plus matching per-sample `y_true`.
/// `skip` names (node_id, sample) pairs that the branch does NOT predict, used to
/// drive asymmetric coverage — that sample is then averaged over the remaining
/// branch(es) only.
struct FusionBranchController {
    id: ControllerId,
    handle: u64,
    /// node_id -> the constant prediction value this branch emits per sample.
    offsets: BTreeMap<String, f64>,
    /// (node_id, sample_id) pairs the branch deliberately does not cover.
    skip: BTreeSet<(String, String)>,
}

impl RuntimeController for FusionBranchController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let node_id = task.node_plan.node_id.to_string();
        let fold_label = task
            .fold_id
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_else(|| "nofold".to_string());
        let validation_view = task
            .data_views
            .iter()
            .find(|(_, view)| view.partition == DataRequestPartition::FoldValidation)
            .map(|(_, view)| view);
        // Duplication branch: cover the FULL fold validation set (minus any skips).
        let fold_validation_ids: Vec<String> = validation_view
            .and_then(|view| view.sample_ids.clone())
            .unwrap_or_default()
            .iter()
            .map(ToString::to_string)
            .filter(|sample| !self.skip.contains(&(node_id.clone(), sample.clone())))
            .collect();
        let value = *self.offsets.get(&node_id).unwrap_or(&0.0);

        let prediction_output = HandleRef {
            handle: self.handle,
            kind: HandleKind::Prediction,
            owner_controller: self.id.clone(),
        };
        let data_output = HandleRef {
            handle: self.handle,
            kind: HandleKind::Data,
            owner_controller: self.id.clone(),
        };
        let (predictions, regression_targets) =
            if task.phase == Phase::FitCv && !fold_validation_ids.is_empty() {
                let preds = vec![PredictionBlock {
                    prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                    producer_node: task.node_plan.node_id.clone(),
                    producer_port: None,
                    partition: PredictionPartition::Validation,
                    fold_id: task.fold_id.clone(),
                    sample_ids: fold_validation_ids
                        .iter()
                        .map(|s| SampleId::new(s).unwrap())
                        .collect(),
                    values: fold_validation_ids.iter().map(|_| vec![value]).collect(),
                    target_names: vec!["y".to_string()],
                }];
                // Ground truth is the sample's numeric suffix — identical across
                // branches (a sample's y_true is fold/branch-independent).
                let targets = vec![crate::metrics::RegressionTargetBlock {
                    validity_masks: None,
                    level: PredictionLevel::Sample,
                    unit_ids: fold_validation_ids
                        .iter()
                        .map(|s| {
                            crate::aggregation::PredictionUnitId::Sample(SampleId::new(s).unwrap())
                        })
                        .collect(),
                    values: fold_validation_ids
                        .iter()
                        .map(|s| vec![ScoringBranchController::y_true(s)])
                        .collect(),
                    target_names: vec!["y".to_string()],
                }];
                (preds, targets)
            } else {
                (Vec::new(), Vec::new())
            };
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: Vec::new(),
            consumed_data_views: std::collections::BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([
                ("pred".to_string(), prediction_output.clone()),
                ("oof".to_string(), prediction_output),
                ("x".to_string(), data_output),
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
                record_id: LineageId::new(format!("lineage:{node_id}:{fold_label}")).unwrap(),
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

/// A 2-branch duplication + fusion-merge plan over a 2-fold KFold (4 samples),
/// both branches on the FULL data. Returns plan + provider; the caller registers
/// the runtime controllers.
fn fusion_merge_plan_and_provider(plan_id: &str) -> (ExecutionPlan, InMemoryDataProvider) {
    let node_a = duplication_model_node("model:dup__A");
    let node_b = duplication_model_node("model:dup__B");
    let merge = fusion_merge_node("merge:dup", &["model:dup__A", "model:dup__B"], "fusion");
    let graph = GraphSpec {
        id: format!("graph:{plan_id}"),
        interface: GraphInterface::default(),
        nodes: vec![node_a, node_b, merge],
        edges: vec![
            branch_to_merge_edge("model:dup__A", "merge:dup"),
            branch_to_merge_edge("model:dup__B", "merge:dup"),
        ],
        search_space_fingerprint: None,
        metadata: BTreeMap::new(),
    };
    let id_a = NodeId::new("model:dup__A").unwrap();
    let id_b = NodeId::new("model:dup__B").unwrap();
    let samples: Vec<SampleId> = ["sample:1", "sample:2", "sample:3", "sample:4"]
        .iter()
        .map(|s| SampleId::new(*s).unwrap())
        .collect();
    let fold_set = FoldSet {
        id: format!("folds:{plan_id}"),
        sample_ids: samples.clone(),
        folds: vec![
            FoldAssignment {
                fold_id: FoldId::new("fold:0").unwrap(),
                train_sample_ids: vec![samples[2].clone(), samples[3].clone()],
                validation_sample_ids: vec![samples[0].clone(), samples[1].clone()],
                metadata: BTreeMap::new(),
            },
            FoldAssignment {
                fold_id: FoldId::new("fold:1").unwrap(),
                train_sample_ids: vec![samples[0].clone(), samples[1].clone()],
                validation_sample_ids: vec![samples[2].clone(), samples[3].clone()],
                metadata: BTreeMap::new(),
            },
        ],
        sample_groups: BTreeMap::new(),
        partition_mode: FoldPartitionMode::Partition,
        train_exclusion: FoldTrainExclusion::Relations,
        target_missing_sample_ids: Vec::new(),
    };
    let campaign = CampaignSpec {
        inner_cv: None,
        id: format!("campaign:{plan_id}"),
        root_seed: Some(7),
        leakage_policy: Default::default(),
        aggregation_policy: Default::default(),
        split_invocation: Some(SplitInvocation {
            split_record: None,
            refit_scope: Default::default(),
            id: format!("split:{plan_id}"),
            controller_id: None,
            leakage_policy: Default::default(),
            params: BTreeMap::new(),
            fold_set: Some(fold_set.into()),
        }),
        generation: Default::default(),
        shape_plans: BTreeMap::new(),
        data_bindings: BTreeMap::from([
            (id_a.clone(), vec![data_binding(&id_a)]),
            (id_b.clone(), vec![data_binding(&id_b)]),
        ]),
        branch_view_plans: Vec::new(),
        metadata: BTreeMap::new(),
    };
    let mut registry = ControllerRegistry::new();
    registry
        .register(controller_manifest("controller:model", NodeKind::Model))
        .unwrap();
    registry
        .register(merge_controller_manifest("controller:merge"))
        .unwrap();
    let plan = build_execution_plan(plan_id, graph, campaign, &registry).unwrap();
    let envelope = sample_relations_envelope(&[
        ("sample:1", "A"),
        ("sample:2", "B"),
        ("sample:3", "A"),
        ("sample:4", "B"),
    ]);
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data").unwrap(),
        envelope,
    )
    .unwrap();
    (plan, provider)
}

#[test]
fn fusion_merge_averages_duplication_branch_oof_including_asymmetric_coverage() {
    // A 2-branch DUPLICATION ([[A],[B]]) + late-fusion merge: both models fit on
    // the FULL data and emit full-fold OOF; the merge AVERAGES their held-out
    // predictions per sample (distinct from concat's disjoint reassembly). Branch
    // A always predicts 10.0; branch B predicts 20.0 but DELIBERATELY SKIPS
    // sample:1 (asymmetric coverage). So sample:1 averages over A only (=10.0)
    // while every other sample averages A+B (=15.0).
    let (plan, provider) = fusion_merge_plan_and_provider("plan:fusion.avg");
    let merge_id = NodeId::new("merge:dup").unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(FusionBranchController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 1,
            offsets: BTreeMap::from([
                ("model:dup__A".to_string(), 10.0),
                ("model:dup__B".to_string(), 20.0),
            ]),
            skip: BTreeSet::from([("model:dup__B".to_string(), "sample:1".to_string())]),
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:fusion.avg").unwrap(), Some(7));

    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();

    // The merge emits one fused OOF block per fold, each covering the full fold
    // validation set (the union of branch coverage), each sample exactly once.
    let merge_blocks: Vec<&PredictionBlock> = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| block.producer_node == merge_id)
        .collect();
    assert_eq!(
        merge_blocks.len(),
        2,
        "fusion merge emits one fused OOF block per fold"
    );

    // Collect every fused (sample -> value) across folds.
    let fused: BTreeMap<String, f64> = merge_blocks
        .iter()
        .flat_map(|block| {
            block
                .sample_ids
                .iter()
                .zip(&block.values)
                .map(|(sample, row)| (sample.to_string(), row[0]))
        })
        .collect();
    // sample:1 was predicted by A only (B skipped it) -> average over A: 10.0.
    assert!(
        (fused["sample:1"] - 10.0).abs() < 1e-9,
        "asymmetric: sample:1 averages over the covering branch (A) only"
    );
    // Every other sample was predicted by both A (10) and B (20) -> mean 15.0.
    for sample in ["sample:2", "sample:3", "sample:4"] {
        assert!(
            (fused[sample] - 15.0).abs() < 1e-9,
            "{sample} averages both branches: (10+20)/2 = 15"
        );
    }

    // The fused output covers the full sample universe exactly once across folds
    // and passes the normal full-fold OOF completeness validation.
    let mut covered: Vec<String> = fused.keys().cloned().collect();
    covered.sort();
    assert_eq!(
        covered,
        vec![
            "sample:1".to_string(),
            "sample:2".to_string(),
            "sample:3".to_string(),
            "sample:4".to_string()
        ],
        "the fused OOF covers every sample exactly once"
    );
    let fold_set = plan.fold_set.as_ref().unwrap();
    crate::oof::validate_prediction_blocks_against_folds(fold_set, &[(*merge_blocks[0]).clone()])
        .expect("fused OOF block passes full-fold completeness");
    crate::oof::validate_prediction_blocks_against_folds(fold_set, &[(*merge_blocks[1]).clone()])
        .expect("fused OOF block passes full-fold completeness");

    // LEAKAGE: the fused block is a Validation (held-out) producer for the merge.
    for block in &merge_blocks {
        assert_eq!(
            block.partition,
            PredictionPartition::Validation,
            "fusion averages held-out OOF, never train predictions"
        );
    }

    // The merge is SCORED both per-fold and cross-fold (branches emit matching
    // y_true, reassembled onto the merge producer).
    ctx.collect_cross_fold_validation_scores(plan_oof_partition_mode(&plan))
        .unwrap();
    let avg: Vec<&crate::metrics::RegressionMetricReport> = ctx
        .score_collector
        .iter()
        .filter(|report| {
            report.producer_node == merge_id
                && report
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| fold.as_str() == "avg")
        })
        .collect();
    assert_eq!(
        avg.len(),
        1,
        "fusion merge producer has one cross-fold OOF average"
    );
    assert_eq!(
        avg[0].row_count, 4,
        "the merge OOF average covers the full universe"
    );

    // The merge lineage links both contributing branches per fold.
    let merge_lineage = ctx
        .lineage
        .records()
        .find(|record| {
            record.node_id == merge_id && record.fold_id.as_ref().unwrap().as_str() == "fold:0"
        })
        .expect("fusion merge recorded lineage");
    assert_eq!(
        merge_lineage.input_lineage.len(),
        2,
        "fusion merge lineage references both branch producers for the fold"
    );
}

#[test]
fn fusion_proba_mean_merge_averages_and_renormalizes_class_probabilities() {
    // The classification analogue: merge_mode="fusion_proba_mean" averages each
    // sample's per-class probability rows across duplication branches and
    // renormalizes to a valid distribution. Branch A emits [0.8, 0.2]; branch B
    // emits [0.4, 0.6]; the fused row is [0.6, 0.4] (mean, already summing to 1).
    let node_a = duplication_model_node("model:dup__A");
    let node_b = duplication_model_node("model:dup__B");
    let merge = fusion_merge_node(
        "merge:dup",
        &["model:dup__A", "model:dup__B"],
        "fusion_proba_mean",
    );
    let graph = GraphSpec {
        id: "graph:fusion.proba".to_string(),
        interface: GraphInterface::default(),
        nodes: vec![node_a, node_b, merge],
        edges: vec![
            branch_to_merge_edge("model:dup__A", "merge:dup"),
            branch_to_merge_edge("model:dup__B", "merge:dup"),
        ],
        search_space_fingerprint: None,
        metadata: BTreeMap::new(),
    };
    let id_a = NodeId::new("model:dup__A").unwrap();
    let id_b = NodeId::new("model:dup__B").unwrap();
    let samples: Vec<SampleId> = ["sample:1", "sample:2"]
        .iter()
        .map(|s| SampleId::new(*s).unwrap())
        .collect();
    // Two disjoint folds (LOO over the 2 samples); each branch emits a proba row
    // for the fold's validated sample, and the merge fuses per fold.
    let fold_set = FoldSet {
        id: "folds:fusion.proba".to_string(),
        sample_ids: samples.clone(),
        folds: vec![
            FoldAssignment {
                fold_id: FoldId::new("fold:0").unwrap(),
                train_sample_ids: vec![samples[1].clone()],
                validation_sample_ids: vec![samples[0].clone()],
                metadata: BTreeMap::new(),
            },
            FoldAssignment {
                fold_id: FoldId::new("fold:1").unwrap(),
                train_sample_ids: vec![samples[0].clone()],
                validation_sample_ids: vec![samples[1].clone()],
                metadata: BTreeMap::new(),
            },
        ],
        sample_groups: BTreeMap::new(),
        partition_mode: FoldPartitionMode::Partition,
        train_exclusion: FoldTrainExclusion::Relations,
        target_missing_sample_ids: Vec::new(),
    };
    let campaign = CampaignSpec {
        inner_cv: None,
        id: "campaign:fusion.proba".to_string(),
        root_seed: Some(7),
        leakage_policy: Default::default(),
        aggregation_policy: Default::default(),
        split_invocation: Some(SplitInvocation {
            split_record: None,
            refit_scope: Default::default(),
            id: "split:fusion.proba".to_string(),
            controller_id: None,
            leakage_policy: Default::default(),
            params: BTreeMap::new(),
            fold_set: Some(fold_set.into()),
        }),
        generation: Default::default(),
        shape_plans: BTreeMap::new(),
        data_bindings: BTreeMap::from([
            (id_a.clone(), vec![data_binding(&id_a)]),
            (id_b.clone(), vec![data_binding(&id_b)]),
        ]),
        branch_view_plans: Vec::new(),
        metadata: BTreeMap::new(),
    };
    let mut registry = ControllerRegistry::new();
    registry
        .register(controller_manifest("controller:model", NodeKind::Model))
        .unwrap();
    registry
        .register(merge_controller_manifest("controller:merge"))
        .unwrap();
    let plan = build_execution_plan("plan:fusion.proba", graph, campaign, &registry).unwrap();
    let envelope = sample_relations_envelope(&[("sample:1", "A"), ("sample:2", "B")]);
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data").unwrap(),
        envelope,
    )
    .unwrap();

    let merge_id = NodeId::new("merge:dup").unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(ProbaBranchController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 1,
            rows: BTreeMap::from([
                ("model:dup__A".to_string(), vec![0.8, 0.2]),
                ("model:dup__B".to_string(), vec![0.4, 0.6]),
            ]),
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:fusion.proba").unwrap(), Some(7));

    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();

    let merge_blocks: Vec<&PredictionBlock> = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| block.producer_node == merge_id)
        .collect();
    assert_eq!(merge_blocks.len(), 2, "one fused proba block per fold");
    for block in &merge_blocks {
        for row in &block.values {
            assert!(
                (row[0] - 0.6).abs() < 1e-9 && (row[1] - 0.4).abs() < 1e-9,
                "fused proba row is the renormalized mean [0.6, 0.4], got {row:?}"
            );
            assert!(
                (row.iter().sum::<f64>() - 1.0).abs() < 1e-9,
                "fused proba row is a valid distribution (sums to 1)"
            );
        }
    }
}

/// A duplication-branch controller emitting a full-fold `Validation` block whose
/// rows are a per-node per-class probability vector (`rows[node_id]`), for the
/// proba-mean fusion test.
struct ProbaBranchController {
    id: ControllerId,
    handle: u64,
    rows: BTreeMap<String, Vec<f64>>,
}

impl RuntimeController for ProbaBranchController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let node_id = task.node_plan.node_id.to_string();
        let fold_label = task
            .fold_id
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_else(|| "nofold".to_string());
        let fold_validation_ids: Vec<SampleId> = task
            .data_views
            .iter()
            .find(|(_, view)| view.partition == DataRequestPartition::FoldValidation)
            .and_then(|(_, view)| view.sample_ids.clone())
            .unwrap_or_default();
        let row = self.rows.get(&node_id).cloned().unwrap_or_default();
        let prediction_output = HandleRef {
            handle: self.handle,
            kind: HandleKind::Prediction,
            owner_controller: self.id.clone(),
        };
        let predictions = if task.phase == Phase::FitCv && !fold_validation_ids.is_empty() {
            vec![PredictionBlock {
                prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: task.fold_id.clone(),
                sample_ids: fold_validation_ids.clone(),
                values: fold_validation_ids.iter().map(|_| row.clone()).collect(),
                target_names: vec!["c0".to_string(), "c1".to_string()],
            }]
        } else {
            Vec::new()
        };
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: Vec::new(),
            consumed_data_views: std::collections::BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([
                ("pred".to_string(), prediction_output.clone()),
                ("oof".to_string(), prediction_output),
            ]),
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
                record_id: LineageId::new(format!("lineage:{node_id}:{fold_label}")).unwrap(),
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

/// Class ids of the columns, which are the classes of the training rows.
const CLASSES: [f64; 3] = [1.0, 2.0, 4.0];

/// A classifier branch emitting scored class ids on `oof`, its distribution on
/// the auxiliary `probabilities` port and the label truth, for label fusion.
struct LabelProbaBranchController {
    id: ControllerId,
    rows: BTreeMap<String, Vec<f64>>,
    truth: BTreeMap<String, f64>,
    emit_labels: bool,
}

impl RuntimeController for LabelProbaBranchController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let node_id = task.node_plan.node_id.to_string();
        let samples: Vec<SampleId> = task
            .data_views
            .values()
            .find(|view| view.partition == DataRequestPartition::FoldValidation)
            .and_then(|view| view.sample_ids.clone())
            .unwrap_or_default();
        let row = self.rows[&node_id].clone();
        let label = CLASSES[super::super::merge::class_id_of_distribution(&row)];
        let block = |port: &str, values: Vec<Vec<f64>>, names: Vec<String>| PredictionBlock {
            prediction_id: Some(format!("pred:{node_id}:{port}")),
            producer_node: task.node_plan.node_id.clone(),
            producer_port: Some(port.to_string()),
            partition: PredictionPartition::Validation,
            fold_id: task.fold_id.clone(),
            sample_ids: samples.clone(),
            values: values.into(),
            target_names: names,
        };
        let mut predictions = Vec::new();
        let mut regression_targets = Vec::new();
        if task.phase == Phase::FitCv && !samples.is_empty() {
            if self.emit_labels {
                predictions.push(block(
                    "oof",
                    samples.iter().map(|_| vec![label]).collect(),
                    vec!["y".into()],
                ));
                regression_targets.push(RegressionTargetBlock {
                    level: PredictionLevel::Sample,
                    unit_ids: samples
                        .iter()
                        .cloned()
                        .map(PredictionUnitId::Sample)
                        .collect(),
                    values: samples
                        .iter()
                        .map(|sample| vec![self.truth[sample.as_str()]])
                        .collect(),
                    validity_masks: None,
                    target_names: vec!["y".into()],
                });
            }
            predictions.push(block(
                "probabilities",
                samples.iter().map(|_| row.clone()).collect(),
                CLASSES.map(|class| class.to_string()).to_vec(),
            ));
        }
        let handle = HandleRef {
            handle: 1,
            kind: HandleKind::Prediction,
            owner_controller: self.id.clone(),
        };
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: predictions
                .iter()
                .filter(|_| self.emit_labels)
                .filter(|block| block.producer_port.as_deref() == Some("probabilities"))
                .map(|block| ClassificationProbabilityBlock {
                    producer_node: block.producer_node.clone(),
                    producer_port: Some("oof".into()),
                    partition: block.partition.clone(),
                    fold_id: block.fold_id.clone(),
                    sample_ids: block.sample_ids.clone(),
                    class_labels: CLASSES.to_vec(),
                    values: block.values.clone(),
                    point_is_class_label: true,
                })
                .collect(),
            consumed_data_views: BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([
                ("oof".to_string(), handle.clone()),
                ("probabilities".to_string(), handle),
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
                    "lineage:{node_id}:{}",
                    task.fold_id.as_ref().map_or("full", |fold| fold.as_str())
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

fn run_label_fusion(emit_labels: bool) -> Result<RunContext> {
    let classifier = |id: &str| {
        let mut node = node(
            id,
            NodeKind::Model,
            vec![port("x", PortKind::Data)],
            vec![
                port("oof", PortKind::Prediction),
                port("probabilities", PortKind::Prediction),
            ],
        );
        // Without labels the distributions are an ordinary declared output.
        if emit_labels {
            node.metadata.insert(
                "auxiliary_prediction_ports".into(),
                serde_json::json!(["probabilities"]),
            );
        }
        node
    };
    let mut merge = node(
        "merge:mean",
        NodeKind::PredictionJoin,
        ["A", "B"]
            .iter()
            .map(|branch| port(&format!("oof_model:{branch}"), PortKind::Prediction))
            .collect(),
        vec![
            port("prediction", PortKind::Prediction),
            port("probabilities", PortKind::Prediction),
        ],
    );
    merge.metadata.insert(
        "merge_mode".into(),
        serde_json::json!(crate::dsl::FUSION_PROBA_MEAN_LABEL),
    );
    merge.metadata.insert(
        "auxiliary_prediction_ports".into(),
        serde_json::json!(["probabilities"]),
    );
    let edge = |branch: &str| {
        let mut edge = branch_to_merge_edge(branch, "merge:mean");
        edge.source.port_name = "probabilities".into();
        edge
    };
    let graph = GraphSpec {
        id: "graph:fusion.label".to_string(),
        interface: GraphInterface::default(),
        nodes: vec![classifier("model:A"), classifier("model:B"), merge],
        edges: vec![edge("model:A"), edge("model:B")],
        search_space_fingerprint: None,
        metadata: BTreeMap::new(),
    };
    let samples: Vec<SampleId> = ["sample:1", "sample:2"]
        .iter()
        .map(|s| SampleId::new(*s).unwrap())
        .collect();
    let fold = |index: usize| FoldAssignment {
        fold_id: FoldId::new(format!("fold:{index}")).unwrap(),
        train_sample_ids: vec![samples[1 - index].clone()],
        validation_sample_ids: vec![samples[index].clone()],
        metadata: BTreeMap::new(),
    };
    let fold_set = FoldSet {
        id: "folds:fusion.label".to_string(),
        sample_ids: samples.clone(),
        folds: vec![fold(0), fold(1)],
        sample_groups: BTreeMap::new(),
        partition_mode: FoldPartitionMode::Partition,
        train_exclusion: FoldTrainExclusion::Relations,
        target_missing_sample_ids: Vec::new(),
    };
    let (id_a, id_b) = (
        NodeId::new("model:A").unwrap(),
        NodeId::new("model:B").unwrap(),
    );
    let campaign = CampaignSpec {
        inner_cv: None,
        id: "campaign:fusion.label".to_string(),
        root_seed: Some(7),
        leakage_policy: Default::default(),
        aggregation_policy: Default::default(),
        split_invocation: Some(SplitInvocation {
            split_record: None,
            refit_scope: Default::default(),
            id: "split:fusion.label".to_string(),
            controller_id: None,
            leakage_policy: Default::default(),
            params: BTreeMap::new(),
            fold_set: Some(fold_set.into()),
        }),
        generation: Default::default(),
        shape_plans: BTreeMap::new(),
        data_bindings: BTreeMap::from([
            (id_a.clone(), vec![data_binding(&id_a)]),
            (id_b.clone(), vec![data_binding(&id_b)]),
        ]),
        branch_view_plans: Vec::new(),
        metadata: BTreeMap::new(),
    };
    let mut registry = ControllerRegistry::new();
    registry
        .register(controller_manifest("controller:model", NodeKind::Model))
        .unwrap();
    registry
        .register(merge_controller_manifest("controller:merge"))
        .unwrap();
    let plan = build_execution_plan("plan:fusion.label", graph, campaign, &registry).unwrap();
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data").unwrap(),
        sample_relations_envelope(&[("sample:1", "A"), ("sample:2", "B")]),
    )
    .unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(LabelProbaBranchController {
            id: ControllerId::new("controller:model").unwrap(),
            // A favours class 1, B class 4; their mean [0.4, 0.2, 0.4] ties.
            rows: BTreeMap::from([
                ("model:A".to_string(), vec![0.7, 0.2, 0.1]),
                ("model:B".to_string(), vec![0.1, 0.2, 0.7]),
            ]),
            truth: BTreeMap::from([("sample:1".into(), 1.0), ("sample:2".into(), 4.0)]),
            emit_labels,
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:fusion.label").unwrap(), Some(7));
    SequentialScheduler.execute_campaign_phase_with_data_provider(
        &plan,
        &controllers,
        &provider,
        &mut ctx,
        Phase::FitCv,
    )?;
    ctx.collect_cross_fold_validation_scores(plan_oof_partition_mode(&plan))?;
    Ok(ctx)
}

#[test]
fn fusion_proba_mean_label_scores_argmax_class_ids_and_keeps_the_mean_distribution() {
    let ctx = run_label_fusion(true).unwrap();
    let merge_id = NodeId::new("merge:mean").unwrap();
    let blocks = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| block.producer_node == merge_id)
        .collect::<Vec<_>>();
    assert_eq!(
        blocks.len(),
        4,
        "one label and one distribution block per fold"
    );
    for block in &blocks {
        assert_eq!(block.partition, PredictionPartition::Validation);
        match block.producer_port.as_deref() {
            // The tied mean resolves deterministically to the lowest class id.
            Some("prediction") => {
                assert_eq!(block.values, vec![vec![1.0]]);
                assert_eq!(block.target_names, vec!["y".to_string()]);
            }
            Some("probabilities") => {
                let row = &block.values[0];
                assert!((row[0] - 0.4).abs() < 1e-12 && (row[1] - 0.2).abs() < 1e-12);
                assert_eq!(block.target_names, ["1", "2", "4"]);
            }
            other => panic!("unexpected merge port {other:?}"),
        }
    }
    let evidence = ctx.classification_probability_blocks.iter();
    let evidence = evidence.filter(|block| block.producer_node == merge_id);
    let evidence = evidence.collect::<Vec<_>>();
    assert_eq!(evidence.len(), 2);
    for block in evidence {
        assert_eq!(block.class_labels, CLASSES);
        assert_eq!(block.producer_port.as_deref(), Some("prediction"));
        assert!((block.values[0][0] - 0.4).abs() < 1e-12);
    }
    let average = ctx
        .score_collector
        .iter()
        .find(|report| {
            report.producer_node == merge_id
                && report
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| fold.as_str() == "avg")
        })
        .expect("label fusion is scored against the branches' label truth");
    assert_eq!(average.producer_port.as_deref(), Some("prediction"));
    assert_eq!(average.metrics["accuracy"], 0.5);
    assert_eq!(average.metrics["balanced_accuracy"], 0.5);
    assert!(ctx.score_collector.iter().all(|report| {
        report.producer_node != merge_id || report.producer_port.as_deref() == Some("prediction")
    }));
}

#[test]
fn fusion_proba_mean_label_refuses_branches_without_scored_class_ids() {
    let Err(error) = run_label_fusion(false) else {
        panic!("labels are required");
    };
    assert!(error
        .to_string()
        .contains("needs exactly one scored single-target class-id block"));
}

/// The training rows of a group can lack a class of the other groups.
#[test]
fn joined_groups_have_the_classes_of_all_groups() {
    let id = |name: &str| SampleId::new(name).unwrap();
    let block = |name: &str, class_labels: [f64; 2]| ClassificationProbabilityBlock {
        producer_node: NodeId::new("model:A").unwrap(),
        producer_port: Some("oof".into()),
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        sample_ids: vec![id(name)],
        class_labels: class_labels.to_vec(),
        values: vec![vec![0.25, 0.75]].into(),
        point_is_class_label: true,
    };
    let (a, b) = (block("s:1", [1.0, 2.0]), block("s:2", [0.0, 2.0]));
    let join = |ids: &[SampleId]| super::super::merge::join_class_rows(&[&a, &b], ids);
    let (labels, rows) = join(&[id("s:2"), id("s:1")]).unwrap();
    assert_eq!(labels, [0.0, 1.0, 2.0]);
    assert_eq!(rows, [[0.25, 0.0, 0.75], [0.0, 0.25, 0.75]]);
    assert!(join(&[id("s:3")]).is_none());
}

#[test]
fn label_fusion_argmax_takes_the_lowest_tied_column() {
    use super::super::merge::class_id_of_distribution;
    assert_eq!(class_id_of_distribution(&[0.2, 0.5, 0.3]), 1);
    assert_eq!(class_id_of_distribution(&[0.4, 0.2, 0.4]), 0);
    assert_eq!(class_id_of_distribution(&[0.25, 0.375, 0.375]), 1);
}
