use super::*;

/// A model controller manifest that supports FIT_CV AND REFIT/PREDICT, so the
/// base branch nodes run in REFIT/PREDICT (the default `controller_manifest` is
/// FIT_CV-only). Used by the off-fold (test/predict) merge tests.
fn refit_capable_model_manifest(id: &str) -> ControllerManifest {
    let mut manifest = controller_manifest(id, NodeKind::Model);
    manifest.supported_phases = BTreeSet::from([Phase::FitCv, Phase::Refit, Phase::Predict]);
    manifest
}

/// Like [`scoring_merge_plan_and_provider`] but the model manifest supports
/// FIT_CV + REFIT + PREDICT, so the base branch nodes also run off-fold (REFIT
/// predicts the held-out test set). Used by the off-fold merge tests.
fn refit_merge_plan_and_provider(plan_id: &str) -> (ExecutionPlan, InMemoryDataProvider) {
    refit_concat_fixture(plan_id, None)
}

fn refit_concat_fixture(
    plan_id: &str,
    profile: Option<&str>,
) -> (ExecutionPlan, InMemoryDataProvider) {
    let node_a = branch_model_node("model:site__A", "A");
    let node_b = branch_model_node("model:site__B", "B");
    let mut merge = concat_merge_node("merge:sites", &["model:site__A", "model:site__B"]);
    if let Some(profile) = profile {
        merge
            .metadata
            .insert("refit_prediction_partition".into(), json!(profile));
    }
    let graph = GraphSpec {
        id: format!("graph:{plan_id}"),
        interface: GraphInterface::default(),
        nodes: vec![node_a, node_b, merge],
        edges: vec![
            branch_to_merge_edge("model:site__A", "merge:sites"),
            branch_to_merge_edge("model:site__B", "merge:sites"),
        ],
        search_space_fingerprint: None,
        metadata: BTreeMap::new(),
    };
    let id_a = NodeId::new("model:site__A").unwrap();
    let id_b = NodeId::new("model:site__B").unwrap();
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
        .register(refit_capable_model_manifest("controller:model"))
        .unwrap();
    registry
        .register(merge_controller_manifest("controller:merge"))
        .unwrap();
    let plan = build_execution_plan(plan_id, graph, campaign, &registry).unwrap();
    let mut relations = vec![
        ("sample:1", "A"),
        ("sample:2", "B"),
        ("sample:3", "A"),
        ("sample:4", "B"),
    ];
    if profile == Some("final_and_test") {
        relations.extend([("sample:5", "A"), ("sample:6", "B")]);
    }
    let envelope = sample_relations_envelope(&relations);
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data").unwrap(),
        envelope,
    )
    .unwrap();
    (plan, provider)
}

/// A branch controller that emits per-partition OOF in FIT_CV (like
/// [`ScoringBranchController`]) AND, in REFIT, a `Test`-partition block over the
/// FULL-train view samples filtered to its site (the held-out test predictions a
/// base branch makes after refit), with matching `y_true`. The off-fold merge
/// reassembly reads exactly those REFIT `Test` blocks. `value_offset` lets a test
/// inject a per-site constant so the merged output is checkable; `0.0` makes the
/// prediction equal `y_true` (RMSE 0).
struct OffFoldScoringController {
    id: ControllerId,
    handle: u64,
    /// sample_id -> site (A/B), so a branch keeps only its partition's samples.
    sample_sites: BTreeMap<String, String>,
    /// constant added to every prediction (0.0 -> prediction == y_true).
    value_offset: f64,
}

impl RuntimeController for OffFoldScoringController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let fold_label = task
            .fold_id
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_else(|| "nofold".to_string());
        // FIT_CV reads the fold-validation view; REFIT reads the full-train view.
        // The PREDICT view carries no sample ids (new data), so PREDICT derives the
        // universe from the configured sites instead.
        let request_partition = match task.phase {
            Phase::FitCv => DataRequestPartition::FoldValidation,
            Phase::Predict => DataRequestPartition::Predict,
            _ => DataRequestPartition::FullTrain,
        };
        let view = task
            .data_views
            .iter()
            .find(|(_, view)| view.partition == request_partition)
            .map(|(_, view)| view);
        let branch_site = view
            .and_then(|view| view.branch_view.as_ref())
            .and_then(|branch| branch.selector.metadata.get("site"))
            .and_then(serde_json::Value::as_str);
        let view_ids: Vec<String> = match task.phase {
            // PREDICT: the view has no sample ids; use the full configured universe.
            Phase::Predict => self.sample_sites.keys().cloned().collect(),
            _ => view
                .and_then(|view| view.sample_ids.clone())
                .unwrap_or_default()
                .iter()
                .map(ToString::to_string)
                .collect(),
        };
        // Keep only this branch's partition (its site).
        let partition_ids: Vec<String> = match branch_site {
            Some(site) => view_ids
                .into_iter()
                .filter(|sample| {
                    self.sample_sites
                        .get(sample)
                        .map(|s| s == site)
                        .unwrap_or(false)
                })
                .collect(),
            None => view_ids,
        };
        let partition = match task.phase {
            Phase::FitCv => PredictionPartition::Validation,
            Phase::Predict => PredictionPartition::Final,
            _ => PredictionPartition::Test,
        };
        let (predictions, regression_targets) = if !partition_ids.is_empty() {
            let preds = vec![PredictionBlock {
                prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: None,
                partition,
                fold_id: task.fold_id.clone(),
                sample_ids: partition_ids
                    .iter()
                    .map(|s| SampleId::new(s).unwrap())
                    .collect(),
                values: partition_ids
                    .iter()
                    .map(|s| vec![ScoringBranchController::y_true(s) + self.value_offset])
                    .collect(),
                target_names: vec!["y".to_string()],
            }];
            let targets = vec![crate::metrics::RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                unit_ids: partition_ids
                    .iter()
                    .map(|s| {
                        crate::aggregation::PredictionUnitId::Sample(SampleId::new(s).unwrap())
                    })
                    .collect(),
                values: partition_ids
                    .iter()
                    .map(|s| vec![ScoringBranchController::y_true(s)])
                    .collect(),
                target_names: vec!["y".to_string()],
            }];
            (preds, targets)
        } else {
            (Vec::new(), Vec::new())
        };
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
        let variant_label = task
            .variant_id
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_else(|| "base".to_string());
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
                record_id: LineageId::new(format!(
                    "lineage:{}:{variant_label}:{}:{fold_label}",
                    task.node_plan.node_id,
                    task.phase.as_str()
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
fn concat_merge_reassembles_and_scores_refit_test_predictions() {
    // Backlog #16 (a): in REFIT the base branches predict the held-out TEST set
    // (PredictionPartition::Test, no fold). The off-fold concat reassembly must
    // join the disjoint per-site Test predictions into ONE Test block under the
    // merge producer, reassemble their y_true, and have it SCORED — so the concat
    // merge yields a best_rmse in REFIT, not just FIT_CV Validation OOF.
    let (plan, provider) = refit_merge_plan_and_provider("plan:merge.refit");
    let merge_id = NodeId::new("merge:sites").unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(OffFoldScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 1,
            sample_sites: merge_sample_sites(),
            value_offset: 0.0,
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:merge.refit").unwrap(), Some(7));

    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        )
        .unwrap();

    // The merge node emits exactly ONE Test block (no fold), covering the union of
    // the disjoint per-site partitions = the full sample universe.
    let merge_blocks: Vec<&PredictionBlock> = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| block.producer_node == merge_id)
        .collect();
    assert_eq!(
        merge_blocks.len(),
        1,
        "concat merge emits one reassembled REFIT test block"
    );
    let merged = merge_blocks[0];
    assert_eq!(merged.partition, PredictionPartition::Test);
    assert!(merged.fold_id.is_none(), "REFIT test block carries no fold");
    let mut ids: Vec<String> = merged.sample_ids.iter().map(ToString::to_string).collect();
    ids.sort();
    assert_eq!(
        ids,
        vec![
            "sample:1".to_string(),
            "sample:2".to_string(),
            "sample:3".to_string(),
            "sample:4".to_string(),
        ],
        "the reassembled test block covers the full universe exactly once"
    );

    // The merge producer is SCORED on the Test partition (offset 0 -> RMSE 0).
    let test_reports: Vec<&crate::metrics::RegressionMetricReport> = ctx
        .score_collector
        .iter()
        .filter(|report| {
            report.producer_node == merge_id && report.partition == PredictionPartition::Test
        })
        .collect();
    assert_eq!(
        test_reports.len(),
        1,
        "the concat merge produces one scored REFIT test report (best_rmse)"
    );
    assert_eq!(test_reports[0].row_count, 4);
    assert!(
        test_reports[0].metrics["rmse"].abs() < 1e-9,
        "offset 0 -> test RMSE 0"
    );
}

/// A replay whose merge joins the models of the groups declares the order of the request.
#[test]
fn concat_merge_follows_the_declared_order_of_the_request() {
    let (plan, provider) = refit_merge_plan_and_provider("plan:merge.order");
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(OffFoldScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 1,
            sample_sites: merge_sample_sites(),
            value_offset: 0.0,
        }))
        .unwrap();
    let merged = |order: &[&str]| {
        let mut ctx = RunContext::new(RunId::new("run:merge.order").unwrap(), Some(7));
        ctx.request_order = order.iter().map(|id| SampleId::new(*id).unwrap()).collect();
        let phase = Phase::Refit;
        SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut ctx,
                phase,
            )
            .unwrap();
        let mut blocks = ctx.prediction_store.blocks().iter();
        let block = blocks
            .find(|block| block.producer_node.as_str() == "merge:sites")
            .unwrap();
        assert_eq!(ctx.score_collector.last().unwrap().row_count, 4);
        let ids = block.sample_ids.iter().map(ToString::to_string);
        ids.zip(block.values.to_rows()).collect::<Vec<_>>()
    };
    let order = ["sample:4", "sample:1", "sample:3", "sample:2"];
    let (sorted, asked) = (merged(&[]), merged(&order));
    assert!(sorted.is_sorted());
    assert_eq!(
        asked.iter().map(|row| row.0.as_str()).collect::<Vec<_>>(),
        order
    );
    assert!(asked.iter().all(|row| sorted.contains(row)));
}

#[test]
fn concat_merge_final_and_test_uses_current_refit_cohorts() {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Case {
        Both,
        SparseTest,
        NoTest,
        WrongFinal,
        Overlap,
    }

    struct SplitRefitController {
        inner: OffFoldScoringController,
        case: Case,
    }

    impl RuntimeController for SplitRefitController {
        fn controller_id(&self) -> &ControllerId {
            self.inner.controller_id()
        }

        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            let mut result = self.inner.invoke(task)?;
            assert_eq!(task.phase, Phase::Refit);
            let branch_b = task.node_plan.node_id.as_str() == "model:site__B";
            let final_block = result.predictions.first_mut().unwrap();
            final_block.partition = if branch_b && self.case == Case::WrongFinal {
                PredictionPartition::Train
            } else {
                PredictionPartition::Final
            };
            // Both the Final and held-out Test truth is independently identifiable by sample ID.
            if self.case != Case::NoTest && !(self.case == Case::SparseTest && branch_b) {
                let (sample, truth) = match (branch_b, self.case) {
                    (false, _) => ("sample:5", 5.0),
                    (true, Case::Overlap) => ("sample:1", 1.0),
                    (true, _) => ("sample:6", 6.0),
                };
                let sample_id = SampleId::new(sample).unwrap();
                let mut test = final_block.clone();
                test.prediction_id = Some(format!("pred:{}:test", task.node_plan.node_id));
                test.partition = PredictionPartition::Test;
                test.sample_ids = vec![sample_id.clone()];
                test.values = vec![vec![truth - 3.0]].into();
                result.predictions.push(test);
                let mut targets = result.regression_targets[0].clone();
                targets.unit_ids = vec![crate::aggregation::PredictionUnitId::Sample(sample_id)];
                targets.values = vec![vec![truth]].into();
                result.regression_targets.push(targets);
            }
            Ok(result)
        }
    }

    for case in [
        Case::Both,
        Case::SparseTest,
        Case::NoTest,
        Case::WrongFinal,
        Case::Overlap,
    ] {
        let (plan, provider) =
            refit_concat_fixture("plan:merge.final-and-test", Some("final_and_test"));
        let merge_id = NodeId::new("merge:sites").unwrap();
        let variant = plan.variants[0].variant_id.clone();
        let mut controllers = RuntimeControllerRegistry::new();
        controllers
            .register(Box::new(SplitRefitController {
                inner: OffFoldScoringController {
                    id: ControllerId::new("controller:model").unwrap(),
                    handle: 1,
                    sample_sites: merge_sample_sites(),
                    value_offset: 2.0,
                },
                case,
            }))
            .unwrap();
        let mut ctx = RunContext::new(RunId::new("run:merge.final-and-test").unwrap(), Some(7));
        let branch_b = NodeId::new("model:site__B").unwrap();

        // Prior predictions and truth have the same branch and cohort identities.
        // They cannot satisfy missing current data or affect current measurements.
        for (partition, ids) in [
            (PredictionPartition::Final, vec!["sample:2", "sample:4"]),
            (PredictionPartition::Test, vec!["sample:6"]),
        ] {
            let sample_ids = ids
                .into_iter()
                .map(|id| SampleId::new(id).unwrap())
                .collect::<Vec<_>>();
            ctx.regression_target_records
                .push(crate::metrics::RegressionTargetRecord {
                    producer_node: branch_b.clone(),
                    producer_port: None,
                    variant_id: Some(variant.clone()),
                    partition: partition.clone(),
                    fold_id: None,
                    block: crate::metrics::RegressionTargetBlock {
                        validity_masks: None,
                        level: PredictionLevel::Sample,
                        unit_ids: sample_ids
                            .iter()
                            .cloned()
                            .map(crate::aggregation::PredictionUnitId::Sample)
                            .collect(),
                        values: vec![vec![-99.0]; sample_ids.len()].into(),
                        target_names: vec!["y".into()],
                    },
                });
            ctx.prediction_store
                .append(PredictionBlock {
                    prediction_id: Some(format!("stale:{partition:?}")),
                    producer_node: branch_b.clone(),
                    producer_port: None,
                    partition,
                    fold_id: None,
                    values: vec![vec![999.0]; sample_ids.len()].into(),
                    sample_ids,
                    target_names: vec!["y".into()],
                })
                .unwrap();
        }

        let execution = SequentialScheduler.execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        );
        if matches!(case, Case::WrongFinal | Case::Overlap) {
            let error = execution.unwrap_err().to_string();
            assert!(
                match case {
                    Case::WrongFinal =>
                        error.contains("Final") && error.contains(branch_b.as_str()),
                    _ => error.contains("overlap") || error.contains("disjoint"),
                },
                "{case:?}: {error}"
            );
            assert!(ctx
                .prediction_store
                .blocks()
                .iter()
                .all(|block| block.producer_node != merge_id));
            continue;
        }

        let results = execution.unwrap();
        let merged = results
            .iter()
            .filter(|result| result.node_id == merge_id)
            .collect::<Vec<_>>();
        assert_eq!(merged.len(), 1);
        let merged = merged[0];
        assert_eq!(merged.lineage.phase, Phase::Refit);
        assert_eq!(merged.lineage.variant_id.as_ref(), Some(&variant));
        assert!(merged.lineage.fold_id.is_none());
        let input_lineage = results
            .iter()
            .filter(|result| result.node_id != merge_id)
            .map(|result| &result.lineage.record_id)
            .collect::<BTreeSet<_>>();
        assert_eq!(input_lineage.len(), 2);
        assert_eq!(
            merged.lineage.input_lineage.iter().collect::<BTreeSet<_>>(),
            input_lineage
        );
        let reports = ctx
            .score_collector
            .iter()
            .filter(|report| report.producer_node == merge_id)
            .collect::<Vec<_>>();

        let test_ids: &[&str] = match case {
            Case::Both => &["sample:5", "sample:6"],
            Case::SparseTest => &["sample:5"],
            _ => &[],
        };
        let expected = [
            (
                PredictionPartition::Final,
                &["sample:1", "sample:2", "sample:3", "sample:4"][..],
                2.0_f64,
            ),
            (PredictionPartition::Test, test_ids, -3.0),
        ];
        let count = if test_ids.is_empty() { 1 } else { 2 };
        assert_eq!(merged.predictions.len(), count);
        assert_eq!(reports.len(), count);
        let mut prediction_ids = BTreeSet::new();
        for (partition, ids, offset) in expected.into_iter().filter(|(_, ids, _)| !ids.is_empty()) {
            let block = merged
                .predictions
                .iter()
                .find(|block| block.partition == partition)
                .unwrap();
            let report = reports
                .iter()
                .find(|report| report.partition == partition)
                .unwrap();
            assert!(block.fold_id.is_none());
            assert!(prediction_ids.insert(block.prediction_id.as_ref().unwrap()));
            assert_eq!(&report.prediction_id, &block.prediction_id);
            assert_eq!(report.variant_id.as_ref(), Some(&variant));
            assert_eq!(report.row_count, ids.len());
            assert_eq!(report.metrics["rmse"], offset.abs());
            assert_eq!(
                block
                    .sample_ids
                    .iter()
                    .map(|id| id.as_str())
                    .collect::<Vec<_>>(),
                ids
            );
            for (id, value) in ids.iter().zip(&block.values) {
                assert_eq!(value, &[ScoringBranchController::y_true(id) + offset]);
            }
        }
    }
}

fn fusion_refit_fixture(final_profile: bool) -> (ExecutionPlan, InMemoryDataProvider) {
    let node_a = duplication_model_node("model:dup__A");
    let node_b = duplication_model_node("model:dup__B");
    let mut merge = fusion_merge_node("merge:dup", &["model:dup__A", "model:dup__B"], "fusion");
    if final_profile {
        merge
            .metadata
            .insert("refit_prediction_partition".to_string(), json!("final"));
    }
    let graph = GraphSpec {
        id: "graph:fusion.refit".to_string(),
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
    let fold_set = FoldSet {
        id: "folds:fusion.refit".to_string(),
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
        id: "campaign:fusion.refit".to_string(),
        root_seed: Some(7),
        leakage_policy: Default::default(),
        aggregation_policy: Default::default(),
        split_invocation: Some(SplitInvocation {
            split_record: None,
            refit_scope: Default::default(),
            id: "split:fusion.refit".to_string(),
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
        .register(refit_capable_model_manifest("controller:model"))
        .unwrap();
    registry
        .register(merge_controller_manifest("controller:merge"))
        .unwrap();
    let plan = build_execution_plan("plan:fusion.refit", graph, campaign, &registry).unwrap();
    let envelope = sample_relations_envelope(&[("sample:1", "A"), ("sample:2", "B")]);
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data").unwrap(),
        envelope,
    )
    .unwrap();

    (plan, provider)
}

#[test]
fn fusion_merge_averages_and_scores_refit_test_predictions() {
    // Backlog #16 (a), fusion half: in REFIT two duplication branches each predict
    // the FULL test set; the off-fold fusion reassembly averages their Test
    // predictions per sample into one scored Test block. Branch A offset +2, branch
    // B offset -2 -> the mean equals y_true exactly (RMSE 0).
    let (plan, provider) = fusion_refit_fixture(false);

    let merge_id = NodeId::new("merge:dup").unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    // No branch_view: both duplication branches see the FULL test set. Offsets
    // +2 / -2 so the per-sample mean equals y_true.
    controllers
        .register(Box::new(OffFoldDuplicationController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 1,
            offsets: BTreeMap::from([
                ("model:dup__A".to_string(), 2.0),
                ("model:dup__B".to_string(), -2.0),
            ]),
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:fusion.refit").unwrap(), Some(7));

    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        )
        .unwrap();

    let merge_blocks: Vec<&PredictionBlock> = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| block.producer_node == merge_id)
        .collect();
    assert_eq!(merge_blocks.len(), 1, "one fused REFIT test block");
    let merged = merge_blocks[0];
    assert_eq!(merged.partition, PredictionPartition::Test);
    assert!(merged.fold_id.is_none());
    // The fused value is the per-sample mean of (+2) and (-2) offsets = y_true.
    for (sample_id, row) in merged.sample_ids.iter().zip(&merged.values) {
        let y = ScoringBranchController::y_true(sample_id.as_str());
        assert!(
            (row[0] - y).abs() < 1e-9,
            "fused test row equals y_true for {sample_id}"
        );
    }
    let test_reports: Vec<&crate::metrics::RegressionMetricReport> = ctx
        .score_collector
        .iter()
        .filter(|report| {
            report.producer_node == merge_id && report.partition == PredictionPartition::Test
        })
        .collect();
    assert_eq!(test_reports.len(), 1, "the fusion merge is scored in REFIT");
    assert!(
        test_reports[0].metrics["rmse"].abs() < 1e-9,
        "averaged offsets cancel -> test RMSE 0"
    );
}

#[test]
fn fusion_merge_explicit_final_refit_uses_current_complete_branch_results() {
    struct FinalController {
        inner: OffFoldDuplicationController,
        omit_final_b: bool,
        shorten_b: bool,
    }
    impl RuntimeController for FinalController {
        fn controller_id(&self) -> &ControllerId {
            self.inner.controller_id()
        }
        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            let mut result = self.inner.invoke(task)?;
            if !(self.omit_final_b && task.node_plan.node_id.as_str() == "model:dup__B") {
                for block in &mut result.predictions {
                    block.partition = PredictionPartition::Final;
                    if self.shorten_b && task.node_plan.node_id.as_str() == "model:dup__B" {
                        block.sample_ids.pop();
                        block.values = block.values.at(0..block.values.len() - 1);
                    }
                }
                if self.shorten_b && task.node_plan.node_id.as_str() == "model:dup__B" {
                    for block in &mut result.regression_targets {
                        block.unit_ids.pop();
                        block.values = block.values.at(0..block.values.len() - 1);
                    }
                }
            }
            Ok(result)
        }
    }
    for (omit_final_b, shorten_b) in [(false, false), (true, false), (false, true)] {
        let (plan, provider) = fusion_refit_fixture(true);
        let mut controllers = RuntimeControllerRegistry::new();
        controllers
            .register(Box::new(FinalController {
                inner: OffFoldDuplicationController {
                    id: ControllerId::new("controller:model").unwrap(),
                    handle: 1,
                    offsets: BTreeMap::from([
                        ("model:dup__A".to_string(), 2.0),
                        ("model:dup__B".to_string(), -2.0),
                    ]),
                },
                omit_final_b,
                shorten_b,
            }))
            .unwrap();
        let mut ctx = RunContext::new(RunId::new("run:fusion.final.refit").unwrap(), Some(7));
        // A stale Final prediction in the shared store must never replace the
        // missing current REFIT block, nor enter the valid numerical reduction.
        ctx.prediction_store
            .append(PredictionBlock {
                prediction_id: Some("stale:predict".to_string()),
                producer_node: NodeId::new("model:dup__B").unwrap(),
                producer_port: None,
                partition: PredictionPartition::Final,
                fold_id: None,
                sample_ids: vec![SampleId::new("sample:1").unwrap()],
                values: vec![vec![99999.0]].into(),
                target_names: vec!["y".to_string()],
            })
            .unwrap();
        let result = SequentialScheduler.execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        );
        if omit_final_b || shorten_b {
            let error = result.unwrap_err().to_string();
            assert!(
                error.contains(if omit_final_b {
                    "requires a current Final block"
                } else {
                    "identical branch sample cohorts"
                }),
                "{error}"
            );
            continue;
        }
        result.unwrap();
        let merged = ctx
            .prediction_store
            .blocks()
            .iter()
            .find(|block| block.producer_node.as_str() == "merge:dup")
            .unwrap();
        assert_eq!(merged.partition, PredictionPartition::Final);
        assert!(merged.fold_id.is_none());
        assert_eq!(merged.sample_ids.len(), 2);
        for (id, row) in merged.sample_ids.iter().zip(&merged.values) {
            assert!((row[0] - ScoringBranchController::y_true(id.as_str())).abs() < 1e-9);
        }
        let reports: Vec<_> = ctx
            .score_collector
            .iter()
            .filter(|report| report.producer_node == merged.producer_node)
            .collect();
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].partition, PredictionPartition::Final);
        assert_eq!(reports[0].row_count, 2);
        assert!(reports[0].metrics["rmse"].abs() < 1e-9);
    }
}

/// A duplication-branch controller that, in REFIT, emits a full-test-set `Test`
/// block (`offsets[node_id]` added to each sample's y_true) plus matching y_true.
/// FIT_CV emits the analogous full-fold `Validation` block. Used by the off-fold
/// fusion REFIT test.
struct OffFoldDuplicationController {
    id: ControllerId,
    handle: u64,
    offsets: BTreeMap<String, f64>,
}

impl RuntimeController for OffFoldDuplicationController {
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
        let request_partition = match task.phase {
            Phase::FitCv => DataRequestPartition::FoldValidation,
            _ => DataRequestPartition::FullTrain,
        };
        let ids: Vec<String> = task
            .data_views
            .iter()
            .find(|(_, view)| view.partition == request_partition)
            .and_then(|(_, view)| view.sample_ids.clone())
            .unwrap_or_default()
            .iter()
            .map(ToString::to_string)
            .collect();
        let partition = match task.phase {
            Phase::FitCv => PredictionPartition::Validation,
            _ => PredictionPartition::Test,
        };
        let offset = *self.offsets.get(&node_id).unwrap_or(&0.0);
        let (predictions, regression_targets) = if !ids.is_empty() {
            let preds = vec![PredictionBlock {
                prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: None,
                partition,
                fold_id: task.fold_id.clone(),
                sample_ids: ids.iter().map(|s| SampleId::new(s).unwrap()).collect(),
                values: ids
                    .iter()
                    .map(|s| vec![ScoringBranchController::y_true(s) + offset])
                    .collect(),
                target_names: vec!["y".to_string()],
            }];
            let targets = vec![crate::metrics::RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                unit_ids: ids
                    .iter()
                    .map(|s| {
                        crate::aggregation::PredictionUnitId::Sample(SampleId::new(s).unwrap())
                    })
                    .collect(),
                values: ids
                    .iter()
                    .map(|s| vec![ScoringBranchController::y_true(s)])
                    .collect(),
                target_names: vec!["y".to_string()],
            }];
            (preds, targets)
        } else {
            (Vec::new(), Vec::new())
        };
        let prediction_output = HandleRef {
            handle: self.handle,
            kind: HandleKind::Prediction,
            owner_controller: self.id.clone(),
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
            regression_targets,
            procedure_results: Vec::new(),
            operator_elapsed_ns: None,
            rows_without_prediction: Default::default(),
            lineage: LineageRecord {
                record_id: LineageId::new(format!(
                    "lineage:{node_id}:{}:{fold_label}",
                    task.phase.as_str()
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
fn off_fold_merge_never_reads_fit_cv_validation_oof() {
    // Leakage invariant: the off-fold (REFIT) merge reassembly must read ONLY
    // non-Validation, no-fold blocks. Here the SAME context is reused across
    // FIT_CV then REFIT, so the store holds the FIT_CV Validation OOF blocks AND
    // the REFIT Test blocks. The merge's REFIT output must be built from the Test
    // blocks alone — never the Validation OOF — proving FIT_CV meta-features stay
    // Validation-only and are never recycled into the test/predict path.
    let (plan, provider) = refit_merge_plan_and_provider("plan:merge.leak");
    let merge_id = NodeId::new("merge:sites").unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    // FIT_CV predictions are y_true (offset 0); REFIT predictions are y_true + 100
    // so a leaked Validation OOF value would be detectable in the merged test block.
    controllers
        .register(Box::new(OffFoldScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 1,
            sample_sites: merge_sample_sites(),
            value_offset: 100.0,
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:merge.leak").unwrap(), Some(7));

    // FIT_CV first: populates the store with Validation OOF blocks (offset 0).
    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::FitCv,
        )
        .unwrap();

    // FIT_CV merge blocks are Validation (per fold) and untouched by the off-fold path.
    let fit_cv_validation_count = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| {
            block.producer_node == merge_id && block.partition == PredictionPartition::Validation
        })
        .count();
    assert_eq!(
        fit_cv_validation_count, 2,
        "FIT_CV still emits the per-fold Validation OOF merge blocks (Validation-only)"
    );

    // Now REFIT in the same context. The off-fold reassembly must read only the
    // Test blocks (offset 100), never the Validation OOF (offset 0).
    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        )
        .unwrap();

    let test_merge: Vec<&PredictionBlock> = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| {
            block.producer_node == merge_id && block.partition == PredictionPartition::Test
        })
        .collect();
    assert_eq!(test_merge.len(), 1, "one off-fold Test merge block");
    for (sample_id, row) in test_merge[0].sample_ids.iter().zip(&test_merge[0].values) {
        let expected = ScoringBranchController::y_true(sample_id.as_str()) + 100.0;
        assert!(
            (row[0] - expected).abs() < 1e-9,
            "merged test value is the REFIT Test prediction (offset 100), not the leaked Validation OOF (offset 0) for {sample_id}: got {}",
            row[0]
        );
    }
    // The Validation OOF merge blocks are still Validation-only and unchanged.
    let validation_after = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| {
            block.producer_node == merge_id && block.partition == PredictionPartition::Validation
        })
        .count();
    assert_eq!(
        validation_after, 2,
        "the off-fold REFIT path adds no Validation blocks and removes none"
    );
}

#[test]
fn refit_merge_consumes_only_test_partition_not_train_or_final() {
    // Fix 1: a REFIT merge must consume ONLY the phase-expected partition (Test),
    // never a stray Train block or a stale Final block left in the same context.
    // We pre-seed each branch with a Train and a Final block (no fold), then run
    // REFIT where the branches emit Test. The off-fold filter must reassemble the
    // Test blocks alone (value 0 -> RMSE 0) and ignore the Train/Final noise; if
    // it read non-Validation broadly it would trip the multi-block "mixes variants"
    // guard or fuse the wrong values.
    let (plan, provider) = refit_merge_plan_and_provider("plan:merge.testonly");
    let merge_id = NodeId::new("merge:sites").unwrap();
    let id_a = NodeId::new("model:site__A").unwrap();
    let id_b = NodeId::new("model:site__B").unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(OffFoldScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 1,
            sample_sites: merge_sample_sites(),
            value_offset: 0.0,
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:merge.testonly").unwrap(), Some(7));

    // Pre-seed Train + Final noise for each branch (no fold, non-Validation, but
    // NOT the phase-expected Test partition). A naive "non-Validation" filter would
    // pick these up.
    for (branch, site_sample) in [(&id_a, "sample:1"), (&id_b, "sample:2")] {
        ctx.prediction_store
            .append(PredictionBlock {
                prediction_id: Some(format!("noise:train:{branch}")),
                producer_node: branch.clone(),
                producer_port: None,
                partition: PredictionPartition::Train,
                fold_id: None,
                sample_ids: vec![SampleId::new(site_sample).unwrap()],
                values: vec![vec![999.0]].into(),
                target_names: vec!["y".to_string()],
            })
            .unwrap();
        ctx.prediction_store
            .append(PredictionBlock {
                prediction_id: Some(format!("noise:final:{branch}")),
                producer_node: branch.clone(),
                producer_port: None,
                partition: PredictionPartition::Final,
                fold_id: None,
                sample_ids: vec![SampleId::new(site_sample).unwrap()],
                values: vec![vec![-999.0]].into(),
                target_names: vec!["y".to_string()],
            })
            .unwrap();
    }

    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        )
        .unwrap();

    let merge_blocks: Vec<&PredictionBlock> = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| block.producer_node == merge_id)
        .collect();
    assert_eq!(
        merge_blocks.len(),
        1,
        "the REFIT merge emits exactly one Test block despite Train/Final noise"
    );
    let merged = merge_blocks[0];
    assert_eq!(
        merged.partition,
        PredictionPartition::Test,
        "the merge consumed the Test partition, not Train/Final"
    );
    // Values are the Test predictions (offset 0 -> y_true), never 999 / -999.
    for (sample_id, row) in merged.sample_ids.iter().zip(&merged.values) {
        let y = ScoringBranchController::y_true(sample_id.as_str());
        assert!(
            (row[0] - y).abs() < 1e-9,
            "merged value is the Test prediction for {sample_id}, not the Train/Final noise: {}",
            row[0]
        );
    }
    let test_reports = ctx
        .score_collector
        .iter()
        .filter(|report| {
            report.producer_node == merge_id && report.partition == PredictionPartition::Test
        })
        .count();
    assert_eq!(test_reports, 1, "the Test merge is scored");
}

#[test]
fn predict_after_refit_in_one_context_picks_final_cleanly() {
    // Fix 1: a PREDICT that runs AFTER a REFIT in the SAME RunContext must consume
    // the Final partition cleanly — the REFIT Test blocks from the earlier phase
    // are still in the store, so a broad "non-Validation" read would see BOTH Test
    // and Final per branch and error with "mixes variants". The phase-expected
    // filter (PREDICT -> Final) selects Final only.
    let (plan, provider) = refit_merge_plan_and_provider("plan:merge.refit.then.predict");
    let merge_id = NodeId::new("merge:sites").unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(OffFoldScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 1,
            sample_sites: merge_sample_sites(),
            value_offset: 0.0,
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:merge.refit.then.predict").unwrap(), Some(7));

    // REFIT first: base branches emit Test, the merge reassembles a Test block.
    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        )
        .unwrap();
    assert_eq!(
        ctx.prediction_store
            .blocks()
            .iter()
            .filter(|block| block.partition == PredictionPartition::Test)
            .count(),
        3,
        "REFIT left Test blocks (2 base + 1 merge) in the context"
    );

    // PREDICT next in the SAME context: base branches emit Final, the merge must
    // pick Final cleanly (no 'mixes variants' from the lingering Test blocks).
    SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Predict,
        )
        .unwrap();

    let final_merge: Vec<&PredictionBlock> = ctx
        .prediction_store
        .blocks()
        .iter()
        .filter(|block| {
            block.producer_node == merge_id && block.partition == PredictionPartition::Final
        })
        .collect();
    assert_eq!(
        final_merge.len(),
        1,
        "PREDICT emits exactly one Final merge block, picking Final cleanly"
    );
    let mut ids: Vec<String> = final_merge[0]
        .sample_ids
        .iter()
        .map(ToString::to_string)
        .collect();
    ids.sort();
    assert_eq!(
        ids,
        vec![
            "sample:1".to_string(),
            "sample:2".to_string(),
            "sample:3".to_string(),
            "sample:4".to_string(),
        ],
        "the Final merge covers the full predict universe"
    );
    // The REFIT Test merge block is still present and untouched.
    assert_eq!(
        ctx.prediction_store
            .blocks()
            .iter()
            .filter(|block| {
                block.producer_node == merge_id && block.partition == PredictionPartition::Test
            })
            .count(),
        1,
        "the earlier REFIT Test merge block is untouched"
    );
}

#[test]
fn off_fold_fusion_rejects_within_branch_duplicate_sample() {
    // Fix 2: off-fold fusion must reject a within-branch duplicate sample_id (the
    // reducer would otherwise double-count it). One branch emits two rows for the
    // SAME sample in its REFIT Test block; the fusion reassembly must error.
    let node_a = duplication_model_node("model:dup__A");
    let node_b = duplication_model_node("model:dup__B");
    let merge = fusion_merge_node("merge:dup", &["model:dup__A", "model:dup__B"], "fusion");
    let graph = GraphSpec {
        id: "graph:fusion.dup".to_string(),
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
    let fold_set = FoldSet {
        id: "folds:fusion.dup".to_string(),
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
        id: "campaign:fusion.dup".to_string(),
        root_seed: Some(7),
        leakage_policy: Default::default(),
        aggregation_policy: Default::default(),
        split_invocation: Some(SplitInvocation {
            split_record: None,
            refit_scope: Default::default(),
            id: "split:fusion.dup".to_string(),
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
        .register(refit_capable_model_manifest("controller:model"))
        .unwrap();
    registry
        .register(merge_controller_manifest("controller:merge"))
        .unwrap();
    let plan = build_execution_plan("plan:fusion.dup", graph, campaign, &registry).unwrap();
    let envelope = sample_relations_envelope(&[("sample:1", "A"), ("sample:2", "B")]);
    let provider = InMemoryDataProvider::with_envelope(
        ControllerId::new("controller:data").unwrap(),
        envelope,
    )
    .unwrap();

    let id_a = NodeId::new("model:dup__A").unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(DuplicateSampleBranchController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 1,
            duplicate_branch: id_a,
        }))
        .unwrap();
    let mut ctx = RunContext::new(RunId::new("run:fusion.dup").unwrap(), Some(7));

    let error = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Refit,
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("duplicate prediction for sample"),
        "off-fold fusion must reject a within-branch duplicate sample, got: {error}"
    );
}

/// A duplication-branch controller for the within-branch-duplicate fusion test:
/// in REFIT, `duplicate_branch` emits a `Test` block with the SAME sample id
/// twice; the other branch emits a clean single-row block. Off-fold fusion must
/// reject the duplicate before reducing.
struct DuplicateSampleBranchController {
    id: ControllerId,
    handle: u64,
    duplicate_branch: NodeId,
}

impl RuntimeController for DuplicateSampleBranchController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let node_id = task.node_plan.node_id.clone();
        let predictions = if task.phase == Phase::Refit {
            let sample_ids = if node_id == self.duplicate_branch {
                // Same sample id twice (the within-branch duplicate).
                vec![
                    SampleId::new("sample:1").unwrap(),
                    SampleId::new("sample:1").unwrap(),
                ]
            } else {
                vec![SampleId::new("sample:1").unwrap()]
            };
            vec![PredictionBlock {
                prediction_id: Some(format!("pred:{node_id}")),
                producer_node: node_id.clone(),
                producer_port: None,
                partition: PredictionPartition::Test,
                fold_id: None,
                sample_ids: sample_ids.clone(),
                values: sample_ids.iter().map(|_| vec![1.0]).collect(),
                target_names: vec!["y".to_string()],
            }]
        } else {
            Vec::new()
        };
        let prediction_output = HandleRef {
            handle: self.handle,
            kind: HandleKind::Prediction,
            owner_controller: self.id.clone(),
        };
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: Vec::new(),
            consumed_data_views: std::collections::BTreeMap::new(),
            node_id: node_id.clone(),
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
                record_id: LineageId::new(format!("lineage:dup:{node_id}:{}", task.phase.as_str()))
                    .unwrap(),
                run_id: task.run_id.clone(),
                node_id,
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
