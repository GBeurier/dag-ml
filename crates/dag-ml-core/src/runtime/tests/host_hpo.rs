use super::*;

#[test]
fn browser_hpo_worker_window_is_phase_bounded_and_checkpoint_keyed() {
    struct Proposals;
    impl HostHpoProposalSource for Proposals {
        fn ask(&mut self, trial_index: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            Ok(Some(BTreeMap::from([(
                "n_components".into(),
                json!(trial_index + 1),
            )])))
        }
        fn tell(&mut self, _trial_index: u32, _score: f64) -> Result<()> {
            Ok(())
        }
    }
    let mut campaign = variant_scoring_campaign(vec![("base", 0.0)]);
    campaign.generation = GenerationSpec::default();
    let plan = build_execution_plan(
        "plan:host_hpo:browser.window",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    let mut request = HostHpoSearchRequest {
        parameter_bindings: BTreeMap::new(),
        structural_catalogue: None,
        intervals: None,
        phase_trial_budgets: vec![1, 2],
        progressive_pruning: false,
        fold_score_reduction: None,
        target_node: NodeId::new("model:pls").unwrap(),
        trial_budget: 3,
        metric: RegressionMetricKind::Rmse,
        direction: crate::selection::MetricObjective::Minimize,
        optimizer_descriptor: BTreeMap::from([("owner".into(), json!("browser"))]),
    };
    let options = HostHpoResumeOptions {
        data_fingerprint: "data:browser".into(),
        checkpoint: None,
    };
    let first =
        prepare_host_hpo_worker_window(&plan, &request, &options, &mut Proposals, 3).unwrap();
    assert_eq!(
        first.tasks.len(),
        1,
        "a window cannot cross a phase boundary"
    );
    assert_eq!(first.tasks[0].trial_index, 0);
    assert_eq!(first.tasks[0].phase_index, Some(0));
    assert_eq!(
        first.tasks[0].candidate_plan.variants[0]
            .variant_id
            .as_str(),
        "host_hpo:trial:0000000000"
    );
    assert_ne!(
        first.tasks[0].candidate_plan.variants[0].fingerprint,
        plan.variants[0].fingerprint
    );
    assert_eq!(
        first.window_id,
        prepare_host_hpo_worker_window(&plan, &request, &options, &mut Proposals, 3)
            .unwrap()
            .window_id
    );
    request.phase_trial_budgets.clear();
    let parallel =
        prepare_host_hpo_worker_window(&plan, &request, &options, &mut Proposals, 2).unwrap();
    assert_eq!(parallel.tasks.len(), 2);
    assert_eq!(parallel.tasks[1].trial_index, 1);
    assert_ne!(first.window_id, parallel.window_id);
}

#[test]
fn browser_hpo_worker_fold_stops_before_next_fold() {
    struct Proposals;
    impl HostHpoProposalSource for Proposals {
        fn ask(&mut self, _: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            Ok(Some(BTreeMap::from([("n_components".into(), json!(2.0))])))
        }
        fn tell(&mut self, _: u32, _: f64) -> Result<()> {
            Ok(())
        }
    }
    let mut campaign = variant_scoring_campaign(vec![("base", 0.0)]);
    campaign.generation = GenerationSpec::default();
    let plan = build_execution_plan(
        "plan:host_hpo:worker.fold",
        simple_graph(),
        campaign,
        &manifests(),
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
        optimizer_descriptor: BTreeMap::from([("owner".into(), json!("browser"))]),
    };
    let options = HostHpoResumeOptions {
        data_fingerprint: "data:browser".into(),
        checkpoint: None,
    };
    let task = prepare_host_hpo_worker_window(&plan, &request, &options, &mut Proposals, 2)
        .unwrap()
        .tasks
        .remove(0);
    let provider = InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap());
    let controllers = variant_scoring_controllers();
    let first = evaluate_host_hpo_worker_fold(
        &task,
        &request,
        0,
        &controllers,
        &provider,
        &options.data_fingerprint,
    )
    .unwrap();
    assert_eq!(
        first.fold_id,
        plan.fold_set.as_ref().unwrap().folds[0].fold_id
    );
    assert_eq!(first.score, 2.0);
    assert!(first.scores.reports.iter().all(|report| {
        report.fold_id.as_ref() != Some(&plan.fold_set.as_ref().unwrap().folds[1].fold_id)
    }));
    assert!(evaluate_host_hpo_worker_fold(
        &task,
        &request,
        99,
        &controllers,
        &provider,
        &options.data_fingerprint,
    )
    .is_err());
}

#[test]
fn browser_hpo_worker_window_terminalizes_real_pruned_prefix() {
    struct Proposals {
        told: Vec<u32>,
        pruned: Vec<u32>,
    }
    impl HostHpoProposalSource for Proposals {
        fn ask(&mut self, trial: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            Ok(Some(BTreeMap::from([(
                "n_components".into(),
                json!(trial + 1),
            )])))
        }
        fn tell(&mut self, trial: u32, _: f64) -> Result<()> {
            self.told.push(trial);
            Ok(())
        }
        fn pruned(&mut self, trial: u32) -> Result<()> {
            self.pruned.push(trial);
            Ok(())
        }
    }
    let mut campaign = variant_scoring_campaign(vec![("base", 0.0)]);
    campaign.generation = GenerationSpec::default();
    let plan = build_execution_plan(
        "plan:host_hpo:worker.prune",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    let request = HostHpoSearchRequest {
        parameter_bindings: BTreeMap::new(),
        structural_catalogue: None,
        intervals: None,
        phase_trial_budgets: Vec::new(),
        progressive_pruning: true,
        fold_score_reduction: None,
        target_node: NodeId::new("model:pls").unwrap(),
        trial_budget: 2,
        metric: RegressionMetricKind::Rmse,
        direction: crate::selection::MetricObjective::Minimize,
        optimizer_descriptor: BTreeMap::from([("owner".into(), json!("browser"))]),
    };
    let options = HostHpoResumeOptions {
        data_fingerprint: "data:worker.prune".into(),
        checkpoint: None,
    };
    let mut proposals = Proposals {
        told: Vec::new(),
        pruned: Vec::new(),
    };
    let window =
        prepare_host_hpo_worker_window(&plan, &request, &options, &mut proposals, 2).unwrap();
    let controllers = variant_scoring_controllers();
    let provider = InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap());
    let complete_task = &window.tasks[0];
    let complete_folds = (0..2)
        .map(|index| {
            evaluate_host_hpo_worker_fold(
                complete_task,
                &request,
                index,
                &controllers,
                &provider,
                &options.data_fingerprint,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let pruned_task = &window.tasks[1];
    let pruned_folds = vec![evaluate_host_hpo_worker_fold(
        pruned_task,
        &request,
        0,
        &controllers,
        &provider,
        &options.data_fingerprint,
    )
    .unwrap()];
    let pruned = host_hpo_worker_pruned_evidence(
        pruned_task,
        &request,
        &options.data_fingerprint,
        &pruned_folds,
    )
    .unwrap();
    assert_eq!(pruned.intermediate_scores.len(), 1);
    let results = vec![
        HostHpoWorkerResult::Pruned {
            evidence: pruned,
            data_fingerprint: options.data_fingerprint.clone(),
            fold_evidence: pruned_folds,
        },
        HostHpoWorkerResult::Complete {
            evidence: evaluate_host_hpo_worker_task(
                complete_task,
                &request,
                &controllers,
                &provider,
            )
            .unwrap(),
            data_fingerprint: options.data_fingerprint.clone(),
            fold_evidence: complete_folds,
        },
    ];
    let mut progress = DurableHostProgress {
        stop_after: usize::MAX,
        checkpoints: Vec::new(),
    };
    let outcome = complete_host_hpo_worker_window(
        &plan,
        &request,
        &options,
        window,
        results,
        &mut proposals,
        &mut progress,
    )
    .unwrap();
    assert_eq!(outcome.status, HostHpoSearchStatus::Completed);
    assert_eq!(proposals.told, vec![0]);
    assert_eq!(proposals.pruned, vec![1]);
    assert_eq!(outcome.result.unwrap().pruned_trials.len(), 1);
}

#[test]
fn host_hpo_owns_budget_native_scores_and_selection_without_refit() {
    struct Proposals {
        asked: u32,
        phases: Vec<Option<u32>>,
        told: Vec<(u32, f64)>,
        pruned: Vec<u32>,
        intermediates: Vec<(u32, u32, f64)>,
    }
    impl HostHpoProposalSource for Proposals {
        fn ask(&mut self, trial_index: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            assert_eq!(
                trial_index as usize,
                self.told.len() + self.pruned.len(),
                "each proposal must be terminal before asking again"
            );
            self.asked += 1;
            Ok(Some(BTreeMap::from([(
                "n_components".into(),
                json!([3.0, 1.0, 2.0][trial_index as usize]),
            )])))
        }
        fn tell(&mut self, trial_index: u32, score: f64) -> Result<()> {
            self.told.push((trial_index, score));
            Ok(())
        }
        fn ask_in_phase(
            &mut self,
            trial_index: u32,
            phase_index: Option<u32>,
        ) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            self.phases.push(phase_index);
            self.ask(trial_index)
        }
        fn report_intermediate(&mut self, trial_index: u32, step: u32, score: f64) -> Result<bool> {
            self.intermediates.push((trial_index, step, score));
            Ok(trial_index == 1 && step == 0)
        }
        fn pruned(&mut self, trial_index: u32) -> Result<()> {
            self.pruned.push(trial_index);
            Ok(())
        }
    }
    struct CvOnly(VariantScoringController);
    impl RuntimeController for CvOnly {
        fn controller_id(&self) -> &ControllerId {
            self.0.controller_id()
        }
        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            assert_eq!(
                task.phase,
                Phase::FitCv,
                "search must never refit or predict"
            );
            self.0.invoke(task)
        }
    }
    let mut campaign = variant_scoring_campaign(vec![("base", 0.0)]);
    campaign.generation = GenerationSpec::default();
    let plan =
        build_execution_plan("plan:host_hpo:test", simple_graph(), campaign, &manifests()).unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(CvOnly(VariantScoringController {
            id: ControllerId::new("controller:model").unwrap(),
            handle: 2,
            emit_targets: true,
        })))
        .unwrap();
    let provider = InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap());
    let mut request = HostHpoSearchRequest {
        parameter_bindings: BTreeMap::new(),
        structural_catalogue: None,
        intervals: None,
        phase_trial_budgets: vec![1, 2],
        progressive_pruning: false,
        fold_score_reduction: None,
        target_node: NodeId::new("model:pls").unwrap(),
        trial_budget: 3,
        metric: RegressionMetricKind::Rmse,
        direction: crate::selection::MetricObjective::Minimize,
        optimizer_descriptor: BTreeMap::from([("owner".into(), json!("test-host"))]),
    };
    let mut proposals = Proposals {
        asked: 0,
        phases: Vec::new(),
        told: Vec::new(),
        pruned: Vec::new(),
        intermediates: Vec::new(),
    };
    crate::plan::VALIDATED_NODES.set(0);
    let result = SequentialScheduler
        .execute_host_hpo_search(&plan, &controllers, &provider, &request, &mut proposals)
        .unwrap();
    assert_eq!(crate::plan::VALIDATED_NODES.get(), plan.node_plans.len());
    assert_eq!(proposals.asked, 3);
    assert_eq!(proposals.phases, vec![Some(0), Some(1), Some(1)]);
    assert_eq!(proposals.told, vec![(0, 3.0), (1, 1.0), (2, 2.0)]);
    assert_eq!(result.selected_trial_index, 1);
    assert_eq!(result.selected_params["n_components"], json!(1.0));
    assert!(!result.portable);
    assert!(result
        .trials
        .iter()
        .all(|trial| !trial.scores.reports.is_empty()));
    assert_eq!(
        result.fold_set_fingerprint,
        stable_json_fingerprint(plan.fold_set.as_ref().unwrap()).unwrap()
    );
    assert!(!serde_json::to_value(&request)
        .unwrap()
        .as_object()
        .unwrap()
        .contains_key("fold_score_reduction"));
    request.fold_score_reduction = Some(HostHpoFoldReduction::Mean);
    let mut reduced_proposals = Proposals {
        asked: 0,
        phases: Vec::new(),
        told: Vec::new(),
        pruned: Vec::new(),
        intermediates: Vec::new(),
    };
    let reduced = SequentialScheduler
        .execute_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut reduced_proposals,
        )
        .unwrap();
    assert_ne!(reduced.request_fingerprint, result.request_fingerprint);
    assert_eq!(reduced.selected_trial_index, result.selected_trial_index);
    for (trial, original) in reduced.trials.iter().zip(&result.trials) {
        assert_eq!(
            trial.objective_fold_scores.len(),
            plan.fold_set.as_ref().unwrap().folds.len()
        );
        assert_eq!(
            serde_json::to_value(&trial.scores).unwrap(),
            serde_json::to_value(&original.scores).unwrap(),
            "selection reduction cannot rewrite native per-fold/OOF reports"
        );
    }
    request.progressive_pruning = true;
    let mut pruning_proposals = Proposals {
        asked: 0,
        phases: Vec::new(),
        told: Vec::new(),
        pruned: Vec::new(),
        intermediates: Vec::new(),
    };
    let pruned = SequentialScheduler
        .execute_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut pruning_proposals,
        )
        .unwrap();
    assert_eq!(pruning_proposals.asked, 3);
    assert_eq!(pruning_proposals.pruned, vec![1]);
    assert_eq!(
        pruning_proposals
            .intermediates
            .iter()
            .filter(|(trial, _, _)| *trial == 1)
            .count(),
        1
    );
    assert_eq!(pruned.trials.len(), 2);
    assert_eq!(pruned.pruned_trials.len(), 1);
    assert_eq!(pruned.pruned_trials[0].intermediate_scores.len(), 1);
    request.phase_trial_budgets = vec![1, 1];
    assert!(SequentialScheduler
        .execute_host_hpo_search(&plan, &controllers, &provider, &request, &mut proposals)
        .is_err());
    assert_eq!(
        proposals.asked, 3,
        "invalid phase budgets cannot ask or evaluate"
    );
    request.trial_budget = 0;
    assert!(SequentialScheduler
        .execute_host_hpo_search(&plan, &controllers, &provider, &request, &mut proposals)
        .is_err());
    assert_eq!(proposals.asked, 3, "invalid request cannot ask or evaluate");
}

struct DurableHostProposals {
    asked: Vec<u32>,
    told: Vec<u32>,
    failed: Vec<u32>,
    pruned: Vec<u32>,
}

impl HostHpoProposalSource for DurableHostProposals {
    fn ask(&mut self, trial_index: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
        self.asked.push(trial_index);
        Ok(Some(BTreeMap::from([(
            "n_components".into(),
            json!([1.0, 3.0, 2.0][trial_index as usize]),
        )])))
    }

    fn tell(&mut self, trial_index: u32, _score: f64) -> Result<()> {
        self.told.push(trial_index);
        Ok(())
    }

    fn fail(&mut self, trial_index: u32, _error: &str) -> Result<()> {
        self.failed.push(trial_index);
        Ok(())
    }

    fn pruned(&mut self, trial_index: u32) -> Result<()> {
        self.pruned.push(trial_index);
        Ok(())
    }
}

pub(super) struct DurableHostProgress {
    pub(super) stop_after: usize,
    pub(super) checkpoints: Vec<(HostHpoCheckpoint, HostHpoSearchStatus)>,
}

impl HostHpoProgress for DurableHostProgress {
    fn checkpoint(
        &mut self,
        checkpoint: &HostHpoCheckpoint,
        status: HostHpoSearchStatus,
    ) -> Result<bool> {
        self.checkpoints.push((checkpoint.clone(), status));
        Ok(checkpoint.trials.len() < self.stop_after)
    }
}

/// `fail_second` stops the search in its second trial.
pub(super) fn durable_host_fixture(
    fail_second: bool,
) -> (
    ExecutionPlan,
    RuntimeControllerRegistry,
    InMemoryDataProvider,
    HostHpoSearchRequest,
) {
    failing_host_fixture(if fail_second { &[1] } else { &[] }, |message| {
        DagMlError::RuntimeValidation(message)
    })
}

fn failing_host_fixture(
    failing: &'static [u32],
    error: fn(String) -> DagMlError,
) -> (
    ExecutionPlan,
    RuntimeControllerRegistry,
    InMemoryDataProvider,
    HostHpoSearchRequest,
) {
    struct Model {
        inner: VariantScoringController,
        failing: &'static [u32],
        error: fn(String) -> DagMlError,
    }
    impl RuntimeController for Model {
        fn controller_id(&self) -> &ControllerId {
            self.inner.controller_id()
        }
        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            assert_eq!(task.phase, Phase::FitCv, "search cannot refit");
            let variant = task.variant_id.as_ref().unwrap().as_str();
            for index in self.failing {
                if variant == format!("host_hpo:trial:{index:010}") {
                    let place = ["first", "second", "third"][*index as usize];
                    return Err((self.error)(format!("deliberate {place} trial failure")));
                }
            }
            self.inner.invoke(task)
        }
    }
    let mut campaign = variant_scoring_campaign(vec![("base", 0.0)]);
    campaign.generation = GenerationSpec::default();
    let plan = build_execution_plan(
        "plan:host_hpo:durable",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(Model {
            inner: VariantScoringController {
                id: ControllerId::new("controller:model").unwrap(),
                handle: 2,
                emit_targets: true,
            },
            failing,
            error,
        }))
        .unwrap();
    let provider = InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap());
    let request = HostHpoSearchRequest {
        parameter_bindings: BTreeMap::new(),
        structural_catalogue: None,
        intervals: None,
        phase_trial_budgets: Vec::new(),
        progressive_pruning: false,
        target_node: NodeId::new("model:pls").unwrap(),
        trial_budget: 3,
        metric: RegressionMetricKind::Rmse,
        direction: crate::selection::MetricObjective::Minimize,
        optimizer_descriptor: BTreeMap::from([
            ("space".into(), json!({"n_components": [1, 2, 3]})),
            ("seed".into(), json!(42)),
        ]),
        fold_score_reduction: None,
    };
    (plan, controllers, provider, request)
}

/// The two folds of this campaign leave one sample out.
#[test]
fn host_hpo_refuses_to_compare_the_r2_of_one_row_folds() {
    let (plan, controllers, provider, mut request) = durable_host_fixture(false);
    let search = |request: &HostHpoSearchRequest| {
        let mut proposals = DurableHostProposals {
            asked: Vec::new(),
            told: Vec::new(),
            failed: Vec::new(),
            pruned: Vec::new(),
        };
        let result = SequentialScheduler.execute_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            request,
            &mut proposals,
        );
        (result, proposals.asked)
    };
    // RMSE is defined for one row: the smallest offset wins.
    for reduction in [None, Some(HostHpoFoldReduction::Mean)] {
        request.fold_score_reduction = reduction;
        let result = search(&request).0.unwrap();
        assert_eq!(result.selected_trial_index, 0);
        assert_eq!(result.selected_params["n_components"], json!(1.0));
    }
    request.metric = RegressionMetricKind::R2;
    request.direction = crate::selection::MetricObjective::Maximize;
    for (reduction, pruning) in [
        (Some(HostHpoFoldReduction::Mean), false),
        (Some(HostHpoFoldReduction::Best), false),
        (Some(HostHpoFoldReduction::RobustBest), false),
        (None, true),
    ] {
        request.fold_score_reduction = reduction;
        request.progressive_pruning = pruning;
        let (result, asked) = search(&request);
        let error = result.unwrap_err().to_string();
        assert!(
            error.contains(
                "metric `r2` is undefined in validation fold `fold:0`, which has 1 row: R2 needs at least two; use `rmse`, or select by the pooled out-of-fold score"
            ),
            "{error}"
        );
        assert!(asked.is_empty(), "refused before the first trial");
    }
    // The score of both folds together has two rows, so it still selects.
    request.fold_score_reduction = None;
    request.progressive_pruning = false;
    let pooled = search(&request).0.unwrap();
    assert_eq!(pooled.selected_trial_index, 0);
    for trial in &pooled.trials {
        for report in &trial.scores.reports {
            assert!(report.metrics.contains_key("rmse"));
            assert_eq!(
                report.metrics.contains_key("r2"),
                report.row_count == 2,
                "a fold report has no R2, the pooled one has it"
            );
        }
    }
}

#[test]
fn browser_hpo_worker_window_reduces_out_of_order_native_results() {
    let (plan, controllers, _, mut request) = durable_host_fixture(false);
    request.trial_budget = 2;
    let options = HostHpoResumeOptions {
        data_fingerprint: "browser-window-data".into(),
        checkpoint: None,
    };
    let mut proposals = DurableHostProposals {
        asked: Vec::new(),
        told: Vec::new(),
        failed: Vec::new(),
        pruned: Vec::new(),
    };
    let window =
        prepare_host_hpo_worker_window(&plan, &request, &options, &mut proposals, 2).unwrap();
    assert_eq!(proposals.asked, vec![0, 1]);
    assert_eq!(window.tasks.len(), 2);
    let mut results = window
        .tasks
        .iter()
        .map(|task| {
            let provider = InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap());
            HostHpoWorkerResult::Complete {
                evidence: evaluate_host_hpo_worker_task(task, &request, &controllers, &provider)
                    .unwrap(),
                data_fingerprint: options.data_fingerprint.clone(),
                fold_evidence: Vec::new(),
            }
        })
        .collect::<Vec<_>>();
    results.reverse();
    let mut tampered = results.clone();
    if let HostHpoWorkerResult::Complete { evidence, .. } = &mut tampered[0] {
        evidence.score += 1.0;
    }
    let mut progress = DurableHostProgress {
        stop_after: usize::MAX,
        checkpoints: Vec::new(),
    };
    assert!(complete_host_hpo_worker_window(
        &plan,
        &request,
        &options,
        window.clone(),
        tampered,
        &mut proposals,
        &mut progress,
    )
    .unwrap_err()
    .to_string()
    .contains("scalar/fold scores differ"));
    assert!(proposals.told.is_empty());
    assert!(progress.checkpoints.is_empty());
    let outcome = complete_host_hpo_worker_window(
        &plan,
        &request,
        &options,
        window,
        results,
        &mut proposals,
        &mut progress,
    )
    .unwrap();
    assert_eq!(outcome.status, HostHpoSearchStatus::Completed);
    assert_eq!(proposals.told, vec![0, 1]);
    assert_eq!(outcome.result.unwrap().selected_trial_index, 0);
    assert_eq!(outcome.checkpoint.unwrap().trials.len(), 2);
    assert_eq!(progress.checkpoints.len(), 2);
}

#[test]
fn host_hpo_sequential_prepares_terminal_before_optimizer_tell() {
    let (plan, controllers, provider, request) = durable_host_fixture(false);
    let prepared = Arc::new(AtomicUsize::new(0));
    struct Proposals {
        prepared: Arc<AtomicUsize>,
    }
    impl HostHpoProposalSource for Proposals {
        fn ask(&mut self, trial_index: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            Ok(Some(BTreeMap::from([(
                "n_components".into(),
                json!([1.0, 3.0, 2.0][trial_index as usize]),
            )])))
        }
        fn tell(&mut self, trial_index: u32, _score: f64) -> Result<()> {
            assert_eq!(
                self.prepared.load(Ordering::SeqCst),
                trial_index as usize + 1
            );
            Ok(())
        }
    }
    struct Progress {
        prepared: Arc<AtomicUsize>,
        published: Vec<usize>,
    }
    impl HostHpoProgress for Progress {
        fn prepare_terminal(
            &mut self,
            checkpoint: &HostHpoCheckpoint,
            _status: HostHpoSearchStatus,
        ) -> Result<()> {
            checkpoint.verify_seal()?;
            self.prepared
                .store(checkpoint.trials.len(), Ordering::SeqCst);
            Ok(())
        }
        fn checkpoint(
            &mut self,
            checkpoint: &HostHpoCheckpoint,
            _status: HostHpoSearchStatus,
        ) -> Result<bool> {
            self.published.push(checkpoint.trials.len());
            Ok(true)
        }
    }
    let mut proposals = Proposals {
        prepared: prepared.clone(),
    };
    let mut progress = Progress {
        prepared,
        published: Vec::new(),
    };
    let result = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut proposals,
            &HostHpoResumeOptions {
                data_fingerprint: "sequential-prepare".into(),
                checkpoint: None,
            },
            &mut progress,
        )
        .unwrap();
    assert_eq!(result.status, HostHpoSearchStatus::Completed);
    assert_eq!(progress.published, vec![0, 1, 2, 3]);
}

fn durable_proposals() -> DurableHostProposals {
    DurableHostProposals {
        asked: Vec::new(),
        told: Vec::new(),
        failed: Vec::new(),
        pruned: Vec::new(),
    }
}

#[test]
fn host_hpo_provider_factory_keeps_candidate_handles_isolated_across_resume() {
    struct ObservedProvider {
        trial_index: u32,
        inner: InMemoryDataProvider,
        dropped: Arc<Mutex<Vec<(u32, usize, usize)>>>,
    }
    impl RuntimeDataProvider for ObservedProvider {
        fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
            self.inner.materialize(request)
        }
        fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
            self.inner.make_view(request)
        }
    }
    impl Drop for ObservedProvider {
        fn drop(&mut self) {
            self.dropped.lock().unwrap().push((
                self.trial_index,
                self.inner.handle_records().len(),
                self.inner.view_records().len(),
            ));
        }
    }
    struct Factory(Arc<Mutex<Vec<(u32, usize, usize)>>>);
    impl HostHpoCandidateProviderFactory for Factory {
        fn create(&self, trial_index: u32) -> Result<Box<dyn RuntimeDataProvider + Send>> {
            Ok(Box::new(ObservedProvider {
                trial_index,
                inner: InMemoryDataProvider::new(ControllerId::new("controller:data")?),
                dropped: self.0.clone(),
            }))
        }
    }
    let (plan, controllers, provider, request) = durable_host_fixture(false);
    let observations = Arc::new(Mutex::new(Vec::new()));
    let factory = Factory(observations.clone());
    let options = HostHpoResumeOptions {
        data_fingerprint: "candidate-local-data".into(),
        checkpoint: None,
    };
    let mut progress = DurableHostProgress {
        stop_after: 1,
        checkpoints: Vec::new(),
    };
    let mut proposals = durable_proposals();
    let first = SequentialScheduler
        .execute_resumable_host_hpo_search_with_provider_factory(
            &plan,
            &controllers,
            &provider,
            &factory,
            &request,
            &mut proposals,
            &options,
            &mut progress,
        )
        .unwrap();
    assert_eq!(first.status, HostHpoSearchStatus::Cancelled);
    assert_eq!(observations.lock().unwrap().len(), 1);
    let resumed = SequentialScheduler
        .execute_resumable_host_hpo_search_with_provider_factory(
            &plan,
            &controllers,
            &provider,
            &factory,
            &request,
            &mut proposals,
            &HostHpoResumeOptions {
                data_fingerprint: "candidate-local-data".into(),
                checkpoint: first.checkpoint,
            },
            &mut DurableHostProgress {
                stop_after: usize::MAX,
                checkpoints: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(resumed.status, HostHpoSearchStatus::Completed);
    assert_eq!(proposals.asked, vec![0, 1, 2]);
    let observed = observations.lock().unwrap();
    assert_eq!(
        observed.iter().map(|entry| entry.0).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert!(observed.iter().all(|entry| entry.1 == 0 && entry.2 == 0));
    assert!(provider.handle_records().is_empty());
    assert!(provider.view_records().is_empty());
}

#[test]
fn host_hpo_parallel_window_overlaps_candidates_and_tells_in_trial_order() {
    struct ProviderFactory;
    impl HostHpoCandidateProviderFactory for ProviderFactory {
        fn create(&self, _trial_index: u32) -> Result<Box<dyn RuntimeDataProvider + Send>> {
            Ok(Box::new(InMemoryDataProvider::new(ControllerId::new(
                "controller:data",
            )?)))
        }
    }
    struct SlowModel {
        inner: VariantScoringController,
        active: Arc<AtomicUsize>,
        maximum: Arc<AtomicUsize>,
    }
    impl RuntimeController for SlowModel {
        fn controller_id(&self) -> &ControllerId {
            self.inner.controller_id()
        }
        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            let current = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.maximum.fetch_max(current, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(25));
            let result = self.inner.invoke(task);
            self.active.fetch_sub(1, Ordering::SeqCst);
            result
        }
    }
    struct ControllerFactory {
        active: Arc<AtomicUsize>,
        maximum: Arc<AtomicUsize>,
    }
    impl HostHpoCandidateControllerFactory for ControllerFactory {
        fn create(&self, _trial_index: u32) -> Result<RuntimeControllerRegistry> {
            let mut registry = RuntimeControllerRegistry::new();
            registry.register(Box::new(MockController {
                id: ControllerId::new("controller:transform")?,
                handle: 1,
                emit_prediction: false,
            }))?;
            registry.register(Box::new(SlowModel {
                inner: VariantScoringController {
                    id: ControllerId::new("controller:model")?,
                    handle: 2,
                    emit_targets: true,
                },
                active: self.active.clone(),
                maximum: self.maximum.clone(),
            }))?;
            Ok(registry)
        }
    }
    struct OrderedProposals(Vec<String>);
    impl HostHpoProposalSource for OrderedProposals {
        fn ask(&mut self, index: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            self.0.push(format!("ask:{index}"));
            Ok(Some(BTreeMap::from([(
                "n_components".into(),
                json!((index + 1) as f64),
            )])))
        }
        fn tell(&mut self, index: u32, _score: f64) -> Result<()> {
            self.0.push(format!("tell:{index}"));
            Ok(())
        }
        fn report_intermediate(&mut self, index: u32, step: u32, _score: f64) -> Result<bool> {
            self.0.push(format!("fold:{index}:{step}"));
            Ok(index == 1 && step == 0)
        }
    }
    let (plan, _controllers, _provider, request) = durable_host_fixture(false);
    let active = Arc::new(AtomicUsize::new(0));
    let maximum = Arc::new(AtomicUsize::new(0));
    let controller_factory = ControllerFactory {
        active,
        maximum: maximum.clone(),
    };
    let mut proposals = OrderedProposals(Vec::new());
    let result = SequentialScheduler
        .execute_parallel_host_hpo_search_with_candidate_factories(
            &plan,
            &ProviderFactory,
            &controller_factory,
            &request,
            &mut proposals,
            2,
        )
        .unwrap();
    assert!(
        maximum.load(Ordering::SeqCst) >= 2,
        "FIT_CV candidates did not overlap"
    );
    assert_eq!(
        proposals.0,
        vec!["ask:0", "ask:1", "tell:0", "tell:1", "ask:2", "tell:2"]
    );
    assert_eq!(result.trials.len(), 3);
    assert_eq!(result.selected_trial_index, 0);

    struct PreparedProgress {
        prepared: Vec<usize>,
        published: Vec<usize>,
        cancel_after_first: bool,
    }
    impl HostHpoProgress for PreparedProgress {
        fn prepare_terminal(
            &mut self,
            checkpoint: &HostHpoCheckpoint,
            _status: HostHpoSearchStatus,
        ) -> Result<()> {
            self.prepared.push(checkpoint.trials.len());
            Ok(())
        }
        fn checkpoint(
            &mut self,
            checkpoint: &HostHpoCheckpoint,
            _status: HostHpoSearchStatus,
        ) -> Result<bool> {
            self.published.push(checkpoint.trials.len());
            Ok(!(self.cancel_after_first && checkpoint.trials.len() == 1))
        }
    }
    let mut pruning_request = request.clone();
    pruning_request.progressive_pruning = true;
    pruning_request.fold_score_reduction = Some(HostHpoFoldReduction::Mean);
    let options = HostHpoResumeOptions {
        data_fingerprint: "parallel-pruning-data".into(),
        checkpoint: None,
    };
    let mut progress = PreparedProgress {
        prepared: Vec::new(),
        published: Vec::new(),
        cancel_after_first: true,
    };
    let mut proposals = OrderedProposals(Vec::new());
    let first = SequentialScheduler
        .execute_resumable_parallel_host_hpo_search_with_candidate_factories(
            &plan,
            &ProviderFactory,
            &controller_factory,
            &pruning_request,
            &mut proposals,
            2,
            &options,
            &mut progress,
        )
        .unwrap();
    assert_eq!(first.status, HostHpoSearchStatus::Cancelled);
    assert_eq!(first.checkpoint.as_ref().unwrap().trials.len(), 2);
    assert_eq!(progress.prepared, vec![1, 2]);
    assert_eq!(progress.published, vec![0, 1, 2, 2]);
    assert_eq!(first.result.as_ref().unwrap().pruned_trials.len(), 1);
    assert!(proposals.0.contains(&"fold:0:0".to_string()));
    assert!(proposals.0.contains(&"fold:1:0".to_string()));
    assert_eq!(
        proposals
            .0
            .iter()
            .filter(|event| *event == "fold:1:1")
            .count(),
        0
    );
    let resumed = SequentialScheduler
        .execute_resumable_parallel_host_hpo_search_with_candidate_factories(
            &plan,
            &ProviderFactory,
            &controller_factory,
            &pruning_request,
            &mut proposals,
            2,
            &HostHpoResumeOptions {
                data_fingerprint: "parallel-pruning-data".into(),
                checkpoint: first.checkpoint,
            },
            &mut PreparedProgress {
                prepared: Vec::new(),
                published: Vec::new(),
                cancel_after_first: false,
            },
        )
        .unwrap();
    assert_eq!(resumed.status, HostHpoSearchStatus::Completed);
    assert_eq!(resumed.checkpoint.unwrap().trials.len(), 3);
    assert!(maximum.load(Ordering::SeqCst) >= 2);
}

#[test]
fn host_hpo_parallel_seals_one_batch_manifest_for_success_and_failure() {
    struct ProviderFactory;
    impl HostHpoCandidateProviderFactory for ProviderFactory {
        fn create(&self, _trial_index: u32) -> Result<Box<dyn RuntimeDataProvider + Send>> {
            Ok(Box::new(InMemoryDataProvider::new(ControllerId::new(
                "controller:data",
            )?)))
        }

        fn batch_generated_view_manifest(
            &self,
            _has_success: bool,
        ) -> Result<Option<serde_json::Value>> {
            Ok(Some(json!({"batch_receipts": ["trial:0", "trial:1"]})))
        }
    }
    struct Model {
        inner: VariantScoringController,
        fail: bool,
    }
    impl RuntimeController for Model {
        fn controller_id(&self) -> &ControllerId {
            self.inner.controller_id()
        }
        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            if self.fail {
                return Err(DagMlError::RuntimeValidation(
                    "deliberate parallel candidate failure".into(),
                ));
            }
            self.inner.invoke(task)
        }
    }
    struct ControllerFactory;
    impl HostHpoCandidateControllerFactory for ControllerFactory {
        fn create(&self, trial_index: u32) -> Result<RuntimeControllerRegistry> {
            let mut registry = RuntimeControllerRegistry::new();
            registry.register(Box::new(MockController {
                id: ControllerId::new("controller:transform")?,
                handle: 1,
                emit_prediction: false,
            }))?;
            registry.register(Box::new(Model {
                inner: VariantScoringController {
                    id: ControllerId::new("controller:model")?,
                    handle: 2,
                    emit_targets: true,
                },
                fail: trial_index == 1,
            }))?;
            Ok(registry)
        }
    }

    let (plan, _, _, mut request) = durable_host_fixture(false);
    request.trial_budget = 2;
    let mut progress = DurableHostProgress {
        stop_after: usize::MAX,
        checkpoints: Vec::new(),
    };
    let error = SequentialScheduler
        .execute_resumable_parallel_host_hpo_search_with_candidate_factories(
            &plan,
            &ProviderFactory,
            &ControllerFactory,
            &request,
            &mut durable_proposals(),
            2,
            &HostHpoResumeOptions {
                data_fingerprint: "parallel-generated-batch".into(),
                checkpoint: None,
            },
            &mut progress,
        )
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("deliberate parallel candidate failure"));
    let checkpoint = &progress.checkpoints.last().unwrap().0;
    checkpoint.verify_seal().unwrap();
    assert_eq!(checkpoint.trials.len(), 2);
    let expected = Some(json!({"batch_receipts": ["trial:0", "trial:1"]}));
    let first = match &checkpoint.trials[0] {
        HostHpoTerminalTrial::Complete { evidence } => &evidence.generated_view_manifest,
        other => panic!("expected complete first candidate, got {other:?}"),
    };
    let second = match &checkpoint.trials[1] {
        HostHpoTerminalTrial::Failed {
            generated_view_manifest,
            ..
        } => generated_view_manifest,
        other => panic!("expected failed second candidate, got {other:?}"),
    };
    assert_eq!(first, &expected);
    assert_eq!(second, &expected);
}

mod typed_parallel_profile_tests {
    use super::*;

    struct ProviderFactory;
    impl HostHpoCandidateProviderFactory for ProviderFactory {
        fn create(&self, _: u32) -> Result<Box<dyn RuntimeDataProvider + Send>> {
            Ok(Box::new(InMemoryDataProvider::new(ControllerId::new(
                "controller:data",
            )?)))
        }
    }

    struct Model {
        inner: VariantScoringController,
        trial: u32,
        first_wave: u32,
        barrier: Arc<std::sync::Barrier>,
        active: Arc<AtomicUsize>,
        maximum: Arc<AtomicUsize>,
        dropped: Arc<AtomicUsize>,
        failure: Option<&'static str>,
    }
    impl Drop for Model {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }
    impl RuntimeController for Model {
        fn controller_id(&self) -> &ControllerId {
            self.inner.controller_id()
        }
        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            let resources = task
                .resources
                .as_ref()
                .expect("admitted native task resources");
            assert_eq!(resources.cpu_threads, 1);
            assert!(resources.gpu_devices.is_empty());
            struct Active<'a>(&'a AtomicUsize);
            impl Drop for Active<'_> {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.maximum.fetch_max(active, Ordering::SeqCst);
            let _active = Active(&self.active);
            if self.trial < self.first_wave
                && task
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| fold.as_str() == "fold:0")
            {
                self.barrier.wait();
            }
            if self.trial == 0 {
                match self.failure {
                    Some("panic") => panic!("typed profile candidate panic"),
                    Some("failure") => {
                        return Err(DagMlError::RuntimeValidation(
                            "typed profile candidate failure".into(),
                        ))
                    }
                    _ => {}
                }
            }
            self.inner.invoke(task)
        }
    }
    struct ControllerFactory {
        barrier: Arc<std::sync::Barrier>,
        first_wave: u32,
        active: Arc<AtomicUsize>,
        maximum: Arc<AtomicUsize>,
        created: Arc<AtomicUsize>,
        dropped: Arc<AtomicUsize>,
        trials: Arc<Mutex<Vec<u32>>>,
        failure: Option<&'static str>,
    }
    impl HostHpoCandidateControllerFactory for ControllerFactory {
        fn create(&self, trial: u32) -> Result<RuntimeControllerRegistry> {
            self.trials.lock().unwrap().push(trial);
            let mut registry = RuntimeControllerRegistry::new();
            registry.register(Box::new(MockController {
                id: ControllerId::new("controller:transform")?,
                handle: 1,
                emit_prediction: false,
            }))?;
            registry.register(Box::new(Model {
                inner: VariantScoringController {
                    id: ControllerId::new("controller:model")?,
                    handle: 2,
                    emit_targets: true,
                },
                trial,
                first_wave: self.first_wave,
                barrier: self.barrier.clone(),
                active: self.active.clone(),
                maximum: self.maximum.clone(),
                dropped: self.dropped.clone(),
                failure: self.failure,
            }))?;
            self.created.fetch_add(1, Ordering::SeqCst);
            Ok(registry)
        }
    }
    #[derive(Default)]
    struct Proposals {
        asked: Vec<u32>,
        terminals: Vec<(u32, &'static str)>,
    }
    impl HostHpoProposalSource for Proposals {
        fn ask(&mut self, trial: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            self.asked.push(trial);
            Ok(Some(BTreeMap::from([(
                "n_components".into(),
                json!(trial + 1),
            )])))
        }
        fn tell(&mut self, trial: u32, _: f64) -> Result<()> {
            self.terminals.push((trial, "complete"));
            Ok(())
        }
        fn fail(&mut self, trial: u32, _: &str) -> Result<()> {
            self.terminals.push((trial, "failed"));
            Ok(())
        }
    }
    struct Progress {
        active: Arc<AtomicUsize>,
        created: Arc<AtomicUsize>,
        dropped: Arc<AtomicUsize>,
        stop_after: Option<usize>,
        checkpoints: Vec<HostHpoCheckpoint>,
    }
    impl HostHpoProgress for Progress {
        fn prepare_terminal(
            &mut self,
            _: &HostHpoCheckpoint,
            _: HostHpoSearchStatus,
        ) -> Result<()> {
            assert_eq!(self.active.load(Ordering::SeqCst), 0);
            assert_eq!(
                self.created.load(Ordering::SeqCst),
                self.dropped.load(Ordering::SeqCst)
            );
            Ok(())
        }
        fn checkpoint(
            &mut self,
            checkpoint: &HostHpoCheckpoint,
            _: HostHpoSearchStatus,
        ) -> Result<bool> {
            self.prepare_terminal(checkpoint, HostHpoSearchStatus::Running)?;
            self.checkpoints.push(checkpoint.clone());
            Ok(self
                .stop_after
                .is_none_or(|limit| checkpoint.trials.len() < limit))
        }
    }

    fn run_case(budget: u32, workers: usize, cancel: bool, failure: Option<&'static str>) {
        let (plan, _, _, mut request) = durable_host_fixture(false);
        request.trial_budget = budget;
        request.optimizer_descriptor.extend(
            serde_json::from_value::<BTreeMap<String, serde_json::Value>>(json!({
                "n_jobs":workers, "sampler":"random", "pruner":null,
                "parallel_execution":{"schema_version":1, "profile":"sequential_cpu_v1",
                    "workers":workers, "cpu_threads":1, "gpu_devices":[],
                    "build":{"schema_version":1, "blas":false, "openmp":false, "cuda":false}}
            }))
            .unwrap(),
        );
        let first_wave = workers.min(budget as usize);
        let factory = ControllerFactory {
            barrier: Arc::new(std::sync::Barrier::new(first_wave)),
            first_wave: first_wave as u32,
            active: Arc::new(AtomicUsize::new(0)),
            maximum: Arc::new(AtomicUsize::new(0)),
            created: Arc::new(AtomicUsize::new(0)),
            dropped: Arc::new(AtomicUsize::new(0)),
            trials: Arc::new(Mutex::new(Vec::new())),
            failure,
        };
        let mut progress = Progress {
            active: factory.active.clone(),
            created: factory.created.clone(),
            dropped: factory.dropped.clone(),
            stop_after: cancel.then_some(1),
            checkpoints: Vec::new(),
        };
        let mut proposals = Proposals::default();
        let options = HostHpoResumeOptions {
            data_fingerprint: "typed:profile:cohort".into(),
            checkpoint: None,
        };
        let result = SequentialScheduler
            .execute_resumable_parallel_host_hpo_search_with_candidate_factories(
                &plan,
                &ProviderFactory,
                &factory,
                &request,
                &mut proposals,
                workers,
                &options,
                &mut progress,
            );
        assert_eq!(factory.active.load(Ordering::SeqCst), 0);
        assert_eq!(
            factory.created.load(Ordering::SeqCst),
            factory.dropped.load(Ordering::SeqCst)
        );
        assert!(factory.maximum.load(Ordering::SeqCst) >= first_wave);
        if let Some(failure) = failure {
            let error = result.unwrap_err().to_string();
            assert!(error.contains(if failure == "panic" {
                "worker panicked"
            } else {
                "candidate failure"
            }));
            let saved = progress.checkpoints.last().unwrap();
            saved.verify_seal().unwrap();
            assert_eq!(saved.trials.len(), first_wave);
            assert!(matches!(
                &saved.trials[0],
                HostHpoTerminalTrial::Failed { .. }
            ));
            assert!(matches!(
                &saved.trials[1],
                HostHpoTerminalTrial::Complete { .. }
            ));
            assert_eq!(proposals.terminals, vec![(0, "failed"), (1, "complete")]);
            return;
        }
        let first = result.unwrap();
        if cancel {
            assert_eq!(first.status, HostHpoSearchStatus::Cancelled);
            assert_eq!(first.checkpoint.as_ref().unwrap().trials.len(), first_wave);
            progress.stop_after = None;
            let resumed = SequentialScheduler
                .execute_resumable_parallel_host_hpo_search_with_candidate_factories(
                    &plan,
                    &ProviderFactory,
                    &factory,
                    &request,
                    &mut proposals,
                    workers,
                    &HostHpoResumeOptions {
                        checkpoint: first.checkpoint,
                        data_fingerprint: options.data_fingerprint,
                    },
                    &mut progress,
                )
                .unwrap();
            assert_eq!(resumed.status, HostHpoSearchStatus::Completed);
            assert_eq!(resumed.checkpoint.unwrap().trials.len(), budget as usize);
        } else {
            assert_eq!(first.status, HostHpoSearchStatus::Completed);
            assert_eq!(first.checkpoint.unwrap().trials.len(), budget as usize);
        }
        assert_eq!(proposals.asked, (0..budget).collect::<Vec<_>>());
        assert_eq!(
            proposals.terminals,
            (0..budget)
                .map(|index| (index, "complete"))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            *factory.trials.lock().unwrap(),
            (0..budget).collect::<Vec<_>>()
        );
        assert_eq!(factory.created.load(Ordering::SeqCst), budget as usize);
        assert_eq!(factory.dropped.load(Ordering::SeqCst), budget as usize);
    }

    #[test]
    fn bounded_profile_joins_partial_windows_and_resumes_after_cancellation() {
        for (budget, workers, cancel) in [(1, 4, false), (3, 2, false), (5, 4, false), (5, 2, true)]
        {
            run_case(budget, workers, cancel, None);
        }
    }

    #[test]
    fn bounded_profile_failure_and_panic_preserve_sibling_terminal_and_drop_owners() {
        for failure in ["failure", "panic"] {
            run_case(3, 2, false, Some(failure));
        }
    }
}

#[test]
fn host_hpo_durable_masked_regression_resumes_with_native_scores_and_unchanged_selection() {
    struct MaskedModel {
        inner: VariantScoringController,
        hidden: f64,
    }
    impl RuntimeController for MaskedModel {
        fn controller_id(&self) -> &ControllerId {
            self.inner.controller_id()
        }
        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            let mut result = self.inner.invoke(task)?;
            let hidden_id = SampleId::new(if task.fold_id.as_ref().unwrap().as_str() == "fold:0" {
                "s3"
            } else {
                "s4"
            })
            .unwrap();
            let prediction = &mut result.predictions[0];
            prediction.sample_ids.push(hidden_id.clone());
            prediction.values.push(vec![1e10]);
            let targets = &mut result.regression_targets[0];
            targets
                .unit_ids
                .push(crate::aggregation::PredictionUnitId::Sample(hidden_id));
            targets.values.push(vec![self.hidden]);
            targets.validity_masks = Some(vec![vec![true], vec![false]]);
            Ok(result)
        }
    }
    let (base_plan, _, provider, request) = durable_host_fixture(false);
    let mut campaign = base_plan.campaign.clone();
    let folds = campaign
        .split_invocation
        .as_mut()
        .unwrap()
        .fold_set
        .as_mut()
        .unwrap();
    let s3 = SampleId::new("s3").unwrap();
    let s4 = SampleId::new("s4").unwrap();
    folds.sample_ids.extend([s3.clone(), s4.clone()]);
    folds.folds[0].validation_sample_ids.push(s3.clone());
    folds.folds[0].train_sample_ids.push(s4.clone());
    folds.folds[1].validation_sample_ids.push(s4);
    folds.folds[1].train_sample_ids.push(s3);
    let plan = build_execution_plan(
        "plan:host_hpo:masked",
        simple_graph(),
        campaign,
        &manifests(),
    )
    .unwrap();
    let controllers = |hidden| {
        let mut registry = RuntimeControllerRegistry::new();
        registry
            .register(Box::new(MockController {
                id: ControllerId::new("controller:transform").unwrap(),
                handle: 1,
                emit_prediction: false,
            }))
            .unwrap();
        registry
            .register(Box::new(MaskedModel {
                inner: VariantScoringController {
                    id: ControllerId::new("controller:model").unwrap(),
                    handle: 2,
                    emit_targets: true,
                },
                hidden,
            }))
            .unwrap();
        registry
    };
    let mut progress = DurableHostProgress {
        stop_after: 1,
        checkpoints: Vec::new(),
    };
    let mut proposals = durable_proposals();
    let options = HostHpoResumeOptions {
        data_fingerprint: "observed-targets-and-mask".into(),
        checkpoint: None,
    };
    let first = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers(42.0),
            &provider,
            &request,
            &mut proposals,
            &options,
            &mut progress,
        )
        .unwrap();
    assert_eq!(first.status, HostHpoSearchStatus::Cancelled);
    let checkpoint =
        serde_json::from_value(serde_json::to_value(first.checkpoint.unwrap()).unwrap()).unwrap();
    let mut resumed_proposals = durable_proposals();
    progress.stop_after = usize::MAX;
    let resumed = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers(-1e100),
            &provider,
            &request,
            &mut resumed_proposals,
            &HostHpoResumeOptions {
                checkpoint: Some(checkpoint),
                data_fingerprint: options.data_fingerprint.clone(),
            },
            &mut progress,
        )
        .unwrap();
    assert_eq!(resumed_proposals.asked, [1, 2]);
    let continuous = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers(1e100),
            &provider,
            &request,
            &mut durable_proposals(),
            &options,
            &mut progress,
        )
        .unwrap();
    let resumed = resumed.result.unwrap();
    assert_eq!(
        serde_json::to_value(&resumed).unwrap(),
        serde_json::to_value(continuous.result.unwrap()).unwrap()
    );
    assert_eq!(resumed.selected_trial_index, 0);
    for trial in &resumed.trials {
        let average = trial
            .scores
            .reports
            .iter()
            .find(|report| report.fold_id.as_ref().unwrap().as_str() == "avg")
            .unwrap();
        assert_eq!(
            average.row_count, 4,
            "hidden labels do not remove OOF predictions"
        );
    }
}

#[test]
fn captured_masked_targets_realign_masks_with_sample_ids() {
    let ids = [SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()];
    let targets = RegressionTargetBlock {
        level: PredictionLevel::Sample,
        unit_ids: ids
            .iter()
            .rev()
            .cloned()
            .map(crate::aggregation::PredictionUnitId::Sample)
            .collect(),
        values: vec![vec![0.0, 2.0], vec![1.0, 0.0]].into(),
        validity_masks: Some(vec![vec![false, true], vec![true, false]]),
        target_names: vec!["a".into(), "b".into()],
    };
    let aligned = target_block_aligned_to_samples(&ids, &targets);
    assert_eq!(aligned.values, vec![vec![1.0, 0.0], vec![0.0, 2.0]]);
    assert_eq!(
        aligned.validity_masks,
        Some(vec![vec![true, false], vec![false, true]])
    );
}

#[test]
fn host_hpo_durable_cancel_resume_preserves_old_winner_and_total_budget() {
    let (plan, controllers, provider, mut request) = durable_host_fixture(false);
    let options = HostHpoResumeOptions {
        data_fingerprint: "data:with-relations".into(),
        checkpoint: None,
    };
    let mut first = durable_proposals();
    let mut progress = DurableHostProgress {
        stop_after: 1,
        checkpoints: Vec::new(),
    };
    let interrupted = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut first,
            &options,
            &mut progress,
        )
        .unwrap();
    assert_eq!(interrupted.status, HostHpoSearchStatus::Cancelled);
    assert_eq!(first.asked, [0]);
    assert_eq!(first.told, [0]);
    assert_eq!(
        progress.checkpoints.last().unwrap().1,
        HostHpoSearchStatus::Cancelled
    );
    let serialized = serde_json::to_value(&interrupted).unwrap();
    assert_eq!(serialized["selected_trial_index"], 0);
    let checkpoint: HostHpoCheckpoint =
        serde_json::from_value(serialized["checkpoint"].clone()).unwrap();
    let old_score_set =
        serde_json::to_value(&interrupted.result.as_ref().unwrap().trials[0].scores).unwrap();

    // A completed one-trial budget can also be extended to three.
    request.trial_budget = 1;
    let mut no_work = durable_proposals();
    let mut progress = DurableHostProgress {
        stop_after: usize::MAX,
        checkpoints: Vec::new(),
    };
    let options = HostHpoResumeOptions {
        checkpoint: Some(checkpoint),
        ..options
    };
    let completed = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut no_work,
            &options,
            &mut progress,
        )
        .unwrap();
    assert_eq!(completed.status, HostHpoSearchStatus::Completed);
    assert!(no_work.asked.is_empty());
    request.trial_budget = 3;
    let mut resumed = durable_proposals();
    let finished = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut resumed,
            &options,
            &mut progress,
        )
        .unwrap();
    assert_eq!(resumed.asked, [1, 2]);
    assert_eq!(resumed.told, [1, 2]);
    assert_eq!(finished.status, HostHpoSearchStatus::Completed);
    assert_eq!(finished.checkpoint.as_ref().unwrap().trials.len(), 3);
    let result = finished.result.unwrap();
    assert_eq!(
        result.selected_trial_index, 0,
        "historical winner must participate in native SELECT"
    );
    assert_eq!(
        serde_json::to_value(&result.trials[0].scores).unwrap(),
        old_score_set
    );
    assert_eq!(
        result
            .trials
            .iter()
            .map(|trial| trial.trial_index)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );

    let mut uninterrupted = durable_proposals();
    let baseline = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut uninterrupted,
            &HostHpoResumeOptions {
                checkpoint: None,
                ..options
            },
            &mut progress,
        )
        .unwrap();
    assert_eq!(
        serde_json::to_value(&result).unwrap(),
        serde_json::to_value(baseline.result.unwrap()).unwrap()
    );
}

#[test]
fn host_hpo_durable_refuses_changed_binding_corruption_and_inconsistent_scores_before_ask() {
    let (plan, controllers, provider, request) = durable_host_fixture(false);
    let mut progress = DurableHostProgress {
        stop_after: 1,
        checkpoints: Vec::new(),
    };
    let options = HostHpoResumeOptions {
        data_fingerprint: "data:A".into(),
        checkpoint: None,
    };
    let first = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut durable_proposals(),
            &options,
            &mut progress,
        )
        .unwrap();
    let checkpoint = first.checkpoint.unwrap();
    for mutation in [
        "data",
        "space",
        "seed",
        "metric",
        "reduction",
        "graph",
        "controller",
        "campaign",
        "fold",
        "corruption",
        "indices",
        "scores",
    ] {
        let mut changed_plan = plan.clone();
        let mut changed_request = request.clone();
        let mut changed_checkpoint = checkpoint.clone();
        let mut data_fingerprint = "data:A".to_string();
        match mutation {
            "data" => data_fingerprint = "data:B".into(),
            "space" => {
                changed_request
                    .optimizer_descriptor
                    .insert("space".into(), json!({"n_components":[2,3]}));
            }
            "seed" => {
                changed_request
                    .optimizer_descriptor
                    .insert("seed".into(), json!(99));
            }
            "metric" => changed_request.metric = RegressionMetricKind::Mae,
            "reduction" => changed_request.fold_score_reduction = Some(HostHpoFoldReduction::Mean),
            "graph" => changed_checkpoint.binding.graph_fingerprint = "different".into(),
            "controller" => changed_checkpoint.binding.controller_fingerprint = "different".into(),
            "campaign" => changed_checkpoint.binding.campaign_fingerprint = "different".into(),
            "fold" => changed_checkpoint.binding.fold_set_fingerprint = "different".into(),
            "corruption" => changed_checkpoint.fingerprint = "broken".into(),
            "indices" | "scores" => {
                let HostHpoTerminalTrial::Complete { evidence } = &mut changed_checkpoint.trials[0]
                else {
                    panic!("expected success")
                };
                if mutation == "indices" {
                    evidence.trial_index = 5;
                } else {
                    evidence.score += 0.5;
                }
                // Even a recomputed integrity digest cannot bypass semantic checks.
                changed_checkpoint.fingerprint = stable_json_fingerprint(&(
                    changed_checkpoint.schema_version,
                    &changed_checkpoint.binding,
                    &changed_checkpoint.trials,
                ))
                .unwrap();
            }
            _ => unreachable!(),
        }
        // Keep the current plan itself valid; mismatches belong to checkpoint validation.
        changed_plan.id = plan.id.clone();
        let options = HostHpoResumeOptions {
            data_fingerprint,
            checkpoint: Some(changed_checkpoint),
        };
        let mut proposals = durable_proposals();
        assert!(
            SequentialScheduler
                .execute_resumable_host_hpo_search(
                    &changed_plan,
                    &controllers,
                    &provider,
                    &changed_request,
                    &mut proposals,
                    &options,
                    &mut progress
                )
                .is_err(),
            "{mutation}"
        );
        assert!(
            proposals.asked.is_empty(),
            "{mutation} cannot ask an optimizer"
        );
    }
}

#[test]
fn host_hpo_durable_records_failed_trial_and_never_replays_it() {
    let (plan, controllers, provider, request) = durable_host_fixture(true);
    let options = HostHpoResumeOptions {
        data_fingerprint: "data".into(),
        checkpoint: None,
    };
    let mut proposals = durable_proposals();
    let mut progress = DurableHostProgress {
        stop_after: usize::MAX,
        checkpoints: Vec::new(),
    };
    let failed = SequentialScheduler.execute_resumable_host_hpo_search(
        &plan,
        &controllers,
        &provider,
        &request,
        &mut proposals,
        &options,
        &mut progress,
    );
    assert!(failed
        .unwrap_err()
        .to_string()
        .contains("deliberate second trial failure"));
    assert_eq!(proposals.asked, [0, 1]);
    assert_eq!(proposals.failed, [1]);
    let (checkpoint, status) = progress.checkpoints.last().unwrap();
    assert_eq!(*status, HostHpoSearchStatus::Failed);
    assert!(matches!(
        &checkpoint.trials[1],
        HostHpoTerminalTrial::Failed { trial_index: 1, .. }
    ));
    let options = HostHpoResumeOptions {
        checkpoint: Some(checkpoint.clone()),
        ..options
    };
    let mut resumed = durable_proposals();
    let finished = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut resumed,
            &options,
            &mut progress,
        )
        .unwrap();
    assert_eq!(resumed.asked, [2]);
    assert_eq!(finished.checkpoint.unwrap().trials.len(), 3);
    assert_eq!(finished.result.unwrap().trials.len(), 2);
}

struct SharedModel(Arc<RuntimeControllerRegistry>);

impl HostHpoCandidateProviderFactory for SharedModel {
    fn create(&self, _: u32) -> Result<Box<dyn RuntimeDataProvider + Send>> {
        let id = ControllerId::new("controller:data")?;
        Ok(Box::new(InMemoryDataProvider::new(id)))
    }
}

impl HostHpoCandidateControllerFactory for SharedModel {
    fn create(&self, _: u32) -> Result<RuntimeControllerRegistry> {
        struct Shared(ControllerId, Arc<RuntimeControllerRegistry>);
        impl RuntimeController for Shared {
            fn controller_id(&self) -> &ControllerId {
                &self.0
            }
            fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
                self.1.get(&self.0).unwrap().invoke(task)
            }
        }
        let mut registry = RuntimeControllerRegistry::new();
        for name in ["controller:transform", "controller:model"] {
            let id = ControllerId::new(name)?;
            registry.register(Box::new(Shared(id, self.0.clone())))?;
        }
        Ok(registry)
    }
}

fn failed_operator(message: String) -> DagMlError {
    DagMlError::operator_failure(message.clone(), &message)
}

/// The search of three trials, with one worker or two, kept in a checkpoint or not.
fn search_with_failing_operators(
    failing: &'static [u32],
    failure: fn(String) -> DagMlError,
    workers: usize,
    durable: bool,
) -> (
    Result<Option<HostHpoSearchResult>>,
    DurableHostProposals,
    DurableHostProgress,
) {
    let (plan, controllers, provider, request) = failing_host_fixture(failing, failure);
    let shared = SharedModel(Arc::new(controllers));
    let options = HostHpoResumeOptions {
        data_fingerprint: "data".into(),
        checkpoint: None,
    };
    let mut proposals = durable_proposals();
    let mut progress = DurableHostProgress {
        stop_after: usize::MAX,
        checkpoints: Vec::new(),
    };
    let scheduler = SequentialScheduler;
    let result = match (workers, durable) {
        (1, true) => scheduler
            .execute_resumable_host_hpo_search(
                &plan,
                &shared.0,
                &provider,
                &request,
                &mut proposals,
                &options,
                &mut progress,
            )
            .map(|outcome| outcome.result),
        (1, false) => scheduler
            .execute_host_hpo_search(&plan, &shared.0, &provider, &request, &mut proposals)
            .map(Some),
        (_, true) => scheduler
            .execute_resumable_parallel_host_hpo_search_with_candidate_factories(
                &plan,
                &shared,
                &shared,
                &request,
                &mut proposals,
                workers,
                &options,
                &mut progress,
            )
            .map(|outcome| outcome.result),
        (_, false) => scheduler
            .execute_parallel_host_hpo_search_with_candidate_factories(
                &plan,
                &shared,
                &shared,
                &request,
                &mut proposals,
                workers,
            )
            .map(Some),
    };
    (result, proposals, progress)
}

/// The trials try 1, 3 and 2 components, and their RMSE is the number of components.
#[test]
fn host_hpo_goes_on_after_a_trial_whose_operator_failed() {
    for (workers, durable) in [(1, false), (1, true), (2, false), (2, true)] {
        let (result, proposals, progress) =
            search_with_failing_operators(&[0], failed_operator, workers, durable);
        let result = result.unwrap().unwrap();
        assert_eq!(result.selected_trial_index, 2);
        assert_eq!(result.selected_params["n_components"], json!(2.0));
        assert_eq!(result.trials.len(), 2);
        assert_eq!(proposals.asked, [0, 1, 2]);
        assert_eq!(proposals.failed, [0]);
        assert_eq!(proposals.told, [1, 2]);
        if durable {
            let (checkpoint, status) = progress.checkpoints.last().unwrap();
            assert_eq!(*status, HostHpoSearchStatus::Completed);
            assert!(matches!(
                &checkpoint.trials[0],
                HostHpoTerminalTrial::Failed { error, .. }
                    if error.contains("deliberate first trial failure")
            ));
        }

        let (result, proposals, _) =
            search_with_failing_operators(&[0, 1, 2], failed_operator, workers, durable);
        let error = result.unwrap_err();
        assert_eq!(error.code(), "operator_failure");
        assert!(
            error.to_string().contains("deliberate first trial failure"),
            "{error}"
        );
        assert_eq!(proposals.failed, [0, 1, 2]);
    }
}

/// A host stops the run in the second trial: by its stop function, or by the error of the operator
/// that it interrupts. This trial has no result, so the same search evaluates it again.
#[test]
fn host_hpo_keeps_no_trial_that_its_host_stopped() {
    let run = |failing, error, workers, stop: bool| {
        let listener = RunListener {
            on_task: Arc::new(|_| {}),
            stop: Arc::new(move || stop),
        };
        observe_tasks(listener, || {
            search_with_failing_operators(failing, error, workers, true)
        })
    };
    for workers in [1, 2] {
        let (stopped, proposals, progress) = run(&[1], DagMlError::RunStopped, workers, false);
        assert_eq!(stopped.unwrap_err().code(), "run_stopped");
        assert!(proposals.failed.is_empty(), "{workers}");
        let (checkpoint, _) = progress.checkpoints.last().unwrap();
        assert_eq!(checkpoint.trials.len(), 1, "{workers}");
        assert!(matches!(
            &checkpoint.trials[0],
            HostHpoTerminalTrial::Complete { .. }
        ));
        // The operator itself was interrupted, and the host says that it asked for it.
        let (stopped, proposals, progress) = run(&[0], failed_operator, workers, true);
        assert!(stopped.is_err());
        assert!(proposals.failed.is_empty(), "{workers}");
        let mut saved = progress.checkpoints.iter();
        assert!(saved.all(|(checkpoint, _)| checkpoint.trials.is_empty()));
    }
    let listener = RunListener {
        on_task: Arc::new(|_| {}),
        stop: Arc::new(|| true),
    };
    let message = observe_tasks(listener, || {
        Observer::start_trials(2);
        Observer::current().unwrap().check().unwrap_err()
    });
    let expected = "cancelled during a trial, after 2 finished ones";
    assert!(message.to_string().contains(expected), "{message}");
}

/// An operator that ends its trial prunes it: no score, and no failure for the optimiser.
#[test]
fn host_hpo_prunes_the_trial_that_its_operator_ends() {
    for (workers, durable) in [(1, false), (1, true), (2, false), (2, true)] {
        let ended = |message| failed_operator(message).that_prunes();
        let (result, proposals, progress) =
            search_with_failing_operators(&[0], ended, workers, durable);
        let result = result.unwrap().unwrap();
        assert_eq!(result.selected_trial_index, 2);
        assert_eq!((result.trials.len(), result.pruned_trials.len()), (2, 1));
        assert_eq!(result.pruned_trials[0].params["n_components"], json!(1.0));
        assert_eq!(
            (&proposals.pruned[..], &proposals.told[..]),
            (&[0][..], &[1, 2][..])
        );
        assert!(proposals.failed.is_empty());
        if durable {
            let (checkpoint, _) = progress.checkpoints.last().unwrap();
            let first = &checkpoint.trials[0];
            assert!(matches!(first, HostHpoTerminalTrial::Pruned { .. }));
        }
        let (result, ..) = search_with_failing_operators(&[0, 1, 2], ended, workers, durable);
        let error = result.unwrap_err().to_string();
        assert!(error.contains("deliberate first trial failure"), "{error}");
    }
}

#[test]
fn host_hpo_durable_cancel_before_first_trial_has_no_fabricated_winner() {
    let (plan, controllers, provider, request) = durable_host_fixture(false);
    let mut progress = DurableHostProgress {
        stop_after: 0,
        checkpoints: Vec::new(),
    };
    let mut proposals = durable_proposals();
    let result = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut proposals,
            &HostHpoResumeOptions {
                data_fingerprint: "data".into(),
                checkpoint: None,
            },
            &mut progress,
        )
        .unwrap();
    assert_eq!(result.status, HostHpoSearchStatus::Cancelled);
    assert!(result.result.is_none());
    assert!(proposals.asked.is_empty());
    assert!(serde_json::to_value(result)
        .unwrap()
        .get("selected_trial_index")
        .is_none());
}

#[test]
fn host_hpo_bindings_validate_before_callbacks_and_preserve_legacy_wire() {
    let (plan, controllers, provider, request) = durable_host_fixture(false);
    let legacy = serde_json::to_value(&request).unwrap();
    assert!(legacy.get("parameter_bindings").is_none());
    let mut explicit_empty = legacy.clone();
    explicit_empty["parameter_bindings"] = json!({});
    let decoded: HostHpoSearchRequest = serde_json::from_value(explicit_empty).unwrap();
    assert_eq!(serde_json::to_value(decoded).unwrap(), legacy);

    let binding = |node: &str, path: &str| HostHpoParameterBinding {
        node_id: NodeId::new(node).unwrap(),
        param_path: path.into(),
        copies: Vec::new(),
    };
    for bindings in [
        BTreeMap::from([("alpha".into(), binding("missing", "alpha"))]),
        BTreeMap::from([(" ".into(), binding("model:pls", "alpha"))]),
        BTreeMap::from([("alpha".into(), binding("model:pls", " "))]),
        BTreeMap::from([
            ("a".into(), binding("model:pls", "alpha")),
            ("b".into(), binding("model:pls", "alpha")),
        ]),
    ] {
        let mut invalid = request.clone();
        invalid.parameter_bindings = bindings;
        let mut proposals = durable_proposals();
        let mut progress = DurableHostProgress {
            stop_after: usize::MAX,
            checkpoints: Vec::new(),
        };
        assert!(SequentialScheduler
            .execute_resumable_host_hpo_search(
                &plan,
                &controllers,
                &provider,
                &invalid,
                &mut proposals,
                &HostHpoResumeOptions {
                    data_fingerprint: "data".into(),
                    checkpoint: None
                },
                &mut progress,
            )
            .is_err());
        assert!(proposals.asked.is_empty());
        assert!(progress.checkpoints.is_empty());
    }
    let mut explicit = request.clone();
    explicit
        .parameter_bindings
        .insert("other".into(), binding("model:pls", "alpha"));
    let mut proposals = durable_proposals();
    let error = SequentialScheduler
        .execute_host_hpo_search(&plan, &controllers, &provider, &explicit, &mut proposals)
        .unwrap_err();
    assert!(error.to_string().contains("has no parameter binding"));
    assert_eq!(proposals.asked, [0]);
    assert!(proposals.told.is_empty());
}

#[test]
fn host_hpo_bindings_route_nested_stacking_and_resume_without_replaying() {
    struct Proposals {
        asked: Vec<u32>,
    }
    impl HostHpoProposalSource for Proposals {
        fn ask(&mut self, index: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            self.asked.push(index);
            Ok(Some(BTreeMap::from([
                ("branches.a.alpha".into(), json!(index + 1)),
                ("branches.b.alpha".into(), json!(10 * (index + 1))),
                ("meta.alpha".into(), json!(100 * (index + 1))),
            ])))
        }
        fn tell(&mut self, _: u32, _: f64) -> Result<()> {
            Ok(())
        }
    }
    struct NestedModel {
        inner: VariantScoringController,
        folds: BTreeMap<FoldId, FoldAssignment>,
        calls: Arc<Mutex<Vec<(String, String)>>>,
    }
    impl RuntimeController for NestedModel {
        fn controller_id(&self) -> &ControllerId {
            self.inner.controller_id()
        }
        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            assert_eq!(task.phase, Phase::FitCv);
            let fold = &self.folds[task.fold_id.as_ref().unwrap()];
            let node = task.node_plan.node_id.as_str();
            let alpha = task.node_plan.params["alpha"].as_f64().unwrap();
            let index = task
                .variant_id
                .as_ref()
                .unwrap()
                .as_str()
                .rsplit(':')
                .next()
                .unwrap()
                .parse::<u32>()
                .unwrap();
            let scale = match node {
                "model:base.a" => 1,
                "model:base.b" => 10,
                _ => 100,
            };
            assert_eq!(alpha, f64::from(scale * (index + 1)));
            self.calls
                .lock()
                .unwrap()
                .push((node.into(), fold.fold_id.to_string()));
            if node == "model:meta" {
                assert_eq!(task.prediction_inputs.len(), 4);
                for (key, input) in &task.prediction_inputs {
                    if key.ends_with(":outer") {
                        assert_eq!(input.sample_ids, fold.validation_sample_ids);
                    } else {
                        assert_eq!(input.sample_ids, fold.train_sample_ids);
                        assert!(input
                            .sample_ids
                            .iter()
                            .all(|id| !fold.validation_sample_ids.contains(id)));
                        assert!(input.fold_ids.iter().all(|id| id != &fold.fold_id));
                    }
                    let base_scale = if key.contains("base.a") { 1 } else { 10 };
                    assert!(input
                        .values
                        .iter()
                        .all(|row| row == &vec![f64::from(base_scale * (index + 1))]));
                }
            }
            let mut result = self.inner.invoke(task)?;
            result.predictions = vec![PredictionBlock {
                prediction_id: Some(format!("pred:{node}:{}", fold.fold_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: Some("pred".into()),
                partition: PredictionPartition::Validation,
                fold_id: Some(fold.fold_id.clone()),
                sample_ids: fold.validation_sample_ids.clone(),
                values: vec![vec![alpha]; fold.validation_sample_ids.len()].into(),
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
    let samples = (1..=6)
        .map(|i| SampleId::new(format!("s{i}")).unwrap())
        .collect::<Vec<_>>();
    let outer = crate::fold::KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("outer", &samples)
    .unwrap();
    let plan = nested_stacking_test_plan(outer.clone(), false);
    let nested = nested_stacking_campaign_plan(&plan).unwrap().unwrap();
    let folds = outer
        .folds
        .iter()
        .chain(
            nested
                .outer_scopes
                .iter()
                .flat_map(|scope| &scope.inner.inner_fold_set.folds),
        )
        .map(|fold| (fold.fold_id.clone(), fold.clone()))
        .collect();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(NestedModel {
            inner: VariantScoringController {
                id: ControllerId::new("controller:model").unwrap(),
                handle: 1,
                emit_targets: true,
            },
            folds,
            calls: calls.clone(),
        }))
        .unwrap();
    let provider = InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap());
    let (_, _, _, mut request) = durable_host_fixture(false);
    request.target_node = NodeId::new("model:meta").unwrap();
    request.fold_score_reduction = Some(HostHpoFoldReduction::Mean);
    request.parameter_bindings = [
        ("branches.a.alpha", "model:base.a"),
        ("branches.b.alpha", "model:base.b"),
        ("meta.alpha", "model:meta"),
    ]
    .into_iter()
    .map(|(path, node)| {
        (
            path.into(),
            HostHpoParameterBinding {
                node_id: NodeId::new(node).unwrap(),
                param_path: "alpha".into(),
                copies: Vec::new(),
            },
        )
    })
    .collect();
    let options = HostHpoResumeOptions {
        data_fingerprint: "nested:data".into(),
        checkpoint: None,
    };
    let mut progress = DurableHostProgress {
        stop_after: 1,
        checkpoints: Vec::new(),
    };
    let first = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut Proposals { asked: Vec::new() },
            &options,
            &mut progress,
        )
        .unwrap();
    assert_eq!(first.status, HostHpoSearchStatus::Cancelled);
    assert_eq!(
        calls.lock().unwrap().len(),
        21,
        "2 bases × (2 inner + 1 outer) × 3 folds + 3 meta fits"
    );
    let options = HostHpoResumeOptions {
        checkpoint: first.checkpoint,
        ..options
    };
    let mut changed = request.clone();
    changed
        .parameter_bindings
        .get_mut("branches.a.alpha")
        .unwrap()
        .param_path = "beta".into();
    let mut rejected = Proposals { asked: Vec::new() };
    assert!(SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &changed,
            &mut rejected,
            &options,
            &mut progress,
        )
        .unwrap_err()
        .to_string()
        .contains("binding mismatch"));
    assert!(rejected.asked.is_empty());
    assert_eq!(calls.lock().unwrap().len(), 21);
    progress.stop_after = usize::MAX;
    let mut resumed = Proposals { asked: Vec::new() };
    let result = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut resumed,
            &options,
            &mut progress,
        )
        .unwrap()
        .result
        .unwrap();
    assert_eq!(resumed.asked, [1, 2]);
    assert_eq!(calls.lock().unwrap().len(), 63);
    assert_eq!(result.selected_trial_index, 0);
    assert_eq!(
        result.trials.iter().map(|t| t.score).collect::<Vec<_>>(),
        [100.0, 200.0, 300.0]
    );
    assert_eq!(result.selected_params["branches.b.alpha"], json!(10));
    let baseline = SequentialScheduler
        .execute_resumable_host_hpo_search(
            &plan,
            &controllers,
            &provider,
            &request,
            &mut Proposals { asked: Vec::new() },
            &HostHpoResumeOptions {
                checkpoint: None,
                ..options
            },
            &mut progress,
        )
        .unwrap()
        .result
        .unwrap();
    assert_eq!(
        serde_json::to_value(result).unwrap(),
        serde_json::to_value(baseline).unwrap()
    );
}
