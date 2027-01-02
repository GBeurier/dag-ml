//! Two models that the mean prediction and the score of each prediction rank in opposite orders.
//! The errors of `steady` have one size. Those of `swinging` cancel out in the mean of a row.
use super::*;
use crate::metrics::RegressionMetricKind;

/// A held-out row: its name, its measured value, and the predictions of `steady` and `swinging`.
type HeldRow = (&'static str, f64, f64, f64);
type HeldFolds = &'static [&'static [HeldRow]];

/// Two cross-validations. The RMSE of `swinging` is 3, then 4.
const REPETITIONS: HeldFolds = &[
    &[("s1", 0.0, 2.0, 3.0)],
    &[("s2", 0.0, 2.0, 3.0)],
    &[("s1", 0.0, 2.0, -4.0)],
    &[("s2", 0.0, 2.0, -4.0)],
];

/// Random splits that hold out `s1` three times, and the other rows once.
const SHUFFLES: HeldFolds = &[
    &[("s1", 0.0, 2.0, 4.0), ("s2", 0.0, 2.0, 2.0)],
    &[("s1", 0.0, 2.0, -4.0), ("s3", 0.0, 2.0, 2.0)],
    &[("s1", 0.0, 2.0, 0.0)],
];

/// Four random halves of four rows, which hold out each row twice.
const HALVES: HeldFolds = &[
    &[("s1", 0.0, 2.5, 0.0), ("s2", 0.0, 2.5, 0.0)],
    &[("s3", 0.0, 2.5, 0.0), ("s4", 0.0, 2.5, 0.0)],
    &[("s1", 0.0, 2.5, 4.0), ("s3", 0.0, 2.5, 4.0)],
    &[("s2", 0.0, 2.5, 4.0), ("s4", 0.0, 2.5, 4.0)],
];

/// Three cross-validations of two classes. `swinging` has each class right twice out of three, and
/// `steady` is always wrong on `s4`.
const CLASSES: HeldFolds = &[
    &[("s1", 0.0, 0.0, 1.0), ("s2", 1.0, 1.0, 1.0)],
    &[("s3", 0.0, 0.0, 0.0), ("s4", 1.0, 0.0, 0.0)],
    &[("s1", 0.0, 0.0, 0.0), ("s2", 1.0, 1.0, 0.0)],
    &[("s3", 0.0, 0.0, 0.0), ("s4", 1.0, 0.0, 1.0)],
    &[("s1", 0.0, 0.0, 0.0), ("s2", 1.0, 1.0, 1.0)],
    &[("s3", 0.0, 0.0, 1.0), ("s4", 1.0, 0.0, 1.0)],
];

/// The rows `s1`, `s2` and `s3` are one unit, held out twice. `s4` is another one.
const UNITS: HeldFolds = &[
    &[
        ("s1", 0.0, 2.0, 3.0),
        ("s2", 0.0, 2.0, 4.0),
        ("s3", 0.0, 2.0, 5.0),
    ],
    &[("s4", 0.0, 2.0, 1.0)],
    &[
        ("s1", 0.0, 2.0, -3.0),
        ("s2", 0.0, 2.0, -4.0),
        ("s3", 0.0, 2.0, -5.0),
    ],
];

/// Gives the predictions of its table.
struct Written(VariantScoringController, HeldFolds);

impl RuntimeController for Written {
    fn controller_id(&self) -> &ControllerId {
        self.0.controller_id()
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let mut result = self.0.invoke(task)?;
        let fold = task.fold_id.as_ref().unwrap().as_str();
        let place = fold.strip_prefix("fold:").unwrap();
        let rows = self.1[place.parse::<usize>().unwrap()];
        let swings = task.node_plan.params["n_components"] == json!(1.0);
        let names = rows.iter().map(|row| SampleId::new(row.0).unwrap());
        let names = names.collect::<Vec<_>>();
        let predicted = rows.iter().map(|row| [if swings { row.3 } else { row.2 }]);
        result.regression_targets = vec![crate::metrics::RegressionTargetBlock {
            validity_masks: None,
            level: PredictionLevel::Sample,
            unit_ids: names
                .iter()
                .cloned()
                .map(PredictionUnitId::Sample)
                .collect(),
            values: rows.iter().map(|row| [row.1]).collect(),
            target_names: vec!["y".into()],
        }];
        result.predictions = vec![PredictionBlock {
            prediction_id: Some("pred:model:pls".into()),
            producer_node: task.node_plan.node_id.clone(),
            producer_port: Some("pred".into()),
            partition: PredictionPartition::Validation,
            fold_id: task.fold_id.clone(),
            sample_ids: names,
            values: predicted.collect(),
            target_names: vec!["y".into()],
        }];
        Ok(result)
    }
}

/// The folds of random splits.
fn campaign(folds: HeldFolds) -> CampaignSpec {
    repeated(folds, folds.len())
}

/// The folds of cross-validations of `count` folds each.
fn repeated(folds: HeldFolds, count: usize) -> CampaignSpec {
    let names = folds.iter().copied().flatten().map(|row| row.0);
    let names = names.collect::<BTreeSet<_>>();
    let samples = |rows: Vec<&str>| {
        let rows = rows.into_iter().map(|row| SampleId::new(row).unwrap());
        rows.collect::<Vec<_>>()
    };
    let assignments = folds.iter().enumerate().map(|(place, rows)| {
        let held = rows.iter().map(|row| row.0).collect::<Vec<_>>();
        let train = names.iter().copied().filter(|name| !held.contains(name));
        let fold = FoldAssignment {
            fold_id: FoldId::new(format!("fold:{place}")).unwrap(),
            train_sample_ids: samples(train.collect()),
            validation_sample_ids: samples(held),
            metadata: BTreeMap::new(),
        };
        fold.of_repetition((place / count) as u32)
    });
    let set = FoldSet {
        folds: assignments.collect(),
        sample_ids: samples(names.iter().copied().collect()),
        partition_mode: FoldPartitionMode::Resampled,
        ..two_fold_set()
    };
    let mut campaign = variant_scoring_campaign(vec![("steady", 0.0), ("swinging", 1.0)]);
    campaign.split_invocation.as_mut().unwrap().fold_set = Some(set.into());
    campaign
}

fn plan(campaign: CampaignSpec) -> ExecutionPlan {
    build_execution_plan("plan:cv.score", simple_graph(), campaign, &manifests()).unwrap()
}

fn controllers(folds: HeldFolds) -> RuntimeControllerRegistry {
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    let model = VariantScoringController {
        id: ControllerId::new("controller:model").unwrap(),
        handle: 2,
        emit_targets: true,
    };
    controllers
        .register(Box::new(Written(model, folds)))
        .unwrap();
    controllers
}

fn no_data() -> InMemoryDataProvider {
    InMemoryDataProvider::new(ControllerId::new("controller:data").unwrap())
}

/// The chosen model with its score, and the scores `cv` and `avg` of `steady` and `swinging`.
fn choose(
    plan: &ExecutionPlan,
    folds: HeldFolds,
    provider: &dyn RuntimeDataProvider,
    metric: RegressionMetricKind,
    level: PredictionLevel,
) -> (String, f64, [[f64; 2]; 2]) {
    let controllers = controllers(folds);
    let outcome = select_best_variant_outcome_by_cv_for_target(
        plan,
        &RunId::new("run:cv.score").unwrap(),
        Some(7),
        metric,
        &NodeId::new("model:pls").unwrap(),
        Some("pred"),
        level,
        |variant_plan, ctx| {
            SequentialScheduler
                .execute_campaign_phase_with_data_provider(
                    variant_plan,
                    &controllers,
                    provider,
                    ctx,
                    Phase::FitCv,
                )
                .map(|_| ())
        },
    )
    .unwrap()
    .unwrap();
    let variant = |label: &str| {
        let mut variants = plan.variants.iter();
        variants
            .find(|variant| variant.choices["model_offset"].label == label)
            .unwrap()
    };
    let reports = &outcome.selection.validation_reports;
    let score = |label: &str, fold: &str| {
        let own = reports.iter().filter(|report| {
            report.variant_id.as_ref() == Some(&variant(label).variant_id)
                && report.level == level
                && report.fold_id.as_ref().unwrap().as_str() == fold
        });
        let own = own.collect::<Vec<_>>();
        assert_eq!(own.len(), 1, "{label} {fold}");
        own[0].metrics[metric.name()]
    };
    let scores = ["cv", "avg"].map(|fold| ["steady", "swinging"].map(|label| score(label, fold)));
    let chosen = &outcome.selection.selected_variant_id;
    let mut variants = plan.variants.iter();
    let chosen = variants.find(|one| &one.variant_id == chosen).unwrap();
    let chosen = chosen.choices["model_offset"].label.clone();
    (chosen, outcome.decision.selected_score, scores)
}

fn assert_scores(found: [[f64; 2]; 2], expected: [[f64; 2]; 2]) {
    for (found, expected) in found.iter().flatten().zip(expected.iter().flatten()) {
        assert!((found - expected).abs() < 1e-12, "{found} != {expected}");
    }
}

#[test]
fn repeated_cross_validations_have_the_mean_of_their_scores() {
    let plan = plan(repeated(REPETITIONS, 2));
    let (rmse, sample) = (RegressionMetricKind::Rmse, PredictionLevel::Sample);
    let (chosen, score, scores) = choose(&plan, REPETITIONS, &no_data(), rmse, sample);
    assert_eq!((chosen.as_str(), score), ("steady", 2.0));
    // (3 + 4) / 2. The four predictions together would give 3.54, and their mean has the error 0.5.
    assert_scores(scores, [[2.0, 3.5], [2.0, 0.5]]);
}

#[test]
fn each_prediction_of_random_splits_counts_once() {
    let plan = plan(campaign(SHUFFLES));
    let (rmse, sample) = (RegressionMetricKind::Rmse, PredictionLevel::Sample);
    let (chosen, score, scores) = choose(&plan, SHUFFLES, &no_data(), rmse, sample);
    assert_eq!(chosen, "steady");
    assert!((score - 2.0).abs() < 1e-12);
    // The squares 16, 4, 16, 4 and 0 of five predictions, then 0, 4 and 4 of three rows.
    let (pooled, averaged) = (8.0_f64.sqrt(), (8.0_f64 / 3.0).sqrt());
    assert_scores(scores, [[2.0, pooled], [2.0, averaged]]);
}

/// The draws happen to hold out every row once, then every row once again. They are still draws: the
/// squares of eight predictions are 0 and 16, four times each, and their mean is 8. Two
/// cross-validations with the scores 0 and 4 would have the mean 2, better than `steady`.
#[test]
fn random_splits_that_cover_the_rows_are_no_repetitions() {
    let plan = plan(campaign(HALVES));
    let (rmse, sample) = (RegressionMetricKind::Rmse, PredictionLevel::Sample);
    let (chosen, score, scores) = choose(&plan, HALVES, &no_data(), rmse, sample);
    assert_eq!(chosen, "steady");
    assert!((score - 2.5).abs() < 1e-12);
    assert_scores(scores, [[2.5, 8.0_f64.sqrt()], [2.5, 2.0]]);
}

#[test]
fn the_votes_of_the_folds_do_not_choose_a_classifier() {
    let plan = plan(repeated(CLASSES, 2));
    let (accuracy, sample) = (RegressionMetricKind::Accuracy, PredictionLevel::Sample);
    let (chosen, score, scores) = choose(&plan, CLASSES, &no_data(), accuracy, sample);
    assert_eq!((chosen.as_str(), score), ("steady", 0.75));
    // (0.5 + 0.75 + 0.75) / 3. The votes are right on every row.
    assert_scores(scores, [[0.75, 2.0 / 3.0], [0.75, 1.0]]);
}

#[test]
fn a_unit_counts_once_in_each_fold_that_holds_it_out() {
    let rows = ["s1", "s2", "s3", "s4"];
    let units = rows.map(|row| (row, if row == "s4" { "b" } else { "a" }, 0.0));
    let (plan, provider) = independent_unit_plan(campaign(UNITS), &units);
    let (rmse, group) = (RegressionMetricKind::Rmse, PredictionLevel::Group);
    let (chosen, score, scores) = choose(&plan, UNITS, &provider, rmse, group);
    assert_eq!(chosen, "steady");
    assert!((score - 2.0).abs() < 1e-12);
    // The errors 4, 1 and -4 of the units by fold, then 0 and 1 of the two units.
    let (by_fold, averaged) = (11.0_f64.sqrt(), 0.5_f64.sqrt());
    assert_scores(scores, [[2.0, by_fold], [2.0, averaged]]);
}

#[test]
fn a_search_ranks_its_trials_by_the_score_of_each_prediction() {
    /// The trial 0 is `swinging`, and the trial 1 `steady`.
    struct Trials(Vec<f64>);
    impl HostHpoProposalSource for Trials {
        fn ask(&mut self, trial: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
            let choice = json!([1.0, 0.0][trial as usize]);
            Ok(Some(BTreeMap::from([("n_components".into(), choice)])))
        }
        fn tell(&mut self, _: u32, score: f64) -> Result<()> {
            self.0.push(score);
            Ok(())
        }
    }
    let mut campaign = repeated(REPETITIONS, 2);
    campaign.generation = GenerationSpec::default();
    let request = HostHpoSearchRequest {
        parameter_bindings: BTreeMap::new(),
        structural_catalogue: None,
        intervals: None,
        phase_trial_budgets: Vec::new(),
        progressive_pruning: false,
        fold_score_reduction: None,
        target_node: NodeId::new("model:pls").unwrap(),
        trial_budget: 2,
        metric: "rmse".into(),
        direction: crate::selection::MetricObjective::Minimize,
        optimizer_descriptor: BTreeMap::from([("owner".into(), json!("test-host"))]),
    };
    let mut trials = Trials(Vec::new());
    let found = SequentialScheduler
        .execute_host_hpo_search(
            &plan(campaign),
            &controllers(REPETITIONS),
            &no_data(),
            &request,
            &mut trials,
        )
        .unwrap();
    assert_eq!(trials.0, [3.5, 2.0]);
    assert_eq!(found.selected_trial_index, 1);
}

#[test]
fn the_rows_left_out_of_a_comparison_leave_every_fold() {
    let plan = plan(campaign(SHUFFLES));
    let (mut contexts, controllers) = (Vec::new(), controllers(SHUFFLES));
    for variant in &plan.variants {
        let mut ctx = RunContext::new(RunId::new("run:cv.score").unwrap(), Some(7));
        ctx.variant_id = Some(variant.variant_id.clone());
        SequentialScheduler
            .execute_campaign_phase(
                &plan.for_variant(variant),
                &controllers,
                &mut ctx,
                Phase::FitCv,
            )
            .unwrap();
        ctx.read_repetitions(&plan);
        contexts.push((variant.choices["model_offset"].label.clone(), ctx));
    }
    let left = BTreeSet::from([SampleId::new("s1").unwrap()]);
    for (label, ctx) in contexts {
        let reports = ctx.cv_reports(&left, &BTreeSet::new()).unwrap();
        let [report] = reports.as_slice() else {
            panic!("one report for one output: {reports:?}")
        };
        // The rows `s2` and `s3` have the error 2 in both models.
        assert_eq!(
            (report.row_count, report.metrics["rmse"]),
            (2, 2.0),
            "{label}"
        );
    }
}

#[test]
fn a_repetition_without_a_score_leaves_the_mean_without_one() {
    let report = |rmse: Option<f64>| {
        let mut report = json!({
            "producer_node": "model:pls", "partition": "validation", "fold_id": "avg",
            "level": "sample", "row_count": 2, "target_width": 1, "metrics": {"mse": 1.0}
        });
        match rmse {
            Some(rmse) => report["metrics"]["rmse"] = rmse.into(),
            None => report["undefined_metrics"] = json!({"rmse": "no row is measured"}),
        }
        serde_json::from_value::<RegressionMetricReport>(report).unwrap()
    };
    let (first, second, unscored) = (report(Some(1.0)), report(Some(4.0)), report(None));
    let mean = mean_of_repetitions(&[Some(&first), Some(&second)]).unwrap();
    assert_eq!(mean.fold_id.as_ref().unwrap().as_str(), CV_SCORE);
    assert_eq!((mean.row_count, mean.metrics["rmse"]), (4, 2.5));
    for (repetitions, reason) in [
        (
            [Some(&first), Some(&unscored)],
            "repetition 2: no row is measured",
        ),
        (
            [None, Some(&second)],
            "repetition 1: the model predicts no row",
        ),
    ] {
        let mean = mean_of_repetitions(&repetitions).unwrap();
        assert!(!mean.metrics.contains_key("rmse"));
        assert_eq!(mean.undefined_metrics["rmse"], reason);
    }
}
