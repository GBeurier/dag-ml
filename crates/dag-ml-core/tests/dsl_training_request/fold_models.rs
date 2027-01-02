//! `test_aggregation`: a stack that reads the models of the folds for new rows.
use super::run_units::with_workers;
use super::*;

const MERGE: &str = r#"{"merge": "predictions"}"#;

fn stack(merge: &str) -> String {
    assert!(STACK.contains(MERGE));
    STACK.replacen(MERGE, &format!(r#"{{"merge": {merge}}}"#), 1)
}

/// The models of the folds in the bundle: how many folds each node has.
fn kept(run: &Run) -> BTreeMap<String, usize> {
    let bundle = &run.outcome.execution_bundle;
    let mut kept = BTreeMap::new();
    for record in bundle.refit_artifacts.iter() {
        if let Some(fold) = &record.fold_id {
            assert!(record.artifact.id.as_str().ends_with(fold.as_str()));
            *kept.entry(record.node_id.to_string()).or_default() += 1;
        }
    }
    kept
}

#[test]
fn a_stack_keeps_the_fold_models_that_its_rule_reads() {
    let run = |merge: &str, workers| {
        let request = compile(&stack(merge)).unwrap();
        let request = match workers {
            1 => request,
            _ => with_workers(request, workers),
        };
        train(request, &facts())
    };
    let folds = alternating().len();
    for (rule, count) in [("mean", folds), ("weighted_mean", folds), ("best_fold", 1)] {
        let merge = format!(r#"{{"predictions": "all", "test_aggregation": "{rule}"}}"#);
        for workers in [1, 2] {
            let kept = kept(&run(&merge, workers));
            assert_eq!(kept.len(), 2, "{rule}: the models of the branches only");
            assert!(kept.values().all(|own| *own == count), "{rule}: {kept:?}");
        }
    }
    assert!(kept(&run(r#"{"predictions": "all"}"#, 1)).is_empty());
}

#[test]
fn a_rule_is_refused_when_nothing_reads_it() {
    let refused = |merge: &str| compile(&stack(merge)).unwrap_err().to_string();
    let text = refused(r#"{"predictions": "all", "test_aggregation": "median"}"#);
    assert!(
        text.contains("`best_fold`") && text.contains("median"),
        "{text}"
    );
    let text = refused(r#"{"features": "all", "test_aggregation": "mean"}"#);
    assert!(text.contains("test_aggregation"), "{text}");
}

fn keep_all(mut request: TrainingRequest) -> TrainingRequest {
    request.options.artifacts.cv_artifacts = CvArtifactRetention::Retain;
    request
}

pub(super) fn package(run: &TrainingOutcome) -> PortablePredictorPackage {
    let (mode, load) = (
        FittedArtifactMode::AllowHostSidecar,
        ArtifactLoadMode::HostSidecar,
    );
    run.to_portable_predictor_package("package:dsl", mode, load)
        .unwrap()
}

#[test]
fn a_run_keeps_the_fold_models_of_every_step() {
    let folds = alternating().len();
    for recipe in [SWEEP, STACK] {
        for workers in [1, 2] {
            let request = keep_all(compile(recipe).unwrap());
            let request = match workers {
                1 => request,
                _ => with_workers(request, workers),
            };
            let run = train(request, &facts());
            let states = &run.outcome.execution_bundle.refit_artifacts;
            let refitted = states.iter().filter(|state| state.fold_id.is_none());
            let refitted = refitted.map(|state| (state.node_id.to_string(), folds));
            assert_eq!(kept(&run), refitted.collect(), "{recipe}");
            assert!(run.outcome.replayable_phases.contains(&Phase::Predict));
        }
    }
}

#[test]
fn the_model_without_its_folds_is_that_of_an_ordinary_run() {
    let rule = stack(r#"{"predictions": "all", "test_aggregation": "best_fold"}"#);
    for recipe in [SWEEP, STACK, rule.as_str()] {
        let ordinary = package(&train(compile(recipe).unwrap(), &facts()).outcome);
        let run = train(keep_all(compile(recipe).unwrap()), &facts());
        let complete = package(&run.outcome);
        let alone = complete.without_fold_models().unwrap();
        alone.validate().unwrap();
        assert_eq!(alone.execution_bundle, ordinary.execution_bundle);
        assert_eq!(alone.artifact_bindings, ordinary.artifact_bindings);
        // The same order as in a file: first without the samples, then without the folds.
        let of_file = |package: &PortablePredictorPackage| {
            package.without_samples(HostRecord::default()).unwrap()
        };
        let complete = of_file(&complete);
        let folds = complete.effective_plan.fold_set.as_ref().unwrap();
        assert!(folds.sample_ids.is_empty() && !folds.folds.is_empty());
        let (alone, ordinary) = (complete.without_fold_models().unwrap(), of_file(&ordinary));
        assert_eq!(alone.execution_bundle, ordinary.execution_bundle);
        assert_eq!(alone.effective_plan, ordinary.effective_plan);
    }
}

/// The scores of a file are those of the inner folds too, and only the names of the folds tell them
/// apart when a stack chooses its models for new rows.
#[test]
fn a_stack_that_reads_scores_keeps_the_names_of_the_folds() {
    for (options, named) in [
        (r#""select": "best", "metric": "rmse""#, true),
        (r#""aggregate": "weighted_mean", "metric": "rmse""#, true),
        (r#""select": "all""#, false),
    ] {
        let run = |keep: fn(TrainingRequest) -> TrainingRequest| {
            let merge = format!(r#"{{"predictions": [{{"branch": 0, {options}}}]}}"#);
            package(&train(keep(compile(&stack(&merge)).unwrap()), &facts()).outcome)
        };
        let of_file = |package: PortablePredictorPackage| {
            package.without_samples(HostRecord::default()).unwrap()
        };
        let complete = of_file(run(keep_all)).without_fold_models().unwrap();
        for file in [of_file(run(|request| request)), complete] {
            let folds = file.effective_plan.fold_set.as_ref();
            assert_eq!(folds.is_some(), named, "{options}");
            if let Some(folds) = folds {
                assert_eq!(folds.folds.len(), alternating().len());
                let mut folds = folds.folds.iter();
                assert!(folds.all(|fold| fold.train_sample_ids.is_empty()));
            }
        }
    }
}

#[test]
fn the_models_of_the_folds_predict_without_a_refit() {
    for recipe in [SWEEP, STACK] {
        let mut request = keep_all(compile(recipe).unwrap());
        request.options.refit = false;
        request.options.refit_strategy = None;
        let run = train(request, &facts());
        let states = &run.outcome.execution_bundle.refit_artifacts;
        assert!(states.iter().all(|state| state.fold_id.is_some()));
        assert!(kept(&run).values().all(|own| *own == alternating().len()));
        assert!(run.outcome.replayable_phases.contains(&Phase::Predict));
        let package = package(&run.outcome);
        package.without_samples(HostRecord::default()).unwrap();
        let text = package.without_fold_models().unwrap_err().to_string();
        assert!(text.contains("no final model"), "{text}");
    }
}

#[test]
fn each_refitted_pipeline_has_its_fold_models() {
    let request = keep_all(compile(SWEEP).unwrap());
    let (best, others) =
        try_train_ranks(request, &facts(), &[], None, &[RefitCriterion::best(2)]).unwrap();
    assert_eq!(others.len(), 1);
    for outcome in others.iter().map(|one| &one.outcome).chain([&best.outcome]) {
        let states = &outcome.execution_bundle.refit_artifacts;
        let by_fold = states
            .iter()
            .filter(|state| state.fold_id.is_some())
            .count();
        assert_eq!(by_fold, alternating().len() * (states.len() - by_fold));
    }
}
