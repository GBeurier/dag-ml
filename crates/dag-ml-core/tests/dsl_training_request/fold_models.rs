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
