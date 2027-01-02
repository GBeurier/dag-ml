//! Each independent unit counts once in the fits, in the scores and in the selection.
//!
//! The expected numbers come from scikit-learn: `Ridge(alpha).fit(x, y, sample_weight=1/n)`
//! after a division by the weighted root mean square, then the mean prediction of each unit.
use super::*;

const UNITS: [&str; 8] = ["a", "a", "a", "b", "c", "c", "d", "d"];
const TARGETS: [f64; 8] = [2.0, 2.0, 2.0, 7.0, 4.0, 4.0, 6.0, 6.0];
/// The RMSE of the units, in the order of [`SWEEP`].
const SCORES: [f64; 6] = [
    4.020028152459653,
    2.2173115667274708,
    2.315470529966907,
    2.124479648319701,
    2.0977655566242692,
    2.295190162130244,
];
const WINNER_OOF: [f64; 8] = [
    5.019011406844107,
    4.7908745247148286,
    5.171102661596958,
    4.904942965779467,
    4.04,
    5.24,
    4.52,
    3.5599999999999996,
];
const WINNER_REFIT: [f64; 8] = [
    4.748485504110775,
    4.756274340112506,
    4.743292946776288,
    4.75237992211164,
    4.745889225443531,
    4.758870618779749,
    4.7510817827780185,
    4.740696668109044,
];

/// The weights that DAG-ML gives to this fit, by row.
pub(super) fn received(task: &NodeTask) -> BTreeMap<SampleId, f64> {
    let influence = &task.fit_influence;
    let ids = influence.fit_sample_ids.iter().cloned();
    ids.zip(influence.row_weights.iter().copied()).collect()
}

/// The targets that the request signed.
pub(super) fn targets_of(graph: &GraphSpec) -> BTreeMap<SampleId, f64> {
    let Some(units) = graph.metadata.get("experimental_unit") else {
        return BTreeMap::new();
    };
    let ids: Vec<SampleId> = serde_json::from_value(units["sample_ids"].clone()).unwrap();
    let values: Vec<Vec<f64>> = serde_json::from_value(units["target_values"].clone()).unwrap();
    ids.into_iter().zip(values.concat()).collect()
}

/// Two folds that keep each unit whole.
fn unit_facts(units: [&str; 8]) -> TrainingDataFacts {
    let mut facts = facts();
    set_relations(&mut facts, |index, record| {
        let unit = json!(units[index]);
        record.metadata.insert(INDEPENDENT_UNIT_KEY.into(), unit);
    });
    let halves = [(0..4).collect::<Vec<_>>(), (4..8).collect()];
    facts.declared_folds = (0..2)
        .map(|held| SplitFoldIndices {
            train: halves[1 - held].clone(),
            validation: halves[held].clone(),
            repetition: 0,
        })
        .collect();
    facts
}

/// The toy controllers, which take weights except those of `kind`.
fn weighted(without: Option<NodeKind>) -> Vec<ControllerManifest> {
    let mut manifests = manifests();
    for manifest in &mut manifests {
        if Some(manifest.operator_kind.clone()) != without {
            let weights = ControllerCapability::SupportsSampleWeights;
            manifest.capabilities.insert(weights);
        }
    }
    manifests
}

fn compile_units(
    dsl: &str,
    manifests: &[ControllerManifest],
    facts: &TrainingDataFacts,
    y: &[f64],
) -> Result<TrainingRequest> {
    let mut request = compile_training_request(&recipe(dsl, r#""seed":null"#), manifests, facts)?;
    let rows = y.iter().enumerate();
    let targets = rows.map(|(i, y)| (sample(i), vec![Some(*y)])).collect();
    request.count_units_once(&facts.relations, &targets)?;
    Ok(request)
}

#[test]
fn units_weigh_once_in_the_fits_and_choose_the_model() {
    let facts = unit_facts(UNITS);
    let request = compile_units(SWEEP, &weighted(None), &facts, &TARGETS).unwrap();
    let run = train(request, &facts);
    let scores = run.scores();
    for (variant, expected) in run.variants().iter().zip(SCORES) {
        assert_close(scores[variant.as_str()], expected);
    }
    // By row, with or without weights, and by unit without weights, the winner is number 3.
    assert_eq!(run.selected_ordinal(), 4);
    let expected = |values: [f64; 8]| {
        let rows = values.into_iter().enumerate();
        rows.map(|(index, value)| (sample(index), value)).collect()
    };
    assert_same_oof(&run.oof(4), &expected(WINNER_OOF));
    let refit = run.outcome.outputs[0].predictions.iter();
    let refit = refit.flat_map(|block| block.sample_ids.iter().zip(&block.values));
    let refit = refit.map(|(id, row)| (id.clone(), row[0])).collect();
    assert_same_oof(&refit, &expected(WINNER_REFIT));
    // The scores by unit stand beside those of the rows, for each fold also.
    let reports = &run.outcome.score_set.reports;
    let mut levels = BTreeMap::<_, BTreeSet<_>>::new();
    for report in reports {
        let fold = report.fold_id.as_ref().map(ToString::to_string);
        levels.entry(fold).or_default().insert(report.level);
    }
    let both = BTreeSet::from([PredictionLevel::Sample, PredictionLevel::Group]);
    // Two folds and their two averages.
    assert_eq!(levels.len(), 4, "{:?}", levels.keys());
    assert!(levels.values().all(|found| found == &both), "{levels:?}");
}

/// The units are 0, 10, 0 and 10, whose deviation is 5. Their rows, three for a zero and one for a
/// ten, have the deviation 4.330.
#[test]
fn the_scale_of_an_error_counts_each_unit_once() {
    let y = [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0];
    let facts = unit_facts(["a", "a", "a", "b", "c", "c", "c", "d"]);
    let mut request = compile_units(SWEEP, &weighted(None), &facts, &y).unwrap();
    let usual = train(request.clone(), &facts);
    request.options.selection.metric.name = "rmse_scaled".into();
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    let run = train(request, &facts);
    let record = run.outcome.selection.as_ref().unwrap();
    assert_eq!(record.scales, Some(vec![5.0]));
    let errors = usual.scores();
    for one in &record.ranked {
        assert_close(one.value, errors[one.variant_id.as_str()] / 5.0);
    }
}

#[test]
fn single_rows_give_the_scores_of_the_rows() {
    let names = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let alone = unit_facts(names);
    let request = compile_units(SWEEP, &weighted(None), &alone, &TARGETS).unwrap();
    let run = train(request, &alone);
    let reports = run.outcome.score_set.reports.iter();
    let of = |level| {
        let own = reports.clone().filter(move |report| report.level == level);
        own.map(|report| report.metrics["rmse"]).collect::<Vec<_>>()
    };
    let (rows, units) = (of(PredictionLevel::Sample), of(PredictionLevel::Group));
    assert!(!rows.is_empty() && rows.len() == units.len());
    let (rows, units) = (rows.iter().sum::<f64>(), units.iter().sum::<f64>());
    assert_close(rows, units);
}

#[test]
fn a_step_without_weights_a_unit_with_two_targets_and_a_cut_unit_are_refused() {
    let facts = unit_facts(UNITS);
    for (kind, controller) in [
        (NodeKind::Model, "controller:toy.model"),
        (NodeKind::Transform, "controller:toy.transform"),
    ] {
        let request = compile_units(SWEEP, &weighted(Some(kind)), &facts, &TARGETS).unwrap();
        let error = try_train(request, &facts).err().unwrap().to_string();
        let refused = format!("`{controller}` takes no sample weights");
        assert!(error.contains(&refused), "{error}");
    }

    let mut y = TARGETS;
    y[7] = 6.5;
    let request = compile_units(SWEEP, &weighted(None), &facts, &y).unwrap();
    let error = try_train(request, &facts).err().unwrap().to_string();
    assert!(
        error.contains("unit `d` has conflicting observed targets"),
        "{error}"
    );

    let mut cut = unit_facts(UNITS);
    cut.declared_folds[0].train.push(0);
    cut.declared_folds[0].validation.retain(|row| *row != 0);
    assert!(compile_units(SWEEP, &weighted(None), &cut, &TARGETS).is_err());

    let error = compile_units(SWEEP, &weighted(None), &facts, &TARGETS[1..]).unwrap_err();
    assert!(error.to_string().contains("every target"), "{error}");
}

#[test]
fn the_weights_are_those_of_the_rows_that_enter_the_fit() {
    assert_eq!(
        equal_unit_weights(&["a", "b", "a", "a"]),
        [1.0 / 3.0, 1.0, 1.0 / 3.0, 1.0 / 3.0]
    );
    assert!(equal_unit_weights::<&str>(&[]).is_empty());
}
