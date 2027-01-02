use super::*;

#[test]
fn stacking_probability_selector_reduces_inner_and_outer_inputs_by_identity() {
    let mut plan = fixture_plan("plan:branch-proba");
    let first = NodeId::new("model:base").unwrap();
    let second = NodeId::new("model:second").unwrap();
    let meta = NodeId::new("model:meta").unwrap();
    let base_node = plan
        .graph_plan
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id == first)
        .unwrap();
    base_node
        .metadata
        .insert("dsl_branch".to_string(), json!("branch_0"));
    let mut second_node = base_node.clone();
    second_node.id = second.clone();
    let mut meta_node = base_node.clone();
    meta_node.id = meta.clone();
    meta_node.metadata.remove("dsl_branch");
    meta_node
        .metadata
        .insert("merge_mode".to_string(), json!("predictions"));
    meta_node
        .metadata
        .insert("stacking_features".into(), json!("ordered_v1"));
    meta_node.metadata.insert(
        "selectors".to_string(),
        json!([
            {"branch": "branch_0", "select": "all", "aggregate": "proba_mean"}
        ]),
    );
    plan.graph_plan.graph.nodes.extend([second_node, meta_node]);
    let mut meta_plan = plan.node_plans[&first].clone();
    meta_plan.node_id = meta.clone();

    let input = |producer: NodeId, sample_ids: &[&str], values: &[[f64; 2]]| PredictionInputSpec {
        producer_node: producer,
        source_port: "oof".to_string(),
        target_port: "oof".to_string(),
        partition: PredictionPartition::Validation,
        prediction_level: PredictionLevel::Sample,
        fold_id: None,
        fold_ids: vec![FoldId::new("fold:0").unwrap()],
        unit_ids: sample_ids
            .iter()
            .map(|id| PredictionUnitId::Sample(SampleId::new(*id).unwrap()))
            .collect(),
        sample_ids: sample_ids
            .iter()
            .map(|id| SampleId::new(*id).unwrap())
            .collect(),
        values: values.iter().map(|row| row.to_vec()).collect(),
        feature_validity_masks: None,
        source_presence: None,
        prediction_width: 2,
        target_names: vec!["0".to_string(), "1".to_string()],
    };
    let mut inputs = BTreeMap::new();
    for suffix in ["", ":outer"] {
        inputs.insert(
            format!("{first}.oof{suffix}"),
            input(first.clone(), &["s1", "s2"], &[[0.2, 0.8], [0.7, 0.3]]),
        );
        inputs.insert(
            format!("{second}.oof{suffix}"),
            input(second.clone(), &["s2", "s1"], &[[0.5, 0.5], [0.6, 0.4]]),
        );
    }
    let receipts =
        apply_stacking_prediction_aggregations(&plan, &meta_plan, &mut inputs, &[], None, None)
            .unwrap()
            .reductions;
    assert_eq!(receipts.len(), 1);
    let branch = &receipts["model:meta.branch.branch_0.oof"];
    assert_eq!(branch.aggregate, "proba_mean");
    assert_eq!(branch.weights, None);
    assert_eq!(branch.members.len(), 2);
    for (model, member) in [first, second].iter().zip(&branch.members) {
        assert_eq!(&member.producer_node, model);
        assert_eq!(member.source_port, "oof");
        assert_eq!(member.target_names, ["0", "1"]);
    }
    assert_eq!(inputs.len(), 2);
    for suffix in ["", ":outer"] {
        let spec = &inputs[&format!("model:meta.branch.branch_0.oof{suffix}")];
        assert_eq!(
            spec.sample_ids,
            vec![SampleId::new("s1").unwrap(), SampleId::new("s2").unwrap()]
        );
        for (actual, expected) in spec.values.iter().zip([[0.4, 0.6], [0.6, 0.4]]) {
            for (actual, expected) in actual.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn stacking_best_selector_uses_validation_score_before_meta_fit() {
    let mut plan = fixture_plan("plan:stacking.best");
    let first = NodeId::new("model:base").unwrap();
    let second = NodeId::new("model:second").unwrap();
    let meta = NodeId::new("model:meta").unwrap();
    let base_node = plan
        .graph_plan
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id == first)
        .unwrap();
    base_node
        .metadata
        .insert("dsl_branch".to_string(), json!("branch_0"));
    let mut second_node = base_node.clone();
    second_node.id = second.clone();
    let mut meta_node = base_node.clone();
    meta_node.id = meta.clone();
    meta_node.metadata.remove("dsl_branch");
    meta_node
        .metadata
        .insert("merge_mode".to_string(), json!("predictions"));
    meta_node.metadata.insert(
        "selectors".to_string(),
        json!([{"branch": "branch_0", "select": "best", "metric": "rmse"}]),
    );
    plan.graph_plan.graph.nodes.extend([second_node, meta_node]);
    let mut meta_plan = plan.node_plans[&first].clone();
    meta_plan.node_id = meta;
    let input = |producer: NodeId, value: f64| PredictionInputSpec {
        producer_node: producer,
        source_port: "oof".to_string(),
        target_port: "oof".to_string(),
        partition: PredictionPartition::Validation,
        prediction_level: PredictionLevel::Sample,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        fold_ids: vec![FoldId::new("fold:0").unwrap()],
        unit_ids: vec![PredictionUnitId::Sample(SampleId::new("s1").unwrap())],
        sample_ids: vec![SampleId::new("s1").unwrap()],
        values: vec![vec![value]].into(),
        feature_validity_masks: None,
        source_presence: None,
        prediction_width: 1,
        target_names: vec!["y".to_string()],
    };
    let mut inputs = BTreeMap::from([
        (format!("{first}.oof"), input(first.clone(), 1.0)),
        (format!("{second}.oof"), input(second.clone(), 2.0)),
    ]);
    let report = |producer_node, rmse| crate::metrics::RegressionMetricReport {
        metric_profile: None,
        undefined_metrics: BTreeMap::new(),
        target_domain: None,
        grouping_key: None,
        prediction_id: None,
        producer_node,
        producer_port: None,
        variant_id: None,
        variant_label: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        level: PredictionLevel::Sample,
        row_count: 1,
        target_width: 1,
        target_names: vec!["y".to_string()],
        metrics: BTreeMap::from([("rmse".to_string(), rmse)]),
    };
    apply_stacking_prediction_aggregations(
        &plan,
        &meta_plan,
        &mut inputs,
        &[report(first, 4.0), report(second.clone(), 2.0)],
        None,
        None,
    )
    .unwrap();
    assert_eq!(inputs.len(), 1);
    assert_eq!(inputs.values().next().unwrap().producer_node, second);
}

/// Class probabilities have no validation score: the models then count equally, as in version 0.12.1.
/// Beside scored models, a model without a score would silently leave the mean, so it is refused.
#[test]
fn stacking_weights_need_the_score_of_every_model() {
    let models = ["model:a", "model:b"].map(|id| NodeId::new(id).unwrap());
    let fold = FoldId::new("fold:0").unwrap();
    let blocks = models
        .iter()
        .map(|model| PredictionBlock {
            prediction_id: None,
            producer_node: model.clone(),
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(fold.clone()),
            sample_ids: vec![SampleId::new("s1").unwrap()],
            values: vec![vec![0.5]].into(),
            target_names: vec!["y".to_string()],
        })
        .collect::<Vec<_>>();
    let report = |model: &NodeId, rmse| crate::metrics::RegressionMetricReport {
        metric_profile: None,
        undefined_metrics: BTreeMap::new(),
        target_domain: None,
        grouping_key: None,
        prediction_id: None,
        producer_node: model.clone(),
        producer_port: None,
        variant_id: None,
        variant_label: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(fold.clone()),
        level: PredictionLevel::Sample,
        row_count: 1,
        target_width: 1,
        target_names: vec!["y".to_string()],
        metrics: BTreeMap::from([("rmse".to_string(), rmse)]),
    };
    let weights = |reports: &[crate::metrics::RegressionMetricReport]| {
        stacking_model_weights(&blocks, reports, "rmse", None, None)
    };
    // The class probabilities of a model have no report: the models count equally.
    let mut probabilities = blocks.clone();
    for block in &mut probabilities {
        block.producer_port = Some("proba".to_string());
    }
    let labels = [report(&models[0], 1.0), report(&models[1], 4.0)];
    let equal = stacking_model_weights(&probabilities, &labels, "rmse", None, None);
    assert_eq!(equal.unwrap(), None);
    let error = weights(&[]).unwrap_err().to_string();
    assert!(
        error.contains("no validation `rmse` for model `model:a`"),
        "{error}"
    );
    let scored = weights(&[report(&models[0], 1.0), report(&models[1], 4.0)])
        .unwrap()
        .unwrap();
    assert!((scored[0] / scored[1] - 4.0).abs() < 1e-6);
    let error = weights(&[report(&models[0], 1.0)]).unwrap_err().to_string();
    assert!(
        error.contains("no validation `rmse` for model `model:b`"),
        "{error}"
    );
    // Without a positive R², no model is worth more than another.
    for scores in [[0.0, 0.0], [-0.2, -3.0]] {
        let mut reports = [report(&models[0], 1.0), report(&models[1], 1.0)];
        for (report, score) in reports.iter_mut().zip(scores) {
            report.row_count = 2;
            report.metrics = BTreeMap::from([("r2".to_string(), score)]);
        }
        let equal = stacking_model_weights(&blocks, &reports, "r2", None, None);
        assert_eq!(equal.unwrap(), None);
    }
}

#[test]
fn stacking_fold_candidate_top_k_uses_only_inner_validation_scores() {
    let mut plan = fixture_plan("plan:stacking.fold-candidates");
    let first = NodeId::new("model:base").unwrap();
    let second = NodeId::new("model:second").unwrap();
    let meta = NodeId::new("model:meta").unwrap();
    let base_node = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| node.id == first)
        .unwrap()
        .clone();
    let mut second_node = base_node.clone();
    second_node.id = second.clone();
    let mut meta_node = base_node;
    meta_node.id = meta.clone();
    meta_node
        .metadata
        .insert("merge_mode".to_string(), json!("predictions"));
    meta_node.metadata.insert(
        "selectors".to_string(),
        json!([{
            "select": {"top_k": 1}, "metric": "rmse"
        }]),
    );
    plan.graph_plan.graph.nodes.extend([second_node, meta_node]);
    let mut meta_plan = plan.node_plans[&first].clone();
    meta_plan.node_id = meta;
    let input = |producer_node: NodeId| PredictionInputSpec {
        producer_node,
        source_port: "oof".to_string(),
        target_port: "oof".to_string(),
        partition: PredictionPartition::Validation,
        prediction_level: PredictionLevel::Sample,
        fold_id: None,
        fold_ids: vec![FoldId::new("fold:inner").unwrap()],
        unit_ids: vec![PredictionUnitId::Sample(SampleId::new("s1").unwrap())],
        sample_ids: vec![SampleId::new("s1").unwrap()],
        values: vec![vec![1.0]].into(),
        feature_validity_masks: None,
        source_presence: None,
        prediction_width: 1,
        target_names: vec!["y".to_string()],
    };
    let report = |producer_node, fold, rmse| crate::metrics::RegressionMetricReport {
        metric_profile: None,
        undefined_metrics: BTreeMap::new(),
        target_domain: None,
        grouping_key: None,
        prediction_id: None,
        producer_node,
        producer_port: None,
        variant_id: None,
        variant_label: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new(fold).unwrap()),
        level: PredictionLevel::Sample,
        row_count: 1,
        target_width: 1,
        target_names: vec!["y".to_string()],
        metrics: BTreeMap::from([("rmse".to_string(), rmse)]),
    };
    let reports = [
        report(second.clone(), "fold:outer", 0.001),
        report(first.clone(), "fold:inner", 0.2),
        report(second.clone(), "fold:inner", 0.4),
    ];
    let allowed = BTreeSet::from([FoldId::new("fold:inner").unwrap()]);
    let mut inputs = BTreeMap::from([
        (format!("{first}.oof"), input(first.clone())),
        (format!("{second}.oof"), input(second.clone())),
    ]);
    apply_stacking_prediction_aggregations(
        &plan,
        &meta_plan,
        &mut inputs,
        &reports,
        Some(&allowed),
        None,
    )
    .unwrap();
    assert_eq!(inputs.len(), 1);
    assert_eq!(inputs.values().next().unwrap().producer_node, first);
}

#[test]
fn the_models_of_each_class_are_ranked_by_the_mean_of_their_folds() {
    let report = |producer_node: &str, fold_id: &str, rmse: f64| {
        json!({
            "producer_node": producer_node,
            "partition": "validation",
            "fold_id": fold_id,
            "level": "sample",
            "row_count": 1,
            "target_width": 1,
            "metrics": {"rmse": rmse},
        })
    };
    let mut request: StackingProducerSelectionRequest = serde_json::from_value(json!({
        "producer_nodes": ["model:ridge1", "model:ridge2", "model:pls"],
        "select": {"per_class": {"top_k": 1}},
        "metric": "rmse",
        "fold_ids": ["fold:0", "fold:1"],
        "producer_classes": {
            "model:ridge1": "Ridge",
            "model:ridge2": "Ridge",
            "model:pls": "PLSRegression",
        },
        "reports": [
            // The best fold of all is one of `ridge1`, which is the worst on the other fold.
            report("model:ridge1", "fold:0", 0.1),
            report("model:ridge1", "fold:1", 0.9),
            report("model:ridge2", "fold:0", 0.2),
            report("model:ridge2", "fold:1", 0.3),
            report("model:pls", "fold:0", 0.5),
            report("model:pls", "fold:1", 0.4),
            report("model:ridge1", "fold:outer", 0.001),
        ],
    }))
    .unwrap();
    assert_eq!(
        request.selected_producer_nodes().unwrap(),
        vec![
            NodeId::new("model:ridge2").unwrap(),
            NodeId::new("model:pls").unwrap(),
        ]
    );
    let chosen = |select| {
        let request = StackingProducerSelectionRequest {
            select,
            ..request.clone()
        };
        let nodes = request.selected_producer_nodes().unwrap();
        nodes.iter().map(ToString::to_string).collect::<Vec<_>>()
    };
    // Two models, not the two best folds.
    let two = json!({"top_k": 2});
    assert_eq!(chosen(two), ["model:ridge2", "model:pls"]);
    let worst = json!({"top_k": 1, "ascending": false});
    assert_eq!(chosen(worst), ["model:ridge1"]);
    request.select["per_class"]["ascending"] = json!(false);
    assert_eq!(
        request.selected_producer_nodes().unwrap(),
        vec![
            NodeId::new("model:ridge1").unwrap(),
            NodeId::new("model:pls").unwrap()
        ]
    );
}

/// A mean over other folds, or over a fold twice, compares nothing: no ranking and no weight.
#[test]
fn a_model_has_one_score_in_each_fold() {
    let nodes = ["model:a", "model:b"].map(|id| NodeId::new(id).unwrap());
    let outcomes = |scores: &[(&str, &str, f64)], folds: &[&str]| {
        let reports = scores.iter().map(|(producer, fold, rmse)| {
            json!({"producer_node": producer, "partition": "validation", "fold_id": fold,
                "level": "sample", "row_count": 1, "target_width": 1, "metrics": {"rmse": rmse}})
        });
        let request: StackingProducerSelectionRequest = serde_json::from_value(json!({
            "producer_nodes": nodes, "select": {"top_k": 1}, "metric": "rmse", "fold_ids": folds,
            "producer_classes": {"model:a": "Ridge", "model:b": "Ridge"},
            "reports": reports.collect::<Vec<_>>(),
        }))
        .unwrap();
        let of_class = StackingProducerSelectionRequest {
            select: json!({"per_class": {"top_k": 1}}),
            ..request.clone()
        };
        let scope = request.fold_ids.iter().cloned().collect::<BTreeSet<_>>();
        let weights = stacking_weights_for_reports(
            nodes.iter().map(|node| (node, None)),
            request.reports.iter().map(StackingWeightReport::from),
            "rmse",
            (!scope.is_empty()).then_some(&scope),
            None,
        );
        let best = weights.map(|weights| {
            let weights = weights.unwrap();
            vec![nodes[usize::from(weights[1] > weights[0])].clone()]
        });
        let selected = [request, of_class].map(|request| request.selected_producer_nodes());
        selected.into_iter().chain([best]).collect::<Vec<_>>()
    };
    let (a, b) = ("model:a", "model:b");
    let whole = [
        (a, "f0", 1.0),
        (a, "f1", 4.0),
        (b, "f0", 2.0),
        (b, "f1", 2.0),
    ];
    let twice = [&whole[..], &[(a, "f0", 0.0)]].concat();
    let missing = [&whole[..1], &whole[2..]].concat();
    for folds in [&["f0", "f1"][..], &[]] {
        for chosen in outcomes(&whole, folds) {
            assert_eq!(chosen.unwrap(), [nodes[1].clone()]);
        }
        for (scores, detail) in [(&twice, "two validation"), (&missing, "in every fold")] {
            for refused in outcomes(scores, folds) {
                let refused = refused.unwrap_err().to_string();
                assert!(refused.contains(detail) && refused.contains(a), "{refused}");
            }
        }
    }
}

#[test]
fn stacking_selection_ignores_test_scores_and_rejects_duplicate_producers() {
    let mut request: StackingProducerSelectionRequest = serde_json::from_value(json!({
        "producer_nodes": ["model:a", "model:b"], "select": "best", "metric": "rmse",
        "reports": [{"producer_node": "model:b", "partition": "test", "fold_id": "fold:0",
            "level": "sample", "row_count": 1, "target_width": 1, "metrics": {"rmse": 0.01}}]
    }))
    .unwrap();
    assert_eq!(
        request.selected_producer_nodes().unwrap(),
        vec![NodeId::new("model:a").unwrap()]
    );
    request.producer_nodes.push(NodeId::new("model:a").unwrap());
    assert!(request
        .selected_producer_nodes()
        .unwrap_err()
        .to_string()
        .contains("distinct producer"));
}

#[test]
fn stacking_selection_accepts_only_explicit_producers_in_scope() {
    let mut request: StackingProducerSelectionRequest = serde_json::from_value(json!({
        "producer_nodes": ["model:a", "model:b", "model:c"],
        "select": {"models": ["model:c", "model:a"]}, "metric": "rmse",
        "reports": []
    }))
    .unwrap();
    assert_eq!(
        request.selected_producer_nodes().unwrap(),
        vec![
            NodeId::new("model:c").unwrap(),
            NodeId::new("model:a").unwrap()
        ]
    );
    request.select = json!({"models": ["model:other"]});
    assert!(request.selected_producer_nodes().is_err());
    request.select = json!({"models": ["model:a", "model:a"]});
    assert!(request.selected_producer_nodes().is_err());
}

#[test]
fn stacking_best_fold_uses_validation_score_only_and_stable_ties() {
    let mut request: StackingFoldSelectionRequest = serde_json::from_value(json!({
        "producer_node": "model:base", "fold_ids": ["fold:0", "fold:1", "fold:2"],
        "metric": "rmse",
        "reports": [
            {"producer_node": "model:base", "partition": "test", "fold_id": "fold:0",
             "level": "sample", "row_count": 1, "target_width": 1,
             "metrics": {"rmse": 0.001}},
            {"producer_node": "model:base", "partition": "validation", "fold_id": "fold:0",
             "level": "sample", "row_count": 1, "target_width": 1,
             "metrics": {"rmse": 4.0}},
            {"producer_node": "model:base", "partition": "validation", "fold_id": "fold:1",
             "level": "sample", "row_count": 1, "target_width": 1,
             "metrics": {"rmse": 2.0}},
            {"producer_node": "model:base", "partition": "validation", "fold_id": "fold:2",
             "level": "sample", "row_count": 1, "target_width": 1,
             "metrics": {"rmse": 2.0}}
        ]
    }))
    .unwrap();
    assert_eq!(request.selected_fold_id().unwrap().as_str(), "fold:1");
    let weights = request.normalized_weights().unwrap();
    assert!(weights[1] > weights[0]);
    assert_eq!(weights[1], weights[2]);
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    request.metric = "r2".to_string();
    for report in &mut request.reports {
        report.row_count = 2;
    }
    assert_eq!(request.selected_fold_id().unwrap().as_str(), "fold:0");
    // Scores below zero: the best fold has nearly all the weight, as in the mean of the folds.
    for (report, r2) in request.reports[1..].iter_mut().zip([-3.0, -1.0, -3.0]) {
        report.metrics.insert("r2".into(), r2);
    }
    let weights = request.normalized_weights().unwrap();
    for (weight, expected) in weights.iter().zip([5e-9, 1.0, 5e-9]) {
        assert!((weight - expected).abs() < 2e-8, "{weights:?}");
    }
    request.fold_ids.push(FoldId::new("fold:0").unwrap());
    assert!(request
        .selected_fold_id()
        .unwrap_err()
        .to_string()
        .contains("distinct fold ids"));
}

#[test]
fn stacking_never_ranks_or_weights_by_the_r2_of_a_one_row_fold() {
    // A report of an earlier version stores 0.0 or 1.0 for one row. A new one stores no value,
    // nor does it for the three rows of a fold with a constant truth.
    for (rows, stored) in [(1, true), (1, false), (2, true), (3, false)] {
        let reports = [("model:a", "fold:0", 0.25), ("model:a", "fold:1", 0.5)]
            .into_iter()
            .chain([("model:b", "fold:0", 0.75), ("model:b", "fold:1", 1.0)])
            .map(|(producer, fold, r2)| {
                let error = 1.0 - r2;
                let mut metrics = json!({"mae": error, "mse": error, "rmse": error});
                if stored {
                    metrics["r2"] = json!(r2);
                }
                json!({"producer_node": producer, "partition": "validation", "fold_id": fold,
                       "level": "sample", "row_count": rows, "target_width": 1,
                       "metrics": metrics})
            })
            .collect::<Vec<_>>();
        let defined = |metric: &str| metric == "rmse" || rows == 2;
        let check = |result: Result<String>, metric: &str, expected: &str| match result {
            Ok(value) => {
                assert!(defined(metric), "{metric} of {rows} rows");
                assert_eq!(value, expected);
            }
            Err(error) => {
                assert!(!defined(metric), "{error}");
                let reason = match rows {
                    1 => "`fold:0`, which has 1 row",
                    _ => "`fold:0`, which has 3 rows but a single true value of a target",
                };
                assert!(error.to_string().contains(reason), "{error}");
            }
        };
        for metric in ["rmse", "r2"] {
            for select in [
                json!("best"),
                json!({"top_k": 1}),
                json!({"top_k": 1, "ascending": metric == "rmse"}),
                json!("all"),
                json!({"models": ["model:b"]}),
            ] {
                let request: StackingProducerSelectionRequest = serde_json::from_value(json!({
                    "producer_nodes": ["model:a", "model:b"], "select": select,
                    "metric": metric, "fold_ids": ["fold:0", "fold:1"], "reports": reports
                }))
                .unwrap();
                let selected = request
                    .selected_producer_nodes()
                    .map(|nodes| nodes.last().unwrap().to_string());
                if select == "all" || select.get("models").is_some() {
                    // Nothing is compared, so an undefined score changes nothing.
                    assert_eq!(selected.unwrap(), "model:b");
                } else {
                    check(selected, metric, "model:b");
                }
            }
            let folds: StackingFoldSelectionRequest = serde_json::from_value(json!({
                "producer_node": "model:a", "fold_ids": ["fold:0", "fold:1"],
                "metric": metric, "reports": reports
            }))
            .unwrap();
            check(
                folds.selected_fold_id().map(|fold| fold.to_string()),
                metric,
                "fold:1",
            );
            let best = |weights: Vec<f64>| (weights[1] > weights[0]).to_string();
            check(folds.normalized_weights().map(best), metric, "true");
            let blocks = ["model:a", "model:b"].map(|producer| PredictionBlock {
                prediction_id: None,
                producer_node: NodeId::new(producer).unwrap(),
                producer_port: None,
                partition: PredictionPartition::Validation,
                fold_id: Some(FoldId::new("fold:0").unwrap()),
                sample_ids: vec![SampleId::new("s1").unwrap()],
                values: vec![vec![0.5]].into(),
                target_names: vec!["y".to_string()],
            });
            check(
                stacking_model_weights(&blocks, &folds.reports, metric, None, None)
                    .map(|weights| best(weights.unwrap())),
                metric,
                "true",
            );
        }
    }
}

#[test]
fn stacking_selection_uses_the_direction_of_every_known_metric() {
    let request = |metric: &str, scores: [Option<f64>; 2]| -> StackingProducerSelectionRequest {
        let reports = ["model:a", "model:b"]
            .into_iter()
            .zip(scores)
            .map(|(producer, score)| {
                let mut metrics = json!({"balanced_accuracy": 0.5});
                if let Some(score) = score {
                    metrics[metric] = json!(score);
                }
                json!({"producer_node": producer, "partition": "validation",
                       "fold_id": "fold:0", "level": "sample", "row_count": 1,
                       "target_width": 1, "metrics": metrics})
            })
            .collect::<Vec<_>>();
        serde_json::from_value(json!({
            "producer_nodes": ["model:a", "model:b"], "select": "best", "metric": metric,
            "fold_ids": ["fold:0"], "reports": reports
        }))
        .unwrap()
    };
    for (metric, winner) in [
        ("roc_auc", "model:b"),
        ("accuracy", "model:b"),
        ("matthews_corrcoef", "model:b"),
        ("log_loss", "model:a"),
        ("mape", "model:a"),
    ] {
        let selected = request(metric, [Some(0.2), Some(0.9)]).selected_producer_nodes();
        assert_eq!(
            selected.unwrap(),
            [NodeId::new(winner).unwrap()],
            "{metric}"
        );
        for scores in [[None, Some(0.9)], [Some(0.2), None]] {
            for select in [
                json!("best"),
                json!({"top_k": 1}),
                json!({"top_k": 1, "ascending": metric == "rmse"}),
            ] {
                let mut request = request(metric, scores);
                request.select = select;
                assert!(request.selected_producer_nodes().is_err(), "{metric}");
            }
        }
    }
    // Zero is a score: the best error there is, and a poor R2.
    for (metric, scores, winner) in [
        ("rmse", [0.0, 0.8], "model:a"),
        ("rmse", [0.8, 0.0], "model:b"),
        ("r2", [0.0, 0.8], "model:b"),
        ("r2", [0.8, 0.0], "model:a"),
    ] {
        for select in [
            json!("best"),
            json!({"top_k": 1}),
            json!({"per_class": {"top_k": 1}}),
        ] {
            let mut request = request(metric, scores.map(Some));
            for report in &mut request.reports {
                report.row_count = 2;
            }
            let class = |node: &NodeId| (node.clone(), "Ridge".to_string());
            request.producer_classes = request.producer_nodes.iter().map(class).collect();
            request.select = select.clone();
            let selected = request.selected_producer_nodes().unwrap();
            let expected = [NodeId::new(winner).unwrap()];
            assert_eq!(selected, expected, "{metric} {scores:?} {select}");
        }
    }
    // An unknown metric has no direction, and a signed bias ranks nothing.
    for metric in ["custom", "bias"] {
        let error = request(metric, [Some(0.2), Some(0.9)])
            .selected_producer_nodes()
            .unwrap_err();
        assert!(error.to_string().contains("cannot rank"), "{error}");
    }
}
