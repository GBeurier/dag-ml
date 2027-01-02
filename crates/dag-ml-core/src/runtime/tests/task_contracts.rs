use super::*;

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn published_data_output_provenance_schema_declares_current_version() {
    let schema: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../docs/contracts/data_output_provenance.schema.json"
    ))
    .unwrap();
    assert_eq!(
        schema["properties"]["schema_version"]["const"].as_u64(),
        Some(u64::from(DATA_OUTPUT_PROVENANCE_SCHEMA_VERSION))
    );
    assert_eq!(schema["$id"], DATA_OUTPUT_PROVENANCE_SCHEMA_ID);
    let required = schema["required"].as_array().unwrap();
    assert!(required
        .iter()
        .any(|field| field.as_str() == Some("schema_version")));
    assert!(required
        .iter()
        .any(|field| field.as_str() == Some("producer_node")));
    let properties = schema["properties"].as_object().unwrap();
    assert!(properties.contains_key("representation_plan"));
    assert!(properties.contains_key("representation_replay_manifest"));
    assert!(properties.contains_key("representation_compatibility"));
    assert!(properties.contains_key("relation_delta_fingerprint"));
    let defs = schema["$defs"].as_object().unwrap();
    assert!(defs.contains_key("combination_plan"));
    assert!(defs.contains_key("representation_plan"));
    assert!(defs.contains_key("representation_replay_manifest"));
    assert!(defs.contains_key("representation_compatibility_report"));
    assert!(defs.contains_key("representation_sample_observation_mapping"));
    assert!(defs.contains_key("representation_combo_selection_record"));
}

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn published_node_task_and_result_schemas_declare_current_contracts() {
    let task_schema: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../docs/contracts/node_task.schema.json"
    ))
    .unwrap();
    let result_schema: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../docs/contracts/node_result.schema.json"
    ))
    .unwrap();

    assert_eq!(task_schema["$id"], NODE_TASK_SCHEMA_ID);
    assert_eq!(result_schema["$id"], NODE_RESULT_SCHEMA_ID);
    assert!(task_schema["required"]
        .as_array()
        .unwrap()
        .iter()
        .any(|field| field.as_str() == Some("node_plan")));
    assert!(result_schema["required"]
        .as_array()
        .unwrap()
        .iter()
        .any(|field| field.as_str() == Some("lineage")));
    assert_eq!(
        task_schema["$defs"]["artifact_ref"]["additionalProperties"].as_bool(),
        Some(false)
    );
    assert_eq!(result_schema["additionalProperties"].as_bool(), Some(false));
    for definition in [
        "fit_influence_diagnostic",
        "handle_ref",
        "prediction_block",
        "observation_prediction_block",
        "regression_target_block",
        "aggregated_prediction_block",
        "explanation_block",
        "prediction_unit_id",
        "shape_delta",
        "artifact_ref",
        "lineage_record",
    ] {
        assert_eq!(
            result_schema["$defs"][definition]["additionalProperties"].as_bool(),
            Some(false),
            "node-result schema definition `{definition}` must be closed"
        );
    }
}

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn published_node_task_result_fixtures_validate_current_contract() {
    let task: NodeTask = serde_json::from_str(include_str!(
        "../../../../../examples/fixtures/runtime/node_task_transform_scale.json"
    ))
    .unwrap();
    let result: NodeResult = serde_json::from_str(include_str!(
        "../../../../../examples/fixtures/runtime/node_result_transform_scale.json"
    ))
    .unwrap();

    result.validate_for_task(&task).unwrap();
    assert_eq!(
        task.node_plan.node_id,
        NodeId::new("transform:scale").unwrap()
    );
    assert_eq!(result.outputs.len(), 1);
}

#[cfg(dag_ml_workspace_contract_fixtures)]
#[cfg(dag_ml_workspace_contract_fixtures)]
#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn node_result_deserialization_rejects_unknown_contract_fields_and_keeps_opaque_maps() {
    let mut document: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../examples/fixtures/runtime/node_result_transform_scale.json"
    ))
    .unwrap();
    let object = document.as_object_mut().unwrap();
    object.insert(
        "predictions".to_string(),
        json!([{
            "prediction_id": "prediction:strict",
            "producer_node": "model:strict",
            "partition": "validation",
            "fold_id": "fold:0",
            "sample_ids": ["sample:1"],
            "values": [[1.0]],
            "target_names": ["y"]
        }]),
    );
    object.insert(
        "observation_predictions".to_string(),
        json!([{
            "prediction_id": "prediction:observation.strict",
            "producer_node": "model:strict",
            "partition": "validation",
            "fold_id": "fold:0",
            "observation_ids": ["observation:1"],
            "values": [[1.0]],
            "weights": [1.0],
            "target_names": ["y"]
        }]),
    );
    object.insert(
        "aggregated_predictions".to_string(),
        json!([{
            "prediction_id": "prediction:aggregate.strict",
            "producer_node": "model:strict",
            "partition": "validation",
            "fold_id": "fold:0",
            "level": "sample",
            "unit_ids": [{"level": "sample", "id": "sample:1"}],
            "values": [[1.0]],
            "target_names": ["y"]
        }]),
    );
    object.insert(
        "explanations".to_string(),
        json!([{
            "producer_node": "model:strict",
            "method": "strict_test",
            "payload": {"unexpected_contract_field": "opaque payload remains open"}
        }]),
    );
    object.insert(
        "shape_deltas".to_string(),
        json!([{
            "node_id": "model:strict",
            "kind": "feature",
            "before_fingerprint": "before",
            "after_fingerprint": "after",
            "metadata": {"unexpected_contract_field": "opaque metadata remains open"}
        }]),
    );
    object.insert(
        "artifacts".to_string(),
        json!([{
            "id": "artifact:strict",
            "kind": "model",
            "controller_id": "controller:strict",
            "backend": "raw",
            "uri": null,
            "content_fingerprint": null,
            "size_bytes": 8,
            "plugin": null,
            "plugin_version": null
        }]),
    );
    object.insert(
        "fit_influence_diagnostics".to_string(),
        json!([{
            "requested_policy": "uniform_rows",
            "effective_policy": "uniform_rows",
            "mechanism": "uniform_rows",
            "fallback_used": false,
            "row_weight_count": 0,
            "warnings": []
        }]),
    );
    object.insert(
        "regression_targets".to_string(),
        json!([{
            "level": "sample",
            "unit_ids": [{"level": "sample", "id": "sample:1"}],
            "values": [[1.0]],
            "target_names": ["y"]
        }]),
    );
    document["lineage"]["metrics"]["unexpected_contract_field"] = json!(1.0);

    serde_json::from_value::<NodeResult>(document.clone())
        .expect("closed node-result types still accept opaque payload/metadata/metrics maps");

    for (label, pointer) in [
        ("node result", ""),
        ("output handle", "/outputs/x_out"),
        ("prediction block", "/predictions/0"),
        ("observation prediction block", "/observation_predictions/0"),
        ("aggregated prediction block", "/aggregated_predictions/0"),
        (
            "aggregated prediction unit id",
            "/aggregated_predictions/0/unit_ids/0",
        ),
        ("explanation block", "/explanations/0"),
        ("shape delta", "/shape_deltas/0"),
        ("fit influence diagnostic", "/fit_influence_diagnostics/0"),
        ("regression target block", "/regression_targets/0"),
        (
            "regression target unit id",
            "/regression_targets/0/unit_ids/0",
        ),
        ("lineage record", "/lineage"),
    ] {
        let mut tampered = document.clone();
        tampered
            .pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("unexpected_contract_field".to_string(), json!(true));
        let error = serde_json::from_value::<NodeResult>(tampered)
            .expect_err("unknown node-result contract field must be rejected");
        assert!(
            error.to_string().contains("unexpected_contract_field"),
            "{label} returned an unexpected error: {error}"
        );
    }
}

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn node_result_deserialization_rejects_unknown_contract_fields_but_keeps_opaque_maps() {
    let mut document: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../examples/fixtures/runtime/node_result_transform_scale.json"
    ))
    .unwrap();
    let object = document.as_object_mut().unwrap();
    object.insert(
        "predictions".to_string(),
        json!([{
            "prediction_id": "prediction:strict",
            "producer_node": "model:strict",
            "partition": "validation",
            "fold_id": "fold:0",
            "sample_ids": ["sample:1"],
            "values": [[1.0]],
            "target_names": ["y"]
        }]),
    );
    object.insert(
        "observation_predictions".to_string(),
        json!([{
            "prediction_id": "prediction:observation.strict",
            "producer_node": "model:strict",
            "partition": "validation",
            "fold_id": "fold:0",
            "observation_ids": ["observation:1"],
            "values": [[1.0]],
            "weights": [1.0],
            "target_names": ["y"]
        }]),
    );
    object.insert(
        "aggregated_predictions".to_string(),
        json!([{
            "prediction_id": "prediction:aggregate.strict",
            "producer_node": "model:strict",
            "partition": "validation",
            "fold_id": "fold:0",
            "level": "sample",
            "unit_ids": [{"level": "sample", "id": "sample:1"}],
            "values": [[1.0]],
            "target_names": ["y"]
        }]),
    );
    object.insert(
        "explanations".to_string(),
        json!([{
            "producer_node": "model:strict",
            "method": "strict_test",
            "payload": {"unexpected_contract_field": "opaque payload remains open"}
        }]),
    );
    object.insert(
        "shape_deltas".to_string(),
        json!([{
            "node_id": "model:strict",
            "kind": "feature",
            "before_fingerprint": "before",
            "after_fingerprint": "after",
            "metadata": {"unexpected_contract_field": "opaque metadata remains open"}
        }]),
    );
    object.insert(
        "artifacts".to_string(),
        json!([{
            "id": "artifact:strict",
            "kind": "model",
            "controller_id": "controller:strict",
            "backend": "raw",
            "uri": null,
            "content_fingerprint": null,
            "size_bytes": 8,
            "plugin": null,
            "plugin_version": null
        }]),
    );
    object.insert(
        "fit_influence_diagnostics".to_string(),
        json!([{
            "requested_policy": "uniform_rows",
            "effective_policy": "uniform_rows",
            "mechanism": "uniform_rows",
            "fallback_used": false,
            "row_weight_count": 0,
            "warnings": []
        }]),
    );
    object.insert(
        "regression_targets".to_string(),
        json!([{
            "level": "sample",
            "unit_ids": [{"level": "sample", "id": "sample:1"}],
            "values": [[1.0]],
            "target_names": ["y"]
        }]),
    );
    document["lineage"]["metrics"]["unexpected_contract_field"] = json!(1.0);

    serde_json::from_value::<NodeResult>(document.clone())
        .expect("closed node-result types still accept opaque payload/metadata/metrics maps");

    for (label, pointer) in [
        ("node result", ""),
        ("output handle", "/outputs/x_out"),
        ("prediction block", "/predictions/0"),
        ("observation prediction block", "/observation_predictions/0"),
        ("aggregated prediction block", "/aggregated_predictions/0"),
        (
            "aggregated prediction unit id",
            "/aggregated_predictions/0/unit_ids/0",
        ),
        ("explanation block", "/explanations/0"),
        ("shape delta", "/shape_deltas/0"),
        ("fit influence diagnostic", "/fit_influence_diagnostics/0"),
        ("regression target block", "/regression_targets/0"),
        (
            "regression target unit id",
            "/regression_targets/0/unit_ids/0",
        ),
        ("lineage record", "/lineage"),
    ] {
        let mut tampered = document.clone();
        tampered
            .pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("unexpected_contract_field".to_string(), json!(true));
        let error = serde_json::from_value::<NodeResult>(tampered)
            .expect_err("unknown node-result contract field must be rejected");
        assert!(
            error.to_string().contains("unexpected_contract_field"),
            "{label} returned an unexpected error: {error}"
        );
    }

    let mut legacy_artifact = document;
    legacy_artifact["artifacts"][0]["host_metadata"] = json!({"legacy": true});
    serde_json::from_value::<NodeResult>(legacy_artifact)
        .expect("artifact extensions remain readable for legacy workspaces");
}

fn fit_influence_view(sample_ids: Vec<&str>) -> BTreeMap<String, DataProviderViewSpec> {
    BTreeMap::from([(
        "data:x:train".to_string(),
        DataProviderViewSpec {
            sample_ids: Some(
                sample_ids
                    .into_iter()
                    .map(|sample_id| SampleId::new(sample_id).unwrap())
                    .collect(),
            ),
            partition: DataRequestPartition::FoldTrain,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            source_ids: None,
            columns: None,
            include_augmented: false,
            include_excluded: false,
            branch_view: None,
            extra: BTreeMap::new(),
        },
    )])
}

pub(super) fn fit_influence_validation_task(fit_influence: FitInfluenceTask) -> NodeTask {
    let plan = build_execution_plan(
        "plan:fit.influence.validation",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:fit.influence.validation".to_string(),
            root_seed: Some(7),
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: None,
            generation: Default::default(),
            shape_plans: BTreeMap::new(),
            data_bindings: BTreeMap::new(),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &manifests(),
    )
    .unwrap();
    let node_plan = plan
        .node_plans
        .get(&NodeId::new("model:pls").unwrap())
        .unwrap()
        .clone();
    NodeTask {
        inner_fold_set: None,
        residual_targets: None,
        run_id: RunId::new("run:fit.influence.validation").unwrap(),
        node_plan,
        phase: Phase::FitCv,
        resources: None,
        variant_id: None,
        variant: None,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        branch_path: Vec::new(),
        input_handles: BTreeMap::new(),
        data_views: BTreeMap::new(),
        data_view_receipts: BTreeMap::new(),
        prediction_inputs: BTreeMap::new(),
        prediction_feature_matrix: None,
        stacking_features: Default::default(),
        prediction_feature_off_fold_matrix: None,
        artifact_inputs: BTreeMap::new(),
        required_loss_attestations: Vec::new(),
        fit_influence,
        terminal_data_outputs: Vec::new(),
        terminal_procedures: Vec::new(),
        warm_start_fold: None,
        keep_fold_model: false,
        seed: Some(7),
    }
}

fn classification_probability_result(
    phase: Phase,
    partition: PredictionPartition,
) -> (NodeTask, NodeResult) {
    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    task.phase = phase;
    if phase != Phase::FitCv {
        task.fold_id = None;
    }
    let controller = MockController {
        id: task.node_plan.controller_id.clone(),
        handle: 2,
        emit_prediction: true,
    };
    let mut result = controller.invoke(&task).unwrap();
    let point = &mut result.predictions[0];
    point.partition = partition.clone();
    point.producer_port = Some("oof".to_string());
    let first = SampleId::new("sample:first").unwrap();
    let second = SampleId::new("sample:second").unwrap();
    point.sample_ids = vec![first.clone(), second.clone()];
    point.values = vec![vec![1.0], vec![0.0]].into();
    result
        .classification_probabilities
        .push(ClassificationProbabilityBlock {
            producer_node: result.node_id.clone(),
            producer_port: Some("oof".to_string()),
            partition,
            fold_id: task.fold_id.clone(),
            sample_ids: vec![second, first],
            class_labels: vec![0.0, 1.0],
            values: vec![vec![0.4, 0.6], vec![0.8, 0.2]].into(),
            point_is_class_label: true,
        });
    (task, result)
}

#[test]
fn node_result_pairs_class_probabilities_by_scope_and_sample_identity() {
    let (task, result) =
        classification_probability_result(Phase::FitCv, PredictionPartition::Validation);
    // Both genuine hard labels disagree with their aligned probability argmax.
    result.validate_for_task(&task).unwrap();

    let mut wrong_partition = result.clone();
    wrong_partition.classification_probabilities[0].partition = PredictionPartition::Train;
    let mut wrong_port = result.clone();
    wrong_port.classification_probabilities[0].producer_port = Some("pred".to_string());
    for wrong in [wrong_partition, wrong_port] {
        assert!(wrong
            .validate_for_task(&task)
            .unwrap_err()
            .to_string()
            .contains("matching single-target prediction scope"));
    }

    let mut wrong_label = result.clone();
    wrong_label.predictions[0].values[0][0] = 2.0;
    let mut legacy_projection = wrong_label.clone();
    legacy_projection.classification_probabilities[0].point_is_class_label = false;
    legacy_projection.validate_for_task(&task).unwrap();
    let mut repeated_sample = result.clone();
    let point = &mut repeated_sample.predictions[0];
    point.sample_ids.push(point.sample_ids[0].clone());
    point.values.push(vec![1.0]);
    for wrong in [wrong_label, repeated_sample] {
        assert!(wrong
            .validate_for_task(&task)
            .unwrap_err()
            .to_string()
            .contains("one hard class decision per unique sample"));
    }
}

#[test]
fn probability_rows_may_miss_one_by_single_precision_rounding() {
    let check = |row: [f64; 2]| {
        let (_, mut result) =
            classification_probability_result(Phase::FitCv, PredictionPartition::Validation);
        let mut block = result.classification_probabilities.remove(0);
        block.values[0].copy_from_slice(&row);
        block.validate()
    };
    // Gaussian naive Bayes on float32 spectra: off by about 2e-6.
    let single = [0.3_f32, 0.700_002_f32].map(f64::from);
    assert!((single.iter().sum::<f64>() - 1.0).abs() > 1e-6);
    check(single).unwrap();
    // The mean of such rows over folds is no longer an exact f32 value.
    check([0.3, 0.700_002]).unwrap();
    assert!(check([0.3_f32, 0.701_f32].map(f64::from)).is_err());
    assert!(check([0.3, 0.699]).is_err());
    assert!(check([-0.1, 1.1]).is_err());
    assert!(check([f64::NAN, 1.0]).is_err());
}

#[test]
fn node_result_requires_marked_refit_final_probabilities() {
    let (task, mut result) =
        classification_probability_result(Phase::Refit, PredictionPartition::Final);
    result.validate_for_task(&task).unwrap();
    let block = &mut result.classification_probabilities[0];
    let marked = serde_json::to_value(&*block).unwrap();
    assert_eq!(marked["point_is_class_label"], true);
    block.point_is_class_label = false;
    let legacy = serde_json::to_value(&*block).unwrap();
    assert!(legacy.get("point_is_class_label").is_none());
    assert!(
        !serde_json::from_value::<ClassificationProbabilityBlock>(legacy)
            .unwrap()
            .point_is_class_label
    );
    assert!(result.validate_for_task(&task).is_err());

    let (cv, marked_final) =
        classification_probability_result(Phase::FitCv, PredictionPartition::Final);
    assert!(marked_final.validate_for_task(&cv).is_err());
    let (explain, marked_final) =
        classification_probability_result(Phase::Explain, PredictionPartition::Final);
    assert!(marked_final.validate_for_task(&explain).is_err());

    let (task, mut test) =
        classification_probability_result(Phase::Refit, PredictionPartition::Test);
    test.classification_probabilities[0].point_is_class_label = false;
    test.validate_for_task(&task).unwrap();
}

#[test]
fn node_result_admits_only_target_free_marked_final_in_predict() {
    let (task, result) =
        classification_probability_result(Phase::Predict, PredictionPartition::Final);
    result.validate_for_task(&task).unwrap();
    let mut scores = Vec::new();
    let mut targets = Vec::new();
    apply_result_scoring(
        &result,
        &BTreeSet::new(),
        ScoreMetrics::Requested(SCORE_METRICS),
        &mut scores,
        &mut targets,
    )
    .unwrap();
    assert!(scores.is_empty() && targets.is_empty());

    let mut unmarked = result.clone();
    unmarked.classification_probabilities[0].point_is_class_label = false;
    assert!(unmarked.validate_for_task(&task).is_err());
    let (test_task, test) =
        classification_probability_result(Phase::Predict, PredictionPartition::Test);
    assert!(test.validate_for_task(&test_task).is_err());
    let mut misplaced = result.clone();
    misplaced.classification_probabilities[0].sample_ids[0] = SampleId::new("other").unwrap();
    assert!(misplaced.validate_for_task(&task).is_err());
    let mut spoofed = result.clone();
    spoofed.lineage.phase = Phase::Refit;
    assert!(spoofed.validate_for_task(&task).is_err());

    let mut folded_task = task.clone();
    let mut folded = result.clone();
    folded_task.fold_id = Some(FoldId::new("fold:0").unwrap());
    folded.lineage.fold_id = folded_task.fold_id.clone();
    folded.predictions[0].fold_id = folded_task.fold_id.clone();
    folded.classification_probabilities[0].fold_id = folded_task.fold_id.clone();
    assert!(folded.validate_for_task(&folded_task).is_err());

    let mut with_targets = result;
    with_targets.regression_targets.push(
        serde_json::from_value(serde_json::json!({
            "level":"sample","unit_ids":[{"level":"sample","id":"sample:first"},
                                         {"level":"sample","id":"sample:second"}],
            "target_names":["y"],"values":[[1.0],[0.0]]
        }))
        .unwrap(),
    );
    assert!(with_targets
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("target-free"));
}

#[test]
fn node_task_receipt_round_trips_and_refuses_an_unrelated_view() {
    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    let key = "data:x".to_string();
    let sample_id = SampleId::new("sample:receipt").unwrap();
    let handle = HandleRef {
        handle: 82,
        kind: HandleKind::DataView,
        owner_controller: ControllerId::new("controller:data.provider").unwrap(),
    };
    task.input_handles.insert(key.clone(), handle.clone());
    task.data_views.insert(
        key.clone(),
        DataProviderViewSpec {
            sample_ids: Some(vec![sample_id.clone()]),
            partition: DataRequestPartition::FoldTrain,
            fold_id: task.fold_id.clone(),
            source_ids: None,
            columns: None,
            include_augmented: false,
            include_excluded: false,
            branch_view: None,
            extra: BTreeMap::new(),
        },
    );
    task.data_view_receipts.insert(
        key.clone(),
        DataViewReceipt {
            handle,
            view_key: format!("view:v1:{}", "a".repeat(64)),
            sample_ids: vec![sample_id],
            schema_fingerprint: "b".repeat(64),
            content_fingerprint: "c".repeat(64),
        },
    );
    task.validate_data_view_receipts().unwrap();
    let encoded = serde_json::to_value(&task).unwrap();
    assert!(encoded["data_view_receipts"]["data:x"].is_object());
    let decoded: NodeTask = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded, task);
    task.validate_dynamic_view_training_gate().unwrap();
    task.node_plan.kind = NodeKind::Transform;
    task.validate_dynamic_view_training_gate().unwrap();
    let mut non_model_predict = task.clone();
    non_model_predict.phase = Phase::Predict;
    non_model_predict.fold_id = None;
    let predict_view = non_model_predict.data_views.get_mut(&key).unwrap();
    predict_view.partition = DataRequestPartition::Predict;
    predict_view.fold_id = None;
    assert!(non_model_predict
        .validate_dynamic_view_training_gate()
        .unwrap_err()
        .to_string()
        .contains("unsupported transform phase"));
    task.node_plan.kind = NodeKind::FeatureJoin;
    assert!(task
        .validate_dynamic_view_training_gate()
        .unwrap_err()
        .to_string()
        .contains("outside a model or transform task"));
    task.node_plan.kind = NodeKind::Model;
    let mut unsupported_phase = task.clone();
    unsupported_phase.phase = Phase::Explain;
    assert!(unsupported_phase
        .validate_dynamic_view_training_gate()
        .unwrap_err()
        .to_string()
        .contains("unsupported model phase"));

    let mut unsupported_partition = task.clone();
    unsupported_partition
        .data_views
        .get_mut(&key)
        .unwrap()
        .partition = DataRequestPartition::FullTrain;
    assert!(unsupported_partition
        .validate_dynamic_view_training_gate()
        .unwrap_err()
        .to_string()
        .contains("unsupported dynamic model view"));

    let mut missing_ids = task.clone();
    missing_ids.data_views.get_mut(&key).unwrap().sample_ids = None;
    assert!(missing_ids
        .validate_dynamic_view_training_gate()
        .unwrap_err()
        .to_string()
        .contains("no ordered IDs for dynamic data view"));

    let mut reordered_ids = task.clone();
    let second_id = SampleId::new("sample:receipt:second").unwrap();
    reordered_ids
        .data_views
        .get_mut(&key)
        .unwrap()
        .sample_ids
        .as_mut()
        .unwrap()
        .push(second_id.clone());
    reordered_ids
        .data_view_receipts
        .get_mut(&key)
        .unwrap()
        .sample_ids
        .push(second_id);
    reordered_ids.validate_dynamic_view_training_gate().unwrap();
    reordered_ids
        .data_views
        .get_mut(&key)
        .unwrap()
        .sample_ids
        .as_mut()
        .unwrap()
        .reverse();
    assert!(reordered_ids
        .validate_dynamic_view_training_gate()
        .unwrap_err()
        .to_string()
        .contains("ordered IDs different from the receipt"));

    for (missing_key, partition) in [
        ("data:y", DataRequestPartition::FoldTrain),
        ("data:x:validation", DataRequestPartition::FoldValidation),
    ] {
        let mut partial = task.clone();
        let mut sibling_view = partial.data_views.get(&key).unwrap().clone();
        sibling_view.partition = partition;
        let sibling_handle = HandleRef {
            handle: 83,
            kind: HandleKind::DataView,
            owner_controller: ControllerId::new("controller:data.provider").unwrap(),
        };
        partial
            .data_views
            .insert(missing_key.to_string(), sibling_view);
        partial
            .input_handles
            .insert(missing_key.to_string(), sibling_handle.clone());
        assert!(partial
            .validate_dynamic_view_training_gate()
            .unwrap_err()
            .to_string()
            .contains(&format!("no receipt for data view `{missing_key}`")));
        let mut sibling_receipt = partial.data_view_receipts.get(&key).unwrap().clone();
        sibling_receipt.handle = sibling_handle;
        sibling_receipt.view_key = format!("view:v1:{}", "d".repeat(64));
        partial
            .data_view_receipts
            .insert(missing_key.to_string(), sibling_receipt);
        partial.validate_dynamic_view_training_gate().unwrap();
    }

    task.data_view_receipts
        .get_mut(&key)
        .unwrap()
        .content_fingerprint = "not-sha256".to_string();
    assert!(task
        .validate_data_view_receipts()
        .unwrap_err()
        .to_string()
        .contains("invalid ordered IDs or fingerprints"));
    task.data_view_receipts
        .get_mut(&key)
        .unwrap()
        .content_fingerprint = "c".repeat(64);

    task.data_views.get_mut(&key).unwrap().sample_ids =
        Some(vec![SampleId::new("sample:other").unwrap()]);
    assert!(task
        .validate_data_view_receipts()
        .unwrap_err()
        .to_string()
        .contains("unrelated to input"));
}

#[test]
fn generated_sample_ids_require_one_mix_per_origin() {
    let node = NodeId::new("mix").unwrap();
    let ids = ["a", "b"].map(|id| SampleId::new(id).unwrap());
    let mix = AugmentationMix {
        partner: ids[1].clone(),
        primary_weight: 0.5,
    };
    let rows = [mix.clone(), mix.clone(), mix];
    for count in [1, 3] {
        assert!(generated_sample_ids(&node, &ids, Some(&rows[..count])).is_err());
    }
}

#[test]
fn fit_observations_are_bound_to_the_ordered_training_view() {
    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    let ids = ["sample:a", "sample:b", "sample:c"].map(|id| SampleId::new(id).unwrap());
    let outside = SampleId::new("sample:validation").unwrap();
    task.data_views.insert(
        "data:x".into(),
        DataProviderViewSpec {
            sample_ids: Some(ids.to_vec()),
            partition: DataRequestPartition::FoldTrain,
            fold_id: task.fold_id.clone(),
            source_ids: None,
            columns: None,
            include_augmented: false,
            include_excluded: false,
            branch_view: None,
            extra: BTreeMap::new(),
        },
    );
    task.node_plan.kind = NodeKind::Exclude;
    let removal = |removed_sample_ids| FitObservation::SampleFilter { removed_sample_ids };
    let check = super::super::task::validate_fit_observation;
    check(&removal(vec![ids[0].clone(), ids[2].clone()]), &task).unwrap();
    for removed in [
        vec![outside.clone()],
        ids.to_vec(),
        vec![ids[1].clone(), ids[1].clone()],
        vec![ids[2].clone(), ids[0].clone()],
    ] {
        assert!(check(&removal(removed), &task).is_err());
    }

    task.node_plan.kind = NodeKind::Augmentation;
    // One generated row per fit-view origin, each with a fit-view partner,
    // and only from a controller declaring `appends_samples` that runs
    // under the appending policy.
    let mix = |partner: SampleId, primary_weight| FitObservation::SampleAugmentation {
        generated_count: 3,
        mixing: Some(vec![
            AugmentationMix {
                partner,
                primary_weight,
            };
            3
        ]),
        origins: None,
    };
    assert!(check(&mix(ids[0].clone(), 0.5), &task).is_err());
    task.node_plan.shape_plan = Some(
        serde_json::from_value(serde_json::json!({"node_id": task.node_plan.node_id,
            "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"}}))
        .unwrap(),
    );
    assert!(check(&mix(ids[0].clone(), 0.5), &task).is_err());
    task.node_plan
        .controller_capabilities
        .insert(crate::ControllerCapability::AppendsSamples);
    check(&mix(ids[0].clone(), 0.5), &task).unwrap();
    assert!(check(&mix(outside, 0.5), &task).is_err());
    assert!(check(&mix(ids[0].clone(), f64::NAN), &task).is_err());
    for generated_count in [0, 1, 4] {
        assert!(check(
            &FitObservation::SampleAugmentation {
                generated_count,
                mixing: None,
                origins: None,
            },
            &task
        )
        .is_err());
    }
    // Several copies name their originals. A second step does not copy a copy, and
    // without names it makes one copy of each original.
    let copies =
        |generated_count, origins: Option<Vec<SampleId>>| FitObservation::SampleAugmentation {
            generated_count,
            mixing: None,
            origins,
        };
    let [a, _, c] = ids.clone();
    let earlier = generated_sample_id(&task.node_plan.node_id, &a, None, 0).unwrap();
    let mut second = task.clone();
    let view = second.data_views.get_mut("data:x").unwrap();
    view.sample_ids.as_mut().unwrap().push(earlier.clone());
    for task in [&task, &second] {
        check(&copies(3, None), task).unwrap();
        check(&copies(1, Some(vec![c.clone()])), task).unwrap();
        let four = vec![a.clone(), c.clone(), a.clone(), a.clone()];
        check(&copies(4, Some(four.clone())), task).unwrap();
        for refused in [
            copies(3, Some(four)),
            copies(0, Some(Vec::new())),
            copies(1, Some(vec![SampleId::new("sample:validation").unwrap()])),
            copies(1, Some(vec![earlier.clone()])),
            copies(4, None),
        ] {
            assert!(check(&refused, task).is_err());
        }
    }
    task.phase = Phase::Predict;
    assert!(check(&mix(ids[0].clone(), 0.5), &task).is_err());
}

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn absent_fit_observation_preserves_the_lineage_wire_shape() {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../examples/fixtures/runtime/node_result_transform_scale.json"
    ))
    .unwrap();
    let old = &fixture["lineage"];
    let lineage: LineageRecord = serde_json::from_value(old.clone()).unwrap();
    assert_eq!(
        serde_json::to_vec(old).unwrap(),
        serde_json::to_vec(&serde_json::to_value(lineage).unwrap()).unwrap()
    );
}

#[test]
fn node_result_consumption_binds_a_successful_read_to_its_native_receipt() {
    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    let key = "data:x".to_string();
    let sample_ids = ["sample:a", "sample:b", "sample:c"]
        .into_iter()
        .map(|id| SampleId::new(id).unwrap())
        .collect::<Vec<_>>();
    let handle = HandleRef {
        handle: 82,
        kind: HandleKind::DataView,
        owner_controller: ControllerId::new("controller:data.provider").unwrap(),
    };
    let receipt = DataViewReceipt {
        handle: handle.clone(),
        view_key: format!("view:v1:{}", "a".repeat(64)),
        sample_ids: sample_ids.clone(),
        schema_fingerprint: "b".repeat(64),
        content_fingerprint: "c".repeat(64),
    };
    task.input_handles.insert(key.clone(), handle);
    task.data_views.insert(
        key.clone(),
        DataProviderViewSpec {
            sample_ids: Some(sample_ids.clone()),
            partition: DataRequestPartition::FoldTrain,
            fold_id: task.fold_id.clone(),
            source_ids: None,
            columns: None,
            include_augmented: false,
            include_excluded: false,
            branch_view: None,
            extra: BTreeMap::new(),
        },
    );
    task.data_view_receipts.insert(key.clone(), receipt.clone());
    let mut result = NodeResult {
        schema_version: None,
        node_id: task.node_plan.node_id.clone(),
        outputs: BTreeMap::new(),
        predictions: Vec::new(),
        classification_probabilities: Vec::new(),
        observation_predictions: Vec::new(),
        aggregated_predictions: Vec::new(),
        explanations: Vec::new(),
        shape_deltas: Vec::new(),
        artifacts: Vec::new(),
        artifact_handles: BTreeMap::new(),
        consumed_data_views: BTreeMap::from([(
            key.clone(),
            DataViewConsumption {
                receipt: receipt.clone(),
                read_batches: vec![sample_ids.clone()],
                model_calls: vec![ModelInputCall {
                    operation: ModelInputOperation::Fit,
                    sample_ids: sample_ids.clone(),
                    input_fingerprint: "a".repeat(64),
                    target_fingerprint: Some("b".repeat(64)),
                }],
            },
        )]),
        fit_influence_diagnostics: Vec::new(),
        regression_targets: Vec::new(),
        procedure_results: Vec::new(),
        operator_elapsed_ns: None,
        rows_without_prediction: Default::default(),
        lineage: LineageRecord {
            record_id: LineageId::new("lineage:consumed.view").unwrap(),
            run_id: task.run_id.clone(),
            node_id: task.node_plan.node_id.clone(),
            phase: task.phase,
            controller_id: task.node_plan.controller_id.clone(),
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
    };
    result.validate_consumed_data_views_for_task(&task).unwrap();
    result
        .validate_required_model_calls_for_task(&task)
        .unwrap();
    result.validate_for_task(&task).unwrap();

    let mut transform_task = task.clone();
    transform_task.node_plan.kind = NodeKind::Transform;
    transform_task
        .validate_dynamic_view_training_gate()
        .unwrap();
    result
        .validate_required_model_calls_for_task(&transform_task)
        .unwrap();
    let mut no_transform_fit = result.clone();
    no_transform_fit
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .model_calls
        .clear();
    assert!(no_transform_fit
        .validate_required_model_calls_for_task(&transform_task)
        .unwrap_err()
        .to_string()
        .contains("no full ordered read and fit call"));
    transform_task.data_views.get_mut(&key).unwrap().partition =
        DataRequestPartition::FoldValidation;
    assert!(transform_task
        .validate_dynamic_view_training_gate()
        .unwrap_err()
        .to_string()
        .contains("requires a dynamic transform training view"));

    let mut refit_task = task.clone();
    refit_task.phase = Phase::Refit;
    refit_task.fold_id = None;
    let refit_view = refit_task.data_views.get_mut(&key).unwrap();
    refit_view.partition = DataRequestPartition::FullTrain;
    refit_view.fold_id = None;
    let mut refit_result = result.clone();
    refit_result.lineage.phase = Phase::Refit;
    refit_result.lineage.fold_id = None;
    refit_task.validate_dynamic_view_training_gate().unwrap();
    refit_result.validate_for_task(&refit_task).unwrap();

    let validation_key = "data:x:validation".to_string();
    let validation_ids = ["sample:validation:a", "sample:validation:b"]
        .into_iter()
        .map(|id| SampleId::new(id).unwrap())
        .collect::<Vec<_>>();
    let validation_handle = HandleRef {
        handle: 83,
        kind: HandleKind::DataView,
        owner_controller: ControllerId::new("controller:data.provider").unwrap(),
    };
    let validation_receipt = DataViewReceipt {
        handle: validation_handle.clone(),
        view_key: format!("view:v1:{}", "d".repeat(64)),
        sample_ids: validation_ids.clone(),
        schema_fingerprint: "e".repeat(64),
        content_fingerprint: "f".repeat(64),
    };
    let mut cv_prediction_task = task.clone();
    let mut validation_view = cv_prediction_task.data_views.get(&key).unwrap().clone();
    validation_view.partition = DataRequestPartition::FoldValidation;
    validation_view.sample_ids = Some(validation_ids.clone());
    cv_prediction_task
        .input_handles
        .insert(validation_key.clone(), validation_handle);
    cv_prediction_task
        .data_views
        .insert(validation_key.clone(), validation_view);
    cv_prediction_task
        .data_view_receipts
        .insert(validation_key.clone(), validation_receipt.clone());
    let mut cv_prediction_result = result.clone();
    let missing_predict = cv_prediction_result
        .validate_for_task(&cv_prediction_task)
        .unwrap_err();
    assert!(
        missing_predict
            .to_string()
            .contains("no full ordered read and predict call"),
        "{missing_predict}"
    );
    cv_prediction_result.consumed_data_views.insert(
        validation_key.clone(),
        DataViewConsumption {
            receipt: validation_receipt,
            read_batches: vec![validation_ids.clone()],
            model_calls: vec![ModelInputCall {
                operation: ModelInputOperation::Predict,
                sample_ids: validation_ids.clone(),
                input_fingerprint: "a".repeat(64),
                target_fingerprint: None,
            }],
        },
    );
    cv_prediction_result
        .validate_for_task(&cv_prediction_task)
        .unwrap();
    cv_prediction_result
        .consumed_data_views
        .get_mut(&validation_key)
        .unwrap()
        .read_batches = vec![vec![validation_ids[0].clone()]];
    assert!(cv_prediction_result
        .validate_for_task(&cv_prediction_task)
        .unwrap_err()
        .to_string()
        .contains("outside its ordered reads"));
    let validation_consumption = cv_prediction_result
        .consumed_data_views
        .get_mut(&validation_key)
        .unwrap();
    validation_consumption.read_batches = vec![validation_ids.clone()];
    validation_consumption.model_calls[0].sample_ids = vec![validation_ids[0].clone()];
    assert!(cv_prediction_result
        .validate_for_task(&cv_prediction_task)
        .unwrap_err()
        .to_string()
        .contains("no full ordered read and predict call"));
    let validation_consumption = cv_prediction_result
        .consumed_data_views
        .get_mut(&validation_key)
        .unwrap();
    validation_consumption.model_calls[0].sample_ids = validation_ids.clone();
    validation_consumption.model_calls[0].operation = ModelInputOperation::PredictProba;
    assert!(cv_prediction_result
        .validate_for_task(&cv_prediction_task)
        .unwrap_err()
        .to_string()
        .contains("no full ordered read and predict call"));

    let mut predict_task = task.clone();
    predict_task.phase = Phase::Predict;
    predict_task.fold_id = None;
    let predict_view = predict_task.data_views.get_mut(&key).unwrap();
    predict_view.partition = DataRequestPartition::Predict;
    predict_view.fold_id = None;
    let mut predict_result = result.clone();
    predict_result.lineage.phase = Phase::Predict;
    predict_result.lineage.fold_id = None;
    let predict_consumption = predict_result.consumed_data_views.get_mut(&key).unwrap();
    predict_consumption.model_calls[0].operation = ModelInputOperation::Predict;
    predict_consumption.model_calls[0].target_fingerprint = None;
    predict_result.validate_for_task(&predict_task).unwrap();
    predict_task.data_views.get_mut(&key).unwrap().partition = DataRequestPartition::FoldValidation;
    assert!(predict_task
        .validate_dynamic_view_training_gate()
        .unwrap_err()
        .to_string()
        .contains("unsupported dynamic model view"));
    assert!(predict_result
        .validate_for_task(&predict_task)
        .unwrap_err()
        .to_string()
        .contains("unsupported dynamic model view"));
    predict_task.data_views.get_mut(&key).unwrap().partition = DataRequestPartition::Predict;
    predict_result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .model_calls
        .clear();
    assert!(predict_result
        .validate_for_task(&predict_task)
        .unwrap_err()
        .to_string()
        .contains("no full ordered read and predict call"));
    let encoded = serde_json::to_value(&result).unwrap();
    assert_eq!(
        encoded["consumed_data_views"][&key]["read_batches"],
        serde_json::json!([["sample:a", "sample:b", "sample:c"]])
    );
    assert_eq!(
        encoded["consumed_data_views"][&key]["model_calls"][0]["operation"],
        "fit"
    );
    assert_eq!(
        serde_json::from_value::<NodeResult>(encoded).unwrap(),
        result
    );

    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .model_calls
        .clear();
    assert!(result
        .validate_required_model_calls_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("no full ordered read and fit call bound to dynamic training view"));
    result.consumed_data_views.clear();
    assert!(result
        .validate_required_model_calls_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("no full ordered read and fit call bound to dynamic training view"));
    result.consumed_data_views.insert(
        key.clone(),
        DataViewConsumption {
            receipt: receipt.clone(),
            read_batches: vec![sample_ids.clone()],
            model_calls: vec![ModelInputCall {
                operation: ModelInputOperation::Fit,
                sample_ids: sample_ids.clone(),
                input_fingerprint: "a".repeat(64),
                target_fingerprint: Some("b".repeat(64)),
            }],
        },
    );

    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .read_batches = vec![vec![sample_ids[0].clone(), sample_ids[2].clone()]];
    assert!(result
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("outside its ordered reads"));
    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .read_batches = vec![sample_ids.clone()];
    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .model_calls[0]
        .sample_ids = vec![sample_ids[0].clone(), sample_ids[2].clone()];
    assert!(result
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("no full ordered read and fit call"));
    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .model_calls[0]
        .sample_ids = sample_ids.clone();
    result.validate_for_task(&task).unwrap();

    let consumed = result.consumed_data_views.get_mut(&key).unwrap();
    consumed.model_calls[0].sample_ids = vec![sample_ids[1].clone(), sample_ids[0].clone()];
    assert!(result
        .validate_consumed_data_views_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("outside its ordered reads"));
    let consumed = result.consumed_data_views.get_mut(&key).unwrap();
    consumed.model_calls[0].sample_ids = vec![sample_ids[0].clone(), sample_ids[2].clone()];
    consumed.model_calls[0].input_fingerprint = "not-sha256".to_string();
    assert!(result
        .validate_consumed_data_views_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("valid SHA-256"));
    let consumed = result.consumed_data_views.get_mut(&key).unwrap();
    consumed.model_calls[0].input_fingerprint = "a".repeat(64);
    consumed.model_calls[0].target_fingerprint = None;
    assert!(result
        .validate_consumed_data_views_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("outside a training scope"));
    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .model_calls[0]
        .target_fingerprint = Some("b".repeat(64));
    task.data_views.get_mut(&key).unwrap().partition = DataRequestPartition::FullTrain;
    assert!(result
        .validate_consumed_data_views_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("outside a training scope"));
    task.data_views.get_mut(&key).unwrap().partition = DataRequestPartition::FoldTrain;

    let consumed = result.consumed_data_views.get_mut(&key).unwrap();
    consumed
        .read_batches
        .push(vec![sample_ids[0].clone(), sample_ids[0].clone()]);
    assert!(result
        .validate_consumed_data_views_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("invalid ordered read IDs"));
    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .read_batches = vec![vec![SampleId::new("sample:alien").unwrap()]];
    assert!(result
        .validate_consumed_data_views_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("invalid ordered read IDs"));
    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .read_batches = Vec::new();
    assert!(result
        .validate_consumed_data_views_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("without read batches"));
    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .read_batches = vec![Vec::new()];
    assert!(result
        .validate_consumed_data_views_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("invalid ordered read IDs"));
    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .read_batches = vec![vec![sample_ids[0].clone()]];
    result
        .consumed_data_views
        .get_mut(&key)
        .unwrap()
        .receipt
        .content_fingerprint = "d".repeat(64);
    assert!(result
        .validate_consumed_data_views_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("different from its native task"));
    result.consumed_data_views.clear();
    result.consumed_data_views.insert(
        "data:other".to_string(),
        DataViewConsumption {
            receipt,
            read_batches: vec![vec![sample_ids[0].clone()]],
            model_calls: Vec::new(),
        },
    );
    assert!(result
        .validate_consumed_data_views_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("unreceipted data view"));
}

#[test]
fn feature_partition_join_restores_fold_identity_and_rejects_mismatched_inputs() {
    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    let ids = vec![
        SampleId::new("sample:a").unwrap(),
        SampleId::new("sample:b").unwrap(),
    ];
    for (index, value) in ["A", "B"].into_iter().enumerate() {
        let branch_view = crate::data::BranchViewPlan {
            view_id: format!("view:{value}"),
            branch_id: format!("branch:{value}"),
            mode: crate::data::BranchViewMode::ByMetadata,
            selector: crate::data::DataViewSelector {
                metadata: BTreeMap::from([("group".to_string(), serde_json::json!(value))]),
                ..Default::default()
            },
            allow_overlap: false,
            metadata: BTreeMap::new(),
        };
        task.data_views.insert(
            format!("data:branch_{index}_x"),
            DataProviderViewSpec {
                sample_ids: Some(ids.clone()),
                partition: DataRequestPartition::FoldTrain,
                fold_id: task.fold_id.clone(),
                source_ids: None,
                columns: None,
                include_augmented: false,
                include_excluded: false,
                branch_view: Some(branch_view),
                extra: BTreeMap::new(),
            },
        );
    }
    let joined =
        super::super::joined_feature_partition_view(&task, super::super::OutputView::Primary)
            .unwrap()
            .unwrap();
    assert_eq!(joined.sample_ids, Some(ids));
    assert!(joined.branch_view.is_none());

    task.data_views
        .get_mut("data:branch_1_x")
        .unwrap()
        .sample_ids = Some(vec![SampleId::new("sample:b").unwrap()]);
    assert!(
        super::super::joined_feature_partition_view(&task, super::super::OutputView::Primary)
            .unwrap_err()
            .to_string()
            .contains("identity universe")
    );
}

#[test]
fn fit_cv_test_predictions_require_attested_test_view_and_current_fold() {
    let mut task = fit_influence_validation_task(FitInfluenceTask::default());
    let test_id = SampleId::new("test:0").unwrap();
    let mut prediction = PredictionBlock {
        prediction_id: None,
        producer_node: task.node_plan.node_id.clone(),
        producer_port: Some("prediction".to_string()),
        partition: PredictionPartition::Test,
        fold_id: task.fold_id.clone(),
        sample_ids: vec![test_id.clone()],
        values: vec![vec![1.0]].into(),
        target_names: vec!["y".to_string()],
    };
    assert!(validate_prediction_scope(&prediction, &task).is_err());
    task.data_views.insert(
        "data:x:test".to_string(),
        DataProviderViewSpec {
            sample_ids: Some(vec![test_id]),
            partition: DataRequestPartition::Predict,
            fold_id: None,
            source_ids: None,
            columns: None,
            include_augmented: false,
            include_excluded: true,
            branch_view: None,
            extra: BTreeMap::new(),
        },
    );
    validate_prediction_scope(&prediction, &task).unwrap();
    prediction.sample_ids = vec![SampleId::new("test:unattested").unwrap()];
    assert!(validate_prediction_scope(&prediction, &task).is_err());
    prediction.fold_id = Some(FoldId::new("fold:other").unwrap());
    assert!(validate_prediction_scope(&prediction, &task).is_err());
}

#[cfg(dag_ml_workspace_contract_fixtures)]
fn runtime_custom_loss_role(node_id: NodeId) -> TrainingLossRoleReference {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../examples/fixtures/criteria/criteria_contracts.v1.json"
    ))
    .unwrap();
    let mut role: TrainingLossRoleReference =
        serde_json::from_value(fixture["valid"]["training_loss_role"].clone()).unwrap();
    role.node_id = node_id;
    role
}

#[cfg(dag_ml_workspace_contract_fixtures)]
fn runtime_rust_custom_loss_role(node_id: NodeId) -> TrainingLossRoleReference {
    let mut role = runtime_custom_loss_role(node_id);
    role.loss.implementation.provider_id = "provider:rust-local".to_string();
    role.loss.implementation.binding_id = "binding:rust".to_string();
    role.loss.implementation.implementation_fingerprint = "2".repeat(64);
    role.loss.implementation.registry_key = Some("loss:run-123:asymmetric-rust".to_string());
    role.loss
        .implementation
        .capabilities
        .remove(&ImplementationCapability::NeedsGil);
    role.loss.implementation.descriptor_fingerprint =
        role.loss.implementation.compute_fingerprint().unwrap();
    role.validate().unwrap();
    role
}

#[test]
fn fit_influence_strict_requires_weight_support() {
    let error = resolve_fit_influence_task(
        FitInfluencePolicy::StrictWeightSupport,
        &BTreeSet::new(),
        &fit_influence_view(vec!["s1", "s1", "s2"]),
    )
    .unwrap_err()
    .to_string();

    assert!(
        error.contains("fit influence"),
        "unexpected strict support error: {error}"
    );
}

#[test]
fn d9_negative_controller_lacking_fit_influence_capability_is_rejected() {
    let error = resolve_fit_influence_task(
        FitInfluencePolicy::EqualSampleInfluence,
        &BTreeSet::new(),
        &fit_influence_view(vec!["s1", "s1", "s2"]),
    )
    .unwrap_err()
    .to_string();

    assert!(
        error.contains("controller capabilities do not support requested fit influence policy"),
        "unexpected D9 fit-influence capability error: {error}"
    );
}

#[test]
fn fit_influence_auto_falls_back_with_warning() {
    let task = resolve_fit_influence_task(
        FitInfluencePolicy::Auto,
        &BTreeSet::new(),
        &fit_influence_view(vec!["s1", "s1", "s2"]),
    )
    .unwrap();

    assert_eq!(task.effective_policy, FitInfluencePolicy::UniformRows);
    assert_eq!(task.mechanism, FitInfluenceMechanism::UniformRows);
    assert!(task.warnings[0].contains("fell back"));
    task.validate().unwrap();

    let diagnostic = task.diagnostic();
    assert!(diagnostic.fallback_used);
    assert_eq!(diagnostic.row_weight_count, 0);
    assert_eq!(diagnostic.warnings, task.warnings);
}

#[test]
fn d9_fit_influence_diagnostic_must_match_runtime_task_warnings() {
    let fit_influence = resolve_fit_influence_task(
        FitInfluencePolicy::Auto,
        &BTreeSet::new(),
        &fit_influence_view(vec!["s1", "s1", "s2"]),
    )
    .unwrap();
    let task = fit_influence_validation_task(fit_influence.clone());
    let diagnostic = fit_influence.diagnostic();
    diagnostic.validate(&task).unwrap();

    let mut wrong_fallback = diagnostic.clone();
    wrong_fallback.fallback_used = false;
    let error = wrong_fallback.validate(&task).unwrap_err().to_string();
    assert!(
        error.contains("fallback_used"),
        "unexpected fallback mismatch error: {error}"
    );

    let mut wrong_warning = diagnostic;
    wrong_warning.warnings = vec!["different warning".to_string()];
    let error = wrong_warning.validate(&task).unwrap_err().to_string();
    assert!(
        error.contains("warnings do not match"),
        "unexpected warning mismatch error: {error}"
    );
}

#[test]
fn equal_sample_influence_emits_per_row_weights_without_aggregation_weights() {
    let capabilities = BTreeSet::from([ControllerCapability::SupportsSampleWeights]);
    let task = resolve_fit_influence_task(
        FitInfluencePolicy::EqualSampleInfluence,
        &capabilities,
        &fit_influence_view(vec!["s1", "s1", "s2"]),
    )
    .unwrap();

    assert_eq!(task.mechanism, FitInfluenceMechanism::SampleWeights);
    assert_eq!(task.row_weights, vec![0.5, 0.5, 1.0]);

    let aggregation = AggregationPolicy {
        method: AggregationMethod::WeightedMean,
        weights: crate::policy::AggregationWeights::RepetitionCount,
        ..AggregationPolicy::default()
    };
    aggregation.validate().unwrap();
    assert_eq!(
        task.effective_policy,
        FitInfluencePolicy::EqualSampleInfluence
    );
}

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn node_result_validation_rejects_external_conformance_mismatches() {
    let plan = build_execution_plan(
        "plan:result.validation",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:result.validation".to_string(),
            root_seed: Some(11),
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: None,
            generation: Default::default(),
            shape_plans: BTreeMap::new(),
            data_bindings: BTreeMap::new(),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &manifests(),
    )
    .unwrap();
    let node_plan = plan
        .node_plans
        .get(&NodeId::new("model:pls").unwrap())
        .unwrap()
        .clone();
    let task = NodeTask {
        inner_fold_set: None,
        residual_targets: None,
        run_id: RunId::new("run:result.validation").unwrap(),
        node_plan: node_plan.clone(),
        phase: Phase::FitCv,
        resources: None,
        variant_id: None,
        variant: None,
        fold_id: None,
        branch_path: Vec::new(),
        input_handles: BTreeMap::new(),
        data_views: BTreeMap::new(),
        data_view_receipts: BTreeMap::new(),
        prediction_inputs: BTreeMap::new(),
        prediction_feature_matrix: None,
        stacking_features: Default::default(),
        prediction_feature_off_fold_matrix: None,
        artifact_inputs: BTreeMap::new(),
        required_loss_attestations: Vec::new(),
        fit_influence: FitInfluenceTask::default(),
        seed: Some(99),
        terminal_data_outputs: Vec::new(),
        terminal_procedures: Vec::new(),
        warm_start_fold: None,
        keep_fold_model: false,
    };
    let controller = MockController {
        id: node_plan.controller_id.clone(),
        handle: 2,
        emit_prediction: false,
    };
    let result = controller.invoke(&task).unwrap();
    result.validate_for_task(&task).unwrap();

    let mut bad_controller = result.clone();
    bad_controller.lineage.controller_id = ControllerId::new("controller:wrong").unwrap();
    assert!(bad_controller
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("controller"));

    let mut bad_params = result.clone();
    bad_params.lineage.params_fingerprint = "wrong".to_string();
    assert!(bad_params
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("params fingerprint"));

    let mut bad_output_owner = result.clone();
    bad_output_owner
        .outputs
        .get_mut("out")
        .unwrap()
        .owner_controller = ControllerId::new("controller:wrong").unwrap();
    assert!(bad_output_owner
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("output `out`"));

    let mut loss_task = task.clone();
    let loss_role = runtime_custom_loss_role(loss_task.node_plan.node_id.clone());
    loss_task.node_plan.training_losses = vec![loss_role.clone()];
    loss_task.required_loss_attestations =
        NodeTask::required_loss_attestations_for(&loss_task.node_plan, loss_task.phase).unwrap();
    let (bound_role, bound_attestation) = loss_task.training_loss_binding(0).unwrap();
    assert_eq!(bound_role, &loss_role);
    assert_eq!(bound_attestation, &loss_task.required_loss_attestations[0]);
    assert!(loss_task
        .training_loss_binding(1)
        .unwrap_err()
        .to_string()
        .contains("outside the active training loss range"));
    assert_eq!(
        serde_json::to_value(&loss_task).unwrap()["required_loss_attestations"],
        serde_json::to_value(&loss_task.required_loss_attestations).unwrap()
    );
    let missing_attestation = controller.invoke(&loss_task).unwrap();
    assert!(missing_attestation
        .validate_for_task(&loss_task)
        .unwrap_err()
        .to_string()
        .contains("loss attestations"));

    let mut attested = missing_attestation;
    attested.lineage.loss_attestations =
        vec![LossExecutionAttestation::for_role(&loss_role, Phase::FitCv).unwrap()];
    attested.validate_for_task(&loss_task).unwrap();

    let mut first_role = loss_role.clone();
    first_role.output_id = Some("a".to_string());
    let mut second_role = loss_role.clone();
    second_role.output_id = Some("b".to_string());
    let mut multi_output_task = loss_task.clone();
    multi_output_task.node_plan.training_losses = vec![first_role.clone(), second_role.clone()];
    multi_output_task.required_loss_attestations = NodeTask::required_loss_attestations_for(
        &multi_output_task.node_plan,
        multi_output_task.phase,
    )
    .unwrap();
    let (bound_second_role, bound_second_attestation) =
        multi_output_task.training_loss_binding(1).unwrap();
    assert_eq!(bound_second_role, &second_role);
    assert_eq!(
        bound_second_attestation,
        &multi_output_task.required_loss_attestations[1]
    );

    let mut refit_only_role = loss_role.clone();
    refit_only_role.output_id = Some("refit-only".to_string());
    refit_only_role.phases = BTreeSet::from([Phase::Refit]);
    let mut fit_only_role = loss_role.clone();
    fit_only_role.output_id = Some("fit-only".to_string());
    fit_only_role.phases = BTreeSet::from([Phase::FitCv]);
    let mut phase_filtered_task = loss_task.clone();
    phase_filtered_task.node_plan.training_losses = vec![refit_only_role, fit_only_role.clone()];
    phase_filtered_task.required_loss_attestations = NodeTask::required_loss_attestations_for(
        &phase_filtered_task.node_plan,
        phase_filtered_task.phase,
    )
    .unwrap();
    let (bound_fit_role, bound_fit_attestation) =
        phase_filtered_task.training_loss_binding(0).unwrap();
    assert_eq!(bound_fit_role, &fit_only_role);
    assert_eq!(
        bound_fit_attestation,
        &phase_filtered_task.required_loss_attestations[0]
    );

    let mut reversed = controller.invoke(&multi_output_task).unwrap();
    reversed.lineage.loss_attestations = vec![
        LossExecutionAttestation::for_role(&second_role, Phase::FitCv).unwrap(),
        LossExecutionAttestation::for_role(&first_role, Phase::FitCv).unwrap(),
    ];
    assert!(reversed
        .validate_for_task(&multi_output_task)
        .unwrap_err()
        .to_string()
        .contains("does not match"));

    let mut refit_task = loss_task.clone();
    refit_task.phase = Phase::Refit;
    refit_task.required_loss_attestations =
        NodeTask::required_loss_attestations_for(&refit_task.node_plan, refit_task.phase).unwrap();
    let mut refit_result = controller.invoke(&refit_task).unwrap();
    refit_result.lineage.loss_attestations =
        vec![LossExecutionAttestation::for_role(&loss_role, Phase::Refit).unwrap()];
    refit_result.validate_for_task(&refit_task).unwrap();
    refit_result.lineage.loss_attestations = attested.lineage.loss_attestations.clone();
    assert!(refit_result
        .validate_for_task(&refit_task)
        .unwrap_err()
        .to_string()
        .contains("does not match"));

    let mut mismatched = attested;
    mismatched.lineage.loss_attestations[0].semantic_fingerprint = "0".repeat(64);
    mismatched.lineage.loss_attestations[0].attestation_fingerprint =
        mismatched.lineage.loss_attestations[0]
            .compute_fingerprint()
            .unwrap();
    assert!(mismatched
        .validate_for_task(&loss_task)
        .unwrap_err()
        .to_string()
        .contains("does not match"));

    let mut stale_requirements = loss_task.clone();
    stale_requirements.required_loss_attestations.clear();
    assert!(stale_requirements.training_loss_binding(0).is_err());
    assert!(controller
        .invoke(&stale_requirements)
        .unwrap()
        .validate_for_task(&stale_requirements)
        .unwrap_err()
        .to_string()
        .contains("loss execution requirements"));

    let mut tampered_requirements = loss_task.clone();
    tampered_requirements.required_loss_attestations[0].reduction =
        crate::criteria::LossReduction::Sum;
    tampered_requirements.required_loss_attestations[0].attestation_fingerprint =
        tampered_requirements.required_loss_attestations[0]
            .compute_fingerprint()
            .unwrap();
    assert!(tampered_requirements.training_loss_binding(0).is_err());
    assert!(controller
        .invoke(&tampered_requirements)
        .unwrap()
        .validate_for_task(&tampered_requirements)
        .unwrap_err()
        .to_string()
        .contains("loss execution requirements"));

    assert!(
        NodeTask::required_loss_attestations_for(&loss_task.node_plan, Phase::Predict)
            .unwrap()
            .is_empty()
    );
    let mut predict_task = loss_task;
    predict_task.phase = Phase::Predict;
    predict_task.required_loss_attestations.clear();
    assert!(predict_task
        .training_loss_binding(0)
        .unwrap_err()
        .to_string()
        .contains("FIT_CV or REFIT"));
}

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn scheduler_populates_native_loss_execution_requirements() {
    let mut controller_manifests = ControllerRegistry::new();
    controller_manifests
        .register(controller_manifest(
            "controller:transform",
            NodeKind::Transform,
        ))
        .unwrap();
    let mut model_manifest = controller_manifest("controller:model", NodeKind::Model);
    model_manifest
        .supported_phases
        .extend([Phase::FitCv, Phase::Refit]);
    model_manifest.capabilities.extend([
        ControllerCapability::NeedsPythonGil,
        ControllerCapability::SupportsConfigurableLoss,
        ControllerCapability::SupportsCustomLoss,
        ControllerCapability::SupportsDifferentiableLoss,
    ]);
    controller_manifests.register(model_manifest).unwrap();
    let mut plan = build_execution_plan(
        "plan:loss.requirements.scheduler",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:loss.requirements.scheduler".to_string(),
            root_seed: Some(17),
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: None,
            generation: Default::default(),
            shape_plans: BTreeMap::new(),
            data_bindings: BTreeMap::new(),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &controller_manifests,
    )
    .unwrap();
    let model_id = NodeId::new("model:pls").unwrap();
    let role = runtime_custom_loss_role(model_id.clone());
    plan.node_plans.get_mut(&model_id).unwrap().training_losses = vec![role.clone()];
    plan.validate().unwrap();

    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(LossRequirementEchoController {
            inner: MockController {
                id: ControllerId::new("controller:model").unwrap(),
                handle: 2,
                emit_prediction: false,
            },
        }))
        .unwrap();
    let mut context = RunContext::new(
        RunId::new("run:loss.requirements.scheduler").unwrap(),
        Some(17),
    );
    let results = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut context, Phase::FitCv)
        .unwrap();
    let model_result = results
        .iter()
        .find(|result| result.node_id == model_id)
        .unwrap();
    assert_eq!(
        model_result.lineage.loss_attestations,
        vec![LossExecutionAttestation::for_role(&role, Phase::FitCv).unwrap()]
    );
}

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn scheduler_executes_rust_local_loss_before_attesting() {
    let mut controller_manifests = ControllerRegistry::new();
    let mut transform_manifest = controller_manifest("controller:transform", NodeKind::Transform);
    transform_manifest
        .supported_phases
        .extend([Phase::FitCv, Phase::Refit]);
    controller_manifests.register(transform_manifest).unwrap();
    let mut model_manifest = controller_manifest("controller:model", NodeKind::Model);
    model_manifest
        .supported_phases
        .extend([Phase::FitCv, Phase::Refit]);
    model_manifest.capabilities.extend([
        ControllerCapability::SupportsConfigurableLoss,
        ControllerCapability::SupportsCustomLoss,
        ControllerCapability::SupportsDifferentiableLoss,
    ]);
    controller_manifests.register(model_manifest).unwrap();
    let mut plan = build_execution_plan(
        "plan:loss.rust.scheduler",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:loss.rust.scheduler".to_string(),
            root_seed: Some(23),
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: None,
            generation: Default::default(),
            shape_plans: BTreeMap::new(),
            data_bindings: BTreeMap::new(),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &controller_manifests,
    )
    .unwrap();
    let model_id = NodeId::new("model:pls").unwrap();
    let role = runtime_rust_custom_loss_role(model_id.clone());
    plan.node_plans.get_mut(&model_id).unwrap().training_losses = vec![role.clone()];
    plan.validate().unwrap();

    let registry = Arc::new(Mutex::new(LocalImplementationRegistry::<RustLossFn>::new()));
    let loss: RustLossFn = Arc::new(|target, prediction| (prediction - target).abs());
    registry
        .lock()
        .unwrap()
        .register_loss(&role.loss, loss)
        .unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));

    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    controllers
        .register(Box::new(RustLocalLossController {
            inner: MockController {
                id: ControllerId::new("controller:model").unwrap(),
                handle: 2,
                emit_prediction: false,
            },
            registry: Arc::clone(&registry),
            calls: Arc::clone(&calls),
        }))
        .unwrap();

    let mut context = RunContext::new(RunId::new("run:loss.rust.scheduler").unwrap(), Some(23));
    let fit_results = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut context, Phase::FitCv)
        .unwrap();
    let refit_results = SequentialScheduler
        .execute_campaign_phase(&plan, &controllers, &mut context, Phase::Refit)
        .unwrap();

    let expected_fit = LossExecutionAttestation::for_role(&role, Phase::FitCv).unwrap();
    let expected_refit = LossExecutionAttestation::for_role(&role, Phase::Refit).unwrap();
    let model_fit = fit_results
        .iter()
        .find(|result| result.node_id == model_id)
        .unwrap();
    let model_refit = refit_results
        .iter()
        .find(|result| result.node_id == model_id)
        .unwrap();
    assert_eq!(model_fit.lineage.loss_attestations, vec![expected_fit]);
    assert_eq!(model_refit.lineage.loss_attestations, vec![expected_refit]);

    let calls = calls.lock().unwrap().clone();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].0, Phase::FitCv);
    assert_eq!(calls[0].1, None);
    assert!((calls[0].2 - 3.5).abs() < f64::EPSILON);
    assert_eq!(calls[1].0, Phase::Refit);
    assert_eq!(calls[1].1, None);
    assert!((calls[1].2 - 3.5).abs() < f64::EPSILON);

    let nonfinite_registry = Arc::new(Mutex::new(LocalImplementationRegistry::<RustLossFn>::new()));
    let nonfinite_loss: RustLossFn = Arc::new(|_, _| f64::NAN);
    nonfinite_registry
        .lock()
        .unwrap()
        .register_loss(&role.loss, nonfinite_loss)
        .unwrap();
    let nonfinite_calls = Arc::new(Mutex::new(Vec::new()));
    let mut nonfinite_controllers = RuntimeControllerRegistry::new();
    nonfinite_controllers
        .register(Box::new(MockController {
            id: ControllerId::new("controller:transform").unwrap(),
            handle: 1,
            emit_prediction: false,
        }))
        .unwrap();
    nonfinite_controllers
        .register(Box::new(RustLocalLossController {
            inner: MockController {
                id: ControllerId::new("controller:model").unwrap(),
                handle: 2,
                emit_prediction: false,
            },
            registry: Arc::clone(&nonfinite_registry),
            calls: Arc::clone(&nonfinite_calls),
        }))
        .unwrap();
    let mut nonfinite_context =
        RunContext::new(RunId::new("run:loss.rust.nonfinite").unwrap(), Some(23));
    let error = SequentialScheduler
        .execute_campaign_phase(
            &plan,
            &nonfinite_controllers,
            &mut nonfinite_context,
            Phase::FitCv,
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("non-finite scalar"),
        "unexpected non-finite loss error: {error}"
    );
    assert!(nonfinite_calls.lock().unwrap().is_empty());
}

#[test]
fn node_result_validation_checks_shape_fingerprints_and_feature_deltas() {
    let model_id = NodeId::new("model:pls").unwrap();
    let initial_feature_schema = "a".repeat(64);
    let updated_feature_schema = "b".repeat(64);
    let shape_plan = DataModelShapePlan {
        node_id: model_id.clone(),
        input_granularity: Granularity::Sample,
        target_granularity: Granularity::Sample,
        fit_rows: FitBoundary::FoldTrain,
        predict_rows: FitBoundary::FoldValidation,
        feature_namespace: Some("raw.x".to_string()),
        feature_schema_fingerprint: Some(initial_feature_schema.clone()),
        target_space: "raw".to_string(),
        aggregation_policy: AggregationPolicy::default(),
        augmentation_policy: Default::default(),
        selection_policy: Default::default(),
    };
    let plan = build_execution_plan(
        "plan:result.validation.shape",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:result.validation.shape".to_string(),
            root_seed: Some(11),
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: None,
            generation: Default::default(),
            shape_plans: BTreeMap::from([(model_id.clone(), shape_plan.clone())]),
            data_bindings: BTreeMap::new(),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &manifests(),
    )
    .unwrap();
    let node_plan = plan.node_plans.get(&model_id).unwrap().clone();
    let task = NodeTask {
        inner_fold_set: None,
        residual_targets: None,
        run_id: RunId::new("run:result.validation.shape").unwrap(),
        node_plan: node_plan.clone(),
        phase: Phase::FitCv,
        resources: None,
        variant_id: None,
        variant: None,
        fold_id: None,
        branch_path: Vec::new(),
        input_handles: BTreeMap::new(),
        data_views: BTreeMap::new(),
        data_view_receipts: BTreeMap::new(),
        prediction_inputs: BTreeMap::new(),
        prediction_feature_matrix: None,
        stacking_features: Default::default(),
        prediction_feature_off_fold_matrix: None,
        artifact_inputs: BTreeMap::new(),
        required_loss_attestations: Vec::new(),
        fit_influence: FitInfluenceTask::default(),
        seed: Some(99),
        terminal_data_outputs: Vec::new(),
        terminal_procedures: Vec::new(),
        warm_start_fold: None,
        keep_fold_model: false,
    };
    let controller = MockController {
        id: node_plan.controller_id.clone(),
        handle: 2,
        emit_prediction: false,
    };
    let mut result = controller.invoke(&task).unwrap();
    result.lineage.data_model_shape_fingerprint =
        Some(stable_json_fingerprint(&shape_plan).unwrap());
    result.lineage.aggregation_policy_fingerprint =
        Some(stable_json_fingerprint(&shape_plan.aggregation_policy).unwrap());
    result.shape_deltas = vec![ShapeDelta {
        node_id: model_id.clone(),
        kind: ShapeDeltaKind::Feature,
        before_fingerprint: initial_feature_schema.clone(),
        after_fingerprint: updated_feature_schema.clone(),
        metadata: BTreeMap::from([(
            "feature_namespace".to_string(),
            serde_json::Value::String("selected.x".to_string()),
        )]),
    }];
    result.validate_for_task(&task).unwrap();

    let mut wrong_shape_fingerprint = result.clone();
    wrong_shape_fingerprint.lineage.data_model_shape_fingerprint = Some("0".repeat(64));
    assert!(wrong_shape_fingerprint
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("data/model shape fingerprint"));

    let mut wrong_feature_delta = result.clone();
    wrong_feature_delta.shape_deltas[0].before_fingerprint = "c".repeat(64);
    assert!(wrong_feature_delta
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("expected current schema"));

    let mut unchanged_delta = result;
    unchanged_delta.shape_deltas[0].after_fingerprint = initial_feature_schema;
    assert!(unchanged_delta
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("does not change fingerprint"));
}

#[test]
fn node_result_validation_rejects_bad_artifact_handles() {
    let plan = build_execution_plan(
        "plan:result.validation.artifacts",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:result.validation.artifacts".to_string(),
            root_seed: Some(11),
            leakage_policy: Default::default(),
            aggregation_policy: Default::default(),
            split_invocation: None,
            generation: Default::default(),
            shape_plans: BTreeMap::new(),
            data_bindings: BTreeMap::new(),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &manifests(),
    )
    .unwrap();
    let node_plan = plan
        .node_plans
        .get(&NodeId::new("model:pls").unwrap())
        .unwrap()
        .clone();
    let task = NodeTask {
        inner_fold_set: None,
        residual_targets: None,
        run_id: RunId::new("run:result.validation.artifacts").unwrap(),
        node_plan: node_plan.clone(),
        phase: Phase::Refit,
        resources: None,
        variant_id: None,
        variant: None,
        fold_id: None,
        branch_path: Vec::new(),
        input_handles: BTreeMap::new(),
        data_views: BTreeMap::new(),
        data_view_receipts: BTreeMap::new(),
        prediction_inputs: BTreeMap::new(),
        prediction_feature_matrix: None,
        stacking_features: Default::default(),
        prediction_feature_off_fold_matrix: None,
        artifact_inputs: BTreeMap::new(),
        required_loss_attestations: Vec::new(),
        fit_influence: FitInfluenceTask::default(),
        seed: Some(99),
        terminal_data_outputs: Vec::new(),
        terminal_procedures: Vec::new(),
        warm_start_fold: None,
        keep_fold_model: false,
    };
    let controller = MockController {
        id: node_plan.controller_id.clone(),
        handle: 2,
        emit_prediction: false,
    };
    let base = controller.invoke(&task).unwrap();
    let artifact = ArtifactRef {
        id: ArtifactId::new("artifact:model:pls:refit").unwrap(),
        kind: "mock_model".to_string(),
        controller_id: node_plan.controller_id.clone(),
        backend: None,
        uri: None,
        content_fingerprint: None,
        size_bytes: Some(128),
        plugin: None,
        plugin_version: None,
        abi_major: None,
        abi_min_minor: None,
        native_predictor_descriptor: None,
        native_estimator_descriptor: None,
    };
    let handle = HandleRef {
        handle: 77,
        kind: HandleKind::Model,
        owner_controller: node_plan.controller_id.clone(),
    };
    let mut valid = base.clone();
    valid.artifacts = vec![artifact.clone()];
    valid
        .artifact_handles
        .insert(artifact.id.clone(), handle.clone());
    valid.lineage.artifact_refs = vec![artifact.clone()];
    valid.validate_for_task(&task).unwrap();

    let mut missing_handle = valid.clone();
    missing_handle.artifact_handles.clear();
    assert!(missing_handle
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("without artifact handle"));

    let mut wrong_kind = valid.clone();
    wrong_kind
        .artifact_handles
        .get_mut(&artifact.id)
        .unwrap()
        .kind = HandleKind::Data;
    assert!(wrong_kind
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("non-artifact/model handle kind"));

    let mut wrong_owner = valid.clone();
    wrong_owner
        .artifact_handles
        .get_mut(&artifact.id)
        .unwrap()
        .owner_controller = ControllerId::new("controller:wrong").unwrap();
    assert!(wrong_owner
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("owned by"));

    let mut undeclared_handle = base.clone();
    undeclared_handle.artifact_handles.insert(
        ArtifactId::new("artifact:model:pls:extra").unwrap(),
        handle.clone(),
    );
    assert!(undeclared_handle
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("undeclared artifact"));

    let mut missing_lineage_ref = valid;
    missing_lineage_ref.lineage.artifact_refs.clear();
    assert!(missing_lineage_ref
        .validate_for_task(&task)
        .unwrap_err()
        .to_string()
        .contains("lineage artifact ref"));
}

#[test]
fn artifact_ref_validates_portable_metadata() {
    let content_fingerprint = "a".repeat(64);
    let artifact = ArtifactRef {
        id: ArtifactId::new("artifact:model:portable").unwrap(),
        kind: "model".to_string(),
        controller_id: ControllerId::new("controller:sklearn").unwrap(),
        backend: Some(ArtifactBackend::Joblib),
        uri: Some(format!("artifacts/{content_fingerprint}.joblib")),
        content_fingerprint: Some(content_fingerprint.clone()),
        size_bytes: Some(4096),
        plugin: Some("dagml.sklearn".to_string()),
        plugin_version: Some("1.0.0".to_string()),
        abi_major: None,
        abi_min_minor: None,
        native_predictor_descriptor: None,
        native_estimator_descriptor: None,
    };

    artifact.validate().unwrap();
    let encoded = serde_json::to_value(&artifact).unwrap();
    assert_eq!(encoded["backend"].as_str(), Some("joblib"));
    assert_eq!(
        encoded["content_fingerprint"].as_str(),
        Some(content_fingerprint.as_str())
    );

    let legacy: ArtifactRef = serde_json::from_value(serde_json::json!({
        "id": "artifact:model:legacy",
        "kind": "mock_model",
        "controller_id": "controller:mock",
        "size_bytes": 128
    }))
    .unwrap();
    assert_eq!(legacy.backend, None);
    assert_eq!(legacy.content_fingerprint, None);
    legacy.validate().unwrap();

    let legacy_with_extension: ArtifactRef = serde_json::from_value(serde_json::json!({
        "id": "artifact:model:legacy-extension",
        "kind": "mock_model",
        "controller_id": "controller:mock",
        "size_bytes": 128,
        "host_metadata": { "format": "joblib", "version": 1 }
    }))
    .unwrap();
    legacy_with_extension.validate().unwrap();
}

#[test]
fn artifact_ref_rejects_invalid_portable_metadata() {
    let mut artifact = ArtifactRef {
        id: ArtifactId::new("artifact:model:portable").unwrap(),
        kind: "model".to_string(),
        controller_id: ControllerId::new("controller:sklearn").unwrap(),
        backend: Some(ArtifactBackend::Joblib),
        uri: Some("artifacts/model.joblib".to_string()),
        content_fingerprint: Some("b".repeat(64)),
        size_bytes: Some(4096),
        plugin: Some("dagml.sklearn".to_string()),
        plugin_version: Some("1.0.0".to_string()),
        abi_major: None,
        abi_min_minor: None,
        native_predictor_descriptor: None,
        native_estimator_descriptor: None,
    };
    artifact.validate().unwrap();

    let mut bad_fingerprint = artifact.clone();
    bad_fingerprint.content_fingerprint = Some("not-a-digest".to_string());
    assert!(bad_fingerprint
        .validate()
        .unwrap_err()
        .to_string()
        .contains("artifact content fingerprint"));

    let mut missing_backend = artifact.clone();
    missing_backend.backend = None;
    assert!(missing_backend
        .validate()
        .unwrap_err()
        .to_string()
        .contains("uri without backend"));

    let mut missing_fingerprint = artifact.clone();
    missing_fingerprint.content_fingerprint = None;
    assert!(missing_fingerprint
        .validate()
        .unwrap_err()
        .to_string()
        .contains("uri without content_fingerprint"));

    artifact.plugin = None;
    assert!(artifact
        .validate()
        .unwrap_err()
        .to_string()
        .contains("plugin_version without plugin"));
}

#[test]
fn node_result_validation_rejects_predictions_outside_validation_view() {
    let model_id = NodeId::new("model:pls").unwrap();
    let plan = build_execution_plan(
        "plan:result.validation.samples",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:result.validation.samples".to_string(),
            root_seed: Some(11),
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
            data_bindings: BTreeMap::from([(model_id.clone(), vec![data_binding(&model_id)])]),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &manifests(),
    )
    .unwrap();
    let node_plan = plan.node_plans.get(&model_id).unwrap().clone();
    let task = NodeTask {
        inner_fold_set: None,
        residual_targets: None,
        run_id: RunId::new("run:result.validation.samples").unwrap(),
        node_plan: node_plan.clone(),
        phase: Phase::FitCv,
        resources: None,
        variant_id: Some(VariantId::new("variant:base").unwrap()),
        variant: None,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        branch_path: Vec::new(),
        input_handles: BTreeMap::new(),
        data_views: BTreeMap::from([(
            "data:x:validation".to_string(),
            DataProviderViewSpec {
                sample_ids: Some(vec![SampleId::new("s1").unwrap()]),
                partition: DataRequestPartition::FoldValidation,
                fold_id: Some(FoldId::new("fold:0").unwrap()),
                source_ids: None,
                columns: None,
                include_augmented: false,
                include_excluded: false,
                branch_view: None,
                extra: BTreeMap::new(),
            },
        )]),
        data_view_receipts: BTreeMap::new(),
        prediction_inputs: BTreeMap::new(),
        prediction_feature_matrix: None,
        stacking_features: Default::default(),
        prediction_feature_off_fold_matrix: None,
        artifact_inputs: BTreeMap::new(),
        required_loss_attestations: Vec::new(),
        fit_influence: FitInfluenceTask::default(),
        seed: Some(99),
        terminal_data_outputs: Vec::new(),
        terminal_procedures: Vec::new(),
        warm_start_fold: None,
        keep_fold_model: false,
    };
    let result = NodeResult {
        schema_version: None,
        classification_probabilities: Vec::new(),
        consumed_data_views: std::collections::BTreeMap::new(),
        node_id: model_id.clone(),
        outputs: BTreeMap::from([(
            "out".to_string(),
            HandleRef {
                handle: 7,
                kind: HandleKind::Data,
                owner_controller: node_plan.controller_id.clone(),
            },
        )]),
        predictions: vec![PredictionBlock {
            prediction_id: Some("pred:bad.sample".to_string()),
            producer_node: model_id,
            producer_port: None,
            partition: PredictionPartition::Validation,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            sample_ids: vec![SampleId::new("s2").unwrap()],
            values: vec![vec![1.0]].into(),
            target_names: vec!["y".to_string()],
        }],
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
            record_id: LineageId::new("lineage:bad.sample").unwrap(),
            run_id: task.run_id.clone(),
            node_id: task.node_plan.node_id.clone(),
            phase: task.phase,
            controller_id: task.node_plan.controller_id.clone(),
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
    };

    assert!(result.validate_for_task(&task).is_err());
}

// R-P1-5: a Sample-level aggregated validation block must stay inside its
// fold's validation view, mirroring the raw-prediction scope check. A unit
// outside the view is rejected; an in-view unit is accepted unchanged.
#[test]
fn node_result_validation_rejects_aggregated_units_outside_validation_view() {
    let model_id = NodeId::new("model:pls").unwrap();
    let plan = build_execution_plan(
        "plan:result.validation.aggregated",
        simple_graph(),
        CampaignSpec {
            inner_cv: None,
            id: "campaign:result.validation.aggregated".to_string(),
            root_seed: Some(11),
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
            data_bindings: BTreeMap::from([(model_id.clone(), vec![data_binding(&model_id)])]),
            branch_view_plans: Vec::new(),
            metadata: BTreeMap::new(),
        },
        &manifests(),
    )
    .unwrap();
    let node_plan = plan.node_plans.get(&model_id).unwrap().clone();
    let task = NodeTask {
        inner_fold_set: None,
        residual_targets: None,
        run_id: RunId::new("run:result.validation.aggregated").unwrap(),
        node_plan: node_plan.clone(),
        phase: Phase::FitCv,
        resources: None,
        variant_id: Some(VariantId::new("variant:base").unwrap()),
        variant: None,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        branch_path: Vec::new(),
        input_handles: BTreeMap::new(),
        data_views: BTreeMap::from([(
            "data:x:validation".to_string(),
            DataProviderViewSpec {
                sample_ids: Some(vec![SampleId::new("s1").unwrap()]),
                partition: DataRequestPartition::FoldValidation,
                fold_id: Some(FoldId::new("fold:0").unwrap()),
                source_ids: None,
                columns: None,
                include_augmented: false,
                include_excluded: false,
                branch_view: None,
                extra: BTreeMap::new(),
            },
        )]),
        data_view_receipts: BTreeMap::new(),
        prediction_inputs: BTreeMap::new(),
        prediction_feature_matrix: None,
        stacking_features: Default::default(),
        prediction_feature_off_fold_matrix: None,
        artifact_inputs: BTreeMap::new(),
        required_loss_attestations: Vec::new(),
        fit_influence: FitInfluenceTask::default(),
        seed: Some(99),
        terminal_data_outputs: Vec::new(),
        terminal_procedures: Vec::new(),
        warm_start_fold: None,
        keep_fold_model: false,
    };
    let aggregated_block = |sample: &str| AggregatedPredictionBlock {
        prediction_id: Some("pred:agg".to_string()),
        producer_node: model_id.clone(),
        producer_port: None,
        partition: PredictionPartition::Validation,
        fold_id: Some(FoldId::new("fold:0").unwrap()),
        level: PredictionLevel::Sample,
        unit_ids: vec![PredictionUnitId::Sample(SampleId::new(sample).unwrap())],
        values: vec![vec![1.0]].into(),
        target_names: vec!["y".to_string()],
    };
    let mut result = NodeResult {
        schema_version: None,
        classification_probabilities: Vec::new(),
        consumed_data_views: std::collections::BTreeMap::new(),
        node_id: model_id.clone(),
        outputs: BTreeMap::from([(
            "out".to_string(),
            HandleRef {
                handle: 7,
                kind: HandleKind::Data,
                owner_controller: node_plan.controller_id.clone(),
            },
        )]),
        predictions: Vec::new(),
        observation_predictions: Vec::new(),
        aggregated_predictions: vec![aggregated_block("s2")],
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
            record_id: LineageId::new("lineage:agg.scope").unwrap(),
            run_id: task.run_id.clone(),
            node_id: task.node_plan.node_id.clone(),
            phase: task.phase,
            controller_id: task.node_plan.controller_id.clone(),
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
    };

    // Malformed: aggregated sample unit `s2` is outside fold:0's validation view {s1}.
    let error = result.validate_for_task(&task).unwrap_err().to_string();
    assert!(
        error.contains("outside its validation view"),
        "unexpected aggregated scope error: {error}"
    );

    // Valid: aggregated sample unit inside the validation view passes unchanged.
    result.aggregated_predictions = vec![aggregated_block("s1")];
    result.validate_for_task(&task).unwrap();
}

// R-P1-6: a controller that emits aggregated predictions itself (bypassing
// native aggregation) must emit them at the node's policy level. A block at a
// different level is rejected before it can be scored against a mismatched
// policy; a matching-level block is accepted.
#[test]
fn controller_emitted_aggregated_block_must_match_policy_level() {
    let model_id = NodeId::new("model:obs").unwrap();
    let graph = GraphSpec {
        id: "graph:agg.policy.level".to_string(),
        interface: GraphInterface::default(),
        nodes: vec![node(
            model_id.as_str(),
            NodeKind::Model,
            vec![port("x", PortKind::Data)],
            vec![port("pred", PortKind::Prediction)],
        )],
        edges: Vec::new(),
        search_space_fingerprint: None,
        metadata: BTreeMap::new(),
    };
    let mut shape_plans = BTreeMap::new();
    shape_plans.insert(
        model_id.clone(),
        DataModelShapePlan {
            node_id: model_id.clone(),
            input_granularity: Granularity::Sample,
            target_granularity: Granularity::Sample,
            fit_rows: FitBoundary::FoldTrain,
            predict_rows: FitBoundary::FoldValidation,
            feature_namespace: Some("nir".to_string()),
            feature_schema_fingerprint: None,
            target_space: "regression:y".to_string(),
            // Native policy aggregates to GROUP level.
            aggregation_policy: custom_aggregation_policy(PredictionLevel::Group),
            augmentation_policy: Default::default(),
            selection_policy: Default::default(),
        },
    );
    let campaign = CampaignSpec {
        inner_cv: None,
        id: "campaign:agg.policy.level".to_string(),
        root_seed: Some(7),
        leakage_policy: Default::default(),
        aggregation_policy: Default::default(),
        split_invocation: None,
        generation: Default::default(),
        shape_plans,
        data_bindings: BTreeMap::new(),
        branch_view_plans: Vec::new(),
        metadata: BTreeMap::new(),
    };
    let plan =
        build_execution_plan("plan:agg.policy.level", graph, campaign, &manifests()).unwrap();
    let node_plan = plan.node_plans.get(&model_id).unwrap().clone();
    let task = NodeTask {
        inner_fold_set: None,
        residual_targets: None,
        run_id: RunId::new("run:agg.policy.level").unwrap(),
        node_plan: node_plan.clone(),
        phase: Phase::FitCv,
        resources: None,
        variant_id: Some(VariantId::new("variant:base").unwrap()),
        variant: None,
        fold_id: None,
        branch_path: Vec::new(),
        input_handles: BTreeMap::new(),
        data_views: BTreeMap::new(),
        data_view_receipts: BTreeMap::new(),
        prediction_inputs: BTreeMap::new(),
        prediction_feature_matrix: None,
        stacking_features: Default::default(),
        prediction_feature_off_fold_matrix: None,
        artifact_inputs: BTreeMap::new(),
        required_loss_attestations: Vec::new(),
        fit_influence: FitInfluenceTask::default(),
        seed: Some(99),
        terminal_data_outputs: Vec::new(),
        terminal_procedures: Vec::new(),
        warm_start_fold: None,
        keep_fold_model: false,
    };
    let controllers = RuntimeControllerRegistry::new();
    let resources = PhaseScopeResources {
        data_provider: None,
        fold_set_override: None,
        node_filter: None,
        cached_data_node_ids: None,
        suppress_inner_cv: false,
        nested_stacking: None,
        replay_artifact_handles: None,
        replay_artifact_inputs: None,
        replay_bundle_id: None,
        data_envelopes: None,
        prediction_cache_store: None,
        prediction_cache_contracts: None,
        direct_sample_prediction_only: false,
        artifact_store: None,
    };
    let aggregated_block =
        |level: PredictionLevel, unit: PredictionUnitId| AggregatedPredictionBlock {
            prediction_id: Some("pred:agg".to_string()),
            producer_node: model_id.clone(),
            producer_port: None,
            partition: PredictionPartition::Final,
            fold_id: None,
            level,
            unit_ids: vec![unit],
            values: vec![vec![1.0]].into(),
            target_names: vec!["y".to_string()],
        };
    let lineage = LineageRecord {
        record_id: LineageId::new("lineage:agg.policy.level").unwrap(),
        run_id: task.run_id.clone(),
        node_id: task.node_plan.node_id.clone(),
        phase: task.phase,
        controller_id: task.node_plan.controller_id.clone(),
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
    };
    let base_result = |level: PredictionLevel, unit: PredictionUnitId| NodeResult {
        schema_version: None,
        classification_probabilities: Vec::new(),
        consumed_data_views: std::collections::BTreeMap::new(),
        node_id: model_id.clone(),
        outputs: BTreeMap::new(),
        predictions: vec![PredictionBlock {
            prediction_id: Some("pred:sample".to_string()),
            producer_node: model_id.clone(),
            producer_port: None,
            partition: PredictionPartition::Final,
            fold_id: None,
            sample_ids: vec![SampleId::new("s1").unwrap()],
            values: vec![vec![1.0]].into(),
            target_names: vec!["y".to_string()],
        }],
        observation_predictions: Vec::new(),
        aggregated_predictions: vec![aggregated_block(level, unit)],
        explanations: Vec::new(),
        shape_deltas: Vec::new(),
        artifacts: Vec::new(),
        artifact_handles: BTreeMap::new(),
        fit_influence_diagnostics: Vec::new(),
        regression_targets: Vec::new(),
        procedure_results: Vec::new(),
        operator_elapsed_ns: None,
        rows_without_prediction: Default::default(),
        lineage: lineage.clone(),
    };

    // Malformed: block aggregated at TARGET level but the node policy is GROUP.
    let mut bad = base_result(
        PredictionLevel::Target,
        PredictionUnitId::Target(TargetId::new("target:a").unwrap()),
    );
    let error =
        apply_result_prediction_aggregation(&plan, &controllers, &task, &mut bad, &resources)
            .unwrap_err()
            .to_string();
    assert!(
        error.contains("aggregation policy is")
            && error.contains("Group")
            && error.contains("Target"),
        "unexpected policy-level error: {error}"
    );

    // Valid: block aggregated at the policy GROUP level passes the level gate.
    let mut good = base_result(
        PredictionLevel::Group,
        PredictionUnitId::Group(GroupId::new("group:a").unwrap()),
    );
    apply_result_prediction_aggregation(&plan, &controllers, &task, &mut good, &resources).unwrap();
}
