use super::*;

pub(super) struct CliMockController {
    pub(super) id: ControllerId,
    pub(super) emit_refit_artifact: bool,
}

impl RuntimeController for CliMockController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> dag_ml_core::Result<NodeResult> {
        for binding in &task.node_plan.data_bindings {
            let key = format!("data:{}", binding.input_name);
            let handle = task.input_handles.get(&key).ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "node `{}` did not receive data handle `{key}`",
                    task.node_plan.node_id
                ))
            })?;
            if !matches!(handle.kind, HandleKind::Data | HandleKind::DataView) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` received non-data/data-view handle for `{key}`",
                    task.node_plan.node_id
                )));
            }
            if !task.data_views.contains_key(&key) {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` did not receive data view spec for `{key}`",
                    task.node_plan.node_id
                )));
            }
            if task.phase == Phase::FitCv && task.fold_id.is_some() {
                let validation_key = format!("{key}:validation");
                let validation_view = task.data_views.get(&validation_key).ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "node `{}` did not receive validation data view spec for `{validation_key}`",
                        task.node_plan.node_id
                    ))
                })?;
                if validation_view.partition != DataRequestPartition::FoldValidation {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received non-validation data view for `{validation_key}`",
                        task.node_plan.node_id
                    )));
                }
            }
        }

        // PREDICT and EXPLAIN both replay a fitted model, so the model node must
        // receive its stored replay artifact handle before producing predictions
        // or explanations.
        if matches!(task.phase, Phase::Predict | Phase::Explain)
            && matches!(task.node_plan.kind, dag_ml_core::NodeKind::Model)
        {
            let artifact_handles = task
                .input_handles
                .iter()
                .filter(|(key, _)| key.starts_with("artifact:"))
                .collect::<Vec<_>>();
            if artifact_handles.is_empty() {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` did not receive a replay artifact handle",
                    task.node_plan.node_id
                )));
            }
            for (key, handle) in artifact_handles {
                if !key.contains(task.node_plan.node_id.as_str()) {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received replay artifact handle for another node `{key}`",
                        task.node_plan.node_id
                    )));
                }
                let artifact_input = task.artifact_inputs.get(key).ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "node `{}` did not receive replay artifact metadata `{key}`",
                        task.node_plan.node_id
                    ))
                })?;
                if artifact_input.node_id != task.node_plan.node_id
                    || artifact_input.controller_id != task.node_plan.controller_id
                {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received mismatched replay artifact metadata `{key}`",
                        task.node_plan.node_id
                    )));
                }
                if !matches!(handle.kind, HandleKind::Model | HandleKind::Artifact) {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "node `{}` received invalid replay artifact handle `{key}`",
                        task.node_plan.node_id
                    )));
                }
            }
        }

        let output = HandleRef {
            handle: stable_handle(task.node_plan.node_id.as_str()),
            kind: HandleKind::Data,
            owner_controller: self.id.clone(),
        };
        let predictions = if matches!(task.node_plan.kind, dag_ml_core::NodeKind::Model) {
            let sample_ids = task.mock_prediction_sample_ids()?;
            vec![PredictionBlock {
                prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: None,
                partition: prediction_partition_for_phase(task.phase),
                fold_id: if task.phase == Phase::FitCv {
                    task.fold_id.clone()
                } else {
                    None
                },
                sample_ids: sample_ids.clone(),
                values: vec![
                    vec![stable_handle(task.node_plan.node_id.as_str()) as f64];
                    sample_ids.len()
                ]
                .into(),
                target_names: vec!["y".to_string()],
            }]
        } else {
            Vec::new()
        };
        let artifacts = if self.emit_refit_artifact
            && task.phase == Phase::Refit
            && matches!(task.node_plan.kind, dag_ml_core::NodeKind::Model)
        {
            vec![dag_ml_core::ArtifactRef {
                id: ArtifactId::new(format!("artifact:{}:refit", task.node_plan.node_id))?,
                kind: "mock_model".to_string(),
                controller_id: self.id.clone(),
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
            }]
        } else {
            Vec::new()
        };
        let artifact_handles = artifacts
            .iter()
            .map(|artifact| {
                (
                    artifact.id.clone(),
                    HandleRef {
                        handle: stable_handle(artifact.id.as_str()),
                        kind: HandleKind::Model,
                        owner_controller: self.id.clone(),
                    },
                )
            })
            .collect::<BTreeMap<_, _>>();
        // EXPLAIN phase: model nodes emit a mock explanation block so the
        // EXPLAIN executor contract (NodeResult.explanations, gated to EXPLAIN)
        // is exercised end-to-end.
        let explanations = if task.phase == Phase::Explain
            && matches!(task.node_plan.kind, dag_ml_core::NodeKind::Model)
        {
            vec![ExplanationBlock {
                producer_node: task.node_plan.node_id.clone(),
                producer_port: None,
                method: "mock_feature_importance".to_string(),
                target_name: Some("y".to_string()),
                payload: serde_json::json!({
                    "feature_importances": [0.5_f64, 0.3, 0.2],
                    "node": task.node_plan.node_id.as_str(),
                }),
            }]
        } else {
            Vec::new()
        };
        // Nested CV: record how many inner folds the runtime delivered for this
        // task so a smoke can observe inner-fold delivery without inspecting buffers.
        let mut metrics = BTreeMap::new();
        if let Some(inner_fold_set) = &task.inner_fold_set {
            metrics.insert(
                "inner_fold_count".to_string(),
                inner_fold_set.folds.len() as f64,
            );
        }
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: Vec::new(),
            consumed_data_views: std::collections::BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([("out".to_string(), output)]),
            predictions,
            observation_predictions: Vec::new(),
            aggregated_predictions: Vec::new(),
            explanations,
            shape_deltas: Vec::new(),
            fit_influence_diagnostics: Vec::new(),
            artifacts: artifacts.clone(),
            artifact_handles,
            regression_targets: Vec::new(),
            procedure_results: Vec::new(),
            operator_elapsed_ns: None,
            rows_without_prediction: Default::default(),
            lineage: LineageRecord {
                record_id: LineageId::new(format!(
                    "lineage:{}:{:?}:{}:{}",
                    task.node_plan.node_id,
                    task.phase,
                    task.variant_id
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "base".to_string()),
                    task.fold_id
                        .as_ref()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| "nofold".to_string())
                ))?,
                run_id: task.run_id.clone(),
                node_id: task.node_plan.node_id.clone(),
                phase: task.phase,
                controller_id: self.id.clone(),
                controller_version: task.node_plan.controller_version.clone(),
                variant_id: task.variant_id.clone(),
                fold_id: task.fold_id.clone(),
                branch_path: task.branch_path.clone(),
                input_lineage: Vec::new(),
                artifact_refs: artifacts,
                params_fingerprint: task.node_plan.params_fingerprint.clone(),
                data_model_shape_fingerprint: None,
                aggregation_policy_fingerprint: None,
                seed: task.seed,
                unsafe_flags: BTreeSet::new(),
                metrics,
                loss_attestations: Vec::new(),
                early_stopping_records: Vec::new(),
                fit_observation: None,
                target_domain: None,
            },
        })
    }

    fn create_tuner_session(
        &self,
        task: &dag_ml_core::RuntimeHpoCampaignTask,
        _context: &dag_ml_core::RuntimeHpoExecutionContext,
    ) -> dag_ml_core::Result<Box<dyn RuntimeTunerSession>> {
        Err(DagMlError::RuntimeValidation(format!(
            "CLI mock controller `{}` cannot create a native HPO tuner session for node `{}`; mock campaign execution does not implement optimizer state, trial history, checkpoints, or terminalization",
            self.id, task.target_node_id
        )))
    }
}

pub(super) fn prediction_partition_for_phase(phase: Phase) -> PredictionPartition {
    match phase {
        Phase::FitCv => PredictionPartition::Validation,
        Phase::Refit | Phase::Predict => PredictionPartition::Final,
        Phase::Explain => PredictionPartition::Final,
        Phase::Compile | Phase::Plan | Phase::Select => PredictionPartition::Test,
    }
}
