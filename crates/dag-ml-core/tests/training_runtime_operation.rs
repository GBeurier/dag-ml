use dag_ml_core::training::PredictionSource;
use dag_ml_core::Relations;
use dag_ml_core::SampleRelationSet;
use dag_ml_core::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

struct FoldDomainController(TrainingController);

impl RuntimeController for FoldDomainController {
    fn controller_id(&self) -> &ControllerId {
        self.0.controller_id()
    }
    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let mut result = self.0.invoke(task)?;
        let label = if task
            .fold_id
            .as_ref()
            .is_some_and(|fold| fold.as_str() == "fold:1")
        {
            1.0
        } else {
            0.0
        };
        for block in &mut result.predictions {
            for row in block.values.iter_mut() {
                row[0] = if row[0] == 0.0 { label } else { 1.0 - label };
            }
        }
        for block in &mut result.regression_targets {
            for row in block.values.iter_mut() {
                row[0] = label;
            }
        }
        let mut fit_sample_ids = task
            .data_views
            .values()
            .filter(|view| {
                matches!(
                    view.partition,
                    DataRequestPartition::FoldTrain | DataRequestPartition::FullTrain
                )
            })
            .filter_map(|view| view.sample_ids.as_ref())
            .flatten()
            .cloned()
            .collect::<Vec<_>>();
        fit_sample_ids.sort();
        fit_sample_ids.dedup();
        let state_json =
            serde_json::json!({"fixture_domain":task.fold_id,"class_zero_threshold":label})
                .to_string();
        result.lineage.target_domain = Some(target_domain::TargetDomain {
            schema_version: 1,
            recipe_fingerprint: "a".repeat(64),
            state_fingerprint: content_hash(&state_json),
            state_json,
            fit_sample_ids,
            class_labels: vec![0.0, 1.0],
        });
        Ok(result)
    }
}

#[test]
fn fold_local_domains_native_training_select_and_portable_validation_are_exact() {
    let mut fixture = fixture(true, false);
    fixture.request.campaign.shape_plans.clear();
    fixture.request.graph.metadata.insert(target_domain::TARGET_DOMAIN_POLICY_KEY.into(),serde_json::json!({
        "schema_version":1,"mode":"fold_local_macro","node_id":"model:base","recipe_fingerprint":"a".repeat(64),"class_labels":[0.0,1.0]
    }));
    fixture.request.options.outputs[0].prediction_kind = PredictionKind::ClassLabel;
    fixture.request.options.outputs[0].class_labels = vec![vec!["0".into(), "1".into()]];
    fixture.request.options.selection.metric = SelectionMetric {
        name: "balanced_accuracy".into(),
        objective: MetricObjective::Maximize,
    };
    rebuild(&mut fixture);
    let state = Arc::new(CallState::default());
    *state.preferred.lock().unwrap() = Some(fixture.preferred.clone());
    let mut registry = RuntimeControllerRegistry::new();
    registry
        .register(Box::new(TrainingController {
            id: ControllerId::new("controller:transform.mock").unwrap(),
            state: state.clone(),
            emits_predictions: false,
            emits_artifact: false,
            prediction_name: "aux".into(),
        }))
        .unwrap();
    registry
        .register(Box::new(FoldDomainController(TrainingController {
            id: ControllerId::new("controller:model.mock").unwrap(),
            state,
            emits_predictions: true,
            emits_artifact: true,
            prediction_name: "protein".into(),
        })))
        .unwrap();
    let provider = provider(&fixture);
    let mut store = InMemoryArtifactStore::new();
    let outcome = execute_training(TrainingExecutionInput {
        request: &fixture.request,
        outcome_id: "outcome:fold-domains".into(),
        run_id: RunId::new("run:fold-domains").unwrap(),
        bundle_id: BundleId::new("bundle:fold-domains").unwrap(),
        controllers: &registry,
        data_provider: &provider,
        relations: &fixture.relations,
        training_influence: Some(&fixture.influence),
        artifact_store: &mut store,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .unwrap();
    assert_eq!(outcome.selected_variant_id, fixture.preferred);
    assert!(
        outcome.oof_averages.is_empty()
            && outcome.variant_oof_averages.is_empty()
            && outcome.ensemble_averages.is_empty()
    );
    let serialized = serde_json::to_string(&outcome).unwrap();
    TrainingOutcome::from_json(&serialized).unwrap();
    let mut changed = outcome.clone();
    let other_domain = changed
        .score_set
        .reports
        .iter_mut()
        .find(|report| {
            report.variant_id.as_ref() != Some(&outcome.selected_variant_id)
                && report.target_domain.is_some()
        })
        .unwrap()
        .target_domain
        .as_mut()
        .unwrap();
    other_domain.state_json = "{\"fixture_domain\":\"different mapping\"}".into();
    other_domain.state_fingerprint = content_hash(&other_domain.state_json);
    changed.execution_bundle.scores = Some(changed.score_set.clone());
    resign_outcome(&mut changed);
    assert!(changed
        .validate()
        .unwrap_err()
        .to_string()
        .contains("not comparable"));
    let mut changed = outcome.clone();
    let summary = changed
        .score_set
        .reports
        .iter_mut()
        .find(|report| {
            report
                .fold_id
                .as_ref()
                .is_some_and(|fold| fold.as_str() == "macro")
        })
        .unwrap();
    summary.metrics.insert("balanced_accuracy".into(), 0.123);
    changed.execution_bundle.scores = Some(changed.score_set.clone());
    resign_outcome(&mut changed);
    assert!(changed
        .validate()
        .unwrap_err()
        .to_string()
        .contains("macro score"));
    let mut changed = outcome;
    let domain = changed
        .score_set
        .reports
        .iter_mut()
        .find_map(|report| report.target_domain.as_mut())
        .unwrap();
    domain.fit_sample_ids = vec![sample("foreign:sample")];
    changed.execution_bundle.scores = Some(changed.score_set.clone());
    resign_outcome(&mut changed);
    assert!(changed
        .validate()
        .unwrap_err()
        .to_string()
        .contains("domain"));
}

#[cfg(dag_ml_workspace_contract_fixtures)]
const PACKAGE_FIXTURE: &str =
    include_str!("../../../examples/fixtures/training/portable_predictor_package.v1.json");

type RankedCall = (Phase, VariantId, NodeId, Option<FoldId>);

#[derive(Default)]
struct CallState {
    calls: Mutex<Vec<(Phase, NodeId)>>,
    scoped_calls: Mutex<Vec<(Phase, NodeId, Option<FoldId>)>>,
    ranked_calls: Mutex<BTreeMap<RankedCall, usize>>,
    ranked_values: BTreeMap<VariantId, f64>,
    /// These nodes fail in the second fold.
    failing: BTreeSet<(VariantId, NodeId)>,
    operator_model_nodes: BTreeSet<NodeId>,
    observed_resources: Mutex<Vec<Option<TrainingResourceLimits>>>,
    fit_counts: Mutex<BTreeMap<VariantId, usize>>,
    next_handle: AtomicU64,
    preferred: Mutex<Option<VariantId>>,
    divergent_rerun: Mutex<bool>,
    invalid_refit_output: Mutex<bool>,
    artifact_only_refit: Mutex<bool>,
    score_auxiliary: Mutex<bool>,
    auxiliary_class_decisions: bool,
    predict_class_decisions: bool,
    emit_extra_fit_cv_partitions: Mutex<bool>,
    train_targets: Mutex<bool>,
    emit_explicit_model_ports: Mutex<bool>,
    predict_sample_ids: Mutex<Option<Vec<SampleId>>>,
    refit_sample_ids: Mutex<Option<Vec<SampleId>>>,
    scoped_validation_samples: Mutex<BTreeMap<FoldId, Vec<SampleId>>>,
    observed_model_patch_values: Mutex<Vec<Option<serde_json::Value>>>,
}

impl CallState {
    fn count(&self, phase: Phase, node: &str) -> usize {
        self.calls
            .lock()
            .unwrap()
            .iter()
            .filter(|(actual_phase, actual_node)| {
                *actual_phase == phase && actual_node.as_str() == node
            })
            .count()
    }

    fn total(&self) -> usize {
        self.calls.lock().unwrap().len()
    }

    fn handle(&self) -> u64 {
        self.next_handle.fetch_add(1, Ordering::SeqCst) + 1
    }
}

struct AttestedProvider {
    identity: Option<TrainingDataIdentity>,
    relations: Relations,
    contradictory_relations: Option<Relations>,
    omit_relations: bool,
    next_handle: AtomicU64,
    numeric_enabled: bool,
    /// Provider-owned numerical source.  Deliberately keyed by the signed
    /// sample identity instead of deriving values from a sample-id spelling.
    numeric_rows: BTreeMap<SampleId, [f64; 4]>,
    numeric_feature_count: usize,
    /// Variant-attested OOF target offsets for the native-HPO test operation.
    /// The scheduler still computes the report from real numeric
    /// predictions; this provider only supplies the selected validation labels.
    native_hpo_oof_target_offsets: BTreeMap<i64, f64>,
    /// A real provider-boundary refusal keyed by the scheduler-attested HPO
    /// variant identity. It qualifies failed-trial/resume paths without
    /// relying on obsolete model-rank errors or fabricating optimizer states.
    fail_native_hpo_trial_id: Option<i64>,
    /// Samples whose target is a masked placeholder with this value.
    masked_targets: BTreeMap<SampleId, f64>,
}

impl RuntimeDataProvider for AttestedProvider {
    fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
        Ok(self.handle(HandleKind::Data))
    }

    fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
        Ok(self.handle(HandleKind::DataView))
    }

    fn training_data_identity(
        &self,
        _binding: &DataBinding,
    ) -> Result<Option<TrainingDataIdentity>> {
        Ok(self.identity.clone())
    }

    fn coordinator_relations(&self, _binding: &DataBinding) -> Result<Option<Relations>> {
        if self.omit_relations {
            return Ok(None);
        }
        Ok(Some(
            self.contradictory_relations
                .clone()
                .unwrap_or_else(|| self.relations.clone()),
        ))
    }

    fn numeric_view_capability(&self) -> Result<()> {
        if self.numeric_enabled {
            Ok(())
        } else {
            Err(DagMlError::RuntimeValidation(
                "test provider intentionally has no portable numeric view".to_string(),
            ))
        }
    }

    fn numeric_view(&self, request: &NumericViewRequest) -> Result<NumericViewData> {
        self.numeric_view_capability()?;
        if self.fail_native_hpo_trial_id.is_some_and(|trial_id| {
            request
                .variant_id
                .as_ref()
                .is_some_and(|variant| variant.as_str() == format!("hpo:trial:{trial_id}"))
        }) {
            return Err(DagMlError::RuntimeValidation(format!(
                "test provider refused attested native HPO variant `{}`",
                request.variant_id.as_ref().expect("checked above")
            )));
        }
        let hpo_target_offset = request.variant_id.as_ref().and_then(|variant| {
            variant
                .as_str()
                .strip_prefix("hpo:trial:")
                .and_then(|trial_id| trial_id.parse::<i64>().ok())
                .and_then(|trial_id| self.native_hpo_oof_target_offsets.get(&trial_id))
                .copied()
        });
        let rows = |view: &DataProviderViewSpec,
                    include_targets: bool,
                    prediction_targets: bool|
         -> Result<NumericView> {
            // Replay PREDICT deliberately delegates the new cohort to the
            // provider, so it has no training-fold sample-id list.  This
            // fixture treats an absent Predict view selection as its current
            // attested cohort in stable identity order.
            let sample_ids = view
                .sample_ids
                .clone()
                .unwrap_or_else(|| self.numeric_rows.keys().cloned().collect::<Vec<SampleId>>());
            let mut x = Vec::with_capacity(sample_ids.len() * self.numeric_feature_count);
            let mut y = Vec::with_capacity(sample_ids.len());
            let mut observed = Vec::with_capacity(sample_ids.len());
            for sample_id in &sample_ids {
                let row = self.numeric_rows.get(sample_id).ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "portable numeric provider has no attested numerical row for `{sample_id}`"
                    ))
                })?;
                // These values are provider-owned source rows.  DAG-ML only
                // supplies the scheduler-selected identity view.
                x.extend_from_slice(&row[..self.numeric_feature_count]);
                if let Some(placeholder) = self
                    .masked_targets
                    .get(sample_id)
                    .filter(|_| include_targets)
                {
                    y.push(*placeholder);
                    observed.push(false);
                } else if include_targets {
                    observed.push(true);
                    y.push(match hpo_target_offset {
                        // A small non-constant native fit target keeps native
                        // PLS numerically well-posed. The provider then
                        // supplies an attested validation target offset for
                        // this HPO variant, and DAG-ML's ordinary RMSE
                        // collector emits the score delivered to native Median.
                        Some(offset) if request.phase == Phase::FitCv => {
                            let baseline = row[0] * 1e-3;
                            if prediction_targets {
                                baseline + offset
                            } else {
                                baseline
                            }
                        }
                        _ => row[3],
                    });
                }
            }
            let row_count = sample_ids.len();
            Ok(NumericView {
                y_validity_masks: observed
                    .contains(&false)
                    .then(|| observed.iter().map(|&value| vec![value]).collect()),
                sample_ids,
                x: NumericMatrix {
                    values: x.into(),
                    rows: row_count,
                    cols: self.numeric_feature_count,
                },
                y: include_targets.then_some(NumericMatrix {
                    values: y.into(),
                    rows: row_count,
                    cols: 1,
                }),
                target_names: vec!["protein".to_string()],
            })
        };
        Ok(NumericViewData {
            fit: rows(&request.fit_view, request.phase != Phase::Predict, false)?,
            prediction: request
                .prediction_view
                .as_ref()
                .map(|view| rows(view, true, true))
                .transpose()?,
        })
    }
}

impl AttestedProvider {
    fn handle(&self, kind: HandleKind) -> HandleRef {
        HandleRef {
            handle: self.next_handle.fetch_add(1, Ordering::SeqCst) + 1,
            kind,
            owner_controller: ControllerId::new("controller:data.provider").unwrap(),
        }
    }
}

struct TrainingController {
    id: ControllerId,
    state: Arc<CallState>,
    emits_predictions: bool,
    emits_artifact: bool,
    prediction_name: String,
}

impl RuntimeController for TrainingController {
    fn admit_training_request(
        &self,
        plan: &mut ExecutionPlan,
        request: &TrainingRequest,
    ) -> Result<BTreeSet<NodeId>> {
        let mut consumed = BTreeSet::new();
        for patch in &request.parameter_patches {
            if patch.namespace == ParameterNamespace::Fit && patch.path == ["fit_bias"] {
                let node = plan.node_plans.get_mut(&patch.node_id).unwrap();
                if node.controller_id == self.id {
                    node.params
                        .insert("patched_bias".into(), patch.value.clone());
                    node.params_fingerprint = legacy_serde_fingerprint(&node.params);
                    consumed.insert(patch.node_id.clone());
                }
            }
        }
        Ok(consumed)
    }

    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        self.state
            .observed_resources
            .lock()
            .unwrap()
            .push(task.resources.clone());
        self.state
            .calls
            .lock()
            .unwrap()
            .push((task.phase, task.node_plan.node_id.clone()));
        self.state.scoped_calls.lock().unwrap().push((
            task.phase,
            task.node_plan.node_id.clone(),
            task.fold_id.clone(),
        ));
        if let Some(variant) = &task.variant_id {
            *self
                .state
                .ranked_calls
                .lock()
                .unwrap()
                .entry((
                    task.phase,
                    variant.clone(),
                    task.node_plan.node_id.clone(),
                    task.fold_id.clone(),
                ))
                .or_default() += 1;
            let place = (variant.clone(), task.node_plan.node_id.clone());
            if self.state.failing.contains(&place)
                && task.fold_id.as_ref().map(FoldId::as_str) == Some("fold:1")
            {
                return Err(DagMlError::operator_failure("no fit", "ValueError: no fit"));
            }
        }
        let is_model = task.node_plan.node_id.as_str() == "model:base"
            || self
                .state
                .operator_model_nodes
                .contains(&task.node_plan.node_id);
        if is_model {
            self.state
                .observed_model_patch_values
                .lock()
                .unwrap()
                .push(task.node_plan.params.get("patched_bias").cloned());
        }
        let scoped_samples = task.fold_id.as_ref().and_then(|fold| {
            self.state
                .scoped_validation_samples
                .lock()
                .unwrap()
                .get(fold)
                .cloned()
        });
        let sample_ids =
            scoped_samples.unwrap_or_else(|| match task.fold_id.as_ref().map(FoldId::as_str) {
                Some("fold:0") => vec![sample("sample:1"), sample("sample:2")],
                Some("fold:1") => vec![sample("sample:3"), sample("sample:4")],
                None if task.phase == Phase::Refit => self
                    .state
                    .refit_sample_ids
                    .lock()
                    .unwrap()
                    .clone()
                    .unwrap_or_else(|| {
                        (1..=4)
                            .map(|index| sample(&format!("sample:{index}")))
                            .collect()
                    }),
                None if task.phase == Phase::Predict => self
                    .state
                    .predict_sample_ids
                    .lock()
                    .unwrap()
                    .clone()
                    .unwrap_or_else(|| {
                        (1..=4)
                            .map(|index| sample(&format!("sample:{index}")))
                            .collect()
                    }),
                _ => (1..=4)
                    .map(|index| sample(&format!("sample:{index}")))
                    .collect(),
            });

        let mut value = 0.0;
        if is_model && task.phase == Phase::FitCv {
            let variant = task.variant_id.clone().expect("campaign task variant");
            let preferred = self.state.preferred.lock().unwrap().clone().unwrap();
            let ordinal = {
                let mut counts = self.state.fit_counts.lock().unwrap();
                let count = counts.entry(variant.clone()).or_default();
                let ordinal = *count;
                *count += 1;
                ordinal
            };
            value = self
                .state
                .ranked_values
                .get(&variant)
                .copied()
                .unwrap_or(if variant == preferred { 0.0 } else { 5.0 });
            if variant == preferred && ordinal >= 2 && *self.state.divergent_rerun.lock().unwrap() {
                value = 1.0;
            }
        } else if self.emits_predictions
            && task.phase == Phase::FitCv
            && *self.state.score_auxiliary.lock().unwrap()
        {
            let preferred = self.state.preferred.lock().unwrap().clone().unwrap();
            value = if task.variant_id.as_ref() == Some(&preferred) {
                5.0
            } else {
                0.0
            };
        }

        let partition = if matches!(task.phase, Phase::Refit | Phase::Predict) {
            PredictionPartition::Final
        } else {
            PredictionPartition::Validation
        };
        let prediction_target = if task.phase == Phase::Refit
            && *self.state.invalid_refit_output.lock().unwrap()
            && is_model
        {
            "wrong"
        } else {
            &self.prediction_name
        };
        let explicit_model_ports =
            is_model && *self.state.emit_explicit_model_ports.lock().unwrap();
        let mut predictions = if self.emits_predictions
            && matches!(task.phase, Phase::FitCv | Phase::Refit | Phase::Predict)
        {
            vec![PredictionBlock {
                prediction_id: Some(format!(
                    "prediction:{}:{}:{}",
                    task.node_plan.node_id,
                    task.phase.as_str(),
                    task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
                )),
                producer_node: task.node_plan.node_id.clone(),
                producer_port: explicit_model_ports.then(|| "oof".to_string()),
                partition,
                fold_id: if task.phase == Phase::FitCv {
                    task.fold_id.clone()
                } else {
                    None
                },
                sample_ids: sample_ids.clone(),
                values: sample_ids.iter().map(|_| vec![value]).collect(),
                target_names: vec![prediction_target.to_string()],
            }]
        } else {
            Vec::new()
        };
        if explicit_model_ports && !predictions.is_empty() {
            let mut sibling = predictions
                .first()
                .expect("explicit model port controller emits the primary prediction")
                .clone();
            sibling.prediction_id = sibling
                .prediction_id
                .as_ref()
                .map(|id| format!("{id}:probability"));
            sibling.producer_port = Some("probability".to_string());
            sibling.values = sibling
                .values
                .iter()
                .map(|row| row.iter().map(|value| value + 100.0).collect::<Vec<_>>())
                .collect();
            predictions.push(sibling);
        }
        if is_model && task.phase == Phase::Refit && *self.state.artifact_only_refit.lock().unwrap()
        {
            predictions.clear();
        }
        if self.emits_predictions
            && task.phase == Phase::FitCv
            && *self.state.emit_extra_fit_cv_partitions.lock().unwrap()
        {
            let validation = predictions
                .first()
                .expect("FIT_CV prediction controller emits Validation")
                .clone();
            let train_sample_ids = task
                .data_views
                .get("data:x")
                .and_then(|view| view.sample_ids.clone())
                .expect("FIT_CV train block uses its attested fold-train view");
            let train_values = vec![vec![value]; train_sample_ids.len()];
            predictions.extend([
                PredictionBlock {
                    prediction_id: Some(format!(
                        "prediction:{}:FIT_CV:train:{}",
                        task.node_plan.node_id,
                        task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
                    )),
                    partition: PredictionPartition::Train,
                    sample_ids: train_sample_ids,
                    values: train_values.into(),
                    ..validation.clone()
                },
                PredictionBlock {
                    prediction_id: Some(format!(
                        "prediction:{}:FIT_CV:final:{}",
                        task.node_plan.node_id,
                        task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
                    )),
                    partition: PredictionPartition::Final,
                    ..validation
                },
            ]);
        }
        let explanations = if is_model && task.phase == Phase::Explain {
            vec![ExplanationBlock {
                producer_node: task.node_plan.node_id.clone(),
                producer_port: explicit_model_ports.then(|| "oof".to_string()),
                method: "fixture_explain".to_string(),
                target_name: Some(self.prediction_name.clone()),
                payload: serde_json::json!({"importance": 1.0}),
            }]
        } else {
            Vec::new()
        };
        let score_this_producer =
            is_model || (self.emits_predictions && *self.state.score_auxiliary.lock().unwrap());
        let regression_targets = if score_this_producer && task.phase == Phase::FitCv {
            let mut measured = vec![sample_ids.clone()];
            if *self.state.train_targets.lock().unwrap() {
                measured.extend(task.data_views["data:x"].sample_ids.clone());
            }
            let block = |ids: Vec<SampleId>| RegressionTargetBlock {
                validity_masks: None,
                level: PredictionLevel::Sample,
                values: ids.iter().map(|_| vec![0.0]).collect(),
                unit_ids: ids.into_iter().map(PredictionUnitId::Sample).collect(),
                target_names: vec![self.prediction_name.clone()],
            };
            measured.into_iter().map(block).collect()
        } else {
            Vec::new()
        };
        let artifacts = if self.emits_artifact && task.phase == Phase::Refit {
            vec![ArtifactRef {
                id: ArtifactId::new(format!("artifact:{}:refit", task.node_plan.node_id)).unwrap(),
                kind: "test_model".to_string(),
                controller_id: self.id.clone(),
                backend: None,
                uri: None,
                content_fingerprint: None,
                size_bytes: Some(8),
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
                        handle: self.state.handle(),
                        kind: HandleKind::Artifact,
                        owner_controller: self.id.clone(),
                    },
                )
            })
            .collect();
        let output_port = if is_model { "oof" } else { "x_out" };
        let classification_probabilities = predictions
            .iter()
            .filter(|block| {
                !is_model && self.state.auxiliary_class_decisions
                    || self.state.predict_class_decisions
                        && task.phase == Phase::Predict
                        && block.producer_port.as_deref() == Some("oof")
            })
            .map(|block| ClassificationProbabilityBlock {
                producer_node: block.producer_node.clone(),
                producer_port: block.producer_port.clone(),
                partition: block.partition.clone(),
                fold_id: block.fold_id.clone(),
                sample_ids: block.sample_ids.clone(),
                class_labels: vec![0.0, 5.0],
                values: block
                    .values
                    .iter()
                    .map(|point| {
                        if point[0] == 0.0 {
                            vec![0.7, 0.3]
                        } else {
                            vec![0.2, 0.8]
                        }
                    })
                    .collect(),
                point_is_class_label: true,
            })
            .collect();
        Ok(NodeResult {
            schema_version: None,
            classification_probabilities,
            consumed_data_views: std::collections::BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([(
                output_port.to_string(),
                HandleRef {
                    handle: self.state.handle(),
                    kind: if is_model {
                        HandleKind::Prediction
                    } else {
                        HandleKind::Data
                    },
                    owner_controller: self.id.clone(),
                },
            )]),
            predictions,
            observation_predictions: Vec::new(),
            aggregated_predictions: Vec::new(),
            explanations,
            shape_deltas: Vec::new(),
            artifacts: artifacts.clone(),
            artifact_handles,
            fit_influence_diagnostics: Vec::new(),
            regression_targets,
            procedure_results: Vec::new(),
            operator_elapsed_ns: None,
            rows_without_prediction: Default::default(),
            lineage: LineageRecord {
                record_id: LineageId::new(format!(
                    "lineage:{}:{}:{}:{}",
                    task.node_plan.node_id,
                    task.phase.as_str(),
                    task.variant_id
                        .as_ref()
                        .map(VariantId::as_str)
                        .unwrap_or("base"),
                    task.fold_id.as_ref().map(FoldId::as_str).unwrap_or("full")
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
                artifact_refs: artifacts,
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

struct Fixture {
    request: TrainingRequest,
    relations: Relations,
    influence: TrainingInfluenceManifest,
    preferred: VariantId,
}

fn fixture(refit: bool, stacking: bool) -> Fixture {
    let graph: GraphSpec =
        serde_json::from_str(include_str!("fixtures/package/minimal_graph.json")).unwrap();
    let mut campaign: CampaignSpec = serde_json::from_str(include_str!(
        "fixtures/package/campaign_oof_generation.json"
    ))
    .unwrap();
    let mut controller_manifests: Vec<ControllerManifest> =
        serde_json::from_str(include_str!("fixtures/package/controller_manifests.json")).unwrap();
    controller_manifests.sort_by(|left, right| left.controller_id.cmp(&right.controller_id));
    let relations = relations();
    let relation_fingerprint = relations.fingerprint().unwrap();
    for bindings in campaign.data_bindings.values_mut() {
        for binding in bindings {
            binding.relation_fingerprint = Some(relation_fingerprint.clone());
        }
    }
    let mut data_identities = campaign
        .data_bindings
        .values()
        .flatten()
        .map(|binding| {
            let mut identity = TrainingDataIdentity {
                requirement_key: data_binding_requirement_key(
                    &binding.node_id,
                    &binding.input_name,
                ),
                schema_fingerprint: binding.schema_fingerprint.clone(),
                plan_fingerprint: binding.plan_fingerprint.clone(),
                relation_fingerprint: relation_fingerprint.clone(),
                data_content_fingerprint: "a".repeat(64),
                target_content_fingerprint: "b".repeat(64),
                identity_fingerprint: "0".repeat(64),
            };
            identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
            identity
        })
        .collect::<Vec<_>>();
    data_identities.sort_by(|left, right| left.requirement_key.cmp(&right.requirement_key));
    let options: TrainingOptions = serde_json::from_value(serde_json::json!({
        "refit": refit,
        "refit_strategy": if refit { serde_json::json!("refit_one") } else { serde_json::Value::Null },
        "seed": 12345,
        "selection": {
            "id": "selection:rmse",
            "metric": {"name": "rmse", "objective": "minimize"},
            "require_finite": true
        },
        "selection_output_id": "output:prediction",
        "outputs": [{
            "output_id": "output:prediction",
            "node_id": "model:base",
            "prediction_level": "sample",
            "unit_level": "physical_sample",
            "prediction_kind": "regression_point",
            "target_names": ["protein"],
            "target_units": ["percent"],
            "class_labels": [[]],
            "output_order": "target_order",
            "target_space": "raw"
        }],
        "scheduler": {"kind": "sequential", "backend": null, "workers": 1},
        "resources": {"cpu_threads": 1, "memory_bytes": null, "gpu_devices": [], "wall_time_ms": null},
        "artifacts": {"cv_artifacts": "discard", "prediction_caches": "retain", "fitted_artifacts": "allow_host_sidecar"}
    }))
    .unwrap();
    let mut request = TrainingRequest {
        schema_version: TRAINING_REQUEST_SCHEMA_VERSION,
        request_id: "training:package.synthetic".to_string(),
        plan_id: "plan:training.package.synthetic".to_string(),
        graph,
        campaign: campaign.into(),
        controller_manifests,
        data_identities,
        parameter_patches: Vec::new(),
        patch_policies: Vec::new(),
        influence_requirements: Vec::new(),
        training_losses: Vec::new(),
        options,
        request_fingerprint: "0".repeat(64),
    };
    request.options.refit = refit;
    request.options.refit_strategy = refit.then_some(RefitStrategy::RefitOne);
    request.options.selection.required_metric_level = Some(PredictionLevel::Sample);
    request.options.selection.evaluation_scope = Some(EvaluationScope::Oof);
    request.options.resources.memory_bytes = None;
    request.options.resources.wall_time_ms = None;
    request.options.artifacts.cv_artifacts = CvArtifactRetention::Discard;
    request.options.artifacts.fitted_artifacts = FittedArtifactMode::AllowHostSidecar;
    for dimension in &mut request.campaign.generation.dimensions {
        if dimension.name == "model_family" {
            for (index, choice) in dimension.choices.iter_mut().enumerate() {
                choice.param_overrides = vec![GenerationParamOverride {
                    node_id: node("model:base"),
                    params: BTreeMap::from([(
                        "n_estimators".to_string(),
                        serde_json::json!(10 + index),
                    )]),
                }];
            }
        }
    }
    if stacking {
        add_stacking_edge(&mut request);
    }
    resign_request(&mut request);
    let projection = request.project().unwrap();
    let preferred = projection.plan.variants[0].variant_id.clone();
    let influence = influence_manifest(&request, &projection, &relations);
    Fixture {
        request,
        relations,
        influence,
        preferred,
    }
}

fn add_stacking_edge(request: &mut TrainingRequest) {
    let prediction_port = PortSpec {
        name: "oof_aux".to_string(),
        kind: PortKind::Prediction,
        representation: None,
        cardinality: PortCardinality::One,
        unit_level: None,
        alignment_key: None,
        target_level: None,
        description: String::new(),
    };
    let input_port = PortSpec {
        name: "meta".to_string(),
        ..prediction_port.clone()
    };
    request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "transform:snv")
        .unwrap()
        .ports
        .outputs
        .push(prediction_port.clone());
    request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .ports
        .inputs
        .push(input_port.clone());
    request.graph.edges.push(EdgeSpec {
        source: PortRef {
            node_id: node("transform:snv"),
            port_name: "oof_aux".to_string(),
        },
        target: PortRef {
            node_id: node("model:base"),
            port_name: "meta".to_string(),
        },
        contract: EdgeContract {
            requires_oof: true,
            requires_fold_alignment: true,
            ..EdgeContract::new(PortKind::Prediction, None)
        },
    });
    let transform = request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:transform.mock")
        .unwrap();
    transform.output_ports.push(prediction_port);
    transform
        .capabilities
        .insert(ControllerCapability::EmitsPredictions);
    let model = request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:model.mock")
        .unwrap();
    model.input_ports.push(input_port);
}

fn add_stub_hpo(fixture: &mut Fixture) {
    fixture.request.campaign.generation.dimensions.clear();
    fixture.request.campaign.generation.strategy = GenerationStrategy::None;
    fixture.request.campaign.metadata.insert(
        "native_hpo_operation".to_string(),
        serde_json::json!({
            "operation_id": "hpo:stub",
            "study": {
                "controller_id": "controller:tuner.stub",
                "study_id": "study:training.test",
                "backend_abi": "backend:dev-debug",
                "search_space": {
                    "parameters": [{
                        "kind": "int",
                        "name": "depth",
                        "low": 2,
                        "high": 8,
                        "step": 2,
                        "log": false
                    }]
                },
                "optimizer": {
                    "sampler": "random",
                    "pruner": "none",
                    "direction": "minimize",
                    "metric": "rmse",
                    "seed": 7,
                    "n_startup_trials": 0,
                    "max_resource": 0,
                    "reduction_factor": 0
                }
            },
            "trials": 2,
            "target_node_id": "model:base",
            "parameter_paths": {"depth": "depth"}
        }),
    );
    let mut tuner_manifest = fixture
        .request
        .controller_manifests
        .iter()
        .find(|manifest| manifest.controller_id.as_str() == "controller:model.mock")
        .unwrap()
        .clone();
    tuner_manifest.controller_id = ControllerId::new("controller:tuner.stub").unwrap();
    tuner_manifest.operator_kind = NodeKind::Tuner;
    tuner_manifest.input_ports.clear();
    tuner_manifest.output_ports.clear();
    fixture.request.controller_manifests.push(tuner_manifest);
    rebuild(fixture);
    fixture.preferred = VariantId::new("hpo:trial:0").unwrap();
}

/// HPO is a scheduler campaign operation, so tests alter its explicit
/// descriptor rather than reintroducing a control-only graph node.
fn native_hpo_descriptor_mut(fixture: &mut Fixture) -> &mut serde_json::Value {
    fixture
        .request
        .campaign
        .metadata
        .get_mut("native_hpo_operation")
        .expect("portable native HPO fixture has its campaign operation")
}

fn run(
    fixture: &Fixture,
    state: Arc<CallState>,
    provider: &dyn RuntimeDataProvider,
    store: &mut InMemoryArtifactStore,
) -> Result<TrainingOutcome> {
    run_custom(
        fixture,
        state,
        provider,
        store,
        "outcome:test.native",
        BTreeMap::from([("test".to_string(), serde_json::json!(true))]),
        true,
    )
}

fn run_custom(
    fixture: &Fixture,
    state: Arc<CallState>,
    provider: &dyn RuntimeDataProvider,
    store: &mut InMemoryArtifactStore,
    outcome_id: &str,
    diagnostics: BTreeMap<String, serde_json::Value>,
    complete_controllers: bool,
) -> Result<TrainingOutcome> {
    *state.preferred.lock().unwrap() = Some(fixture.preferred.clone());
    let controllers = controllers(fixture, state, complete_controllers);
    execute_training(TrainingExecutionInput {
        request: &fixture.request,
        outcome_id: outcome_id.to_string(),
        run_id: RunId::new("run:test.native").unwrap(),
        bundle_id: BundleId::new("bundle:test.native").unwrap(),
        controllers: &controllers,
        data_provider: provider,
        relations: &fixture.relations,
        training_influence: Some(&fixture.influence),
        artifact_store: store,
        warnings: Vec::new(),
        diagnostics,
    })
}

fn controllers(
    fixture: &Fixture,
    state: Arc<CallState>,
    complete: bool,
) -> RuntimeControllerRegistry {
    let transform_predictions = fixture
        .request
        .graph
        .edges
        .iter()
        .any(|edge| edge.contract.requires_oof);
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(TrainingController {
            id: ControllerId::new("controller:transform.mock").unwrap(),
            state: state.clone(),
            emits_predictions: transform_predictions,
            emits_artifact: false,
            prediction_name: "aux".to_string(),
        }))
        .unwrap();
    if complete {
        controllers
            .register(Box::new(TrainingController {
                id: ControllerId::new("controller:model.mock").unwrap(),
                state,
                emits_predictions: true,
                emits_artifact: true,
                prediction_name: "protein".to_string(),
            }))
            .unwrap();
    }
    if fixture
        .request
        .controller_manifests
        .iter()
        .any(|manifest| manifest.controller_id.as_str() == "controller:tuner.stub")
    {
        let operation = &fixture.request.campaign.metadata["native_hpo_operation"];
        if operation["scope"] == "fold" || operation["trials"] == 3 {
            controllers
                .register(Box::new(depth_tuner::DepthTuner(
                    ControllerId::new("controller:tuner.stub").unwrap(),
                )))
                .unwrap();
            return controllers;
        }
        controllers
            .register(Box::new(TrainingController {
                id: ControllerId::new("controller:tuner.stub").unwrap(),
                state: Arc::new(CallState::default()),
                emits_predictions: false,
                emits_artifact: false,
                prediction_name: "unused".to_string(),
            }))
            .unwrap();
    }
    controllers
}

fn provider(fixture: &Fixture) -> AttestedProvider {
    AttestedProvider {
        identity: Some(fixture.request.data_identities[0].clone()),
        relations: fixture.relations.clone(),
        contradictory_relations: None,
        omit_relations: false,
        next_handle: AtomicU64::new(0),
        numeric_enabled: fixture.request.controller_manifests.iter().any(|manifest| {
            manifest.controller_id.as_str() == "controller:example.pls"
                || manifest.controller_id.as_str() == "controller:example.native.regression"
        }),
        numeric_rows: BTreeMap::from([
            (SampleId::new("sample:1").unwrap(), [1.0, 1.0, 2.0, 2.0]),
            (SampleId::new("sample:2").unwrap(), [2.0, 4.0, -1.0, 1.0]),
            (SampleId::new("sample:3").unwrap(), [3.0, 9.0, 2.0, -2.0]),
            (SampleId::new("sample:4").unwrap(), [4.0, 16.0, -1.0, -7.0]),
            (
                SampleId::new("sample:5").unwrap(),
                [5.0, 25.0, -14.0, -14.0],
            ),
            (SampleId::new("sample:6").unwrap(), [6.0, 36.0, 23.0, -23.0]),
            (
                SampleId::new("sample:7").unwrap(),
                [7.0, 49.0, -14.0, -34.0],
            ),
            (SampleId::new("sample:8").unwrap(), [8.0, 64.0, 23.0, -47.0]),
        ]),
        numeric_feature_count: 2,
        native_hpo_oof_target_offsets: BTreeMap::new(),
        fail_native_hpo_trial_id: None,
        masked_targets: BTreeMap::new(),
    }
}

// A different observation namespace changes genuine relation provenance while
// preserving every physical sample, numerical source row, target and group.
fn current_replay_relations(fixture: &Fixture) -> Relations {
    let mut relations = fixture.relations.clone();
    for record in &mut relations.records {
        record.observation_id =
            ObservationId::new(format!("{}.replay", record.observation_id)).unwrap();
    }
    relations
}
fn current_replay_provider(fixture: &Fixture) -> AttestedProvider {
    let mut current = provider(fixture);
    current.relations = current_replay_relations(fixture);
    current
}
fn replay_envelopes_for_fixture(
    outcome: &TrainingOutcome,
    fixture: &Fixture,
) -> BTreeMap<String, ExternalDataPlanEnvelope> {
    replay_envelopes_with_relations(outcome, &current_replay_relations(fixture))
}

fn replay_envelopes_with_relations(
    outcome: &TrainingOutcome,
    relations: &Relations,
) -> BTreeMap<String, ExternalDataPlanEnvelope> {
    let relation_fingerprint = relations.fingerprint().unwrap();
    outcome
        .execution_bundle
        .data_requirements
        .iter()
        .map(|requirement| {
            let key = requirement.key();
            (
                key.clone(),
                ExternalDataPlanEnvelope {
                    schema_version: EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION,
                    schema_fingerprint: requirement.schema_fingerprint.clone(),
                    plan_fingerprint: requirement.plan_fingerprint.clone(),
                    relation_fingerprint: Some(relation_fingerprint.clone()),
                    data_content_fingerprint: Some(content_hash(&format!("{key}:data"))),
                    target_content_fingerprint: Some(content_hash(&format!("{key}:target"))),
                    coordinator_relations: Some(relations.clone()),
                    predict_cohort: None,
                },
            )
        })
        .collect()
}

fn calibration_relations(sample_ids: &[SampleId]) -> Relations {
    Relations::from(SampleRelationSet {
        records: sample_ids
            .iter()
            .enumerate()
            .map(|(index, sample_id)| {
                let mut relation = SampleRelation::new(
                    ObservationId::new(format!("observation:calibration:{}", index + 1)).unwrap(),
                    sample_id.clone(),
                );
                relation.origin_sample_id =
                    Some(sample(&format!("origin:calibration:{}", index + 1)));
                relation
            })
            .collect(),
    })
}

fn calibration_context(
    source: &TrainingOutcome,
    replay: &TrainingReplayOutcome,
    relations: &Relations,
) -> ConformalCalibrationContext {
    let output = &replay.outputs[0];
    let point = &output.predictions[0];
    let physical = point.sample_ids.iter().collect::<BTreeSet<_>>();
    let origin_sample_ids = relations
        .records
        .iter()
        .filter(|relation| physical.contains(&relation.sample_id))
        .filter_map(|relation| relation.origin_sample_id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let mut cohort = ConformalCalibrationCohort {
        role: "calibration".to_string(),
        physical_sample_ids: point.sample_ids.clone(),
        origin_sample_ids,
        target_names: output.binding.target_names.clone(),
        unnamed_samples: 0,
        manifest_fingerprint: String::new(),
    };
    cohort.manifest_fingerprint = cohort.compute_fingerprint().unwrap();
    let mut context = ConformalCalibrationContext {
        predictor_binding_fingerprint: output.binding.binding_fingerprint.clone(),
        source_training_outcome_fingerprint: source.outcome_fingerprint.clone(),
        calibration_replay_outcome_fingerprint: replay.outcome_fingerprint.clone(),
        data_identities_fingerprint: source.data_identities_fingerprint().unwrap(),
        fold_set_fingerprint: dag_ml_core::fold::fold_set_fingerprint(
            source.effective_plan.fold_set.as_ref().unwrap(),
        )
        .unwrap(),
        training_influence_fingerprint: source.training_influence.manifest_fingerprint.clone(),
        relation_fingerprint: relations.fingerprint().unwrap(),
        calibration_cohort: cohort,
        context_fingerprint: String::new(),
    };
    context.context_fingerprint = context.compute_fingerprint().unwrap();
    context
}

fn replay_request(outcome: &TrainingOutcome, phase: Phase) -> TrainingReplayRequest {
    let mut data_envelope_keys = outcome
        .execution_bundle
        .data_requirements
        .iter()
        .map(|requirement| requirement.key())
        .collect::<Vec<_>>();
    data_envelope_keys.sort();
    let mut output_binding_ids = outcome
        .outputs
        .iter()
        .map(|output| output.binding.binding_id.clone())
        .collect::<Vec<_>>();
    output_binding_ids.sort();
    let mut request = TrainingReplayRequest {
        schema_version: TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
        request_id: format!("replay:attached.{}", phase.as_str().to_ascii_lowercase()),
        source_outcome_fingerprint: outcome.outcome_fingerprint.clone(),
        phase,
        data_envelope_keys,
        output_binding_ids,
        request_fingerprint: "0".repeat(64),
    };
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    request
}

fn add_model_probability_port(fixture: &mut Fixture) {
    let mut extra = fixture
        .request
        .graph
        .nodes
        .iter()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .ports
        .outputs[0]
        .clone();
    extra.name = "probability".to_string();
    fixture
        .request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .ports
        .outputs
        .push(extra.clone());
    fixture
        .request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:model.mock")
        .unwrap()
        .output_ports
        .push(extra);
    fixture.request.options.outputs[0].port_name = Some("oof".to_string());
    rebuild(fixture);
}

fn add_explain_support(fixture: &mut Fixture) {
    for manifest in &mut fixture.request.controller_manifests {
        manifest.supported_phases.insert(Phase::Explain);
    }
    rebuild(fixture);
}

fn content_hash(value: &str) -> String {
    let digest = Sha256::digest(value.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn assert_preflight_rejected(mut fixture: Fixture, mutate: impl FnOnce(&mut TrainingRequest)) {
    mutate(&mut fixture.request);
    resign_request(&mut fixture.request);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    assert!(run(&fixture, state.clone(), &provider(&fixture), &mut store).is_err());
    assert_eq!(state.total(), 0);
    assert!(store.is_empty());
}

fn early_stopping_requirements() -> Vec<ControllerInfluenceRequirement> {
    vec![
        ControllerInfluenceRequirement {
            node_id: node("model:base"),
            kind: TrainingInfluenceKind::EarlyStopping,
            scope_id: "early:fold:0".to_string(),
            phase: Phase::FitCv,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            physical_sample_ids: vec![sample("sample:3")],
        },
        ControllerInfluenceRequirement {
            node_id: node("model:base"),
            kind: TrainingInfluenceKind::EarlyStopping,
            scope_id: "early:fold:1".to_string(),
            phase: Phase::FitCv,
            fold_id: Some(FoldId::new("fold:1").unwrap()),
            physical_sample_ids: vec![sample("sample:1")],
        },
        ControllerInfluenceRequirement {
            node_id: node("model:base"),
            kind: TrainingInfluenceKind::EarlyStopping,
            scope_id: "early:refit".to_string(),
            phase: Phase::Refit,
            fold_id: None,
            physical_sample_ids: vec![sample("sample:1")],
        },
    ]
}

fn full_scope_requirements(
    kind: TrainingInfluenceKind,
    prefix: &str,
) -> Vec<ControllerInfluenceRequirement> {
    vec![
        ControllerInfluenceRequirement {
            node_id: node("model:base"),
            kind,
            scope_id: format!("{prefix}:fold:0"),
            phase: Phase::FitCv,
            fold_id: Some(FoldId::new("fold:0").unwrap()),
            physical_sample_ids: vec![sample("sample:3"), sample("sample:4")],
        },
        ControllerInfluenceRequirement {
            node_id: node("model:base"),
            kind,
            scope_id: format!("{prefix}:fold:1"),
            phase: Phase::FitCv,
            fold_id: Some(FoldId::new("fold:1").unwrap()),
            physical_sample_ids: vec![sample("sample:1"), sample("sample:2")],
        },
        ControllerInfluenceRequirement {
            node_id: node("model:base"),
            kind,
            scope_id: format!("{prefix}:refit"),
            phase: Phase::Refit,
            fold_id: None,
            physical_sample_ids: (1..=4)
                .map(|index| sample(&format!("sample:{index}")))
                .collect(),
        },
    ]
}

fn relations() -> Relations {
    Relations::from(SampleRelationSet {
        records: (1..=4)
            .map(|index| {
                let mut relation = SampleRelation::new(
                    ObservationId::new(format!("observation:{index}")).unwrap(),
                    sample(&format!("sample:{index}")),
                );
                relation.group_id =
                    Some(GroupId::new(if index <= 2 { "group:0" } else { "group:1" }).unwrap());
                relation
            })
            .collect(),
    })
}

fn influence_manifest(
    request: &TrainingRequest,
    projection: &TrainingContractProjection,
    relations: &Relations,
) -> TrainingInfluenceManifest {
    TrainingInfluenceManifest::derive_for_projection(projection, request, relations)
        .unwrap()
        .into_value()
}

fn resign_request(request: &mut TrainingRequest) {
    request.request_fingerprint = "0".repeat(64);
    request.request_fingerprint = request.compute_fingerprint().unwrap();
}

fn rebuild(fixture: &mut Fixture) {
    fixture
        .request
        .controller_manifests
        .sort_by(|left, right| left.controller_id.cmp(&right.controller_id));
    resign_request(&mut fixture.request);
    let projection = fixture.request.project().unwrap();
    fixture.preferred = projection.plan.variants[0].variant_id.clone();
    fixture.influence = influence_manifest(&fixture.request, &projection, &fixture.relations);
}

/// The JSON of an outcome has everything but the predictions of the folds and the record of the
/// selection.
fn assert_reloads(outcome: &TrainingOutcome) {
    let json = serde_json::to_string(outcome).unwrap();
    let mut reloaded = TrainingOutcome::from_json(&json).unwrap();
    assert_ne!(reloaded.fold_predictions, outcome.fold_predictions);
    reloaded.fold_predictions = outcome.fold_predictions.clone();
    reloaded.selection = outcome.selection.clone();
    assert_eq!(&reloaded, outcome);
}

fn resign_outcome(outcome: &mut TrainingOutcome) {
    let plan_json = serde_json::to_string(&outcome.effective_plan).unwrap();
    outcome.effective_plan_fingerprint =
        parse_typed_json(&plan_json).unwrap().fingerprint().unwrap();
    outcome.outcome_fingerprint = "0".repeat(64);
    outcome.outcome_fingerprint = outcome.compute_fingerprint().unwrap();
}

fn resign_runtime_calibration(calibration: &mut ConformalCalibration) {
    calibration.context.context_fingerprint = "0".repeat(64);
    calibration.context.context_fingerprint = calibration.context.compute_fingerprint().unwrap();
    calibration.calibration_fingerprint = "0".repeat(64);
    calibration.calibration_fingerprint = calibration.compute_fingerprint().unwrap();
}

fn resign_package(package: &mut PortablePredictorPackage) {
    package.training_outcome.execution_bundle_fingerprint =
        parse_typed_json(&serde_json::to_string(&package.execution_bundle).unwrap())
            .unwrap()
            .fingerprint()
            .unwrap();
    package.package_fingerprint = "0".repeat(64);
    package.package_fingerprint = package.compute_fingerprint().unwrap();
}

fn resign_replay_outcome(outcome: &mut TrainingReplayOutcome) {
    outcome.outcome_fingerprint = "0".repeat(64);
    outcome.outcome_fingerprint = outcome.compute_fingerprint().unwrap();
}

fn rewrite_replay_relation_fingerprint(
    replay: &mut TrainingReplayOutcome,
    relation_fingerprint: &str,
) {
    for identity in &mut replay.input_data_identities {
        identity.relation_fingerprint = relation_fingerprint.to_string();
        identity.identity_fingerprint = "0".repeat(64);
        identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    }
    resign_replay_outcome(replay);
}

fn resign_outcome_conformal_closure(outcome: &mut TrainingOutcome) {
    let replay_fingerprint = outcome
        .conformal_calibration_replay
        .as_ref()
        .unwrap()
        .outcome_fingerprint
        .clone();
    let calibration = outcome.conformal_calibration.as_mut().unwrap();
    calibration.context.calibration_replay_outcome_fingerprint = replay_fingerprint;
    resign_runtime_calibration(calibration);
    outcome.execution_bundle.conformal_calibration = Some(calibration.reference().unwrap());
    resign_outcome(outcome);
}

fn resign_package_conformal_closure(package: &mut PortablePredictorPackage) {
    let replay_fingerprint = package
        .conformal_calibration_replay
        .as_ref()
        .unwrap()
        .outcome_fingerprint
        .clone();
    let calibration = package.conformal_calibration.as_mut().unwrap();
    calibration.context.calibration_replay_outcome_fingerprint = replay_fingerprint;
    resign_runtime_calibration(calibration);
    package.execution_bundle.conformal_calibration = Some(calibration.reference().unwrap());
    resign_package(package);
}

fn legacy_serde_fingerprint(value: &impl serde::Serialize) -> String {
    let digest = Sha256::digest(serde_json::to_vec(value).unwrap());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(dag_ml_workspace_contract_fixtures)]
fn typed_fingerprint(value: &impl serde::Serialize) -> String {
    let json = serde_json::to_string(value).unwrap();
    parse_typed_json(&json).unwrap().fingerprint().unwrap()
}

fn sample(value: &str) -> SampleId {
    SampleId::new(value).unwrap()
}

fn node(value: &str) -> NodeId {
    NodeId::new(value).unwrap()
}

/// A generic host-owned RAW artifact, deliberately not a built-in native kind.
struct RawTrainingController {
    inner: TrainingController,
    export: Option<Vec<u8>>,
}

impl RuntimeController for RawTrainingController {
    fn controller_id(&self) -> &ControllerId {
        self.inner.controller_id()
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let mut result = self.inner.invoke(task)?;
        for artifact in &mut result.artifacts {
            artifact.backend = Some(ArtifactBackend::Raw);
            artifact.content_fingerprint = Some(format!("{:x}", Sha256::digest(b"raw-test")));
            artifact.uri = Some("artifacts/generic-test.bin".into());
            artifact.size_bytes = Some(8);
        }
        result.lineage.artifact_refs = result.artifacts.clone();
        Ok(result)
    }

    fn export_artifact_payload(&self, _id: &ArtifactId) -> Result<Option<StateBytes>> {
        Ok(self.export.clone().map(StateBytes::from))
    }
}

#[test]
fn generic_raw_training_exports_and_validates_payloads_without_native_controllers() {
    for (export, succeeds) in [
        (Some(b"raw-test".to_vec()), true),
        (None, false),
        (Some(b"tampered".to_vec()), false),
    ] {
        let fixture = fixture(true, false);
        let state = Arc::new(CallState::default());
        *state.preferred.lock().unwrap() = Some(fixture.preferred.clone());
        let mut controllers = controllers(&fixture, state.clone(), false);
        controllers
            .register(Box::new(RawTrainingController {
                inner: TrainingController {
                    id: ControllerId::new("controller:model.mock").unwrap(),
                    state,
                    emits_predictions: true,
                    emits_artifact: true,
                    prediction_name: "protein".into(),
                },
                export,
            }))
            .unwrap();
        let provider = provider(&fixture);
        let mut store = InMemoryArtifactStore::new();
        let result = execute_training(TrainingExecutionInput {
            request: &fixture.request,
            outcome_id: "outcome:raw.generic".into(),
            run_id: RunId::new("run:raw.generic").unwrap(),
            bundle_id: BundleId::new("bundle:raw.generic").unwrap(),
            controllers: &controllers,
            data_provider: &provider,
            relations: &fixture.relations,
            training_influence: Some(&fixture.influence),
            artifact_store: &mut store,
            warnings: Vec::new(),
            diagnostics: BTreeMap::new(),
        });
        if succeeds {
            let outcome = result.unwrap();
            outcome.validate().unwrap();
            assert_eq!(outcome.execution_bundle.raw_artifact_payloads.len(), 1);
            assert_eq!(
                outcome
                    .execution_bundle
                    .raw_artifact_payloads
                    .values()
                    .next()
                    .unwrap(),
                &b"raw-test".to_vec()
            );
            let package = outcome
                .to_portable_predictor_package(
                    "package:raw.generic",
                    FittedArtifactMode::PortableRequired,
                    ArtifactLoadMode::NativePortable,
                )
                .unwrap();
            states_stand_in_the_json_or_beside_it(&outcome, &package);
        } else {
            assert!(result.is_err());
            assert!(
                store.is_empty(),
                "failed payload transfer must not publish fitted artifacts"
            );
        }
    }
}

fn states_stand_in_the_json_or_beside_it(
    outcome: &TrainingOutcome,
    package: &PortablePredictorPackage,
) {
    let states = outcome.execution_bundle.states();
    let whole = serde_json::to_string(outcome).unwrap();
    assert!(whole.contains("\"cmF3LXRlc3Q=\""), "base64 of `raw-test`");
    let same = |read: TrainingOutcome| {
        assert_eq!(read.outcome_fingerprint, outcome.outcome_fingerprint);
        assert_eq!(read.execution_bundle, outcome.execution_bundle);
    };
    same(TrainingOutcome::from_json(&whole).unwrap());

    // One fingerprint for the two forms: the signed record of the state has its SHA-256.
    let alone = without_states(|| serde_json::to_string(outcome)).unwrap();
    assert!(!alone.contains("raw_artifact_payloads"));
    same(TrainingOutcome::from_json_beside(&alone, &states).unwrap());
    let missing = TrainingOutcome::from_json(&alone).unwrap_err().to_string();
    assert!(missing.contains("raw artifact payload"), "{missing}");
    let other = states
        .keys()
        .map(|sha| (sha.clone(), StateBytes::from(b"raw-tesT".to_vec())));
    let other = TrainingOutcome::from_json_beside(&alone, &other.collect());
    let other = other.unwrap_err().to_string();
    assert!(other.contains("does not match its reference"), "{other}");
    let as_numbers = whole.replace("\"cmF3LXRlc3Q=\"", "[114,97,119,45,116,101,115,116]");
    assert!(TrainingOutcome::from_json(&as_numbers).is_err());

    // The container has the state once, as its own bytes.
    let export = build_training_artifact_facets(outcome, package).unwrap();
    let mut members = export.members.iter();
    let is_state = |path: &str| path.ends_with(".bin");
    let holds_text = |bytes: &[u8]| String::from_utf8_lossy(bytes).contains("cmF3LXRlc3Q=");
    assert!(members.all(|(path, bytes)| match is_state(path) {
        true => **bytes == *b"raw-test",
        false => !holds_text(bytes),
    }));
    let root = &export.members["dagml/model.json"];
    let content = FacetContentType::new(FACET_PREDICTOR_PACKAGE, 2);
    let read = validate_owner_facet_beside(&content, root, &states).unwrap();
    let read = read.unwrap();
    assert_eq!(read.predictor_package(), Some(package));
    let complete = read.complete_json().unwrap();
    let complete = std::str::from_utf8(&complete).unwrap();
    assert_eq!(
        &PortablePredictorPackage::from_json(complete).unwrap(),
        package
    );
    let named: Vec<_> = export.graph.state_member_paths().collect();
    assert!(named.iter().all(|(_, path)| is_state(path)) && !named.is_empty());
    assert!(validate_owner_facet_bytes(&content, root).is_err());
    let repeated = serde_json::to_vec(package).unwrap();
    assert!(validate_owner_facet_bytes(&content, &repeated).is_err());
}

#[test]
fn an_outcome_holds_the_scored_predictions_of_every_variant_and_fold_in_memory() {
    let fixture = fixture(true, false);
    let mut store = InMemoryArtifactStore::new();
    let state = Arc::new(CallState::default());
    *state.emit_extra_fit_cv_partitions.lock().unwrap() = true;
    *state.train_targets.lock().unwrap() = true;
    let outcome = run(&fixture, state, &provider(&fixture), &mut store).unwrap();
    let mut folds = BTreeSet::new();
    let mut trained = BTreeSet::new();
    for variant in &outcome.fold_predictions.0 {
        assert_eq!(variant.predictions.len(), variant.regression_targets.len());
        for (block, truth) in variant.predictions.iter().zip(&variant.regression_targets) {
            let report = outcome.score_set.reports.iter().find(|report| {
                report.producer_node == block.producer_node
                    && report.partition == block.partition
                    && report.fold_id == block.fold_id
                    && report.level == PredictionLevel::Sample
                    && report.variant_id.as_ref() == Some(&variant.variant_id)
            });
            let pairs = block
                .values
                .iter()
                .flatten()
                .zip(truth.values.iter().flatten());
            let squares = pairs.map(|(predicted, truth)| (predicted - truth).powi(2));
            let rmse = (squares.sum::<f64>() / block.values.len() as f64).sqrt();
            assert!((report.unwrap().metrics["rmse"] - rmse).abs() < 1e-12);
            let key = (variant.variant_id.clone(), block.fold_id.clone());
            match block.partition {
                PredictionPartition::Validation => folds.insert(key),
                PredictionPartition::Train => trained.insert(key),
                _ => false,
            };
        }
    }
    let variants = fixture.request.project().unwrap().plan.variants.len();
    assert!(variants > 1);
    assert_eq!(folds.len(), variants * 2);
    // The training rows too, of the variants that are not chosen as of the chosen one.
    assert_eq!(trained, folds);
    // The stored and signed outcome does not change.
    let stored = serde_json::to_value(&outcome).unwrap();
    assert!(stored.get("fold_predictions").is_none());
}

#[test]
fn singleton_training_retains_one_cv_execution_per_fold_and_exports_complete_state() {
    for refit in [false, true] {
        for scheduler_kind in [
            TrainingSchedulerKind::Sequential,
            TrainingSchedulerKind::Parallel,
        ] {
            let mut fixture = fixture(refit, true);
            for dimension in &mut fixture.request.campaign.generation.dimensions {
                dimension.choices.truncate(1);
            }
            fixture.request.campaign.generation.max_variants = Some(1);
            fixture.request.options.scheduler.kind = scheduler_kind;
            fixture.request.options.scheduler.backend = (scheduler_kind
                == TrainingSchedulerKind::Parallel)
                .then_some(TrainingSchedulerBackend::Threads);
            fixture.request.options.scheduler.workers =
                if scheduler_kind == TrainingSchedulerKind::Parallel {
                    2
                } else {
                    1
                };
            fixture.request.options.resources.cpu_threads =
                fixture.request.options.scheduler.workers;
            rebuild(&mut fixture);
            assert_eq!(fixture.request.project().unwrap().plan.variants.len(), 1);
            let state = Arc::new(CallState::default());
            // A second execution would emit different scores and fail the
            // existing retained-report guard, as well as the exact call counts.
            *state.divergent_rerun.lock().unwrap() = true;
            *state.score_auxiliary.lock().unwrap() = true;
            let mut store = InMemoryArtifactStore::new();
            let outcome = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
            outcome.validate().unwrap();
            let calls = state.scoped_calls.lock().unwrap();
            assert!(outcome.variant_oof_averages.is_empty());
            assert!(serde_json::to_value(&outcome)
                .unwrap()
                .get("variant_oof_averages")
                .is_none());
            for producer in [node("transform:snv"), node("model:base")] {
                for fold in ["fold:0", "fold:1"] {
                    let fold_id = FoldId::new(fold).unwrap();
                    assert_eq!(
                        calls
                            .iter()
                            .filter(|(phase, node_id, actual_fold)| {
                                *phase == Phase::FitCv
                                    && *node_id == producer
                                    && actual_fold.as_ref() == Some(&fold_id)
                            })
                            .count(),
                        1
                    );
                }
                assert_eq!(
                    state.count(Phase::Refit, producer.as_str()),
                    usize::from(refit)
                );
                for fold in ["avg", "w_avg"] {
                    assert_eq!(
                        outcome
                            .oof_averages
                            .iter()
                            .filter(|average| {
                                average.predictions.producer_node == producer
                                    && average.predictions.fold_id.as_ref().unwrap().as_str()
                                        == fold
                            })
                            .count(),
                        1
                    );
                }
            }
            assert_eq!(calls.len(), 4 + 2 * usize::from(refit));
            assert_eq!(outcome.lineage.len(), calls.len());
            assert_eq!(outcome.selected_variant_id, fixture.preferred);
            assert_eq!(outcome.execution_bundle.selections.len(), 1);
            assert_eq!(outcome.data_identities, fixture.request.data_identities);
            assert_eq!(outcome.training_influence, fixture.influence);
            assert_eq!(
                outcome.execution_bundle.scores.as_ref(),
                Some(&outcome.score_set)
            );
            let report_scopes = outcome
                .score_set
                .reports
                .iter()
                .map(|report| {
                    (
                        report.producer_node.clone(),
                        report.producer_port.clone(),
                        report.partition.clone(),
                        report.fold_id.clone(),
                        report.variant_id.clone(),
                        report.level,
                    )
                })
                .collect::<BTreeSet<_>>();
            assert_eq!(report_scopes.len(), outcome.score_set.reports.len());
            assert_eq!(outcome.execution_bundle.prediction_caches.len(), 1);
            let caches = outcome.portable_prediction_caches.as_ref().unwrap();
            caches
                .validate_against_bundle(&outcome.execution_bundle)
                .unwrap();
            assert_eq!(caches.caches.len(), 1);
            validate_prediction_cache_payload_matches_record(
                &caches.caches[0],
                &outcome.execution_bundle.prediction_caches[0],
            )
            .unwrap();
            assert_eq!(store.len(), usize::from(refit));
            assert_eq!(
                outcome.execution_bundle.refit_artifacts.len(),
                usize::from(refit)
            );
            if refit {
                let package = outcome
                    .to_portable_predictor_package(
                        "predictor:singleton.retained",
                        FittedArtifactMode::AllowHostSidecar,
                        ArtifactLoadMode::HostSidecar,
                    )
                    .unwrap();
                package.validate().unwrap();
                assert_eq!(package.artifact_bindings.len(), 1);
                assert_eq!(package.output_bindings[0], outcome.outputs[0].binding);
                PortablePredictorPackage::from_json(&serde_json::to_string(&package).unwrap())
                    .unwrap();
            }
            assert_reloads(&outcome);
        }
    }
}

/// Three variants of one model: parameters or operators.
fn ranked_fixture(
    operator_choices: bool,
    requested_rank: Option<usize>,
    refit: bool,
) -> (Fixture, Vec<OperatorVariantModel>) {
    let mut fixture = fixture(refit, false);
    fixture.request.options.selection.requested_rank = requested_rank;
    let models = if operator_choices {
        let source: PipelineDslSpec = serde_json::from_value(serde_json::json!({
            "id": "ranked-operator-training",
            "metadata": {"by_source_source_order": ["nir"]},
            "steps": [
                {"kind": "transform", "id": "transform:snv",
                 "operator": {"class": "StandardNormalVariate"}},
                {"kind": "generator", "id": "generator:models", "mode": "or", "pick": 1,
                 "branches": [
                    {"id": "ridge", "steps": [{"kind": "model", "id": "model:ridge",
                        "operator": {"class": "Ridge"}, "metadata": {"source_index": 0}}]},
                    {"id": "pls", "steps": [{"kind": "model", "id": "model:pls",
                        "operator": {"class": "PLSRegression"}, "params": {"n_components": 8},
                        "metadata": {"source_index": 0}}]},
                    {"id": "forest", "steps": [{"kind": "model", "id": "model:forest",
                        "operator": {"class": "RandomForestRegressor"}, "metadata": {"source_index": 0}}]}
                 ]}
            ]
        }))
        .unwrap();
        let request = &mut fixture.request;
        let mut registry = ControllerRegistry::new();
        for manifest in &request.controller_manifests {
            registry.register(manifest.clone()).unwrap();
        }
        let compiled =
            compile_pipeline_dsl_with_generation_and_controller_registry(&source, &registry)
                .unwrap();
        request.graph = compiled.graph;
        request.graph.metadata.insert(
            "training_operator_source_dsl".into(),
            serde_json::to_value(&source).unwrap(),
        );
        request.campaign.shape_plans = compiled.shape_plans;
        request.campaign.generation = compiled.generation;
        let transform = request
            .graph
            .nodes
            .iter()
            .find(|node| node.kind == NodeKind::Transform)
            .unwrap();
        let mut bindings = request
            .campaign
            .data_bindings
            .remove(&node("model:base"))
            .unwrap();
        bindings[0].node_id = transform.id.clone();
        bindings[0].input_name = transform.ports.inputs[0].name.clone();
        let identity = &mut request.data_identities[0];
        identity.requirement_key =
            data_binding_requirement_key(&bindings[0].node_id, &bindings[0].input_name);
        identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
        request
            .campaign
            .data_bindings
            .insert(transform.id.clone(), bindings);
        request.options.selection_output_id = "output:source_0".into();
        request.options.outputs[0].output_id = "output:source_0".into();
        request.options.outputs[0].node_id = request
            .graph
            .nodes
            .iter()
            .find(|node| node.kind == NodeKind::Model)
            .unwrap()
            .id
            .clone();
        compile_operator_variant_models(&source).unwrap()
    } else {
        let choices = &mut fixture.request.campaign.generation.dimensions[0].choices;
        let mut third = choices[0].clone();
        third.label = "rf_deeper".into();
        third.value = serde_json::json!({"operator": "RandomForestRegressor", "depth": 3});
        choices.push(third);
        for (index, choice) in choices.iter_mut().enumerate() {
            choice.param_overrides[0].params = BTreeMap::from([
                ("n_estimators".into(), serde_json::json!(12 + index)),
                ("max_depth".into(), serde_json::json!(2 + index)),
            ]);
        }
        Vec::new()
    };
    rebuild(&mut fixture);
    (fixture, models)
}

#[test]
fn ranked_training_retains_parameter_and_operator_cv_without_reexecuting_candidates() {
    for operator_choices in [false, true] {
        for requested_rank in [None, Some(2)] {
            for refit in [false, true] {
                let (fixture, models) = ranked_fixture(operator_choices, requested_rank, refit);
                let plan = fixture.request.project().unwrap().plan;
                assert_eq!(plan.variants.len(), 3);
                let selected = &plan.variants[requested_rank.unwrap_or(1) - 1].variant_id;
                let state = Arc::new(CallState {
                    operator_model_nodes: fixture
                        .request
                        .graph
                        .nodes
                        .iter()
                        .filter(|node| node.kind == NodeKind::Model)
                        .map(|node| node.id.clone())
                        .collect(),
                    ranked_values: plan
                        .variants
                        .iter()
                        .zip([0.0, 1.0, 2.0])
                        .map(|(variant, value)| (variant.variant_id.clone(), value))
                        .collect(),
                    ..CallState::default()
                });
                let mut expected = BTreeMap::new();
                for variant in &plan.variants {
                    let candidate = if operator_choices {
                        pruned_plan_for_operator_models(&plan, &models, variant).unwrap()
                    } else {
                        plan.clone()
                    };
                    assert_eq!(candidate.node_plans.len(), 2);
                    for node_id in candidate.node_plans.keys() {
                        for fold in ["fold:0", "fold:1"] {
                            expected.insert(
                                (
                                    Phase::FitCv,
                                    variant.variant_id.clone(),
                                    node_id.clone(),
                                    Some(FoldId::new(fold).unwrap()),
                                ),
                                1,
                            );
                        }
                        if refit && &variant.variant_id == selected {
                            expected.insert(
                                (
                                    Phase::Refit,
                                    variant.variant_id.clone(),
                                    node_id.clone(),
                                    None,
                                ),
                                1,
                            );
                        }
                    }
                }

                let mut store = InMemoryArtifactStore::new();
                let outcome =
                    run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
                assert_eq!(
                    *state.ranked_calls.lock().unwrap(),
                    expected,
                    "operator_choices={operator_choices}, rank={requested_rank:?}, refit={refit}"
                );
                outcome.validate().unwrap();
                assert_eq!(&outcome.selected_variant_id, selected);
                let decision = &outcome.execution_bundle.selections["selection:rmse"];
                assert_eq!(decision.requested_rank, requested_rank);
                assert_eq!(decision.ranked_candidates.len(), 3);
                for (ranked, variant) in decision.ranked_candidates.iter().zip(&plan.variants) {
                    assert_eq!(ranked.candidate_id, variant.variant_id.as_str());
                    assert_eq!(ranked.score, state.ranked_values[&variant.variant_id]);
                }

                assert_eq!(outcome.variant_oof_averages.len(), 2);
                for variant in &plan.variants {
                    let averages = if &variant.variant_id == selected {
                        &outcome.oof_averages
                    } else {
                        &outcome
                            .variant_oof_averages
                            .iter()
                            .find(|entry| entry.variant_id == variant.variant_id)
                            .unwrap()
                            .oof_averages
                    };
                    assert_eq!(averages.len(), 2);
                    for average in averages {
                        assert_eq!(
                            average.predictions.unit_ids,
                            (1..=4)
                                .map(|index| PredictionUnitId::Sample(sample(&format!(
                                    "sample:{index}"
                                ))))
                                .collect::<Vec<_>>()
                        );
                        assert_eq!(
                            average.predictions.values,
                            vec![vec![state.ranked_values[&variant.variant_id]]; 4]
                        );
                    }
                }
                assert_eq!(
                    outcome
                        .lineage
                        .iter()
                        .map(|record| {
                            assert_eq!(record.variant_id.as_ref(), Some(selected));
                            (record.phase, record.node_id.clone(), record.fold_id.clone())
                        })
                        .collect::<BTreeSet<_>>(),
                    expected
                        .keys()
                        .filter(|(_, variant, _, _)| variant == selected)
                        .map(|(phase, _, node_id, fold)| (*phase, node_id.clone(), fold.clone()))
                        .collect()
                );
                assert_eq!(outcome.lineage.len(), 4 + 2 * usize::from(refit));
                assert_eq!(outcome.outputs.len(), 1);
                assert!(!outcome.outputs[0].predictions.is_empty());
                assert_eq!(
                    outcome.execution_bundle.refit_artifacts.len(),
                    usize::from(refit)
                );
                assert_eq!(store.len(), usize::from(refit));
            }
        }
    }
}

/// The errors of the variants are 0, 1 and 2. The first one fails in the second
/// fold, so the second one is the best.
#[test]
fn native_training_records_a_failed_variant_and_ranks_the_others() {
    for operator_choices in [false, true] {
        let (fixture, _) = ranked_fixture(operator_choices, None, true);
        let plan = fixture.request.project().unwrap().plan;
        let models = fixture.request.graph.nodes.iter();
        let models = models
            .filter(|node| node.kind == NodeKind::Model)
            .map(|node| node.id.clone())
            .collect::<BTreeSet<_>>();
        let state = |failing: usize| {
            let ids = plan.variants.iter().map(|variant| &variant.variant_id);
            let places = |id: &VariantId| {
                let id = id.clone();
                models.iter().map(move |node| (id.clone(), node.clone()))
            };
            Arc::new(CallState {
                operator_model_nodes: models.clone(),
                ranked_values: ids.clone().cloned().zip([0.0, 1.0, 2.0]).collect(),
                failing: ids.take(failing).flat_map(places).collect(),
                ..CallState::default()
            })
        };
        let mut store = InMemoryArtifactStore::new();
        let outcome = run(&fixture, state(1), &provider(&fixture), &mut store).unwrap();
        let failed = &outcome.score_set.failed_variants;
        assert_eq!(failed.len(), 1);
        assert_eq!(failed[0].variant_id, plan.variants[0].variant_id);
        assert_eq!(failed[0].choices, plan.variants[0].choices);
        assert_eq!(failed[0].error, "ValueError: no fit, fold 1");
        assert_eq!(outcome.warnings.len(), 1);
        let warning = &outcome.warnings[0];
        assert!(
            warning.starts_with("1 of 3 variants failed and is not in the comparison: ")
                && warning.ends_with(
                    " (ValueError: no fit, fold 1). The best variant is chosen among the 2 that worked."
                ),
            "{warning}"
        );
        assert_eq!(outcome.selected_variant_id, plan.variants[1].variant_id);

        // One record for each variant, in the order of the plan.
        let records = &outcome.variant_records;
        let ids = records.iter().map(|record| &record.variant_id);
        assert!(ids.eq(plan.variants.iter().map(|variant| &variant.variant_id)));
        let status = records.iter().map(|record| record.status);
        assert_eq!(
            status.collect::<Vec<_>>(),
            [
                VariantStatus::Failed,
                VariantStatus::Scored,
                VariantStatus::Scored
            ]
        );
        assert!(records.iter().all(|record| record.elapsed_ns > Some(0)));
        let folds = records.iter().map(|record| record.failed_fold.as_ref());
        let folds = folds.map(|fold| fold.map(FoldId::as_str));
        assert_eq!(folds.collect::<Vec<_>>(), [Some("fold:1"), None, None]);
        // The warning and the record say the same.
        let choices = records[0].choices.iter().map(ToString::to_string);
        let choices = choices.collect::<Vec<_>>().join(", ");
        assert!(
            warning.contains(&format!(": {choices} (ValueError")),
            "{warning}"
        );
        if operator_choices {
            assert_eq!(
                serde_json::to_value(&records[1].choices).unwrap(),
                serde_json::json!([{"operator": "PLSRegression", "params": {"n_components": 8}}])
            );
        }
        let mut other = outcome.clone();
        other.variant_records[1].elapsed_ns = Some(1);
        assert_eq!(other, outcome);
        assert_eq!(
            other.compute_fingerprint().unwrap(),
            outcome.outcome_fingerprint
        );
        other.variant_records.clear();
        assert_eq!(
            other.compute_fingerprint().unwrap(),
            outcome.outcome_fingerprint
        );

        let decision = &outcome.execution_bundle.selections["selection:rmse"];
        let scores = decision.ranked_candidates.iter().map(|ranked| ranked.score);
        assert_eq!(scores.collect::<Vec<_>>(), [1.0, 2.0]);
        assert_eq!(outcome.variant_oof_averages.len(), 1);
        assert_eq!(
            outcome.variant_oof_averages[0].variant_id,
            plan.variants[2].variant_id
        );
        let json = serde_json::to_string(&outcome).unwrap();
        let read: TrainingOutcome = serde_json::from_str(&json).unwrap();
        read.validate().unwrap();
        assert_eq!(serde_json::to_string(&read).unwrap(), json);

        // A failed variant cannot be the selected one.
        let mut bundle = outcome.execution_bundle.clone();
        bundle.scores = Some(outcome.score_set.clone());
        bundle.validate().unwrap();
        bundle.selected_variant_id = Some(plan.variants[0].variant_id.clone());
        let error = bundle.validate().unwrap_err().to_string();
        assert!(error.contains("selects a failed variant"), "{error}");

        let mut store = InMemoryArtifactStore::new();
        let error = run(&fixture, state(3), &provider(&fixture), &mut store).unwrap_err();
        assert_eq!(error.code(), "operator_failure");
        let first = plan.variants[0].variant_id.as_str();
        assert!(error.to_string().contains(first), "{error}");
    }
}

/// Without one of its members the final model would have other columns.
#[test]
fn a_stack_is_left_out_when_one_of_its_members_fails() {
    let fixture = fixture(true, true);
    let state = Arc::new(CallState {
        failing: BTreeSet::from([(fixture.preferred.clone(), node("transform:snv"))]),
        ..CallState::default()
    });
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
    outcome.validate().unwrap();
    assert_eq!(outcome.score_set.failed_variants.len(), 1);
    assert_eq!(
        outcome.score_set.failed_variants[0].variant_id,
        fixture.preferred
    );
    assert_ne!(outcome.selected_variant_id, fixture.preferred);
    for block in &outcome.variant_oof_averages {
        assert_ne!(block.variant_id, fixture.preferred);
    }
    // The final model of the failed stack never saw the second fold.
    let calls = state.ranked_calls.lock().unwrap();
    let second = FoldId::new("fold:1").unwrap();
    assert!(!calls.contains_key(&(
        Phase::FitCv,
        fixture.preferred.clone(),
        node("model:base"),
        Some(second)
    )));
}

#[test]
fn native_training_refit_and_no_refit_are_deterministic_and_auditable() {
    let refit = fixture(true, false);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&refit, state.clone(), &provider(&refit), &mut store).unwrap();
    assert_eq!(
        refit.request.options.outputs[0].prediction_kind,
        PredictionKind::RegressionPoint
    );
    assert_eq!(outcome.selected_variant_id, refit.preferred);
    assert_eq!(
        outcome.execution_bundle.selections["selection:rmse"]
            .selected_score
            .to_bits(),
        0.0_f64.to_bits()
    );
    let variants = refit.request.project().unwrap().plan.variants;
    let expected_scopes = variants
        .iter()
        .flat_map(|variant| {
            ["fold:0", "fold:1", "avg", "w_avg"]
                .into_iter()
                .map(move |fold| (variant.variant_id.clone(), fold))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        outcome
            .score_set
            .reports
            .iter()
            .map(|report| {
                assert!(report.target_domain.is_none());
                assert_eq!(report.producer_node, node("model:base"));
                assert_eq!(report.producer_port.as_deref(), Some("oof"));
                assert_eq!(report.partition, PredictionPartition::Validation);
                assert_eq!(report.level, PredictionLevel::Sample);
                assert_eq!(report.target_names, ["protein"]);
                // Every true value is zero, so no report has an R2.
                assert!(report.undefined_metrics.contains_key("r2"));
                let expected = [
                    "mae",
                    "mae:protein",
                    "mse",
                    "mse:protein",
                    "rmse",
                    "rmse:protein",
                ];
                assert_eq!(
                    report
                        .metrics
                        .keys()
                        .map(String::as_str)
                        .collect::<Vec<_>>(),
                    expected
                );
                let expected_rmse: f64 = if report.variant_id.as_ref() == Some(&refit.preferred) {
                    0.0
                } else {
                    5.0
                };
                assert_eq!(report.metrics["rmse"].to_bits(), expected_rmse.to_bits());
                assert_eq!(
                    report.metrics["rmse:protein"].to_bits(),
                    expected_rmse.to_bits()
                );
                let fold = report.fold_id.as_ref().unwrap().as_str();
                assert_eq!(
                    report.row_count,
                    if matches!(fold, "avg" | "w_avg") {
                        4
                    } else {
                        2
                    }
                );
                (report.variant_id.clone().unwrap(), fold)
            })
            .collect::<Vec<_>>(),
        expected_scopes
    );
    outcome.validate().unwrap();
    let reference = outcome.to_reference().unwrap();
    assert_eq!(
        reference.training_request_fingerprint,
        refit.request.request_fingerprint
    );
    assert_eq!(
        reference.data_identities_fingerprint,
        outcome.data_identities_fingerprint().unwrap()
    );
    assert_eq!(
        reference.execution_bundle_fingerprint,
        outcome.execution_bundle_fingerprint().unwrap()
    );
    assert_eq!(outcome.refit.status, TrainingRefitStatus::Completed);
    assert!(!outcome.oof_averages.is_empty());
    assert!(outcome.oof_averages.iter().any(|average| average
        .predictions
        .fold_id
        .as_ref()
        .unwrap()
        .as_str()
        == "avg"));
    assert!(outcome.oof_averages.iter().any(|average| average
        .predictions
        .fold_id
        .as_ref()
        .unwrap()
        .as_str()
        == "w_avg"));
    for average in &outcome.oof_averages {
        assert_eq!(
            average.predictions.partition,
            PredictionPartition::Validation
        );
        assert!(matches!(
            average.predictions.fold_id.as_ref().unwrap().as_str(),
            "avg" | "w_avg"
        ));
        assert_eq!(average.predictions.unit_ids, average.y_true.unit_ids);
        assert_eq!(
            average.predictions.values.len(),
            average.y_true.values.len()
        );
    }
    assert_reloads(&outcome);
    assert_eq!(outcome.variant_oof_averages.len(), 1);
    let loser = &outcome.variant_oof_averages[0];
    assert_ne!(loser.variant_id, outcome.selected_variant_id);
    assert!(loser.oof_averages.iter().any(|average| average
        .predictions
        .fold_id
        .as_ref()
        .unwrap()
        .as_str()
        == "avg"));
    assert!(loser.oof_averages.iter().any(|average| average
        .predictions
        .fold_id
        .as_ref()
        .unwrap()
        .as_str()
        == "w_avg"));
    assert_ne!(loser.oof_averages, outcome.oof_averages);
    let mut forged_loser = outcome.clone();
    forged_loser.variant_oof_averages[0].oof_averages[0]
        .predictions
        .values[0][0] += 1.0;
    resign_outcome(&mut forged_loser);
    assert!(forged_loser.validate().is_err());
    let mut aliased_loser = outcome.clone();
    aliased_loser.variant_oof_averages[0].variant_id = outcome.selected_variant_id.clone();
    resign_outcome(&mut aliased_loser);
    assert!(aliased_loser.validate().is_err());
    let mut duplicate_loser = outcome.clone();
    duplicate_loser.variant_oof_averages.push(loser.clone());
    resign_outcome(&mut duplicate_loser);
    assert!(duplicate_loser.validate().is_err());
    let mut foreign_loser = outcome.clone();
    foreign_loser.variant_oof_averages[0].variant_id = VariantId::new("variant:foreign").unwrap();
    resign_outcome(&mut foreign_loser);
    assert!(foreign_loser.validate().is_err());
    let mut forged_average = outcome.clone();
    forged_average.oof_averages[0].predictions.values[0][0] += 1.0;
    resign_outcome(&mut forged_average);
    assert!(forged_average
        .validate()
        .unwrap_err()
        .to_string()
        .contains("OOF average values disagree with selected score report"));
    // A completed refit whose closure supports PREDICT (but not EXPLAIN) and whose
    // only state-retaining node (model:base) has its retained artifact advertises
    // exactly [PREDICT] and never re-advertises REFIT.
    assert_eq!(outcome.replayable_phases, vec![Phase::Predict]);
    assert_eq!(
        outcome.outputs[0].binding.prediction_source,
        PredictionSource::FinalRefit
    );
    assert_eq!(outcome.execution_bundle.selections.len(), 1);
    assert_eq!(outcome.execution_bundle.refit_artifacts.len(), 1);
    assert_eq!(store.len(), 1);
    assert_eq!(state.count(Phase::FitCv, "model:base"), 4);
    assert_eq!(state.count(Phase::FitCv, "transform:snv"), 4);
    assert_eq!(state.count(Phase::Refit, "model:base"), 1);
    assert_eq!(state.count(Phase::Refit, "transform:snv"), 1);
    assert_eq!(outcome.parameter_patches.len(), 1);
    assert_eq!(
        outcome.effective_plan.node_plans[&node("model:base")].params["n_estimators"],
        outcome.parameter_patches[0].value
    );

    let no_refit = fixture(false, false);
    let no_refit_state = Arc::new(CallState::default());
    let mut no_refit_store = InMemoryArtifactStore::new();
    let first = run(
        &no_refit,
        no_refit_state.clone(),
        &provider(&no_refit),
        &mut no_refit_store,
    )
    .unwrap();
    let mut second_store = InMemoryArtifactStore::new();
    let second = run(
        &no_refit,
        Arc::new(CallState::default()),
        &provider(&no_refit),
        &mut second_store,
    )
    .unwrap();
    assert_eq!(first, second);
    assert_eq!(first.refit.status, TrainingRefitStatus::Skipped);
    assert_eq!(
        first.outputs[0].binding.prediction_source,
        PredictionSource::CvEnsemble
    );
    assert_eq!(first.replayable_phases, vec![Phase::Refit]);
    assert!(no_refit_store.is_empty());
    assert_eq!(no_refit_state.count(Phase::Refit, "model:base"), 0);
}

fn fit_patch_fixture(path: &str) -> Fixture {
    let mut fixture = fixture(true, false);
    fixture.request.parameter_patches = vec![ParameterPatch {
        schema_version: PARAMETER_PATCH_SCHEMA_VERSION,
        node_id: node("model:base"),
        namespace: ParameterNamespace::Fit,
        path: vec![path.into()],
        value: serde_json::json!(17),
    }];
    fixture.request.patch_policies = vec![NodePatchPolicy {
        node_id: node("model:base"),
        allowed_namespaces: [ParameterNamespace::Fit].into_iter().collect(),
    }];
    rebuild(&mut fixture);
    fixture
}

#[test]
fn fit_patch_without_consuming_controller_is_refused() {
    let fixture = fit_patch_fixture("unrecognized");
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let provider = provider(&fixture);
    let error = run(&fixture, state.clone(), &provider, &mut store).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("does not expose Fit parameter patches"),
        "{error}"
    );
    assert_eq!(provider.next_handle.load(Ordering::SeqCst), 0);
    assert_eq!(state.total(), 0);
}

#[test]
fn fit_patch_consumed_by_controller_is_admitted() {
    let fixture = fit_patch_fixture("fit_bias");
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
    let observations = state.observed_model_patch_values.lock().unwrap();
    assert!(!observations.is_empty());
    assert!(observations
        .iter()
        .all(|value| value.as_ref() == Some(&serde_json::json!(17))));
    assert!(outcome
        .parameter_patches
        .contains(&fixture.request.parameter_patches[0]));
    outcome.validate().unwrap();
}

#[path = "support/depth_tuner.rs"]
mod depth_tuner;

fn depth_fixture() -> Fixture {
    let mut fixture = fixture(true, false);
    fixture
        .request
        .graph
        .nodes
        .retain(|node| node.kind == NodeKind::Model);
    fixture.request.graph.edges.clear();
    fixture.request.campaign.shape_plans.clear();
    add_stub_hpo(&mut fixture);
    fixture
}

fn depth_fold_fixture() -> Fixture {
    let mut fixture = depth_fixture();
    let outer = fixture.request.project().unwrap().plan.fold_set.unwrap();
    let spec = NestedCvSpec::KFold(KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: None,
    });
    let inner = outer
        .folds
        .iter()
        .map(|fold| {
            (
                fold.fold_id.clone(),
                outer.nested_fold_set(&spec, fold).unwrap(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let mut refit = KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: None,
    }
    .split("refit.inner", &outer.sample_ids)
    .unwrap();
    for fold in &mut refit.folds {
        fold.fold_id = FoldId::new(format!("refit.inner.{}", fold.fold_id)).unwrap();
    }
    let operation = native_hpo_descriptor_mut(&mut fixture);
    operation["schema_version"] = serde_json::json!(3);
    operation["trials"] = serde_json::json!(1);
    operation["scope"] = serde_json::json!("fold");
    operation["inner_fold_sets"] = serde_json::to_value(inner).unwrap();
    operation["refit_inner_fold_set"] = serde_json::to_value(refit).unwrap();
    rebuild(&mut fixture);
    fixture
}

/// Trials 1 and 2 have the same parameters, trial 3 has others, and all three
/// have the same score.
#[test]
fn a_native_search_with_tied_trials_selects_the_earliest() {
    let mut fixture = depth_fixture();
    native_hpo_descriptor_mut(&mut fixture)["trials"] = serde_json::json!(3);
    rebuild(&mut fixture);
    let mut provider = provider(&fixture);
    provider.numeric_enabled = true;
    let outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider,
        &mut InMemoryArtifactStore::new(),
    )
    .unwrap();
    let state = outcome.native_hpo_resume_state.unwrap();
    let score = state.incumbent.score;
    assert_eq!(state.completed_reports.len(), 3);
    assert!(state.completed_reports.iter().all(|r| r.score == score));
    assert_eq!(state.incumbent.trial_id, 1);
    assert_eq!(outcome.selected_variant_id.as_str(), "hpo:trial:1");
    // A score that differs from the evidence of its trial is still refused.
    let mut drifted = state;
    drifted.incumbent.score = f64::from_bits(score.to_bits() + 1);
    let error = drifted.validate().unwrap_err().to_string();
    assert!(
        error.contains("does not exactly match its completed report"),
        "{error}"
    );
}

#[test]
fn native_fold_hpo_round_trips_declared_integer_depth() {
    let fixture = depth_fold_fixture();
    let mut provider = provider(&fixture);
    provider.numeric_enabled = true;
    let calls = Arc::new(CallState::default());
    let raw = &fixture.request.campaign.metadata["native_hpo_operation"];
    let inner: BTreeMap<FoldId, NestedFoldSet> =
        serde_json::from_value(raw["inner_fold_sets"].clone()).unwrap();
    let refit: FoldSet = serde_json::from_value(raw["refit_inner_fold_set"].clone()).unwrap();
    for folds in inner
        .values()
        .map(|nested| &nested.inner_fold_set)
        .chain([&refit])
    {
        for fold in &folds.folds {
            calls
                .scoped_validation_samples
                .lock()
                .unwrap()
                .insert(fold.fold_id.clone(), fold.validation_sample_ids.clone());
        }
    }
    let outcome = run(
        &fixture,
        calls,
        &provider,
        &mut InMemoryArtifactStore::new(),
    )
    .unwrap();
    let state = outcome.native_fold_hpo_state.unwrap();
    let restored: NativeFoldHpoState =
        serde_json::from_str(&serde_json::to_string(&state).unwrap()).unwrap();
    restored
        .validate_against_plan(&outcome.effective_plan)
        .unwrap();
    assert_eq!(restored, state);
    for scope in restored.outer_scopes.iter().chain([&restored.refit_scope]) {
        assert_eq!(scope.winner_params["depth"].as_i64(), Some(6));
    }
    for (value, kind) in [
        (10.0, HpoNativeParameterKind::Int),
        (5.0, HpoNativeParameterKind::Int),
        (6.0, HpoNativeParameterKind::Float),
    ] {
        let mut bad = restored.clone();
        let parameter = bad.refit_scope.resume_state.terminal_trials[0]
            .trial
            .parameters
            .get_mut("depth")
            .unwrap();
        parameter.value = value;
        parameter.native_kind = Some(kind);
        assert!(bad
            .validate()
            .unwrap_err()
            .to_string()
            .contains("declared dimension"));
    }
    let mut bad = restored;
    bad.refit_scope
        .winner_params
        .insert("extra".into(), serde_json::json!(1));
    assert!(bad.validate().is_err());
}

#[test]
fn native_fold_hpo_explicit_folds_refuse_leak_group_drift_and_identity_collisions() {
    let mut fixture = depth_fold_fixture();
    // Model sorted JSON from a host before projecting the request.
    let mut wire = serde_json::to_value(&fixture.request).unwrap();
    wire.sort_all_objects();
    fixture.request = serde_json::from_value(wire).unwrap();
    rebuild(&mut fixture);
    let plan = fixture.request.project().unwrap().plan;
    let raw = &plan.campaign.metadata["native_hpo_operation"];
    let inner: BTreeMap<FoldId, NestedFoldSet> =
        serde_json::from_value(raw["inner_fold_sets"].clone()).unwrap();
    let refit: FoldSet = serde_json::from_value(raw["refit_inner_fold_set"].clone()).unwrap();
    validate_native_fold_hpo_folds(&plan, &inner, &refit).unwrap();
    let mut leaking = inner.clone();
    // Keep the inner split valid in isolation, but substitute a held-out row.
    let outer = &plan.fold_set.as_ref().unwrap().folds[0];
    let nested = leaking.get_mut(&outer.fold_id).unwrap();
    let mut ids = outer.train_sample_ids.clone();
    ids[0] = outer.validation_sample_ids[0].clone();
    let mut replacement = KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: None,
    }
    .split("leaking", &ids)
    .unwrap();
    for (fold, original) in replacement
        .folds
        .iter_mut()
        .zip(&nested.inner_fold_set.folds)
    {
        fold.fold_id = original.fold_id.clone();
    }
    replacement.validate().unwrap();
    nested.inner_fold_set = replacement;
    assert!(validate_native_fold_hpo_folds(&plan, &leaking, &refit).is_err());
    let mut collision = inner.clone();
    let existing = collision.values().next().unwrap().inner_fold_set.folds[0]
        .fold_id
        .clone();
    collision.values_mut().nth(1).unwrap().inner_fold_set.folds[0].fold_id = existing;
    assert!(validate_native_fold_hpo_folds(&plan, &collision, &refit).is_err());
    let mut grouped = plan.clone();
    let root = grouped.fold_set.as_mut().unwrap();
    root.sample_groups = root
        .sample_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.clone(), GroupId::new(format!("group:{i}")).unwrap()))
        .collect();
    assert!(validate_native_fold_hpo_folds(&grouped, &inner, &refit).is_err());
    let first = inner.values().next().unwrap();
    let scope_id = native_fold_hpo_scope_id(
        raw["operation_id"].as_str().unwrap(),
        Some(&first.parent_outer_fold_id),
    );
    let scoped = native_fold_hpo_study_plan(&plan, &scope_id, &first.inner_fold_set).unwrap();
    scoped.validate().unwrap();
    let mut wire = serde_json::to_value(&scoped).unwrap();
    wire.sort_all_objects();
    let restored: ExecutionPlan = serde_json::from_value(wire).unwrap();
    restored.validate().unwrap();
    assert_eq!(restored.campaign_fingerprint, scoped.campaign_fingerprint);
    assert_eq!(scoped.fold_set.as_deref(), Some(&first.inner_fold_set));
    assert_ne!(scoped.campaign_fingerprint, plan.campaign_fingerprint);
}

#[test]
fn native_hpo_requires_controller_admission() {
    for (controller, expected) in [
        ("controller:model.mock", "does not implement native HPO"),
        ("controller:absent", "is not registered"),
    ] {
        let mut fixture = fixture(true, false);
        fixture.request.campaign.metadata.insert("native_hpo_operation".into(), serde_json::json!({
            "operation_id":"hpo:stub", "study":{
                "controller_id":controller,"study_id":"study:example","backend_abi":"example-v1",
                "search_space":{"parameters":[{"kind":"int","name":"bias","low":1,"high":2,"step":1,"log":false}]},
                "optimizer":{"sampler":"random","pruner":"none","direction":"minimize",
                    "metric":"rmse","seed":7,"n_startup_trials":0,"max_resource":0,"reduction_factor":0}
            },
            "trials":2, "target_node_id":"model:base","parameter_paths":{"bias":"bias"}
        }));
        rebuild(&mut fixture);
        let state = Arc::new(CallState::default());
        let provider = provider(&fixture);
        let mut store = InMemoryArtifactStore::new();
        let error = run(&fixture, state.clone(), &provider, &mut store).unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert_eq!(provider.next_handle.load(Ordering::SeqCst), 0);
        assert_eq!(state.total(), 0);
        assert!(store.is_empty());
    }
}

#[test]
fn native_hpo_refuses_legacy_free_resume_fields() {
    let mut fixture = fixture(true, false);
    add_stub_hpo(&mut fixture);
    let descriptor = native_hpo_descriptor_mut(&mut fixture)
        .as_object_mut()
        .unwrap();
    descriptor.insert("resume_checkpoint".to_string(), serde_json::Value::Null);
    rebuild(&mut fixture);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();

    let error = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap_err();

    assert!(
        error
            .to_string()
            .contains("unknown field `resume_checkpoint`"),
        "unexpected error: {error}"
    );
    assert_eq!(state.total(), 0);
    assert!(store.is_empty());
}

#[test]
fn native_training_refuses_native_hpo_before_provider_data_work() {
    let mut fixture = fixture(true, false);
    add_stub_hpo(&mut fixture);
    let state = Arc::new(CallState::default());
    let provider = provider(&fixture);
    let mut store = InMemoryArtifactStore::new();
    let error = run(&fixture, state.clone(), &provider, &mut store).unwrap_err();

    assert!(error.to_string().contains("does not implement native HPO"));
    assert_eq!(provider.next_handle.load(Ordering::SeqCst), 0);
    assert_eq!(state.total(), 0);
    assert!(store.is_empty());
}

/// The names of the classes go from the request to the model file and to its answers.
#[test]
fn class_names_survive_training_export_and_replay() {
    let names = vec![vec!["Avoine".to_string(), "bl\u{e9} dur".to_string()]];
    let mut fixture = fixture(true, false);
    fixture.request.options.outputs[0].prediction_kind = PredictionKind::ClassLabel;
    fixture.request.options.outputs[0].class_labels = names.clone();
    fixture.request.options.selection.metric = SelectionMetric {
        name: "accuracy".into(),
        objective: MetricObjective::Maximize,
    };
    rebuild(&mut fixture);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let source = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
    assert_eq!(source.outputs[0].binding.class_labels, names);

    let package = source
        .to_portable_predictor_package(
            "package:names",
            FittedArtifactMode::AllowHostSidecar,
            ArtifactLoadMode::HostSidecar,
        )
        .unwrap();
    let text = serde_json::to_string(&package).unwrap();
    let package = PortablePredictorPackage::from_json(&text).unwrap();
    assert_eq!(package.output_bindings[0].class_labels, names);

    let replay = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &replay_request(&source, Phase::Predict),
        outcome_id: "replay:names.outcome".to_string(),
        run_id: RunId::new("run:names.predict").unwrap(),
        controllers: &controllers(&fixture, state, true),
        data_provider: &current_replay_provider(&fixture),
        artifact_store: &store,
        data_envelopes: &replay_envelopes_for_fixture(&source, &fixture),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .unwrap();
    assert_eq!(replay.outputs[0].binding.class_labels, names);
}

#[test]
fn attached_training_replay_predict_rebinds_current_cohort_without_mutating_source() {
    let mut fixture = fixture(true, false);
    add_model_probability_port(&mut fixture);
    let state = Arc::new(CallState {
        predict_class_decisions: true,
        ..Default::default()
    });
    *state.emit_explicit_model_ports.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    let source = run(&fixture, state.clone(), &provider(&fixture), &mut store)
        .expect("source training outcome");
    assert!(source.replayable_phases.contains(&Phase::Predict));
    let source_fingerprint = source.outcome_fingerprint.clone();
    let source_bundle_relation = source.execution_bundle.data_requirements[0]
        .relation_fingerprint
        .clone();

    let current_relation = current_replay_relations(&fixture).fingerprint().unwrap();
    let envelopes = replay_envelopes_for_fixture(&source, &fixture);
    let request = replay_request(&source, Phase::Predict);
    let controllers = controllers(&fixture, state.clone(), true);

    let replay = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &request,
        outcome_id: "replay:attached.predict.outcome".to_string(),
        run_id: RunId::new("run:attached.predict").unwrap(),
        controllers: &controllers,
        data_provider: &current_replay_provider(&fixture),
        artifact_store: &store,
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::from([("attached".to_string(), serde_json::json!(true))]),
    })
    .expect("attached replay");

    assert_eq!(source.outcome_fingerprint, source_fingerprint);
    assert_eq!(
        source.execution_bundle.data_requirements[0].relation_fingerprint,
        source_bundle_relation
    );
    assert_eq!(replay.phase, Phase::Predict);
    assert_eq!(
        replay.source_training_outcome,
        source.to_reference().unwrap()
    );
    assert_eq!(
        replay.replay_request_fingerprint,
        request.request_fingerprint
    );
    assert_eq!(replay.outputs.len(), request.output_binding_ids.len());
    assert!(replay.explanations.is_empty());
    assert!(replay
        .input_data_identities
        .iter()
        .all(|identity| identity.relation_fingerprint == current_relation));
    assert!(replay.outputs.iter().all(|output| {
        output.schema_version == BOUND_TRAINING_OUTPUT_SCHEMA_VERSION
            && !output.predictions.is_empty()
            && output.predictions.iter().all(|block| {
                block.partition == PredictionPartition::Final
                    && block.fold_id.is_none()
                    && block.producer_port.as_deref() == Some(output.binding.port_name.as_str())
            })
    }));
    assert_eq!(
        replay.prediction_block_count,
        replay
            .outputs
            .iter()
            .map(|output| output.predictions.len())
            .sum::<usize>()
    );
    let [probabilities] = replay.classification_probabilities.as_slice() else {
        panic!("one class probability block for the one bound prediction");
    };
    assert_eq!(
        probabilities.sample_ids,
        replay.outputs[0].predictions[0].sample_ids
    );
    assert_eq!(probabilities.class_labels, vec![0.0, 5.0]);
    assert!(probabilities.values.iter().all(|row| row == vec![0.7, 0.3]));
    let reloaded =
        TrainingReplayOutcome::from_json(&serde_json::to_string(&replay).unwrap()).unwrap();
    assert_eq!(reloaded, replay);
    let refusal = |change: &dyn Fn(&mut TrainingReplayOutcome)| {
        let mut changed = replay.clone();
        change(&mut changed);
        resign_replay_outcome(&mut changed);
        changed.validate().unwrap_err().to_string()
    };
    assert!(
        refusal(&|changed| changed.classification_probabilities[0].sample_ids.reverse())
            .contains("no matching prediction block")
    );
    assert!(
        refusal(&|changed| changed.classification_probabilities[0].class_labels[0] = 1.0)
            .contains("outside its probability columns")
    );
    assert!(refusal(&|changed| {
        let twice = changed.classification_probabilities[0].clone();
        changed.classification_probabilities.push(twice);
    })
    .contains("twice"));
    assert!(state.count(Phase::Predict, "model:base") > 0);
}

#[test]
fn native_calibration_refuses_training_cohort_reuse() {
    let fixture = fixture(true, false);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let mut source = run(&fixture, state.clone(), &provider(&fixture), &mut store)
        .expect("source training outcome");
    let envelopes = replay_envelopes_with_relations(&source, &fixture.relations);
    let request = replay_request(&source, Phase::Predict);
    let controllers = controllers(&fixture, state.clone(), true);
    let replay = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &request,
        outcome_id: "replay:calibration.input".to_string(),
        run_id: RunId::new("run:calibration.input").unwrap(),
        controllers: &controllers,
        data_provider: &provider(&fixture),
        artifact_store: &store,
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("calibration replay");
    let point = &replay.outputs[0].predictions[0];
    let mut cohort = ConformalCalibrationCohort {
        role: "calibration".to_string(),
        physical_sample_ids: point.sample_ids.clone(),
        origin_sample_ids: Vec::new(),
        target_names: replay.outputs[0].binding.target_names.clone(),
        unnamed_samples: 0,
        manifest_fingerprint: String::new(),
    };
    cohort.manifest_fingerprint = cohort.compute_fingerprint().unwrap();
    let mut context = ConformalCalibrationContext {
        predictor_binding_fingerprint: replay.outputs[0].binding.binding_fingerprint.clone(),
        source_training_outcome_fingerprint: source.outcome_fingerprint.clone(),
        calibration_replay_outcome_fingerprint: replay.outcome_fingerprint.clone(),
        data_identities_fingerprint: source.data_identities_fingerprint().unwrap(),
        fold_set_fingerprint: dag_ml_core::fold::fold_set_fingerprint(
            source.effective_plan.fold_set.as_ref().unwrap(),
        )
        .unwrap(),
        training_influence_fingerprint: source.training_influence.manifest_fingerprint.clone(),
        relation_fingerprint: source.training_influence.relation_fingerprint.clone(),
        calibration_cohort: cohort,
        context_fingerprint: String::new(),
    };
    context.context_fingerprint = context.compute_fingerprint().unwrap();
    let error = calibrate_attached_training_replay(
        &mut source,
        &replay,
        replay.outputs[0].binding.binding_id.as_str(),
        &fixture.relations,
        ConformalCalibrationTruth {
            sample_ids: point.sample_ids.clone(),
            values: point.values.to_rows(),
        },
        context,
        vec![0.5],
        ConformalMultiTargetPolicy::Marginal,
        ConformalSmallSamplePolicy::Error,
    )
    .expect_err("calibration must not reuse a training cohort");
    assert!(
        error.to_string().contains("overlaps training influence"),
        "{error}"
    );
    assert!(source.conformal_calibration.is_none());
}

/// The package of a file, read again, which names none of the training samples of `source`.
fn without_samples(
    package: &PortablePredictorPackage,
    source: &TrainingOutcome,
) -> PortablePredictorPackage {
    let alone = package.without_samples(HostRecord::default()).unwrap();
    let text = serde_json::to_string(&alone).unwrap();
    let influence = package.training_influence.as_ref().unwrap();
    for entry in &influence.entries {
        for sample_id in &entry.physical_sample_ids {
            assert!(!text.contains(&format!("\"{sample_id}\"")), "{sample_id}");
        }
    }
    assert!(alone.influences().is_none());
    // Nor the digests of their values, with which a guess of one of them could be checked.
    for one in &package.data_identities {
        let digests = [
            &one.data_content_fingerprint,
            &one.target_content_fingerprint,
            &one.relation_fingerprint,
            &one.identity_fingerprint,
        ];
        for digest in digests {
            assert!(!text.contains(digest.as_str()), "{digest}");
        }
    }
    assert_eq!(
        alone.training_outcome.outcome_fingerprint,
        source.outcome_fingerprint
    );
    // A second call changes nothing.
    assert_eq!(alone.without_samples(HostRecord::default()).unwrap(), alone);
    PortablePredictorPackage::from_json(&text).expect("read the package again")
}

fn load_from(
    package: PortablePredictorPackage,
    store: &InMemoryArtifactStore,
) -> LoadedPredictor<HandleRef> {
    let handle = |record: &RefitArtifactRecord| {
        let stored = store.get(&record.artifact.id);
        Ok(stored.expect("the state of the fit").handle.clone())
    };
    package.load_with(handle).unwrap()
}

#[test]
fn loaded_v2_conformal_package_replays_intervals_and_rejects_resigned_tampering() {
    let fixture = fixture(true, false);
    let state = Arc::new(CallState::default());
    let calibration_sample_ids = (1..=4)
        .map(|index| sample(&format!("sample:calibration:{index}")))
        .collect::<Vec<_>>();
    *state.predict_sample_ids.lock().unwrap() = Some(calibration_sample_ids.clone());
    let mut store = InMemoryArtifactStore::new();
    let mut source = run(&fixture, state.clone(), &provider(&fixture), &mut store)
        .expect("source training outcome");
    let relations = calibration_relations(&calibration_sample_ids);
    let envelopes = replay_envelopes_with_relations(&source, &relations);
    let calibration_request = replay_request(&source, Phase::Predict);
    let controllers = controllers(&fixture, state.clone(), true);
    let calibration_replay = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &calibration_request,
        outcome_id: "replay:calibration.v2".to_string(),
        run_id: RunId::new("run:calibration.v2").unwrap(),
        controllers: &controllers,
        data_provider: &provider(&fixture),
        artifact_store: &store,
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("calibration replay");
    let point = &calibration_replay.outputs[0].predictions[0];
    let context = derive_attached_conformal_calibration_context(
        &source,
        &calibration_replay,
        calibration_replay.outputs[0].binding.binding_id.as_str(),
        &relations,
    )
    .expect("native coordinator derives the calibration provenance closure");
    assert_eq!(
        context,
        calibration_context(&source, &calibration_replay, &relations)
    );
    let calibration = calibrate_attached_training_replay(
        &mut source,
        &calibration_replay,
        calibration_replay.outputs[0].binding.binding_id.as_str(),
        &relations,
        ConformalCalibrationTruth {
            sample_ids: point.sample_ids.clone(),
            values: vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0]],
        },
        context,
        vec![0.5],
        ConformalMultiTargetPolicy::Marginal,
        ConformalSmallSamplePolicy::Error,
    )
    .expect("authoritative calibration attachment");
    assert_eq!(
        calibration.context.relation_fingerprint,
        relations.fingerprint().unwrap()
    );
    source.validate().unwrap();
    assert_eq!(
        source.conformal_calibration_replay.as_ref(),
        Some(&calibration_replay)
    );

    let development_relation_fingerprint = source.training_influence.relation_fingerprint.clone();
    let mut equal_relation_outcome = source.clone();
    rewrite_replay_relation_fingerprint(
        equal_relation_outcome
            .conformal_calibration_replay
            .as_mut()
            .unwrap(),
        &development_relation_fingerprint,
    );
    equal_relation_outcome
        .conformal_calibration
        .as_mut()
        .unwrap()
        .context
        .relation_fingerprint = development_relation_fingerprint.clone();
    resign_outcome_conformal_closure(&mut equal_relation_outcome);
    assert!(equal_relation_outcome
        .validate()
        .unwrap_err()
        .to_string()
        .contains("distinct from development relations"));

    let influenced_sample = source.training_influence.entries[0].physical_sample_ids[0].clone();
    let mut overlapping_outcome = source.clone();
    let binding_id = overlapping_outcome
        .conformal_calibration
        .as_ref()
        .unwrap()
        .binding_id
        .clone();
    overlapping_outcome
        .conformal_calibration_replay
        .as_mut()
        .unwrap()
        .outputs
        .iter_mut()
        .find(|output| output.binding.binding_id == binding_id)
        .unwrap()
        .predictions[0]
        .sample_ids[0] = influenced_sample.clone();
    resign_replay_outcome(
        overlapping_outcome
            .conformal_calibration_replay
            .as_mut()
            .unwrap(),
    );
    let overlapping_calibration = overlapping_outcome.conformal_calibration.as_mut().unwrap();
    overlapping_calibration.sample_ids[0] = influenced_sample.clone();
    overlapping_calibration
        .context
        .calibration_cohort
        .physical_sample_ids[0] = influenced_sample.clone();
    overlapping_calibration
        .context
        .calibration_cohort
        .manifest_fingerprint = overlapping_calibration
        .context
        .calibration_cohort
        .compute_fingerprint()
        .unwrap();
    resign_outcome_conformal_closure(&mut overlapping_outcome);
    assert!(overlapping_outcome
        .validate()
        .unwrap_err()
        .to_string()
        .contains("overlaps training influence closure"));

    let mut foreign_outcome = source.clone();
    let foreign_calibration = foreign_outcome.conformal_calibration.as_mut().unwrap();
    foreign_calibration
        .context
        .source_training_outcome_fingerprint = "f".repeat(64);
    resign_runtime_calibration(foreign_calibration);
    foreign_outcome.execution_bundle.conformal_calibration =
        Some(foreign_calibration.reference().unwrap());
    resign_outcome(&mut foreign_outcome);
    assert!(foreign_outcome
        .validate()
        .unwrap_err()
        .to_string()
        .contains("pre-calibration source"));

    let package = source
        .to_portable_predictor_package(
            "predictor:conformal.v2",
            FittedArtifactMode::AllowHostSidecar,
            ArtifactLoadMode::HostSidecar,
        )
        .expect("V2 conformal package");
    let package = PortablePredictorPackage::from_json(
        &serde_json::to_string(&package).expect("serialize V2 package"),
    )
    .expect("load strict V2 package");
    assert_eq!(
        package.conformal_calibration_replay.as_ref(),
        Some(&calibration_replay)
    );

    let mut equal_relation_package = package.clone();
    rewrite_replay_relation_fingerprint(
        equal_relation_package
            .conformal_calibration_replay
            .as_mut()
            .unwrap(),
        &development_relation_fingerprint,
    );
    equal_relation_package
        .conformal_calibration
        .as_mut()
        .unwrap()
        .context
        .relation_fingerprint = development_relation_fingerprint.clone();
    resign_package_conformal_closure(&mut equal_relation_package);
    assert!(equal_relation_package
        .validate()
        .unwrap_err()
        .to_string()
        .contains("distinct from development relations"));

    let mut overlapping_package = package.clone();
    let binding_id = overlapping_package
        .conformal_calibration
        .as_ref()
        .unwrap()
        .binding_id
        .clone();
    overlapping_package
        .conformal_calibration_replay
        .as_mut()
        .unwrap()
        .outputs
        .iter_mut()
        .find(|output| output.binding.binding_id == binding_id)
        .unwrap()
        .predictions[0]
        .sample_ids[0] = influenced_sample.clone();
    resign_replay_outcome(
        overlapping_package
            .conformal_calibration_replay
            .as_mut()
            .unwrap(),
    );
    let overlapping_calibration = overlapping_package.conformal_calibration.as_mut().unwrap();
    overlapping_calibration.sample_ids[0] = influenced_sample.clone();
    overlapping_calibration
        .context
        .calibration_cohort
        .physical_sample_ids[0] = influenced_sample;
    overlapping_calibration
        .context
        .calibration_cohort
        .manifest_fingerprint = overlapping_calibration
        .context
        .calibration_cohort
        .compute_fingerprint()
        .unwrap();
    resign_package_conformal_closure(&mut overlapping_package);
    assert!(overlapping_package
        .validate()
        .unwrap_err()
        .to_string()
        .contains("overlaps training influence closure"));

    let mut foreign_replay_package = package.clone();
    let foreign_replay = foreign_replay_package
        .conformal_calibration_replay
        .as_mut()
        .unwrap();
    foreign_replay.source_training_outcome.outcome_fingerprint = "f".repeat(64);
    let mut foreign_request = TrainingReplayRequest {
        schema_version: TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
        request_id: foreign_replay.replay_request_id.clone(),
        source_outcome_fingerprint: foreign_replay
            .source_training_outcome
            .outcome_fingerprint
            .clone(),
        phase: foreign_replay.phase,
        data_envelope_keys: foreign_replay
            .input_data_identities
            .iter()
            .map(|identity| identity.requirement_key.clone())
            .collect(),
        output_binding_ids: foreign_replay
            .outputs
            .iter()
            .map(|output| output.binding.binding_id.clone())
            .collect(),
        request_fingerprint: "0".repeat(64),
    };
    foreign_request.request_fingerprint = foreign_request.compute_fingerprint().unwrap();
    foreign_replay.replay_request_fingerprint = foreign_request.request_fingerprint;
    resign_replay_outcome(foreign_replay);
    resign_package_conformal_closure(&mut foreign_replay_package);
    assert!(foreign_replay_package
        .validate()
        .unwrap_err()
        .to_string()
        .contains("cross-link package provenance"));

    let mut injected_output_package = package.clone();
    let persisted_replay = injected_output_package
        .conformal_calibration_replay
        .as_mut()
        .unwrap();
    let mut foreign_output = persisted_replay.outputs[0].clone();
    foreign_output.binding.binding_id = "zz:foreign.calibration.output".to_string();
    foreign_output.binding.binding_fingerprint = "0".repeat(64);
    foreign_output.binding.binding_fingerprint =
        foreign_output.binding.compute_fingerprint().unwrap();
    persisted_replay.prediction_block_count += foreign_output.predictions.len();
    persisted_replay.observation_prediction_block_count +=
        foreign_output.observation_predictions.len();
    persisted_replay.aggregated_prediction_block_count +=
        foreign_output.aggregated_predictions.len();
    persisted_replay.outputs.push(foreign_output);
    let mut injected_request = TrainingReplayRequest {
        schema_version: TRAINING_REPLAY_REQUEST_SCHEMA_VERSION,
        request_id: persisted_replay.replay_request_id.clone(),
        source_outcome_fingerprint: persisted_replay
            .source_training_outcome
            .outcome_fingerprint
            .clone(),
        phase: persisted_replay.phase,
        data_envelope_keys: persisted_replay
            .input_data_identities
            .iter()
            .map(|identity| identity.requirement_key.clone())
            .collect(),
        output_binding_ids: persisted_replay
            .outputs
            .iter()
            .map(|output| output.binding.binding_id.clone())
            .collect(),
        request_fingerprint: "0".repeat(64),
    };
    injected_request.request_fingerprint = injected_request.compute_fingerprint().unwrap();
    persisted_replay.replay_request_fingerprint = injected_request.request_fingerprint;
    resign_replay_outcome(persisted_replay);
    resign_package_conformal_closure(&mut injected_output_package);
    assert!(injected_output_package
        .validate()
        .unwrap_err()
        .to_string()
        .contains("output binding absent from the package"));
    let loaded = package
        .clone()
        .load_with(|record| {
            store
                .get(&record.artifact.id)
                .map(|record| record.handle.clone())
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "missing sidecar handle for `{}`",
                        record.artifact.id
                    ))
                })
        })
        .unwrap();

    let production_sample_ids = vec![sample("sample:production:1"), sample("sample:production:2")];
    *state.predict_sample_ids.lock().unwrap() = Some(production_sample_ids.clone());
    let production_relations = calibration_relations(&production_sample_ids);
    let production_envelopes = replay_envelopes_with_relations(&source, &production_relations);
    let production_request = replay_request(&source, Phase::Predict);
    let replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &production_request,
        outcome_id: "replay:loaded.conformal.v2".to_string(),
        run_id: RunId::new("run:loaded.conformal.v2").unwrap(),
        controllers: &controllers,
        data_provider: &provider(&fixture),
        data_envelopes: &production_envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("loaded V2 predictor replay");
    assert_eq!(
        replay.schema_version,
        TRAINING_REPLAY_OUTCOME_SCHEMA_VERSION
    );
    assert_eq!(replay.conformal_intervals.len(), 1);
    assert_eq!(
        replay.conformal_intervals[0].sample_ids,
        production_sample_ids
    );
    replay
        .validate_against_package(loaded.package(), &production_request)
        .unwrap();
    let presentation =
        build_conformal_presentation_v1(loaded.package(), &production_request, &replay)
            .expect("native conformal presentation");
    assert_eq!(presentation.sample_ids, production_sample_ids);
    assert_eq!(presentation.point_predictions.len(), 2);
    assert_eq!(presentation.intervals.len(), 1);
    assert_eq!(presentation.intervals[0].lower.len(), 2);
    assert_eq!(
        ConformalPresentationV1::from_json(&serde_json::to_string(&presentation).unwrap()).unwrap(),
        presentation
    );

    // A production PREDICT cohort has no authoritative y_true.  V3 preserves
    // that target-free identity while applying intervals derived from the
    // separately attested calibration cohort; it must not fabricate a target
    // fingerprint merely to satisfy the conformal closure.
    let mut target_free_replay = replay.clone();
    for identity in &mut target_free_replay.input_data_identities {
        identity.target_content_fingerprint = None;
        identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    }
    target_free_replay.outcome_fingerprint = target_free_replay.compute_fingerprint().unwrap();
    target_free_replay
        .validate_against_package(loaded.package(), &production_request)
        .unwrap();

    // The form of a file gives the same predictions and intervals, and names no sample.
    let alone = without_samples(&package, &source);
    let calibration = alone.conformal_calibration.as_ref().unwrap();
    assert_eq!(calibration.sample_count(), 4);
    assert!(calibration.sample_ids.is_empty());
    let text = serde_json::to_string(&alone).unwrap();
    for sample_id in &calibration_sample_ids {
        assert!(!text.contains(sample_id.as_str()), "{sample_id}");
    }
    let alone = load_from(alone, &store);
    let answer = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &alone,
        request: &production_request,
        outcome_id: "replay:loaded.conformal.v2".to_string(),
        run_id: RunId::new("run:loaded.conformal.v2").unwrap(),
        controllers: &controllers,
        data_provider: &provider(&fixture),
        data_envelopes: &production_envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("replay of a package without samples");
    assert_eq!(answer.outputs, replay.outputs);
    // The calibration without its samples has another fingerprint, and the same intervals.
    let intervals = |blocks: &[ConformalIntervalBlock]| {
        let found = blocks
            .iter()
            .map(|block| (block.sample_ids.clone(), block.intervals.clone()));
        found.collect::<Vec<_>>()
    };
    assert_eq!(
        intervals(&answer.conformal_intervals),
        intervals(&replay.conformal_intervals)
    );
    let shown = build_conformal_presentation_v1(alone.package(), &production_request, &answer);
    assert_eq!(shown.unwrap().intervals, presentation.intervals);

    let mut deleted = replay.clone();
    deleted.conformal_intervals.clear();
    resign_replay_outcome(&mut deleted);
    assert!(deleted
        .validate_against_package(loaded.package(), &production_request)
        .unwrap_err()
        .to_string()
        .contains("exactly cover"));

    let mut injected = replay.clone();
    injected
        .conformal_intervals
        .push(injected.conformal_intervals[0].clone());
    resign_replay_outcome(&mut injected);
    assert!(injected
        .validate_against_package(loaded.package(), &production_request)
        .unwrap_err()
        .to_string()
        .contains("exactly cover"));

    let mut transplant = package.clone();
    let foreign = transplant.conformal_calibration.as_mut().unwrap();
    foreign.context.source_training_outcome_fingerprint = "f".repeat(64);
    resign_runtime_calibration(foreign);
    transplant.execution_bundle.conformal_calibration = Some(foreign.reference().unwrap());
    resign_package(&mut transplant);
    assert!(transplant
        .validate()
        .unwrap_err()
        .to_string()
        .contains("cross-link package provenance"));

    let mut v1_with_conformal = package;
    v1_with_conformal.schema_version = 1;
    resign_package(&mut v1_with_conformal);
    assert!(v1_with_conformal
        .validate()
        .unwrap_err()
        .to_string()
        .contains("portable predictor package uses unsupported schema_version 1, expected 2"));
}

#[test]
fn calibration_attachment_rejects_missing_ambiguous_and_forged_origin_authority() {
    let fixture = fixture(true, false);
    let state = Arc::new(CallState::default());
    let sample_ids = (1..=4)
        .map(|index| sample(&format!("sample:authority:{index}")))
        .collect::<Vec<_>>();
    *state.predict_sample_ids.lock().unwrap() = Some(sample_ids.clone());
    let mut store = InMemoryArtifactStore::new();
    let mut source = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
    let controllers = controllers(&fixture, state, true);
    let request = replay_request(&source, Phase::Predict);
    let replay_for = |source: &TrainingOutcome, relations: &Relations, suffix: &str| {
        let envelopes = replay_envelopes_with_relations(source, relations);
        execute_attached_training_replay(AttachedTrainingReplayInput {
            source,
            request: &request,
            outcome_id: format!("replay:authority.{suffix}"),
            run_id: RunId::new(format!("run:authority.{suffix}")).unwrap(),
            controllers: &controllers,
            data_provider: &provider(&fixture),
            artifact_store: &store,
            data_envelopes: &envelopes,
            warnings: Vec::new(),
            diagnostics: BTreeMap::new(),
        })
    };

    let mut missing = calibration_relations(&sample_ids);
    missing.records.pop();
    // Current-row validation now rejects this missing authority before the
    // calibration API can consume a replay that already contains an alien row.
    let error = replay_for(&source, &missing, "missing").unwrap_err();
    assert!(error
        .to_string()
        .contains("outside this binding's current relation closure"));

    let mut ambiguous = calibration_relations(&sample_ids);
    let mut conflicting = ambiguous.records[0].clone();
    conflicting.observation_id = ObservationId::new("observation:authority:conflict").unwrap();
    conflicting.origin_sample_id = Some(sample("origin:authority:conflict"));
    ambiguous.records.push(conflicting);
    let replay = replay_for(&source, &ambiguous, "ambiguous").unwrap();
    let point = &replay.outputs[0].predictions[0];
    let context = calibration_context(&source, &replay, &ambiguous);
    let error = calibrate_attached_training_replay(
        &mut source,
        &replay,
        replay.outputs[0].binding.binding_id.as_str(),
        &ambiguous,
        ConformalCalibrationTruth {
            sample_ids: point.sample_ids.clone(),
            values: point.values.to_rows(),
        },
        context,
        vec![0.5],
        ConformalMultiTargetPolicy::Marginal,
        ConformalSmallSamplePolicy::Error,
    )
    .unwrap_err();
    assert!(error.to_string().contains("ambiguous origin relations"));

    let relations = calibration_relations(&sample_ids);
    let replay = replay_for(&source, &relations, "forged").unwrap();
    let point = &replay.outputs[0].predictions[0];
    for inject in [false, true] {
        let mut context = calibration_context(&source, &replay, &relations);
        if inject {
            context
                .calibration_cohort
                .origin_sample_ids
                .push(sample("origin:authority:injected"));
        } else {
            context.calibration_cohort.origin_sample_ids.pop();
        }
        context.calibration_cohort.origin_sample_ids.sort();
        context.calibration_cohort.manifest_fingerprint =
            context.calibration_cohort.compute_fingerprint().unwrap();
        context.context_fingerprint = context.compute_fingerprint().unwrap();
        let error = calibrate_attached_training_replay(
            &mut source,
            &replay,
            replay.outputs[0].binding.binding_id.as_str(),
            &relations,
            ConformalCalibrationTruth {
                sample_ids: point.sample_ids.clone(),
                values: point.values.to_rows(),
            },
            context,
            vec![0.5],
            ConformalMultiTargetPolicy::Marginal,
            ConformalSmallSamplePolicy::Error,
        )
        .unwrap_err();
        assert!(error.to_string().contains("origin closure"), "{error}");
    }

    let mut context = calibration_context(&source, &replay, &relations);
    context.relation_fingerprint = "e".repeat(64);
    context.context_fingerprint = context.compute_fingerprint().unwrap();
    let error = calibrate_attached_training_replay(
        &mut source,
        &replay,
        replay.outputs[0].binding.binding_id.as_str(),
        &relations,
        ConformalCalibrationTruth {
            sample_ids: point.sample_ids.clone(),
            values: point.values.to_rows(),
        },
        context,
        vec![0.5],
        ConformalMultiTargetPolicy::Marginal,
        ConformalSmallSamplePolicy::Error,
    )
    .unwrap_err();
    assert!(error.to_string().contains("relation authority"));

    let mut non_predict = replay.clone();
    non_predict.phase = Phase::Explain;
    let context = calibration_context(&source, &replay, &relations);
    let error = calibrate_attached_training_replay(
        &mut source,
        &non_predict,
        replay.outputs[0].binding.binding_id.as_str(),
        &relations,
        ConformalCalibrationTruth {
            sample_ids: point.sample_ids.clone(),
            values: point.values.to_rows(),
        },
        context,
        vec![0.5],
        ConformalMultiTargetPolicy::Marginal,
        ConformalSmallSamplePolicy::Error,
    )
    .unwrap_err();
    assert!(error.to_string().contains("requires a PREDICT replay"));
    assert!(source.conformal_calibration.is_none());
}

#[test]
fn calibration_attachment_rejects_development_relation_authority_with_disjoint_extra_rows() {
    let mut fixture = fixture(true, false);
    let state = Arc::new(CallState::default());
    let calibration_sample_ids = (1..=4)
        .map(|index| sample(&format!("sample:shared-authority:{index}")))
        .collect::<Vec<_>>();
    fixture
        .relations
        .records
        .extend_from_slice(&calibration_relations(&calibration_sample_ids).records);
    fixture.relations.records.sort_by(|left, right| {
        left.observation_id
            .as_str()
            .cmp(right.observation_id.as_str())
    });
    let shared_relation_fingerprint = fixture.relations.fingerprint().unwrap();
    for bindings in fixture.request.campaign.data_bindings.values_mut() {
        for binding in bindings {
            binding.relation_fingerprint = Some(shared_relation_fingerprint.clone());
        }
    }
    for identity in &mut fixture.request.data_identities {
        identity.relation_fingerprint = shared_relation_fingerprint.clone();
        identity.identity_fingerprint = "0".repeat(64);
        identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    }
    rebuild(&mut fixture);
    *state.predict_sample_ids.lock().unwrap() = Some(calibration_sample_ids);
    let mut store = InMemoryArtifactStore::new();
    let mut source = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
    let envelopes = replay_envelopes_with_relations(&source, &fixture.relations);
    let request = replay_request(&source, Phase::Predict);
    let controllers = controllers(&fixture, state, true);
    let replay = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &request,
        outcome_id: "replay:shared-authority".to_string(),
        run_id: RunId::new("run:shared-authority").unwrap(),
        controllers: &controllers,
        data_provider: &provider(&fixture),
        artifact_store: &store,
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .unwrap();
    let point = &replay.outputs[0].predictions[0];
    let context = calibration_context(&source, &replay, &fixture.relations);
    let error = calibrate_attached_training_replay(
        &mut source,
        &replay,
        replay.outputs[0].binding.binding_id.as_str(),
        &fixture.relations,
        ConformalCalibrationTruth {
            sample_ids: point.sample_ids.clone(),
            values: point.values.to_rows(),
        },
        context,
        vec![0.5],
        ConformalMultiTargetPolicy::Marginal,
        ConformalSmallSamplePolicy::Error,
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("distinct from development relations"),
        "{error}"
    );
    assert!(source.conformal_calibration.is_none());
}

#[test]
fn attached_training_replay_explain_emits_explanations_without_outputs() {
    let mut fixture = fixture(true, false);
    add_model_probability_port(&mut fixture);
    add_explain_support(&mut fixture);
    let state = Arc::new(CallState::default());
    *state.emit_explicit_model_ports.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    let source = run(&fixture, state.clone(), &provider(&fixture), &mut store)
        .expect("source training outcome");
    assert!(source.replayable_phases.contains(&Phase::Explain));

    let current_relation = current_replay_relations(&fixture).fingerprint().unwrap();
    let envelopes = replay_envelopes_for_fixture(&source, &fixture);
    let request = replay_request(&source, Phase::Explain);
    let controllers = controllers(&fixture, state.clone(), true);

    let replay = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &request,
        outcome_id: "replay:attached.explain.outcome".to_string(),
        run_id: RunId::new("run:attached.explain").unwrap(),
        controllers: &controllers,
        data_provider: &current_replay_provider(&fixture),
        artifact_store: &store,
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("attached explain replay");

    assert_eq!(replay.phase, Phase::Explain);
    assert!(replay.outputs.is_empty());
    assert_eq!(replay.explanation_block_count, replay.explanations.len());
    assert!(replay.explanations.iter().any(|block| {
        block.producer_node.as_str() == "model:base"
            && block.producer_port.as_deref() == Some("oof")
            && block.method == "fixture_explain"
    }));
    assert!(replay
        .input_data_identities
        .iter()
        .all(|identity| identity.relation_fingerprint == current_relation));
    assert!(state.count(Phase::Explain, "model:base") > 0);
}

#[test]
fn cv_ensemble_excludes_non_validation_fit_cv_blocks_and_refit_stays_final() {
    let no_refit = fixture(false, false);
    let no_refit_state = Arc::new(CallState::default());
    *no_refit_state.emit_extra_fit_cv_partitions.lock().unwrap() = true;
    let mut no_refit_store = InMemoryArtifactStore::new();
    let no_refit_outcome = run(
        &no_refit,
        no_refit_state.clone(),
        &provider(&no_refit),
        &mut no_refit_store,
    )
    .unwrap();
    let cv_output = &no_refit_outcome.outputs[0];
    assert_eq!(
        cv_output.binding.prediction_source,
        PredictionSource::CvEnsemble
    );
    assert_eq!(
        cv_output.predictions.len(),
        2,
        "the retained selected execution keeps one Validation block per fold"
    );
    assert!(
        cv_output
            .predictions
            .iter()
            .all(|block| block.partition == PredictionPartition::Validation),
        "Train/Final FIT_CV blocks must not enter a cv_ensemble output"
    );
    assert!(
        !cv_output.aggregated_predictions.is_empty()
            && cv_output
                .aggregated_predictions
                .iter()
                .all(|block| block.partition == PredictionPartition::Validation),
        "the Validation OOF average remains present"
    );
    assert!(no_refit_state.count(Phase::FitCv, "model:base") > 0);

    for invalid_partition in [
        PredictionPartition::Train,
        PredictionPartition::Test,
        PredictionPartition::Final,
    ] {
        let mut tampered = no_refit_outcome.clone();
        tampered.outputs[0].predictions[0].partition = invalid_partition.clone();
        resign_outcome(&mut tampered);
        let error = TrainingOutcome::from_json(&serde_json::to_string(&tampered).unwrap())
            .expect_err("a re-signed cv_ensemble cannot contain a non-Validation block");
        assert!(
            error
                .to_string()
                .contains("cv_ensemble output blocks must use validation partition"),
            "unexpected {invalid_partition:?} rejection: {error}"
        );
    }
    let mut missing_fold = no_refit_outcome.clone();
    missing_fold.outputs[0].predictions[0].fold_id = None;
    resign_outcome(&mut missing_fold);
    let error = TrainingOutcome::from_json(&serde_json::to_string(&missing_fold).unwrap())
        .expect_err("a cv_ensemble Validation block must identify its fold or avg reduction");
    assert!(
        error
            .to_string()
            .contains("cv_ensemble output blocks must use validation partition with a fold id"),
        "unexpected missing-fold rejection: {error}"
    );

    let refit = fixture(true, false);
    let refit_state = Arc::new(CallState::default());
    *refit_state.emit_extra_fit_cv_partitions.lock().unwrap() = true;
    let mut refit_store = InMemoryArtifactStore::new();
    let refit_outcome = run(&refit, refit_state, &provider(&refit), &mut refit_store).unwrap();
    let final_output = &refit_outcome.outputs[0];
    assert_eq!(
        final_output.binding.prediction_source,
        PredictionSource::FinalRefit
    );
    assert!(
        !final_output.predictions.is_empty()
            && final_output.predictions.iter().all(|block| {
                block.partition == PredictionPartition::Final && block.fold_id.is_none()
            }),
        "FinalRefit remains Final-only even when FIT_CV emitted extra partitions"
    );
}

#[test]
fn stacking_cache_retention_and_discard_are_both_explicit() {
    let retained = fixture(false, true);
    let mut retained_store = InMemoryArtifactStore::new();
    let outcome = run(
        &retained,
        Arc::new(CallState::default()),
        &provider(&retained),
        &mut retained_store,
    )
    .unwrap();
    assert_eq!(outcome.execution_bundle.prediction_requirements.len(), 1);
    assert_eq!(outcome.execution_bundle.prediction_caches.len(), 1);
    let cache_record = &outcome.execution_bundle.prediction_caches[0];
    assert_eq!(
        outcome
            .portable_prediction_caches
            .as_ref()
            .unwrap()
            .caches
            .len(),
        1
    );
    let cache_payload = &outcome.portable_prediction_caches.as_ref().unwrap().caches[0];
    assert_eq!(
        cache_record.cache_namespace_fingerprints,
        cache_payload.cache_namespace_fingerprints
    );
    assert_eq!(
        cache_record.cache_namespace_fingerprints.len(),
        cache_record.blocks.len()
    );
    assert!(cache_record
        .cache_namespace_fingerprints
        .iter()
        .all(|fingerprint| fingerprint.len() == 64));
    let mut namespace_drift = cache_payload.clone();
    namespace_drift.cache_namespace_fingerprints[0] = "f".repeat(64);
    assert!(
        validate_prediction_cache_payload_matches_record(&namespace_drift, cache_record)
            .unwrap_err()
            .to_string()
            .contains("does not match cache record")
    );
    // The no-refit stacking outcome carries the full OOF triple (bundle
    // requirement + retained cache record + portable payload) for its in-closure
    // requires_oof edge, so REFIT replay is honestly self-contained.
    assert_eq!(outcome.replayable_phases, vec![Phase::Refit]);

    let mut discarded = fixture(true, true);
    discarded.request.options.artifacts.prediction_caches = PredictionCacheRetention::Discard;
    resign_request(&mut discarded.request);
    let projection = discarded.request.project().unwrap();
    discarded.influence = influence_manifest(&discarded.request, &projection, &discarded.relations);
    let mut discard_store = InMemoryArtifactStore::new();
    let discard_state = Arc::new(CallState::default());
    let error = run(
        &discarded,
        discard_state.clone(),
        &provider(&discarded),
        &mut discard_store,
    )
    .unwrap_err();
    assert!(error
        .to_string()
        .contains("requires retained prediction caches"));
    assert_eq!(discard_state.total(), 0);
    assert!(discard_store.is_empty());
}

#[test]
fn oof_refit_without_prediction_cohort_retains_explicit_artifact_only_binding() {
    let case = fixture(true, true);
    let state = Arc::new(CallState::default());
    *state.artifact_only_refit.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&case, state, &provider(&case), &mut store).unwrap();
    let output = &outcome.outputs[0];
    assert!(output.artifact_only);
    assert!(output.refit_test_cohort.is_none());
    assert!(output.predictions.is_empty());
    assert!(output.observation_predictions.is_empty());
    assert!(output.aggregated_predictions.is_empty());
    assert_eq!(
        output.binding.prediction_source,
        PredictionSource::FinalRefit
    );
    assert!(!outcome.oof_averages.is_empty());
    assert!(!outcome.execution_bundle.refit_artifacts.is_empty());
    assert!(outcome.to_reference().is_ok());
    assert_reloads(&outcome);

    let mut missing_artifact = outcome.clone();
    missing_artifact
        .execution_bundle
        .refit_artifacts
        .retain(|record| record.node_id != output.binding.node_id);
    resign_outcome(&mut missing_artifact);
    assert!(missing_artifact.validate().is_err());
    let mut missing_lineage = outcome.clone();
    missing_lineage
        .lineage
        .retain(|record| record.node_id != output.binding.node_id || record.phase != Phase::Refit);
    resign_outcome(&mut missing_lineage);
    assert!(missing_lineage.validate().is_err());

    let missing = fixture(true, false);
    let state = Arc::new(CallState::default());
    *state.artifact_only_refit.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    let error = run(&missing, state, &provider(&missing), &mut store).unwrap_err();
    assert!(error.to_string().contains("contains no prediction block"));
    assert!(
        store.is_empty(),
        "missing raw predictions cannot commit a deployed output"
    );
}

#[test]
fn oof_refit_test_binding_revalidates_exact_disjoint_cohort_after_reload() {
    let fixture = fixture(true, true);
    let mut store = InMemoryArtifactStore::new();
    let mut outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut store,
    )
    .unwrap();
    let cohort = PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        Relations::from(SampleRelationSet {
            records: vec![SampleRelation::new(
                ObservationId::new("observation:test").unwrap(),
                sample("sample:test"),
            )],
        }),
        vec!["protein".to_string()],
        "c".repeat(64),
        Some("d".repeat(64)),
    )
    .unwrap();
    let output = &mut outcome.outputs[0];
    let mut block = output.predictions[0].clone();
    block.partition = PredictionPartition::Test;
    block.fold_id = None;
    block.sample_ids = cohort.physical_sample_ids.clone();
    block.values = vec![vec![7.0]].into();
    output.predictions = vec![block];
    output.observation_predictions.clear();
    output.aggregated_predictions.clear();
    output.refit_test_cohort = Some(cohort);
    let mut test_report = outcome
        .score_set
        .reports
        .iter()
        .find(|report| {
            report.producer_node == outcome.outputs[0].binding.node_id
                && report.partition == PredictionPartition::Validation
                && report.variant_id.as_ref() == Some(&outcome.selected_variant_id)
        })
        .unwrap()
        .clone();
    test_report.partition = PredictionPartition::Test;
    test_report.fold_id = None;
    test_report.row_count = 1;
    test_report.prediction_id = outcome.outputs[0].predictions[0].prediction_id.clone();
    outcome.score_set.reports.push(test_report);
    outcome.execution_bundle.scores = Some(outcome.score_set.clone());
    resign_outcome(&mut outcome);
    assert_reloads(&outcome);

    for mutation in [
        "training_id",
        "fold",
        "final",
        "missing_block",
        "artifact_only",
        "missing_cohort",
        "hide_test_reports",
        "wrong_artifact_owner",
        "wrong_refit_variant",
        "duplicate_test_id",
        "training_origin",
    ] {
        let mut forged = outcome.clone();
        let output = &mut forged.outputs[0];
        match mutation {
            "training_id" => output.predictions[0].sample_ids = vec![sample("sample:1")],
            "fold" => output.predictions[0].fold_id = Some(FoldId::new("fold:0").unwrap()),
            "final" => output.predictions[0].partition = PredictionPartition::Final,
            "missing_block" => output.predictions.clear(),
            "artifact_only" => output.artifact_only = true,
            "missing_cohort" => output.refit_test_cohort = None,
            "hide_test_reports" => {
                output.predictions.clear();
                output.refit_test_cohort = None;
                output.artifact_only = true;
            }
            "wrong_artifact_owner" => {
                let node_id = output.binding.node_id.clone();
                let artifact = forged
                    .execution_bundle
                    .refit_artifacts
                    .iter_mut()
                    .find(|record| record.node_id == node_id)
                    .unwrap();
                artifact.controller_id = ControllerId::new("controller:forged").unwrap();
            }
            "wrong_refit_variant" => {
                let node_id = output.binding.node_id.clone();
                let lineage = forged
                    .lineage
                    .iter_mut()
                    .find(|record| record.node_id == node_id && record.phase == Phase::Refit)
                    .unwrap();
                lineage.variant_id = Some(VariantId::new("variant:forged").unwrap());
            }
            "duplicate_test_id" => {
                output.predictions[0].sample_ids.push(sample("sample:test"));
                output.predictions[0].values.push(vec![7.0]);
            }
            "training_origin" => {
                let cohort = output.refit_test_cohort.as_mut().unwrap();
                cohort.relations.records[0].origin_sample_id = Some(sample("sample:1"));
                cohort.origin_sample_ids = vec![sample("sample:1")];
                cohort.relation_fingerprint = cohort.relations.fingerprint().unwrap();
                cohort.cohort_fingerprint = cohort.fingerprint().unwrap();
            }
            _ => unreachable!(),
        }
        resign_outcome(&mut forged);
        assert!(
            forged.validate().is_err(),
            "forged REFIT Test scope accepted: {mutation}"
        );
    }
    let mut missing_cv = outcome.clone();
    missing_cv
        .score_set
        .reports
        .retain(|report| report.partition != PredictionPartition::Validation);
    missing_cv.execution_bundle.scores = Some(missing_cv.score_set.clone());
    resign_outcome(&mut missing_cv);
    assert!(
        missing_cv.validate().is_err(),
        "Test predictions must never replace SELECT OOF evidence"
    );
}

#[test]
fn explicit_selection_output_controls_multi_producer_ranking() {
    let fixture = fixture(false, true);
    let state = Arc::new(CallState::default());
    *state.score_auxiliary.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state, &provider(&fixture), &mut store).unwrap();
    assert_eq!(outcome.selection_output_id, "output:prediction");
    assert_eq!(outcome.selected_variant_id, fixture.preferred);
    assert_eq!(
        outcome
            .score_set
            .reports
            .iter()
            .filter(|report| {
                report.partition == PredictionPartition::Validation
                    && report
                        .fold_id
                        .as_ref()
                        .is_some_and(|fold| fold.as_str() == "avg")
            })
            .map(|report| report.producer_node.clone())
            .collect::<BTreeSet<_>>()
            .len(),
        2
    );
    let decision = outcome.execution_bundle.selections.values().next().unwrap();
    assert_eq!(decision.selected_candidate_id, fixture.preferred.as_str());
}

#[test]
fn intermediate_classifier_scores_survive_revalidation_without_becoming_a_public_output() {
    let fixture = fixture(false, true);
    let state = Arc::new(CallState {
        score_auxiliary: Mutex::new(true),
        auxiliary_class_decisions: true,
        ..Default::default()
    });
    let mut store = InMemoryArtifactStore::new();
    let mut outcome = run(&fixture, state, &provider(&fixture), &mut store).unwrap();
    assert_eq!(outcome.outputs.len(), 1);
    assert_eq!(outcome.outputs[0].binding.node_id, node("model:base"));
    let report = outcome
        .score_set
        .reports
        .iter_mut()
        .find(|report| {
            report.producer_node == node("transform:snv")
                && report.variant_id.as_ref() == Some(&outcome.selected_variant_id)
                && report
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| fold.as_str() == "avg")
        })
        .unwrap();
    assert!(report.metrics.contains_key("balanced_accuracy"));
    assert!(!report.metrics.contains_key("rmse"));
    *report.metrics.get_mut("f1").unwrap() += 0.25;
    outcome.execution_bundle.scores = Some(outcome.score_set.clone());
    resign_outcome(&mut outcome);
    assert!(outcome
        .validate()
        .unwrap_err()
        .to_string()
        .contains("OOF average values disagree"));
}

#[test]
fn training_report_families_follow_each_bound_output_in_a_mixed_operation() {
    let mut fixture = fixture(false, true);
    let mut auxiliary = fixture.request.options.outputs[0].clone();
    auxiliary.output_id = "output:aux".into();
    auxiliary.node_id = node("transform:snv");
    auxiliary.port_name = Some("oof_aux".into());
    auxiliary.prediction_kind = PredictionKind::ClassLabel;
    auxiliary.target_names = vec!["aux".into()];
    auxiliary.class_labels = vec![vec!["0".into(), "5".into()]];
    fixture.request.options.outputs.insert(0, auxiliary);
    rebuild(&mut fixture);
    let state = Arc::new(CallState::default());
    *state.score_auxiliary.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state, &provider(&fixture), &mut store).unwrap();
    assert_eq!(outcome.selected_variant_id, fixture.preferred);
    assert_eq!(
        outcome.execution_bundle.selections["selection:rmse"]
            .selected_score
            .to_bits(),
        0.0_f64.to_bits()
    );
    let mut seen = BTreeSet::new();
    for report in &outcome.score_set.reports {
        seen.insert(report.producer_node.clone());
        let allowed: &[&str] = if report.producer_node == node("transform:snv") {
            &["accuracy", "balanced_accuracy", "f1"]
        } else {
            assert_eq!(report.producer_node, node("model:base"));
            // Every true value is zero, so no report has an R2.
            &["mae", "mse", "rmse"]
        };
        assert_eq!(
            report
                .metrics
                .keys()
                .filter(|name| !name.contains(':'))
                .map(String::as_str)
                .collect::<Vec<_>>(),
            allowed
        );
        assert!(report
            .metrics
            .keys()
            .all(|name| allowed.contains(&name.split(':').next().unwrap())));
    }
    assert_eq!(
        seen,
        BTreeSet::from([node("transform:snv"), node("model:base")])
    );
    outcome.validate().unwrap();
}

#[test]
fn native_training_materializes_operator_parameter_patches_before_execution() {
    let mut fixture = fixture(true, false);
    fixture.request.parameter_patches = vec![ParameterPatch {
        schema_version: PARAMETER_PATCH_SCHEMA_VERSION,
        node_id: node("model:base"),
        namespace: ParameterNamespace::Operator,
        path: vec!["patched_bias".to_string()],
        value: serde_json::json!(20),
    }];
    fixture.request.patch_policies = vec![NodePatchPolicy {
        node_id: node("model:base"),
        allowed_namespaces: [ParameterNamespace::Operator].into_iter().collect(),
    }];
    rebuild(&mut fixture);

    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();

    assert!(state
        .observed_model_patch_values
        .lock()
        .unwrap()
        .iter()
        .all(|value| value.as_ref() == Some(&serde_json::json!(20))));
    assert!(outcome.parameter_patches.iter().any(|patch| {
        patch.node_id.as_str() == "model:base"
            && patch.namespace == ParameterNamespace::Operator
            && patch.path == ["patched_bias".to_string()]
            && patch.value == serde_json::json!(20)
    }));
    let node_plan = &outcome.effective_plan.node_plans[&node("model:base")];
    assert_eq!(node_plan.params["patched_bias"], serde_json::json!(20));
    assert_eq!(
        node_plan.params_fingerprint,
        legacy_serde_fingerprint(&node_plan.params)
    );
    outcome.validate().unwrap();
}

#[test]
fn native_training_refuses_unexposed_or_structural_parameter_patches() {
    for (namespace, expected) in [
        (
            ParameterNamespace::Fit,
            "does not expose Fit parameter patches",
        ),
        (
            ParameterNamespace::Control,
            "does not expose Control parameter patches",
        ),
        (
            ParameterNamespace::Structural,
            "requires recompilation for structural parameter patches",
        ),
    ] {
        let mut fixture = fixture(true, false);
        fixture.request.parameter_patches = vec![ParameterPatch {
            schema_version: PARAMETER_PATCH_SCHEMA_VERSION,
            node_id: node("model:base"),
            namespace,
            path: vec!["patched_bias".to_string()],
            value: serde_json::json!(20),
        }];
        fixture.request.patch_policies = vec![NodePatchPolicy {
            node_id: node("model:base"),
            allowed_namespaces: [namespace].into_iter().collect(),
        }];
        rebuild(&mut fixture);
        let state = Arc::new(CallState::default());
        let mut store = InMemoryArtifactStore::new();
        let error = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap_err();
        assert!(
            error.to_string().contains(expected),
            "unexpected error for {namespace:?}: {error}"
        );
        assert_eq!(state.total(), 0);
        assert!(store.is_empty());
    }
}

#[test]
fn outcome_rejects_selection_score_rank_and_producer_drift() {
    let fixture = fixture(false, false);
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut store,
    )
    .unwrap();

    let mut selected_score = outcome.clone();
    selected_score
        .execution_bundle
        .selections
        .values_mut()
        .next()
        .unwrap()
        .selected_score += 0.25;
    resign_outcome(&mut selected_score);
    assert!(selected_score.validate().is_err());

    let mut ranked_score = outcome.clone();
    ranked_score
        .execution_bundle
        .selections
        .values_mut()
        .next()
        .unwrap()
        .ranked_candidates[1]
        .score += 0.25;
    resign_outcome(&mut ranked_score);
    assert!(ranked_score.validate().is_err());

    let mut objective = outcome.clone();
    objective
        .execution_bundle
        .selections
        .values_mut()
        .next()
        .unwrap()
        .objective = MetricObjective::Maximize;
    resign_outcome(&mut objective);
    assert!(objective.validate().is_err());

    let mut mixed_output = outcome.clone();
    let source = mixed_output.outputs[0].predictions[0].clone();
    mixed_output.outputs[0]
        .observation_predictions
        .push(ObservationPredictionBlock {
            prediction_id: Some("prediction:resigned-observation".to_string()),
            producer_node: source.producer_node,
            producer_port: None,
            partition: source.partition,
            fold_id: source.fold_id,
            observation_ids: vec![ObservationId::new("observation:resigned").unwrap()],
            values: vec![vec![0.0]].into(),
            weights: Vec::new(),
            target_names: source.target_names,
        });
    resign_outcome(&mut mixed_output);
    assert!(mixed_output.validate().is_err());

    let mut incomplete_family = outcome.clone();
    let average = incomplete_family
        .score_set
        .reports
        .iter_mut()
        .find(|report| {
            report
                .fold_id
                .as_ref()
                .is_some_and(|fold| fold.as_str() == "avg")
        })
        .unwrap();
    assert!(average.metrics.remove("mae").is_some());
    incomplete_family.execution_bundle.scores = Some(incomplete_family.score_set.clone());
    resign_outcome(&mut incomplete_family);
    assert!(incomplete_family.validate().is_err());

    let mut producer = outcome;
    producer
        .score_set
        .reports
        .iter_mut()
        .find(|report| {
            report
                .fold_id
                .as_ref()
                .is_some_and(|fold| fold.as_str() == "avg")
        })
        .unwrap()
        .producer_node = node("transform:snv");
    producer.execution_bundle.scores = Some(producer.score_set.clone());
    resign_outcome(&mut producer);
    assert!(producer.validate().is_err());
}

#[test]
fn training_outcome_checks_required_family_and_each_provided_metric() {
    for kind in [PredictionKind::RegressionPoint, PredictionKind::ClassLabel] {
        let mut fixture = fixture(false, false);
        if kind == PredictionKind::ClassLabel {
            fixture.request.options.outputs[0].prediction_kind = kind;
            fixture.request.options.outputs[0].class_labels = vec![vec!["0".into(), "1".into()]];
            fixture.request.options.selection.metric = SelectionMetric {
                name: "balanced_accuracy".into(),
                objective: MetricObjective::Maximize,
            };
            rebuild(&mut fixture);
        }
        let mut store = InMemoryArtifactStore::new();
        let outcome = run(
            &fixture,
            Arc::new(CallState::default()),
            &provider(&fixture),
            &mut store,
        )
        .unwrap();
        let average = outcome
            .oof_averages
            .iter()
            .find(|average| {
                average
                    .predictions
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| fold.as_str() == "avg")
            })
            .unwrap();
        let recomputed = score_regression_aggregated_block(
            &average.predictions,
            &average.y_true,
            &[
                RegressionMetricKind::Mse,
                RegressionMetricKind::Rmse,
                RegressionMetricKind::Mae,
                RegressionMetricKind::R2,
                RegressionMetricKind::Accuracy,
                RegressionMetricKind::BalancedAccuracy,
                RegressionMetricKind::F1,
            ],
        )
        .unwrap();
        let report_index = outcome
            .score_set
            .reports
            .iter()
            .position(|report| {
                report.variant_id.as_ref() == Some(&outcome.selected_variant_id)
                    && report
                        .fold_id
                        .as_ref()
                        .is_some_and(|fold| fold.as_str() == "avg")
            })
            .unwrap();
        let required = outcome.score_set.reports[report_index].metrics.clone();
        let with_metrics = |metrics: BTreeMap<String, f64>| {
            let mut changed = outcome.clone();
            changed.score_set.reports[report_index].metrics = metrics;
            changed.execution_bundle.scores = Some(changed.score_set.clone());
            resign_outcome(&mut changed);
            changed
        };
        with_metrics(required.clone()).validate().unwrap();
        // Any supplied generic extra must be supported and correctly recomputed.
        // No exact metric count, artifact age or version selects this behavior.
        for (name, value) in recomputed
            .metrics
            .iter()
            .filter(|(name, _)| !required.contains_key(*name))
        {
            let mut supplied = required.clone();
            supplied.insert(name.clone(), *value);
            with_metrics(supplied.clone()).validate().unwrap();
            supplied.insert(name.clone(), *value + 0.25);
            assert!(with_metrics(supplied).validate().is_err());
        }
        with_metrics(recomputed.metrics.clone()).validate().unwrap();
        for missing in required.keys() {
            let mut supplied = recomputed.metrics.clone();
            supplied.remove(missing);
            assert!(
                with_metrics(supplied).validate().is_err(),
                "missing required {missing}"
            );
        }
        // A name that this crate does not know is a metric of the host, which alone can compute it.
        for (name, known) in [("rmse:unknown_target", false), ("metric_of_the_host", true)] {
            let mut supplied = required.clone();
            supplied.insert(name.into(), 0.0);
            assert_eq!(with_metrics(supplied).validate().is_ok(), known, "{name}");
        }
        let mut supplied = required.clone();
        let metric = supplied.values_mut().next().unwrap();
        *metric += 0.25;
        assert!(with_metrics(supplied).validate().is_err());
        let mut supplied = required;
        let metric = supplied.values_mut().next().unwrap();
        *metric += f64::EPSILON;
        with_metrics(supplied).validate().unwrap();
    }
}

#[test]
fn selected_training_keeps_the_original_cv_values_without_a_divergent_rerun() {
    let fixture = fixture(true, false);
    let state = Arc::new(CallState::default());
    *state.divergent_rerun.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
    outcome.validate().unwrap();
    assert_eq!(outcome.selected_variant_id, fixture.preferred);
    assert_eq!(state.fit_counts.lock().unwrap()[&fixture.preferred], 2);
    assert_eq!(state.count(Phase::FitCv, "model:base"), 4);
    assert_eq!(state.count(Phase::Refit, "model:base"), 1);
    assert_eq!(outcome.oof_averages.len(), 2);
    for average in &outcome.oof_averages {
        assert_eq!(average.predictions.values, vec![vec![0.0]; 4]);
    }
    assert!(!outcome.outputs[0].predictions.is_empty());
    assert_eq!(store.len(), 1);
}

#[test]
fn late_output_failure_does_not_commit_artifacts() {
    let fixture = fixture(true, false);
    let state = Arc::new(CallState::default());
    *state.invalid_refit_output.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    assert!(run(&fixture, state.clone(), &provider(&fixture), &mut store).is_err());
    assert!(state.count(Phase::FitCv, "model:base") > 0);
    assert_eq!(state.count(Phase::Refit, "model:base"), 1);
    assert!(store.is_empty());
}

#[test]
fn signed_external_test_cohort_is_checked_for_every_binding_before_dispatch() {
    let mut case = fixture(true, false);
    // Give the upstream transform a distinct bound input. Only the second
    // binding will differ in the missing and changed target cases.
    let mut second = case.request.campaign.data_bindings[&node("model:base")][0].clone();
    second.node_id = node("transform:snv");
    second.schema_fingerprint = "e".repeat(64);
    let mut identity = case.request.data_identities[0].clone();
    identity.requirement_key = data_binding_requirement_key(&second.node_id, &second.input_name);
    identity.schema_fingerprint = second.schema_fingerprint.clone();
    identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    case.request.data_identities.push(identity);
    case.request
        .campaign
        .data_bindings
        .insert(second.node_id.clone(), vec![second]);

    let cohort = |target: &str| {
        PredictCohort::from_relations(
            PredictCohortRole::ExternalTest,
            calibration_relations(&[sample("sample:test")]),
            vec!["protein".into()],
            "c".repeat(64),
            Some(target.repeat(64)),
        )
        .unwrap()
    };
    let original = cohort("d");
    let signed = Some(serde_json::json!(original.cohort_fingerprint));
    let none = Some(serde_json::Value::Null);
    let test = Some(original);
    let key = "external_test_cohort_fingerprint";
    for (scope, first, second, refusal) in [
        (None, test.clone(), test.clone(), None),
        (none.clone(), None, None, None),
        (signed.clone(), test.clone(), test.clone(), None),
        (signed.clone(), test.clone(), None, Some("transform:snv.x")),
        (
            signed,
            test.clone(),
            Some(cohort("f")),
            Some("transform:snv.x"),
        ),
        (none, test.clone(), test, Some("model:base.x")),
        (Some(serde_json::json!(false)), None, None, Some(key)),
        (Some(serde_json::json!("short")), None, None, Some(key)),
    ] {
        if let Some(value) = scope {
            case.request.campaign.metadata.insert(key.into(), value);
        }
        rebuild(&mut case);
        let mut provider = InMemoryDataProvider::new(ControllerId::new("provider:test").unwrap());
        for (identity, predict_cohort) in case.request.data_identities.iter().zip([first, second]) {
            provider
                .register_envelope(ExternalDataPlanEnvelope {
                    schema_version: if predict_cohort.is_some() { 2 } else { 1 },
                    schema_fingerprint: identity.schema_fingerprint.clone(),
                    plan_fingerprint: identity.plan_fingerprint.clone(),
                    relation_fingerprint: Some(identity.relation_fingerprint.clone()),
                    coordinator_relations: Some(case.relations.clone()),
                    data_content_fingerprint: Some(identity.data_content_fingerprint.clone()),
                    target_content_fingerprint: Some(identity.target_content_fingerprint.clone()),
                    predict_cohort,
                })
                .unwrap();
        }
        let state = Arc::new(CallState::default());
        let mut store = InMemoryArtifactStore::new();
        let result = run(&case, state.clone(), &provider, &mut store);
        if let Some(reason) = refusal {
            let error = result.unwrap_err();
            assert!(error.to_string().contains(reason), "{error}");
            assert_eq!(state.total(), 0);
            assert!(provider.handle_records().is_empty());
            assert!(store.is_empty());
        } else {
            result.unwrap();
            assert!(state.total() > 0);
        }
    }
}

#[test]
fn provider_identity_and_relation_mismatches_fail_before_controllers() {
    let fixture = fixture(true, false);
    let state = Arc::new(CallState::default());
    let mut bad_identity = fixture.request.data_identities[0].clone();
    bad_identity.data_content_fingerprint = "f".repeat(64);
    bad_identity.identity_fingerprint = "0".repeat(64);
    bad_identity.identity_fingerprint = bad_identity.compute_fingerprint().unwrap();
    let bad_identity_provider = AttestedProvider {
        identity: Some(bad_identity),
        relations: fixture.relations.clone(),
        contradictory_relations: None,
        omit_relations: false,
        next_handle: AtomicU64::new(0),
        numeric_enabled: false,
        numeric_rows: BTreeMap::new(),
        numeric_feature_count: 2,
        native_hpo_oof_target_offsets: BTreeMap::new(),
        fail_native_hpo_trial_id: None,
        masked_targets: BTreeMap::new(),
    };
    let mut store = InMemoryArtifactStore::new();
    assert!(run(&fixture, state.clone(), &bad_identity_provider, &mut store).is_err());
    assert_eq!(state.total(), 0);

    let mut contradictory = relations();
    contradictory.records.pop();
    let bad_relations_provider = AttestedProvider {
        identity: Some(fixture.request.data_identities[0].clone()),
        relations: fixture.relations.clone(),
        contradictory_relations: Some(contradictory),
        omit_relations: false,
        next_handle: AtomicU64::new(0),
        numeric_enabled: false,
        numeric_rows: BTreeMap::new(),
        numeric_feature_count: 2,
        native_hpo_oof_target_offsets: BTreeMap::new(),
        fail_native_hpo_trial_id: None,
        masked_targets: BTreeMap::new(),
    };
    assert!(run(&fixture, state.clone(), &bad_relations_provider, &mut store).is_err());
    assert_eq!(state.total(), 0);

    let mut provider = provider(&fixture);
    provider.omit_relations = true;
    assert!(run(&fixture, state.clone(), &provider, &mut store).is_err());
    assert_eq!(state.total(), 0);
}

#[test]
fn native_training_enforces_controller_influence_capability_scopes() {
    for (capability, kind, requirements) in [
        (
            ControllerCapability::UsesEarlyStopping,
            TrainingInfluenceKind::EarlyStopping,
            early_stopping_requirements(),
        ),
        (
            ControllerCapability::UsesTrainingWeights,
            TrainingInfluenceKind::WeightingResampling,
            full_scope_requirements(TrainingInfluenceKind::WeightingResampling, "weighting"),
        ),
        (
            ControllerCapability::PerformsInternalTuning,
            TrainingInfluenceKind::HpoSelection,
            full_scope_requirements(TrainingInfluenceKind::HpoSelection, "internal_hpo"),
        ),
    ] {
        let mut fixture = fixture(true, false);
        let model_manifest = fixture
            .request
            .controller_manifests
            .iter_mut()
            .find(|manifest| manifest.operator_kind == NodeKind::Model)
            .unwrap();
        model_manifest.capabilities.insert(capability);
        if capability == ControllerCapability::UsesTrainingWeights {
            model_manifest
                .capabilities
                .insert(ControllerCapability::SupportsSampleWeights);
        }
        fixture.request.influence_requirements = requirements;
        rebuild(&mut fixture);

        let state = Arc::new(CallState::default());
        let mut store = InMemoryArtifactStore::new();
        let outcome = run(&fixture, state, &provider(&fixture), &mut store).unwrap();
        assert_eq!(
            outcome
                .training_influence
                .entries
                .iter()
                .filter(|entry| entry.kind == kind && entry.node_id.is_some())
                .count(),
            3,
            "capability {capability:?} must contribute every fold/refit scope"
        );
        outcome.validate().unwrap();
    }
}

#[test]
fn native_training_rejects_missing_or_leaking_controller_influence_before_controllers() {
    assert_preflight_rejected(fixture(true, false), |request| {
        request
            .controller_manifests
            .iter_mut()
            .find(|manifest| manifest.operator_kind == NodeKind::Model)
            .unwrap()
            .capabilities
            .insert(ControllerCapability::UsesEarlyStopping);
    });

    assert_preflight_rejected(fixture(true, false), |request| {
        request
            .controller_manifests
            .iter_mut()
            .find(|manifest| manifest.operator_kind == NodeKind::Model)
            .unwrap()
            .capabilities
            .insert(ControllerCapability::UsesEarlyStopping);
        request.influence_requirements = early_stopping_requirements();
        request.influence_requirements[0].physical_sample_ids = vec![sample("sample:1")];
    });
}

#[test]
fn native_training_persists_runtime_derived_influence_evidence() {
    let fixture = fixture(true, false);
    let projection = fixture.request.project().unwrap();
    let expected = TrainingInfluenceManifest::derive_for_projection(
        &projection,
        &fixture.request,
        &fixture.relations,
    )
    .unwrap();
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state, &provider(&fixture), &mut store).unwrap();

    assert_eq!(outcome.training_influence, expected);
    assert!(outcome.training_influence.entries.iter().any(|entry| {
        entry.kind == TrainingInfluenceKind::HpoSelection
            && entry.node_id.is_none()
            && entry.scope_id.starts_with("select:")
            && entry.group_ids
                == vec![
                    GroupId::new("group:0").unwrap(),
                    GroupId::new("group:1").unwrap(),
                ]
    }));
    assert!(outcome.training_influence.entries.iter().all(|entry| {
        let unique_groups = entry.group_ids.iter().collect::<BTreeSet<_>>();
        !entry.physical_sample_ids.is_empty()
            && unique_groups.len() == entry.group_ids.len()
            && entry.group_ids.windows(2).all(|pair| pair[0] < pair[1])
    }));
    outcome.validate().unwrap();
}

#[test]
fn classification_selection_is_native_when_columns_are_coherent() {
    let mut fixture = fixture(false, false);
    fixture.request.options.selection.metric.name = "balanced_accuracy".to_string();
    fixture.request.options.selection.metric.objective = MetricObjective::Maximize;
    fixture.request.options.outputs[0].prediction_kind = PredictionKind::ClassLabel;
    fixture.request.options.outputs[0].class_labels = vec![vec!["0".to_string(), "1".to_string()]];
    resign_request(&mut fixture.request);
    let projection = fixture.request.project().unwrap();
    fixture.preferred = projection.plan.variants[0].variant_id.clone();
    fixture.influence = influence_manifest(&fixture.request, &projection, &fixture.relations);
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut store,
    )
    .unwrap();
    assert_eq!(
        outcome.score_set.selection_metric.as_deref(),
        Some("balanced_accuracy")
    );
    assert_eq!(
        outcome.outputs[0].binding.prediction_kind,
        PredictionKind::ClassLabel
    );
    assert_eq!(outcome.selected_variant_id, fixture.preferred);
    for report in &outcome.score_set.reports {
        assert!(report.target_domain.is_none());
        assert_eq!(
            report
                .metrics
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            [
                "accuracy",
                "accuracy:protein",
                "balanced_accuracy",
                "balanced_accuracy:protein",
                "f1",
                "f1:protein"
            ]
        );
    }
}

#[test]
fn parallel_threads_matches_sequential_selection_and_lineage() {
    let sequential = fixture(false, false);
    let mut sequential_store = InMemoryArtifactStore::new();
    let sequential_outcome = run(
        &sequential,
        Arc::new(CallState::default()),
        &provider(&sequential),
        &mut sequential_store,
    )
    .unwrap();

    let mut parallel = fixture(false, false);
    parallel.request.options.scheduler.kind = TrainingSchedulerKind::Parallel;
    parallel.request.options.scheduler.backend = Some(TrainingSchedulerBackend::Threads);
    parallel.request.options.scheduler.workers = 2;
    parallel.request.options.resources.cpu_threads = 2;
    rebuild(&mut parallel);
    let mut parallel_store = InMemoryArtifactStore::new();
    let parallel_outcome = run(
        &parallel,
        Arc::new(CallState::default()),
        &provider(&parallel),
        &mut parallel_store,
    )
    .unwrap();
    parallel_outcome.validate().unwrap();
    assert_eq!(
        parallel_outcome.selected_variant_id,
        sequential_outcome.selected_variant_id
    );
    assert_eq!(parallel_outcome.score_set, sequential_outcome.score_set);
    assert_eq!(parallel_outcome.outputs, sequential_outcome.outputs);
    assert_eq!(parallel_outcome.lineage, sequential_outcome.lineage);
}

#[test]
fn unsupported_options_are_never_silently_ignored() {
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.resources.memory_bytes = Some(1024)
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.resources.wall_time_ms = Some(1000)
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.resources.cpu_threads = 2
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.refit_strategy = Some(RefitStrategy::RefitEnsemble)
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.selection.reduction_id = Some("reduction:test".to_string())
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.selection.stacking_fit_contract = Some(StackingFitContract {
            meta_training_features: MetaTrainingFeatures::Oof,
            inference_features: InferenceFeatures::RefitBasePredictions,
            selection_protocol: SelectionProtocol::Nested,
            meta_row_domain: MetaRowDomain::Sample,
            final_reduction_id: None,
            unsafe_allow_reuse_oof: false,
        })
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.selection.require_finite = false
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.selection.evaluation_scope = Some(EvaluationScope::Holdout)
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.selection.required_metric_level = Some(PredictionLevel::Group)
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.selection.refit_slot_plan = Some(RefitSlotPlan {
            strategy: RefitStrategy::RefitOne,
            selection_level: PredictionLevel::Group,
            member_count: 1,
            selection_metric: request.options.selection.metric.clone(),
            reduction_id: None,
        })
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.scheduler.kind = TrainingSchedulerKind::Parallel;
        request.options.scheduler.backend = Some(TrainingSchedulerBackend::Processes);
        request.options.scheduler.workers = 2;
        request.options.resources.cpu_threads = 2;
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.parameter_patches.push(ParameterPatch {
            schema_version: PARAMETER_PATCH_SCHEMA_VERSION,
            node_id: node("model:base"),
            namespace: ParameterNamespace::Operator,
            path: vec!["n_estimators".to_string()],
            value: serde_json::json!(20),
        });
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.outputs[0].prediction_kind = PredictionKind::ClassProbability;
        request.options.outputs[0].output_order = OutputOrder::TargetMajorClassMinor;
        request.options.outputs[0].class_labels = vec![vec!["0".to_string(), "1".to_string()]];
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.outputs[0].prediction_kind = PredictionKind::DecisionScore;
    });
    assert_preflight_rejected(fixture(true, false), |request| {
        request.options.selection.metric.name = "accuracy".to_string();
        request.options.selection.metric.objective = MetricObjective::Maximize;
    });
}

#[test]
fn gpu_resources_are_forwarded_unchanged_to_every_training_task() {
    let mut fixture = fixture(true, false);
    fixture.request.options.resources.gpu_devices = vec!["cuda:0".to_string()];
    rebuild(&mut fixture);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
    outcome.validate().unwrap();
    let observed = state.observed_resources.lock().unwrap();
    assert!(!observed.is_empty());
    assert!(observed
        .iter()
        .all(|resources| resources.as_ref() == Some(&fixture.request.options.resources)));
}

#[test]
fn partial_predictor_closure_and_legacy_multi_prediction_ports_fail_closed() {
    let mut partial = fixture(true, false);
    let mut unused = partial.request.graph.nodes[0].clone();
    unused.id = node("transform:unused");
    unused.seed_label = Some("unused".to_string());
    partial.request.graph.nodes.push(unused);
    rebuild(&mut partial);
    let partial_state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let error = run(
        &partial,
        partial_state.clone(),
        &provider(&partial),
        &mut store,
    )
    .unwrap_err();
    assert!(error.to_string().contains("predictor closure"));
    assert_eq!(partial_state.total(), 0);

    let mut multi_port = fixture(true, false);
    let mut extra = multi_port
        .request
        .graph
        .nodes
        .iter()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .ports
        .outputs[0]
        .clone();
    extra.name = "probability".to_string();
    multi_port
        .request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .ports
        .outputs
        .push(extra.clone());
    multi_port
        .request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:model.mock")
        .unwrap()
        .output_ports
        .push(extra);
    multi_port.request.options.outputs[0].port_name = Some("oof".to_string());
    resign_request(&mut multi_port.request);
    let multi_state = Arc::new(CallState::default());
    let error = run(
        &multi_port,
        multi_state.clone(),
        &provider(&multi_port),
        &mut store,
    )
    .unwrap_err();
    assert!(error.to_string().contains("without producer_port"));
    assert!(multi_state.total() > 0);

    let mut upstream_multi = fixture(true, true);
    let mut extra = upstream_multi
        .request
        .graph
        .nodes
        .iter()
        .find(|node| node.id.as_str() == "transform:snv")
        .unwrap()
        .ports
        .outputs
        .iter()
        .find(|port| port.kind == PortKind::Prediction)
        .unwrap()
        .clone();
    extra.name = "oof_aux_second".to_string();
    upstream_multi
        .request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "transform:snv")
        .unwrap()
        .ports
        .outputs
        .push(extra.clone());
    upstream_multi
        .request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:transform.mock")
        .unwrap()
        .output_ports
        .push(extra);
    rebuild(&mut upstream_multi);
    let upstream_state = Arc::new(CallState::default());
    let error = run(
        &upstream_multi,
        upstream_state.clone(),
        &provider(&upstream_multi),
        &mut store,
    )
    .unwrap_err();
    assert!(error.to_string().contains("without producer_port"));
    assert!(upstream_state.total() > 0);
}

#[test]
fn explicit_multi_prediction_port_output_binds_requested_port_only() {
    let mut fixture = fixture(true, false);
    let mut extra = fixture
        .request
        .graph
        .nodes
        .iter()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .ports
        .outputs[0]
        .clone();
    extra.name = "probability".to_string();
    fixture
        .request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id.as_str() == "model:base")
        .unwrap()
        .ports
        .outputs
        .push(extra.clone());
    fixture
        .request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:model.mock")
        .unwrap()
        .output_ports
        .push(extra);
    fixture.request.options.outputs[0].port_name = Some("oof".to_string());
    rebuild(&mut fixture);

    let state = Arc::new(CallState::default());
    *state.emit_explicit_model_ports.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state, &provider(&fixture), &mut store).unwrap();
    assert_eq!(outcome.outputs.len(), 1);
    let output = &outcome.outputs[0];
    assert_eq!(output.binding.node_id.as_str(), "model:base");
    assert_eq!(output.binding.port_name, "oof");
    assert!(output.observation_predictions.is_empty());
    assert!(output.aggregated_predictions.is_empty());
    assert!(!output.predictions.is_empty());
    assert!(output.predictions.iter().all(|block| {
        block.producer_node.as_str() == "model:base"
            && block.producer_port.as_deref() == Some("oof")
            && block.partition == PredictionPartition::Final
            && block.fold_id.is_none()
    }));
    assert!(outcome
        .score_set
        .reports
        .iter()
        .any(|report| report.producer_node.as_str() == "model:base"
            && report.producer_port.as_deref() == Some("probability")));
}

#[test]
fn identifiers_controllers_diagnostics_and_store_are_prevalidated() {
    let fixture = fixture(true, false);
    let provider = provider(&fixture);

    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    assert!(run_custom(
        &fixture,
        state.clone(),
        &provider,
        &mut store,
        "not a portable id",
        BTreeMap::new(),
        true,
    )
    .is_err());
    assert_eq!(state.total(), 0);

    assert!(run_custom(
        &fixture,
        state.clone(),
        &provider,
        &mut store,
        "outcome:test.preflight",
        BTreeMap::from([(
            "bad".to_string(),
            serde_json::json!({"handle": 7, "owner_controller": "controller:model.mock"}),
        )]),
        true,
    )
    .is_err());
    assert_eq!(state.total(), 0);

    assert!(run_custom(
        &fixture,
        state.clone(),
        &provider,
        &mut store,
        "outcome:test.preflight",
        BTreeMap::new(),
        false,
    )
    .is_err());
    assert_eq!(state.total(), 0);

    let record = RefitArtifactRecord {
        node_id: node("model:base"),
        controller_id: ControllerId::new("controller:model.mock").unwrap(),
        artifact: ArtifactRef {
            id: ArtifactId::new("artifact:preexisting").unwrap(),
            kind: "test".to_string(),
            controller_id: ControllerId::new("controller:model.mock").unwrap(),
            backend: None,
            uri: None,
            content_fingerprint: None,
            size_bytes: Some(1),
            plugin: None,
            plugin_version: None,
            abi_major: None,
            abi_min_minor: None,
            native_predictor_descriptor: None,
            native_estimator_descriptor: None,
        },
        params_fingerprint: "a".repeat(64),
        training_loss_fingerprint: None,
        data_requirement_keys: Vec::new(),
        prediction_requirement_keys: Vec::new(),
        fold_id: None,
    };
    store
        .register(
            &record,
            HandleRef {
                handle: 1,
                kind: HandleKind::Artifact,
                owner_controller: ControllerId::new("controller:model.mock").unwrap(),
            },
        )
        .unwrap();
    assert!(run_custom(
        &fixture,
        state.clone(),
        &provider,
        &mut store,
        "outcome:test.preflight",
        BTreeMap::new(),
        true,
    )
    .is_err());
    assert_eq!(state.total(), 0);
}

fn set_transform_manifest(fixture: &mut Fixture, mutate: impl Fn(&mut ControllerManifest)) {
    for manifest in &mut fixture.request.controller_manifests {
        if manifest.controller_id.as_str() == "controller:transform.mock" {
            mutate(manifest);
        }
    }
    rebuild(fixture);
}

// A stateless transform whose `artifact_policy` is `ReplayRequired` still carries
// no reloadable inference state: retained state is required for
// `Stateful || EmitsArtifacts` only, never for `ReplayRequired` or `fit_scope`.
// It therefore has no refit artifact yet keeps the completed-refit outcome
// PREDICT-replayable — a real integration proof, not a pure fact-table case.
#[test]
fn completed_refit_stateless_replay_required_node_needs_no_artifact() {
    let mut fixture = fixture(true, false);
    set_transform_manifest(&mut fixture, |manifest| {
        manifest.artifact_policy = ArtifactPolicy::ReplayRequired;
    });
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut store,
    )
    .unwrap();
    outcome.validate().unwrap();
    let transform = &outcome.effective_plan.node_plans[&node("transform:snv")];
    assert_eq!(transform.artifact_policy, ArtifactPolicy::ReplayRequired);
    assert!(!transform
        .controller_capabilities
        .contains(&ControllerCapability::Stateful));
    assert!(!transform
        .controller_capabilities
        .contains(&ControllerCapability::EmitsArtifacts));
    assert!(!outcome
        .execution_bundle
        .refit_artifacts
        .iter()
        .any(|artifact| artifact.node_id.as_str() == "transform:snv"));
    assert_eq!(outcome.replayable_phases, vec![Phase::Predict]);
}

// A `Stateful` node that emits no artifact requires retained inference state but
// has no retained artifact (only `EmitsArtifacts` nodes produce refit artifacts),
// so the honest completed-refit answer is [] — never a false PREDICT.
#[test]
fn completed_refit_stateful_non_emitter_without_artifact_derives_empty() {
    let mut fixture = fixture(true, false);
    set_transform_manifest(&mut fixture, |manifest| {
        manifest.capabilities.insert(ControllerCapability::Stateful);
    });
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut store,
    )
    .unwrap();
    outcome.validate().unwrap();
    let transform = &outcome.effective_plan.node_plans[&node("transform:snv")];
    assert!(transform
        .controller_capabilities
        .contains(&ControllerCapability::Stateful));
    assert!(!outcome
        .execution_bundle
        .refit_artifacts
        .iter()
        .any(|artifact| artifact.node_id.as_str() == "transform:snv"));
    assert!(outcome.replayable_phases.is_empty());
}

// The completed-refit outcome advertises exactly [PREDICT]; a re-signed outcome
// forging a stronger or weaker replay claim is rejected by re-derivation.
#[test]
fn refit_outcome_rejects_forged_replay_claims_even_when_resigned() {
    let fixture = fixture(true, false);
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut store,
    )
    .unwrap();
    assert_eq!(outcome.replayable_phases, vec![Phase::Predict]);

    // Advertising EXPLAIN (model.mock does not support it) is refused.
    let mut explain_claim = outcome.clone();
    explain_claim.replayable_phases = vec![Phase::Predict, Phase::Explain];
    resign_outcome(&mut explain_claim);
    let error = explain_claim.validate().unwrap_err();
    assert!(
        error.to_string().contains("replayable_phases do not match"),
        "{error}"
    );

    // A completed refit re-advertising REFIT is refused.
    let mut refit_claim = outcome.clone();
    refit_claim.replayable_phases = vec![Phase::Refit];
    resign_outcome(&mut refit_claim);
    let error = refit_claim.validate().unwrap_err();
    assert!(
        error.to_string().contains("replayable_phases do not match"),
        "{error}"
    );

    // Dropping the honest PREDICT is refused too — [] is not honest here.
    let mut empty_claim = outcome;
    empty_claim.replayable_phases = Vec::new();
    resign_outcome(&mut empty_claim);
    let error = empty_claim.validate().unwrap_err();
    assert!(
        error.to_string().contains("replayable_phases do not match"),
        "{error}"
    );
}

// Re-signing the outer outcome fingerprint cannot launder plan topology or
// adjacency drift: the embedded ExecutionPlan is independently re-validated
// (canonical topological order and edge-derived input/output adjacency).
#[test]
fn re_signed_plan_topology_and_adjacency_drift_are_rejected() {
    let fixture = fixture(true, false);
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut store,
    )
    .unwrap();

    let mut topology = outcome.clone();
    topology
        .effective_plan
        .graph_plan
        .topological_order
        .reverse();
    resign_outcome(&mut topology);
    let error = topology.validate().unwrap_err();
    assert!(error.to_string().contains("topological"), "{error}");

    let mut adjacency = outcome;
    adjacency
        .effective_plan
        .node_plans
        .get_mut(&node("model:base"))
        .unwrap()
        .input_nodes
        .clear();
    resign_outcome(&mut adjacency);
    let error = adjacency.validate().unwrap_err();
    assert!(
        error.to_string().contains("input/output adjacency"),
        "{error}"
    );
}

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn portable_package_independently_requires_predict_replayability() {
    let mut package: PortablePredictorPackage = serde_json::from_str(PACKAGE_FIXTURE).unwrap();
    package.validate().unwrap();

    let controller_id = ControllerId::new("controller:augmentation.mock").unwrap();
    package
        .effective_plan
        .controller_manifests
        .get_mut(&controller_id)
        .unwrap()
        .supported_phases
        .remove(&Phase::Predict);
    for node_plan in package.effective_plan.node_plans.values_mut() {
        if node_plan.controller_id == controller_id {
            node_plan.supported_phases.remove(&Phase::Predict);
        }
    }
    package.effective_plan.controller_fingerprint =
        legacy_serde_fingerprint(&package.effective_plan.controller_manifests);
    package.execution_bundle.controller_fingerprint =
        package.effective_plan.controller_fingerprint.clone();
    package.template.controller_manifests = package.effective_plan.controller_manifests.clone();
    package.template.template_fingerprint = "0".repeat(64);
    package.template.template_fingerprint = package.template.compute_fingerprint().unwrap();
    package.training_outcome.effective_plan_fingerprint =
        typed_fingerprint(&package.effective_plan);
    package.training_outcome.execution_bundle_fingerprint =
        typed_fingerprint(&package.execution_bundle);
    package.package_fingerprint = "0".repeat(64);
    package.package_fingerprint = package.compute_fingerprint().unwrap();

    let error = package.validate().unwrap_err();
    assert!(error.to_string().contains("PREDICT-replayable"), "{error}");
}

#[test]
fn trained_target_missing_packages_preserve_external_test_refusal_precedence() {
    struct ReplayProvider<'a> {
        inner: &'a AttestedProvider,
        cohort: PredictCohort,
        calls: AtomicU64,
    }

    impl RuntimeDataProvider for ReplayProvider<'_> {
        fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.materialize(request)
        }

        fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.make_view(request)
        }

        fn training_data_identity(
            &self,
            binding: &DataBinding,
        ) -> Result<Option<TrainingDataIdentity>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.training_data_identity(binding)
        }

        fn coordinator_relations(&self, binding: &DataBinding) -> Result<Option<Relations>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.inner.coordinator_relations(binding)
        }

        fn predict_cohort(
            &self,
            _binding: &DataBinding,
            _phase: Phase,
        ) -> Result<Option<PredictCohort>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Some(self.cohort.clone()))
        }
    }

    for keep_missing_in_relations in [true, false] {
        let mut case = fixture(true, false);
        let missing = sample("sample:4");
        let split = case.request.campaign.split_invocation.as_mut().unwrap();
        split.fold_set = Some(
            split
                .fold_set
                .as_ref()
                .unwrap()
                .exclude_target_missing(&BTreeSet::from([missing.clone()]))
                .unwrap()
                .into(),
        );
        if !keep_missing_in_relations {
            case.relations
                .records
                .retain(|relation| relation.sample_id != missing);
        }
        let relation_fingerprint = case.relations.fingerprint().unwrap();
        for binding in case.request.campaign.data_bindings.values_mut().flatten() {
            binding.relation_fingerprint = Some(relation_fingerprint.clone());
        }
        for identity in &mut case.request.data_identities {
            identity.relation_fingerprint = relation_fingerprint.clone();
            identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
        }
        rebuild(&mut case);

        let state = Arc::new(CallState::default());
        state
            .scoped_validation_samples
            .lock()
            .unwrap()
            .insert(FoldId::new("fold:1").unwrap(), vec![sample("sample:3")]);
        *state.refit_sample_ids.lock().unwrap() = Some(vec![
            sample("sample:1"),
            sample("sample:2"),
            sample("sample:3"),
        ]);
        let mut store = InMemoryArtifactStore::new();
        // Produce the complete outcome through execute_training; do not forge
        // a target-missing FoldSet into an already trained package.
        let source = run(&case, state.clone(), &provider(&case), &mut store)
            .expect("genuine target-missing source training must succeed");
        source.validate().unwrap();
        assert_eq!(
            source
                .effective_plan
                .fold_set
                .as_ref()
                .unwrap()
                .target_missing_sample_ids,
            vec![missing.clone()]
        );
        assert!(state.count(Phase::FitCv, "model:base") > 0);
        assert_eq!(state.count(Phase::Refit, "model:base"), 1);
        assert!(source
            .outputs
            .iter()
            .flat_map(|output| &output.predictions)
            .all(|block| !block.sample_ids.contains(&missing)));
        let package = source
            .to_portable_predictor_package(
                "predictor:target-missing.authority",
                FittedArtifactMode::AllowHostSidecar,
                ArtifactLoadMode::HostSidecar,
            )
            .unwrap();
        package.validate().unwrap();
        let package =
            PortablePredictorPackage::from_json(&serde_json::to_string(&package).unwrap()).unwrap();
        let loaded = package
            .clone()
            .load_with(|record| {
                store
                    .get(&record.artifact.id)
                    .map(|stored| stored.handle.clone())
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation(format!(
                            "missing target-missing fixture sidecar `{}`",
                            record.artifact.id
                        ))
                    })
            })
            .unwrap();
        let request = replay_request(&source, Phase::Predict);
        let controllers = controllers(&case, state.clone(), true);
        *state.predict_sample_ids.lock().unwrap() = Some(vec![missing.clone()]);
        let current_provider = provider(&case);
        for role in [
            PredictCohortRole::ExternalTest,
            PredictCohortRole::Inference,
        ] {
            let cohort = PredictCohort::from_relations(
                role,
                Relations::from(SampleRelationSet {
                    records: vec![SampleRelation::new(
                        ObservationId::new("observation:target-missing.predict").unwrap(),
                        missing.clone(),
                    )],
                }),
                vec!["protein".to_string()],
                "c".repeat(64),
                (role == PredictCohortRole::ExternalTest).then(|| "d".repeat(64)),
            )
            .unwrap();
            let mut envelopes = replay_envelopes_with_relations(&source, &case.relations);
            for envelope in envelopes.values_mut() {
                envelope.schema_version = EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V2;
                envelope.data_content_fingerprint = Some(cohort.data_content_fingerprint.clone());
                envelope.target_content_fingerprint = cohort.target_content_fingerprint.clone();
                envelope.predict_cohort = Some(cohort.clone());
            }
            let replay_provider = ReplayProvider {
                inner: &current_provider,
                cohort,
                calls: AtomicU64::new(0),
            };
            let before = state.total();
            let result = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
                predictor: &loaded,
                request: &request,
                outcome_id: "outcome:target-missing.replay".into(),
                run_id: RunId::new("run:target-missing.replay").unwrap(),
                controllers: &controllers,
                data_provider: &replay_provider,
                data_envelopes: &envelopes,
                warnings: Vec::new(),
                diagnostics: BTreeMap::new(),
            });
            if role == PredictCohortRole::ExternalTest {
                let error = result.unwrap_err().to_string();
                let expected = if keep_missing_in_relations {
                    "external_test predict cohort overlaps CV relation identity closure `sample:4`"
                } else {
                    "external_test predict cohort contains target-missing sample or origin `sample:4`; predict it through an inference cohort"
                };
                assert_eq!(
                    error,
                    DagMlError::CampaignValidation(expected.to_string()).to_string()
                );
                if keep_missing_in_relations {
                    assert!(!error.contains("target-missing"), "{error}");
                }
                assert_eq!(state.total() - before, 0, "controller callbacks on refusal");
                assert_eq!(
                    replay_provider.calls.load(Ordering::SeqCst),
                    0,
                    "provider callbacks on refusal"
                );
            } else {
                let replay = result.expect("target-missing inference must succeed");
                replay.validate_against_package(&package, &request).unwrap();
                assert_eq!(
                    replay.outputs[0].predictions[0].sample_ids,
                    vec![missing.clone()]
                );
                assert!(state.total() > before, "inference controller callbacks");
                assert!(replay_provider.calls.load(Ordering::SeqCst) > 0);
            }
        }
    }
}

#[test]
fn d8_training_outcome_exports_loadable_host_sidecar_package() {
    let fixture = fixture(true, false);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state, &provider(&fixture), &mut store).unwrap();
    assert_eq!(outcome.refit.status, TrainingRefitStatus::Completed);
    assert!(!outcome.execution_bundle.refit_artifacts.is_empty());

    let package = outcome
        .to_portable_predictor_package(
            "predictor:package.d8.host_sidecar",
            FittedArtifactMode::AllowHostSidecar,
            ArtifactLoadMode::HostSidecar,
        )
        .unwrap();
    assert_eq!(
        package.schema_version,
        PORTABLE_PREDICTOR_PACKAGE_SCHEMA_VERSION
    );
    package.validate().unwrap();
    assert_eq!(
        package.artifact_bindings.len(),
        outcome.execution_bundle.refit_artifacts.len()
    );
    assert!(package
        .artifact_bindings
        .iter()
        .all(|binding| binding.load_mode == ArtifactLoadMode::HostSidecar));
    assert_eq!(
        package.training_outcome.outcome_fingerprint,
        outcome.outcome_fingerprint
    );
    assert_eq!(
        package
            .output_bindings
            .iter()
            .map(|binding| binding.binding_fingerprint.clone())
            .collect::<Vec<_>>(),
        outcome
            .outputs
            .iter()
            .map(|output| output.binding.binding_fingerprint.clone())
            .collect::<Vec<_>>()
    );

    let json = serde_json::to_string(&package).unwrap();
    let parsed = PortablePredictorPackage::from_json(&json).unwrap();
    let loaded = parsed
        .clone()
        .load_with(|record| Ok(format!("sidecar:{}", record.artifact.id)))
        .unwrap();
    for binding in &parsed.artifact_bindings {
        assert_eq!(
            loaded.artifact(&binding.artifact_id).unwrap(),
            &format!("sidecar:{}", binding.artifact_id)
        );
    }

    let mut stale = parsed;
    stale
        .execution_bundle
        .metadata
        .insert("stale_bundle".to_string(), serde_json::json!(true));
    stale.package_fingerprint = "0".repeat(64);
    stale.package_fingerprint = stale.compute_fingerprint().unwrap();
    let error = stale.validate().unwrap_err();
    assert!(
        error.to_string().contains("execution bundle content"),
        "{error}"
    );
}

#[test]
fn d8_loaded_predictor_replays_predict_without_source_training_outcome() {
    let mut fixture = fixture(true, false);
    add_model_probability_port(&mut fixture);
    add_explain_support(&mut fixture);
    let state = Arc::new(CallState {
        predict_class_decisions: true,
        ..Default::default()
    });
    *state.emit_explicit_model_ports.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    let source = run(&fixture, state.clone(), &provider(&fixture), &mut store)
        .expect("source training outcome");
    let package = source
        .to_portable_predictor_package(
            "predictor:package.d8.stateless",
            FittedArtifactMode::AllowHostSidecar,
            ArtifactLoadMode::HostSidecar,
        )
        .unwrap();
    let loaded = package
        .clone()
        .load_with(|record| {
            store
                .get(&record.artifact.id)
                .map(|handle_record| handle_record.handle.clone())
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "missing sidecar handle for `{}`",
                        record.artifact.id
                    ))
                })
        })
        .unwrap();

    let current_relation = current_replay_relations(&fixture).fingerprint().unwrap();
    let envelopes = replay_envelopes_for_fixture(&source, &fixture);
    let request = replay_request(&source, Phase::Predict);
    let controllers = controllers(&fixture, state.clone(), true);
    let replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &request,
        outcome_id: "replay:loaded.predict.outcome".to_string(),
        run_id: RunId::new("run:loaded.predict").unwrap(),
        controllers: &controllers,
        data_provider: &current_replay_provider(&fixture),
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::from([("loaded_package".to_string(), serde_json::json!(true))]),
    })
    .expect("loaded package replay");

    assert_eq!(
        package.schema_version,
        PORTABLE_PREDICTOR_PACKAGE_SCHEMA_VERSION
    );
    assert_eq!(
        replay.schema_version,
        TRAINING_REPLAY_OUTCOME_SCHEMA_VERSION
    );
    assert_eq!(replay.phase, Phase::Predict);
    assert_eq!(replay.source_training_outcome, package.training_outcome);
    assert_eq!(
        replay.replay_request_fingerprint,
        request.request_fingerprint
    );
    assert_eq!(replay.outputs.len(), request.output_binding_ids.len());
    assert!(replay.explanations.is_empty());
    assert!(replay
        .input_data_identities
        .iter()
        .all(|identity| identity.relation_fingerprint == current_relation));
    assert!(replay.outputs.iter().all(|output| {
        output.schema_version == BOUND_TRAINING_OUTPUT_SCHEMA_VERSION
            && !output.predictions.is_empty()
            && output.predictions.iter().all(|block| {
                block.partition == PredictionPartition::Final
                    && block.fold_id.is_none()
                    && block.producer_port.as_deref() == Some(output.binding.port_name.as_str())
            })
    }));
    assert_eq!(replay.classification_probabilities.len(), 1);
    assert_eq!(
        replay.classification_probabilities[0].sample_ids,
        replay.outputs[0].predictions[0].sample_ids
    );
    replay
        .validate_against_package(loaded.package(), &request)
        .unwrap();
    assert!(state.count(Phase::Predict, "model:base") > 0);

    let mut explain_request = request.clone();
    explain_request.phase = Phase::Explain;
    explain_request.request_fingerprint = "0".repeat(64);
    explain_request.request_fingerprint = explain_request.compute_fingerprint().unwrap();
    let replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &explain_request,
        outcome_id: "replay:loaded.explain.outcome".to_string(),
        run_id: RunId::new("run:loaded.explain").unwrap(),
        controllers: &controllers,
        data_provider: &current_replay_provider(&fixture),
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("loaded package explain replay");
    assert_eq!(replay.phase, Phase::Explain);
    assert!(replay.outputs.is_empty());
    assert_eq!(replay.explanation_block_count, replay.explanations.len());
    assert!(replay.explanations.iter().any(|block| {
        block.producer_node.as_str() == "model:base"
            && block.producer_port.as_deref() == Some("oof")
            && block.method == "fixture_explain"
    }));
    replay
        .validate_against_package(loaded.package(), &explain_request)
        .unwrap();
    assert!(state.count(Phase::Explain, "model:base") > 0);
}

#[test]
fn native_mean_final_output_trains_packages_and_replays_upstream_fitted_artifacts() {
    struct MergeGuard {
        id: ControllerId,
        calls: Arc<AtomicU64>,
    }
    impl RuntimeController for MergeGuard {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }
        fn invoke(&self, _task: &NodeTask) -> Result<NodeResult> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(DagMlError::RuntimeValidation(
                "native mean must never invoke a host reducer".to_string(),
            ))
        }
    }
    struct BranchController(TrainingController);
    impl RuntimeController for BranchController {
        fn controller_id(&self) -> &ControllerId {
            self.0.controller_id()
        }
        fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
            if task.phase == Phase::Predict {
                assert!(
                    !task.artifact_inputs.is_empty(),
                    "each branch reloads its fitted state"
                );
            }
            let mut result = self.0.invoke(task)?;
            if task.node_plan.node_id.as_str() == "model:peer" {
                let mut handle = result.outputs.remove("x_out").unwrap();
                handle.kind = HandleKind::Prediction;
                result.outputs.insert("oof".to_string(), handle);
            }
            let offset = if task.node_plan.node_id.as_str() == "model:base" {
                2.0
            } else {
                6.0
            };
            for block in &mut result.predictions {
                for row in block.values.iter_mut() {
                    row[0] += offset;
                }
            }
            Ok(result)
        }
    }
    struct BranchProvider {
        inner: AttestedProvider,
        identities: BTreeMap<String, TrainingDataIdentity>,
    }
    impl RuntimeDataProvider for BranchProvider {
        fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
            self.inner.materialize(request)
        }
        fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
            self.inner.make_view(request)
        }
        fn training_data_identity(
            &self,
            binding: &DataBinding,
        ) -> Result<Option<TrainingDataIdentity>> {
            Ok(self
                .identities
                .get(&data_binding_requirement_key(
                    &binding.node_id,
                    &binding.input_name,
                ))
                .cloned())
        }
        fn coordinator_relations(&self, binding: &DataBinding) -> Result<Option<Relations>> {
            self.inner.coordinator_relations(binding)
        }
    }
    let mut fixture = fixture(true, false);
    fixture.request.campaign.generation.dimensions.clear();
    fixture.request.campaign.generation.strategy = GenerationStrategy::None;
    fixture.request.campaign.shape_plans.clear();
    fixture
        .request
        .graph
        .nodes
        .retain(|node| node.id.as_str() == "model:base");
    fixture.request.graph.edges.clear();
    let mut peer = fixture.request.graph.nodes[0].clone();
    peer.id = node("model:peer");
    fixture.request.graph.nodes.push(peer);
    let mut binding = fixture.request.campaign.data_bindings[&node("model:base")][0].clone();
    binding.node_id = node("model:peer");
    fixture
        .request
        .campaign
        .data_bindings
        .insert(node("model:peer"), vec![binding.clone()]);
    let mut identity = fixture.request.data_identities[0].clone();
    identity.requirement_key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
    identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    fixture.request.data_identities.push(identity);
    fixture
        .request
        .data_identities
        .sort_by(|a, b| a.requirement_key.cmp(&b.requirement_key));
    fixture.request.graph.nodes.push(serde_json::from_value(serde_json::json!({
        "id":"merge:mean", "kind":"prediction_join", "operator":{"type":"NativeMean"}, "params":{},
        "ports":{"inputs":[{"name":"oof","kind":"prediction","representation":null,"cardinality":"many","description":""}],
                 "outputs":[{"name":"oof","kind":"prediction","representation":null,"cardinality":"one","description":""}]},
        "metadata":{"merge_mode":"fusion","refit_prediction_partition":"final","controller_id":"controller:merge.native"}, "seed_label":null
    })).unwrap());
    for source in ["model:base", "model:peer"] {
        fixture.request.graph.edges.push(EdgeSpec {
            source: PortRef {
                node_id: node(source),
                port_name: "oof".to_string(),
            },
            target: PortRef {
                node_id: node("merge:mean"),
                port_name: "oof".to_string(),
            },
            contract: EdgeContract {
                requires_oof: true,
                requires_fold_alignment: true,
                ..EdgeContract::new(PortKind::Prediction, None)
            },
        });
    }
    fixture.request.controller_manifests.push(
        dag_ml_core::controller_adapter::HostControllerSpec::new(
            "controller:merge.native",
            "1.0.0",
            NodeKind::PredictionJoin,
        )
        .derive()
        .unwrap(),
    );
    fixture.request.options.outputs[0].node_id = node("merge:mean");
    for (id, source) in [
        ("output:source_a", "model:base"),
        ("output:source_b", "model:peer"),
    ] {
        let mut output = fixture.request.options.outputs[0].clone();
        output.output_id = id.to_string();
        output.node_id = node(source);
        fixture.request.options.outputs.push(output);
    }
    rebuild(&mut fixture);
    let state = Arc::new(CallState::default());
    *state.preferred.lock().unwrap() = Some(fixture.preferred.clone());
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(BranchController(TrainingController {
            id: ControllerId::new("controller:model.mock").unwrap(),
            state: state.clone(),
            emits_predictions: true,
            emits_artifact: true,
            prediction_name: "protein".to_string(),
        })))
        .unwrap();
    // Match the Web controller registry: preflight sees the declared controller,
    // but the native reducer must intercept it before any host invocation.
    let merge_calls = Arc::new(AtomicU64::new(0));
    controllers
        .register(Box::new(MergeGuard {
            id: ControllerId::new("controller:merge.native").unwrap(),
            calls: merge_calls.clone(),
        }))
        .unwrap();
    let training_provider = BranchProvider {
        inner: provider(&fixture),
        identities: fixture
            .request
            .data_identities
            .iter()
            .map(|id| (id.requirement_key.clone(), id.clone()))
            .collect(),
    };
    let mut store = InMemoryArtifactStore::new();
    let source = execute_training(TrainingExecutionInput {
        request: &fixture.request,
        outcome_id: "outcome:native.mean".to_string(),
        run_id: RunId::new("run:native.mean").unwrap(),
        bundle_id: BundleId::new("bundle:native.mean").unwrap(),
        controllers: &controllers,
        data_provider: &training_provider,
        relations: &fixture.relations,
        training_influence: Some(&fixture.influence),
        artifact_store: &mut store,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("native mean completes training with fitted upstream state only");
    assert_eq!(merge_calls.load(Ordering::SeqCst), 0);
    assert_eq!(source.execution_bundle.refit_artifacts.len(), 2);
    assert!(source
        .execution_bundle
        .refit_artifacts
        .iter()
        .all(|record| record.node_id.as_str() != "merge:mean"));
    let package = source
        .to_portable_predictor_package(
            "package:native.mean",
            FittedArtifactMode::AllowHostSidecar,
            ArtifactLoadMode::HostSidecar,
        )
        .unwrap();
    let package =
        PortablePredictorPackage::from_json(&serde_json::to_string(&package).unwrap()).unwrap();
    let loaded = package
        .clone()
        .load_with(|record| Ok(store.get(&record.artifact.id).unwrap().handle.clone()))
        .unwrap();
    let before_fit = state.count(Phase::FitCv, "model:base")
        + state.count(Phase::Refit, "model:base")
        + state.count(Phase::FitCv, "model:peer")
        + state.count(Phase::Refit, "model:peer");
    let request = replay_request(&source, Phase::Predict);
    let replay_provider = BranchProvider {
        inner: current_replay_provider(&fixture),
        identities: training_provider.identities.clone(),
    };
    let replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &request,
        outcome_id: "outcome:native.mean.replay".to_string(),
        run_id: RunId::new("run:native.mean.replay").unwrap(),
        controllers: &controllers,
        data_provider: &replay_provider,
        data_envelopes: &replay_envelopes_for_fixture(&source, &fixture),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("serialized composite package replays native mean");
    assert_eq!(merge_calls.load(Ordering::SeqCst), 0);
    replay
        .validate_against_package(loaded.package(), &request)
        .unwrap();
    for (id, expected) in [
        ("output:prediction", 4.0),
        ("output:source_a", 2.0),
        ("output:source_b", 6.0),
    ] {
        let output = replay
            .outputs
            .iter()
            .find(|output| output.binding.binding_id == id)
            .unwrap();
        assert_eq!(output.predictions.len(), 1);
        assert_eq!(output.predictions[0].partition, PredictionPartition::Final);
        assert_eq!(output.predictions[0].sample_ids.len(), 4);
        assert!(output.predictions[0]
            .values
            .iter()
            .all(|row| row == [expected]));
    }
    assert_eq!(
        before_fit,
        state.count(Phase::FitCv, "model:base")
            + state.count(Phase::Refit, "model:base")
            + state.count(Phase::FitCv, "model:peer")
            + state.count(Phase::Refit, "model:peer")
    );
    assert_eq!(state.count(Phase::Predict, "model:base"), 1);
    assert_eq!(state.count(Phase::Predict, "model:peer"), 1);
    let mut missing_state = package;
    let removed = missing_state
        .execution_bundle
        .refit_artifacts
        .pop()
        .unwrap();
    missing_state
        .artifact_bindings
        .retain(|binding| binding.artifact_id != removed.artifact.id);
    resign_package(&mut missing_state);
    let error = missing_state.validate().unwrap_err();
    assert!(
        error.to_string().contains("PREDICT-replayable"),
        "composite package must retain every upstream fitted state: {error}"
    );
}

#[test]
fn portable_package_replays_all_named_outputs_and_only_explicit_selection() {
    let mut fixture = fixture(true, false);
    add_model_probability_port(&mut fixture);
    fixture.request.options.outputs[0].output_id = "output:source_0".to_string();
    let mut second_output = fixture.request.options.outputs[0].clone();
    second_output.output_id = "output:source_1".to_string();
    second_output.port_name = Some("probability".to_string());
    fixture.request.options.outputs.push(second_output);
    fixture.request.options.selection_output_id = "output:source_0".to_string();
    rebuild(&mut fixture);

    let state = Arc::new(CallState::default());
    *state.emit_explicit_model_ports.lock().unwrap() = true;
    let mut store = InMemoryArtifactStore::new();
    let source = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
    let package = source
        .to_portable_predictor_package(
            "predictor:package.independent_outputs",
            FittedArtifactMode::AllowHostSidecar,
            ArtifactLoadMode::HostSidecar,
        )
        .unwrap();
    let binding_ids = ["output:source_0", "output:source_1"];
    assert_eq!(
        package
            .output_bindings
            .iter()
            .map(|binding| binding.binding_id.as_str())
            .collect::<Vec<_>>(),
        binding_ids
    );
    for binding_id in binding_ids {
        assert_eq!(
            package
                .select_output(binding_id)
                .unwrap()
                .output_binding
                .binding_id,
            binding_id
        );
    }
    assert!(package.select_output("source_0").is_err());

    let loaded = package
        .load_with(|record| {
            store
                .get(&record.artifact.id)
                .map(|handle| handle.handle.clone())
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation("missing sidecar artifact".to_string())
                })
        })
        .unwrap();
    let envelopes = replay_envelopes_for_fixture(&source, &fixture);
    let controllers = controllers(&fixture, state, true);
    let request = replay_request(&source, Phase::Predict);
    let replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &request,
        outcome_id: "replay:independent_outputs.all".to_string(),
        run_id: RunId::new("run:independent_outputs.all").unwrap(),
        controllers: &controllers,
        data_provider: &current_replay_provider(&fixture),
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .unwrap();
    replay
        .validate_against_package(loaded.package(), &request)
        .unwrap();
    assert_eq!(replay.outputs.len(), 2);
    assert_eq!(replay.outputs[0].binding.binding_id, binding_ids[0]);
    assert_eq!(replay.outputs[1].binding.binding_id, binding_ids[1]);
    assert_eq!(
        replay.outputs[0].predictions[0].sample_ids,
        replay.outputs[1].predictions[0].sample_ids
    );
    assert_ne!(
        replay.outputs[0].predictions[0].values,
        replay.outputs[1].predictions[0].values
    );

    let mut selected = request.clone();
    selected.output_binding_ids = vec![binding_ids[1].to_string()];
    selected.request_fingerprint = selected.compute_fingerprint().unwrap();
    let selected_replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &selected,
        outcome_id: "replay:independent_outputs.selected".to_string(),
        run_id: RunId::new("run:independent_outputs.selected").unwrap(),
        controllers: &controllers,
        data_provider: &current_replay_provider(&fixture),
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .unwrap();
    selected_replay
        .validate_against_package(loaded.package(), &selected)
        .unwrap();
    assert_eq!(selected_replay.outputs.len(), 1);
    assert_eq!(
        selected_replay.outputs[0].binding.binding_id,
        binding_ids[1]
    );
}

#[test]
fn loaded_stacking_predict_recomputes_fresh_cohort_without_training_cache() {
    let fixture = fixture(true, true);
    let mut artifact_store = InMemoryArtifactStore::new();
    let source = run(
        &fixture,
        Arc::new(CallState::default()),
        &provider(&fixture),
        &mut artifact_store,
    )
    .expect("stacking source training");
    assert!(!source.execution_bundle.prediction_caches.is_empty());
    let cached_sample_ids = source
        .portable_prediction_caches
        .as_ref()
        .expect("stacking training retains its OOF cache payload")
        .caches
        .iter()
        .flat_map(|payload| payload.blocks.iter())
        .flat_map(|block| block.sample_ids.iter().cloned())
        .collect::<BTreeSet<_>>();

    // The JSON round trip and fresh controller registry model a loaded
    // Package V2 in another process. Its bundle retains signed OOF cache
    // records, but PREDICT must execute the graph on the new cohort and must
    // never turn those training predictions into inference features.
    let package = source
        .to_portable_predictor_package(
            "predictor:package.loaded.stacking",
            FittedArtifactMode::AllowHostSidecar,
            ArtifactLoadMode::HostSidecar,
        )
        .unwrap();
    let parsed = PortablePredictorPackage::from_json(&serde_json::to_string(&package).unwrap())
        .expect("serialized stacking package");
    let loaded = parsed
        .load_with(|record| {
            artifact_store
                .get(&record.artifact.id)
                .map(|stored| stored.handle.clone())
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "missing sidecar handle for `{}`",
                        record.artifact.id
                    ))
                })
        })
        .unwrap();

    let fresh_sample_ids = vec![
        sample("sample:fresh:1"),
        sample("sample:fresh:2"),
        sample("sample:fresh:3"),
    ];
    assert!(fresh_sample_ids
        .iter()
        .all(|sample_id| !cached_sample_ids.contains(sample_id)));
    let fresh_state = Arc::new(CallState::default());
    *fresh_state.predict_sample_ids.lock().unwrap() = Some(fresh_sample_ids.clone());
    let fresh_controllers = controllers(&fixture, fresh_state.clone(), true);
    let fresh_relations = calibration_relations(&fresh_sample_ids);
    let replay = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &replay_request(&source, Phase::Predict),
        outcome_id: "replay:loaded.stacking.fresh".to_string(),
        run_id: RunId::new("run:loaded.stacking.fresh").unwrap(),
        controllers: &fresh_controllers,
        data_provider: &provider(&fixture),
        data_envelopes: &replay_envelopes_with_relations(&source, &fresh_relations),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("loaded stacking predictor must replay the fresh cohort");

    assert!(!replay.prediction_cache_store);
    assert_eq!(replay.outputs.len(), 1);
    assert_eq!(replay.outputs[0].predictions.len(), 1);
    assert_eq!(
        replay.outputs[0].predictions[0].sample_ids,
        fresh_sample_ids
    );
    assert_eq!(fresh_state.count(Phase::Predict, "transform:snv"), 1);
    assert_eq!(fresh_state.count(Phase::Predict, "model:base"), 1);

    let alone = load_from(without_samples(&package, &source), &artifact_store);
    assert!(alone
        .package()
        .execution_bundle
        .prediction_caches
        .is_empty());
    let answer = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &alone,
        request: &replay_request(&source, Phase::Predict),
        outcome_id: "replay:loaded.stacking.fresh".to_string(),
        run_id: RunId::new("run:loaded.stacking.fresh").unwrap(),
        controllers: &fresh_controllers,
        data_provider: &provider(&fixture),
        data_envelopes: &replay_envelopes_with_relations(&source, &fresh_relations),
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .expect("replay of a stack without samples");
    assert_eq!(answer.outputs, replay.outputs);
}

#[cfg(dag_ml_workspace_contract_fixtures)]
fn positional_struct(
    value: &serde_json::Value,
    fields: &[(&str, serde_json::Value)],
) -> serde_json::Value {
    let object = value.as_object().expect("fixture struct is an object");
    serde_json::Value::Array(
        fields
            .iter()
            .map(|(name, default)| {
                object
                    .get(*name)
                    .cloned()
                    .unwrap_or_else(|| default.clone())
            })
            .collect(),
    )
}

#[cfg(dag_ml_workspace_contract_fixtures)]
#[test]
fn standalone_contract_readers_reject_serde_positional_struct_wires() {
    let package: serde_json::Value = serde_json::from_str(PACKAGE_FIXTURE).unwrap();

    let graph = &package["template"]["graph"];
    let graph_sequence = positional_struct(
        graph,
        &[
            ("id", serde_json::Value::Null),
            ("interface", serde_json::json!({})),
            ("nodes", serde_json::json!([])),
            ("edges", serde_json::json!([])),
            ("search_space_fingerprint", serde_json::Value::Null),
            ("metadata", serde_json::json!({})),
        ],
    );
    let permissive_graph: GraphSpec = serde_json::from_value(graph_sequence.clone()).unwrap();
    permissive_graph.validate().unwrap();
    assert!(GraphSpec::from_json(&serde_json::to_string(&graph_sequence).unwrap()).is_err());

    let campaign = &package["template"]["campaign"];
    let campaign_sequence = positional_struct(
        campaign,
        &[
            ("id", serde_json::Value::Null),
            ("root_seed", serde_json::Value::Null),
            ("leakage_policy", serde_json::json!({})),
            ("aggregation_policy", serde_json::json!({})),
            ("split_invocation", serde_json::Value::Null),
            ("generation", serde_json::json!({})),
            ("shape_plans", serde_json::json!({})),
            ("data_bindings", serde_json::json!({})),
            ("branch_view_plans", serde_json::json!([])),
            ("inner_cv", serde_json::Value::Null),
            ("metadata", serde_json::json!({})),
        ],
    );
    let permissive_campaign: CampaignSpec =
        serde_json::from_value(campaign_sequence.clone()).unwrap();
    permissive_campaign.validate().unwrap();
    assert!(CampaignSpec::from_json(&serde_json::to_string(&campaign_sequence).unwrap()).is_err());

    let bundle = &package["execution_bundle"];
    let bundle_fields = [
        ("bundle_id", serde_json::Value::Null),
        ("schema_version", serde_json::json!(1)),
        ("plan_id", serde_json::Value::Null),
        ("graph_fingerprint", serde_json::Value::Null),
        ("campaign_fingerprint", serde_json::Value::Null),
        ("controller_fingerprint", serde_json::Value::Null),
        ("selected_variant_id", serde_json::Value::Null),
        ("selections", serde_json::json!({})),
        ("refit_artifacts", serde_json::json!([])),
        ("prediction_requirements", serde_json::json!([])),
        ("prediction_caches", serde_json::json!([])),
        ("native_hpo_resume_state", serde_json::Value::Null),
        ("native_fold_hpo_state", serde_json::Value::Null),
        ("conformal_calibration", serde_json::Value::Null),
        ("raw_artifact_payloads", serde_json::json!({})),
        ("scores", serde_json::Value::Null),
        ("data_requirements", serde_json::json!([])),
        ("unsafe_flags", serde_json::json!([])),
        ("metadata", serde_json::json!({})),
    ];
    let bundle_sequence = positional_struct(bundle, &bundle_fields);
    let permissive_bundle: ExecutionBundle =
        serde_json::from_value(bundle_sequence.clone()).unwrap();
    permissive_bundle.validate().unwrap();
    assert!(ExecutionBundle::from_json(&serde_json::to_string(&bundle_sequence).unwrap()).is_err());

    let mut nested_bundle = bundle.clone();
    let artifact = nested_bundle["refit_artifacts"][0].clone();
    nested_bundle["refit_artifacts"][0] = positional_struct(
        &artifact,
        &[
            ("node_id", serde_json::Value::Null),
            ("controller_id", serde_json::Value::Null),
            ("artifact", serde_json::Value::Null),
            ("params_fingerprint", serde_json::Value::Null),
            ("training_loss_fingerprint", serde_json::Value::Null),
            ("data_requirement_keys", serde_json::json!([])),
            ("prediction_requirement_keys", serde_json::json!([])),
        ],
    );
    let permissive_nested: ExecutionBundle = serde_json::from_value(nested_bundle.clone()).unwrap();
    permissive_nested.validate().unwrap();
    assert!(ExecutionBundle::from_json(&serde_json::to_string(&nested_bundle).unwrap()).is_err());
}

#[test]
fn nested_group_oof_refit_lineage_retains_exact_signed_inner_runs_after_reload() {
    let mut case = fixture(true, true);
    // Nested stacking consumes only OOF prediction graph inputs. The shared
    // flat fixture also has a transform-to-model Data edge, which is not part
    // of this signed topology. Bind that same attested raw source upstream.
    case.request
        .graph
        .edges
        .retain(|edge| edge.contract.requires_oof);
    case.request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id == self::node("model:base"))
        .unwrap()
        .ports
        .inputs
        .retain(|port| port.kind == PortKind::Prediction);
    let mut raw_bindings = case
        .request
        .campaign
        .data_bindings
        .remove(&node("model:base"))
        .unwrap();
    for binding in &mut raw_bindings {
        binding.node_id = node("transform:snv");
    }
    case.request
        .campaign
        .data_bindings
        .insert(node("transform:snv"), raw_bindings);
    for identity in &mut case.request.data_identities {
        identity.requirement_key = data_binding_requirement_key(&node("transform:snv"), "x");
    }
    // Four distinct attested groups leave two groups in each outer train
    // scope, so both outer-local and full-refit GroupKFold(2) are valid.
    for (index, relation) in case.relations.records.iter_mut().enumerate() {
        relation.group_id = Some(GroupId::new(format!("group:{index}")).unwrap());
    }
    let fingerprint = case.relations.fingerprint().unwrap();
    for binding in case.request.campaign.data_bindings.values_mut().flatten() {
        binding.relation_fingerprint = Some(fingerprint.clone());
    }
    for identity in &mut case.request.data_identities {
        identity.relation_fingerprint = fingerprint.clone();
        identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    }
    let inner = NestedCvSpec::GroupKFold(GroupKFoldSpec { n_splits: 2 });
    case.request.campaign.inner_cv = Some(inner.clone());
    let outer = case
        .request
        .campaign
        .split_invocation
        .as_mut()
        .unwrap()
        .fold_set
        .as_mut()
        .unwrap();
    outer.sample_groups = case
        .relations
        .records
        .iter()
        .map(|relation| {
            (
                relation.sample_id.clone(),
                relation.group_id.clone().unwrap(),
            )
        })
        .collect();
    let outer = outer.clone();
    let meta = case
        .request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id == self::node("model:base"))
        .unwrap();
    meta.metadata.insert(
        "stacking_oof_execution".into(),
        serde_json::json!("nested_oof_v1"),
    );
    meta.metadata.insert(
        "stacking_refit_oof".into(),
        serde_json::json!("partitioned_inner_v1"),
    );
    rebuild(&mut case);

    let refit = inner
        .build_inner_fold_set(
            &FoldAssignment {
                fold_id: FoldId::new("stacking.refit").unwrap(),
                train_sample_ids: outer.sample_ids.clone(),
                validation_sample_ids: Vec::new(),
                metadata: BTreeMap::new(),
            },
            &outer.sample_groups,
        )
        .unwrap();
    let state = Arc::new(CallState::default());
    let mut folds = outer.folds.clone();
    for fold in &outer.folds {
        folds.extend(
            outer
                .nested_fold_set(&inner, fold)
                .unwrap()
                .inner_fold_set
                .folds,
        );
    }
    folds.extend(refit.folds.clone());
    *state.scoped_validation_samples.lock().unwrap() = folds
        .into_iter()
        .map(|fold| (fold.fold_id, fold.validation_sample_ids))
        .collect();
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&case, state.clone(), &provider(&case), &mut store).unwrap();
    assert_reloads(&outcome);
    let refit_ids = refit
        .folds
        .iter()
        .map(|fold| fold.fold_id.clone())
        .collect::<BTreeSet<_>>();
    let full_refit_inner = outcome
        .lineage
        .iter()
        .filter(|record| {
            record.phase == Phase::FitCv
                && record
                    .fold_id
                    .as_ref()
                    .is_some_and(|fold| refit_ids.contains(fold))
        })
        .collect::<Vec<_>>();
    assert_eq!(full_refit_inner.len(), 2);
    assert!(full_refit_inner
        .iter()
        .all(|record| record.node_id == node("transform:snv")));
    for record in &full_refit_inner {
        assert!(state.scoped_calls.lock().unwrap().contains(&(
            record.phase,
            record.node_id.clone(),
            record.fold_id.clone()
        )));
    }
    for mutation in ["missing", "foreign"] {
        let mut forged = outcome.clone();
        let index = forged
            .lineage
            .iter()
            .position(|record| record.record_id == full_refit_inner[0].record_id)
            .unwrap();
        if mutation == "missing" {
            forged.lineage.remove(index);
        } else {
            forged.lineage[index].fold_id =
                Some(FoldId::new("stacking.refit.inner.foreign").unwrap());
        }
        resign_outcome(&mut forged);
        let error =
            TrainingOutcome::from_json(&serde_json::to_string(&forged).unwrap()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("FIT_CV lineage does not exactly cover closure folds"),
            "{mutation}: {error}"
        );
    }

    let flat = fixture(true, false);
    let mut flat_store = InMemoryArtifactStore::new();
    let flat_outcome = run(
        &flat,
        Arc::new(CallState::default()),
        &provider(&flat),
        &mut flat_store,
    )
    .unwrap();
    assert!(flat_outcome
        .outputs
        .iter()
        .all(|output| !output.artifact_only && output.refit_test_cohort.is_none()));
    assert!(flat_outcome.outputs[0]
        .predictions
        .iter()
        .all(|block| block.partition == PredictionPartition::Final));
    TrainingOutcome::from_json(&serde_json::to_string(&flat_outcome).unwrap()).unwrap();
}

#[test]
fn public_replay_outcome_refuses_training_markers_and_empty_prediction_payload() {
    let case = fixture(true, false);
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let source = run(&case, state.clone(), &provider(&case), &mut store).unwrap();
    let controllers = controllers(&case, state, true);
    let request = replay_request(&source, Phase::Predict);
    let envelopes = replay_envelopes_with_relations(&source, &case.relations);
    let replay = execute_attached_training_replay(AttachedTrainingReplayInput {
        source: &source,
        request: &request,
        outcome_id: "replay:training.marker.refusal".into(),
        run_id: RunId::new("run:training.marker.refusal").unwrap(),
        controllers: &controllers,
        data_provider: &provider(&case),
        artifact_store: &store,
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .unwrap();
    replay.validate().unwrap();
    let cohort = PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        Relations::from(SampleRelationSet {
            records: vec![SampleRelation::new(
                ObservationId::new("observation:test").unwrap(),
                sample("sample:test"),
            )],
        }),
        vec!["protein".into()],
        "c".repeat(64),
        Some("d".repeat(64)),
    )
    .unwrap();
    for mutation in ["artifact_only", "test_cohort", "empty"] {
        let mut forged = replay.clone();
        match mutation {
            "artifact_only" => forged.outputs[0].artifact_only = true,
            "test_cohort" => forged.outputs[0].refit_test_cohort = Some(cohort.clone()),
            "empty" => {
                forged.outputs[0].predictions.clear();
                forged.outputs[0].observation_predictions.clear();
                forged.outputs[0].aggregated_predictions.clear();
                forged.prediction_block_count = 0;
                forged.observation_prediction_block_count = 0;
                forged.aggregated_prediction_block_count = 0;
            }
            _ => unreachable!(),
        }
        resign_replay_outcome(&mut forged);
        let error = forged.validate().unwrap_err();
        let expected = if mutation == "empty" {
            "contains no prediction block"
        } else {
            "training-only REFIT markers"
        };
        assert!(error.to_string().contains(expected), "{mutation}: {error}");
        assert!(
            TrainingReplayOutcome::from_json(&serde_json::to_string(&forged).unwrap()).is_err()
        );
    }
}

/// XL03 witnesses use genuine native FIT/REFIT and exported states. Core's
/// container round-trip is exercised separately by the public SDK witness;
/// this lane preserves the registry-only Core dev dependency unchanged.

#[test]
fn holdout_refit_scope_selects_on_the_holdout_and_refits_on_its_training_rows_only() {
    let mut fixture = fixture(true, false);
    {
        let split = fixture.request.campaign.split_invocation.as_mut().unwrap();
        let fold_set = split.fold_set.as_mut().unwrap();
        // fold:0 validates sample:1-2 and trains on sample:3-4.
        fold_set.folds.truncate(1);
        fold_set.partition_mode = FoldPartitionMode::Resampled;
        split.refit_scope = RefitScope::HoldoutTrain;
    }
    rebuild(&mut fixture);
    let train = vec![sample("sample:3"), sample("sample:4")];
    let refit_influence = fixture
        .influence
        .entries
        .iter()
        .filter(|entry| entry.scope_id.starts_with("refit:"))
        .collect::<Vec<_>>();
    assert!(!refit_influence.is_empty());
    for entry in refit_influence {
        assert_eq!(entry.physical_sample_ids, train, "{}", entry.scope_id);
    }

    let execute = |fixture: &Fixture| {
        let state = Arc::new(CallState::default());
        *state.refit_sample_ids.lock().unwrap() = Some(train.clone());
        let mut store = InMemoryArtifactStore::new();
        let outcome = run(fixture, state.clone(), &provider(fixture), &mut store).unwrap();
        (outcome, state)
    };
    let (outcome, state) = execute(&fixture);
    // SELECT ranked both variants on the single holdout fold.
    assert_eq!(outcome.selected_variant_id, fixture.preferred);
    assert!(outcome.score_set.reports.iter().any(|report| report
        .fold_id
        .as_ref()
        .map(FoldId::as_str)
        == Some("avg")
        && report.row_count == 2));
    let holdout = outcome.holdout.as_ref().unwrap();
    assert_eq!(holdout.fold_id.as_str(), "fold:0");
    assert!(
        !holdout.independent_test,
        "two candidates were selected on it"
    );
    assert_eq!(state.count(Phase::Refit, "model:base"), 1);

    // Timings are present, ordered per call, and outside the fingerprint.
    // The FIT_CV fold of each variant, and the REFIT of the selected one.
    let validated = |timing: &&dag_ml_core::NodeTiming| timing.phase == Phase::FitCv;
    let validated = outcome.node_timings.0.iter().filter(validated);
    let validated = validated.map(|timing| timing.variant_id.as_ref().unwrap());
    let all = outcome.variant_records.iter();
    assert_eq!(
        validated.collect::<BTreeSet<_>>(),
        all.map(|record| &record.variant_id).collect()
    );
    assert_eq!(
        outcome
            .node_timings
            .iter()
            .map(|timing| (timing.phase, timing.fold_id.as_ref().map(FoldId::as_str)))
            .collect::<BTreeSet<_>>(),
        BTreeSet::from([(Phase::FitCv, Some("fold:0")), (Phase::Refit, None)])
    );
    let (again, _) = execute(&fixture);
    assert_eq!(outcome.outcome_fingerprint, again.outcome_fingerprint);
    let mut untimed = outcome.clone();
    untimed.node_timings = NodeTimings::default();
    assert_eq!(
        untimed.compute_fingerprint().unwrap(),
        outcome.outcome_fingerprint
    );
    TrainingOutcome::from_json(&serde_json::to_string(&outcome).unwrap()).unwrap();
    let known = |outcome: &TrainingOutcome| {
        let (mode, load) = (
            FittedArtifactMode::AllowHostSidecar,
            ArtifactLoadMode::HostSidecar,
        );
        let package = outcome.to_portable_predictor_package("package:holdout", mode, load);
        let package = package.unwrap();
        let select = |entry: &&TrainingInfluenceEntry| entry.scope_id.starts_with("select:");
        let entries = package.training_influence.as_ref().unwrap().entries.iter();
        assert_eq!(entries.filter(select).count(), 1);
        let seen = package
            .influences()
            .unwrap()
            .flat_map(|entry| entry.physical_sample_ids.clone());
        Vec::from_iter(seen.collect::<BTreeSet<_>>())
    };
    assert_eq!(known(&outcome).len(), 4, "the holdout rows chose the model");

    // One candidate: the holdout score is an independent test score, and its rows are unknown
    // to the model.
    for dimension in &mut fixture.request.campaign.generation.dimensions {
        dimension.choices.truncate(1);
    }
    rebuild(&mut fixture);
    let (single, _) = execute(&fixture);
    assert!(single.variant_records.is_empty());
    assert!(single.holdout.as_ref().unwrap().independent_test);
    assert_eq!(known(&single), train);
}

/// A host split controller: one group holdout whose training rows come back
/// out of sample order, as a selection-order splitter (Kennard-Stone) returns.
struct GroupHoldoutSplitter(ControllerId);

impl RuntimeController for GroupHoldoutSplitter {
    fn controller_id(&self) -> &ControllerId {
        &self.0
    }

    fn invoke(&self, _task: &NodeTask) -> Result<NodeResult> {
        unreachable!("a split controller runs before planning")
    }

    fn invoke_split(
        &self,
        task: &SplitControllerTask,
        _data_provider: &dyn RuntimeDataProvider,
    ) -> Result<SplitControllerResult> {
        // Groups are coded by rank: group:0 holds samples 1-2, group:1 samples 3-4.
        assert_eq!(task.group_codes, Some(vec![0, 0, 1, 1]));
        Ok(SplitControllerResult {
            schema: SPLIT_CONTROLLER_RESULT_SCHEMA.to_string(),
            folds: vec![SplitFoldIndices {
                train: vec![3, 2],
                validation: vec![0, 1],
                repetition: 0,
            }],
        })
    }
}

fn unmaterialized_holdout_fixture() -> Fixture {
    let mut fixture = fixture(true, false);
    {
        let split = fixture.request.campaign.split_invocation.as_mut().unwrap();
        split.controller_id = Some(ControllerId::new("controller:split.group_holdout").unwrap());
        split.params = BTreeMap::from([(
            "method_id".to_string(),
            serde_json::json!("splitters.group_holdout"),
        )]);
        split.fold_set = None;
        split.refit_scope = RefitScope::HoldoutTrain;
    }
    resign_request(&mut fixture.request);
    fixture
}

#[test]
fn initial_full_refit_refuses_unmaterialized_holdout_before_fit() {
    let fixture = unmaterialized_holdout_fixture();
    let mut campaign = fixture.request.campaign.clone();
    campaign.generation = GenerationSpec::default();
    let mut manifests = ControllerRegistry::new();
    for manifest in &fixture.request.controller_manifests {
        manifests.register(manifest.clone()).unwrap();
    }
    let plan = build_execution_plan(
        fixture.request.plan_id.clone(),
        fixture.request.graph.clone(),
        campaign,
        &manifests,
    )
    .unwrap();
    let identity = &fixture.request.data_identities[0];
    let envelope = ExternalDataPlanEnvelope {
        schema_version: 1,
        schema_fingerprint: identity.schema_fingerprint.clone(),
        plan_fingerprint: identity.plan_fingerprint.clone(),
        relation_fingerprint: Some(identity.relation_fingerprint.clone()),
        data_content_fingerprint: Some(identity.data_content_fingerprint.clone()),
        target_content_fingerprint: Some(identity.target_content_fingerprint.clone()),
        coordinator_relations: Some(fixture.relations.clone()),
        predict_cohort: None,
    };
    let sample_ids = fixture
        .relations
        .records
        .iter()
        .map(|record| record.sample_id.clone())
        .collect::<Vec<_>>();
    let provider = ExplicitPhaseDataProvider::new(
        ControllerId::new("controller:data.provider").unwrap(),
        envelope.clone(),
        Some(sample_ids.clone()),
    )
    .unwrap();
    let state = Arc::new(CallState::default());
    let controllers = controllers(&fixture, state.clone(), true);
    let result = execute_initial_full_refit(InitialFullRefitExecutionInput {
        package_id: "package:holdout".into(),
        run_id: RunId::new("run:holdout").unwrap(),
        plan: &plan,
        training_envelope: &envelope,
        training_sample_ids: &sample_ids,
        controllers: &controllers,
        data_provider: &provider,
        root_seed: plan.campaign.root_seed,
        resource_limits: None,
        scheduler: InitialRefitScheduler::Sequential,
    });

    assert_eq!(state.total(), 0, "no controller may fit");
    let error = result
        .err()
        .expect("unmaterialized holdout must be refused");
    assert!(
        matches!(&error, DagMlError::CampaignValidation(message)
            if message.contains("node `split:outer`") && message.contains("split must be materialized first")),
        "{error}"
    );
}

#[test]
fn training_refuses_unmaterialized_holdout_before_fit() {
    let fixture = unmaterialized_holdout_fixture();
    let state = Arc::new(CallState::default());
    let mut store = InMemoryArtifactStore::new();
    let result = run(&fixture, state.clone(), &provider(&fixture), &mut store);

    assert_eq!(state.total(), 0, "no controller may fit");
    let error = result.unwrap_err();
    assert!(
        matches!(&error, DagMlError::CampaignValidation(message)
            if message.contains("node `split:outer`") && message.contains("split must be materialized first")),
        "{error}"
    );
}

#[test]
fn splitter_materialized_holdout_trains_end_to_end_on_its_training_rows_only() {
    let mut fixture = unmaterialized_holdout_fixture();
    let mut splitters = RuntimeControllerRegistry::new();
    splitters
        .register(Box::new(GroupHoldoutSplitter(
            ControllerId::new("controller:split.group_holdout").unwrap(),
        )))
        .unwrap();
    let materialized = materialize_training_split(
        &fixture.request,
        &fixture.relations,
        &provider(&fixture),
        &splitters,
    )
    .unwrap();
    let train = vec![sample("sample:4"), sample("sample:3")];
    let split = materialized.campaign.split_invocation.as_ref().unwrap();
    let fold = split.fold_set.as_ref().unwrap().folds[0].clone();
    assert_eq!(fold.train_sample_ids, train);
    assert_eq!(
        fold.validation_sample_ids,
        vec![sample("sample:1"), sample("sample:2")]
    );
    let record = split.split_record.as_ref().unwrap();
    assert_eq!(record.method_id.as_deref(), Some("splitters.group_holdout"));
    // The materialized request is re-fingerprinted and replays the same split.
    assert_eq!(
        materialized.request_fingerprint,
        materialized.compute_fingerprint().unwrap()
    );
    assert_eq!(
        materialize_training_split(
            &materialized,
            &fixture.relations,
            &provider(&fixture),
            &splitters
        )
        .unwrap(),
        materialized
    );

    fixture.request = materialized;
    rebuild(&mut fixture);
    // Influence scopes are canonical (sorted) sample sets.
    let train_set = vec![sample("sample:3"), sample("sample:4")];
    for entry in fixture
        .influence
        .entries
        .iter()
        .filter(|entry| entry.scope_id.starts_with("refit:"))
    {
        assert_eq!(entry.physical_sample_ids, train_set, "{}", entry.scope_id);
    }
    let state = Arc::new(CallState::default());
    state
        .scoped_validation_samples
        .lock()
        .unwrap()
        .insert(fold.fold_id.clone(), fold.validation_sample_ids.clone());
    *state.refit_sample_ids.lock().unwrap() = Some(train.clone());
    let mut store = InMemoryArtifactStore::new();
    let outcome = run(&fixture, state.clone(), &provider(&fixture), &mut store).unwrap();
    let holdout = outcome.holdout.as_ref().unwrap();
    assert_eq!(holdout.fold_id, fold.fold_id);
    assert_eq!(
        holdout.split_method_id.as_deref(),
        Some("splitters.group_holdout")
    );
    assert_eq!(state.count(Phase::Refit, "model:base"), 1);
}

#[test]
fn materialized_split_is_admitted_under_the_campaign_policy() {
    let mut fixture = unmaterialized_holdout_fixture();
    // Samples 1 (validation) and 3 (training) share one target.
    let mut relations = fixture.relations.clone();
    for record in &mut relations.records {
        let target = match record.sample_id.as_str() {
            "sample:1" | "sample:3" => "target:shared".to_string(),
            other => format!("target:{other}"),
        };
        record.target_id = Some(TargetId::new(target).unwrap());
    }
    let digest = relations.fingerprint().unwrap();
    for binding in fixture
        .request
        .campaign
        .data_bindings
        .values_mut()
        .flatten()
    {
        binding.relation_fingerprint = Some(digest.clone());
    }
    for identity in &mut fixture.request.data_identities {
        identity.relation_fingerprint = digest.clone();
        identity.identity_fingerprint = "0".repeat(64);
        identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    }
    fixture.relations = relations;
    // Only the campaign declares target splitting; the split invocation keeps
    // the sample default. The stricter campaign policy still governs.
    fixture.request.campaign.leakage_policy.split_unit = SplitUnit::Target;
    resign_request(&mut fixture.request);
    let mut splitters = RuntimeControllerRegistry::new();
    splitters
        .register(Box::new(GroupHoldoutSplitter(
            ControllerId::new("controller:split.group_holdout").unwrap(),
        )))
        .unwrap();
    let error = materialize_training_split(
        &fixture.request,
        &fixture.relations,
        &provider(&fixture),
        &splitters,
    )
    .expect_err("a target-crossing split must be refused under the campaign policy");
    assert!(error.to_string().contains("leaks target"), "{error}");
}

type ObservedViews = Arc<Mutex<Vec<(Phase, Option<FoldId>, Vec<SampleId>)>>>;

/// A mock controller recording its fit views; as an augmenter declaring
/// `appends_samples`, it reports one generated row per fit-view origin.
struct ObservedController {
    inner: TrainingController,
    appends: bool,
    views: ObservedViews,
}

impl RuntimeController for ObservedController {
    fn controller_id(&self) -> &ControllerId {
        self.inner.controller_id()
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let fit_view = task
            .data_views
            .get("data:x")
            .and_then(|view| view.sample_ids.clone());
        if let (Some(ids), Phase::FitCv | Phase::Refit) = (&fit_view, task.phase) {
            self.views
                .lock()
                .unwrap()
                .push((task.phase, task.fold_id.clone(), ids.clone()));
        }
        let mut result = self.inner.invoke(task)?;
        if self.appends && matches!(task.phase, Phase::FitCv | Phase::Refit) {
            result.lineage.fit_observation = Some(FitObservation::SampleAugmentation {
                generated_count: fit_view.map_or(0, |ids| ids.len()),
                mixing: None,
                origins: None,
            });
        }
        Ok(result)
    }
}

#[test]
fn appending_augmenter_trains_end_to_end_and_keeps_generated_rows_out_of_scores() {
    let mut fixture = fixture(true, false);
    let augmenter = NodeId::new("transform:snv").unwrap();
    fixture
        .request
        .graph
        .nodes
        .iter_mut()
        .find(|node| node.id == augmenter)
        .unwrap()
        .kind = NodeKind::Augmentation;
    fixture
        .request
        .controller_manifests
        .iter_mut()
        .find(|manifest| manifest.controller_id.as_str() == "controller:augmentation.mock")
        .unwrap()
        .capabilities
        .insert(ControllerCapability::AppendsSamples);
    fixture
        .request
        .campaign
        .shape_plans
        .get_mut(&augmenter)
        .unwrap()
        .augmentation_policy
        .feature_scope = AugmentationScope::None;
    // The augmenter reads the raw `x` binding; the model reads its output.
    let model = NodeId::new("model:base").unwrap();
    let mut bindings = fixture
        .request
        .campaign
        .data_bindings
        .remove(&model)
        .unwrap();
    bindings[0].node_id = augmenter.clone();
    fixture
        .request
        .campaign
        .data_bindings
        .insert(augmenter.clone(), bindings);
    let identity = &mut fixture.request.data_identities[0];
    identity.requirement_key = data_binding_requirement_key(&augmenter, "x");
    identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
    rebuild(&mut fixture);
    let plan = fixture.request.project().unwrap().plan;
    assert!(plan.node_plans[&augmenter].appends_samples());

    let state = Arc::new(CallState::default());
    *state.preferred.lock().unwrap() = Some(fixture.preferred.clone());
    let views: ObservedViews = Arc::default();
    let mut registry = RuntimeControllerRegistry::new();
    for (id, appends, emits, name) in [
        ("controller:augmentation.mock", true, false, "aux"),
        ("controller:model.mock", false, true, "protein"),
    ] {
        registry
            .register(Box::new(ObservedController {
                inner: TrainingController {
                    id: ControllerId::new(id).unwrap(),
                    state: state.clone(),
                    emits_predictions: emits,
                    emits_artifact: emits,
                    prediction_name: name.into(),
                },
                appends,
                views: views.clone(),
            }))
            .unwrap();
    }
    let provider = provider(&fixture);
    let mut store = InMemoryArtifactStore::new();
    let outcome = execute_training(TrainingExecutionInput {
        request: &fixture.request,
        outcome_id: "outcome:append".into(),
        run_id: RunId::new("run:append").unwrap(),
        bundle_id: BundleId::new("bundle:append").unwrap(),
        controllers: &registry,
        data_provider: &provider,
        relations: &fixture.relations,
        training_influence: Some(&fixture.influence),
        artifact_store: &mut store,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .unwrap();
    TrainingOutcome::from_json(&serde_json::to_string(&outcome).unwrap()).unwrap();

    // The model fits each augmenter fit view plus its generated rows, in order.
    let views = views.lock().unwrap();
    let augmenter_views = views
        .iter()
        .step_by(2)
        .zip(views.iter().skip(1).step_by(2))
        .collect::<Vec<_>>();
    assert!(!augmenter_views.is_empty());
    let mut refits = 0;
    for ((phase, fold, origins), (model_phase, model_fold, fitted)) in augmenter_views {
        assert_eq!((phase, fold), (model_phase, model_fold));
        let mut expected = origins.clone();
        expected.extend(
            origins
                .iter()
                .map(|origin| generated_sample_id(&augmenter, origin, None, 0).unwrap()),
        );
        assert_eq!(fitted, &expected);
        refits += usize::from(*phase == Phase::Refit);
    }
    assert!(refits >= 1);
    // Scores and every stored prediction cover raw rows only.
    assert!(outcome
        .score_set
        .reports
        .iter()
        .all(|report| report.row_count <= 4));
    let serialized = serde_json::to_string(&outcome).unwrap();
    assert!(!serialized.contains("\"aug:"));
}

#[test]
fn holdout_refit_scope_requires_exactly_one_resampled_fold() {
    let mut fixture = fixture(true, false);
    fixture
        .request
        .campaign
        .split_invocation
        .as_mut()
        .unwrap()
        .refit_scope = RefitScope::HoldoutTrain;
    fixture.request.request_fingerprint = "0".repeat(64);
    let error = fixture
        .request
        .compute_fingerprint()
        .and_then(|fingerprint| {
            fixture.request.request_fingerprint = fingerprint;
            fixture.request.validate()
        });
    assert!(error
        .unwrap_err()
        .to_string()
        .contains("exactly one resampled holdout fold"));
}
