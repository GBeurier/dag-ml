use super::mock_controller::prediction_partition_for_phase;
use super::*;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[test]
fn portable_process_description_preflight_checks_capability_and_strictness() {
    let dir =
        std::env::temp_dir().join(format!("dagml-portable-description-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let adapter = dir.join("adapter.py");
    let description = r#"{"schema_version":1,"protocol":"dag-ml-process-adapter","adapter_id":"portable-test","supported_modes":["jsonl"],"capabilities":["node_task_json_v1","node_result_json_v1","portable_artifact_bridge_v1"]}"#;
    let write_adapter = |raw: &str| {
        std::fs::write(&adapter, format!("import sys\nsys.stdout.write({raw:?})\n")).unwrap();
    };
    write_adapter(description);
    require_portable_process_adapter(&adapter).unwrap();
    write_adapter(&description.replace(",\"portable_artifact_bridge_v1\"", ""));
    let error = require_portable_process_adapter(&adapter)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("loaded process replay requires portable_artifact_bridge_v1"),
        "{error}"
    );
    write_adapter(&description.replace(
        "\"schema_version\":1",
        "\"schema_version\":1,\"schema_version\":1",
    ));
    let error = require_portable_process_adapter(&adapter)
        .unwrap_err()
        .to_string();
    assert!(error.contains("process adapter description"), "{error}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn detached_process_replay_parser_requires_independent_trust_and_refuses_fit_flags() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            for name in [
                "run-process-loaded-predictor-replay",
                "run-process-loaded-refit-replay",
            ] {
                let args = vec![
                    "dag-ml",
                    name,
                    "--package",
                    "package.json",
                    "--request",
                    "request.json",
                    "--envelopes",
                    "envelopes.json",
                    "--trusted-controllers",
                    "installed.json",
                    "--adapter",
                    "run-r-adapter",
                ];
                assert!(Cli::try_parse_from(args.clone()).is_ok());
                let mut routed = args[..args.len() - 2].to_vec();
                assert!(Cli::try_parse_from(routed.clone()).is_err());
                routed.extend([
                    "--controller-adapter",
                    "controller:a=/run/a",
                    "--controller-adapter",
                    "controller:b=/run/b",
                ]);
                assert!(Cli::try_parse_from(routed.clone()).is_ok());
                routed.extend(["--adapter", "ambiguous"]);
                assert!(Cli::try_parse_from(routed).is_err());
                let mut fit = args.clone();
                fit.extend(["--phase", "REFIT"]);
                assert!(Cli::try_parse_from(fit).is_err());
                let mut sidecars = args.clone();
                sidecars.extend(["--artifact-handles", "sidecars.json"]);
                assert!(Cli::try_parse_from(sidecars).is_err());
                let missing_trust = args
                    .into_iter()
                    .filter(|value| !matches!(*value, "--trusted-controllers" | "installed.json"))
                    .collect::<Vec<_>>();
                assert!(Cli::try_parse_from(missing_trust).is_err());
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn process_campaign_defaults_to_unbounded_task_execution() {
    // The generated clap parser has a large stack frame for this CLI.
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let cli = Cli::try_parse_from([
                "dag-ml",
                "run-process-campaign",
                "--graph",
                "graph.json",
                "--campaign",
                "campaign.json",
                "--controllers",
                "controllers.json",
                "--envelope",
                "envelope.json",
                "--adapter",
                "adapter.py",
            ])
            .expect("valid process command");
            let Command::RunProcessCampaign {
                process_timeout_ms, ..
            } = cli.command
            else {
                panic!("unexpected command");
            };
            assert_eq!(process_timeout_ms, 0);
        })
        .expect("spawn CLI parser test")
        .join()
        .expect("CLI parser test");
}

fn group_oof_plan() -> dag_ml_core::ExecutionPlan {
    let graph: GraphSpec = serde_json::from_str(
            r#"
            {
              "id": "graph:cli.group.oof.capture",
              "interface": {"inputs": [], "outputs": []},
              "nodes": [
                {
                  "id": "model:base",
                  "kind": "model",
                  "operator": null,
                  "params": {},
                  "ports": {
                    "inputs": [],
                    "outputs": [
                      {"name": "pred", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}
                    ]
                  },
                  "metadata": {},
                  "seed_label": null
                },
                {
                  "id": "model:meta",
                  "kind": "model",
                  "operator": null,
                  "params": {},
                  "ports": {
                    "inputs": [
                      {"name": "pred", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}
                    ],
                    "outputs": [
                      {"name": "pred", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}
                    ]
                  },
                  "metadata": {},
                  "seed_label": null
                }
              ],
              "edges": [
                {
                  "source": {"node_id": "model:base", "port_name": "pred"},
                  "target": {"node_id": "model:meta", "port_name": "pred"},
                  "contract": {
                    "kind": "prediction",
                    "representation": null,
                    "requires_oof": true,
                    "requires_fold_alignment": true,
                    "propagates_lineage": true
                  }
                }
              ],
              "search_space_fingerprint": null,
              "metadata": {}
            }
            "#,
        )
        .unwrap();
    let campaign: CampaignSpec = serde_json::from_str(
        r#"
            {
              "id": "campaign:cli.group.oof.capture",
              "root_seed": 7,
              "leakage_policy": {
                "split_unit": "group",
                "forbid_origin_cross_fold": true,
                "allow_observation_split_with_shared_target": false,
                "require_group_ids": true,
                "unsafe_flags": []
              },
              "aggregation_policy": {
                "aggregation_level": "sample",
                "method": "mean",
                "weights": "none",
                "emit_parallel_metrics": true,
                "selection_metric_level": "sample",
                "store_raw_predictions": true,
                "store_aggregated_predictions": true
              },
              "split_invocation": {
                "id": "split:cli.group.oof.capture",
                "controller_id": null,
                "leakage_policy": {
                  "split_unit": "group",
                  "forbid_origin_cross_fold": true,
                  "allow_observation_split_with_shared_target": false,
                  "require_group_ids": true,
                  "unsafe_flags": []
                },
                "params": {},
                "fold_set": {
                  "id": "folds:cli.group.oof.capture",
                  "sample_ids": ["sample:1", "sample:2"],
                  "folds": [
                    {
                      "fold_id": "fold:0",
                      "train_sample_ids": ["sample:2"],
                      "validation_sample_ids": ["sample:1"],
                      "metadata": {}
                    },
                    {
                      "fold_id": "fold:1",
                      "train_sample_ids": ["sample:1"],
                      "validation_sample_ids": ["sample:2"],
                      "metadata": {}
                    }
                  ],
                  "sample_groups": {
                    "sample:1": "group:a",
                    "sample:2": "group:b"
                  }
                }
              },
              "generation": {
                "strategy": "none",
                "dimensions": [],
                "max_variants": 1
              },
              "shape_plans": {
                "model:base": {
                  "node_id": "model:base",
                  "input_granularity": "observation",
                  "target_granularity": "sample",
                  "fit_rows": "fold_train",
                  "predict_rows": "fold_validation",
                  "feature_namespace": "x",
                  "feature_schema_fingerprint": null,
                  "target_space": "regression:y",
                  "aggregation_policy": {
                    "aggregation_level": "group",
                    "method": "mean",
                    "weights": "none",
                    "emit_parallel_metrics": true,
                    "selection_metric_level": "group",
                    "store_raw_predictions": true,
                    "store_aggregated_predictions": true
                  }
                }
              },
              "data_bindings": {},
              "metadata": {}
            }
            "#,
    )
    .unwrap();
    let manifests: Vec<ControllerManifest> = serde_json::from_str(
        r#"
            [
              {
                "controller_id": "controller:model",
                "controller_version": "0.1.0",
                "operator_kind": "model",
                "priority": 0,
                "supported_phases": ["FIT_CV", "REFIT"],
                "input_ports": [],
                "output_ports": [],
                "data_requirements": null,
                "capabilities": [
                  "deterministic",
                  "thread_safe",
                  "process_safe",
                  "emits_predictions",
                  "consumes_oof_predictions",
                  "emits_artifacts",
                  "stateful"
                ],
                "fit_scope": "fold_train",
                "rng_policy": "uses_core_seed",
                "artifact_policy": "serializable"
              }
            ]
            "#,
    )
    .unwrap();
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).unwrap();
    }
    build_execution_plan("plan:cli.group.oof.capture", graph, campaign, &registry).unwrap()
}

#[test]
fn cv_refit_bundle_helpers_capture_aggregated_oof_units() {
    let plan = group_oof_plan();
    let producer = NodeId::new("model:base").unwrap();
    let group_a = PredictionUnitId::Group(dag_ml_core::GroupId::new("group:a").unwrap());
    let group_b = PredictionUnitId::Group(dag_ml_core::GroupId::new("group:b").unwrap());
    let blocks = vec![
        AggregatedPredictionBlock {
            prediction_id: Some("pred:group:fold0".to_string()),
            producer_node: producer.clone(),
            producer_port: Some("pred".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: Some(dag_ml_core::FoldId::new("fold:0").unwrap()),
            level: PredictionLevel::Group,
            unit_ids: vec![group_a.clone()],
            values: vec![vec![0.2]].into(),
            target_names: vec!["y".to_string()],
        },
        AggregatedPredictionBlock {
            prediction_id: Some("pred:group:fold1".to_string()),
            producer_node: producer,
            producer_port: Some("pred".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: Some(dag_ml_core::FoldId::new("fold:1").unwrap()),
            level: PredictionLevel::Group,
            unit_ids: vec![group_b.clone()],
            values: vec![vec![0.8]].into(),
            target_names: vec!["y".to_string()],
        },
    ];

    let requirements = oof_prediction_requirements(&plan, &[], &blocks).unwrap();
    assert_eq!(requirements.len(), 1);
    assert_eq!(requirements[0].prediction_level, PredictionLevel::Group);
    assert!(requirements[0].sample_ids.is_empty());
    assert_eq!(requirements[0].unit_ids, vec![group_a, group_b]);

    let caches = oof_prediction_caches(&requirements, &[], &blocks).unwrap();
    let payloads = oof_prediction_cache_payloads(&requirements, &[], &blocks).unwrap();
    assert_eq!(caches.len(), 1);
    assert_eq!(caches[0].prediction_level, PredictionLevel::Group);
    assert_eq!(payloads[0].blocks.len(), 0);
    assert_eq!(payloads[0].aggregated_blocks.len(), 2);

    let summary = oof_prediction_summary(&[], &blocks).unwrap();
    assert_eq!(summary.len(), 1);
    assert_eq!(summary[0]["prediction_level"], "group");
    assert_eq!(summary[0]["block_count"], 2);
}

#[test]
fn oof_summary_keeps_prediction_ports_independent() {
    let producer_node = NodeId::new("model:base").unwrap();
    let sample_id = dag_ml_core::SampleId::new("sample:0").unwrap();
    let fold_id = Some(dag_ml_core::FoldId::new("fold:0").unwrap());
    let blocks = [
        PredictionBlock {
            prediction_id: None,
            producer_node: producer_node.clone(),
            producer_port: Some("oof".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: fold_id.clone(),
            sample_ids: vec![sample_id.clone()],
            values: vec![vec![1.0]].into(),
            target_names: vec!["label".to_string()],
        },
        PredictionBlock {
            prediction_id: None,
            producer_node,
            producer_port: Some("proba".to_string()),
            partition: PredictionPartition::Validation,
            fold_id,
            sample_ids: vec![sample_id],
            values: vec![vec![0.2, 0.8]].into(),
            target_names: vec!["class:0".to_string(), "class:1".to_string()],
        },
    ];
    let summary = oof_prediction_summary(&blocks, &[]).unwrap();
    assert_eq!(summary.len(), 2);
    assert_eq!(summary[0]["producer_port"], "oof");
    assert_eq!(summary[0]["prediction_width"], 1);
    assert_eq!(summary[1]["producer_port"], "proba");
    assert_eq!(summary[1]["prediction_width"], 2);

    let target_id = PredictionUnitId::Target(dag_ml_core::TargetId::new("target:one").unwrap());
    let aggregated = [
        AggregatedPredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:base").unwrap(),
            producer_port: Some("oof".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: Some(dag_ml_core::FoldId::new("fold:0").unwrap()),
            level: PredictionLevel::Target,
            unit_ids: vec![target_id.clone()],
            values: vec![vec![1.0]].into(),
            target_names: vec!["label".to_string()],
        },
        AggregatedPredictionBlock {
            prediction_id: None,
            producer_node: NodeId::new("model:base").unwrap(),
            producer_port: Some("proba".to_string()),
            partition: PredictionPartition::Validation,
            fold_id: Some(dag_ml_core::FoldId::new("fold:0").unwrap()),
            level: PredictionLevel::Target,
            unit_ids: vec![target_id],
            values: vec![vec![0.2, 0.8]].into(),
            target_names: vec!["0".to_string(), "1".to_string()],
        },
    ];
    let summary = oof_prediction_summary(&[], &aggregated).unwrap();
    assert_eq!(summary.len(), 2);
    assert_eq!(summary[0]["producer_port"], "oof");
    assert_eq!(summary[0]["prediction_width"], 1);
    assert_eq!(summary[1]["producer_port"], "proba");
    assert_eq!(summary[1]["prediction_width"], 2);
}

use std::cell::Cell;
use std::io::{Error as IoError, ErrorKind};

#[test]
fn transient_spawn_error_kinds_are_retried() {
    assert!(is_transient_spawn_error(&IoError::from(
        ErrorKind::NotFound
    )));
    assert!(is_transient_spawn_error(&IoError::from(
        ErrorKind::PermissionDenied
    )));
    assert!(!is_transient_spawn_error(&IoError::from(
        ErrorKind::BrokenPipe
    )));
    assert!(!is_transient_spawn_error(&IoError::from(
        ErrorKind::TimedOut
    )));
}

#[test]
fn spawn_retry_recovers_after_transient_enoent_then_succeeds() {
    // Fail ENOENT for the first (MAX - 1) attempts, then succeed: the
    // bounded retry must self-heal exactly like the fork/exec race does.
    let calls = Cell::new(0usize);
    let result = spawn_adapter_with_retry(|| {
        let attempt = calls.get() + 1;
        calls.set(attempt);
        if attempt < PROCESS_ADAPTER_SPAWN_MAX_ATTEMPTS {
            Err(IoError::from(ErrorKind::NotFound))
        } else {
            Ok("spawned")
        }
    });
    assert_eq!(result.unwrap(), "spawned");
    assert_eq!(calls.get(), PROCESS_ADAPTER_SPAWN_MAX_ATTEMPTS);
}

#[test]
fn spawn_retry_recovers_after_transient_eacces_then_succeeds() {
    let calls = Cell::new(0usize);
    let result = spawn_adapter_with_retry(|| {
        let attempt = calls.get() + 1;
        calls.set(attempt);
        if attempt < 2 {
            Err(IoError::from(ErrorKind::PermissionDenied))
        } else {
            Ok(7u8)
        }
    });
    assert_eq!(result.unwrap(), 7u8);
    assert_eq!(calls.get(), 2);
}

#[test]
fn spawn_retry_exhausts_and_returns_transient_error() {
    // Every attempt fails transiently: the budget is exhausted and the
    // last error is returned so the call site wraps it structurally
    // (RuntimeValidation), never panicking.
    let calls = Cell::new(0usize);
    let result: std::io::Result<()> = spawn_adapter_with_retry(|| {
        calls.set(calls.get() + 1);
        Err(IoError::from(ErrorKind::NotFound))
    });
    let err = result.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound);
    assert_eq!(calls.get(), PROCESS_ADAPTER_SPAWN_MAX_ATTEMPTS);
}

#[test]
fn spawn_retry_does_not_retry_non_transient_error() {
    let calls = Cell::new(0usize);
    let result: std::io::Result<()> = spawn_adapter_with_retry(|| {
        calls.set(calls.get() + 1);
        Err(IoError::from(ErrorKind::BrokenPipe))
    });
    assert_eq!(result.unwrap_err().kind(), ErrorKind::BrokenPipe);
    assert_eq!(calls.get(), 1, "non-transient errors must not be retried");
}

// =======================================================================================
// C Phase 4 — operator-SELECT capture -> replay plan-binding (the replay MUST validate +
// execute the captured PRUNED-winner bundle against the pruned winner plan, not the union).
// =======================================================================================

/// A CLI test controller for the operator-SELECT fixture. Model nodes emit a fold-keyed
/// validation prediction (fold:0 -> s1, fold:1 -> s2) plus the matching `regression_targets`
/// (so native scoring fires) during FIT_CV; the prediction is offset per model node, or by the
/// node's `offset` param when the node is not listed, so two operator choices or two param variants
/// score differently. During REFIT it emits a refit artifact + a Final prediction; during PREDICT
/// (replay) it requires the materialized replay artifact handle (like `CliMockController`) and
/// emits a Final prediction. Non-model nodes (the filter + transforms) just forward a data handle.
/// When `expected_resources` is set, every task must carry exactly those limits.
struct OperatorScoringCliController {
    id: ControllerId,
    offsets: BTreeMap<NodeId, f64>,
    raw_payload: bool,
    expected_resources: Option<TrainingResourceLimits>,
    validation_calls: Arc<AtomicUsize>,
}

impl OperatorScoringCliController {
    fn fold_sample(task: &NodeTask) -> Option<(SampleId, f64)> {
        match task.fold_id.as_ref()?.as_str() {
            "fold:0" => Some((SampleId::new("s1").unwrap(), 1.0)),
            "fold:1" => Some((SampleId::new("s2").unwrap(), 2.0)),
            _ => None,
        }
    }
}

impl RuntimeController for OperatorScoringCliController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn export_artifact_payload(
        &self,
        _artifact_id: &ArtifactId,
    ) -> dag_ml_core::Result<Option<dag_ml_core::StateBytes>> {
        Ok(self.raw_payload.then(|| b"portable-raw".to_vec().into()))
    }

    fn invoke(&self, task: &NodeTask) -> dag_ml_core::Result<NodeResult> {
        let is_model = matches!(task.node_plan.kind, dag_ml_core::NodeKind::Model);
        if self.expected_resources.is_some() && task.resources != self.expected_resources {
            return Err(DagMlError::RuntimeValidation(format!(
                "node `{}` did not receive the configured resource limits in {:?}",
                task.node_plan.node_id, task.phase
            )));
        }
        // PREDICT/EXPLAIN replay: a model must receive its materialized refit artifact handle.
        if matches!(task.phase, Phase::Predict | Phase::Explain) && is_model {
            let has_artifact = task
                .input_handles
                .keys()
                .any(|key| key.starts_with("artifact:"));
            if !has_artifact {
                return Err(DagMlError::RuntimeValidation(format!(
                    "node `{}` did not receive a replay artifact handle",
                    task.node_plan.node_id
                )));
            }
        }
        let data_output = HandleRef {
            handle: stable_handle(task.node_plan.node_id.as_str()),
            kind: HandleKind::Data,
            owner_controller: self.id.clone(),
        };
        let prediction_output = HandleRef {
            handle: stable_handle(task.node_plan.node_id.as_str()),
            kind: HandleKind::Prediction,
            owner_controller: self.id.clone(),
        };

        let mut predictions = Vec::new();
        let mut regression_targets = Vec::new();
        if is_model {
            if task.phase == Phase::FitCv {
                if let Some((sample_id, y_true)) = Self::fold_sample(task) {
                    self.validation_calls.fetch_add(1, Ordering::Relaxed);
                    let offset = self
                        .offsets
                        .get(&task.node_plan.node_id)
                        .copied()
                        .or_else(|| {
                            task.node_plan
                                .params
                                .get("offset")
                                .and_then(serde_json::Value::as_f64)
                        })
                        .unwrap_or(0.0);
                    predictions.push(PredictionBlock {
                        prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                        producer_node: task.node_plan.node_id.clone(),
                        producer_port: None,
                        partition: PredictionPartition::Validation,
                        fold_id: task.fold_id.clone(),
                        sample_ids: vec![sample_id.clone()],
                        values: vec![vec![y_true + offset]].into(),
                        target_names: vec!["y".to_string()],
                    });
                    regression_targets.push(RegressionTargetBlock {
                        validity_masks: None,
                        level: PredictionLevel::Sample,
                        unit_ids: vec![PredictionUnitId::Sample(sample_id)],
                        values: vec![vec![y_true]].into(),
                        target_names: vec!["y".to_string()],
                    });
                }
            } else {
                predictions.push(PredictionBlock {
                    prediction_id: Some(format!("pred:{}", task.node_plan.node_id)),
                    producer_node: task.node_plan.node_id.clone(),
                    producer_port: None,
                    partition: prediction_partition_for_phase(task.phase),
                    fold_id: None,
                    sample_ids: vec![SampleId::new("s1").unwrap()],
                    values: vec![vec![1.0]].into(),
                    target_names: vec!["y".to_string()],
                });
            }
        }

        let artifacts = if task.phase == Phase::Refit && is_model {
            vec![dag_ml_core::ArtifactRef {
                id: ArtifactId::new(format!("artifact:{}:refit", task.node_plan.node_id))?,
                kind: "mock_model".to_string(),
                controller_id: self.id.clone(),
                backend: self
                    .raw_payload
                    .then_some(dag_ml_core::ArtifactBackend::Raw),
                uri: self.raw_payload.then(|| "raw/model.bin".to_string()),
                content_fingerprint: self.raw_payload.then(|| {
                    "c37345962db7887dfc00c9a8b834e44905648af9f3ff0f4a4800783876f4c2f7".to_string()
                }),
                size_bytes: Some(if self.raw_payload { 12 } else { 128 }),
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

        Ok(NodeResult {
            schema_version: None,
            classification_probabilities: Vec::new(),
            consumed_data_views: std::collections::BTreeMap::new(),
            node_id: task.node_plan.node_id.clone(),
            outputs: BTreeMap::from([
                ("x".to_string(), data_output.clone()),
                ("out".to_string(), data_output),
                ("oof".to_string(), prediction_output),
            ]),
            predictions,
            observation_predictions: Vec::new(),
            aggregated_predictions: Vec::new(),
            explanations: Vec::new(),
            shape_deltas: Vec::new(),
            fit_influence_diagnostics: Vec::new(),
            artifacts: artifacts.clone(),
            artifact_handles,
            regression_targets,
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
                metrics: BTreeMap::new(),
                loss_attestations: Vec::new(),
                early_stopping_records: Vec::new(),
                fit_observation: None,
                target_domain: None,
            },
        })
    }
}

/// The operator-SELECT UNION plan (a hand-built STACKING graph mirroring the parity DSL:
/// `filter -> choice_i(transform -> model) -> merge:gen (oof) -> model:meta`).
fn operator_select_union_plan() -> dag_ml_core::ExecutionPlan {
    let graph: GraphSpec = serde_json::from_str(
            r#"
            {
              "id": "graph:cli.operator.select",
              "interface": {"inputs": [], "outputs": []},
              "nodes": [
                {"id": "filter:y_outlier", "kind": "exclude", "operator": null, "params": {},
                 "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
                           "outputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}]},
                 "metadata": {}, "seed_label": null},
                {"id": "transform:choice0__snv", "kind": "transform", "operator": null, "params": {},
                 "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
                           "outputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}]},
                 "metadata": {}, "seed_label": null},
                {"id": "model:choice0__pls", "kind": "model", "operator": null, "params": {},
                 "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
                           "outputs": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]},
                 "metadata": {}, "seed_label": null},
                {"id": "transform:choice1__msc", "kind": "transform", "operator": null, "params": {},
                 "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
                           "outputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}]},
                 "metadata": {}, "seed_label": null},
                {"id": "model:choice1__ridge", "kind": "model", "operator": null, "params": {},
                 "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
                           "outputs": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]},
                 "metadata": {}, "seed_label": null},
                {"id": "merge:gen", "kind": "prediction_join", "operator": null, "params": {},
                 "ports": {"inputs": [{"name": "c0", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""},
                                       {"name": "c1", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}],
                           "outputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}]},
                 "metadata": {}, "seed_label": null},
                {"id": "model:meta", "kind": "model", "operator": null, "params": {},
                 "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
                           "outputs": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]},
                 "metadata": {}, "seed_label": null}
              ],
              "edges": [
                {"source": {"node_id": "filter:y_outlier", "port_name": "x"}, "target": {"node_id": "transform:choice0__snv", "port_name": "x"},
                 "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}},
                {"source": {"node_id": "transform:choice0__snv", "port_name": "x"}, "target": {"node_id": "model:choice0__pls", "port_name": "x"},
                 "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}},
                {"source": {"node_id": "filter:y_outlier", "port_name": "x"}, "target": {"node_id": "transform:choice1__msc", "port_name": "x"},
                 "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}},
                {"source": {"node_id": "transform:choice1__msc", "port_name": "x"}, "target": {"node_id": "model:choice1__ridge", "port_name": "x"},
                 "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}},
                {"source": {"node_id": "model:choice0__pls", "port_name": "oof"}, "target": {"node_id": "merge:gen", "port_name": "c0"},
                 "contract": {"kind": "prediction", "representation": null, "requires_oof": true, "requires_fold_alignment": false, "propagates_lineage": true}},
                {"source": {"node_id": "model:choice1__ridge", "port_name": "oof"}, "target": {"node_id": "merge:gen", "port_name": "c1"},
                 "contract": {"kind": "prediction", "representation": null, "requires_oof": true, "requires_fold_alignment": false, "propagates_lineage": true}},
                {"source": {"node_id": "merge:gen", "port_name": "x"}, "target": {"node_id": "model:meta", "port_name": "x"},
                 "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}}
              ],
              "search_space_fingerprint": null,
              "metadata": {}
            }
            "#,
        )
        .unwrap();
    let campaign: CampaignSpec = serde_json::from_str(
            r#"
            {
              "id": "campaign:cli.operator.select",
              "root_seed": 7,
              "leakage_policy": {"split_unit": "sample", "forbid_origin_cross_fold": true,
                "allow_observation_split_with_shared_target": false, "require_group_ids": false, "unsafe_flags": []},
              "aggregation_policy": {"aggregation_level": "sample", "method": "mean", "weights": "none",
                "emit_parallel_metrics": true, "selection_metric_level": "sample",
                "store_raw_predictions": true, "store_aggregated_predictions": true},
              "split_invocation": {
                "id": "split:cli.operator.select", "controller_id": null,
                "leakage_policy": {"split_unit": "sample", "forbid_origin_cross_fold": true,
                  "allow_observation_split_with_shared_target": false, "require_group_ids": false, "unsafe_flags": []},
                "params": {},
                "fold_set": {
                  "id": "folds:cli.operator.select",
                  "sample_ids": ["s1", "s2"],
                  "folds": [
                    {"fold_id": "fold:0", "train_sample_ids": ["s2"], "validation_sample_ids": ["s1"], "metadata": {}},
                    {"fold_id": "fold:1", "train_sample_ids": ["s1"], "validation_sample_ids": ["s2"], "metadata": {}}
                  ],
                  "sample_groups": {}
                }
              },
              "generation": {"strategy": "none", "dimensions": [], "max_variants": 1},
              "shape_plans": {},
              "data_bindings": {},
              "metadata": {}
            }
            "#,
        )
        .unwrap();
    let manifests: Vec<ControllerManifest> = serde_json::from_str(
            r#"
            [
              {"controller_id": "controller:filter", "controller_version": "0.1.0", "operator_kind": "exclude",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"},
              {"controller_id": "controller:transform", "controller_version": "0.1.0", "operator_kind": "transform",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"},
              {"controller_id": "controller:model", "controller_version": "0.1.0", "operator_kind": "model",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe", "emits_predictions", "consumes_oof_predictions", "emits_artifacts", "stateful"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"},
              {"controller_id": "controller:merge", "controller_version": "0.1.0", "operator_kind": "prediction_join",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe", "emits_predictions", "consumes_oof_predictions"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"}
            ]
            "#,
        )
        .unwrap();
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).unwrap();
    }
    build_execution_plan("plan:cli.operator.select", graph, campaign, &registry).unwrap()
}

/// The operator variant model for the union: one `active_subsequence`-only choice per
/// sub-sequence, active_nodes naming exactly each choice's `{transform, model}`.
fn operator_select_model() -> OperatorVariantModel {
    serde_json::from_str(
        r#"
            {
              "generator_id": "generator:preproc_model",
              "dimension": {
                "name": "generator:preproc_model.operators",
                "choices": [
                  {"label": "choice0", "value": "choice0", "active_subsequence": "choice0"},
                  {"label": "choice1", "value": "choice1", "active_subsequence": "choice1"}
                ]
              },
              "active_nodes": {
                "choice0": ["transform:choice0__snv", "model:choice0__pls"],
                "choice1": ["transform:choice1__msc", "model:choice1__ridge"]
              }
            }
            "#,
    )
    .unwrap()
}

fn operator_select_cli_controllers() -> RuntimeControllerRegistry {
    operator_select_cli_controllers_with_raw(false)
}

fn operator_select_cli_controllers_with_raw(raw_payload: bool) -> RuntimeControllerRegistry {
    operator_select_cli_counted(raw_payload, Arc::default())
}

fn operator_select_cli_counted(
    raw_payload: bool,
    validation_calls: Arc<AtomicUsize>,
) -> RuntimeControllerRegistry {
    scoring_cli_controllers(OperatorScoringCliController {
        id: ControllerId::new("controller:model").unwrap(),
        offsets: BTreeMap::from([
            (NodeId::new("model:choice0__pls").unwrap(), 0.0),
            (NodeId::new("model:choice1__ridge").unwrap(), 1.0),
        ]),
        raw_payload,
        expected_resources: None,
        validation_calls,
    })
}

fn scoring_cli_controllers(model: OperatorScoringCliController) -> RuntimeControllerRegistry {
    let mut registry = RuntimeControllerRegistry::new();
    registry
        .register(Box::new(CliMockController {
            id: ControllerId::new("controller:filter").unwrap(),
            emit_refit_artifact: false,
        }))
        .unwrap();
    registry
        .register(Box::new(CliMockController {
            id: ControllerId::new("controller:transform").unwrap(),
            emit_refit_artifact: false,
        }))
        .unwrap();
    registry.register(Box::new(model)).unwrap();
    registry
        .register(Box::new(CliMockController {
            id: ControllerId::new("controller:merge").unwrap(),
            emit_refit_artifact: false,
        }))
        .unwrap();
    registry
}

#[test]
fn operator_select_capture_replays_against_pruned_winner_not_union() {
    // MUST-FIX coverage: an operator-SELECT capture prunes to the winning choice, so the captured
    // bundle carries the PRUNED graph fingerprint + the selected operator variant. The replay
    // path MUST bind to `captured.effective_plan` (the pruned winner), not the union — otherwise
    // `execute_bundle_replay`'s `validate_against_plan` fails on fingerprint/variant mismatch.
    let union_plan = operator_select_union_plan();
    let model = operator_select_model();
    let data_provider =
        InMemoryDataProvider::new(ControllerId::new("controller:data.provider").unwrap());
    let controllers = operator_select_cli_controllers();
    let scheduler = SchedulerConfig::new(CliScheduler::Sequential, 1).unwrap();

    let captured = build_bundle_from_cv_then_captured_refit(CapturedRefitBundleInput {
        plan: &union_plan,
        data_provider: &data_provider,
        runtime_controllers: &controllers,
        bundle_id: "bundle:cli.operator.select".to_string(),
        variant_id: None,
        selections: BTreeMap::new(),
        run_id: "run:cli.operator.select".to_string(),
        root_seed: 7,
        scheduler,
        selection_metric: RegressionMetricKind::Rmse,
        operator_variant_models: vec![model.clone()],
        resource_limits: None,
    })
    .expect("operator-SELECT CV+refit capture must succeed");

    // The capture threaded out the PRUNED winner plan (operator-SELECT fired because the model
    // controller emitted regression_targets).
    let effective_plan = captured
        .effective_plan
        .as_ref()
        .expect("operator-SELECT must thread out the pruned winner plan");
    // The pruned winner is choice0 (offset 0 -> RMSE 0); merge + meta + the sibling are elided.
    assert!(effective_plan
        .node_plans
        .contains_key(&NodeId::new("model:choice0__pls").unwrap()));
    for elided in ["merge:gen", "model:meta", "model:choice1__ridge"] {
        assert!(
            !effective_plan
                .node_plans
                .contains_key(&NodeId::new(elided).unwrap()),
            "`{elided}` must be elided from the captured pruned plan"
        );
    }
    // The captured bundle's fingerprint differs from the union (it was built on the pruned plan).
    assert_ne!(
        effective_plan.graph_fingerprint, union_plan.graph_fingerprint,
        "the pruned winner graph fingerprint must differ from the union"
    );

    // The captured bundle validates against the PRUNED plan but NOT the union — this is exactly
    // the first step `execute_bundle_replay` performs, so it proves the replay must use the
    // pruned plan.
    captured
        .bundle
        .validate_against_plan(effective_plan)
        .expect("captured operator-SELECT bundle must validate against the pruned winner plan");
    assert!(
        captured.bundle.validate_against_plan(&union_plan).is_err(),
        "the captured operator-SELECT bundle must NOT validate against the union plan"
    );

    // End-to-end: the replay (validate + execute) succeeds against the EFFECTIVE pruned plan and
    // FAILS against the union — exactly the binding the CLI replay command now uses.
    let replay_request = ReplayPhaseRequest {
        bundle_id: captured.bundle.bundle_id.clone(),
        phase: Phase::Predict,
        data_envelope_keys: Vec::new(),
    };
    let envelopes = BTreeMap::new();
    let mut replay_ctx = RunContext::new(
        RunId::new("run:cli.operator.select:predict").unwrap(),
        Some(7),
    );
    let replay_results = execute_bundle_replay_with_scheduler(
        scheduler,
        BundleReplayExecution {
            plan: effective_plan,
            bundle: &captured.bundle,
            replay_request: &replay_request,
            prediction_cache_store: None,
            controllers: &controllers,
            data_provider: &data_provider,
            artifact_store: &captured.artifact_store,
            data_envelopes: &envelopes,
        },
        &mut replay_ctx,
    )
    .expect("replay against the pruned winner plan must succeed");
    assert!(
        !replay_results.is_empty(),
        "replay must produce results for the pruned winner"
    );

    // Replaying the SAME captured bundle against the UNION plan fails (the bug this fix closes).
    let mut union_replay_ctx = RunContext::new(
        RunId::new("run:cli.operator.select:predict:union").unwrap(),
        Some(7),
    );
    let union_replay = execute_bundle_replay_with_scheduler(
        scheduler,
        BundleReplayExecution {
            plan: &union_plan,
            bundle: &captured.bundle,
            replay_request: &replay_request,
            prediction_cache_store: None,
            controllers: &controllers,
            data_provider: &data_provider,
            artifact_store: &captured.artifact_store,
            data_envelopes: &envelopes,
        },
        &mut union_replay_ctx,
    );
    assert!(
        union_replay.is_err(),
        "replaying a pruned operator-SELECT bundle against the union plan must fail"
    );
}

/// A minimal NO-operator-generator, single-variant union plan: `filter -> transform -> model`,
/// sample-level (no aggregation/relations), reusing the operator fixture's manifests/folds.
fn simple_no_variant_plan() -> dag_ml_core::ExecutionPlan {
    simple_plan(None)
}

/// [`simple_no_variant_plan`] with an optional generation spec, for param-variant sweeps.
fn simple_plan(generation: Option<serde_json::Value>) -> dag_ml_core::ExecutionPlan {
    let graph: GraphSpec = serde_json::from_str(
            r#"
            {
              "id": "graph:cli.no.variant",
              "interface": {"inputs": [], "outputs": []},
              "nodes": [
                {"id": "filter:y_outlier", "kind": "exclude", "operator": null, "params": {},
                 "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
                           "outputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}]},
                 "metadata": {}, "seed_label": null},
                {"id": "transform:choice0__snv", "kind": "transform", "operator": null, "params": {},
                 "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
                           "outputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}]},
                 "metadata": {}, "seed_label": null},
                {"id": "model:choice0__pls", "kind": "model", "operator": null, "params": {},
                 "ports": {"inputs": [{"name": "x", "kind": "data", "representation": null, "cardinality": "one", "description": ""}],
                           "outputs": [{"name": "oof", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]},
                 "metadata": {}, "seed_label": null}
              ],
              "edges": [
                {"source": {"node_id": "filter:y_outlier", "port_name": "x"}, "target": {"node_id": "transform:choice0__snv", "port_name": "x"},
                 "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}},
                {"source": {"node_id": "transform:choice0__snv", "port_name": "x"}, "target": {"node_id": "model:choice0__pls", "port_name": "x"},
                 "contract": {"kind": "data", "representation": null, "requires_oof": false, "requires_fold_alignment": false, "propagates_lineage": true}}
              ],
              "search_space_fingerprint": null,
              "metadata": {}
            }
            "#,
        )
        .unwrap();
    let mut campaign: CampaignSpec = serde_json::from_str(
            r#"
            {
              "id": "campaign:cli.no.variant",
              "root_seed": 7,
              "leakage_policy": {"split_unit": "sample", "forbid_origin_cross_fold": true,
                "allow_observation_split_with_shared_target": false, "require_group_ids": false, "unsafe_flags": []},
              "aggregation_policy": {"aggregation_level": "sample", "method": "mean", "weights": "none",
                "emit_parallel_metrics": true, "selection_metric_level": "sample",
                "store_raw_predictions": true, "store_aggregated_predictions": true},
              "split_invocation": {
                "id": "split:cli.no.variant", "controller_id": null,
                "leakage_policy": {"split_unit": "sample", "forbid_origin_cross_fold": true,
                  "allow_observation_split_with_shared_target": false, "require_group_ids": false, "unsafe_flags": []},
                "params": {},
                "fold_set": {
                  "id": "folds:cli.no.variant",
                  "sample_ids": ["s1", "s2"],
                  "folds": [
                    {"fold_id": "fold:0", "train_sample_ids": ["s2"], "validation_sample_ids": ["s1"], "metadata": {}},
                    {"fold_id": "fold:1", "train_sample_ids": ["s1"], "validation_sample_ids": ["s2"], "metadata": {}}
                  ],
                  "sample_groups": {}
                }
              },
              "generation": {"strategy": "none", "dimensions": [], "max_variants": 1},
              "shape_plans": {},
              "data_bindings": {},
              "metadata": {}
            }
            "#,
        )
        .unwrap();
    let manifests: Vec<ControllerManifest> = serde_json::from_str(
            r#"
            [
              {"controller_id": "controller:filter", "controller_version": "0.1.0", "operator_kind": "exclude",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"},
              {"controller_id": "controller:transform", "controller_version": "0.1.0", "operator_kind": "transform",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"},
              {"controller_id": "controller:model", "controller_version": "0.1.0", "operator_kind": "model",
               "priority": 0, "supported_phases": ["FIT_CV", "REFIT", "PREDICT"], "input_ports": [], "output_ports": [],
               "data_requirements": null, "capabilities": ["deterministic", "thread_safe", "process_safe", "emits_predictions", "consumes_oof_predictions", "emits_artifacts", "stateful"],
               "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable"}
            ]
            "#,
        )
        .unwrap();
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).unwrap();
    }
    if let Some(generation) = generation {
        campaign.generation = serde_json::from_value(generation).unwrap();
    }
    build_execution_plan("plan:cli.no.variant", graph, campaign, &registry).unwrap()
}

/// `(variant, fold, sample) -> (y_pred, y_true)` for every VALIDATION prediction.
type ValidationObservations = BTreeMap<(String, String, String), (f64, f64)>;

/// Read the rows `--node-results-output` writes the way a host does: the variant comes from the
/// frame tag or from the native lineage, and targets pair with predictions by position. An
/// observation present twice is refused, so a re-surfaced winner cannot pass unnoticed.
fn validation_observations(rows: &[serde_json::Value]) -> ValidationObservations {
    fn blocks<T: serde::de::DeserializeOwned>(row: &serde_json::Value, key: &str) -> Vec<T> {
        row.get(key).map_or_else(Vec::new, |value| {
            serde_json::from_value(value.clone()).unwrap()
        })
    }

    let mut observations = ValidationObservations::new();
    for row in rows {
        let variant = row
            .get("variant_id")
            .or_else(|| row["lineage"].get("variant_id"))
            .and_then(serde_json::Value::as_str)
            .expect("every row names its variant");
        let targets = blocks::<RegressionTargetBlock>(row, "regression_targets");
        let fold_blocks = blocks::<PredictionBlock>(row, "predictions")
            .into_iter()
            .map(|block| {
                let units = block
                    .sample_ids
                    .into_iter()
                    .map(PredictionUnitId::Sample)
                    .collect::<Vec<_>>();
                (block.partition, block.fold_id, units, block.values)
            });
        let aggregated_blocks = blocks::<AggregatedPredictionBlock>(row, "aggregated_predictions")
            .into_iter()
            .map(|block| (block.partition, block.fold_id, block.unit_ids, block.values));
        for (index, (partition, fold, units, values)) in
            fold_blocks.chain(aggregated_blocks).enumerate()
        {
            if partition != PredictionPartition::Validation {
                continue;
            }
            let fold = fold.expect("validation predictions name their fold");
            assert_eq!(units, targets[index].unit_ids);
            for ((unit, y_pred), y_true) in units.iter().zip(&values).zip(&targets[index].values) {
                let PredictionUnitId::Sample(sample) = unit else {
                    panic!("unexpected prediction unit {unit:?}");
                };
                let key = (variant.to_string(), fold.to_string(), sample.to_string());
                assert!(
                    observations
                        .insert(key.clone(), (y_pred[0], y_true[0]))
                        .is_none(),
                    "duplicate observation {key:?}"
                );
            }
        }
    }
    observations
}

/// The observations the fixture defines, written out by hand: s1 is held out in fold:0 with y=1,
/// s2 in fold:1 with y=2, the winner predicts y and the loser predicts y + 1. Only the loser's
/// average belongs to these rows, since the winner's goes to `--oof-average-output`.
fn expected_two_variant_observations(winner: &str, loser: &str) -> ValidationObservations {
    [
        (winner, "fold:0", "s1", 1.0, 1.0),
        (winner, "fold:1", "s2", 2.0, 2.0),
        (loser, "fold:0", "s1", 2.0, 1.0),
        (loser, "fold:1", "s2", 3.0, 2.0),
        (loser, "avg", "s1", 2.0, 1.0),
        (loser, "avg", "s2", 3.0, 2.0),
        (loser, "w_avg", "s1", 2.0, 1.0),
        (loser, "w_avg", "s2", 3.0, 2.0),
    ]
    .into_iter()
    .map(|(variant, fold, sample, y_pred, y_true)| {
        (
            (variant.to_string(), fold.to_string(), sample.to_string()),
            (y_pred, y_true),
        )
    })
    .collect()
}

/// Serialize the rows the command writes, and check that they start with the native results, each
/// with the same JSON as when it is serialized on its own.
fn node_result_rows_with_unchanged_native_prefix(
    captured: &cv_refit::CapturedRefitBundle,
) -> Vec<serde_json::Value> {
    let serde_json::Value::Array(rows) = serde_json::to_value(captured.node_result_rows()).unwrap()
    else {
        panic!("node result rows must serialize as an array");
    };
    let native = serde_json::to_value(&captured.node_results).unwrap();
    assert_eq!(
        rows[..captured.node_results.len()],
        native.as_array().unwrap()[..]
    );
    rows
}

#[test]
fn param_sweep_node_results_carry_every_variant_without_touching_the_bundle() {
    // The biased variant comes first, so keeping the default variant would select the wrong one.
    let plan = simple_plan(Some(serde_json::json!({
        "strategy": "cartesian",
        "dimensions": [{"name": "model_offset", "choices": [
            {"label": "biased", "value": "biased", "param_overrides": [
                {"node_id": "model:choice0__pls", "params": {"offset": 1.0}}]},
            {"label": "accurate", "value": "accurate", "param_overrides": [
                {"node_id": "model:choice0__pls", "params": {"offset": 0.0}}]},
        ]}],
        "max_variants": 2,
    })));
    let variant = |label: &str| {
        plan.variants
            .iter()
            .find(|variant| variant.choices["model_offset"].label == label)
            .unwrap()
            .variant_id
            .clone()
    };
    let (winner, loser) = (variant("accurate"), variant("biased"));
    let limits = TrainingResourceLimits {
        cpu_threads: 2,
        memory_bytes: None,
        gpu_devices: Vec::new(),
        wall_time_ms: None,
    };
    let validation_calls = Arc::<AtomicUsize>::default();
    let controllers = scoring_cli_controllers(OperatorScoringCliController {
        id: ControllerId::new("controller:model").unwrap(),
        offsets: BTreeMap::new(),
        raw_payload: false,
        expected_resources: Some(limits.clone()),
        validation_calls: validation_calls.clone(),
    });
    let data_provider =
        InMemoryDataProvider::new(ControllerId::new("controller:data.provider").unwrap());

    for (kind, workers) in [(CliScheduler::Sequential, 1), (CliScheduler::Parallel, 2)] {
        let capture = |variant_id: Option<&VariantId>, top_k: usize| {
            build_bundle_from_cv_with_refit_count(
                CapturedRefitBundleInput {
                    plan: &plan,
                    data_provider: &data_provider,
                    runtime_controllers: &controllers,
                    bundle_id: "bundle:cli.param.select".to_string(),
                    variant_id: variant_id.map(ToString::to_string),
                    selections: BTreeMap::new(),
                    run_id: "run:cli.param.select".to_string(),
                    root_seed: 7,
                    scheduler: SchedulerConfig::new(kind, workers).unwrap(),
                    selection_metric: RegressionMetricKind::Rmse,
                    operator_variant_models: Vec::new(),
                    resource_limits: Some(limits.clone()),
                },
                true,
                top_k,
            )
            .unwrap()
        };
        let expected = expected_two_variant_observations(winner.as_str(), loser.as_str());

        let selected = capture(None, 1);
        // Two variants, two folds. A fresh winner fit would change stochastic scores.
        assert_eq!(validation_calls.swap(0, Ordering::Relaxed), 4);
        assert_eq!(selected.bundle.selected_variant_id.as_ref(), Some(&winner));
        let rows = node_result_rows_with_unchanged_native_prefix(&selected);
        assert_eq!(rows.len(), selected.node_results.len() + 4);
        assert_eq!(validation_observations(&rows), expected);

        // Pinning the same variant skips SELECT, so it has no loser evidence. Apart from the losers'
        // scalar reports and the records of the comparison, the selected run must publish exactly what the pinned run publishes.
        let pinned = capture(Some(&winner), 1);
        assert_eq!(pinned.node_result_rows().len(), pinned.node_results.len());
        let without_comparison = |bundle: &ExecutionBundle| {
            let mut bundle = bundle.clone();
            bundle.scores = None;
            bundle.metadata.remove("variant_records");
            bundle
        };
        assert_eq!(
            without_comparison(&selected.bundle),
            without_comparison(&pinned.bundle)
        );
        assert_eq!(
            selected.prediction_cache_payloads,
            pinned.prediction_cache_payloads
        );
        assert_eq!(selected.artifact_store.len(), pinned.artifact_store.len());
        assert_eq!(selected.fit_cv_result_count, pinned.fit_cv_result_count);
        assert_eq!(selected.refit_result_count, pinned.refit_result_count);
        assert!(selected
            .lineage_records
            .iter()
            .all(|record| record.variant_id.as_ref() == Some(&winner)));

        // The explicit pin is honored even when native SELECT would have chosen otherwise.
        let pinned_loser = capture(Some(&loser), 1);
        assert_eq!(
            pinned_loser.bundle.selected_variant_id.as_ref(),
            Some(&loser)
        );

        // Refitting the runner-up adds its native REFIT rows, not a second copy of its OOF rows.
        assert_eq!(validation_calls.swap(0, Ordering::Relaxed), 4); // two pinned controls
        let refit_both = capture(None, 2);
        assert_eq!(validation_calls.swap(0, Ordering::Relaxed), 4);
        let rows = node_result_rows_with_unchanged_native_prefix(&refit_both);
        assert_eq!(
            refit_both.refit_result_count,
            2 * selected.refit_result_count
        );
        assert_eq!(rows.len(), refit_both.node_results.len() + 4);
        assert_eq!(validation_observations(&rows), expected);
    }
}

#[test]
fn operator_sweep_node_results_carry_every_variant_and_its_label() {
    let plan = operator_select_union_plan();
    let mut model = operator_select_model();
    let labels = BTreeMap::from([
        ("choice0".to_string(), "a".repeat(64)),
        ("choice1".to_string(), "b".repeat(64)),
    ]);
    model.variant_labels = labels.clone();
    let variants =
        dag_ml_core::enumerate_operator_variants(std::slice::from_ref(&model), Some(7)).unwrap();
    let variant = |label: &str| {
        variants
            .iter()
            .find(|variant| variant.choices[&model.dimension.name].label == label)
            .unwrap()
            .variant_id
            .clone()
    };
    let (winner, loser) = (variant("choice0"), variant("choice1"));
    let data_provider =
        InMemoryDataProvider::new(ControllerId::new("controller:data.provider").unwrap());
    let validation_calls = Arc::<AtomicUsize>::default();
    let controllers = operator_select_cli_counted(false, validation_calls.clone());

    let input = || CapturedRefitBundleInput {
        plan: &plan,
        data_provider: &data_provider,
        runtime_controllers: &controllers,
        bundle_id: "bundle:cli.operator.rows".to_string(),
        variant_id: None,
        selections: BTreeMap::new(),
        run_id: "run:cli.operator.rows".to_string(),
        root_seed: 7,
        scheduler: SchedulerConfig::new(CliScheduler::Sequential, 1).unwrap(),
        selection_metric: RegressionMetricKind::Rmse,
        operator_variant_models: vec![model.clone()],
        resource_limits: None,
    };
    let captured = build_bundle_from_cv_then_captured_refit(input()).unwrap();

    assert_eq!(captured.bundle.selected_variant_id.as_ref(), Some(&winner));
    assert_eq!(validation_calls.load(Ordering::Relaxed), 4);
    let rows = node_result_rows_with_unchanged_native_prefix(&captured);
    let synthetic = &rows[captured.node_results.len()..];
    assert_eq!(synthetic.len(), 4);
    for row in synthetic {
        assert_eq!(row["node_id"], "model:choice1__ridge");
        assert_eq!(row["variant_label"], labels["choice1"].as_str());
    }
    assert_eq!(
        validation_observations(&rows),
        expected_two_variant_observations(winner.as_str(), loser.as_str())
    );

    // The published bundle and the native counters describe the winner only.
    assert!(captured
        .bundle
        .refit_artifacts
        .iter()
        .all(|record| record.node_id.as_str() == "model:choice0__pls"));
    assert!(captured.prediction_cache_payloads.is_empty());
    assert_eq!(captured.fit_cv_oof_prediction_block_count, 2);
    assert_eq!(
        captured.node_results.len(),
        captured.fit_cv_result_count + captured.refit_result_count
    );
    let summary = &captured.bundle.metadata["oof_prediction_summary"];
    assert_eq!(summary.as_array().unwrap().len(), 1);
    assert_eq!(summary[0]["producer_node"], "model:choice0__pls");
    assert_eq!(summary[0]["block_count"], 2);

    let both = build_bundle_from_cv_with_refit_count(input(), true, 2).unwrap();
    assert_eq!(validation_calls.load(Ordering::Relaxed), 8);
    assert_eq!(
        both.bundle.metadata["selected_refit_variant_ids"],
        serde_json::json!([winner, loser])
    );
    assert_eq!(
        validation_observations(&node_result_rows_with_unchanged_native_prefix(&both)),
        validation_observations(&rows)
    );
    assert_eq!(both.refit_result_count, 2 * captured.refit_result_count);

    // Without scores there is no choice: the plan with every operator runs, as in 0.12.1.
    let mut fitted = Vec::new();
    let prepared = dag_ml_core::cv_refit::prepare_refit_with_scheduler(
        &plan,
        std::slice::from_ref(&model),
        &RunId::new("run:operator.unscored").unwrap(),
        7,
        RegressionMetricKind::Rmse,
        None,
        2,
        |fold_plan, context| {
            fitted.push((
                fold_plan.node_plans.len(),
                context.variant_id.clone().unwrap(),
            ));
            Ok(Vec::new())
        },
    )
    .unwrap();
    let whole = (plan.node_plans.len(), plan.variants[0].variant_id.clone());
    assert_eq!(fitted.last(), Some(&whole));
    assert_eq!(prepared.context.variant_id, Some(whole.1.clone()));
    assert_eq!(prepared.resolved.variant_id, whole.1);
    assert!(prepared.resolved.pruned_plan.is_none());
    assert!(prepared.resolved.ranked_variant_ids.is_empty());
    assert!(prepared.additional.is_empty());
}

#[test]
fn host_hpo_cli_runs_parallel_pruning_and_resumes_native_checkpoint() {
    let directory = std::env::temp_dir().join(format!(
        "dagml-host-hpo-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    let plan_path = directory.join("plan.json");
    let envelope_path = directory.join("envelope.json");
    let request_path = directory.join("request.json");
    let output_path = directory.join("output.json");
    let graph: GraphSpec =
        serde_json::from_str(include_str!("../../../examples/minimal_graph.json")).unwrap();
    let mut campaign: CampaignSpec = serde_json::from_str(include_str!(
        "../../../examples/campaign_oof_generation.json"
    ))
    .unwrap();
    campaign.generation = Default::default();
    campaign.data_bindings.clear();
    let manifests: Vec<ControllerManifest> =
        serde_json::from_str(include_str!("../../../examples/controller_manifests.json")).unwrap();
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest).unwrap();
    }
    let plan = build_execution_plan("plan:cli.host_hpo", graph, campaign, &registry).unwrap();
    std::fs::write(&plan_path, serde_json::to_vec(&plan).unwrap()).unwrap();
    std::fs::write(
        &envelope_path,
        include_bytes!(
            "../../../examples/fixtures/data/coordinator_data_plan_envelope_sample12.json"
        ),
    )
    .unwrap();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let operator = root.join("examples/adapters/hpo_process_controller.py");
    let mut optimizers = vec![root.join("examples/adapters/hpo_optimizer_jsonl.py")];
    let r_available = std::process::Command::new("Rscript")
        .arg("--version")
        .output()
        .is_ok();
    if r_available {
        optimizers.push(root.join("examples/adapters/hpo_optimizer_jsonl.R"));
    } else {
        assert_ne!(std::env::var("DAGML_REQUIRE_HPO_R").as_deref(), Ok("1"));
    }
    let octave_available = std::process::Command::new("octave")
        .arg("--version")
        .output()
        .is_ok();
    if octave_available {
        optimizers.push(root.join("examples/adapters/hpo_optimizer_matlab.sh"));
    } else {
        assert_ne!(
            std::env::var("DAGML_REQUIRE_HPO_MATLAB").as_deref(),
            Ok("1")
        );
    }
    for (adapter_index, optimizer) in optimizers.iter().enumerate() {
        let checkpoint_path = directory.join(format!("checkpoint-{adapter_index}.json"));
        for budget in [2, 3] {
            std::fs::write(
                &request_path,
                serde_json::to_vec(&serde_json::json!({
                    "target_node": "model:base", "trial_budget": budget,
                    "metric": "rmse", "direction": "minimize",
                    "optimizer_descriptor": {"adapter": "example"},
                    "progressive_pruning": true,
                }))
                .unwrap(),
            )
            .unwrap();
            run_host_hpo_cli(
                &plan_path,
                &envelope_path,
                &request_path,
                &operator,
                false,
                optimizer,
                2,
                Some(&checkpoint_path),
                Some(&output_path),
                Duration::from_secs(10),
                Duration::ZERO,
            )
            .unwrap();
            let result: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&output_path).unwrap()).unwrap();
            assert_eq!(result["status"], "completed");
            assert_eq!(result["trials"].as_array().unwrap().len(), budget);
            assert_eq!(result["selected_trial_index"], 0);
            let checkpoint: HostHpoCheckpoint =
                serde_json::from_slice(&std::fs::read(&checkpoint_path).unwrap()).unwrap();
            assert_eq!(checkpoint.trials.len(), budget);
            checkpoint.verify_seal().unwrap();
        }
    }
    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn no_variant_capture_replays_against_union_plan_unchanged() {
    // A no-operator-generator / single-variant capture must leave `effective_plan` None, so the
    // replay binds to the union (input) plan exactly as before — operator-SELECT routing changes
    // nothing for the non-operator path.
    let plan = simple_no_variant_plan();
    let data_provider =
        InMemoryDataProvider::new(ControllerId::new("controller:data.provider").unwrap());
    let controllers = operator_select_cli_controllers();
    let scheduler = SchedulerConfig::new(CliScheduler::Sequential, 1).unwrap();

    let captured = build_bundle_from_cv_then_captured_refit(CapturedRefitBundleInput {
        plan: &plan,
        data_provider: &data_provider,
        runtime_controllers: &controllers,
        bundle_id: "bundle:cli.no.variant".to_string(),
        variant_id: None,
        selections: BTreeMap::new(),
        run_id: "run:cli.no.variant".to_string(),
        root_seed: 7,
        scheduler,
        selection_metric: RegressionMetricKind::Rmse,
        operator_variant_models: Vec::new(),
        resource_limits: None,
    })
    .expect("no-variant CV+refit capture must succeed");

    assert!(
        captured.effective_plan.is_none(),
        "a non-operator-SELECT capture must NOT thread out a pruned plan (union is the refit plan)"
    );
    // The captured bundle validates against the union (input) plan — the unchanged path.
    captured
        .bundle
        .validate_against_plan(&plan)
        .expect("non-operator bundle must validate against the union plan");

    // The replay binds to the union plan (effective_plan is None) and succeeds — unchanged.
    let replay_request = ReplayPhaseRequest {
        bundle_id: captured.bundle.bundle_id.clone(),
        phase: Phase::Predict,
        data_envelope_keys: Vec::new(),
    };
    let envelopes = BTreeMap::new();
    let replay_plan = captured.effective_plan.as_ref().unwrap_or(&plan);
    let mut replay_ctx =
        RunContext::new(RunId::new("run:cli.no.variant:predict").unwrap(), Some(7));
    let replay_results = execute_bundle_replay_with_scheduler(
        scheduler,
        BundleReplayExecution {
            plan: replay_plan,
            bundle: &captured.bundle,
            replay_request: &replay_request,
            prediction_cache_store: None,
            controllers: &controllers,
            data_provider: &data_provider,
            artifact_store: &captured.artifact_store,
            data_envelopes: &envelopes,
        },
        &mut replay_ctx,
    )
    .expect("no-variant replay against the union plan must succeed");
    assert!(!replay_results.is_empty());
}

#[test]
fn cv_and_refit_capture_detach_raw_artifact_bytes() {
    let plan = simple_no_variant_plan();
    let data_provider =
        InMemoryDataProvider::new(ControllerId::new("controller:data.provider").unwrap());
    let controllers = operator_select_cli_controllers_with_raw(true);
    let scheduler = SchedulerConfig::new(CliScheduler::Sequential, 1).unwrap();
    for cv in [false, true] {
        let input = CapturedRefitBundleInput {
            plan: &plan,
            data_provider: &data_provider,
            runtime_controllers: &controllers,
            bundle_id: format!("bundle:cli.raw.capture:{cv}"),
            variant_id: None,
            selections: BTreeMap::new(),
            run_id: format!("run:cli.raw.capture:{cv}"),
            root_seed: 7,
            scheduler,
            selection_metric: RegressionMetricKind::Rmse,
            operator_variant_models: Vec::new(),
            resource_limits: None,
        };
        let captured = if cv {
            build_bundle_from_cv_then_captured_refit(input)
        } else {
            build_bundle_from_captured_refit(input)
        }
        .expect("raw REFIT payload capture must succeed");
        assert_eq!(captured.bundle.refit_artifacts.len(), 1);
        let id = &captured.bundle.refit_artifacts[0].artifact.id;
        assert_eq!(
            captured.bundle.raw_artifact_payloads.get(id),
            Some(&b"portable-raw".to_vec().into())
        );
        captured.bundle.validate_against_plan(&plan).unwrap();
        let mut tampered = captured.bundle.clone();
        let changed = b"portable-raw\0".to_vec().into();
        tampered.raw_artifact_payloads.insert(id.clone(), changed);
        assert!(tampered.validate_against_plan(&plan).is_err());
    }
}

#[test]
fn cv_only_capture_skips_refit_and_keeps_native_oof_scores() {
    let plan = simple_no_variant_plan();
    let data_provider =
        InMemoryDataProvider::new(ControllerId::new("controller:data.provider").unwrap());
    let controllers = operator_select_cli_controllers();
    let scheduler = SchedulerConfig::new(CliScheduler::Sequential, 1).unwrap();
    let captured = build_bundle_from_cv_with_optional_refit(
        CapturedRefitBundleInput {
            plan: &plan,
            data_provider: &data_provider,
            runtime_controllers: &controllers,
            bundle_id: "bundle:cli.cv.only".to_string(),
            variant_id: None,
            selections: BTreeMap::new(),
            run_id: "run:cli.cv.only".to_string(),
            root_seed: 7,
            scheduler,
            selection_metric: RegressionMetricKind::Rmse,
            operator_variant_models: Vec::new(),
            resource_limits: None,
        },
        false,
    )
    .expect("native CV-only capture must succeed");

    assert!(captured.fit_cv_result_count > 0);
    assert_eq!(captured.refit_result_count, 0);
    assert!(captured.artifact_store.is_empty());
    assert!(captured.bundle.refit_artifacts.is_empty());
    assert_eq!(
        captured.bundle.metadata.get("refit_enabled"),
        Some(&serde_json::json!(false))
    );
    assert_eq!(
        captured.bundle.metadata.get("variant_catalog"),
        Some(&serde_json::json!(plan.variants))
    );
    assert!(captured.bundle.scores.is_some());
    assert!(!captured.oof_average_results.is_empty());
    assert_eq!(captured.node_results.len(), captured.fit_cv_result_count);
    assert!(serde_json::to_value(&captured.node_results)
        .unwrap()
        .is_array());
    captured.bundle.validate_against_plan(&plan).unwrap();
}

#[test]
fn persistent_process_controller_roundtrips_portable_raw_artifact_frames() {
    let directory = std::env::temp_dir().join(format!(
        "dagml-cli-raw-bridge-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&directory).unwrap();
    let adapter = directory.join("raw_adapter.py");
    std::fs::write(
            &adapter,
            r#"import json
import sys

for line in sys.stdin:
    frame = json.loads(line)
    if frame['type'] == 'init':
        reply = {'type': 'ack', 'schema_version': 1, 'status': 'initialized'}
    elif frame['type'] == 'close':
        reply = {'type': 'ack', 'schema_version': 1, 'status': 'closed'}
        print(json.dumps(reply), flush=True)
        break
    elif frame['type'] == 'portable_artifact':
        task = frame['task']
        if task['operation'] == 'export_artifact_payload':
            result = {'operation': 'exported_artifact_payload', 'schema_version': 1, 'payload': [1, 2, 3, 4]}
        elif task['operation'] == 'hydrate_artifact_payload':
            assert task['payload'] == [1, 2, 3, 4]
            result = {'operation': 'hydrated_artifact_payload', 'schema_version': 1,
                      'handle': {'handle': 404, 'kind': 'model',
                                 'owner_controller': task['request']['controller_id']}}
        elif task['operation'] == 'release_hydrated_artifact_payload':
            assert task['handle']['handle'] == 404
            result = {'operation': 'released_hydrated_artifact_payload', 'schema_version': 1}
        else:
            raise RuntimeError(task['operation'])
        reply = {'type': 'portable_artifact', 'schema_version': 1, 'result': result}
    else:
        raise RuntimeError(frame['type'])
    print(json.dumps(reply), flush=True)
"#,
        )
        .unwrap();
    let id = ControllerId::new("controller:cli.raw.bridge").unwrap();
    let session =
        PersistentProcessSession::spawn(&id, &adapter, 0, 1, Duration::from_secs(5)).unwrap();
    let artifact_id = ArtifactId::new("artifact:cli.raw.bridge").unwrap();
    let controller = PersistentProcessRuntimeController {
        id: id.clone(),
        adapter,
        config: ProcessAdapterRuntimeConfig {
            process_workers: 1,
            timeout: Duration::from_secs(5),
            retries: 0,
        },
        sessions: vec![Mutex::new(session)],
        portable_artifact_bridge: true,
        refit_artifact_workers: Mutex::new(BTreeMap::from([(artifact_id.clone(), 0)])),
        hydrated_artifact_workers: Mutex::new(BTreeMap::new()),
    };
    let payload = controller
        .export_artifact_payload(&artifact_id)
        .unwrap()
        .unwrap();
    assert_eq!(payload, vec![1, 2, 3, 4]);
    let request: ArtifactMaterializationRequest = serde_json::from_value(serde_json::json!({
        "run_id": "run:cli.raw.bridge", "bundle_id": "bundle:cli.raw.bridge",
        "node_id": "model:cli.raw.bridge", "phase": "PREDICT", "variant_id": null,
        "controller_id": id.as_str(), "artifact": {
            "id": artifact_id.as_str(), "kind": "model", "controller_id": id.as_str(),
            "backend": "raw", "size_bytes": 4
        }, "params_fingerprint": "0".repeat(64)
    }))
    .unwrap();
    let handle = controller
        .hydrate_artifact_payload(&request, &payload)
        .unwrap();
    assert_eq!(handle.handle, 404);
    controller
        .release_hydrated_artifact_payload(&handle)
        .unwrap();
    assert!(controller
        .release_hydrated_artifact_payload(&handle)
        .is_err());
    drop(controller);
    std::fs::remove_dir_all(directory).unwrap();
}
