//! External host witnesses for the opaque RuntimeDataProvider contract.
use dag_ml_core::Relations;
use dag_ml_core::SampleRelationSet;
use dag_ml_core::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

const MODEL: &str = "model:opaque";
const CONTROLLER: &str = "controller:external.opaque";

struct Source {
    name: &'static str,
    representation: &'static str,
    type_id: &'static str,
    descriptor: Value,
    rows: [Value; 2],
}

fn sources() -> Vec<Source> {
    vec![
        Source {
            name: "weather",
            representation: "series_mv",
            type_id: "time_series",
            descriptor: json!({"features":["temperature","rain"],"units":["K","mm"],
                "time_reference":"UTC","availability":"observed"}),
            rows: [
                json!({"timestamp":"2026-01-01T04:00Z","values":[271,0],"available":[true,true]}),
                json!({"timestamp":"2026-01-01T07:00Z","values":[275,null],"available":[true,false]}),
            ],
        },
        Source {
            name: "series",
            representation: "series_ragged",
            type_id: "time_series",
            descriptor: json!({"layout":"packed","time_unit":"ms","channels":["intensity"]}),
            rows: [
                json!({"offsets":[0,0],"timestamps":[],"values":[],"presence":false,"mask":[]}),
                json!({"offsets":[0,2],"timestamps":[0,17],"values":[0,42],"presence":true,"mask":[true,false]}),
            ],
        },
        Source {
            name: "rgb",
            representation: "rgb_image",
            type_id: "image_rgb",
            descriptor: json!({"layout":"HWC","channels":["R","G","B"],"shape":[1,2,3],"dtype":"u8"}),
            rows: [
                json!({"origin":"camera:A","values":[[[1,2,3],[4,5,6]]]}),
                json!({"origin":"camera:B","values":[[[7,8,9],[10,11,12]]]}),
            ],
        },
        Source {
            name: "cube",
            representation: "cube_hwb",
            type_id: "hyperspectral_cube",
            descriptor: json!({"layout":"HWB","shape":[2,1,2],"bands_nm":[900,1100],
                "calibration":{"scale":0.001},"dtype":"u16"}),
            rows: [
                json!({"origin":"scene:A","window":[4,8,2,1],"values":[[[0,120]],[[2,100]]],"mask":[true,true,true,false]}),
                json!({"origin":"scene:B","window":[7,9,2,1],"values":[[[11,20]],[[32,40]]],"mask":[true,true,true,true]}),
            ],
        },
        Source {
            name: "markers",
            representation: "genetic_markers",
            type_id: "genotype",
            descriptor: json!({"markers":["rs17","rs29"],"alleles":[["A","T"],["C","G"]],"encoding":"alt_dosage"}),
            rows: [
                json!({"individual":"individual:A","dosage":[0,null],"mask":[true,false]}),
                json!({"individual":"individual:B","dosage":[2,1],"mask":[true,true]}),
            ],
        },
        Source {
            name: "mixed",
            representation: "tabular_mixed",
            type_id: "table",
            descriptor: json!({"fields":[["mass","f64"],["cultivar","category"],["notes","utf8"]]}),
            rows: [json!([2.5, "seen", null]), json!([null, "unseen", "note"])],
        },
    ]
}

fn sample(id: &str) -> SampleId {
    SampleId::new(id).unwrap()
}

fn relations(ids: &[&str]) -> Relations {
    Relations::from(SampleRelationSet {
        records: ids
            .iter()
            .map(|&id| {
                SampleRelation::new(ObservationId::new(format!("obs:{id}")).unwrap(), sample(id))
            })
            .collect(),
    })
}

fn fold_set() -> Value {
    json!({
        "id":"outer", "sample_ids":["A","B"],
        "folds":[
            {"fold_id":"fold:0","train_sample_ids":["A"],"validation_sample_ids":["B"]},
            {"fold_id":"fold:1","train_sample_ids":["B"],"validation_sample_ids":["A"]}
        ],
        "train_exclusion":"relations",
        "target_missing_sample_ids":["missing"]
    })
}

fn declaration(sources: &[Source]) -> PipelineDslSpec {
    let ports: Vec<_> = sources
        .iter()
        .map(|source| {
            json!({
                "name":source.name, "accepted_representations":[source.representation],
                "accepted_types":[source.type_id],
                "metadata":{"source_id":source.name,"opaque":true}
            })
        })
        .collect();
    serde_json::from_value(json!({
        "id":"opaque-host", "root_seed":5,
        "split_invocation":{"id":"split:opaque","fold_set":fold_set()},
        "steps":[{"kind":"model","id":MODEL,"operator":{"type":"ExternalOpaqueFixture"},
            "model_input":{"ports":ports}}]
    }))
    .unwrap()
}

fn build_plan(sources: &[Source], training: &Relations, missing: bool) -> Result<ExecutionPlan> {
    let mut declaration = declaration(sources);
    if training
        .records
        .iter()
        .any(|record| record.group_id.is_some())
    {
        declaration.leakage_policy = Some(LeakageUnitPolicy {
            split_unit: SplitUnit::Group,
            require_group_ids: true,
            ..Default::default()
        });
    }
    let mut compiled = compile_pipeline_dsl_with_generation(&declaration)?;
    let node = &compiled.graph.nodes[0];
    let mut controller = HostControllerSpec::new(CONTROLLER, "1", NodeKind::Model);
    controller.input_ports = Some(node.ports.inputs.clone());
    controller.output_ports = Some(node.ports.outputs.clone());
    controller.data_requirements = Some(node.metadata[DSL_MODEL_INPUT_METADATA_KEY].clone());
    let mut registry = ControllerRegistry::new();
    registry.register(controller.derive()?)?;
    let bindings = sources
        .iter()
        .enumerate()
        .skip(if missing { 1 } else { 0 })
        .map(|(index, source)| DataBinding {
            node_id: node.id.clone(),
            input_name: source.name.into(),
            request_id: format!("request:{}", source.name),
            // Stand-in DMD digests for the synthetic provider. The scheduler
            // compares these strings and never sees the feature descriptor.
            schema_fingerprint: format!("{:064x}", index + 10),
            plan_fingerprint: format!("{:064x}", index + 30),
            relation_fingerprint: Some(training.fingerprint().unwrap()),
            output_representation: source.representation.into(),
            feature_set_id: None,
            source_ids: vec![source.name.into()],
            require_relations: true,
            view_policy: DataViewPolicy::default(),
            metadata: BTreeMap::new(),
        })
        .collect();
    compiled
        .campaign_template
        .data_bindings
        .insert(node.id.clone(), bindings);
    build_execution_plan(
        "plan:opaque",
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
}

fn envelopes(
    plan: &ExecutionPlan,
    training: &Relations,
    cohort: &PredictCohort,
) -> BTreeMap<String, ExternalDataPlanEnvelope> {
    plan.campaign
        .data_bindings
        .values()
        .flatten()
        .map(|binding| {
            (
                data_binding_requirement_key(&binding.node_id, &binding.input_name),
                ExternalDataPlanEnvelope {
                    schema_version: 2,
                    schema_fingerprint: binding.schema_fingerprint.clone(),
                    plan_fingerprint: binding.plan_fingerprint.clone(),
                    relation_fingerprint: binding.relation_fingerprint.clone(),
                    data_content_fingerprint: None,
                    target_content_fingerprint: None,
                    coordinator_relations: Some(training.clone()),
                    predict_cohort: Some(cohort.clone()),
                },
            )
        })
        .collect()
}

#[derive(Debug)]
struct View {
    name: String,
    descriptor: Value,
    rows: Vec<Value>,
}

type Arena = Arc<Mutex<BTreeMap<u64, View>>>;

struct Provider<'a> {
    sources: &'a [Source],
    arena: Arena,
    next: std::sync::atomic::AtomicU64,
    changed: Option<&'a str>,
}

impl RuntimeDataProvider for Provider<'_> {
    fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
        let handle = self
            .sources
            .iter()
            .position(|source| request.binding.source_ids.as_slice() == [source.name])
            .ok_or_else(|| DagMlError::RuntimeValidation("missing source payload".into()))?;
        Ok(HandleRef {
            handle: handle as u64 + 1,
            kind: HandleKind::Data,
            owner_controller: ControllerId::new("controller:external.data").unwrap(),
        })
    }

    fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
        let source = &self.sources[request.data_handle.handle as usize - 1];
        // Storage order can differ between sources. This source publishes B
        // before A. Both are selected by key, including for a fresh cohort.
        let stored = [("B", &source.rows[1]), ("A", &source.rows[0])];
        let rows = request
            .view
            .sample_ids
            .as_ref()
            .unwrap()
            .iter()
            .map(|id| {
                let suffix = id.as_str().trim_start_matches("new_");
                stored
                    .iter()
                    .find(|(available, _)| *available == suffix)
                    .unwrap()
                    .1
                    .clone()
            })
            .collect();
        let handle = self.next.load(std::sync::atomic::Ordering::SeqCst);
        self.next
            .store(handle + 1, std::sync::atomic::Ordering::SeqCst);
        let mut descriptor = source.descriptor.clone();
        if self.changed == Some(source.name) {
            descriptor["markers"] = json!(["rs29", "rs17"]);
        }
        self.arena.lock().unwrap().insert(
            handle,
            View {
                name: source.name.into(),
                descriptor,
                rows,
            },
        );
        Ok(HandleRef {
            handle,
            kind: HandleKind::DataView,
            owner_controller: request.data_handle.owner_controller.clone(),
        })
    }

    fn generated_views_enabled(&self) -> bool {
        true
    }

    fn make_view_attested(&self, request: &DataViewRequest) -> Result<AttestedDataView> {
        let handle = self.make_view(request)?;
        Ok(AttestedDataView {
            receipt: Some(DataViewReceipt {
                handle: handle.clone(),
                view_key: request.view_key.clone(),
                sample_ids: request.view.sample_ids.clone().unwrap(),
                schema_fingerprint: if self.changed == Some(request.input_name.as_str()) {
                    "e".repeat(64)
                } else {
                    request.binding.schema_fingerprint.clone()
                },
                content_fingerprint: "d".repeat(64),
            }),
            handle,
        })
    }

    fn discard_view(&self, handle: &HandleRef) -> Result<()> {
        self.arena
            .lock()
            .unwrap()
            .remove(&handle.handle)
            .expect("live view");
        Ok(())
    }
}

struct InspectingController {
    id: ControllerId,
    arena: Arena,
    expected: BTreeMap<String, (Value, [Value; 2])>,
    observed: Arc<Mutex<Vec<Phase>>>,
}

impl RuntimeController for InspectingController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        self.observed.lock().unwrap().push(task.phase);
        let mut arena = self.arena.lock().unwrap();
        let mut categories = BTreeMap::new();
        for (key, selected) in &task.data_views {
            let view = arena
                .remove(&task.input_handles[key].handle)
                .expect("one live host view");
            let (descriptor, expected_rows) = &self.expected[&view.name];
            assert_eq!(&view.descriptor, descriptor);
            let order = selected.sample_ids.as_ref().unwrap();
            let expected = order
                .iter()
                .map(|sample| match sample.as_str() {
                    "A" | "new_A" => expected_rows[0].clone(),
                    "B" | "new_B" => expected_rows[1].clone(),
                    other => panic!("sample {other} escaped its scope"),
                })
                .collect::<Vec<_>>();
            assert_eq!(view.rows, expected);
            if view.name == "mixed" {
                categories.insert(selected.partition, view.rows[0][1].clone());
            }
        }
        assert!(arena.is_empty());
        let validation = task.phase == Phase::FitCv;
        let (partition, sample_ids, values) = if validation {
            let learned_category = &categories[&DataRequestPartition::FoldTrain];
            let validation_category = &categories[&DataRequestPartition::FoldValidation];
            let validation_ids = task.data_views["data:mixed:validation"]
                .sample_ids
                .clone()
                .unwrap();
            // The vocabulary sees one training category, so the independently
            // known encoded value of the validation category is zero.
            assert_ne!(learned_category, validation_category);
            (
                "validation",
                validation_ids,
                vec![vec![f64::from(u8::from(
                    learned_category == validation_category,
                ))]],
            )
        } else {
            assert_eq!(task.phase, Phase::Predict);
            let ids = vec![sample("new_A"), sample("new_B")];
            assert!(task
                .data_views
                .values()
                .all(|view| view.sample_ids.as_ref() == Some(&ids)));
            ("final", ids, vec![vec![3.0], vec![7.0]])
        };
        let consumed: BTreeMap<_, _> = task
            .data_view_receipts
            .iter()
            .map(|(key, receipt)| {
                let fit = task.data_views[key].partition == DataRequestPartition::FoldTrain;
                (
                    key.clone(),
                    DataViewConsumption {
                        receipt: receipt.clone(),
                        read_batches: vec![receipt.sample_ids.clone()],
                        model_calls: vec![ModelInputCall {
                            operation: if fit {
                                ModelInputOperation::Fit
                            } else {
                                ModelInputOperation::Predict
                            },
                            sample_ids: receipt.sample_ids.clone(),
                            input_fingerprint: receipt.content_fingerprint.clone(),
                            target_fingerprint: fit.then(|| "a".repeat(64)),
                        }],
                    },
                )
            })
            .collect();
        // Deterministic host prediction demonstrates the public controller/result
        // route without claiming a fitted estimator for any feature family.
        let targets = if validation {
            vec![RegressionTargetBlock {
                level: PredictionLevel::Sample,
                unit_ids: sample_ids
                    .iter()
                    .cloned()
                    .map(PredictionUnitId::Sample)
                    .collect(),
                values: vec![vec![if sample_ids[0].as_str() == "A" {
                    1.0
                } else {
                    2.0
                }]]
                .into(),
                validity_masks: None,
                target_names: vec!["y".into()],
            }]
        } else {
            Vec::new()
        };
        serde_json::from_value(json!({
            "node_id":task.node_plan.node_id,
            "outputs":{}, "consumed_data_views":consumed, "regression_targets":targets,
            "predictions":[{
                "producer_node":task.node_plan.node_id, "partition":partition, "fold_id":task.fold_id,
                "sample_ids":sample_ids, "values":values,
                "target_names":["y"]
            }],
            "lineage":{
                "record_id":format!("lineage:opaque:{}", task.fold_id.as_ref().map_or("terminal", |fold| fold.as_str())), "run_id":task.run_id, "node_id":task.node_plan.node_id,
                "phase":task.phase,"controller_id":task.node_plan.controller_id,
                "controller_version":task.node_plan.controller_version,
                "variant_id":task.variant_id, "fold_id":task.fold_id,
                "params_fingerprint":task.node_plan.params_fingerprint,"seed":task.seed
            }
        })).map_err(|error| DagMlError::RuntimeValidation(error.to_string()))
    }
}

fn controllers(
    sources: &[Source],
    arena: &Arena,
) -> (RuntimeControllerRegistry, Arc<Mutex<Vec<Phase>>>) {
    let mut controllers = RuntimeControllerRegistry::new();
    let observed = Arc::new(Mutex::new(Vec::new()));
    controllers
        .register(Box::new(InspectingController {
            id: ControllerId::new(CONTROLLER).unwrap(),
            arena: arena.clone(),
            expected: sources
                .iter()
                .map(|source| {
                    (
                        source.name.into(),
                        (source.descriptor.clone(), source.rows.clone()),
                    )
                })
                .collect(),
            observed: observed.clone(),
        }))
        .unwrap();
    (controllers, observed)
}

fn provider<'a>(
    sources: &'a [Source],
    arena: &Arena,
    plan: &ExecutionPlan,
    envelopes: BTreeMap<String, ExternalDataPlanEnvelope>,
    changed: Option<&'a str>,
) -> Result<EnvelopeAttestedRuntimeDataProvider<Provider<'a>>> {
    EnvelopeAttestedRuntimeDataProvider::new(
        Provider {
            sources,
            arena: arena.clone(),
            next: std::sync::atomic::AtomicU64::new(100),
            changed,
        },
        plan.campaign.data_bindings.values().flatten().cloned(),
        envelopes,
    )
}

fn fresh_context() -> RunContext {
    RunContext::new(RunId::new("run:opaque").unwrap(), Some(5))
}

fn inference_cohort() -> PredictCohort {
    PredictCohort::from_relations(
        PredictCohortRole::Inference,
        relations(&["new_B", "new_A"]),
        vec!["y".into()],
        "b".repeat(64),
        None,
    )
    .unwrap()
}

#[test]
fn opaque_named_inputs_deliver_each_family_and_one_joint_target_free_cohort() {
    let all = sources();
    let training = relations(&["B", "A", "missing"]);
    for sources in all
        .iter()
        .map(std::slice::from_ref)
        .chain(std::iter::once(all.as_slice()))
    {
        let plan = build_plan(sources, &training, false).unwrap();
        let plan = ExecutionPlan::from_json(&serde_json::to_string(&plan).unwrap()).unwrap();
        let cohort = inference_cohort();
        assert!(cohort.target_content_fingerprint.is_none());
        let arena = Arena::default();
        let provider = provider(
            sources,
            &arena,
            &plan,
            envelopes(&plan, &training, &cohort),
            None,
        )
        .unwrap();
        let (controllers, observed) = controllers(sources, &arena);
        let results = SequentialScheduler
            .execute_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut fresh_context(),
                Phase::Predict,
            )
            .unwrap();
        assert_eq!(results[0].predictions[0].values, [vec![3.0], vec![7.0]]);
        assert_eq!(*observed.lock().unwrap(), [Phase::Predict]);
        assert!(arena.lock().unwrap().is_empty());
    }
}

#[test]
fn opaque_named_inputs_refuse_missing_bindings_changed_schemas_and_different_cohorts() {
    let sources = sources();
    let training = relations(&["B", "A", "missing"]);
    assert!(build_plan(&sources, &training, true)
        .unwrap_err()
        .to_string()
        .contains("DataBinding is required"));
    let plan = build_plan(&sources, &training, false).unwrap();
    let cohort = inference_cohort();
    let envelopes = envelopes(&plan, &training, &cohort);
    let arena = Arena::default();
    let (controllers, observed) = controllers(&sources, &arena);
    let mut changed_envelope = envelopes.clone();
    changed_envelope
        .get_mut("model:opaque.markers")
        .unwrap()
        .schema_fingerprint = "a".repeat(64);
    assert!(provider(&sources, &arena, &plan, changed_envelope, None)
        .err()
        .unwrap()
        .to_string()
        .contains("schema fingerprint mismatch"));
    let mut misaligned = envelopes.clone();
    misaligned
        .get_mut("model:opaque.rgb")
        .unwrap()
        .predict_cohort = Some(
        PredictCohort::from_relations(
            PredictCohortRole::Inference,
            relations(&["new_A"]),
            vec!["y".into()],
            "b".repeat(64),
            None,
        )
        .unwrap(),
    );
    for (envelopes, changed, expected) in [
        (envelopes, Some("markers"), "bound schema fingerprint"),
        (misaligned, None, "different ordered sample scope"),
    ] {
        let provider = provider(&sources, &arena, &plan, envelopes, changed).unwrap();
        let error = SequentialScheduler
            .execute_phase_with_data_provider(
                &plan,
                &controllers,
                &provider,
                &mut fresh_context(),
                Phase::Predict,
            )
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert!(observed.lock().unwrap().is_empty());
        assert!(arena.lock().unwrap().is_empty());
    }
}

#[test]
fn opaque_named_fit_refuses_missing_target_authority_and_cross_fold_origins() {
    let sources = sources();
    let arena = Arena::default();
    let (controllers, observed) = controllers(&sources, &arena);
    for expected in [
        "complete target-bound data identity",
        "leaks origin sample",
        "leaks group",
    ] {
        let mut training = relations(&["A", "B", "missing"]);
        match expected {
            "leaks origin sample" => training.records[1].origin_sample_id = Some(sample("A")),
            "leaks group" => {
                for relation in &mut training.records {
                    relation.group_id = Some(GroupId::new("scene:joint").unwrap());
                }
            }
            _ => {}
        }
        let plan = build_plan(&sources, &training, false).unwrap();
        let scoped = provider(
            &sources,
            &arena,
            &plan,
            envelopes(&plan, &training, &inference_cohort()),
            None,
        )
        .unwrap();
        let error = SequentialScheduler
            .execute_campaign_phase_with_data_provider(
                &plan,
                &controllers,
                &scoped,
                &mut fresh_context(),
                Phase::FitCv,
            )
            .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        assert!(observed.lock().unwrap().is_empty());
        assert!(arena.lock().unwrap().is_empty());
    }
}

#[test]
fn opaque_named_bundle_replay_checks_schema_before_target_free_callback() {
    let sources = sources();
    let training = relations(&["B", "A", "missing"]);
    let plan = build_plan(&sources, &training, false).unwrap();
    let envelopes = envelopes(&plan, &training, &inference_cohort());
    let keys = envelopes.keys().cloned().collect::<Vec<_>>();
    let model = &plan.node_plans[&NodeId::new(MODEL).unwrap()];
    let model_artifact: ArtifactRef = serde_json::from_value(json!({
        "id":"artifact:opaque", "kind":"fixture_predictor", "controller_id":CONTROLLER
    }))
    .unwrap();
    let bundle = build_execution_bundle(
        BundleId::new("bundle:opaque").unwrap(),
        &plan,
        Some(plan.variants[0].variant_id.clone()),
        BTreeMap::new(),
        vec![RefitArtifactRecord {
            node_id: model.node_id.clone(),
            controller_id: model.controller_id.clone(),
            artifact: model_artifact,
            params_fingerprint: model.params_fingerprint.clone(),
            training_loss_fingerprint: model.training_loss_fingerprint(Phase::Refit).unwrap(),
            data_requirement_keys: keys.clone(),
            prediction_requirement_keys: Vec::new(),
            fold_id: None,
        }],
    )
    .unwrap();
    let bundle = ExecutionBundle::from_json(&serde_json::to_string(&bundle).unwrap()).unwrap();
    let replay = ReplayPhaseRequest {
        bundle_id: bundle.bundle_id.clone(),
        phase: Phase::Predict,
        data_envelope_keys: keys,
    };
    let mut store = InMemoryArtifactStore::new();
    store
        .register(
            &bundle.refit_artifacts[0],
            HandleRef {
                handle: 1,
                kind: HandleKind::Model,
                owner_controller: model.controller_id.clone(),
            },
        )
        .unwrap();
    let arena = Arena::default();
    let provider = provider(&sources, &arena, &plan, envelopes.clone(), None).unwrap();
    let (controllers, observed) = controllers(&sources, &arena);
    let execute = |data_envelopes| {
        SequentialScheduler.execute_bundle_replay(
            BundleReplayExecution {
                plan: &plan,
                bundle: &bundle,
                replay_request: &replay,
                prediction_cache_store: None,
                controllers: &controllers,
                data_provider: &provider,
                artifact_store: &store,
                data_envelopes,
            },
            &mut fresh_context(),
        )
    };
    let mut changed = envelopes.clone();
    changed
        .get_mut("model:opaque.markers")
        .unwrap()
        .schema_fingerprint = "a".repeat(64);
    assert!(execute(&changed)
        .unwrap_err()
        .to_string()
        .contains("does not match bundle data requirement"));
    assert!(observed.lock().unwrap().is_empty());
    let results = execute(&envelopes).unwrap();
    assert_eq!(results[0].predictions[0].values, [vec![3.0], vec![7.0]]);
    assert_eq!(*observed.lock().unwrap(), [Phase::Predict]);
    assert!(arena.lock().unwrap().is_empty());
}

#[test]
fn opaque_named_fold_views_keep_a_held_out_category_out_of_the_fitted_vocabulary() {
    let sources = sources();
    let training = relations(&["B", "A", "missing"]);
    let plan = build_plan(&sources, &training, false).unwrap();
    let mut envelopes = envelopes(&plan, &training, &inference_cohort());
    for envelope in envelopes.values_mut() {
        envelope.data_content_fingerprint = Some("d".repeat(64));
        envelope.target_content_fingerprint = Some("a".repeat(64));
    }
    let arena = Arena::default();
    let provider = provider(&sources, &arena, &plan, envelopes, None).unwrap();
    let (registry, observed) = controllers(&sources, &arena);
    let mut context = fresh_context();
    let results = SequentialScheduler
        .execute_campaign_phase_with_data_provider(
            &plan,
            &registry,
            &provider,
            &mut context,
            Phase::FitCv,
        )
        .unwrap();
    assert_eq!(*observed.lock().unwrap(), [Phase::FitCv, Phase::FitCv]);
    let predictions: BTreeMap<_, _> = results
        .iter()
        .map(|result| {
            let block = &result.predictions[0];
            (block.sample_ids[0].clone(), block.values[0][0])
        })
        .collect();
    assert_eq!(
        predictions,
        BTreeMap::from([(sample("A"), 0.0), (sample("B"), 0.0)])
    );
    context
        .collect_cross_fold_validation_scores(FoldPartitionMode::Partition)
        .unwrap();
    let pooled = context
        .score_collector
        .iter()
        .find(|report| {
            report
                .fold_id
                .as_ref()
                .is_some_and(|fold| fold.as_str() == "avg")
        })
        .expect("pooled OOF scores");
    assert_eq!(pooled.row_count, 2);
    assert!((pooled.metrics["rmse"] - 2.5_f64.sqrt()).abs() < 1e-12);
    assert!(arena.lock().unwrap().is_empty());
}
