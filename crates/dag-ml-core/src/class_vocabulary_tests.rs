use super::*;
use crate::controller_adapter::HostControllerSpec;
use serde_json::json;

fn class_names(classes: usize) -> Value {
    if classes == 2 {
        json!([-19, 43])
    } else {
        json!((0..classes).collect::<Vec<_>>())
    }
}

fn operator(classes: usize) -> Value {
    json!({"type":"ExampleClassifier","classification":{
        "schema_version":1,"class_labels":(0..classes).collect::<Vec<_>>(),
        "label_names":class_names(classes)
    }})
}

fn fixed_plan(branches: usize) -> ExecutionPlan {
    fixed_plan_with_classes(branches, 2)
}

fn fixed_plan_with_classes(branches: usize, classes: usize) -> ExecutionPlan {
    let names = ["nir", "image", "series", "metadata"];
    let samples = (0..classes * 6)
        .map(|n| format!("s{n}"))
        .collect::<Vec<_>>();
    let sample_labels = samples
        .iter()
        .enumerate()
        .map(|(n, sample)| (sample.clone(), n % classes))
        .collect::<BTreeMap<_, _>>();
    let sample_groups = samples
        .iter()
        .enumerate()
        .map(|(n, sample)| (sample.clone(), format!("g{}", n / classes)))
        .collect::<BTreeMap<_, _>>();
    let folds = (0..3).map(|fold| json!({"fold_id":format!("outer{fold}"),"train_sample_ids":samples.iter().enumerate().filter(|(n,_)| n / (classes * 2) != fold).map(|(_,s)|s).collect::<Vec<_>>(),"validation_sample_ids":samples.iter().enumerate().filter(|(n,_)| n / (classes * 2) == fold).map(|(_,s)|s).collect::<Vec<_>>() })).collect::<Vec<_>>();
    let steps = if branches == 0 {
        vec![
            json!({"kind":"model","prediction_output_ports":["y_hat","probabilities"],"id":"early","operator":operator(classes),"metadata":{"controller_id":"controller:example.classifier"}}),
        ]
    } else {
        let ids = names[..branches]
            .iter()
            .map(|name| format!("raw:{name}"))
            .collect::<Vec<_>>();
        vec![
            json!({"kind":"branch","branches":names[..branches].iter().zip(&ids).map(|(name,id)|json!({"id":format!("branch:{name}"),"steps":[{"kind":"model","prediction_output_ports":["y_hat","probabilities"],"id":id,"operator":operator(classes),"metadata":{"controller_id":"controller:example.classifier"}}]})).collect::<Vec<_>>() }),
            json!({"kind":"merge_model","prediction_output_ports":["y_hat","probabilities"],"id":"meta","sources":ids,"source_ports":ids.iter().map(|id|(id,"probabilities")).collect::<BTreeMap<_,_>>(),"include_original_data":false,
                "operator":operator(classes),
                "metadata":{"controller_id":"controller:example.meta","stacking_oof_execution":"nested_oof_v1","stacking_refit_oof":"partitioned_inner_v1"},"inner_cv":{"kind":"group_kfold","n_splits":2}}),
        ]
    };
    let dsl: crate::dsl::PipelineDslSpec = serde_json::from_value(json!({"id":"dsl:classification","root_seed":17,"metadata":{"classification_targets":{"schema_version":1,"class_labels":(0..classes).collect::<Vec<_>>(),"label_names":class_names(classes),"sample_labels":sample_labels}},"split_invocation":{"id":"split:class","fold_set":{"id":"folds:class","sample_ids":samples,"sample_groups":sample_groups,"folds":folds}},"steps":steps})).unwrap();
    let outputs = serde_json::from_value(json!([{"name":"y_hat","kind":"prediction","representation":null,"cardinality":"one","description":""},{"name":"probabilities","kind":"prediction","representation":null,"cardinality":"one","description":""},{"name":"model","kind":"artifact","representation":null,"cardinality":"one","description":""}])).unwrap();
    let mut raw = HostControllerSpec::new(
        "controller:example.classifier",
        "1.0.0",
        crate::NodeKind::Model,
    );
    raw.output_ports = Some(outputs);
    raw.input_ports = Some(serde_json::from_value(json!([{"name":"x","kind":"data","representation":"feature_block_set","cardinality":"one","description":""}])).unwrap());
    raw.data_requirements = Some(
        json!({"schema_version":1,"default_fusion":{"mode":"dict_by_source","alignment":"sample_id","adapter_id":null,"params":{}},"metadata":{},"ports":[{"name":"x","accepted_representations":["feature_block_set"],"accepted_types":["multi_block"],"rank":null,"multi_source":true,"optional":false,"metadata":{}}]}),
    );
    let mut meta =
        HostControllerSpec::new("controller:example.meta", "1.0.0", crate::NodeKind::Model);
    meta.output_ports = raw.output_ports.clone();
    meta.added_capabilities
        .insert(crate::ControllerCapability::ConsumesOofPredictions);
    let mut registry = crate::ControllerRegistry::new();
    registry.register(raw.derive().unwrap()).unwrap();
    registry.register(meta.derive().unwrap()).unwrap();
    let mut compiled =
        crate::dsl::compile_pipeline_dsl_with_generation_and_controller_registry(&dsl, &registry)
            .unwrap();
    for node in compiled.graph.nodes.iter().filter(|node| {
        node.operator
            .as_ref()
            .is_some_and(|op| op["type"] == "ExampleClassifier" && node.id.as_str() != "meta")
    }) {
        compiled.campaign_template.data_bindings.insert(node.id.clone(), vec![serde_json::from_value(json!({"node_id":node.id,"input_name":"x","request_id":"request:raw","schema_fingerprint":"a".repeat(64),"plan_fingerprint":"b".repeat(64),"output_representation":"feature_block_set","source_ids":names})).unwrap()]);
    }
    crate::build_execution_plan(
        "plan:classifier",
        compiled.graph,
        compiled.campaign_template,
        &registry,
    )
    .unwrap()
}

fn reseal_graph(plan: &mut ExecutionPlan) {
    plan.graph_fingerprint =
        crate::campaign::stable_json_fingerprint(&plan.graph_plan.graph).unwrap();
}

#[test]
fn signed_targets_cannot_hide_missing_inner_classes_or_test_vocabulary() {
    let plan = fixed_plan(2);
    let nested = crate::runtime::nested_stacking_campaign_plans(&plan).unwrap();
    let scope = &nested[0].refit_fold_set.as_ref().unwrap().folds[0].train_sample_ids;
    let mut deficient = plan.clone();
    for sample in scope {
        deficient
            .graph_plan
            .graph
            .metadata
            .get_mut("classification_targets")
            .unwrap()["sample_labels"][sample.as_str()] = json!(0);
    }
    reseal_graph(&mut deficient);
    assert!(deficient.validate().is_err());
    for mutation in ["foreign", "permuted", "mixed", "unsupported"] {
        let mut changed = plan.clone();
        let evidence = changed
            .graph_plan
            .graph
            .metadata
            .get_mut("classification_targets")
            .unwrap();
        match mutation {
            "foreign" => evidence["sample_labels"]["heldout:foreign"] = json!(1),
            "permuted" => evidence["class_labels"] = json!([1, 0]),
            "mixed" => evidence["label_names"] = json!([-19, "43"]),
            _ => evidence["schema_version"] = json!(2),
        }
        reseal_graph(&mut changed);
        assert!(changed.validate().is_err(), "{mutation}");
    }
}

#[test]
fn classifier_oof_join_rejects_permuted_columns_and_invalid_distributions() {
    let plan = fixed_plan(2);
    let producer = NodeId::new("raw:nir").unwrap();
    let block = crate::PredictionBlock {
        prediction_id: None,
        producer_node: producer.clone(),
        producer_port: Some("probabilities".into()),
        partition: crate::PredictionPartition::Validation,
        fold_id: Some(crate::FoldId::new("outer0").unwrap()),
        sample_ids: vec![crate::SampleId::new("s0").unwrap()],
        values: vec![vec![0.8, 0.2]].into(),
        target_names: vec!["class:0".into(), "class:1".into()],
    };
    validate_classification_block(&plan, &block).unwrap();
    let mut permutation = block.clone();
    permutation.target_names.reverse();
    assert!(validate_classification_block(&plan, &permutation).is_err());
    let mut invalid = block;
    invalid.values[0].copy_from_slice(&[0.8, 0.3]);
    assert!(validate_classification_block(&plan, &invalid).is_err());
}
#[test]
fn vocabulary_trigger_is_the_classification_member() {
    assert!(
        operator_classification(&json!({"type":"ExampleClassifier"}))
            .unwrap()
            .is_none()
    );
    assert!(operator_classification(&json!({"classification":null})).is_err());
    let mut declaration = operator(2);
    declaration.as_object_mut().unwrap().remove("type");
    assert!(operator_classification(&declaration).unwrap().is_some());
    let valid = ClassVocabulary {
        schema_version: 1,
        class_labels: vec![0, 1],
        label_names: vec![json!(""), json!("named")],
    };
    valid.validate().unwrap();
    // A classifier that saw one class predicts it.
    let one = ClassVocabulary {
        schema_version: 1,
        class_labels: vec![0],
        label_names: vec![json!(3)],
    };
    one.validate().unwrap();
    let mut malformed = valid;
    malformed.label_names[1] = json!(true);
    assert!(malformed.validate().is_err());
}

#[test]
fn every_training_scope_must_contain_every_class() {
    let plan = fixed_plan(2);
    let nested = crate::runtime::nested_stacking_campaign_plans(&plan).unwrap();
    let folds = plan.fold_set.as_ref().unwrap();
    for scope in [
        &folds.sample_ids,
        &folds.folds[0].train_sample_ids,
        &nested[0].outer_scopes[0].inner.inner_fold_set.folds[0].train_sample_ids,
        &nested[0].refit_fold_set.as_ref().unwrap().folds[0].train_sample_ids,
    ] {
        let mut deficient = plan.clone();
        let labels = &mut deficient
            .graph_plan
            .graph
            .metadata
            .get_mut("classification_targets")
            .unwrap()["sample_labels"];
        for sample in scope {
            labels[sample.as_str()] = json!(0);
        }
        let error = validate_class_vocabulary_plan(&deficient).unwrap_err();
        assert!(error
            .to_string()
            .contains("training scope is missing a declared class"));
    }
}

#[test]
fn targets_must_cover_exactly_the_train_universe() {
    for foreign in [false, true] {
        let mut plan = fixed_plan(0);
        let labels = plan
            .graph_plan
            .graph
            .metadata
            .get_mut("classification_targets")
            .unwrap()["sample_labels"]
            .as_object_mut()
            .unwrap();
        if foreign {
            labels.insert("heldout".into(), json!(0));
        } else {
            labels.remove("s0");
        }
        let error = validate_class_vocabulary_plan(&plan).unwrap_err();
        assert!(error.to_string().contains("exactly cover"));
    }
}

#[test]
fn artifact_only_refit_surface_requires_an_oof_consumer() {
    let plan = fixed_plan(2);
    for id in ["meta", "raw:nir"] {
        let node = &plan.node_plans[&NodeId::new(id).unwrap()];
        let task = serde_json::from_value(json!({
            "run_id":"run:example", "node_plan":node, "phase":"REFIT"
        }))
        .unwrap();
        let result = serde_json::from_value(json!({
            "node_id":id, "artifacts":[{"id":"model:example","kind":"model","controller_id":node.controller_id}],
            "lineage":{"record_id":"record:example","run_id":"run:example","node_id":id,"phase":"REFIT",
                "controller_id":node.controller_id,"controller_version":"1.0.0","params_fingerprint":"example"}
        })).unwrap();
        assert_eq!(
            validate_classification_result(&plan, &task, &result).is_ok(),
            id == "meta"
        );
    }
}

#[test]
fn signed_hard_labels_require_exact_probability_evidence_and_round_trip() {
    let plan = fixed_plan(0);
    let id = NodeId::new("early").unwrap();
    let node = &plan.node_plans[&id];
    for (phase, partition, fold_id) in [
        ("FIT_CV", "validation", Some("outer0")),
        ("REFIT", "final", None),
        ("PREDICT", "final", None),
    ] {
        let task = serde_json::from_value(json!({
            "run_id":"run:example", "node_plan":node, "phase":phase, "fold_id":fold_id
        }))
        .unwrap();
        let result: crate::NodeResult = serde_json::from_value(json!({
            "node_id":id,
            "predictions":[
                {"producer_node":id,"producer_port":"y_hat","partition":partition,"fold_id":fold_id,
                    "sample_ids":["s1","s0"],"target_names":["y"],"values":[[0.0],[1.0]]},
                {"producer_node":id,"producer_port":"probabilities","partition":partition,"fold_id":fold_id,
                    "sample_ids":["s1","s0"],"target_names":["class:0","class:1"],"values":[[0.2,0.8],[0.9,0.1]]}
            ],
            "classification_probabilities":[
                {"producer_node":id,"producer_port":"y_hat","partition":partition,"fold_id":fold_id,
                    "sample_ids":["s1","s0"],"class_labels":[0.0,1.0],"values":[[0.2,0.8],[0.9,0.1]],
                    "point_is_class_label":true}
            ],
            "lineage":{"record_id":"record:example","run_id":"run:example","node_id":id,"phase":phase,
                "controller_id":node.controller_id,"controller_version":"1.0.0","params_fingerprint":node.params_fingerprint}
        })).unwrap();
        validate_classification_result(&plan, &task, &result).unwrap();
        if phase == "PREDICT" {
            result.validate_for_task(&task).unwrap();
        }
        let wire = serde_json::to_value(&result).unwrap();
        assert_eq!(wire["predictions"][0]["values"], json!([[0.0], [1.0]]));
        let restored = serde_json::from_value(wire).unwrap();
        validate_classification_result(&plan, &task, &restored).unwrap();

        for mutation in [
            "missing",
            "legacy",
            "partition",
            "producer",
            "port",
            "fold",
            "samples",
            "classes",
            "values",
        ] {
            let mut changed = result.clone();
            let evidence = &mut changed.classification_probabilities[0];
            match mutation {
                "missing" => changed.classification_probabilities.clear(),
                "legacy" => evidence.point_is_class_label = false,
                "partition" => evidence.partition = PredictionPartition::Train,
                "producer" => evidence.producer_node = NodeId::new("other").unwrap(),
                "port" => evidence.producer_port = Some("probabilities".into()),
                "fold" => evidence.fold_id = Some(crate::FoldId::new("other").unwrap()),
                "samples" => evidence.sample_ids.reverse(),
                "classes" => evidence.class_labels.reverse(),
                "values" => evidence.values[0].copy_from_slice(&[0.4, 0.6]),
                _ => unreachable!(),
            }
            assert!(
                validate_classification_result(&plan, &task, &changed).is_err(),
                "{partition}: {mutation}"
            );
        }

        let mut legacy = result;
        legacy.predictions[0].values = vec![vec![1.0], vec![0.0]].into();
        legacy.classification_probabilities[0].point_is_class_label = false;
        let mut mismatched = legacy.clone();
        mismatched.classification_probabilities[0].values = mismatched.classification_probabilities
            [0]
        .values
        .at((0..mismatched.classification_probabilities[0].values.len()).rev());
        assert!(validate_classification_result(&plan, &task, &mismatched).is_err());
        if phase == "FIT_CV" {
            let mut normalized = legacy.clone();
            crate::runtime::normalize_result_prediction_ports(&plan, &task, &mut normalized)
                .unwrap();
            assert!(normalized.classification_probabilities[0].point_is_class_label);
        }
        if partition == "final" {
            legacy.classification_probabilities.clear();
        }
        validate_classification_result(&plan, &task, &legacy).unwrap();
        if phase == "PREDICT" {
            legacy.validate_for_task(&task).unwrap();
        }
    }
}

struct NoClassifierCallbacks;
impl crate::HostHpoCandidateControllerFactory for NoClassifierCallbacks {
    fn create(&self, _: u32) -> Result<crate::RuntimeControllerRegistry> {
        panic!("classifier refusal must precede controller factories")
    }
}
impl crate::HostHpoCandidateProviderFactory for NoClassifierCallbacks {
    fn create(&self, _: u32) -> Result<Box<dyn crate::RuntimeDataProvider + Send>> {
        panic!("classifier refusal must precede provider factories")
    }
}
impl crate::HostHpoProposalSource for NoClassifierCallbacks {
    fn ask(&mut self, _: u32) -> Result<Option<BTreeMap<String, Value>>> {
        panic!("classifier refusal must precede optimizer ask")
    }
    fn tell(&mut self, _: u32, _: f64) -> Result<()> {
        panic!("classifier refusal must precede optimizer tell")
    }
}
impl crate::HostHpoProgress for NoClassifierCallbacks {
    fn checkpoint(
        &mut self,
        _: &crate::HostHpoCheckpoint,
        _: crate::HostHpoSearchStatus,
    ) -> Result<bool> {
        panic!("classifier refusal must precede progress callbacks")
    }
}

#[test]
fn effective_only_classifier_parallelism_refuses_rmse_before_all_callbacks() {
    for branches in [0, 2] {
        let plan = fixed_plan(branches);
        let request: crate::HostHpoSearchRequest = serde_json::from_value(json!({"target_node":if branches == 0 {"early"} else {"meta"},"trial_budget":2,"metric":"rmse","direction":"minimize","optimizer_descriptor":{"sampler":"random","n_jobs":2,"pruner":null,"parallel_execution":{"schema_version":1,"profile":"sequential_cpu_v1","workers":2,"cpu_threads":1,"gpu_devices":[],"build":{"schema_version":1,"blas":false,"openmp":false,"cuda":false}}}})).unwrap();
        // The descriptor alone is admitted: the effective graph is essential.
        assert!(request.validate_parallel_execution(2).is_ok());
        let error = crate::SequentialScheduler
            .execute_resumable_parallel_host_hpo_search_with_candidate_factories(
                &plan,
                &NoClassifierCallbacks,
                &NoClassifierCallbacks,
                &request,
                &mut NoClassifierCallbacks,
                2,
                &crate::HostHpoResumeOptions {
                    data_fingerprint: "class:serial".into(),
                    checkpoint: None,
                },
                &mut NoClassifierCallbacks,
            )
            .unwrap_err();
        assert!(error.to_string().contains("classification requires serial"));
    }
}

#[test]
fn classifier_search_is_serial() {
    let plan = fixed_plan(0);
    let request: crate::HostHpoSearchRequest = serde_json::from_value(json!({
        "target_node":"early","trial_budget":2,"metric":"rmse","direction":"minimize",
        "optimizer_descriptor":{"sampler":"random"}
    }))
    .unwrap();
    request
        .validate_parallel_execution_for_plan(1, &plan)
        .unwrap();
    assert!(request
        .validate_parallel_execution_for_plan(2, &plan)
        .is_err());
}
