use super::*;
use crate::fold::KFoldSpec;
use crate::Relations;
use crate::SampleRelationSet;

fn sample_ids() -> Vec<SampleId> {
    (1..=12)
        .map(|index| SampleId::new(format!("s{index}")).unwrap())
        .collect()
}

fn signed(classes: bool) -> PredictionAvailability {
    let samples = sample_ids();
    PredictionAvailability {
        schema_version: 1,
        sample_ids: samples.clone(),
        source_presence: BTreeMap::from([
            ("nir".into(), vec![true; samples.len()]),
            ("image".into(), vec![true; samples.len()]),
        ]),
        target_names: if classes {
            vec!["class".into()]
        } else {
            vec!["y".into(), "z".into()]
        },
        target_validity_masks: vec![vec![true; if classes { 1 } else { 2 }]; samples.len()],
        class_labels: classes.then_some(vec![0.0, 1.0]),
        sample_labels: classes.then(|| {
            (0..samples.len())
                .map(|index| Some((index % 2) as f64))
                .collect()
        }),
    }
}

fn base_plan() -> ExecutionPlan {
    let outer = KFoldSpec {
        n_splits: 3,
        shuffle: false,
        seed: Some(7),
    }
    .split("availability.outer", &sample_ids())
    .unwrap();
    nested_stacking_test_plan(outer, true)
}

fn graph_with_availability(base: &ExecutionPlan, signed: &PredictionAvailability) -> GraphSpec {
    let mut graph = base.graph_plan.graph.clone();
    graph.metadata.insert(
        "prediction_availability".into(),
        serde_json::to_value(signed).unwrap(),
    );
    for node in &mut graph.nodes {
        match node.id.as_str() {
            "model:base.a" => {
                node.metadata
                    .insert("prediction_availability_source".into(), json!("nir"));
            }
            "model:base.b" => {
                node.metadata
                    .insert("prediction_availability_source".into(), json!("image"));
            }
            "model:meta" => {
                node.metadata
                    .insert("prediction_availability_meta".into(), json!(true));
            }
            _ => panic!("unexpected fixture node"),
        }
    }
    graph
}

fn build_signed(base: &ExecutionPlan, signed: &PredictionAvailability) -> Result<ExecutionPlan> {
    build_execution_plan(
        "plan:availability",
        graph_with_availability(base, signed),
        base.campaign.clone(),
        &manifests(),
    )
}

fn sparse_input(
    port: &str,
    samples: &[SampleId],
    values: Vec<Vec<f64>>,
    names: Vec<String>,
) -> PredictionInputSpec {
    PredictionInputSpec {
        producer_node: NodeId::new("model:base.a").unwrap(),
        source_port: port.into(),
        target_port: "a".into(),
        partition: PredictionPartition::Validation,
        prediction_level: PredictionLevel::Sample,
        fold_id: None,
        fold_ids: Vec::new(),
        unit_ids: samples
            .iter()
            .cloned()
            .map(PredictionUnitId::Sample)
            .collect(),
        sample_ids: samples.to_vec(),
        values: values.into(),
        feature_validity_masks: None,
        source_presence: None,
        prediction_width: names.len(),
        target_names: names,
    }
}

#[test]
fn full_class_distributions_expand_by_id_without_padding_prediction_blocks() {
    let signed = signed(true);
    let requested = vec![
        signed.sample_ids[2].clone(),
        signed.sample_ids[0].clone(),
        signed.sample_ids[1].clone(),
    ];
    let genuine = sparse_input(
        "proba",
        &[requested[2].clone(), requested[0].clone()],
        vec![vec![0.2, 0.8], vec![0.7, 0.3]],
        vec!["0.0".into(), "1.0".into()],
    );
    let original = genuine.clone();
    let input = expand_available_prediction_input(
        &signed,
        "nir",
        genuine,
        &requested,
        &[true, false, true],
    )
    .unwrap();
    assert_eq!(
        input.prediction_width, 2,
        "binary probabilities keep both classes"
    );
    assert_eq!(
        input.values,
        vec![vec![0.7, 0.3], vec![0.0, 0.0], vec![0.2, 0.8]]
    );
    assert_eq!(
        input.feature_validity_masks,
        Some(vec![vec![true, true], vec![false, false], vec![true, true]])
    );
    let matrix = join_prediction_feature_specs(
        &NodeId::new("join:features").unwrap(),
        &[&input],
        &requested,
    )
    .unwrap();
    assert_eq!(
        matrix.values,
        vec![
            vec![0.7, 0.3, 1.0],
            vec![0.0, 0.0, 0.0],
            vec![0.2, 0.8, 1.0]
        ]
    );
    assert_eq!(original.values, vec![vec![0.2, 0.8], vec![0.7, 0.3]]);
    assert!(
        expand_available_prediction_input(
            &signed,
            "nir",
            original.clone(),
            &requested,
            &[true, true, true]
        )
        .is_err(),
        "missing present prediction refuses"
    );
    let mut zero_distribution = original.clone();
    zero_distribution.values[0].copy_from_slice(&[0.0, 0.0]);
    assert!(
        expand_available_prediction_input(
            &signed,
            "nir",
            zero_distribution,
            &requested,
            &[true, false, true]
        )
        .is_err(),
        "a zero probability distribution never becomes authentic evidence"
    );
    let mut reordered = original;
    reordered.target_names.reverse();
    assert!(
        expand_available_prediction_input(
            &signed,
            "nir",
            reordered,
            &requested,
            &[true, false, true]
        )
        .is_err(),
        "class columns cannot be permuted"
    );
}

#[test]
fn single_precision_distributions_of_a_partial_source_are_accepted() {
    let signed = signed(true);
    let requested = &signed.sample_ids[..1];
    let expand = |row: Vec<f64>| {
        expand_available_prediction_input(
            &signed,
            "nir",
            sparse_input(
                "proba",
                requested,
                vec![row],
                vec!["0.0".into(), "1.0".into()],
            ),
            requested,
            &[true],
        )
    };
    let single = vec![f64::from(0.3_f32), f64::from(0.700_002_f32)];
    assert!((single.iter().sum::<f64>() - 1.0).abs() > 1e-6);
    assert_eq!(expand(single.clone()).unwrap().values, vec![single]);
    assert!(expand(vec![0.3, 0.701]).is_err());
}

#[test]
fn entirely_absent_source_has_features_only_and_requires_paired_masks() {
    let signed = signed(true);
    let requested = &signed.sample_ids[..2];
    let input = expand_available_prediction_input(
        &signed,
        "nir",
        sparse_input("proba", &[], Vec::new(), Vec::new()),
        requested,
        &[false, false],
    )
    .unwrap();
    assert_eq!(input.values, vec![vec![0.0, 0.0]; 2]);
    assert_eq!(input.target_names, vec!["0.0", "1.0"]);
    let mut missing_presence = input.clone();
    missing_presence.source_presence = None;
    assert!(missing_presence.validate_feature_availability().is_err());
    let mut invalid_placeholder = input.clone();
    invalid_placeholder.values[0][0] = 1.0;
    assert!(invalid_placeholder.validate_feature_availability().is_err());
    let mut missing_masks = input.clone();
    missing_masks.feature_validity_masks = None;
    assert!(missing_masks.validate_feature_availability().is_err());
    let mut changed_presence = input.clone();
    changed_presence.source_presence.as_mut().unwrap()[0] = true;
    assert!(changed_presence.validate_feature_availability().is_err());
    let mut no_number = changed_presence.clone();
    no_number.feature_validity_masks.as_mut().unwrap()[0] = vec![true, true];
    no_number.values[0].copy_from_slice(&[0.4, 0.6]);
    no_number.validate_feature_availability().unwrap();
    no_number.values[0][1] = f64::NAN;
    assert!(no_number.validate_feature_availability().is_err());
    let mut target_mask_instead_of_presence = input;
    target_mask_instead_of_presence
        .feature_validity_masks
        .as_mut()
        .unwrap()[0][1] = true;
    assert!(target_mask_instead_of_presence
        .validate_feature_availability()
        .is_err());
    let legacy = sparse_input("pred", requested, vec![vec![2.0]; 2], vec!["y".into()]);
    let wire = serde_json::to_value(&legacy).unwrap();
    assert!(wire.get("feature_validity_masks").is_none());
    assert!(wire.get("source_presence").is_none());
    assert_eq!(
        serde_json::from_value::<PredictionInputSpec>(wire.clone()).unwrap(),
        legacy
    );
    assert_eq!(
        serde_json::to_value(serde_json::from_value::<PredictionInputSpec>(wire.clone()).unwrap())
            .unwrap(),
        wire,
        "legacy wire roundtrip remains exact"
    );
}

#[test]
fn regression_predictions_do_not_use_heldout_label_validity_as_feature_presence() {
    let mut signed = signed(false);
    signed.target_validity_masks[0][1] = false;
    let requested = &signed.sample_ids[..2];
    let input = expand_available_prediction_input(
        &signed,
        "nir",
        sparse_input(
            "pred",
            requested,
            vec![vec![5.0, 11.0], vec![7.0, 13.0]],
            signed.target_names.clone(),
        ),
        requested,
        &[true, true],
    )
    .unwrap();
    assert_eq!(input.values[0], vec![5.0, 11.0]);
    assert_eq!(
        input.feature_validity_masks,
        Some(vec![vec![true, true]; 2])
    );
}

/// A controller that reports other observed targets than the data that were accepted would be
/// scored on them.
#[test]
fn a_controller_cannot_change_the_observed_targets_nor_their_names() {
    let mut signed = signed(false);
    signed.target_validity_masks[1][1] = false;
    let plan = build_signed(&base_plan(), &signed).unwrap();
    let report = |names: [&str; 2], masks: Option<[[bool; 2]; 2]>| {
        let result = json!({
            "node_id": "model:base.a",
            "regression_targets": [{
                "level": "sample", "values": [[1.0, 2.0], [3.0, 0.0]], "target_names": names,
                "unit_ids": [{"level": "sample", "id": "s1"}, {"level": "sample", "id": "s2"}],
                "validity_masks": masks
            }],
            "lineage": {
                "record_id": "lineage:targets", "run_id": "run:targets", "node_id": "model:base.a",
                "phase": "FIT_CV", "controller_id": "controller:model", "controller_version": "1",
                "params_fingerprint": "f"
            }
        });
        validate_available_target_masks(&plan, &serde_json::from_value(result).unwrap())
    };
    let observed = [[true, true], [true, false]];
    report(["y", "z"], Some(observed)).unwrap();
    for (names, masks, words) in [
        (["y", "z"], None, "differs from its original"),
        (
            ["y", "z"],
            Some([[true, false]; 2]),
            "differs from its original",
        ),
        (["y", "other"], Some(observed), "target names disagree"),
    ] {
        let error = report(names, masks).unwrap_err().to_string();
        assert!(error.contains(words), "{error}");
    }
}

#[test]
fn sparse_oof_keeps_exact_native_fold_sample_identity_and_refuses_foreign_or_duplicate_evidence() {
    let base = base_plan();
    let mut signed = signed(false);
    signed.source_presence.get_mut("nir").unwrap()[0] = false;
    let plan = build_signed(&base, &signed).unwrap();
    let nested = nested_stacking_campaign_plan(&plan).unwrap().unwrap();
    let folds = nested.refit_fold_set.unwrap();
    let edge = &plan.graph_plan.graph.edges[0];
    let mut blocks = Vec::new();
    for fold in &folds.folds {
        let presence = signed.presence("nir", &fold.validation_sample_ids).unwrap();
        let ids = fold
            .validation_sample_ids
            .iter()
            .zip(presence)
            .filter_map(|(sample, present)| present.then_some(sample.clone()))
            .collect::<Vec<_>>();
        if !ids.is_empty() {
            blocks.push(PredictionBlock {
                prediction_id: None,
                producer_node: edge.source.node_id.clone(),
                producer_port: Some(edge.source.port_name.clone()),
                partition: PredictionPartition::Validation,
                fold_id: Some(fold.fold_id.clone()),
                values: vec![vec![9.0, 17.0]; ids.len()].into(),
                sample_ids: ids,
                target_names: signed.target_names.clone(),
            });
        }
    }
    let scope = PhaseScope {
        phase: Phase::Refit,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: Some(1),
    };
    let refs = blocks.iter().collect::<Vec<_>>();
    let input = available_oof_input(&plan, edge, &scope, &refs, &folds, &folds.sample_ids)
        .unwrap()
        .unwrap();
    assert_eq!(input.sample_ids, folds.sample_ids);
    assert_eq!(input.values[0], vec![0.0, 0.0]);
    assert_eq!(input.values[1], vec![9.0, 17.0]);
    assert!(blocks
        .iter()
        .all(|block| !block.sample_ids.contains(&signed.sample_ids[0])));
    let mut duplicate = refs.clone();
    duplicate.push(&blocks[0]);
    assert!(validate_available_oof_blocks(&signed, "nir", &folds, &duplicate).is_err());
    let mut foreign = blocks[0].clone();
    foreign.fold_id = Some(FoldId::new("foreign").unwrap());
    assert!(validate_available_oof_blocks(&signed, "nir", &folds, &[&foreign]).is_err());
    let mut leak = blocks[0].clone();
    leak.partition = PredictionPartition::Train;
    assert!(validate_available_oof_blocks(&signed, "nir", &folds, &[&leak]).is_err());
    assert!(
        validate_available_oof_blocks(&signed, "nir", &folds, &refs[1..]).is_err(),
        "missing real validation rows refuse"
    );
}

#[test]
fn native_nested_scopes_preflight_targets_and_classes_before_any_controller() {
    let base = base_plan();
    let nested = nested_stacking_campaign_plan(&base).unwrap().unwrap();
    let first_inner = &nested.outer_scopes[0].inner.inner_fold_set.folds[0];
    let mut masked = signed(false);
    for sample in &first_inner.train_sample_ids {
        let index = masked
            .sample_ids
            .iter()
            .position(|candidate| candidate == sample)
            .unwrap();
        masked.target_validity_masks[index][1] = false;
    }
    // The full Train and every outer scope still contain observations;
    // rejection is caused by an actual scheduler-owned inner train scope.
    let meta = NodeId::new("model:meta").unwrap();
    masked
        .validate_fit(&meta, None, &masked.sample_ids)
        .unwrap();
    for fold in &base.fold_set.as_ref().unwrap().folds {
        masked
            .validate_fit(&meta, None, &fold.train_sample_ids)
            .unwrap();
    }
    let error = build_signed(&base, &masked).unwrap_err().to_string();
    assert!(error.contains("empty native fit scope"), "{error}");
    struct CallbackSentinel {
        id: ControllerId,
        calls: Arc<AtomicUsize>,
    }
    impl RuntimeController for CallbackSentinel {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }
        fn invoke(&self, _task: &NodeTask) -> Result<NodeResult> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(DagMlError::RuntimeValidation(
                "numerical callback reached unexpectedly".into(),
            ))
        }
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let mut controllers = RuntimeControllerRegistry::new();
    controllers
        .register(Box::new(CallbackSentinel {
            id: ControllerId::new("controller:model").unwrap(),
            calls: calls.clone(),
        }))
        .unwrap();
    // A fully re-signed external plan must still be refused by the native
    // public scheduler before any controller; stale fingerprint refusal is
    // not the scientific admission proof.
    let mut inadmissible = base.clone();
    inadmissible.graph_plan.graph = graph_with_availability(&base, &masked);
    inadmissible.graph_fingerprint =
        stable_json_fingerprint(&inadmissible.graph_plan.graph).unwrap();
    let mut ctx = RunContext::new(RunId::new("run:availability.refused").unwrap(), Some(13));
    let error = SequentialScheduler
        .execute_campaign_phase(&inadmissible, &controllers, &mut ctx, Phase::FitCv)
        .unwrap_err()
        .to_string();
    assert!(error.contains("empty native fit scope"), "{error}");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(ctx.lineage.records().next().is_none());

    let valid_classification = signed(true);
    build_signed(&base, &valid_classification).unwrap();
    for refit_fold in &nested.refit_fold_set.unwrap().folds {
        let mut missing_class = valid_classification.clone();
        for sample in &refit_fold.train_sample_ids {
            let index = missing_class
                .sample_ids
                .iter()
                .position(|candidate| candidate == sample)
                .unwrap();
            if missing_class.sample_labels.as_ref().unwrap()[index] == Some(1.0) {
                missing_class.source_presence.get_mut("nir").unwrap()[index] = false;
            }
        }
        assert!(
            missing_class
                .validate_fit(
                    &NodeId::new("model:base.a").unwrap(),
                    Some("nir"),
                    &refit_fold.train_sample_ids
                )
                .is_err(),
            "native full-REFIT inner scopes require every class"
        );
        assert!(build_signed(&base, &missing_class).is_err());
    }
    let mut unknown_contract = serde_json::to_value(&valid_classification).unwrap();
    unknown_contract["unattested_policy"] = json!(true);
    assert!(serde_json::from_value::<PredictionAvailability>(unknown_contract).is_err());
}
#[test]
fn off_fold_absence_uses_the_separately_attested_test_or_predict_cohort() {
    struct CohortProvider {
        cohort: PredictCohort,
    }
    impl RuntimeDataProvider for CohortProvider {
        fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
            Err(DagMlError::RuntimeValidation(
                "unexpected data materialization".into(),
            ))
        }
        fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
            Err(DagMlError::RuntimeValidation("unexpected data view".into()))
        }
        fn predict_cohort(
            &self,
            _binding: &crate::data::DataBinding,
            phase: Phase,
        ) -> Result<Option<PredictCohort>> {
            assert_eq!(phase, Phase::Predict);
            Ok(Some(self.cohort.clone()))
        }
        fn cv_test_cohort(
            &self,
            _binding: &crate::data::DataBinding,
        ) -> Result<Option<PredictCohort>> {
            Ok(Some(self.cohort.clone()))
        }
    }
    let signed = signed(false);
    let mut plan = build_signed(&base_plan(), &signed).unwrap();
    let source = plan.graph_plan.graph.edges[0].source.node_id.clone();
    plan.node_plans
        .get_mut(&source)
        .unwrap()
        .data_bindings
        .push(data_binding(&source));
    let edge = &plan.graph_plan.graph.edges[0];
    let ctx = RunContext::new(RunId::new("run:availability.cohort").unwrap(), Some(19));
    for phase in [Phase::FitCv, Phase::Refit, Phase::Predict] {
        let make_cohort = |present: bool, source_name: &str| {
            let relations = Relations::from(SampleRelationSet {
                records: ["p2", "p1"]
                    .iter()
                    .map(|id| {
                        let mut relation = SampleRelation::new(
                            ObservationId::new(format!("obs:{id}")).unwrap(),
                            SampleId::new(*id).unwrap(),
                        );
                        relation.metadata.insert(
                            "prediction_source_presence".into(),
                            json!({(source_name):present,"image":true}),
                        );
                        relation
                    })
                    .collect(),
            });
            PredictCohort::from_relations(
                if phase == Phase::Predict {
                    PredictCohortRole::Inference
                } else {
                    PredictCohortRole::ExternalTest
                },
                relations,
                signed.target_names.clone(),
                "a".repeat(64),
                (phase != Phase::Predict).then(|| "b".repeat(64)),
            )
            .unwrap()
        };
        let provider = CohortProvider {
            cohort: make_cohort(false, "nir"),
        };
        let scope = PhaseScope {
            phase,
            variant_id: None,
            variant: None,
            fold_id: (phase == Phase::FitCv)
                .then(|| plan.fold_set.as_ref().unwrap().folds[0].fold_id.clone()),
            seed_root: Some(19),
        };
        let resources = PhaseScopeResources {
            data_provider: Some(&provider),
            ..Default::default()
        };
        let input =
            collect_available_off_fold_prediction_input(&plan, edge, &ctx, &scope, &resources)
                .unwrap()
                .unwrap()
                .spec;
        assert_eq!(input.sample_ids, provider.cohort.physical_sample_ids);
        assert!(
            input
                .sample_ids
                .iter()
                .all(|id| !signed.sample_ids.contains(id)),
            "Train metadata cannot choose Test/PREDICT IDs"
        );
        assert_eq!(
            input.partition,
            if phase == Phase::Predict {
                PredictionPartition::Final
            } else {
                PredictionPartition::Test
            }
        );
        assert_eq!(input.fold_id, scope.fold_id);
        assert_eq!(input.values, vec![vec![0.0, 0.0]; 2]);
        assert_eq!(input.source_presence, Some(vec![false, false]));
        assert!(
            ctx.prediction_store.blocks().is_empty(),
            "no padded PredictionBlock created"
        );
        let missing_real_predictions = CohortProvider {
            cohort: make_cohort(true, "nir"),
        };
        let resources = PhaseScopeResources {
            data_provider: Some(&missing_real_predictions),
            ..Default::default()
        };
        assert!(
            collect_available_off_fold_prediction_input(&plan, edge, &ctx, &scope, &resources)
                .is_err()
        );
        let substituted_source = CohortProvider {
            cohort: make_cohort(false, "foreign"),
        };
        let resources = PhaseScopeResources {
            data_provider: Some(&substituted_source),
            ..Default::default()
        };
        assert!(
            collect_available_off_fold_prediction_input(&plan, edge, &ctx, &scope, &resources)
                .is_err(),
            "even a re-signed cohort cannot substitute source identity"
        );
    }
}

/// The rows to predict name their units themselves, beside a cohort or as the relations of the
/// envelope. A name of the training is another row there.
#[test]
fn new_rows_are_joined_by_their_own_units_and_a_row_without_one_is_refused() {
    struct NewRows {
        relations: Relations,
        beside: bool,
    }
    impl RuntimeDataProvider for NewRows {
        fn materialize(&self, _request: &DataMaterializationRequest) -> Result<HandleRef> {
            Err(DagMlError::RuntimeValidation("unexpected data".into()))
        }
        fn make_view(&self, _request: &DataViewRequest) -> Result<HandleRef> {
            Err(DagMlError::RuntimeValidation("unexpected view".into()))
        }
        fn coordinator_relations(
            &self,
            _binding: &crate::data::DataBinding,
        ) -> Result<Option<Relations>> {
            Ok(Some(self.relations.clone()))
        }
        fn predict_cohort(
            &self,
            _binding: &crate::data::DataBinding,
            _phase: Phase,
        ) -> Result<Option<PredictCohort>> {
            let cohort = PredictCohort::from_relations(
                PredictCohortRole::Inference,
                self.relations.clone(),
                vec!["y".into(), "z".into()],
                "a".repeat(64),
                None,
            );
            Ok(self.beside.then_some(cohort).transpose()?)
        }
        fn source_presence(
            &self,
            _binding: &crate::data::DataBinding,
            _phase: Phase,
            _source: &str,
        ) -> Result<Option<Vec<(SampleId, bool)>>> {
            let rows = self.relations.records.iter();
            let rows = rows.map(|row| (row.sample_id.clone(), row.sample_id.as_str() != "n3"));
            Ok(Some(rows.collect()))
        }
    }
    let signed = signed(false);
    let mut plan = build_signed(&base_plan(), &signed).unwrap();
    let ids = signed.sample_ids.clone();
    plan.graph_plan.graph.metadata.insert(
        "experimental_unit".into(),
        json!({
            "schema_version": 1, "sample_ids": ids,
            "independent_unit_ids": ids.iter().enumerate().map(|(row, _)| format!("unit{}", row / 2)).collect::<Vec<_>>(),
            "fit_influence_policy": "equal_sample_influence", "task_type": "regression",
            "target_names": ["y", "z"], "target_values": vec![vec![1.0, 1.0]; ids.len()]
        }),
    );
    let edge = plan.graph_plan.graph.edges[0].clone();
    let source = plan.node_plans.get_mut(&edge.source.node_id).unwrap();
    source
        .data_bindings
        .push(data_binding(&edge.source.node_id));
    assert!(!plan.joins_rows_of_units(&edge.source.node_id).unwrap());
    assert!(plan.joins_rows_of_units(&edge.target.node_id).unwrap());

    // `s1` and `s2` are one unit in the training, and two here.
    let rows = [
        ("s1", "x", [2.0, 20.0]),
        ("n2", "x", [4.0, 40.0]),
        ("s2", "y", [7.0, 70.0]),
        ("n3", "y", [0.0, 0.0]),
    ];
    let relations = |lost: Option<&str>| {
        Relations::from(SampleRelationSet {
            records: rows
                .iter()
                .map(|(id, unit, _)| {
                    let mut row = SampleRelation::new(
                        ObservationId::new(format!("obs:{id}")).unwrap(),
                        SampleId::new(*id).unwrap(),
                    );
                    if lost != Some(id) {
                        row.metadata
                            .insert("independent_unit_id".into(), json!(unit));
                    }
                    row
                })
                .collect(),
        })
    };
    let mut ctx = RunContext::new(RunId::new("run:units.predict").unwrap(), Some(19));
    let predicted = rows.iter().filter(|(id, ..)| *id != "n3");
    ctx.prediction_store
        .append(PredictionBlock {
            prediction_id: None,
            producer_node: edge.source.node_id.clone(),
            producer_port: Some(edge.source.port_name.clone()),
            partition: PredictionPartition::Final,
            fold_id: None,
            sample_ids: predicted
                .clone()
                .map(|(id, ..)| SampleId::new(*id).unwrap())
                .collect(),
            values: predicted.map(|(.., values)| values.to_vec()).collect(),
            target_names: signed.target_names.clone(),
        })
        .unwrap();
    let scope = PhaseScope {
        phase: Phase::Predict,
        variant_id: None,
        variant: None,
        fold_id: None,
        seed_root: Some(19),
    };
    let read = |provider: &NewRows| {
        let resources = PhaseScopeResources {
            data_provider: Some(provider),
            ..Default::default()
        };
        collect_available_off_fold_prediction_input(&plan, &edge, &ctx, &scope, &resources)
    };
    for beside in [true, false] {
        let relations_of = |lost| NewRows {
            relations: relations(lost),
            beside,
        };
        let input = read(&relations_of(None)).unwrap().unwrap().spec;
        let values = input.sample_ids.iter().zip(&input.values);
        let values = values.map(|(id, row)| (id.as_str(), row.to_vec()));
        assert_eq!(
            values.collect::<BTreeMap<_, _>>(),
            BTreeMap::from([
                ("s1", vec![3.0, 30.0]),
                ("n2", vec![3.0, 30.0]),
                ("s2", vec![7.0, 70.0]),
                ("n3", vec![7.0, 70.0]),
            ])
        );
        assert_eq!(input.source_presence, Some(vec![true; 4]));
        let refused = read(&relations_of(Some("s1"))).err().unwrap().to_string();
        assert!(
            refused.contains("1 of 4 rows name no unit, as `s1`"),
            "{refused}"
        );
    }
}
