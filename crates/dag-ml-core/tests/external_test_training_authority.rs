//! Owner authority controls over generic replay, initial refit and scheduler admission.
use dag_ml_core::Relations;
use dag_ml_core::SampleRelationSet;
use dag_ml_core::*;
use std::collections::BTreeMap;

#[path = "support/multi_output_mock.rs"]
#[allow(dead_code)]
mod synthetic_host;

fn unrelated() -> Relations {
    Relations::from(SampleRelationSet {
        records: vec![SampleRelation::new(
            ObservationId::new("observation:authority:unrelated").unwrap(),
            SampleId::new("sample:authority:unrelated").unwrap(),
        )],
    })
}

fn wrong_set(envelope: &mut ExternalDataPlanEnvelope, matching_string: bool) {
    let relations = unrelated();
    if matching_string {
        envelope.relation_fingerprint = Some(relations.fingerprint().unwrap());
    }
    envelope.coordinator_relations = Some(relations);
    envelope.validate().unwrap();
}

#[test]
fn initial_refit_uses_its_package_training_relations() {
    let package = InitialFullRefitPackage::from_json(include_str!(
        "fixtures/initial_full_refit/package.json"
    ))
    .unwrap();
    let cohort = PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        unrelated(),
        vec!["target:y".to_string()],
        "c".repeat(64),
        Some("d".repeat(64)),
    )
    .unwrap();
    let envelope = package.predict_envelope(cohort).unwrap();
    let outputs: Vec<_> = package
        .outputs
        .iter()
        .map(|output| output.output_id.clone())
        .collect();
    preflight_initial_full_refit_prediction(&package, &envelope, &outputs).unwrap();
    struct Cohort(BTreeMap<String, ExternalDataPlanEnvelope>);
    impl FacetReplayCohort for Cohort {
        fn envelopes(&self) -> &BTreeMap<String, ExternalDataPlanEnvelope> {
            &self.0
        }
    }
    let export = build_initial_refit_artifact_facets(&package).unwrap();
    let facet_cohort = |envelope: &ExternalDataPlanEnvelope| {
        Cohort(
            package
                .effective_plan
                .node_plans
                .values()
                .flat_map(|node| &node.data_bindings)
                .map(|binding| {
                    (
                        data_binding_requirement_key(&binding.node_id, &binding.input_name),
                        envelope.clone(),
                    )
                })
                .collect(),
        )
    };
    for mutation in 0..4 {
        let mut bad = envelope.clone();
        match mutation {
            0 | 1 => {
                let relations = Relations::from(SampleRelationSet {
                    records: vec![SampleRelation::new(
                        ObservationId::new("observation:authority:other").unwrap(),
                        SampleId::new("sample:authority:other").unwrap(),
                    )],
                });
                if mutation == 0 {
                    bad.relation_fingerprint = Some(relations.fingerprint().unwrap());
                }
                bad.coordinator_relations = Some(relations);
            }
            2 => bad.relation_fingerprint = None,
            _ => bad.relation_fingerprint = Some("a".repeat(64)),
        }
        let result = admit_facet_predict(
            &export.graph,
            &export.context,
            &export.members,
            "full_refit",
            FacetPredictRequest::InitialRefit {
                output_ids: outputs.clone(),
            },
            facet_cohort(&bad),
        );
        assert!(
            matches!(result, Err(FacetRefusal::OwnerValidation { source, .. })
            if source.to_string().contains("external_test training relations do not match owner authority"))
        );
    }
    for fingerprint in [None, Some("a".repeat(64))] {
        let mut bad = envelope.clone();
        bad.relation_fingerprint = fingerprint;
        let error = preflight_initial_full_refit_prediction(&package, &bad, &outputs).unwrap_err();
        assert!(error
            .to_string()
            .contains("external_test training relations do not match owner authority"));
    }
    let mut bad = envelope.clone();
    let mut wrong = package.training_relations.clone();
    wrong.records[0]
        .metadata
        .insert("authority_test".into(), serde_json::json!("changed"));
    bad.coordinator_relations = Some(wrong);
    bad.validate().unwrap();
    let error = preflight_initial_full_refit_prediction(&package, &bad, &outputs).unwrap_err();
    assert!(error
        .to_string()
        .contains("external_test training relations do not match owner authority"));
    bad.relation_fingerprint = Some(
        bad.coordinator_relations
            .as_ref()
            .unwrap()
            .fingerprint()
            .unwrap(),
    );
    bad.validate().unwrap();
    let error = preflight_initial_full_refit_prediction(&package, &bad, &outputs).unwrap_err();
    assert!(error
        .to_string()
        .contains("external_test training relations do not match owner authority"));
}

// Relation-only snapshot of the real DMD producer, not a host-made S=C packet.
fn real_dmd_initial_package() -> (InitialFullRefitPackage, serde_json::Value) {
    let producer: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/initial_full_refit/real_dmd_train_relations.json"
    ))
    .unwrap();
    let mut package = InitialFullRefitPackage::from_json(include_str!(
        "fixtures/initial_full_refit/package.json"
    ))
    .unwrap();
    package.training_relations =
        serde_json::from_value(producer["coordinator_relations"].clone()).unwrap();
    package.training_sample_ids =
        serde_json::from_value(producer["training_sample_ids"].clone()).unwrap();
    package.training_envelope.coordinator_relations = Some(package.training_relations.clone());
    package.training_envelope.relation_fingerprint =
        Some(producer["source_key"].as_str().unwrap().into());
    let mut campaign = package.effective_plan.campaign.clone();
    for binding in campaign.data_bindings.values_mut().flatten() {
        binding.relation_fingerprint = package.training_envelope.relation_fingerprint.clone();
    }
    let mut manifests = ControllerRegistry::new();
    for manifest in package.effective_plan.controller_manifests.values() {
        manifests.register(manifest.clone()).unwrap();
    }
    package.effective_plan = build_execution_plan(
        "plan:real.dmd.initial",
        package.effective_plan.graph_plan.graph.clone(),
        campaign,
        &manifests,
    )
    .unwrap();
    package.effective_plan_fingerprint =
        parse_typed_json(&serde_json::to_string(&package.effective_plan).unwrap())
            .unwrap()
            .fingerprint()
            .unwrap();
    package.variant_id = package.effective_plan.variants[0].variant_id.clone();
    package.data_identities = package
        .effective_plan
        .node_plans
        .values()
        .flat_map(|node| &node.data_bindings)
        .map(|binding| {
            TrainingDataIdentity::from_binding_envelope(binding, &package.training_envelope)
                .unwrap()
        })
        .collect();
    package.package_fingerprint = package.compute_fingerprint().unwrap();
    package.validate().unwrap();
    (package, producer)
}

#[test]
fn real_dmd_initial_package_round_trips_and_replays_with_distinct_domains() {
    let (package, producer) = real_dmd_initial_package();
    let canonical = package.training_relations.fingerprint().unwrap();
    let source = producer["source_key"].as_str().unwrap();
    assert_eq!(canonical, producer["canonical_key"].as_str().unwrap());
    assert_ne!(source, canonical);
    let roundtrip =
        InitialFullRefitPackage::from_json(&serde_json::to_string(&package).unwrap()).unwrap();
    assert_eq!(roundtrip, package);
    let cohort = PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        unrelated(),
        vec!["y".into()],
        "c".repeat(64),
        Some("d".repeat(64)),
    )
    .unwrap();
    let envelope = package.predict_envelope(cohort).unwrap();
    let outputs: Vec<_> = package
        .outputs
        .iter()
        .map(|o| o.output_id.clone())
        .collect();
    envelope
        .validate_external_test_training_authority(Some(source), Some(&canonical), None)
        .unwrap();
    preflight_initial_full_refit_prediction(&package, &envelope, &outputs).unwrap();
    let selector = TerminalPredictionSelector::new(
        package.outputs[0].node_id.clone(),
        package.outputs[0].port_name.clone(),
    )
    .unwrap();
    // The plan owns S only; it does not invent a canonical key from S.
    validate_terminal_prediction_preflight(&package.effective_plan, &envelope, &selector).unwrap();
    let mut bad_source = envelope.clone();
    bad_source.relation_fingerprint = Some("f".repeat(64));
    assert!(preflight_initial_full_refit_prediction(&package, &bad_source, &outputs).is_err());
    assert!(validate_terminal_prediction_preflight(
        &package.effective_plan,
        &bad_source,
        &selector
    )
    .is_err());
    let mut bad_records = envelope.clone();
    bad_records.coordinator_relations.as_mut().unwrap().records[0]
        .metadata
        .insert("changed".into(), serde_json::json!(true));
    assert!(preflight_initial_full_refit_prediction(&package, &bad_records, &outputs).is_err());
    for change_identity in [false, true] {
        let mut forged = package.clone();
        if change_identity {
            forged.data_identities[0].relation_fingerprint = "f".repeat(64);
            forged.data_identities[0].identity_fingerprint =
                forged.data_identities[0].compute_fingerprint().unwrap();
        } else {
            forged.training_relations.records[0]
                .metadata
                .insert("changed".into(), serde_json::json!(true));
        }
        forged.package_fingerprint = forged.compute_fingerprint().unwrap();
        assert!(forged.validate().is_err());
    }
    let overlap = PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        package.training_relations.clone(),
        vec!["y".into()],
        "c".repeat(64),
        Some("d".repeat(64)),
    )
    .unwrap();
    assert!(package.predict_envelope(overlap).is_err());
}

#[test]
fn real_dmd_initial_refit_refuses_provider_records_identity_and_order_before_callbacks() {
    struct Provider {
        records: Relations,
        identity: TrainingDataIdentity,
        ids: Vec<SampleId>,
    }
    impl RuntimeDataProvider for Provider {
        fn materialize(&self, _: &DataMaterializationRequest) -> Result<HandleRef> {
            panic!("invalid attestation must be rejected before materialization");
        }
        fn make_view(&self, _: &DataViewRequest) -> Result<HandleRef> {
            panic!("invalid attestation must be rejected before view creation");
        }
        fn training_data_identity(&self, _: &DataBinding) -> Result<Option<TrainingDataIdentity>> {
            Ok(Some(self.identity.clone()))
        }
        fn coordinator_relations(&self, _: &DataBinding) -> Result<Option<Relations>> {
            Ok(Some(self.records.clone()))
        }
        fn refit_sample_ids(&self, _: &DataBinding) -> Result<Option<Vec<SampleId>>> {
            Ok(Some(self.ids.clone()))
        }
    }
    let (package, _) = real_dmd_initial_package();
    for mutation in 0..6 {
        let mut provider = Provider {
            records: package.training_relations.clone(),
            identity: package.data_identities[0].clone(),
            ids: package.training_sample_ids.clone(),
        };
        match mutation {
            0 => {
                provider.records.records[0]
                    .metadata
                    .insert("changed".into(), serde_json::json!(true));
            }
            1 => provider.records.records[0].group_id = Some(GroupId::new("changed").unwrap()),
            2 => {
                provider.records.records[0].origin_sample_id =
                    Some(package.training_sample_ids[0].clone());
            }
            3 => provider.records.records[0].excluded = true,
            4 => {
                provider.identity.target_content_fingerprint = "a".repeat(64);
                assert_ne!(
                    provider.identity.target_content_fingerprint,
                    package.data_identities[0].target_content_fingerprint
                );
                provider.identity.identity_fingerprint =
                    provider.identity.compute_fingerprint().unwrap();
            }
            _ => provider.ids.swap(0, 1),
        }
        let controllers = RuntimeControllerRegistry::new();
        let error = execute_initial_full_refit(InitialFullRefitExecutionInput {
            package_id: "package:real.dmd.refused".into(),
            run_id: RunId::new("run:real.dmd.refused").unwrap(),
            plan: &package.effective_plan,
            training_envelope: &package.training_envelope,
            training_sample_ids: &package.training_sample_ids,
            controllers: &controllers,
            data_provider: &provider,
            root_seed: Some(0),
            resource_limits: None,
            scheduler: InitialRefitScheduler::Sequential,
        })
        .err()
        .expect("mismatched native provider attestation must be refused");
        assert!(
            error.to_string().contains(match mutation {
                0..=3 => "provider relations differ",
                4 => "provider identity does not match",
                _ => "training order differs",
            }),
            "mutation {mutation}: {error}"
        );
    }
}

#[test]
fn generic_sample12_validation_remains_available() {
    let mut envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
        "fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
    ))
    .unwrap();
    let cohort = PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        unrelated(),
        vec!["target:y".to_string()],
        "c".repeat(64),
        Some("d".repeat(64)),
    )
    .unwrap();
    envelope.schema_version = 2;
    envelope.predict_cohort = Some(cohort);
    envelope.validate().unwrap();
}

#[test]
fn v1_fresh_cohort_replay_uses_new_relation_fingerprint() {
    use std::sync::{atomic::Ordering, Arc};
    // Existing synthetic producer and host: this exercises replay plumbing,
    // not native numerical execution or native byte equivalence.
    let source = TrainingOutcome::from_json(include_str!(
        "fixtures/multi_output_target_claims/shared/outcome.json"
    ))
    .unwrap();
    let package = PortablePredictorPackage::from_json(include_str!(
        "fixtures/multi_output_target_claims/shared/package.json"
    ))
    .unwrap();
    let mut request: TrainingReplayRequest = serde_json::from_str(include_str!(
        "fixtures/multi_output_target_claims/shared/request.json"
    ))
    .unwrap();
    request.source_outcome_fingerprint = source.outcome_fingerprint.clone();
    request.phase = Phase::Predict;
    request.request_fingerprint = request.compute_fingerprint().unwrap();
    let mut envelopes: BTreeMap<String, ExternalDataPlanEnvelope> = serde_json::from_str(
        include_str!("fixtures/multi_output_target_claims/shared/envelopes.json"),
    )
    .unwrap();
    for envelope in envelopes.values_mut() {
        envelope.schema_version = 1;
        envelope.predict_cohort = None;
        envelope.validate().unwrap();
    }
    let key = &request.data_envelope_keys[0];
    let fresh = envelopes[key].relation_fingerprint.as_ref().unwrap();
    let original = package
        .execution_bundle
        .data_requirements
        .iter()
        .find(|requirement| requirement.key() == *key)
        .unwrap();
    assert_ne!(original.relation_fingerprint.as_ref(), Some(fresh));
    let counts = Arc::new(synthetic_host::Counts::default());
    let controllers = synthetic_host::registry(&package, &envelopes, &counts, false);
    let provider = synthetic_host::Provider {
        envelopes: envelopes.clone(),
        counts: counts.clone(),
    };
    let loaded = LoadedPredictor::<HandleRef>::new(package.clone(), BTreeMap::new()).unwrap();
    let result = execute_loaded_predictor_replay(LoadedPredictorReplayInput {
        predictor: &loaded,
        request: &request,
        outcome_id: "outcome:authority:v1".into(),
        run_id: RunId::new("run:authority:v1").unwrap(),
        controllers: &controllers,
        data_provider: &provider,
        data_envelopes: &envelopes,
        warnings: Vec::new(),
        diagnostics: BTreeMap::new(),
    })
    .unwrap();
    result.validate_against_package(&package, &request).unwrap();
    assert_eq!(
        &result
            .input_data_identities
            .iter()
            .find(|identity| identity.requirement_key == *key)
            .unwrap()
            .relation_fingerprint,
        fresh
    );
    assert!(counts.controller.load(Ordering::SeqCst) > 0);
}

// These traps measure admission and refusal timing, not numerical execution.
// The CLI and C conformance controls separately exercise successful replay.
mod direct_scheduler_authority {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    const CALLBACK: &str = "authority callback reached";
    const AUTHORITY: &str = "external_test training relations do not match owner authority";

    fn fixture(
        multiple_bindings: bool,
        missing_authority: bool,
    ) -> (
        ExecutionPlan,
        ExecutionBundle,
        BTreeMap<String, ExternalDataPlanEnvelope>,
    ) {
        let mut envelope: ExternalDataPlanEnvelope = serde_json::from_str(include_str!(
            "fixtures/package/data/coordinator_data_plan_envelope_sample12.json"
        ))
        .unwrap();
        envelope.relation_fingerprint = if missing_authority {
            None
        } else {
            Some(
                envelope
                    .coordinator_relations
                    .as_ref()
                    .unwrap()
                    .fingerprint()
                    .unwrap(),
            )
        };
        let mut campaign: CampaignSpec = serde_json::from_str(include_str!(
            "fixtures/package/campaign_oof_generation.json"
        ))
        .unwrap();
        let model = NodeId::new("model:base").unwrap();
        let binding = &mut campaign.data_bindings.get_mut(&model).unwrap()[0];
        binding.relation_fingerprint = envelope.relation_fingerprint.clone();
        binding.require_relations = !missing_authority;
        if multiple_bindings {
            let mut second = binding.clone();
            second.node_id = NodeId::new("transform:snv").unwrap();
            campaign
                .data_bindings
                .insert(second.node_id.clone(), vec![second]);
        }
        let manifests: Vec<ControllerManifest> =
            serde_json::from_str(include_str!("fixtures/package/controller_manifests.json"))
                .unwrap();
        let mut registry = ControllerRegistry::new();
        for mut manifest in manifests {
            manifest.supported_phases.insert(Phase::Explain);
            registry.register(manifest).unwrap();
        }
        let graph = serde_json::from_str(include_str!(
            "fixtures/package/direct_authority/minimal_graph.json"
        ))
        .unwrap();
        let plan =
            build_execution_plan("plan:direct.authority", graph, campaign, &registry).unwrap();
        let spec: serde_json::Value = serde_json::from_str(include_str!(
            "fixtures/package/direct_authority/bundle_build_spec_minimal.json"
        ))
        .unwrap();
        let bundle = build_execution_bundle(
            serde_json::from_value(spec["bundle_id"].clone()).unwrap(),
            &plan,
            Some(plan.variants[0].variant_id.clone()),
            serde_json::from_value(spec["selections"].clone()).unwrap(),
            serde_json::from_value(spec["refit_artifacts"].clone()).unwrap(),
        )
        .unwrap();
        bundle.validate_against_plan(&plan).unwrap();
        envelope.schema_version = 2;
        envelope.predict_cohort = Some(cohort(PredictCohortRole::ExternalTest, "sample:heldout"));
        envelope.validate().unwrap();
        let envelopes = bundle
            .data_requirements
            .iter()
            .map(|requirement| (requirement.key(), envelope.clone()))
            .collect();
        (plan, bundle, envelopes)
    }

    #[test]
    fn external_cohort_cannot_reuse_training_origin_alias() {
        let (_, _, envelopes) = fixture(false, false);
        let mut envelope = envelopes.values().next().unwrap().clone();
        let cohort_id = envelope
            .predict_cohort
            .as_ref()
            .unwrap()
            .physical_sample_ids[0]
            .clone();
        let mut relations = unrelated();
        relations.records[0].origin_sample_id = Some(cohort_id);
        let fingerprint = relations.fingerprint().unwrap();
        envelope.relation_fingerprint = Some(fingerprint.clone());
        envelope.coordinator_relations = Some(relations);
        let error = envelope
            .validate_external_test_training_authority(Some(&fingerprint), Some(&fingerprint), None)
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("overlaps CV relation identity closure"));
    }

    fn cohort(role: PredictCohortRole, sample: &str) -> PredictCohort {
        PredictCohort::from_relations(
            role,
            Relations::from(SampleRelationSet {
                records: vec![SampleRelation::new(
                    ObservationId::new(format!("observation:{sample}")).unwrap(),
                    SampleId::new(sample).unwrap(),
                )],
            }),
            vec!["y".into()],
            "c".repeat(64),
            (role == PredictCohortRole::ExternalTest).then(|| "d".repeat(64)),
        )
        .unwrap()
    }

    #[derive(Clone)]
    struct Trap {
        calls: Arc<AtomicUsize>,
        id: ControllerId,
    }
    impl Trap {
        fn reached<T>(&self) -> Result<T> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(DagMlError::RuntimeValidation(CALLBACK.into()))
        }
    }
    impl RuntimeController for Trap {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }
        fn invoke(&self, _: &NodeTask) -> Result<NodeResult> {
            self.reached()
        }
    }
    impl RuntimeArtifactStore for Trap {
        fn materialize(&self, _: &ArtifactMaterializationRequest) -> Result<HandleRef> {
            self.reached()
        }
    }
    impl RuntimeDataProvider for Trap {
        fn materialize(&self, _: &DataMaterializationRequest) -> Result<HandleRef> {
            self.reached()
        }
        fn make_view(&self, _: &DataViewRequest) -> Result<HandleRef> {
            self.reached()
        }
        fn coordinator_relations(&self, _: &DataBinding) -> Result<Option<Relations>> {
            self.reached()
        }
        fn predict_cohort(&self, _: &DataBinding, _: Phase) -> Result<Option<PredictCohort>> {
            self.reached()
        }
    }

    fn run(
        plan: &ExecutionPlan,
        bundle: &ExecutionBundle,
        envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
        phase: Phase,
        parallel: bool,
    ) -> (DagMlError, usize) {
        let trap = Trap {
            calls: Arc::new(AtomicUsize::new(0)),
            id: ControllerId::new("controller:authority.trap").unwrap(),
        };
        let mut controllers = RuntimeControllerRegistry::new();
        for id in plan
            .node_plans
            .values()
            .map(|node| node.controller_id.clone())
            .collect::<std::collections::BTreeSet<_>>()
        {
            controllers
                .register(Box::new(Trap { id, ..trap.clone() }))
                .unwrap();
        }
        let request = ReplayPhaseRequest {
            bundle_id: bundle.bundle_id.clone(),
            phase,
            data_envelope_keys: envelopes.keys().cloned().collect(),
        };
        let replay = BundleReplayExecution {
            plan,
            bundle,
            replay_request: &request,
            prediction_cache_store: None,
            controllers: &controllers,
            data_provider: &trap,
            artifact_store: &trap,
            data_envelopes: envelopes,
        };
        let mut ctx = RunContext::new(RunId::new("run:direct.authority").unwrap(), Some(7));
        let result = if parallel {
            ParallelScheduler::new(2)
                .unwrap()
                .execute_bundle_replay(replay, &mut ctx)
        } else {
            SequentialScheduler.execute_bundle_replay(replay, &mut ctx)
        };
        (result.unwrap_err(), trap.calls.load(Ordering::SeqCst))
    }

    fn message(error: DagMlError) -> String {
        match error {
            DagMlError::RuntimeValidation(message) | DagMlError::CampaignValidation(message) => {
                message
            }
            other => panic!("unexpected refusal: {other}"),
        }
    }

    #[test]
    fn direct_replay_checks_actual_relations_before_all_callbacks_and_preserves_precedence() {
        let (plan, bundle, good) = fixture(false, false);
        let key = "model:base.x";
        for parallel in [false, true] {
            for phase in [Phase::Predict, Phase::Explain] {
                let mut bad = good.clone();
                let envelope = bad.get_mut(key).unwrap();
                wrong_set(envelope, false); // Keep the correct owner fingerprint string.
                envelope.predict_cohort = Some(cohort(PredictCohortRole::ExternalTest, "sample:1"));
                envelope.validate().unwrap();
                bundle.validate_replay_envelopes(&bad).unwrap();
                let (error, count) = run(&plan, &bundle, &bad, phase, parallel);
                assert_eq!(message(error), AUTHORITY);
                assert_eq!(count, 0);

                bad.get_mut(key).unwrap().relation_fingerprint = Some("a".repeat(64));
                let (error, count) = run(&plan, &bundle, &bad, phase, parallel);
                assert_eq!(
                    message(error),
                    "replay envelope for `model:base.x` does not match bundle data requirement"
                );
                assert_eq!(count, 0);

                // Accepted controls intentionally stop at the first host callback.
                for role in ["external_test", "inference", "v1"] {
                    let mut admitted = good.clone();
                    let envelope = admitted.get_mut(key).unwrap();
                    if role == "inference" {
                        wrong_set(envelope, false);
                        envelope.predict_cohort =
                            Some(cohort(PredictCohortRole::Inference, "sample:1"));
                    } else if role == "v1" {
                        wrong_set(envelope, false);
                        envelope.schema_version = 1;
                        envelope.predict_cohort = None;
                    }
                    envelope.validate().unwrap();
                    let (error, count) = run(&plan, &bundle, &admitted, phase, parallel);
                    assert_eq!(message(error), CALLBACK, "{role}");
                    assert_eq!(count, 1, "{role}");
                }
            }
            let mut refit = good.clone();
            wrong_set(refit.get_mut(key).unwrap(), false);
            let (error, count) = run(&plan, &bundle, &refit, Phase::Refit, parallel);
            assert_eq!(
                message(error),
                CALLBACK,
                "REFIT authority policy remains unchanged"
            );
            assert_eq!(count, 1);
        }
    }

    #[test]
    fn missing_owner_fingerprint_is_refused_after_generic_validation() {
        let (plan, bundle, envelopes) = fixture(false, true);
        bundle.validate_replay_envelopes(&envelopes).unwrap();
        for parallel in [false, true] {
            for phase in [Phase::Predict, Phase::Explain] {
                let (error, count) = run(&plan, &bundle, &envelopes, phase, parallel);
                assert_eq!(
                    message(error),
                    "external_test requires an owner training relation fingerprint"
                );
                assert_eq!(count, 0);
            }
        }
    }

    #[test]
    fn all_requirements_are_checked_even_after_v1_or_inference() {
        let (plan, bundle, good) = fixture(true, false);
        assert_eq!(good.len(), 2);
        for first in ["external_test", "inference", "v1"] {
            let mut envelopes = good.clone();
            let envelope = envelopes.get_mut("model:base.x").unwrap();
            if first == "inference" {
                envelope.predict_cohort = Some(cohort(PredictCohortRole::Inference, "sample:1"));
            } else if first == "v1" {
                envelope.schema_version = 1;
                envelope.predict_cohort = None;
            }
            wrong_set(envelopes.get_mut("transform:snv.x").unwrap(), false);
            bundle.validate_replay_envelopes(&envelopes).unwrap();
            for parallel in [false, true] {
                for phase in [Phase::Predict, Phase::Explain] {
                    let (error, count) = run(&plan, &bundle, &envelopes, phase, parallel);
                    assert_eq!(message(error), AUTHORITY, "first requirement: {first}");
                    assert_eq!(count, 0);
                }
            }
        }
    }

    #[test]
    fn terminal_preflight_checks_all_predict_bindings_before_provider_callbacks() {
        let (plan, bundle, envelopes) = fixture(true, false);
        let mut envelope = envelopes["model:base.x"].clone();
        let selector =
            TerminalPredictionSelector::new(NodeId::new("model:base").unwrap(), "oof").unwrap();
        validate_terminal_prediction_preflight(&plan, &envelope, &selector).unwrap();
        wrong_set(&mut envelope, false);
        envelope.predict_cohort = Some(cohort(PredictCohortRole::ExternalTest, "sample:1"));
        envelope.validate().unwrap();
        assert_eq!(
            message(
                validate_terminal_prediction_preflight(&plan, &envelope, &selector).unwrap_err()
            ),
            AUTHORITY
        );
        // A selector-only check would miss authority on an upstream binding.
        let mut campaign = plan.campaign.clone();
        campaign.data_bindings.remove(&selector.node_id);
        let mut manifests = ControllerRegistry::new();
        for manifest in plan.controller_manifests.values() {
            manifests.register(manifest.clone()).unwrap();
        }
        let upstream_only = build_execution_plan(
            "plan:terminal.upstream.authority",
            plan.graph_plan.graph.clone(),
            campaign,
            &manifests,
        )
        .unwrap();
        assert!(upstream_only.node_plans[&selector.node_id]
            .data_bindings
            .is_empty());
        validate_terminal_prediction_preflight(
            &upstream_only,
            &envelopes["model:base.x"],
            &selector,
        )
        .unwrap();
        assert_eq!(
            message(
                validate_terminal_prediction_preflight(&upstream_only, &envelope, &selector)
                    .unwrap_err()
            ),
            AUTHORITY
        );
        let trap = Trap {
            calls: Arc::new(AtomicUsize::new(0)),
            id: ControllerId::new("controller:authority.trap").unwrap(),
        };
        let controllers = RuntimeControllerRegistry::new();
        let mut ctx = RunContext::new(RunId::new("run:terminal.authority").unwrap(), Some(7));
        let error = execute_terminal_prediction(
            TerminalPredictionReplay {
                plan: &plan,
                bundle: &bundle,
                envelope: &envelope,
                selector: &selector,
                controllers: &controllers,
                data_provider: &trap,
                artifact_store: &trap,
            },
            &mut ctx,
        )
        .unwrap_err();
        assert_eq!(message(error), AUTHORITY);
        assert_eq!(trap.calls.load(Ordering::SeqCst), 0);

        let invalid = TerminalPredictionSelector::new(selector.node_id.clone(), "missing").unwrap();
        assert_eq!(
            message(
                validate_terminal_prediction_preflight(&plan, &envelope, &invalid).unwrap_err()
            ),
            "terminal PREDICT selector `model:base` has no output port `missing`"
        );
    }
}
