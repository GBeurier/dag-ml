use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::*;
use serde_json::json;
use sha2::Digest;

const OUTCOME: &[u8] = include_bytes!("fixtures/artifact_facets/training_outcome.json");
const INITIAL: &[u8] = include_bytes!("fixtures/artifact_facets/initial_refit.json");

fn source() -> (TrainingOutcome, PortablePredictorPackage) {
    let outcome = TrainingOutcome::from_json(std::str::from_utf8(OUTCOME).unwrap()).unwrap();
    let package = outcome
        .to_portable_predictor_package(
            "package:facets",
            FittedArtifactMode::AllowHostSidecar,
            ArtifactLoadMode::HostSidecar,
        )
        .unwrap();
    (outcome, package)
}

fn export() -> ArtifactFacetExport {
    let (outcome, package) = source();
    build_training_artifact_facets(&outcome, &package).unwrap()
}

fn proof(id: &str, version: u32, bytes: &[u8]) -> ValidatedOwnerArtifact {
    validate_owner_facet_bytes(&FacetContentType::new(id, version), bytes)
        .unwrap()
        .unwrap()
}

fn replace_proof(export: &mut ArtifactFacetExport, id: &str, proof: ValidatedOwnerArtifact) {
    let artifact = export
        .graph
        .artifacts
        .iter_mut()
        .find(|artifact| artifact.id == id)
        .unwrap();
    artifact.identity = proof.identity().clone();
    artifact.content_type = proof.content_type().clone();
    if let ArtifactFacetStorage::Embedded { root_member, .. } = &artifact.storage {
        export
            .members
            .insert(root_member.clone(), proof.original_bytes().to_vec().into());
    } else {
        artifact.storage = ArtifactFacetStorage::Reference {
            root_sha256: Some(proof.raw_sha256().into()),
        };
    }
    export.context.owner_proofs.insert(id.into(), proof);
}

#[test]
fn direct_training_builder_preserves_current_owner_closure_and_honest_evaluation_status() {
    let export = export();
    let report = export.validate().unwrap();
    assert!(report.len() >= 10);
    assert!(
        report
            .iter()
            .filter(|link| link.verdict.status == FacetSemanticStatus::Validated)
            .count()
            >= 9
    );
    let evaluation = export
        .graph
        .links
        .iter()
        .find(|link| link.relation == ArtifactFacetRelation::Evaluates)
        .unwrap();
    assert_eq!(
        report
            .iter()
            .find(|link| link.link_id == evaluation.id)
            .unwrap()
            .verdict
            .status,
        FacetSemanticStatus::Unverified
    );
    let recipe = &export.context.owner_proofs["recipe"];
    assert_eq!(
        recipe.identity().fingerprint_profile,
        FACET_GRAPH_SPEC_PROFILE
    );
    assert_ne!(recipe.identity().fingerprint, recipe.raw_sha256());
    let parsed =
        ArtifactFacetGraph::from_json(&serde_json::to_string(&export.graph).unwrap()).unwrap();
    assert_eq!(parsed, export.graph);
    require_facet_operation(
        "score-inspect",
        "score",
        &[],
        &export.graph,
        &export.context,
    )
    .unwrap();
    for operation in ["predict", "compile", "refit", "unknown"] {
        assert!(
            require_facet_operation(operation, "model", &[], &export.graph, &export.context)
                .is_err()
        );
    }
}

#[test]
fn byte_builder_keeps_original_whitespace_and_token_spelling() {
    let (_, package) = source();
    let package = serde_json::to_vec_pretty(&package).unwrap();
    let mut original = b" \n\t".to_vec();
    original.extend_from_slice(OUTCOME);
    original.extend_from_slice(b"\n ");
    let export = build_training_artifact_facets_from_bytes(&original, &package).unwrap();
    assert_eq!(export.members["dagml/result.json"], original);
    assert_eq!(export.members["dagml/model.json"], package);
    assert_eq!(
        export.context.owner_proofs["evidence"].original_bytes(),
        original
    );
}

#[test]
fn strict_bytes_preserve_u64_and_integer_vs_binary64_and_reject_ambiguity() {
    let (outcome, _) = source();
    let mut graph = serde_json::to_value(&outcome.effective_plan.graph_plan.graph).unwrap();
    graph["metadata"]["large"] = json!(u64::MAX);
    let integer = serde_json::to_vec(&graph).unwrap();
    let proof_integer = proof(FACET_GRAPH_SPEC, 1, &integer);
    assert_eq!(proof_integer.original_bytes(), integer);
    assert!(std::str::from_utf8(proof_integer.original_bytes())
        .unwrap()
        .contains("18446744073709551615"));
    graph["metadata"]["large"] = json!(1.0);
    let float = proof(FACET_GRAPH_SPEC, 1, &serde_json::to_vec(&graph).unwrap());
    graph["metadata"]["large"] = json!(1);
    let int = proof(FACET_GRAPH_SPEC, 1, &serde_json::to_vec(&graph).unwrap());
    assert_ne!(float.identity().fingerprint, int.identity().fingerprint);
    let base = serde_json::to_string(&graph).unwrap();
    for bad in [
        base.replacen('{', "{\"id\":\"duplicate\",", 1),
        base.replacen('{', "{\"surprise\":1,", 1),
        base.replacen('{', "{\"é\":1,\"e\\u0301\":2,", 1),
        base.replace("\"large\":1", "\"large\":18446744073709551616"),
    ] {
        assert!(
            validate_owner_facet_bytes(&FacetContentType::new(FACET_GRAPH_SPEC, 1), bad.as_bytes())
                .is_err(),
            "accepted {bad}"
        );
    }
    assert!(
        validate_owner_facet_bytes(&FacetContentType::new(FACET_GRAPH_SPEC, 1), b"\xff").is_err()
    );
    let positional = json!(["graph", {}, [], [], null, {}]);
    assert!(validate_owner_facet_bytes(
        &FacetContentType::new(FACET_GRAPH_SPEC, 1),
        &serde_json::to_vec(&positional).unwrap()
    )
    .is_err());
    assert!(
        validate_owner_facet_bytes(&FacetContentType::new(FACET_GRAPH_SPEC, 2), &integer).is_err()
    );
}

#[test]
fn profiles_use_content_type_and_payload_not_raw_sha_or_invented_self_fields() {
    for profile in [
        FACET_GRAPH_SPEC_PROFILE,
        FACET_EXECUTION_BUNDLE_PROFILE,
        FACET_SCORE_SET_PROFILE,
        FACET_PREDICTION_CACHES_PROFILE,
        FACET_EXECUTION_PLAN_PROFILE,
    ] {
        assert!(DAG_FACET_FINGERPRINT_PROFILES.contains(&profile));
    }
    let bytes = br#"{"schema_version":2,"plan_id":"plan:one","reports":[]}"#;
    let a = proof(FACET_SCORE_SET, 2, bytes);
    assert!(validate_owner_facet_bytes(&FacetContentType::new(FACET_SCORE_SET, 1), bytes).is_err());
    // Independent construction of the documented TCV1 domain.
    let domain = format!(
        "{{\"profile\":\"{}\",\"content_type\":{{\"id\":\"{}\",\"version\":2}},\"payload\":{}}}",
        FACET_SCORE_SET_PROFILE,
        FACET_SCORE_SET,
        std::str::from_utf8(bytes).unwrap()
    );
    assert_eq!(
        a.identity().fingerprint,
        parse_typed_json(&domain).unwrap().fingerprint().unwrap()
    );
    assert_ne!(
        a.identity().fingerprint,
        parse_typed_json_bytes(bytes)
            .unwrap()
            .fingerprint()
            .unwrap()
    );
    let wrong_domain = domain.replace(FACET_SCORE_SET, FACET_EXECUTION_BUNDLE);
    assert_ne!(
        a.identity().fingerprint,
        parse_typed_json(&wrong_domain)
            .unwrap()
            .fingerprint()
            .unwrap()
    );
    let reordered = br#"{ "reports":[], "plan_id":"plan:one", "schema_version":2 }"#;
    let same = proof(FACET_SCORE_SET, 2, reordered);
    assert_eq!(a.identity(), same.identity());
    assert_ne!(a.raw_sha256(), same.raw_sha256());
    assert!(validate_owner_facet_bytes(
        &FacetContentType::new(FACET_SCORE_SET, 2),
        br#"{"schema_version":2,"plan_id":"p","reports":[],"score_fingerprint":"fake"}"#
    )
    .is_err());
}

#[test]
fn embedded_and_reference_require_every_identity_field() {
    let export = export();
    let wire = serde_json::to_value(&export.graph).unwrap();
    for artifact_index in [
        0,
        export
            .graph
            .artifacts
            .iter()
            .position(|a| a.id == "evidence")
            .unwrap(),
    ] {
        for field in [
            "owner",
            "schema",
            "schema_version",
            "fingerprint_profile",
            "fingerprint",
        ] {
            let mut bad = wire.clone();
            bad["artifacts"][artifact_index]["identity"]
                .as_object_mut()
                .unwrap()
                .remove(field);
            assert!(
                ArtifactFacetGraph::from_json(&bad.to_string()).is_err(),
                "missing {field}"
            );
        }
        for field in ["owner", "schema", "fingerprint_profile", "fingerprint"] {
            let mut bad = wire.clone();
            bad["artifacts"][artifact_index]["identity"][field] = json!("");
            assert!(ArtifactFacetGraph::from_json(&bad.to_string()).is_err());
        }
        let mut bad = wire.clone();
        bad["artifacts"][artifact_index]["identity"]["schema_version"] = json!(0);
        assert!(ArtifactFacetGraph::from_json(&bad.to_string()).is_err());
    }
    let mut bad = wire.clone();
    bad["artifacts"][0]
        .as_object_mut()
        .unwrap()
        .remove("requirements");
    assert!(ArtifactFacetGraph::from_json(&bad.to_string()).is_err());
    let mut bad = wire;
    bad["artifacts"][0]["kind"] = json!("calibration");
    assert!(ArtifactFacetGraph::from_json(&bad.to_string()).is_err());
}

#[test]
fn relation_vocabulary_directions_and_closure_are_closed() {
    let export = export();
    let mut graph = export.graph.clone();
    let link = &mut graph.links[0];
    std::mem::swap(&mut link.source_artifact, &mut link.target_artifact);
    assert!(graph.validate_structure().is_err());
    let mut wire = serde_json::to_value(&export.graph).unwrap();
    wire["links"][0]["relation"] = json!("calibrates");
    assert!(ArtifactFacetGraph::from_json(&wire.to_string()).is_err());
    let mut graph = export.graph.clone();
    let mut duplicate = graph.links[0].clone();
    duplicate.id = "different-label".into();
    graph.links.push(duplicate);
    assert!(graph.validate_structure().is_err());
    let mut graph = export.graph.clone();
    graph.artifacts.push(graph.artifacts[0].clone());
    assert!(graph.validate_structure().is_err());
    let mut graph = export.graph.clone();
    graph.links[0].target_artifact = "undeclared".into();
    assert!(graph.validate_structure().is_err());
    let mut graph = export.graph.clone();
    graph.links[0].target_artifact = graph.links[0].source_artifact.clone();
    assert!(graph.validate_structure().is_err());
    let mut graph = export.graph.clone();
    graph.artifacts[0].requirements = Some(FacetRequirementReference {
        artifact_id: "absent".into(),
    });
    assert!(graph.validate_structure().is_err());
    graph.artifacts[0]
        .requirements
        .as_mut()
        .unwrap()
        .artifact_id = "score".into();
    graph.validate_structure().unwrap();
    // Duplicate physical ownership is forbidden independently of equal bytes.
    graph.artifacts[1].storage = graph.artifacts[0].storage.clone();
    assert!(graph.validate_structure().is_err());
}

#[test]
fn current_owner_proof_is_required_and_declared_identity_mutations_refuse() {
    for id in ["recipe", "model", "result", "score", "evidence", "run"] {
        let mut export = export();
        let artifact = export
            .graph
            .artifacts
            .iter_mut()
            .find(|a| a.id == id)
            .unwrap();
        artifact.identity.fingerprint = "0".repeat(64);
        assert!(
            validate_artifact_facet_links(&export.graph, &export.context).is_err(),
            "mutated {id}"
        );
    }
    let mut export = export();
    let artifact = export
        .graph
        .artifacts
        .iter_mut()
        .find(|a| a.id == "evidence")
        .unwrap();
    artifact.storage = ArtifactFacetStorage::Reference {
        root_sha256: Some("0".repeat(64)),
    };
    assert!(validate_artifact_facet_links(&export.graph, &export.context).is_err());
}

#[test]
fn valid_but_different_owner_payloads_produce_mismatch_and_refuse_action() {
    let mut export = export();
    let (outcome, _) = source();
    let mut graph = outcome.effective_plan.graph_plan.graph.clone();
    graph.id.push_str("-different");
    replace_proof(
        &mut export,
        "recipe",
        proof(FACET_GRAPH_SPEC, 1, &serde_json::to_vec(&graph).unwrap()),
    );
    assert!(inspect_artifact_facet_links(&export.graph, &export.context)
        .unwrap()
        .iter()
        .any(|l| l.verdict.status == FacetSemanticStatus::Mismatch));
    assert!(export.validate().is_err());
    assert!(
        require_facet_operation("inspect", "model", &[], &export.graph, &export.context).is_err()
    );

    let mut export = self::export();
    let mut scores = outcome.score_set.clone();
    scores.plan_id.push_str("-different");
    replace_proof(
        &mut export,
        "score",
        proof(
            FACET_SCORE_SET,
            scores.schema_version,
            &serde_json::to_vec(&scores).unwrap(),
        ),
    );
    assert!(export.validate().is_err());

    let (mut changed, _) = source();
    changed.outcome_id.push_str("-different");
    changed.outcome_fingerprint = changed.compute_fingerprint().unwrap();
    changed.validate().unwrap();
    let (_, package) = source();
    assert!(build_training_artifact_facets(&changed, &package).is_err());
    let mut package = package;
    package.package_fingerprint = "0".repeat(64);
    assert!(build_training_artifact_facets(&outcome, &package).is_err());
}

fn reference(id: &str, kind: ArtifactFacetKind) -> ArtifactFacet {
    ArtifactFacet {
        id: id.into(),
        kind,
        owner: "external-owner".into(),
        content_type: FacetContentType::new("owner.contract", 1),
        identity: OwnerIdentity {
            owner: "external-owner".into(),
            schema: "owner.contract".into(),
            schema_version: 1,
            fingerprint_profile: "owner-semantic-v1".into(),
            fingerprint: "semantic-content".into(),
        },
        storage: ArtifactFacetStorage::Reference { root_sha256: None },
        requirements: None,
    }
}

#[test]
fn partial_result_and_score_exports_accept_complete_unresolved_references() {
    for root in ["result", "score"] {
        let mut export = export();
        for artifact in &mut export.graph.artifacts {
            if artifact.id != root {
                artifact.storage = ArtifactFacetStorage::Reference { root_sha256: None };
            }
        }
        export.context.owner_proofs.retain(|id, _| id == root);
        let report = validate_artifact_facet_links(&export.graph, &export.context).unwrap();
        assert!(report
            .iter()
            .all(|link| link.verdict.status == FacetSemanticStatus::Unverified));
        require_facet_operation("inspect", root, &[], &export.graph, &export.context).unwrap();
        assert!(
            require_facet_operation("inspect", "recipe", &[], &export.graph, &export.context)
                .is_err()
        );
    }
}

#[test]
fn multiple_dataset_cohorts_and_residuals_stay_unverified_without_real_owner_evidence() {
    let mut export = export();
    for id in ["train-dataset", "predict-dataset"] {
        export
            .graph
            .artifacts
            .push(reference(id, ArtifactFacetKind::Dataset));
        export.graph.links.push(ArtifactFacetLink {
            id: id.into(),
            owner: "dag-ml".into(),
            relation: ArtifactFacetRelation::DatasetOf,
            source_artifact: id.into(),
            target_artifact: "run".into(),
        });
    }
    export
        .graph
        .artifacts
        .push(reference("residual", ArtifactFacetKind::Residual));
    export.graph.artifacts.push(reference(
        "external-prediction",
        ArtifactFacetKind::Prediction,
    ));
    export.graph.links.push(ArtifactFacetLink {
        id: "residual-link".into(),
        owner: "dag-ml".into(),
        relation: ArtifactFacetRelation::ResidualOf,
        source_artifact: "residual".into(),
        target_artifact: "external-prediction".into(),
    });
    for link in validate_artifact_facet_links(&export.graph, &export.context)
        .unwrap()
        .iter()
        .filter(|link| {
            ["train-dataset", "predict-dataset", "residual-link"].contains(&link.link_id.as_str())
        })
    {
        assert_eq!(link.verdict.status, FacetSemanticStatus::Unverified);
    }
    assert!(validate_owner_facet_bytes(
        &FacetContentType::new("example.model", 3),
        b"opaque-not-decoded"
    )
    .unwrap()
    .is_none());
}

struct RejectDataset;
impl FacetDatasetBindingValidator for RejectDataset {
    fn validate_dataset_binding(
        &self,
        _: &ArtifactFacet,
        _: Option<&[u8]>,
        _: &ValidatedOwnerArtifact,
    ) -> FacetResult<FacetLinkVerdict> {
        Ok(FacetLinkVerdict {
            status: FacetSemanticStatus::Mismatch,
            reason: "actual IO-to-binding composition disagrees".into(),
        })
    }
}

#[test]
fn supplied_composition_mismatch_cannot_be_downgraded_to_unverified() {
    let mut export = export();
    export
        .graph
        .artifacts
        .push(reference("dataset", ArtifactFacetKind::Dataset));
    export.graph.links.push(ArtifactFacetLink {
        id: "dataset".into(),
        owner: "dag-ml".into(),
        relation: ArtifactFacetRelation::DatasetOf,
        source_artifact: "dataset".into(),
        target_artifact: "model".into(),
    });
    let validator = RejectDataset;
    let context = export.context.with_dataset_binding_validator(&validator);
    assert!(inspect_artifact_facet_links(&export.graph, &context)
        .unwrap()
        .iter()
        .any(|l| l.verdict.status == FacetSemanticStatus::Mismatch));
    assert!(validate_artifact_facet_links(&export.graph, &context).is_err());
}

#[test]
fn host_trust_and_runtime_capabilities_are_checked_without_any_loader() {
    let export = export();
    let proof = &export.context.owner_proofs["model"];
    let capabilities = BTreeSet::new();
    let refusal = check_facet_hydration_requirements(proof, &capabilities, false).unwrap_err();
    assert!(matches!(refusal, FacetRefusal::MissingTrust));
    assert!(check_facet_hydration_requirements(proof, &capabilities, true).is_err());
    let (_, package) = source();
    let mut capabilities: BTreeSet<String> = package
        .execution_bundle
        .refit_artifacts
        .iter()
        .flat_map(|record| {
            [
                format!("controller:{}", record.controller_id),
                format!("serializer:{:?}", record.artifact.backend.unwrap()).to_lowercase(),
            ]
        })
        .collect();
    for record in &package.execution_bundle.refit_artifacts {
        if let (Some(plugin), Some(version)) =
            (&record.artifact.plugin, &record.artifact.plugin_version)
        {
            capabilities.insert(format!("plugin:{plugin}:{version}"));
        }
    }
    check_facet_hydration_requirements(proof, &capabilities, true).unwrap();
    let states = inspect_facet_model_states(proof).unwrap();
    assert!(!states.is_empty());
    assert!(states.iter().all(
        |state| state.verdict.status == FacetSemanticStatus::Unverified
            && state.native_descriptor.is_none()
    ));
    // These checks have no callback, resolver or fitted-object handle to invoke.
    assert!(
        require_facet_operation("predict", "model", &[], &export.graph, &export.context).is_err()
    );
}

#[test]
fn initial_refit_builder_has_no_parent_or_scores_and_rejects_mutated_identity() {
    let package =
        InitialFullRefitPackage::from_json(std::str::from_utf8(INITIAL).unwrap()).unwrap();
    let export = build_initial_refit_artifact_facets(&package).unwrap();
    export.validate().unwrap();
    assert!(export.graph.artifacts.iter().all(|a| !matches!(
        a.kind,
        ArtifactFacetKind::Score | ArtifactFacetKind::TrainingEvidence
    )));
    assert!(export
        .graph
        .links
        .iter()
        .all(|l| l.relation != ArtifactFacetRelation::RefitOf
            && l.relation != ArtifactFacetRelation::Evaluates));
    let mut bad = package;
    bad.package_fingerprint = "0".repeat(64);
    assert!(build_initial_refit_artifact_facets(&bad).is_err());
}

#[test]
fn exact_member_map_refuses_mutated_or_extra_physical_bytes() {
    let mut export = export();
    let root = export.members.get_mut("dagml/result.json").unwrap();
    *root = [&**root, b" "].concat().into();
    assert!(export.validate().is_err());
    let mut export = self::export();
    export.members.insert("unowned.bin".into(), vec![1].into());
    assert!(export.validate().is_err());
}

#[test]
fn a_model_file_holds_a_package_without_samples_and_no_run() {
    let (_, complete) = source();
    let package = complete.without_samples(HostRecord::default()).unwrap();
    let export = build_model_artifact_facets(&package).unwrap();
    assert_eq!(
        export.members.keys().collect::<Vec<_>>(),
        ["dagml/model.json", "dagml/recipe.json"]
    );
    // A package that says nothing of its samples, or says it in one place, is refused.
    let mut silent = complete;
    silent.training_influence = None;
    silent.package_fingerprint = silent.compute_fingerprint().unwrap();
    let error = silent.validate().unwrap_err().to_string();
    assert!(
        error.contains("exactly when its plan has its samples"),
        "{error}"
    );
}

#[test]
fn a_full_refit_without_samples_predicts_and_cannot_tell_an_external_test() {
    let complete =
        InitialFullRefitPackage::from_json(std::str::from_utf8(INITIAL).unwrap()).unwrap();
    let package = complete.without_samples(HostRecord::default()).unwrap();
    let text = serde_json::to_string(&package).unwrap();
    for name in ["sample:1", "sample:2", "obs.S00", "plant.", "target:1"] {
        assert!(!text.contains(name), "{name}");
    }
    let package = InitialFullRefitPackage::from_json(&text).unwrap();
    assert_eq!(package.artifacts, complete.artifacts);
    build_initial_refit_artifact_facets(&package).unwrap();
    let cohort = |role| {
        let record = SampleRelation::new(
            ObservationId::new("observation:new").unwrap(),
            SampleId::new("sample:new").unwrap(),
        );
        let relations = Relations::from(SampleRelationSet {
            records: vec![record],
        });
        let target = (role == PredictCohortRole::ExternalTest).then(|| "d".repeat(64));
        let names = vec!["y".to_string()];
        PredictCohort::from_relations(role, relations, names, "c".repeat(64), target).unwrap()
    };
    let inference = cohort(PredictCohortRole::Inference);
    let envelope = package.predict_envelope(inference).unwrap();
    let outputs = package.outputs.iter().map(|one| one.output_id.clone());
    let outputs = outputs.collect::<Vec<_>>();
    preflight_initial_full_refit_prediction(&package, &envelope, &outputs).unwrap();
    let error = package
        .predict_envelope(cohort(PredictCohortRole::ExternalTest))
        .unwrap_err()
        .to_string();
    assert!(error.contains("does not name the samples"), "{error}");
}

#[test]
fn a_package_cannot_borrow_the_outcomes_check_for_changed_influence() {
    let (outcome, mut package) = source();
    let influence = package.training_influence.as_mut().unwrap();
    influence.entries.clear();
    package.package_fingerprint = package.compute_fingerprint().unwrap();
    let error = PortablePredictorPackage::from_record_beside(
        &json!(outcome),
        &json!(package),
        &StatesBeside::new(),
    )
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        package.validate().unwrap_err().to_string()
    );
    assert!(error.to_string().contains("requires at least one entry"));
}

#[test]
fn owner_self_fingerprints_reject_raw_numeric_token_mutation() {
    let (mut outcome, _) = source();
    outcome.diagnostics.insert("integer-token".into(), json!(1));
    outcome.outcome_fingerprint = outcome.compute_fingerprint().unwrap();
    let bytes = serde_json::to_string(&outcome).unwrap();
    proof(
        FACET_TRAINING_OUTCOME,
        outcome.schema_version,
        bytes.as_bytes(),
    );
    let mutated = bytes.replace("\"integer-token\":1", "\"integer-token\":1.0");
    assert_ne!(bytes, mutated);
    let record = serde_json::from_str(&mutated).unwrap();
    let error = TrainingOutcome::from_value_beside(&record, &StatesBeside::new()).unwrap_err();
    assert_eq!(
        error.to_string(),
        TrainingOutcome::from_json(&mutated)
            .unwrap_err()
            .to_string()
    );

    assert!(validate_owner_facet_bytes(
        &FacetContentType::new(FACET_TRAINING_OUTCOME, outcome.schema_version),
        mutated.as_bytes()
    )
    .is_err());
}

#[test]
fn immutable_owner_capture_validates_without_original_process_or_container() {
    const FACETS: &str = include_str!("fixtures/artifact_facets/capture/facets.json");
    const RESULT: &[u8] = include_bytes!("fixtures/artifact_facets/capture/dagml/result.json");
    const MODEL: &[u8] = include_bytes!("fixtures/artifact_facets/capture/dagml/model.json");
    const INVENTORY: &str = include_str!("fixtures/artifact_facets/capture/inventory.json");
    let graph = ArtifactFacetGraph::from_json(FACETS).unwrap();
    let mut context = FacetValidationContext::default();
    for (id, content, bytes) in [
        ("result", FACET_TRAINING_OUTCOME, RESULT),
        ("model", FACET_PREDICTOR_PACKAGE, MODEL),
    ] {
        context
            .owner_proofs
            .insert(id.into(), proof(content, 2, bytes));
    }
    validate_artifact_facet_links(&graph, &context).unwrap();
    let inventory: BTreeMap<String, serde_json::Value> = serde_json::from_str(INVENTORY).unwrap();
    for (path, bytes) in [("dagml/result.json", RESULT), ("dagml/model.json", MODEL)] {
        assert_eq!(inventory[path]["byte_length"], bytes.len());
        assert_eq!(
            inventory[path]["sha256"],
            format!("{:x}", sha2::Sha256::digest(bytes))
        );
    }
    let fresh = build_training_artifact_facets_from_bytes(RESULT, MODEL).unwrap();
    fresh.validate().unwrap();
    assert_eq!(fresh.graph, graph);
}

#[test]
fn execution_bundle_without_owner_fingerprinted_run_identity_cannot_validate_producer_run() {
    let mut export = export();
    let bundle = export.context.owner_proofs["bundle"].clone();
    replace_proof(&mut export, "run", bundle);
    let report = validate_artifact_facet_links(&export.graph, &export.context).unwrap();
    for link in export
        .graph
        .links
        .iter()
        .filter(|link| link.relation == ArtifactFacetRelation::ProducedBy)
    {
        assert_eq!(
            report
                .iter()
                .find(|result| result.link_id == link.id)
                .unwrap()
                .verdict
                .status,
            FacetSemanticStatus::Unverified
        );
    }
}

#[test]
fn cache_identity_normalizes_owner_accepted_float_tokens() {
    let mut export = export();
    let original = &export.context.owner_proofs["prediction"];
    let text = std::str::from_utf8(original.original_bytes()).unwrap();
    let changed_text = text.replacen("50420.0", "50420", 1);
    assert_ne!(text, changed_text);
    let owner: BundlePredictionCachePayloadSet = serde_json::from_str(&changed_text).unwrap();
    owner.validate().unwrap();
    let changed = proof(FACET_PREDICTION_CACHES, 2, changed_text.as_bytes());
    assert_eq!(original.prediction_caches(), changed.prediction_caches());
    assert_eq!(original.identity(), changed.identity());
    assert_ne!(original.raw_sha256(), changed.raw_sha256());
    assert_eq!(changed.original_bytes(), changed_text.as_bytes());
    assert_eq!(
        changed.identity().fingerprint_profile,
        FACET_PREDICTION_CACHES_PROFILE
    );
    replace_proof(&mut export, "prediction", changed);
    validate_artifact_facet_links(&export.graph, &export.context).unwrap();
}

#[test]
fn requirement_wire_is_required_nullable_and_minimal_in_public_serde() {
    let graph = export().graph;
    let wire = serde_json::to_value(&graph).unwrap();
    let mut missing = wire.clone();
    missing["artifacts"][0]
        .as_object_mut()
        .unwrap()
        .remove("requirements");
    assert!(serde_json::from_value::<ArtifactFacetGraph>(missing.clone()).is_err());
    assert!(ArtifactFacetGraph::from_json(&missing.to_string()).is_err());
    serde_json::from_value::<ArtifactFacetGraph>(wire.clone()).unwrap();
    for invalid in [
        json!(["score"]),
        json!({}),
        json!({"artifact_id":"score","content_type":{"id":"duplicate","version":1}}),
        json!({"artifact_id":"score","extra":true}),
    ] {
        let mut bad = wire.clone();
        bad["artifacts"][0]["requirements"] = invalid;
        assert!(serde_json::from_value::<ArtifactFacetGraph>(bad.clone()).is_err());
        assert!(ArtifactFacetGraph::from_json(&bad.to_string()).is_err());
    }
    let mut valid = wire.clone();
    valid["artifacts"][0]["requirements"] = json!({"artifact_id":"score"});
    let parsed = ArtifactFacetGraph::from_json(&valid.to_string()).unwrap();
    assert_eq!(serde_json::to_value(&parsed).unwrap(), valid);
    valid["artifacts"][0]["requirements"] = json!({"artifact_id":"undeclared"});
    assert!(ArtifactFacetGraph::from_json(&valid.to_string()).is_err());
    // Structural identity schema/version are independent of content_type.
    let mut independent = wire;
    independent["artifacts"][0]["identity"]["schema"] = json!("owner.different_identity");
    independent["artifacts"][0]["identity"]["schema_version"] = json!(7);
    ArtifactFacetGraph::from_json(&independent.to_string()).unwrap();
}

#[test]
fn reference_root_digest_is_optional_but_never_null_or_malformed() {
    for invalid in [
        json!(null),
        json!(""),
        json!("F".repeat(64)),
        json!("z".repeat(64)),
        json!(123),
    ] {
        let bad = json!({"kind":"reference","root_sha256":invalid});
        assert!(serde_json::from_value::<ArtifactFacetStorage>(bad).is_err());
    }
    for valid in [
        json!({"kind":"reference"}),
        json!({"kind":"reference","root_sha256":"a".repeat(64)}),
    ] {
        let parsed: ArtifactFacetStorage = serde_json::from_value(valid.clone()).unwrap();
        assert_eq!(serde_json::to_value(parsed).unwrap(), valid);
    }
    let mut graph = serde_json::to_value(export().graph).unwrap();
    graph["artifacts"][0]["storage"] = json!({"kind":"reference","root_sha256":null});
    assert!(ArtifactFacetGraph::from_json(&graph.to_string()).is_err());
}

#[test]
fn new_profiles_normalize_valid_defaults_and_nulls_without_replacing_bytes() {
    let mut export = export();
    for id in ["recipe", "score", "bundle"] {
        let original = &export.context.owner_proofs[id];
        let content = original.content_type().clone();
        let mut alternate: serde_json::Value =
            serde_json::from_slice(original.original_bytes()).unwrap();
        match id {
            "recipe" => {
                let port = &mut alternate["interface"]["inputs"][0];
                assert_eq!(port["description"], "");
                port.as_object_mut().unwrap().remove("description");
                port["unit_level"] = json!(null);
                GraphSpec::from_json(&alternate.to_string()).unwrap();
            }
            "score" => {
                for report in alternate["reports"].as_array_mut().unwrap() {
                    report["target_domain"] = json!(null);
                    report["grouping_key"] = json!(null);
                    report["variant_label"] = json!(null);
                }
                serde_json::from_value::<ScoreSet>(alternate.clone())
                    .unwrap()
                    .validate()
                    .unwrap();
            }
            "bundle" => {
                assert_eq!(alternate["unsafe_flags"], json!([]));
                alternate.as_object_mut().unwrap().remove("unsafe_flags");
                alternate["conformal_calibration"] = json!(null);
                ExecutionBundle::from_json(&alternate.to_string()).unwrap();
            }
            _ => unreachable!(),
        }
        let bytes = format!(
            " \n{}\n\t",
            serde_json::to_string_pretty(&alternate).unwrap()
        )
        .into_bytes();
        let normalized = validate_owner_facet_bytes(&content, &bytes)
            .unwrap()
            .unwrap();
        assert_eq!(original.identity(), normalized.identity(), "{id}");
        assert_ne!(original.raw_sha256(), normalized.raw_sha256(), "{id}");
        assert_eq!(normalized.original_bytes(), bytes);
        replace_proof(&mut export, id, normalized);
        export.validate().unwrap();
    }
}

#[test]
fn strict_original_preflight_rejects_nested_keys_and_out_of_range_numbers() {
    let (outcome, _) = source();
    let mut graph = outcome.effective_plan.graph_plan.graph.clone();
    graph
        .metadata
        .insert("signed-bound".into(), json!(i64::MIN));
    graph
        .metadata
        .insert("unsigned-bound".into(), json!(u64::MAX));
    let text = serde_json::to_string(&graph).unwrap();
    let retained = proof(FACET_GRAPH_SPEC, 1, text.as_bytes());
    assert!(std::str::from_utf8(retained.original_bytes())
        .unwrap()
        .contains("18446744073709551615"));
    for bad in [
        text.replace(
            "\"signed-bound\":-9223372036854775808",
            "\"signed-bound\":0,\"signed-bound\":1",
        ),
        text.replace("-9223372036854775808", "-9223372036854775809"),
        text.replace("18446744073709551615", "18446744073709551616"),
        text.replace("18446744073709551615", "1e400"),
    ] {
        assert_ne!(bad, text);
        assert!(validate_owner_facet_bytes(
            &FacetContentType::new(FACET_GRAPH_SPEC, 1),
            bad.as_bytes()
        )
        .is_err());
    }
}

#[test]
fn known_payload_kind_relabeling_refuses_before_scientific_dispatch() {
    for (id, kind) in [
        ("score", ArtifactFacetKind::Model),
        ("recipe", ArtifactFacetKind::Score),
        ("result", ArtifactFacetKind::Model),
        ("model", ArtifactFacetKind::TrainingEvidence),
        ("prediction", ArtifactFacetKind::Residual),
        ("plan", ArtifactFacetKind::Recipe),
    ] {
        let mut export = export();
        export.graph.links.clear();
        export
            .graph
            .artifacts
            .iter_mut()
            .find(|a| a.id == id)
            .unwrap()
            .kind = kind;
        let refusal = validate_artifact_facet_links(&export.graph, &export.context).unwrap_err();
        assert!(
            matches!(refusal, FacetRefusal::Mismatch { .. }),
            "{id}: {refusal}"
        );
    }
    for storage_kind in [ArtifactFacetKind::Attachment, ArtifactFacetKind::Provenance] {
        let mut export = export();
        export.graph.links.clear();
        export
            .graph
            .artifacts
            .iter_mut()
            .find(|a| a.id == "score")
            .unwrap()
            .kind = storage_kind;
        validate_artifact_facet_links(&export.graph, &export.context).unwrap();
        require_facet_operation("inspect", "score", &[], &export.graph, &export.context).unwrap();
        assert!(require_facet_operation(
            "score-inspect",
            "score",
            &[],
            &export.graph,
            &export.context
        )
        .is_err());
        export.graph.links.push(ArtifactFacetLink {
            id: "storage-score".into(),
            owner: "dag-ml".into(),
            relation: ArtifactFacetRelation::ProducedBy,
            source_artifact: "score".into(),
            target_artifact: "run".into(),
        });
        assert!(validate_artifact_facet_links(&export.graph, &export.context).is_err());
    }
}

fn add_unlinked_outcome(export: &mut ArtifactFacetExport, id: &str, outcome: &TrainingOutcome) {
    let proof = proof(
        FACET_TRAINING_OUTCOME,
        outcome.schema_version,
        &serde_json::to_vec(outcome).unwrap(),
    );
    let mut artifact = export
        .graph
        .artifacts
        .iter()
        .find(|a| a.id == "result")
        .unwrap()
        .clone();
    artifact.id = id.into();
    artifact.identity = proof.identity().clone();
    artifact.storage = ArtifactFacetStorage::Reference {
        root_sha256: Some(proof.raw_sha256().into()),
    };
    export.graph.artifacts.push(artifact);
    export.context.owner_proofs.insert(id.into(), proof);
}

#[test]
fn unrelated_valid_outcomes_cannot_supply_cache_or_recipe_witnesses() {
    let (outcome, _) = source();
    let mut same_bundle = outcome.clone();
    same_bundle.outcome_id = "outcome:other-same-bundle".into();
    same_bundle.outcome_fingerprint = same_bundle.compute_fingerprint().unwrap();
    same_bundle.validate().unwrap();
    assert_eq!(same_bundle.execution_bundle, outcome.execution_bundle);
    let mut different_scores = same_bundle.clone();
    different_scores.outcome_id = "outcome:other-score-context".into();
    different_scores.score_set.reports[0]
        .metrics
        .insert("mae".into(), 0.5);
    different_scores.execution_bundle.scores = Some(different_scores.score_set.clone());
    different_scores.outcome_fingerprint = different_scores.compute_fingerprint().unwrap();
    different_scores.validate().unwrap();
    assert_eq!(
        different_scores.portable_prediction_caches,
        outcome.portable_prediction_caches
    );
    let mut export = export();
    export.graph.links.clear();
    let bundle = export.context.owner_proofs["bundle"].clone();
    replace_proof(&mut export, "run", bundle);
    for (id, relation, source, target) in [
        (
            "cache-run",
            ArtifactFacetRelation::ProducedBy,
            "prediction",
            "run",
        ),
        (
            "graph-bundle",
            ArtifactFacetRelation::RecipeOf,
            "recipe",
            "run",
        ),
        (
            "score-cache",
            ArtifactFacetRelation::Evaluates,
            "score",
            "prediction",
        ),
    ] {
        export.graph.links.push(ArtifactFacetLink {
            id: id.into(),
            owner: "dag-ml".into(),
            relation,
            source_artifact: source.into(),
            target_artifact: target.into(),
        });
    }
    // Start with only direct pair proofs. No outcome witness is required.
    export
        .context
        .owner_proofs
        .retain(|id, _| ["prediction", "recipe", "score", "run"].contains(&id.as_str()));
    let baseline = validate_artifact_facet_links(&export.graph, &export.context).unwrap();
    assert_eq!(
        baseline
            .iter()
            .find(|x| x.link_id == "graph-bundle")
            .unwrap()
            .verdict
            .status,
        FacetSemanticStatus::Validated
    );
    for (first, second) in [("a-unlinked", "z-unlinked"), ("z-unlinked", "a-unlinked")] {
        let mut graph = export.graph.clone();
        let mut proofs = export.context.owner_proofs.clone();
        add_unlinked_outcome(&mut export, first, &same_bundle);
        add_unlinked_outcome(&mut export, second, &different_scores);
        assert_eq!(
            validate_artifact_facet_links(&export.graph, &export.context).unwrap(),
            baseline
        );
        std::mem::swap(&mut graph, &mut export.graph);
        std::mem::swap(&mut proofs, &mut export.context.owner_proofs);
    }
}

struct CountingDatasetPort(std::cell::Cell<usize>);
impl FacetDatasetBindingValidator for CountingDatasetPort {
    fn validate_dataset_binding(
        &self,
        _: &ArtifactFacet,
        _: Option<&[u8]>,
        _: &ValidatedOwnerArtifact,
    ) -> FacetResult<FacetLinkVerdict> {
        self.0.set(self.0.get() + 1);
        Ok(FacetLinkVerdict::unverified(
            "byte integrity alone supplies no IO-to-DMD/DAG mapping proof",
        ))
    }
}

#[test]
fn candidate_dataset_bytes_are_bound_before_any_semantic_port_call() {
    let owner_bytes = b"{\"owner_emitted\":true}".to_vec();
    for embedded in [false, true] {
        let mut export = export();
        let mut dataset = reference("dataset", ArtifactFacetKind::Dataset);
        dataset.identity.fingerprint_profile = "sha256.raw.v1".into();
        dataset.identity.fingerprint = format!("{:x}", sha2::Sha256::digest(&owner_bytes));
        if embedded {
            dataset.storage = ArtifactFacetStorage::Embedded {
                root_member: "io/dataset.json".into(),
                member_paths: vec!["io/dataset.json".into()],
            };
        }
        export.graph.artifacts.push(dataset);
        export.graph.links.push(ArtifactFacetLink {
            id: "dataset".into(),
            owner: "dag-ml".into(),
            relation: ArtifactFacetRelation::DatasetOf,
            source_artifact: "dataset".into(),
            target_artifact: "model".into(),
        });
        let port = CountingDatasetPort(std::cell::Cell::new(0));
        let mut context = export.context.with_dataset_binding_validator(&port);
        context
            .external_bytes
            .insert("dataset".into(), b"wrong candidate".to_vec());
        assert!(validate_artifact_facet_links(&export.graph, &context).is_err());
        assert_eq!(port.0.get(), 0);
        context
            .external_bytes
            .insert("dataset".into(), owner_bytes.clone());
        let report = validate_artifact_facet_links(&export.graph, &context).unwrap();
        assert_eq!(port.0.get(), 1);
        assert_eq!(
            report.last().unwrap().verdict.status,
            FacetSemanticStatus::Unverified
        );
        port.0.set(0);
        context
            .external_bytes
            .insert("undeclared".into(), owner_bytes.clone());
        assert!(validate_artifact_facet_links(&export.graph, &context).is_err());
        assert_eq!(port.0.get(), 0);
        context.external_bytes.remove("undeclared");
        if !embedded {
            export.graph.artifacts.last_mut().unwrap().storage = ArtifactFacetStorage::Reference {
                root_sha256: Some("0".repeat(64)),
            };
            assert!(validate_artifact_facet_links(&export.graph, &context).is_err());
            assert_eq!(port.0.get(), 0);
        }
    }
}

#[test]
fn plan_identity_normalizes_actual_owner_defaults_and_retains_original_bytes() {
    let export = export();
    let original = &export.context.owner_proofs["plan"];
    let mut alternate: serde_json::Value =
        serde_json::from_slice(original.original_bytes()).unwrap();
    let port = &mut alternate["graph_plan"]["graph"]["interface"]["inputs"][0];
    assert_eq!(port["description"], "");
    port.as_object_mut().unwrap().remove("description");
    port["unit_level"] = json!(null);
    let bytes = format!(" \n{alternate}\n");
    ExecutionPlan::from_json(&bytes).unwrap();
    let changed = proof(FACET_EXECUTION_PLAN, 1, bytes.as_bytes());
    assert_eq!(changed.identity(), original.identity());
    assert_eq!(
        changed.identity().fingerprint_profile,
        FACET_EXECUTION_PLAN_PROFILE
    );
    assert_eq!(changed.original_bytes(), bytes.as_bytes());
    assert_ne!(changed.raw_sha256(), original.raw_sha256());
}

#[test]
fn public_refusals_distinguish_operations_content_capabilities_and_mismatches() {
    let mut export = export();
    assert!(matches!(
        require_facet_operation("predict", "model", &[], &export.graph, &export.context),
        Err(FacetRefusal::UnsupportedOperation { .. })
    ));
    let proof = &export.context.owner_proofs["model"];
    assert!(matches!(
        check_facet_hydration_requirements(proof, &BTreeSet::new(), false),
        Err(FacetRefusal::MissingTrust)
    ));
    assert!(matches!(
        check_facet_hydration_requirements(proof, &BTreeSet::new(), true),
        Err(FacetRefusal::MissingCapability { .. })
    ));
    assert!(matches!(
        inspect_facet_model_states(&export.context.owner_proofs["recipe"]),
        Err(FacetRefusal::UnsupportedPayload { .. })
    ));
    export.context.owner_proofs.remove("recipe");
    assert!(matches!(
        require_facet_operation("inspect", "recipe", &[], &export.graph, &export.context),
        Err(FacetRefusal::UnresolvedOwnerContent { .. })
    ));
    export
        .graph
        .artifacts
        .iter_mut()
        .find(|a| a.id == "model")
        .unwrap()
        .identity
        .fingerprint = "0".repeat(64);
    assert!(matches!(
        validate_artifact_facet_links(&export.graph, &export.context),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert!(matches!(
        validate_owner_facet_bytes(&FacetContentType::new(FACET_GRAPH_SPEC, 1), b"{bad json"),
        Err(FacetRefusal::InvalidPayload { .. })
    ));
}

#[test]
fn current_v2_cache_refuses_omitted_version_and_changed_outcome_bytes() {
    let (outcome, _) = source();
    assert_eq!(outcome.schema_version, 2);
    assert_eq!(
        outcome
            .portable_prediction_caches
            .as_ref()
            .unwrap()
            .schema_version,
        2
    );
    let mut wrong =
        serde_json::to_value(outcome.portable_prediction_caches.as_ref().unwrap()).unwrap();
    wrong.as_object_mut().unwrap().remove("schema_version");
    assert!(matches!(
        validate_owner_facet_bytes(
            &FacetContentType::new(FACET_PREDICTION_CACHES, 2),
            wrong.to_string().as_bytes()
        ),
        Err(FacetRefusal::OwnerValidation { .. })
    ));
    assert!(serde_json::from_value::<BundlePredictionCachePayloadSet>(wrong).is_err());
    let mut changed_outcome = serde_json::to_value(&outcome).unwrap();
    changed_outcome["portable_prediction_caches"]["caches"][0]["blocks"][0]["values"][0][0] =
        json!(50420);
    assert!(TrainingOutcome::from_json(&changed_outcome.to_string()).is_err());
}

fn combined_graph() -> ArtifactFacetGraph {
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/artifact_facets/combined-manifest.json"
    ))
    .unwrap();
    serde_json::from_value(json!({"artifacts": manifest["artifacts"], "links": manifest["links"]}))
        .unwrap()
}

#[test]
fn entrypoint_roles_validate_structural_contracts() {
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/artifact_facets/combined-manifest.json"
    ))
    .unwrap();
    let entry = &manifest["entrypoints"][0];
    let graph = combined_graph();
    let contract = FacetDatasetContract {
        owner: "nirs4all-io",
        content_types: &[("nirs4all.dataset.v1", 1), ("nirs4all.dataset.v2", 2)],
    };
    let inputs: Vec<String> = serde_json::from_value(entry["input_artifacts"].clone()).unwrap();
    let resolve = |op: &str,
                   root: &str,
                   inputs: &[String],
                   req: Option<&str>,
                   graph: &ArtifactFacetGraph,
                   contract: &FacetDatasetContract<'_>| {
        resolve_facet_entrypoint("dag-ml", op, root, inputs, req, graph, contract)
    };
    assert_eq!(
        resolve(
            entry["operation"].as_str().unwrap(),
            entry["root_artifact"].as_str().unwrap(),
            &inputs,
            None,
            &graph,
            &contract
        )
        .unwrap(),
        FacetEntrypointRole::StoredPredict {
            root_id: "model".into(),
            input_ids: vec!["dataset".into()]
        }
    );
    let mut v2 = graph.clone();
    let data = v2.artifacts.iter_mut().find(|a| a.id == "dataset").unwrap();
    data.content_type = FacetContentType::new("nirs4all.dataset.v2", 2);
    assert!(resolve("predict", "model", &inputs, None, &v2, &contract).is_ok());
    for (owner, id, version) in [
        ("foreign", "nirs4all.dataset.v1", 1),
        ("dag-ml", "nirs4all.dataset.v1", 1),
        ("nirs4all-io", "nirs4all.dataset.v1", 2),
    ] {
        let mut g = graph.clone();
        let d = g.artifacts.iter_mut().find(|a| a.id == "dataset").unwrap();
        d.owner = owner.into();
        d.identity.owner = owner.into();
        d.content_type = FacetContentType::new(id, version);
        assert!(matches!(
            resolve("predict", "model", &inputs, None, &g, &contract),
            Err(FacetRefusal::Mismatch { .. })
        ));
    }
    for bad in [
        FacetDatasetContract {
            owner: "nirs4all-io",
            content_types: &[],
        },
        FacetDatasetContract {
            owner: "dag-ml",
            content_types: &[("x", 1)],
        },
    ] {
        assert!(matches!(
            resolve("predict", "model", &inputs, None, &graph, &bad),
            Err(FacetRefusal::InvalidStructure { .. })
        ));
    }
    assert!(matches!(
        resolve("predict", "model", &[], None, &graph, &contract),
        Err(FacetRefusal::UnsupportedOperation { .. })
    ));
    let mut g = graph.clone();
    let mut second = g
        .artifacts
        .iter()
        .find(|a| a.id == "dataset")
        .unwrap()
        .clone();
    second.id = "dataset2".into();
    second.storage = ArtifactFacetStorage::Embedded {
        root_member: "io/second".into(),
        member_paths: vec!["io/second".into()],
    };
    g.artifacts.push(second);
    assert!(matches!(
        resolve(
            "predict",
            "model",
            &["dataset".into(), "dataset2".into()],
            None,
            &g,
            &contract
        ),
        Err(FacetRefusal::UnsupportedOperation { .. })
    ));
    assert!(matches!(
        resolve(
            "predict",
            "model",
            &["dataset".into(), "dataset".into()],
            None,
            &g,
            &contract
        ),
        Err(FacetRefusal::InvalidStructure { .. })
    ));
    assert!(matches!(
        resolve(
            "predict",
            "model",
            &inputs,
            Some("dataset"),
            &graph,
            &contract
        ),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert!(matches!(
        resolve(
            "predict",
            "model",
            &["missing".into()],
            None,
            &graph,
            &contract
        ),
        Err(FacetRefusal::InvalidStructure { .. })
    ));
    for op in ["Predict", "predict ", "inspect", "score-inspect"] {
        assert!(matches!(
            resolve(op, "model", &[], None, &graph, &contract),
            Err(FacetRefusal::UnsupportedOperation { .. })
        ));
    }
    assert!(matches!(
        resolve_facet_entrypoint("foreign", "predict", "model", &inputs, None, &graph, &contract),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert!(matches!(
        resolve(
            "predict-external",
            "model",
            &inputs,
            None,
            &graph,
            &contract
        ),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert_eq!(
        resolve(
            "predict-external",
            "model",
            &[],
            Some("dataset"),
            &graph,
            &contract
        )
        .unwrap(),
        FacetEntrypointRole::ExternalPredict {
            root_id: "model".into(),
            schema_anchor: Some("dataset".into())
        }
    );
    assert!(resolve("predict-external", "model", &[], None, &graph, &contract).is_ok());
    assert_eq!(
        resolve(
            "calibrate-external",
            "model",
            &[],
            Some("result"),
            &graph,
            &contract
        )
        .unwrap(),
        FacetEntrypointRole::ExternalCalibrate {
            model_id: "model".into(),
            outcome_id: "result".into()
        }
    );
    assert!(matches!(
        resolve("calibrate-external", "model", &[], None, &graph, &contract),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert!(matches!(
        resolve(
            "calibrate-external",
            "model",
            &[],
            Some("dataset"),
            &graph,
            &contract
        ),
        Err(FacetRefusal::Mismatch { .. })
    ));
    assert!(matches!(
        resolve("predict", "result", &inputs, None, &graph, &contract),
        Err(FacetRefusal::Mismatch { .. })
    ));
    for id in ["model", "dataset"] {
        let mut g = graph.clone();
        g.artifacts.iter_mut().find(|a| a.id == id).unwrap().storage =
            ArtifactFacetStorage::Reference { root_sha256: None };
        let result = if id == "model" {
            resolve("predict", "model", &inputs, None, &g, &contract)
        } else {
            resolve(
                "predict-external",
                "model",
                &[],
                Some("dataset"),
                &g,
                &contract,
            )
        };
        assert!(matches!(
            result,
            Err(FacetRefusal::UnresolvedOwnerContent { .. })
        ));
    }
    let mut g = graph.clone();
    let model = g.artifacts.iter_mut().find(|a| a.id == "model").unwrap();
    model.owner = "foreign".into();
    model.identity.owner = "foreign".into();
    assert!(matches!(
        resolve("predict", "model", &inputs, None, &g, &contract),
        Err(FacetRefusal::Mismatch { .. })
    ));
}

#[path = "artifact_facets/workspace.rs"]
mod workspace;
