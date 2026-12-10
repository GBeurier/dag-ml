//! A model-free initial full refit: one chart runs a terminal procedure on its
//! raw named input. The package binds target-free input identities and must
//! not publish fitted state or training identities.

use std::collections::BTreeMap;

use dag_ml_core::*;

const FIXTURE: &str =
    include_str!("../../../examples/fixtures/training/initial_full_refit_procedure_record.v1.json");

fn fixture() -> serde_json::Value {
    serde_json::from_str(FIXTURE).unwrap()
}

fn package(value: &serde_json::Value) -> std::result::Result<InitialFullRefitPackage, String> {
    let package: InitialFullRefitPackage =
        serde_json::from_value(value.clone()).map_err(|error| error.to_string())?;
    package.validate().map_err(|error| error.to_string())?;
    Ok(package)
}

fn refused(value: &serde_json::Value, needle: &str) {
    let message = package(value).unwrap_err();
    assert!(message.contains(needle), "{message}");
}

#[test]
fn procedure_only_package_binds_input_identities_without_fitted_state() {
    let fixture = fixture();
    let chart = &fixture["procedure_only"]["package"];
    let accepted = package(chart).unwrap();
    assert!(is_procedure_only_plan(&accepted.effective_plan).unwrap());
    assert!(accepted.artifacts.is_empty() && accepted.outputs.is_empty());
    assert!(accepted.data_identities.is_empty());
    assert_eq!(accepted.input_data_identities.len(), 1);
    assert_eq!(
        accepted.input_data_identities[0].target_content_fingerprint,
        None
    );

    // The model package keeps strict training identities and fitted state.
    let model = package(&fixture["package"]).unwrap();
    assert!(!is_procedure_only_plan(&model.effective_plan).unwrap());
    assert!(model.input_data_identities.is_empty());

    let mut stateful = chart.clone();
    stateful["artifacts"] = fixture["package"]["artifacts"].clone();
    refused(&stateful, "publishes no fitted state");

    let mut payload = chart.clone();
    payload["raw_artifact_payloads"] = fixture["package"]["raw_artifact_payloads"].clone();
    refused(&payload, "publishes no fitted state");

    let mut uncovered = chart.clone();
    uncovered["input_data_identities"] = serde_json::json!([]);
    refused(&uncovered, "do not exactly cover plan bindings");

    let mut claimed_target = chart.clone();
    claimed_target["input_data_identities"][0]["target_content_fingerprint"] =
        serde_json::json!("d".repeat(64));
    assert!(package(&claimed_target).is_err());

    // A model plan cannot drop its target proof by recording input identities.
    let mut model_inputs = fixture["package"].clone();
    model_inputs["input_data_identities"] = chart["input_data_identities"].clone();
    refused(&model_inputs, "only a procedure-only initial full refit");
}

#[test]
fn procedure_only_package_refuses_a_chart_procedure_without_its_raw_binding() {
    let fixture = fixture();
    let mut unbound = fixture["procedure_only"]["package"].clone();
    let plan = &mut unbound["effective_plan"];
    plan["node_plans"]["chart:diagnostic"]["data_bindings"] = serde_json::json!([]);
    plan["campaign"]["data_bindings"] = serde_json::json!({});
    // The results-only classifier refuses on its own, without plan validation;
    // the re-fingerprinted package forgery is covered by the owner unit test.
    let plan: ExecutionPlan = serde_json::from_value(unbound["effective_plan"].clone()).unwrap();
    let error = is_procedure_only_plan(&plan).unwrap_err().to_string();
    assert!(
        error.contains("chart procedure observes raw input only"),
        "{error}"
    );
}

#[test]
fn procedure_reference_package_records_its_reference_apart_from_training_rows() {
    let fixture = fixture();
    let section = &fixture["procedure_reference"];
    let accepted = package(&section["package"]).unwrap();
    assert!(is_procedure_only_plan(&accepted.effective_plan).unwrap());
    assert_eq!(accepted.input_data_identities.len(), 2);
    assert_eq!(accepted.procedure_references.len(), 1);
    let reference = &accepted.procedure_references[0];
    assert_eq!(reference.requirement_key, "chart:diagnostic.x_reference");
    assert!(reference
        .sample_ids
        .iter()
        .all(|sample| !accepted.training_sample_ids.contains(sample)));

    let record = serde_json::to_string(&section["record"]).unwrap();
    let package_json = serde_json::to_string(&section["package"]).unwrap();
    let reproduction = serde_json::to_string(&section["reproduction"]).unwrap();
    validate_initial_refit_procedure_record_json(&record, Some(&package_json), Some(&reproduction))
        .unwrap();
    let reordered =
        serde_json::to_string(&section["reference_rows_reordered_fully_refingerprinted"]).unwrap();
    let error = validate_initial_refit_procedure_record_json(&reordered, Some(&package_json), None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("differs from its package"), "{error}");

    // A package cannot drop its recorded reference or substitute a row of it.
    let mut dropped = section["package"].clone();
    dropped["procedure_references"] = serde_json::json!([]);
    refused(&dropped, "do not exactly cover the role inputs");
    let mut substituted = section["package"].clone();
    substituted["procedure_references"][0]["sample_ids"][0] =
        section["package"]["training_sample_ids"][0].clone();
    refused(&substituted, "rows differ from its relations");
    // An X-only package cannot claim a reference.
    let mut claimed = fixture["procedure_only"]["package"].clone();
    claimed["procedure_references"] = section["package"]["procedure_references"].clone();
    refused(&claimed, "do not exactly cover the role inputs");
}

const CHART_RECIPE: &str =
    include_str!("../../../examples/fixtures/training/explicit_phase_chart_recipe.v1.json");

struct ChartRecipe {
    dsl: PipelineDslSpec,
    envelope: ExternalDataPlanEnvelope,
    registry: ControllerRegistry,
    ids: Vec<SampleId>,
}

fn chart_recipe() -> ChartRecipe {
    let fixture: serde_json::Value = serde_json::from_str(CHART_RECIPE).unwrap();
    let mut registry = ControllerRegistry::new();
    for manifest in
        serde_json::from_value::<Vec<ControllerManifest>>(fixture["controller_manifests"].clone())
            .unwrap()
    {
        registry.register(manifest).unwrap();
    }
    ChartRecipe {
        dsl: parse_pipeline_dsl_json(fixture["dsl_json"].as_str().unwrap().as_bytes()).unwrap(),
        envelope: serde_json::from_value(fixture["envelope"].clone()).unwrap(),
        registry,
        ids: serde_json::from_value(fixture["training_sample_ids"].clone()).unwrap(),
    }
}

#[test]
fn explicit_phase_plan_keeps_typed_recipe_numbers_and_training_order() {
    let recipe = chart_recipe();
    let plan = build_explicit_phase_plan(
        &recipe.dsl,
        &recipe.envelope,
        &recipe.registry,
        Phase::Refit,
        Some(&recipe.ids),
    )
    .unwrap();
    assert_eq!(
        plan.id.as_str(),
        "plan:dsl:fixture.explicit-phase-chart:REFIT"
    );
    assert_eq!(plan.variants.len(), 1);
    assert!(plan.fold_set.is_none());
    assert!(is_procedure_only_plan(&plan).unwrap());
    assert_eq!(
        plan.campaign.metadata["explicit_training_sample_ids"],
        serde_json::json!(["sample:a", "sample:b", "sample:c"])
    );
    // The integer-valued doubles keep their typing (and the signed zero its sign)
    // in the plan text, so the canonical recipe identity is host independent.
    let text = serde_json::to_string(&plan).unwrap();
    assert!(
        text.contains(r#""probabilities":[0.1,0.0,1.0,-0.0]"#),
        "{text}"
    );

    let predict = build_explicit_phase_plan(
        &recipe.dsl,
        &recipe.envelope,
        &recipe.registry,
        Phase::Predict,
        None,
    );
    // A training envelope is not a terminal PREDICT cohort.
    assert!(predict.is_err());
}

#[test]
fn explicit_phase_plan_refuses_an_unsupported_phase_or_training_ids() {
    let recipe = chart_recipe();
    let refused = |phase, ids: Option<&[SampleId]>, needle: &str| {
        let error =
            build_explicit_phase_plan(&recipe.dsl, &recipe.envelope, &recipe.registry, phase, ids)
                .unwrap_err()
                .to_string();
        assert!(error.contains(needle), "{error}");
    };
    refused(Phase::FitCv, Some(&recipe.ids), "must be REFIT or PREDICT");
    refused(
        Phase::Refit,
        None,
        "REFIT requires explicit training_sample_ids",
    );
    refused(
        Phase::Predict,
        Some(&recipe.ids),
        "PREDICT must not supply training_sample_ids",
    );
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    format!("{:x}", sha2::Sha256::digest(bytes))
}

/// The results-only archive facets Core seals: the record is the `result`, the
/// four recipe parts are `recipe` facets linked `recipe_of` it, and the raw
/// input is a reference linked `dataset_of` it.
fn results_archive(
    members: &BTreeMap<&str, Vec<u8>>,
    record_fingerprint: &str,
) -> serde_json::Value {
    let mut artifacts = Vec::new();
    let mut links = Vec::new();
    for content in PROCEDURE_RESULTS_CONTENT_TYPES {
        let bytes = &members[content.member];
        let fingerprint = if content.kind == ArtifactFacetKind::Result {
            record_fingerprint.to_string()
        } else {
            sha256_hex(bytes)
        };
        let path = format!("dagml/{}.json", content.member);
        artifacts.push(serde_json::json!({
            "id": content.member, "kind": content.kind, "owner": "dag-ml",
            "content_type": {"id": content.id, "version": content.version},
            "identity": {"owner": "dag-ml", "schema": content.id, "schema_version": content.version,
                "fingerprint_profile": content.fingerprint_profile, "fingerprint": fingerprint},
            "storage": {"kind": "embedded", "root_member": path, "member_paths": [path]},
            "requirements": null,
        }));
        if content.kind == ArtifactFacetKind::Recipe {
            links.push(serde_json::json!({"id": format!("link:{}", content.member), "owner": "dag-ml",
                "relation": "recipe_of", "source_artifact": content.member, "target_artifact": "record"}));
        }
    }
    let raw = "a".repeat(64);
    artifacts.push(serde_json::json!({
        "id": "input.x", "kind": "dataset", "owner": "nirs4all-methods",
        "content_type": {"id": "nirs4all-methods.pipeline-qualification.dataset", "version": 1},
        "identity": {"owner": "nirs4all-methods", "schema": "nirs4all-methods.pipeline-qualification.dataset",
            "schema_version": 1, "fingerprint_profile": "sha256.raw.v1", "fingerprint": raw},
        "storage": {"kind": "reference", "root_sha256": raw}, "requirements": null,
    }));
    links.push(
        serde_json::json!({"id": "link:input.x", "owner": "dag-ml", "relation": "dataset_of",
        "source_artifact": "input.x", "target_artifact": "record"}),
    );
    serde_json::json!({"artifacts": artifacts, "links": links})
}

#[test]
fn results_only_archive_declares_recipe_parts_of_its_record_without_facet_proof() {
    let fixture = fixture();
    let recipe: serde_json::Value = serde_json::from_str(CHART_RECIPE).unwrap();
    let record_json = serde_json::to_string(&fixture["procedure_only"]["record"]).unwrap();
    let record = validate_initial_refit_procedure_record_json(&record_json, None, None).unwrap();
    let members = BTreeMap::from([
        ("record", record_json.into_bytes()),
        (
            "dsl",
            recipe["dsl_json"].as_str().unwrap().as_bytes().to_vec(),
        ),
        (
            "controller_manifests",
            serde_json::to_vec(&recipe["controller_manifests"]).unwrap(),
        ),
        (
            "training_envelope",
            serde_json::to_vec(&recipe["envelope"]).unwrap(),
        ),
        (
            "training_sample_ids",
            serde_json::to_vec(&recipe["training_sample_ids"]).unwrap(),
        ),
    ]);
    assert_eq!(
        PROCEDURE_RESULTS_CONTENT_TYPES.map(|content| (
            content.member,
            content.id,
            content.version
        )),
        [
            ("record", "dagml.initial_refit_procedure_record", 1),
            ("dsl", "dagml.pipeline_dsl", 1),
            ("controller_manifests", "dagml.controller_manifests", 1),
            ("training_envelope", "dagml.external_data_plan_envelope", 1),
            ("training_sample_ids", "dagml.training_sample_ids", 1),
        ]
    );
    // Readable, not executable: the facet layer holds no proof for these
    // contents, so they stay opaque and admit no operation.
    for content in PROCEDURE_RESULTS_CONTENT_TYPES {
        let declared = FacetContentType::new(content.id, content.version);
        assert!(
            validate_owner_facet_bytes(&declared, &members[content.member])
                .unwrap()
                .is_none()
        );
    }

    let graph = results_archive(&members, &record.record_fingerprint);
    ArtifactFacetGraph::from_json(&graph.to_string()).unwrap();

    // A recipe part stored as an `attachment` cannot be `recipe_of` the record,
    // nor can the record be stored as an attachment.
    for (index, member) in [
        (1, "dsl"),
        (2, "controller_manifests"),
        (3, "training_envelope"),
        (4, "training_sample_ids"),
        (0, "record"),
    ] {
        let mut relabeled = graph.clone();
        relabeled["artifacts"][index]["kind"] = serde_json::json!("attachment");
        let error = ArtifactFacetGraph::from_json(&relabeled.to_string())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("invalid relation direction"),
            "{member}: {error}"
        );
    }
}
