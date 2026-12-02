use super::*;

fn declare_shared_dataset(export: &mut ArtifactFacetExport, dataset: ArtifactFacet) {
    export.graph.links.push(ArtifactFacetLink {
        id: "shared-dataset-of-run".into(),
        owner: "dag-ml".into(),
        relation: ArtifactFacetRelation::DatasetOf,
        source_artifact: dataset.id.clone(),
        target_artifact: "run".into(),
    });
    export.graph.artifacts.push(dataset);
}

#[test]
fn separate_runs_support_score_only_and_full_exchange() {
    // Change the identity of a valid synthetic outcome while reusing its
    // effective graph, dataset bindings and numerical evidence.
    let (parent, package) = source();
    let mut second = parent.clone();
    second.run_id = RunId::new("run:workspace-second").unwrap();
    second.outcome_id = "outcome:workspace-second".into();
    for record in &mut second.lineage {
        record.run_id = second.run_id.clone();
    }
    second.outcome_fingerprint = second.compute_fingerprint().unwrap();
    second.validate().unwrap();
    assert_eq!(parent.data_identities, second.data_identities);
    let second_package = second
        .to_portable_predictor_package(
            "package:workspace-second",
            FittedArtifactMode::AllowHostSidecar,
            ArtifactLoadMode::HostSidecar,
        )
        .unwrap();
    let mut full = build_training_artifact_facets(&parent, &package).unwrap();
    let mut score_only = build_training_artifact_facets(&second, &second_package).unwrap();
    let dataset = reference("shared-dataset", ArtifactFacetKind::Dataset);
    declare_shared_dataset(&mut full, dataset.clone());
    declare_shared_dataset(&mut score_only, dataset.clone());
    assert_ne!(
        full.context.owner_proofs["run"].identity(),
        score_only.context.owner_proofs["run"].identity()
    );

    let main_recipe = &full.context.owner_proofs["recipe"];
    let mut different_encoding = main_recipe.original_bytes().to_vec();
    different_encoding.push(b'\n');
    let recipe = proof(FACET_GRAPH_SPEC, 1, &different_encoding);
    assert_eq!(main_recipe.identity(), recipe.identity());
    assert_ne!(main_recipe.raw_sha256(), recipe.raw_sha256());
    replace_proof(&mut score_only, "recipe", recipe);
    let authored_dsl =
        br#"{"id":"dsl:workspace","steps":[{"kind":"model","id":"model:m","operator":{"type":"Ridge"}}]}"#;
    let dsl: PipelineDslSpec = serde_json::from_slice(authored_dsl).unwrap();
    assert_eq!(dsl.id, "dsl:workspace");
    assert!(
        validate_owner_facet_bytes(&FacetContentType::new(FACET_GRAPH_SPEC, 1), authored_dsl)
            .is_err()
    );
    assert!(full
        .graph
        .artifacts
        .iter()
        .filter(|artifact| artifact.kind == ArtifactFacetKind::Recipe)
        .all(|artifact| artifact.content_type.id == FACET_GRAPH_SPEC));

    score_only.graph.artifacts.retain(|artifact| {
        matches!(
            artifact.id.as_str(),
            "recipe" | "shared-dataset" | "run" | "score"
        )
    });
    score_only.graph.links.retain(|link| {
        link.target_artifact == "run"
            && matches!(
                link.source_artifact.as_str(),
                "recipe" | "shared-dataset" | "score"
            )
    });
    let recipe = score_only
        .graph
        .artifacts
        .iter_mut()
        .find(|facet| facet.id == "recipe")
        .unwrap();
    recipe.storage = ArtifactFacetStorage::Reference {
        root_sha256: Some(
            score_only.context.owner_proofs["recipe"]
                .raw_sha256()
                .into(),
        ),
    };
    score_only
        .context
        .owner_proofs
        .retain(|id, _| id == "score");
    score_only
        .members
        .retain(|path, _| path == "dagml/score.json");

    let full_report = full.validate().unwrap();
    let score_report = score_only.validate().unwrap();
    for (export, report) in [(&full, full_report), (&score_only, score_report)] {
        assert!(export.graph.artifacts.contains(&dataset));
        assert_eq!(
            report
                .iter()
                .find(|link| link.link_id == "shared-dataset-of-run")
                .unwrap()
                .verdict
                .status,
            FacetSemanticStatus::Unverified
        );
    }
    for id in ["model", "prediction"] {
        assert!(full.context.owner_proofs.contains_key(id));
        assert!(!score_only
            .graph
            .artifacts
            .iter()
            .any(|facet| facet.id == id));
    }
    require_facet_operation(
        "score-inspect",
        "score",
        &[],
        &score_only.graph,
        &score_only.context,
    )
    .unwrap();
    assert!(matches!(
        require_facet_operation("inspect", "recipe", &[], &score_only.graph, &score_only.context),
        Err(FacetRefusal::UnresolvedOwnerContent { artifact_id }) if artifact_id == "recipe"
    ));
    assert!(matches!(
        require_facet_operation("predict", "score", &[], &score_only.graph, &score_only.context),
        Err(FacetRefusal::UnsupportedOperation { operation }) if operation == "predict"
    ));
    let dataset_contract = FacetDatasetContract {
        owner: &dataset.owner,
        content_types: &[(
            dataset.content_type.id.as_str(),
            dataset.content_type.version,
        )],
    };
    assert!(matches!(
        resolve_facet_entrypoint(
            "dag-ml",
            "predict",
            "score",
            &[],
            None,
            &score_only.graph,
            &dataset_contract,
        ),
        Err(FacetRefusal::Mismatch { .. })
    ));

    // The alternate encoding has the same semantic identity. Resolving a
    // raw-pinned reference still requires the exact declared bytes.
    score_only
        .context
        .external_bytes
        .insert("recipe".into(), main_recipe.original_bytes().to_vec());
    assert!(matches!(
        score_only.validate(),
        Err(FacetRefusal::Mismatch { .. })
    ));
    score_only
        .context
        .external_bytes
        .insert("recipe".into(), different_encoding);
    score_only.validate().unwrap();
}
