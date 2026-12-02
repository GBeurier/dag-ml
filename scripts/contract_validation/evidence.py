"""Validate conformance manifests, artifact digests, and research provenance."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .common import (
    ContractError,
    canonical_json_sha256,
    normalize_schema,
    require,
    require_identifier,
    require_non_empty_string,
    require_sha256,
)
from .paths import (
    CONFORMANCE_PACK_ID,
    D8_CONFORMANCE_SCENARIOS,
    EXPECTED_PARITY_TOLERANCE_PROFILES,
    OPENLINEAGE_FACETS_SCHEMA_REL,
    PARITY_ORACLE_ID,
    REQUIRED_PARITY_CASE_IDS,
    RESEARCH_PROVENANCE_PROFILE_ID,
    SHARED_FOLD_SET_FINGERPRINT,
)
from parity.schema_dependencies import (
    SchemaDependencyError,
    missing_schema_dependencies,
)


def validate_digest_record(
    record: Any,
    expected_sha256: str,
    expected_kind: str | None,
    expected_schema_version: int | None,
    label: str,
) -> None:
    require(isinstance(record, dict), f"{label} must be an object")
    if expected_kind is not None:
        require(
            record.get("kind") == expected_kind, f"{label}.kind must be {expected_kind}"
        )
    if expected_schema_version is not None:
        require(
            record.get("schema_version") == expected_schema_version,
            f"{label}.schema_version must be {expected_schema_version}",
        )
    digest = record.get("normalized_sha256", record.get("canonical_json_sha256"))
    require_sha256(digest, f"{label} digest")
    require(digest == expected_sha256, f"{label} digest does not match local artifact")


def validate_d8_conformance_scenarios(
    scenarios: Any,
    fixtures: dict[str, Any],
    label: str,
) -> None:
    require(
        isinstance(scenarios, dict), f"{label} conformance scenarios must be an object"
    )
    fixture_ids = set(fixtures.keys())
    for scenario_id in D8_CONFORMANCE_SCENARIOS:
        scenario = scenarios.get(scenario_id)
        require(isinstance(scenario, dict), f"{label} scenario `{scenario_id}` missing")
        polarity = scenario.get("polarity")
        require(
            polarity in {"positive", "negative"},
            f"{label} scenario `{scenario_id}` polarity invalid",
        )
        for field in ("surfaces", "assertions", "test_refs"):
            values = scenario.get(field)
            require(
                isinstance(values, list) and values,
                f"{label} scenario `{scenario_id}` {field} must be a non-empty list",
            )
            for index, value in enumerate(values):
                require_non_empty_string(
                    value, f"{label} scenario `{scenario_id}` {field}[{index}]"
                )
        fixture_refs = scenario.get("fixtures", [])
        require(
            isinstance(fixture_refs, list),
            f"{label} scenario `{scenario_id}` fixtures must be a list",
        )
        for index, fixture_ref in enumerate(fixture_refs):
            require_non_empty_string(
                fixture_ref,
                f"{label} scenario `{scenario_id}` fixtures[{index}]",
            )
            require(
                fixture_ref in fixture_ids,
                f"{label} scenario `{scenario_id}` references unknown fixture `{fixture_ref}`",
            )


def validate_conformance_pack(
    pack: Any,
    schema: Any,
    feature_fusion_schema: Any,
    branch_view_schema: Any,
    fitted_adapter_schema: Any,
    data_output_provenance_schema: Any,
    parity_oracle: Any,
    representation_registry: Any,
    fixture: Any,
    multisource_fixture: Any,
    feature_fusion_fixture: Any,
    model_input_spec_fixture: Any,
    data_output_provenance_fixture: Any,
    oof_success_fixture: Any,
    oof_train_refusal_fixture: Any,
    header: str,
    label: str,
) -> None:
    require(isinstance(pack, dict), f"{label} conformance pack must be a JSON object")
    require(
        pack.get("schema_version") == 1,
        f"{label} conformance pack schema_version must be 1",
    )
    require(
        pack.get("pack_id") == CONFORMANCE_PACK_ID,
        f"{label} conformance pack id mismatch",
    )

    contracts = pack.get("contracts")
    require(
        isinstance(contracts, dict),
        f"{label} conformance pack contracts must be an object",
    )
    validate_digest_record(
        contracts.get("coordinator_data_plan_envelope.v1"),
        canonical_json_sha256(normalize_schema(schema)),
        "json_schema",
        1,
        f"{label} coordinator envelope contract",
    )
    validate_digest_record(
        contracts.get("feature_fusion_selector.v1"),
        canonical_json_sha256(normalize_schema(feature_fusion_schema)),
        "json_schema",
        1,
        f"{label} feature fusion selector contract",
    )
    validate_digest_record(
        contracts.get("coordinator_branch_view.v1"),
        canonical_json_sha256(normalize_schema(branch_view_schema)),
        "json_schema",
        1,
        f"{label} coordinator branch view contract",
    )
    validate_digest_record(
        contracts.get("fitted_adapter_ref.v1"),
        canonical_json_sha256(normalize_schema(fitted_adapter_schema)),
        "json_schema",
        1,
        f"{label} fitted adapter ref contract",
    )
    validate_digest_record(
        contracts.get("data_output_provenance.v1"),
        canonical_json_sha256(normalize_schema(data_output_provenance_schema)),
        "json_schema",
        1,
        f"{label} data output provenance contract",
    )
    validate_digest_record(
        contracts.get("parity_oracle.v1"),
        canonical_json_sha256(parity_oracle),
        "parity_oracle_manifest",
        1,
        f"{label} parity oracle contract",
    )
    validate_digest_record(
        contracts.get("representation_registry.v1"),
        canonical_json_sha256(representation_registry),
        "representation_registry_manifest",
        1,
        f"{label} representation registry contract",
    )

    fixtures = pack.get("fixtures")
    require(
        isinstance(fixtures, dict),
        f"{label} conformance pack fixtures must be an object",
    )
    coordinator_fixture = fixtures.get("coordinator_data_plan_envelope_nir.v1")
    validate_digest_record(
        coordinator_fixture,
        canonical_json_sha256(fixture),
        None,
        None,
        f"{label} coordinator envelope fixture",
    )
    require(
        coordinator_fixture.get("contract") == "coordinator_data_plan_envelope.v1",
        f"{label} coordinator fixture must reference coordinator contract",
    )
    multisource_record = fixtures.get(
        "coordinator_data_plan_envelope_multisource_repetitions.v1"
    )
    validate_digest_record(
        multisource_record,
        canonical_json_sha256(multisource_fixture),
        None,
        None,
        f"{label} multisource coordinator envelope fixture",
    )
    require(
        multisource_record.get("contract") == "coordinator_data_plan_envelope.v1",
        f"{label} multisource fixture must reference coordinator contract",
    )
    fusion_fixture = fixtures.get("feature_fusion_selector_nir_chem.v1")
    validate_digest_record(
        fusion_fixture,
        canonical_json_sha256(feature_fusion_fixture),
        None,
        None,
        f"{label} feature fusion fixture",
    )
    require(
        fusion_fixture.get("contract") == "feature_fusion_selector.v1",
        f"{label} feature fusion fixture must reference feature fusion contract",
    )
    model_input_record = fixtures.get("model_input_spec_tabular_regressor.v1")
    validate_digest_record(
        model_input_record,
        canonical_json_sha256(model_input_spec_fixture),
        None,
        None,
        f"{label} model input spec fixture",
    )
    require(
        model_input_record.get("contract") == "model_input_spec.v1",
        f"{label} model input fixture must reference model input contract",
    )
    provenance_fixture = fixtures.get("data_output_provenance_augmented_view.v1")
    validate_digest_record(
        provenance_fixture,
        canonical_json_sha256(data_output_provenance_fixture),
        None,
        None,
        f"{label} data output provenance fixture",
    )
    require(
        provenance_fixture.get("contract") == "data_output_provenance.v1",
        f"{label} data output provenance fixture must reference provenance contract",
    )
    oof_success_record = fixtures.get("oof_uc6_success_predictions.v1")
    validate_digest_record(
        oof_success_record,
        canonical_json_sha256(oof_success_fixture),
        None,
        None,
        f"{label} OOF success fixture",
    )
    require(
        oof_success_record.get("contract") == "oof_campaign_fixture.v1",
        f"{label} OOF success fixture must reference OOF campaign fixture contract",
    )
    oof_refusal_record = fixtures.get("oof_uc11_train_prediction_refusal.v1")
    validate_digest_record(
        oof_refusal_record,
        canonical_json_sha256(oof_train_refusal_fixture),
        None,
        None,
        f"{label} OOF train-refusal fixture",
    )
    require(
        oof_refusal_record.get("contract") == "oof_campaign_fixture.v1",
        f"{label} OOF train-refusal fixture must reference OOF campaign fixture contract",
    )

    validate_d8_conformance_scenarios(
        pack.get("scenarios"),
        fixtures,
        label,
    )

    c_abi = pack.get("c_abi")
    require(
        isinstance(c_abi, dict), f"{label} conformance pack c_abi must be an object"
    )
    require(
        c_abi.get("data_provider_vtable_abi_version") == 2,
        f"{label} provider ABI version must be 2",
    )
    callbacks = c_abi.get("required_provider_callbacks")
    require(isinstance(callbacks, list), f"{label} required callbacks must be a list")
    for callback in (
        "materialize",
        "make_view",
        "view_identity",
        "target_arrow",
        "feature_arrow",
        "release",
        "destroy",
    ):
        require(
            callback in callbacks, f"{label} conformance pack must require `{callback}`"
        )
        require(callback in header, f"{label} header must expose `{callback}`")
    data_symbols = c_abi.get("required_dag_ml_data_symbols")
    require(
        isinstance(data_symbols, list), f"{label} dag-ml-data symbols must be a list"
    )
    if "DagMlDataTensorF64" in header:
        require(
            c_abi.get("data_tensor_f64_abi_version") == 1,
            f"{label} f64 tensor ABI version must be 1",
        )
        for symbol in data_symbols:
            require_non_empty_string(symbol, f"{label} dag-ml-data symbol")
            require(symbol in header, f"{label} header must expose `{symbol}`")
    if "DagMlDataBorrowedTensorView" in header:
        require(
            c_abi.get("data_borrowed_tensor_view_abi_version") == 1,
            f"{label} borrowed tensor view ABI version must be 1",
        )
    if "DagMlDataOwnedTensor" in header:
        require(
            c_abi.get("data_owned_tensor_abi_version") == 1,
            f"{label} owned tensor ABI version must be 1",
        )

    cross_repo = pack.get("cross_repo_conformance")
    require(
        isinstance(cross_repo, dict),
        f"{label} cross_repo_conformance must be an object",
    )
    required_tests = cross_repo.get("required_when_sibling_checkout_present")
    require(
        isinstance(required_tests, list), f"{label} cross-repo tests must be a list"
    )
    for test_id in (
        "contracts.schema_and_fixture_equivalence",
        "headers.include_order",
        "provider.f64_predict_replay",
        "fold_set.fingerprint_parity",
        "representation_registry.parity",
        "model_input_spec.fixture_equivalence",
    ):
        require(
            test_id in required_tests,
            f"{label} conformance pack must require `{test_id}`",
        )


def validate_parity_oracle_manifest(
    oracle: Any,
    roots_by_repo: dict[str, Path],
    label: str,
) -> None:
    require(isinstance(oracle, dict), f"{label} parity oracle must be a JSON object")
    require(
        oracle.get("schema_version") == 1,
        f"{label} parity oracle schema_version must be 1",
    )
    require(
        oracle.get("oracle_id") == PARITY_ORACLE_ID,
        f"{label} parity oracle id mismatch",
    )
    require(
        oracle.get("status") == "producer_handoff",
        f"{label} parity oracle status mismatch",
    )

    consumer_ledger = oracle.get("consumer_ledger")
    require(
        isinstance(consumer_ledger, dict),
        f"{label} parity oracle ledger must be an object",
    )
    require(
        consumer_ledger.get("repo") == "nirs4all",
        f"{label} parity oracle ledger must point to nirs4all",
    )
    require(
        consumer_ledger.get("path") == "docs/compatibility.md",
        f"{label} parity oracle ledger path mismatch",
    )
    require(
        consumer_ledger.get("required_before_bridge") is True,
        f"{label} parity oracle ledger must be required before bridge wiring",
    )

    shared = oracle.get("shared")
    require(
        isinstance(shared, dict),
        f"{label} parity oracle shared block must be an object",
    )
    require(
        shared.get("fold_set_fixture_fingerprint") == SHARED_FOLD_SET_FINGERPRINT,
        f"{label} parity oracle shared fold-set fingerprint drifted",
    )

    tolerance_profiles = oracle.get("tolerance_profiles")
    require(
        isinstance(tolerance_profiles, list) and tolerance_profiles,
        f"{label} parity oracle must declare tolerance profiles",
    )
    profile_ids: set[str] = set()
    profiles_by_id: dict[str, dict[str, Any]] = {}
    for index, profile in enumerate(tolerance_profiles):
        profile_label = f"{label} parity oracle tolerance_profiles[{index}]"
        require(isinstance(profile, dict), f"{profile_label} must be an object")
        require_identifier(profile.get("profile_id"), f"{profile_label}.profile_id")
        require_non_empty_string(profile.get("metric"), f"{profile_label}.metric")
        require_non_empty_string(profile.get("owner"), f"{profile_label}.owner")
        require(
            isinstance(profile.get("absolute_tolerance"), (int, float)),
            f"{profile_label}.absolute_tolerance must be numeric",
        )
        require(
            isinstance(profile.get("relative_tolerance"), (int, float)),
            f"{profile_label}.relative_tolerance must be numeric",
        )
        require(
            profile["profile_id"] not in profile_ids,
            f"{profile_label}.profile_id is duplicated",
        )
        profile_ids.add(profile["profile_id"])
        profiles_by_id[profile["profile_id"]] = profile
    require(
        profile_ids == set(EXPECTED_PARITY_TOLERANCE_PROFILES),
        f"{label} parity oracle tolerance profile set changed",
    )
    for profile_id, expected_profile in EXPECTED_PARITY_TOLERANCE_PROFILES.items():
        profile = profiles_by_id[profile_id]
        for field, expected_value in expected_profile.items():
            require(
                profile.get(field) == expected_value,
                f"{label} parity oracle tolerance profile `{profile_id}` {field} drifted",
            )

    required_case_ids = oracle.get("required_case_ids")
    require(
        isinstance(required_case_ids, list),
        f"{label} parity oracle required_case_ids must be a list",
    )
    require(
        set(required_case_ids) == REQUIRED_PARITY_CASE_IDS,
        f"{label} parity oracle required_case_ids changed",
    )

    cases = oracle.get("cases")
    require(
        isinstance(cases, list) and cases,
        f"{label} parity oracle cases must be non-empty",
    )
    case_ids: set[str] = set()
    for index, case in enumerate(cases):
        case_label = f"{label} parity oracle cases[{index}]"
        require(isinstance(case, dict), f"{case_label} must be an object")
        require_identifier(case.get("case_id"), f"{case_label}.case_id")
        require(case["case_id"] not in case_ids, f"{case_label}.case_id is duplicated")
        case_ids.add(case["case_id"])
        for field in ("ledger_topics", "fixtures", "gates", "invariants"):
            require(
                isinstance(case.get(field), list) and case[field],
                f"{case_label}.{field} must be a non-empty list",
            )
        for topic_index, topic in enumerate(case["ledger_topics"]):
            require_non_empty_string(
                topic, f"{case_label}.ledger_topics[{topic_index}]"
            )
        for invariant_index, invariant in enumerate(case["invariants"]):
            require_non_empty_string(
                invariant, f"{case_label}.invariants[{invariant_index}]"
            )
        for fixture_index, fixture in enumerate(case["fixtures"]):
            fixture_label = f"{case_label}.fixtures[{fixture_index}]"
            require(isinstance(fixture, dict), f"{fixture_label} must be an object")
            repo = fixture.get("repo")
            require(
                repo in {"dag-ml", "dag-ml-data"}, f"{fixture_label}.repo is invalid"
            )
            require_non_empty_string(fixture.get("path"), f"{fixture_label}.path")
            require_non_empty_string(fixture.get("kind"), f"{fixture_label}.kind")
            root = roots_by_repo.get(repo)
            if root is not None:
                require(
                    (root / fixture["path"]).is_file(),
                    f"{fixture_label} path is missing",
                )
        for gate_index, gate in enumerate(case["gates"]):
            gate_label = f"{case_label}.gates[{gate_index}]"
            require(isinstance(gate, dict), f"{gate_label} must be an object")
            require(
                gate.get("repo") in {"dag-ml", "dag-ml-data"},
                f"{gate_label}.repo is invalid",
            )
            require_non_empty_string(gate.get("command"), f"{gate_label}.command")
            require_non_empty_string(gate.get("proves"), f"{gate_label}.proves")
    require(
        case_ids == REQUIRED_PARITY_CASE_IDS, f"{label} parity oracle case set changed"
    )


def validate_research_provenance_profile(
    profile: Any,
    openlineage_facets_schema: Any,
    label: str,
) -> None:
    require(
        isinstance(profile, dict),
        f"{label} research provenance profile must be an object",
    )
    require(
        profile.get("schema_version") == 1,
        f"{label} research provenance profile schema_version must be 1",
    )
    require(
        profile.get("profile_id") == RESEARCH_PROVENANCE_PROFILE_ID,
        f"{label} research provenance profile id mismatch",
    )

    package = profile.get("package")
    require(isinstance(package, dict), f"{label} profile package must be an object")
    required_files = package.get("required_files")
    require(
        isinstance(required_files, list),
        f"{label} profile required_files must be a list",
    )
    required_by_path = {}
    for index, record in enumerate(required_files):
        record_label = f"{label} profile required_files[{index}]"
        require(isinstance(record, dict), f"{record_label} must be an object")
        path = record.get("path")
        require_non_empty_string(path, f"{record_label}.path")
        require(
            path not in required_by_path,
            f"{label} profile duplicates required path `{path}`",
        )
        require_non_empty_string(record.get("kind"), f"{record_label}.kind")
        require(
            isinstance(record.get("checksum_in_ro_crate"), bool),
            f"{record_label}.checksum_in_ro_crate must be boolean",
        )
        required_by_path[path] = record
    for path in (
        "execution_plan.json",
        "execution_bundle.json",
        "lineage_records.json",
        "lineage.prov.jsonld",
        "ro-crate-metadata.json",
    ):
        require(path in required_by_path, f"{label} profile must require `{path}`")
    require(
        required_by_path["ro-crate-metadata.json"].get("checksum_in_ro_crate") is False,
        f"{label} profile must not require RO-Crate metadata to checksum itself",
    )
    for path, record in required_by_path.items():
        if path != "ro-crate-metadata.json":
            require(
                record.get("checksum_in_ro_crate") is True,
                f"{label} profile must require checksum for `{path}`",
            )

    optional_files = package.get("optional_files")
    require(
        isinstance(optional_files, list),
        f"{label} profile optional_files must be a list",
    )
    optional_kinds = set()
    for index, record in enumerate(optional_files):
        record_label = f"{label} profile optional_files[{index}]"
        require(isinstance(record, dict), f"{record_label} must be an object")
        require_non_empty_string(record.get("kind"), f"{record_label}.kind")
        optional_kinds.add(record["kind"])
        require(
            isinstance(record.get("checksum_in_ro_crate"), bool),
            f"{record_label}.checksum_in_ro_crate must be boolean",
        )
        require(
            "path" in record or "path_pattern" in record,
            f"{record_label} must declare path or path_pattern",
        )
        if "path_pattern" in record:
            require_non_empty_string(
                record["path_pattern"], f"{record_label}.path_pattern"
            )
            try:
                re.compile(record["path_pattern"])
            except re.error as exc:
                raise ContractError(
                    f"{record_label}.path_pattern is invalid: {exc}"
                ) from exc
    for kind in (
        "dagml.prediction_cache_manifest",
        "dagml.artifact_manifest",
        "dagml.external_data_plan_envelope",
    ):
        require(
            kind in optional_kinds,
            f"{label} profile must include optional kind `{kind}`",
        )

    ro_crate = profile.get("ro_crate")
    require(isinstance(ro_crate, dict), f"{label} profile ro_crate must be an object")
    require(
        ro_crate.get("metadata_file") == "ro-crate-metadata.json",
        f"{label} profile RO-Crate metadata file mismatch",
    )
    require(
        ro_crate.get("root_dataset_id") == "./",
        f"{label} profile RO-Crate root id must be ./",
    )
    require(
        ro_crate.get("workflow_type") == "ComputationalWorkflow",
        f"{label} profile must require ComputationalWorkflow",
    )
    required_properties = ro_crate.get("required_file_properties")
    require(
        isinstance(required_properties, list),
        f"{label} profile RO-Crate required_file_properties must be a list",
    )
    for field in ("sha256", "dagml:sha256", "contentSize", "encodingFormat"):
        require(
            field in required_properties,
            f"{label} profile RO-Crate must require `{field}`",
        )
    require(
        ro_crate.get("required_json_encoding") == "application/json",
        f"{label} profile must require application/json encoding",
    )

    prov_jsonld = profile.get("prov_jsonld")
    require(
        isinstance(prov_jsonld, dict), f"{label} profile prov_jsonld must be an object"
    )
    require(
        prov_jsonld.get("file") == "lineage.prov.jsonld",
        f"{label} profile PROV JSON-LD file mismatch",
    )
    sections = prov_jsonld.get("required_sections")
    require(isinstance(sections, list), f"{label} profile PROV sections must be a list")
    for section in (
        "entity",
        "activity",
        "agent",
        "used",
        "wasGeneratedBy",
        "wasDerivedFrom",
        "wasAssociatedWith",
    ):
        require(
            section in sections,
            f"{label} profile must require PROV section `{section}`",
        )

    openlineage = profile.get("openlineage")
    require(
        isinstance(openlineage, dict), f"{label} profile openlineage must be an object"
    )
    require(
        openlineage.get("command") == "export-open-lineage",
        f"{label} profile OpenLineage command mismatch",
    )
    require(
        openlineage.get("facet_schema") == OPENLINEAGE_FACETS_SCHEMA_REL.name,
        f"{label} profile OpenLineage facet schema mismatch",
    )
    defs = openlineage_facets_schema.get("$defs")
    require(
        isinstance(defs, dict), f"{label} OpenLineage facets schema $defs are missing"
    )
    for facet_key, definition_name in (
        ("dagml_reproducibility", "DagmlReproducibilityRunFacet"),
        ("dagml_oof_safety", "DagmlOofSafetyRunFacet"),
    ):
        require(
            facet_key in openlineage.get("required_run_facets", []),
            f"{label} profile must require OpenLineage run facet `{facet_key}`",
        )
        require(
            definition_name in defs,
            f"{label} facet schema must define `{definition_name}`",
        )
    require(
        "dagml_plan" in openlineage.get("required_job_facets", []),
        f"{label} profile must require OpenLineage job facet `dagml_plan`",
    )
    require(
        "DagmlPlanJobFacet" in defs,
        f"{label} facet schema must define `DagmlPlanJobFacet`",
    )

    cli_conformance = profile.get("cli_conformance")
    require(
        isinstance(cli_conformance, dict),
        f"{label} profile cli_conformance must be an object",
    )
    require(
        cli_conformance.get("export_command") == "export-research-provenance",
        f"{label} profile export command mismatch",
    )
    require(
        cli_conformance.get("validation_command") == "validate-research-provenance",
        f"{label} profile validation command mismatch",
    )
    required_tests = cli_conformance.get("required_tests")
    require(
        isinstance(required_tests, list),
        f"{label} profile required_tests must be a list",
    )
    for test_id in (
        "cli_exports_research_provenance_bundle",
        "cli_selects_builds_and_validates_replay_bundle",
    ):
        require(
            test_id in required_tests, f"{label} profile must require test `{test_id}`"
        )


def validate_artifact_pack_schema_dependency_closure(
    paths: list[str], label: str, *, root: Path
) -> None:
    """Require every local schema reached by an external $ref to be pinned."""

    try:
        missing = missing_schema_dependencies(root, paths)
    except SchemaDependencyError as error:
        raise ContractError(
            f"{label} schema dependency resolution failed: {error}"
        ) from error
    require(
        not missing,
        f"{label} omits transitive schema dependencies: {sorted(missing)}",
    )
