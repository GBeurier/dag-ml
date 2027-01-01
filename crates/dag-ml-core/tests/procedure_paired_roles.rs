//! A chart procedure that reads row-paired signed int64 operands (`labels`,
//! `groups`) of its own input rows from typed per-sample role ports.
//!
//! Each row-paired role names another raw Data input port of the chart with
//! the `sample_metadata` representation. That port is bound explicitly with
//! its own envelope (schema, plan and content identity) and must hold exactly
//! the procedure rows, in their order, with their relations. The capture
//! records it like a reference input, so a reproduction with other values is
//! refused even when the outputs are identical, and a PREDICT replay on
//! another cohort is refused before dispatch. The host here runs no numerical
//! procedure: it reports the rows it served, so every check is observable.

use dag_ml_core::Relations;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use dag_ml_core::*;
use serde_json::{json, Value};

const NODE: &str = "chart:diagnostic";
const CONTROLLER: &str = "controller:fixture.paired-chart";
const LABELS_KEY: &str = "chart:diagnostic.x_labels";
const GROUPS_KEY: &str = "chart:diagnostic.x_groups";
const PAIRED: &str = "fixture:roles.paired";
const LABEL_TARGET: &str = "fixture:roles.label_target";

const QUERY: [&str; 3] = ["query:2", "query:1", "query:3"];

fn ids(values: &[&str]) -> Vec<SampleId> {
    values
        .iter()
        .map(|id| SampleId::new(*id).unwrap())
        .collect()
}

fn relations(values: &[&str]) -> Relations {
    serde_json::from_value(json!({"records": values.iter()
        .map(|id| json!({"observation_id": format!("obs:{id}"), "sample_id": id}))
        .collect::<Vec<_>>()}))
    .unwrap()
}

fn envelope(
    plan: char,
    content: char,
    target: Option<char>,
    rows: &[&str],
) -> ExternalDataPlanEnvelope {
    let relations = relations(rows);
    serde_json::from_value(json!({
        "schema_version": 1,
        "schema_fingerprint": "a".repeat(64),
        "plan_fingerprint": plan.to_string().repeat(64),
        "relation_fingerprint": relations.fingerprint().unwrap(),
        "coordinator_relations": relations,
        "data_content_fingerprint": content.to_string().repeat(64),
        "target_content_fingerprint": target.map(|t| t.to_string().repeat(64)),
    }))
    .unwrap()
}

/// The procedure rows, with their attested target content.
fn query_envelope() -> ExternalDataPlanEnvelope {
    envelope('b', 'c', Some('d'), &QUERY)
}

/// The typed int64 values of one row-paired port; `content` names them.
fn paired_envelope(port: &str, content: char) -> ExternalDataPlanEnvelope {
    envelope(
        if port == "x_labels" { 'e' } else { 'f' },
        content,
        None,
        &QUERY,
    )
}

fn binding(input: &str, envelope: &ExternalDataPlanEnvelope) -> Value {
    let representation = if input == "x" {
        "tabular_numeric"
    } else {
        "sample_metadata"
    };
    json!({
        "node_id": NODE, "input_name": input, "request_id": format!("fixture.{input}"),
        "schema_fingerprint": envelope.schema_fingerprint,
        "plan_fingerprint": envelope.plan_fingerprint,
        "relation_fingerprint": envelope.relation_fingerprint,
        "output_representation": representation, "feature_set_id": input,
        "source_ids": [input], "require_relations": true,
    })
}

fn dsl(operator: &str, roles: Value) -> Value {
    let mut bindings = vec![binding("x", &query_envelope())];
    for port in roles.as_object().unwrap().values() {
        let port = port.as_str().unwrap();
        if port != "x" {
            bindings.push(binding(port, &paired_envelope(port, '1')));
        }
    }
    json!({
        "id": "dsl:fixture.paired-chart",
        "input": {"name": "x", "representation": "tabular_numeric"},
        "campaign_id": "campaign:fixture.paired-chart",
        "root_seed": 7,
        "data_bindings": bindings,
        "steps": [{
            "kind": "chart", "id": NODE, "operator": {"type": "FixturePairedChart"},
            "metadata": {"controller_id": CONTROLLER},
            "terminal_procedures": [{"name": "diagnostic", "operator": operator, "input_port": "x",
                "params": {}, "role_inputs": roles}],
        }],
    })
}

fn manifest(roles: Value) -> ControllerManifest {
    let port = |name: &str, kind: &str, representation: &str| {
        json!({"name": name, "kind": kind, "representation": representation,
            "cardinality": "one", "description": ""})
    };
    serde_json::from_value(json!({
        "controller_id": CONTROLLER, "controller_version": "fixture-1", "operator_kind": "chart",
        "priority": 0, "supported_phases": ["REFIT", "PREDICT"],
        "input_ports": [port("x", "data", "tabular_numeric"),
            port("x_labels", "data", "sample_metadata"), port("x_groups", "data", "sample_metadata")],
        "output_ports": [port("x_out", "data", "tabular_numeric"),
            json!({"name": "procedures", "kind": "metric", "representation": "procedure_result",
                "cardinality": "many", "description": ""})],
        "data_requirements": null, "capabilities": ["deterministic"], "fit_scope": "stateless",
        "rng_policy": "ignores_seed", "artifact_policy": "host_only",
        "terminal_procedure_roles": roles,
    }))
    .unwrap()
}

fn admitting() -> ControllerManifest {
    manifest(json!({
        PAIRED: {"labels": "required", "groups": "required"},
        LABEL_TARGET: {"y": "required", "labels": "required"},
    }))
}

fn plan_with(dsl: &Value, manifest: ControllerManifest) -> Result<ExecutionPlan> {
    let mut registry = ControllerRegistry::new();
    registry.register(manifest)?;
    let dsl = parse_pipeline_dsl_json(dsl.to_string().as_bytes())?;
    build_explicit_phase_plan(
        &dsl,
        &query_envelope(),
        &registry,
        Phase::Refit,
        Some(&ids(&QUERY)),
    )
}

fn paired_plan() -> ExecutionPlan {
    plan_with(
        &dsl(PAIRED, json!({"labels": "x_labels", "groups": "x_groups"})),
        admitting(),
    )
    .unwrap()
}

/// How the fixture host reports its row-paired rows.
#[derive(Clone, Copy, PartialEq)]
enum PairedReport {
    Honest,
    Reversed,
}

type Seen = Arc<Mutex<Vec<(Phase, BTreeMap<String, Vec<SampleId>>)>>>;

struct PairedChart {
    id: ControllerId,
    report: PairedReport,
    seen: Seen,
}

impl RuntimeController for PairedChart {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        let rows = task
            .data_views
            .iter()
            .map(|(key, view)| (key.clone(), view.sample_ids.clone().unwrap()))
            .collect::<BTreeMap<_, _>>();
        self.seen.lock().unwrap().push((task.phase, rows.clone()));
        let results = task
            .terminal_procedures
            .iter()
            .map(|request| {
                let query = &rows[&format!("data:{}", request.input_port)];
                let mut roles = BTreeMap::new();
                for (role, port) in &request.role_inputs {
                    let mut served = rows[&format!("data:{port}")].clone();
                    if role == "labels" && self.report == PairedReport::Reversed {
                        served.reverse();
                    }
                    roles.insert(role.clone(), served);
                }
                // The same outputs whatever the role values: only the input
                // identities can tell two captures apart.
                json!({"port_name": request.port_name, "sample_ids": query,
                    "outputs": [{"kind": "scalar", "name": "score", "value": 1.0}],
                    "role_sample_ids": roles})
            })
            .collect::<Vec<_>>();
        serde_json::from_value(json!({
            "node_id": task.node_plan.node_id,
            "outputs": {"x_out": {"handle": 1, "kind": "data", "owner_controller": CONTROLLER}},
            "procedure_results": results,
            "lineage": {
                "record_id": format!("lineage:fixture:{}", task.phase.as_str()),
                "run_id": task.run_id, "node_id": task.node_plan.node_id, "phase": task.phase,
                "controller_id": task.node_plan.controller_id,
                "controller_version": task.node_plan.controller_version,
                "variant_id": task.variant_id, "fold_id": task.fold_id,
                "params_fingerprint": task.node_plan.params_fingerprint, "seed": task.seed,
                "data_model_shape_fingerprint": null, "aggregation_policy_fingerprint": null,
            }
        }))
        .map_err(|error| DagMlError::RuntimeValidation(error.to_string()))
    }
}

fn controllers(report: PairedReport) -> (RuntimeControllerRegistry, Seen) {
    let seen = Seen::default();
    let mut registry = RuntimeControllerRegistry::new();
    registry
        .register(Box::new(PairedChart {
            id: ControllerId::new(CONTROLLER).unwrap(),
            report,
            seen: seen.clone(),
        }))
        .unwrap();
    (registry, seen)
}

/// Row-paired inputs of every paired key of `plan`, with `content` values
/// and `rows` order.
fn paired_inputs(
    plan: &ExecutionPlan,
    content: char,
    rows: &[&str],
) -> BTreeMap<String, ProcedureReferenceInput> {
    procedure_paired_keys(plan)
        .unwrap()
        .into_iter()
        .map(|key| {
            let port = key.rsplit('.').next().unwrap().to_string();
            let mut envelope = paired_envelope(&port, content);
            envelope.coordinator_relations = Some(relations(&QUERY));
            let input = ProcedureReferenceInput {
                envelope,
                sample_ids: ids(rows),
            };
            (key, input)
        })
        .collect()
}

fn refit_with(
    plan: &ExecutionPlan,
    inputs: BTreeMap<String, ProcedureReferenceInput>,
    report: PairedReport,
) -> Result<(InitialFullRefitExecution, Seen)> {
    let (registry, seen) = controllers(report);
    let provider = ExplicitPhaseDataProvider::with_procedure_role_inputs(
        ControllerId::new("controller:data.provider").unwrap(),
        query_envelope(),
        Some(ids(&QUERY)),
        inputs.clone(),
        &procedure_paired_keys(plan)?,
    )?;
    let execution = execute_initial_full_refit_with_procedure_references(
        InitialFullRefitExecutionInput {
            package_id: "package:fixture.paired".into(),
            run_id: RunId::new("run:fixture.paired").unwrap(),
            plan,
            training_envelope: &query_envelope(),
            training_sample_ids: &ids(&QUERY),
            controllers: &registry,
            data_provider: &provider,
            root_seed: Some(7),
            resource_limits: None,
            scheduler: InitialRefitScheduler::Sequential,
        },
        &inputs,
    )?;
    Ok((execution, seen))
}

fn refused<T>(result: Result<T>, needle: &str) {
    match result {
        Ok(_) => panic!("expected a refusal containing `{needle}`"),
        Err(error) => {
            let message = error.to_string();
            assert!(message.contains(needle), "{message}");
        }
    }
}

#[test]
fn paired_roles_read_typed_ports_of_exactly_the_procedure_rows() {
    let plan = paired_plan();
    assert!(is_procedure_only_plan(&plan).unwrap());
    let paired = BTreeSet::from([GROUPS_KEY.to_string(), LABELS_KEY.to_string()]);
    assert_eq!(procedure_paired_keys(&plan).unwrap(), paired);
    assert_eq!(procedure_reference_keys(&plan).unwrap(), paired);
    assert!(procedure_target_keys(&plan).unwrap().is_empty());
    // The DSL declares each paired port with the typed per-sample representation.
    let node = &plan.graph_plan.graph.nodes[0];
    let ports = node
        .ports
        .inputs
        .iter()
        .map(|port| (port.name.as_str(), port.representation.as_deref().unwrap()))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(ports["x_labels"], "sample_metadata");
    assert_eq!(ports["x_groups"], "sample_metadata");

    let (execution, seen) = refit_with(
        &plan,
        paired_inputs(&plan, '1', &QUERY),
        PairedReport::Honest,
    )
    .unwrap();
    let served = seen.lock().unwrap()[0].1.clone();
    for key in ["data:x", "data:x_labels", "data:x_groups"] {
        assert_eq!(served[key], ids(&QUERY), "{key}");
    }
    let package = execution.package;
    package.validate().unwrap();
    assert!(package.artifacts.is_empty());
    // Each paired port is recorded by its own identity and the REFIT rows.
    assert_eq!(package.procedure_references.len(), 2);
    for reference in &package.procedure_references {
        assert_eq!(reference.sample_ids, ids(&QUERY));
    }
    let identities = package
        .input_data_identities
        .iter()
        .map(|identity| {
            (
                identity.requirement_key.as_str(),
                identity.data_content_fingerprint.clone(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    assert_eq!(identities[LABELS_KEY], "1".repeat(64));
    assert_eq!(identities[GROUPS_KEY], "1".repeat(64));
    assert_eq!(identities["chart:diagnostic.x"], "c".repeat(64));
    let record = execution.procedure_record.unwrap();
    record.validate_against(&package).unwrap();
    let result = &record.procedure_results[0];
    assert_eq!(result.role_sample_ids["labels"], ids(&QUERY));
    assert_eq!(result.role_sample_ids["groups"], ids(&QUERY));

    // Exact reproduction: the same values reproduce; other values with the
    // same outputs are refused by their input identity.
    let (same, _) = refit_with(
        &plan,
        paired_inputs(&plan, '1', &QUERY),
        PairedReport::Honest,
    )
    .unwrap();
    record
        .validate_reproduction(&same.procedure_record.unwrap())
        .unwrap();
    let (changed, _) = refit_with(
        &plan,
        paired_inputs(&plan, '2', &QUERY),
        PairedReport::Honest,
    )
    .unwrap();
    let changed = changed.procedure_record.unwrap();
    assert_eq!(
        changed.procedure_results[0].outputs,
        record.procedure_results[0].outputs
    );
    refused(
        record.validate_reproduction(&changed),
        "uses different training rows or data",
    );

    // PREDICT on another cohort is refused before dispatch.
    let cohort = PredictCohort::from_relations(
        PredictCohortRole::ExternalTest,
        relations(&["new:1", "new:2"]),
        vec!["y".into()],
        "9".repeat(64),
        Some("7".repeat(64)),
    )
    .unwrap();
    let cohort = package.predict_envelope(cohort).unwrap();
    refused(
        preflight_initial_full_refit_prediction(
            &package,
            &cohort,
            &[format!("output:{NODE}:diagnostic")],
        ),
        "holds values of the REFIT rows only",
    );
}

#[test]
fn misaligned_or_unidentified_paired_rows_are_refused() {
    let plan = paired_plan();
    // Reordered rows.
    refused(
        refit_with(
            &plan,
            paired_inputs(&plan, '1', &["query:1", "query:2", "query:3"]),
            PairedReport::Honest,
        ),
        "must hold exactly the REFIT procedure rows",
    );
    // A missing row: the paired relations cover only part of the procedure rows.
    let mut missing = paired_inputs(&plan, '1', &QUERY);
    for input in missing.values_mut() {
        let rows = relations(&QUERY[..2]);
        input.envelope.relation_fingerprint = Some(rows.fingerprint().unwrap());
        input.envelope.coordinator_relations = Some(rows);
        input.sample_ids = ids(&QUERY[..2]);
    }
    refused(
        refit_with(&plan, missing, PairedReport::Honest),
        "must hold exactly the REFIT procedure rows",
    );
    // An unsupplied paired input.
    let mut unsupplied = paired_inputs(&plan, '1', &QUERY);
    unsupplied.remove(GROUPS_KEY);
    refused(
        refit_with(&plan, unsupplied, PairedReport::Honest),
        "is not supplied",
    );
    // The primary envelope itself is not a typed paired input.
    let mut primary = paired_inputs(&plan, '1', &QUERY);
    primary.get_mut(LABELS_KEY).unwrap().envelope = query_envelope();
    refused(
        refit_with(&plan, primary, PairedReport::Honest),
        "same schema, plan and relation fingerprints as the primary input",
    );
    // A host that reports its paired rows in another order.
    refused(
        refit_with(
            &plan,
            paired_inputs(&plan, '1', &QUERY),
            PairedReport::Reversed,
        ),
        "must equal its input rows in order",
    );
}

#[test]
fn paired_roles_need_typed_ports_and_host_admission() {
    // A paired role combines with the target role of the same rows.
    let plan = plan_with(
        &dsl(LABEL_TARGET, json!({"y": "x", "labels": "x_labels"})),
        admitting(),
    )
    .unwrap();
    assert_eq!(
        procedure_paired_keys(&plan).unwrap(),
        BTreeSet::from([LABELS_KEY.to_string()])
    );
    let (execution, _) = refit_with(
        &plan,
        paired_inputs(&plan, '1', &QUERY),
        PairedReport::Honest,
    )
    .unwrap();
    let result = &execution.procedure_record.unwrap().procedure_results[0];
    assert_eq!(result.role_sample_ids["y"], ids(&QUERY));
    assert_eq!(result.role_sample_ids["labels"], ids(&QUERY));

    // A host that does not admit the paired role is refused at planning.
    refused(
        plan_with(
            &dsl(PAIRED, json!({"labels": "x_labels", "groups": "x_groups"})),
            manifest(json!({PAIRED: {"labels": "required"}})),
        ),
        "groups",
    );
    // A paired port declared with a feature representation is refused.
    let mut graph = paired_plan().graph_plan.graph;
    for port in graph.nodes[0].ports.inputs.iter_mut() {
        if port.name == "x_labels" {
            port.representation = Some("tabular_numeric".to_string());
        }
    }
    refused(
        terminal_procedure::terminal_procedure_specs(&graph.nodes[0]),
        "must declare representation `sample_metadata`",
    );
}
