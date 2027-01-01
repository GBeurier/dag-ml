//! A chart procedure that reads the supervised target (`y`) of its own input
//! rows, alone or beside a bound reference population (`target_domain`).
//!
//! The target role names the procedure input port itself: the host reads the
//! targets of exactly the procedure rows, by sample identity and in their
//! order, and reports them in `role_sample_ids`. Its proof is the target
//! content fingerprint attested by the input envelope in REFIT and by an
//! `external_test` predict cohort in PREDICT. The host here runs no numerical
//! procedure: it reports the rows it served, so every check is observable.

use dag_ml_core::Relations;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use dag_ml_core::*;
use serde_json::{json, Value};

const NODE: &str = "chart:diagnostic";
const CONTROLLER: &str = "controller:fixture.target-chart";
const X_KEY: &str = "chart:diagnostic.x";
const REF_KEY: &str = "chart:diagnostic.x_reference";
const TARGET_OP: &str = "fixture:roles.target";
const TARGET_REFERENCE: &str = "fixture:roles.target_reference";

const QUERY: [&str; 3] = ["query:2", "query:1", "query:3"];
const REFERENCE: [&str; 2] = ["ref:b", "ref:a"];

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

/// The procedure rows with their attested target content.
fn query_envelope() -> ExternalDataPlanEnvelope {
    envelope('b', 'c', Some('d'), &QUERY)
}

fn reference_envelope() -> ExternalDataPlanEnvelope {
    envelope('e', 'f', None, &REFERENCE)
}

fn binding(input: &str, envelope: &ExternalDataPlanEnvelope) -> Value {
    json!({
        "node_id": NODE, "input_name": input, "request_id": format!("fixture.{input}"),
        "schema_fingerprint": envelope.schema_fingerprint,
        "plan_fingerprint": envelope.plan_fingerprint,
        "relation_fingerprint": envelope.relation_fingerprint,
        "output_representation": "tabular_numeric", "feature_set_id": input,
        "source_ids": [input], "require_relations": true,
    })
}

/// One chart procedure; a reference binding is added only when a role names
/// `x_reference`.
fn dsl(operator: &str, roles: Value) -> Value {
    let mut bindings = vec![binding("x", &query_envelope())];
    if roles
        .as_object()
        .unwrap()
        .values()
        .any(|port| port == "x_reference")
    {
        bindings.push(binding("x_reference", &reference_envelope()));
    }
    json!({
        "id": "dsl:fixture.target-chart",
        "input": {"name": "x", "representation": "tabular_numeric"},
        "campaign_id": "campaign:fixture.target-chart",
        "root_seed": 7,
        "data_bindings": bindings,
        "steps": [{
            "kind": "chart", "id": NODE, "operator": {"type": "FixtureTargetChart"},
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
        "input_ports": [port("x", "data", "tabular_numeric"), port("x_reference", "data", "tabular_numeric")],
        "output_ports": [port("x_out", "data", "tabular_numeric"),
            json!({"name": "procedures", "kind": "metric", "representation": "procedure_result",
                "cardinality": "many", "description": ""})],
        "data_requirements": null, "capabilities": ["deterministic"], "fit_scope": "stateless",
        "rng_policy": "ignores_seed", "artifact_policy": "host_only",
        "terminal_procedure_roles": roles,
    }))
    .unwrap()
}

/// The roles the fixture manifest declares for both procedures.
fn admitting() -> ControllerManifest {
    manifest(json!({
        TARGET_OP: {"y": "required"},
        TARGET_REFERENCE: {"y": "required", "target_domain": "required"},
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

/// How the fixture host reports its target rows.
#[derive(Clone, Copy, PartialEq)]
enum TargetReport {
    Honest,
    Omitted,
    Reversed,
    Truncated,
}

type Seen = Arc<Mutex<Vec<(Phase, BTreeMap<String, Vec<SampleId>>)>>>;

struct TargetChart {
    id: ControllerId,
    report: TargetReport,
    seen: Seen,
}

impl RuntimeController for TargetChart {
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
                    // A target role reads the targets of the procedure rows.
                    let mut served = rows[&format!("data:{port}")].clone();
                    if role == "y" {
                        assert_eq!(port, &request.input_port);
                        match self.report {
                            TargetReport::Reversed => served.reverse(),
                            TargetReport::Truncated => {
                                served.pop();
                            }
                            TargetReport::Honest | TargetReport::Omitted => {}
                        }
                        if self.report == TargetReport::Omitted {
                            continue;
                        }
                    }
                    roles.insert(role.clone(), served);
                }
                json!({"port_name": request.port_name, "sample_ids": query,
                    "outputs": [{"kind": "int_vector", "name": "rows",
                        "values": [query.len(), roles.values().map(Vec::len).sum::<usize>()]}],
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

fn controllers(report: TargetReport) -> (RuntimeControllerRegistry, Seen) {
    let seen = Seen::default();
    let mut registry = RuntimeControllerRegistry::new();
    registry
        .register(Box::new(TargetChart {
            id: ControllerId::new(CONTROLLER).unwrap(),
            report,
            seen: seen.clone(),
        }))
        .unwrap();
    (registry, seen)
}

fn references(plan: &ExecutionPlan) -> BTreeMap<String, ProcedureReferenceInput> {
    if procedure_reference_keys(plan).unwrap().is_empty() {
        return BTreeMap::new();
    }
    BTreeMap::from([(
        REF_KEY.to_string(),
        ProcedureReferenceInput {
            envelope: reference_envelope(),
            sample_ids: ids(&REFERENCE),
        },
    )])
}

fn refit(
    plan: &ExecutionPlan,
    training: &ExternalDataPlanEnvelope,
    report: TargetReport,
) -> Result<(InitialFullRefitExecution, Seen)> {
    let (registry, seen) = controllers(report);
    let references = references(plan);
    let provider = ExplicitPhaseDataProvider::with_procedure_references(
        ControllerId::new("controller:data.provider").unwrap(),
        training.clone(),
        Some(ids(&QUERY)),
        references.clone(),
    )?;
    let execution = execute_initial_full_refit_with_procedure_references(
        InitialFullRefitExecutionInput {
            package_id: "package:fixture.target".into(),
            run_id: RunId::new("run:fixture.target").unwrap(),
            plan,
            training_envelope: training,
            training_sample_ids: &ids(&QUERY),
            controllers: &registry,
            data_provider: &provider,
            root_seed: Some(7),
            resource_limits: None,
            scheduler: InitialRefitScheduler::Sequential,
        },
        &references,
    )?;
    Ok((execution, seen))
}

fn message<T>(result: Result<T>) -> String {
    match result {
        Ok(_) => panic!("expected a refusal"),
        Err(error) => error.to_string(),
    }
}

fn refused<T>(result: Result<T>, needle: &str) {
    let message = message(result);
    assert!(message.contains(needle), "{message}");
}

fn cohort_envelope(
    package: &InitialFullRefitPackage,
    role: PredictCohortRole,
    rows: &[&str],
) -> ExternalDataPlanEnvelope {
    let target = (role == PredictCohortRole::ExternalTest).then(|| "7".repeat(64));
    let cohort = PredictCohort::from_relations(
        role,
        relations(rows),
        vec!["y".into()],
        "9".repeat(64),
        target,
    )
    .unwrap();
    package.predict_envelope(cohort).unwrap()
}

fn predict(
    package: &InitialFullRefitPackage,
    cohort: &ExternalDataPlanEnvelope,
) -> Result<(InitialRefitReplayExecution, Seen)> {
    let (registry, seen) = controllers(TargetReport::Honest);
    let reference_envelopes = if package.procedure_references.is_empty() {
        BTreeMap::new()
    } else {
        BTreeMap::from([(REF_KEY.to_string(), reference_envelope())])
    };
    let provider = ExplicitPhaseDataProvider::with_procedure_references(
        ControllerId::new("controller:data.provider").unwrap(),
        cohort.clone(),
        None,
        package.procedure_reference_inputs(&reference_envelopes)?,
    )?;
    let output_ids = vec![format!("output:{NODE}:diagnostic")];
    let execution = execute_initial_full_refit_prediction_with_procedure_references(
        InitialRefitReplayInput {
            package,
            envelope: cohort,
            output_ids: &output_ids,
            run_id: RunId::new("run:fixture.target.predict").unwrap(),
            controllers: &registry,
            data_provider: &provider,
            artifact_store: &InMemoryArtifactStore::new(),
        },
        &reference_envelopes,
    )?;
    Ok((execution, seen))
}

#[test]
fn target_role_reads_the_attested_targets_of_the_procedure_rows() {
    let plan = plan_with(&dsl(TARGET_OP, json!({"y": "x"})), admitting()).unwrap();
    assert!(is_procedure_only_plan(&plan).unwrap());
    // The target names the input itself: no role port, no reference binding.
    assert!(procedure_reference_keys(&plan).unwrap().is_empty());
    assert_eq!(
        procedure_target_keys(&plan)
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        [X_KEY]
    );
    let node = &plan.graph_plan.graph.nodes[0];
    assert_eq!(
        node.ports
            .inputs
            .iter()
            .map(|port| port.name.as_str())
            .collect::<Vec<_>>(),
        ["x"]
    );

    let (execution, seen) = refit(&plan, &query_envelope(), TargetReport::Honest).unwrap();
    assert_eq!(seen.lock().unwrap()[0].1["data:x"], ids(&QUERY));
    let package = execution.package;
    package.validate().unwrap();
    assert!(package.artifacts.is_empty() && package.procedure_references.is_empty());
    assert_eq!(package.input_data_identities.len(), 1);
    // The target proof is recorded with the input identity.
    assert_eq!(
        package.input_data_identities[0].target_content_fingerprint,
        Some("d".repeat(64))
    );
    let record = execution.procedure_record.unwrap();
    record.validate_against(&package).unwrap();
    let result = &record.procedure_results[0];
    assert_eq!(result.role_inputs["y"], "x");
    assert_eq!(result.role_sample_ids["y"], ids(&QUERY));
    let record_json = serde_json::to_string(&record).unwrap();
    let package_json = serde_json::to_string(&package).unwrap();
    validate_initial_refit_procedure_record_json(
        &record_json,
        Some(&package_json),
        Some(&record_json),
    )
    .unwrap();

    // PREDICT evaluates an external-test cohort with its own attested targets.
    let cohort = cohort_envelope(
        &package,
        PredictCohortRole::ExternalTest,
        &["new:2", "new:1"],
    );
    let (replay, seen) = predict(&package, &cohort).unwrap();
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen[0].0, Phase::Predict);
    let served = seen[0].1["data:x"].clone();
    let result = &replay.outcome.procedure_results[0];
    assert_eq!(result.phase, Phase::Predict);
    assert_eq!(result.sample_ids, served);
    assert_eq!(result.role_sample_ids["y"], served);
}

#[test]
fn target_and_reference_roles_bind_together() {
    let plan = plan_with(
        &dsl(
            TARGET_REFERENCE,
            json!({"y": "x", "target_domain": "x_reference"}),
        ),
        admitting(),
    )
    .unwrap();
    let (execution, seen) = refit(&plan, &query_envelope(), TargetReport::Honest).unwrap();
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen[0].1["data:x"], ids(&QUERY));
    assert_eq!(seen[0].1["data:x_reference"], ids(&REFERENCE));
    let package = execution.package;
    package.validate().unwrap();
    let keys = package
        .input_data_identities
        .iter()
        .map(|identity| identity.requirement_key.as_str())
        .collect::<Vec<_>>();
    assert_eq!(keys, [X_KEY, REF_KEY]);
    let record = execution.procedure_record.unwrap();
    record.validate_against(&package).unwrap();
    let result = &record.procedure_results[0];
    assert_eq!(result.role_sample_ids["y"], ids(&QUERY));
    assert_eq!(result.role_sample_ids["target_domain"], ids(&REFERENCE));

    let cohort = cohort_envelope(&package, PredictCohortRole::ExternalTest, &["new:1"]);
    let (replay, _) = predict(&package, &cohort).unwrap();
    let result = &replay.outcome.procedure_results[0];
    assert_eq!(result.role_sample_ids["y"], ids(&["new:1"]));
    assert_eq!(result.role_sample_ids["target_domain"], ids(&REFERENCE));
    let inference = cohort_envelope(&package, PredictCohortRole::Inference, &["new:1"]);
    refused(
        predict(&package, &inference),
        "external_test predict cohort",
    );
}

#[test]
fn target_role_negative_controls_refuse_before_or_at_dispatch() {
    let plan = plan_with(&dsl(TARGET_OP, json!({"y": "x"})), admitting()).unwrap();
    // REFIT rows without a target proof.
    refused(
        refit(
            &plan,
            &envelope('b', 'c', None, &QUERY),
            TargetReport::Honest,
        ),
        "requires an attested target content fingerprint",
    );
    // The host must report exactly the target rows of the procedure rows.
    refused(
        refit(&plan, &query_envelope(), TargetReport::Omitted),
        "exactly its requested roles",
    );
    for report in [TargetReport::Reversed, TargetReport::Truncated] {
        refused(
            refit(&plan, &query_envelope(), report),
            "must equal its input rows in order",
        );
    }
    // PREDICT: an inference cohort carries no targets.
    let (execution, _) = refit(&plan, &query_envelope(), TargetReport::Honest).unwrap();
    let package = execution.package;
    let inference = cohort_envelope(&package, PredictCohortRole::Inference, &["new:1"]);
    refused(
        predict(&package, &inference),
        "external_test predict cohort",
    );
    // A package whose input identity lost its target proof is refused.
    let mut forged = serde_json::to_value(&package).unwrap();
    forged["input_data_identities"][0]["target_content_fingerprint"] = Value::Null;
    forged["training_envelope"]["target_content_fingerprint"] = Value::Null;
    let forged: InitialFullRefitPackage = serde_json::from_value(forged).unwrap();
    assert!(forged.validate().is_err());
}

#[test]
fn target_role_admission_follows_the_controller_manifest() {
    // A target role names the procedure input, not another port.
    let error = message(plan_with(
        &dsl(TARGET_OP, json!({"y": "x_reference"})),
        admitting(),
    ));
    assert!(error.contains("must name its input port `x`"), "{error}");
    // A controller that admits the procedure only without roles.
    let mut x_only = manifest(json!({}));
    x_only.terminal_procedures.insert(TARGET_OP.into());
    refused(
        plan_with(&dsl(TARGET_OP, json!({"y": "x"})), x_only),
        "not admitted with input roles",
    );
    // A controller that admits the reference role but not the target role.
    refused(
        plan_with(
            &dsl(
                TARGET_REFERENCE,
                json!({"y": "x", "target_domain": "x_reference"}),
            ),
            manifest(json!({TARGET_REFERENCE: {"target_domain": "required"}})),
        ),
        "role `y` is not admitted",
    );
    // A required target that is not bound.
    refused(
        plan_with(
            &dsl(TARGET_REFERENCE, json!({"target_domain": "x_reference"})),
            admitting(),
        ),
        "does not bind its required role `y`",
    );
    // A manifest may admit the target role; unrouted roles stay refused.
    manifest(json!({TARGET_OP: {"y": "required"}}))
        .validate()
        .unwrap();
    refused(
        manifest(json!({TARGET_OP: {"sample_weight": "required"}})).validate(),
        "routable role",
    );
}
