//! A chart procedure that binds a reference input role (`target_domain`, the
//! `X_target` reference population) to a second raw Data input of its chart.
//!
//! The reference rows are explicitly bound by their own data binding and
//! envelope, recorded with their order in the package and the results-only
//! record, served unchanged in REFIT and PREDICT, and never pooled with the
//! rows the procedure describes. The host here runs no numerical procedure: it
//! reports which rows it received, so every identity check is observable.

use dag_ml_core::Relations;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use dag_ml_core::*;
use serde_json::{json, Value};

const NODE: &str = "chart:diagnostic";
const CONTROLLER: &str = "controller:fixture.reference-chart";
const X_KEY: &str = "chart:diagnostic.x";
const REF_KEY: &str = "chart:diagnostic.x_reference";
const REFERENCE_OP: &str = "fixture:roles.reference";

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

fn envelope(schema: char, plan: char, content: char, rows: &[&str]) -> ExternalDataPlanEnvelope {
    let relations = relations(rows);
    serde_json::from_value(json!({
        "schema_version": 1,
        "schema_fingerprint": schema.to_string().repeat(64),
        "plan_fingerprint": plan.to_string().repeat(64),
        "relation_fingerprint": relations.fingerprint().unwrap(),
        "coordinator_relations": relations,
        "data_content_fingerprint": content.to_string().repeat(64),
        "target_content_fingerprint": null,
    }))
    .unwrap()
}

const QUERY: [&str; 3] = ["query:2", "query:1", "query:3"];
const REFERENCE: [&str; 4] = ["ref:b", "ref:a", "ref:d", "ref:c"];

fn query_envelope() -> ExternalDataPlanEnvelope {
    envelope('a', 'b', 'c', &QUERY)
}

fn reference_envelope() -> ExternalDataPlanEnvelope {
    envelope('a', 'e', 'f', &REFERENCE)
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

fn dsl(roles: Value) -> Value {
    json!({
        "id": "dsl:fixture.reference-chart",
        "input": {"name": "x", "representation": "tabular_numeric"},
        "campaign_id": "campaign:fixture.reference-chart",
        "root_seed": 7,
        "data_bindings": [binding("x", &query_envelope()), binding("x_reference", &reference_envelope())],
        "steps": [{
            "kind": "chart", "id": NODE, "operator": {"type": "FixtureReferenceChart"},
            "metadata": {"controller_id": CONTROLLER},
            "terminal_procedures": [{"name": "reference", "operator": REFERENCE_OP, "input_port": "x",
                "params": {"mode": "novelty", "n_neighbors": 2}, "role_inputs": roles}],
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

fn admitting() -> ControllerManifest {
    manifest(json!({REFERENCE_OP: {"target_domain": "optional"}}))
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

fn plan() -> ExecutionPlan {
    plan_with(&dsl(json!({"target_domain": "x_reference"})), admitting()).unwrap()
}

/// How the fixture host answers a role request.
#[derive(Clone, Copy, PartialEq)]
enum RoleReport {
    Honest,
    Omitted,
    Reversed,
}

/// Reports the rows of each view it received; runs nothing numerical.
struct ReferenceChart {
    id: ControllerId,
    report: RoleReport,
    seen: Seen,
}

impl RuntimeController for ReferenceChart {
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
                    let mut reference = rows[&format!("data:{port}")].clone();
                    if self.report == RoleReport::Reversed {
                        reference.reverse();
                    }
                    roles.insert(role.clone(), reference);
                }
                if self.report == RoleReport::Omitted {
                    roles.clear();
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

type Seen = Arc<Mutex<Vec<(Phase, BTreeMap<String, Vec<SampleId>>)>>>;

fn controllers(report: RoleReport) -> (RuntimeControllerRegistry, Seen) {
    let seen = Seen::default();
    let mut registry = RuntimeControllerRegistry::new();
    registry
        .register(Box::new(ReferenceChart {
            id: ControllerId::new(CONTROLLER).unwrap(),
            report,
            seen: seen.clone(),
        }))
        .unwrap();
    (registry, seen)
}

fn reference_input(envelope: ExternalDataPlanEnvelope, rows: &[&str]) -> ProcedureReferenceInput {
    ProcedureReferenceInput {
        envelope,
        sample_ids: ids(rows),
    }
}

fn references() -> BTreeMap<String, ProcedureReferenceInput> {
    BTreeMap::from([(
        REF_KEY.to_string(),
        reference_input(reference_envelope(), &REFERENCE),
    )])
}

fn refit(
    plan: &ExecutionPlan,
    references: &BTreeMap<String, ProcedureReferenceInput>,
    report: RoleReport,
) -> Result<(InitialFullRefitExecution, Seen)> {
    let (registry, seen) = controllers(report);
    let provider = ExplicitPhaseDataProvider::with_procedure_references(
        ControllerId::new("controller:data.provider").unwrap(),
        query_envelope(),
        Some(ids(&QUERY)),
        references.clone(),
    )?;
    let execution = execute_initial_full_refit_with_procedure_references(
        InitialFullRefitExecutionInput {
            package_id: "package:fixture.reference".into(),
            run_id: RunId::new("run:fixture.reference").unwrap(),
            plan,
            training_envelope: &query_envelope(),
            training_sample_ids: &ids(&QUERY),
            controllers: &registry,
            data_provider: &provider,
            root_seed: Some(7),
            resource_limits: None,
            scheduler: InitialRefitScheduler::Sequential,
        },
        references,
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

fn cohort_envelope(package: &InitialFullRefitPackage, rows: &[&str]) -> ExternalDataPlanEnvelope {
    let cohort = PredictCohort::from_relations(
        PredictCohortRole::Inference,
        relations(rows),
        vec!["y".into()],
        "9".repeat(64),
        None,
    )
    .unwrap();
    package.predict_envelope(cohort).unwrap()
}

fn predict(
    package: &InitialFullRefitPackage,
    cohort: &ExternalDataPlanEnvelope,
    references: &BTreeMap<String, ExternalDataPlanEnvelope>,
) -> Result<(InitialRefitReplayExecution, Seen)> {
    let (registry, seen) = controllers(RoleReport::Honest);
    let provider = ExplicitPhaseDataProvider::with_procedure_references(
        ControllerId::new("controller:data.provider").unwrap(),
        cohort.clone(),
        None,
        package.procedure_reference_inputs(references)?,
    )?;
    let output_ids = vec![format!("output:{NODE}:reference")];
    let store = InMemoryArtifactStore::new();
    let execution = execute_initial_full_refit_prediction_with_procedure_references(
        InitialRefitReplayInput {
            package,
            envelope: cohort,
            output_ids: &output_ids,
            run_id: RunId::new("run:fixture.reference.predict").unwrap(),
            controllers: &registry,
            data_provider: &provider,
            artifact_store: &store,
        },
        references,
    )?;
    Ok((execution, seen))
}

#[test]
fn reference_role_is_bound_recorded_and_replayed_against_the_refit_reference() {
    let plan = plan();
    assert!(is_procedure_only_plan(&plan).unwrap());
    assert_eq!(
        procedure_reference_keys(&plan)
            .unwrap()
            .into_iter()
            .collect::<Vec<_>>(),
        [REF_KEY]
    );
    let (execution, seen) = refit(&plan, &references(), RoleReport::Honest).unwrap();
    // The host received the query rows on `x` and the reference rows on the
    // role port, each in its stated order.
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].1["data:x"], ids(&QUERY));
    assert_eq!(seen[0].1["data:x_reference"], ids(&REFERENCE));

    let package = execution.package;
    package.validate().unwrap();
    assert!(package.artifacts.is_empty() && package.data_identities.is_empty());
    let keys = package
        .input_data_identities
        .iter()
        .map(|identity| identity.requirement_key.as_str())
        .collect::<Vec<_>>();
    assert_eq!(keys, [X_KEY, REF_KEY]);
    assert_eq!(
        package.input_data_identities[1].data_content_fingerprint,
        "f".repeat(64)
    );
    assert_eq!(package.procedure_references.len(), 1);
    assert_eq!(package.procedure_references[0].sample_ids, ids(&REFERENCE));

    let record = execution.procedure_record.unwrap();
    record.validate_against(&package).unwrap();
    let result = &record.procedure_results[0];
    assert_eq!(result.sample_ids, ids(&QUERY));
    assert_eq!(result.role_inputs["target_domain"], "x_reference");
    assert_eq!(result.role_sample_ids["target_domain"], ids(&REFERENCE));
    // The record and package survive a JSON round trip through the owner parser.
    let record_json = serde_json::to_string(&record).unwrap();
    let package_json = serde_json::to_string(&package).unwrap();
    validate_initial_refit_procedure_record_json(
        &record_json,
        Some(&package_json),
        Some(&record_json),
    )
    .unwrap();

    // A re-fit on a reordered reference is another result: the order is closed.
    let mut reordered = references();
    reordered.get_mut(REF_KEY).unwrap().sample_ids.reverse();
    let (other, _) = refit(&plan, &reordered, RoleReport::Honest).unwrap();
    let other = other.procedure_record.unwrap();
    refused(
        record.validate_reproduction(&other),
        "different training rows or data",
    );

    // PREDICT scores a new cohort against the recorded REFIT reference.
    let cohort = cohort_envelope(&package, &["new:1", "new:2"]);
    let reference_envelopes = BTreeMap::from([(REF_KEY.to_string(), reference_envelope())]);
    let (replay, seen) = predict(&package, &cohort, &reference_envelopes).unwrap();
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen[0].0, Phase::Predict);
    assert_eq!(seen[0].1["data:x"], ids(&["new:1", "new:2"]));
    assert_eq!(seen[0].1["data:x_reference"], ids(&REFERENCE));
    let result = &replay.outcome.procedure_results[0];
    assert_eq!(result.phase, Phase::Predict);
    assert_eq!(result.role_sample_ids["target_domain"], ids(&REFERENCE));
}

#[test]
fn reference_role_negative_controls_refuse_before_or_at_dispatch() {
    let plan = plan();
    // Missing reference input.
    refused(
        refit(&plan, &BTreeMap::new(), RoleReport::Honest),
        "cover exactly the role inputs",
    );
    // Swapped inputs: the query envelope offered as the reference.
    let swapped = BTreeMap::from([(
        REF_KEY.to_string(),
        reference_input(query_envelope(), &QUERY),
    )]);
    refused(
        refit(&plan, &swapped, RoleReport::Honest),
        "same schema, plan and relation",
    );
    // A reference that differs from its binding (another plan view).
    let other_view = BTreeMap::from([(
        REF_KEY.to_string(),
        reference_input(envelope('a', 'd', 'f', &REFERENCE), &REFERENCE),
    )]);
    refused(
        refit(&plan, &other_view, RoleReport::Honest),
        "fingerprint mismatch",
    );
    // Mismatched reference IDs: not an exact order of its relations.
    let mismatched = BTreeMap::from([(
        REF_KEY.to_string(),
        reference_input(reference_envelope(), &["ref:a", "ref:b", "ref:c", "ref:x"]),
    )]);
    refused(
        refit(&plan, &mismatched, RoleReport::Honest),
        "exact unique ordering",
    );
    // Pooling: a query row inside the reference population.
    let mut pooled_rows = REFERENCE.to_vec();
    pooled_rows.push("query:1");
    let pooled_envelope = envelope('a', 'e', 'f', &pooled_rows);
    let mut pooled_dsl = dsl(json!({"target_domain": "x_reference"}));
    pooled_dsl["data_bindings"][1] = binding("x_reference", &pooled_envelope);
    let pooled_plan = plan_with(&pooled_dsl, admitting()).unwrap();
    let pooled = BTreeMap::from([(
        REF_KEY.to_string(),
        reference_input(pooled_envelope, &pooled_rows),
    )]);
    refused(
        refit(&pooled_plan, &pooled, RoleReport::Honest),
        "never pooled",
    );
    // The host must report the rows of its role, in the order it received them.
    refused(
        refit(&plan, &references(), RoleReport::Omitted),
        "exactly its requested roles",
    );
    refused(
        refit(&plan, &references(), RoleReport::Reversed),
        "differs from its binding, declaration, phase or rows",
    );

    // PREDICT: the cohort is never pooled into the reference, and the reference
    // must be the recorded REFIT population.
    let (execution, _) = refit(&plan, &references(), RoleReport::Honest).unwrap();
    let package = execution.package;
    let reference_envelopes = BTreeMap::from([(REF_KEY.to_string(), reference_envelope())]);
    let pooled_cohort = cohort_envelope(&package, &["new:1", "ref:a"]);
    refused(
        predict(&package, &pooled_cohort, &reference_envelopes),
        "shares a sample or origin",
    );
    let cohort = cohort_envelope(&package, &["new:1"]);
    refused(
        predict(&package, &cohort, &BTreeMap::new()),
        "re-bind exactly the recorded procedure references",
    );
    let mut changed = reference_envelope();
    changed.data_content_fingerprint = Some("0".repeat(64));
    refused(
        predict(
            &package,
            &cohort,
            &BTreeMap::from([(REF_KEY.to_string(), changed)]),
        ),
        "differs from the recorded REFIT reference",
    );
    // The X-only entry point cannot replay a package that records a reference.
    let (registry, _) = controllers(RoleReport::Honest);
    let provider = ExplicitPhaseDataProvider::new(
        ControllerId::new("controller:data.provider").unwrap(),
        cohort.clone(),
        None,
    )
    .unwrap();
    let output_ids = vec![format!("output:{NODE}:reference")];
    refused(
        execute_initial_full_refit_prediction(InitialRefitReplayInput {
            package: &package,
            envelope: &cohort,
            output_ids: &output_ids,
            run_id: RunId::new("run:fixture.reference.predict").unwrap(),
            controllers: &registry,
            data_provider: &provider,
            artifact_store: &InMemoryArtifactStore::new(),
        }),
        "re-bind exactly the recorded procedure references",
    );

    // A package whose recorded reference rows were altered is refused.
    let mut forged = serde_json::to_value(&package).unwrap();
    forged["procedure_references"][0]["sample_ids"] = json!(["ref:a", "ref:b", "ref:c", "ref:d"]);
    let forged: InitialFullRefitPackage = serde_json::from_value(forged).unwrap();
    assert!(forged.validate().is_err());
}

#[test]
fn reference_role_admission_follows_the_controller_manifest() {
    let roles = json!({"target_domain": "x_reference"});
    // A controller that admits the procedure only without roles.
    let mut x_only = manifest(json!({}));
    x_only.terminal_procedures.insert(REFERENCE_OP.into());
    refused(
        plan_with(&dsl(roles.clone()), x_only),
        "not admitted with input roles",
    );
    // A procedure that requires a role is not admitted without it.
    let required = manifest(json!({REFERENCE_OP: {"target_domain": "required"}}));
    let mut unbound_dsl = dsl(json!({}));
    unbound_dsl["data_bindings"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    refused(
        plan_with(&unbound_dsl, required),
        "is not admitted by controller",
    );
    // Unknown roles never reach the controller manifest or the graph.
    let error = message(plan_with(
        &dsl(json!({"sample_weight": "x_reference"})),
        admitting(),
    ));
    assert!(error.contains("not routable"), "{error}");
    let invalid = manifest(json!({REFERENCE_OP: {"sample_weight": "optional"}}));
    refused(invalid.validate(), "routable role");
    // The role port must be directly bound and fed by no edge.
    let mut unbound_reference = dsl(roles);
    unbound_reference["data_bindings"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    refused(
        plan_with(&unbound_reference, admitting()),
        "must be directly bound by a data binding",
    );
    // Only a chart reads a role.
    let mut model = dsl(json!({"target_domain": "x_reference"}));
    model["steps"][0]["kind"] = json!("model");
    assert!(plan_with(&model, admitting()).is_err());
}
