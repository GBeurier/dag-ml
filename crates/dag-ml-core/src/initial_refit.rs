//! Closed package for an initial, no-splitter full refit.
//!
//! This family has no CV parent, selection result, OOF cache or score. It is
//! deliberately distinct from the parent-bound portable refit Package V3.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::canonical::{parse_typed_json, signature};
use crate::data::{data_binding_requirement_key, relation_identities, ProcedureReferenceInput};
use crate::error::{DagMlError, Result};
use crate::graph::{NodeKind, PortKind};
use crate::ids::{ControllerId, NodeId, RunId, SampleId, VariantId};
use crate::phase::Phase;
use crate::relation::Relations;
use crate::runtime::{
    ArtifactBackend, ArtifactMaterializationRequest, HandleKind, HandleRef, InMemoryArtifactStore,
    NodeResult, ParallelScheduler, RunContext, RuntimeArtifactStore, RuntimeControllerRegistry,
    RuntimeDataProvider, SequentialScheduler,
};
use crate::state_bytes::{signed_form, FittedStates, StatesBeside};
use crate::terminal_prediction::validate_terminal_prediction_selector;
use crate::terminal_procedure::{
    hash_procedure_outputs, terminal_procedure_specs, ProcedureOutput, TerminalProcedureRequest,
    TerminalProcedureResult, TerminalProcedureSpec,
};
use crate::training::{ArtifactLoadMode, TrainingDataIdentity};
use crate::{
    require_terminal_predict_cohort, DataBinding, ExecutionPlan, ExternalDataPlanEnvelope,
    PredictCohort, PredictCohortRole, PredictionBlock, PredictionPartition, RefitArtifactRecord,
    ReplayDataIdentity, ScoreSet, TerminalPredictionSelector, TrainingResourceLimits,
};

/// Version 2 has its states in base64 or beside its JSON, and signs their SHA-256 and size
/// alone.
pub const INITIAL_FULL_REFIT_PACKAGE_SCHEMA_VERSION: u32 = 2;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialRefitOutput {
    pub output_id: String,
    pub node_id: NodeId,
    pub port_name: String,
}

/// Package binding of one terminal procedure port and the digest of its REFIT
/// result, computed during the capture, before the package fingerprint. The
/// package therefore closes the exact ordered typed outputs without storing
/// them.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialRefitProcedureOutput {
    pub output_id: String,
    pub node_id: NodeId,
    pub port_name: String,
    /// [`InitialRefitProcedureResult::compute_result_fingerprint`] of the REFIT result.
    pub result_fingerprint: String,
}

impl InitialRefitProcedureOutput {
    pub fn binding(&self) -> InitialRefitOutput {
        InitialRefitOutput {
            output_id: self.output_id.clone(),
            node_id: self.node_id.clone(),
            port_name: self.port_name.clone(),
        }
    }
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// A procedure-only plan has only `chart` nodes and declares at least one
/// terminal procedure. Charts fit nothing, fit on no target and emit no
/// prediction, so its capture publishes no fitted state: the results and the
/// recipe are the whole evidence. Every chart procedure must observe a
/// directly bound raw input. Rechecking that requirement here prevents
/// package and capture paths from classifying a plan whose procedure reads
/// derived content as results-only.
pub fn is_procedure_only_plan(plan: &ExecutionPlan) -> Result<bool> {
    let graph = &plan.graph_plan.graph;
    if !graph.nodes.iter().all(|node| node.kind == NodeKind::Chart)
        || procedure_output_bindings(plan)?.is_empty()
    {
        return Ok(false);
    }
    for node in &graph.nodes {
        let bindings = plan
            .node_plans
            .get(&node.id)
            .map(|node_plan| node_plan.data_bindings.as_slice())
            .unwrap_or(&[]);
        crate::terminal_procedure::validate_chart_procedure_inputs(graph, node, bindings)?;
    }
    Ok(true)
}

pub fn is_data_only_plan(plan: &ExecutionPlan) -> bool {
    let graph = &plan.graph_plan.graph;
    !graph.nodes.iter().any(|node| node.kind == NodeKind::Model)
        && graph.nodes.iter().any(|node| {
            node.kind.is_data_refit_step() && !plan.terminal_data_output_ports(&node.id).is_empty()
        })
}

fn refit_output_rows_match(
    plan: &ExecutionPlan,
    phase: Phase,
    actual: &[SampleId],
    input: &[SampleId],
) -> bool {
    if phase == Phase::Refit && is_data_only_plan(plan) {
        let mut ordered = input.iter();
        return !actual.is_empty() && actual.iter().all(|id| ordered.any(|row| row == id));
    }
    actual == input
}

/// Ordered reference rows of one chart procedure role port of a
/// procedure-only plan (see
/// [`crate::terminal_procedure::chart_procedure_role_ports`]), keyed by its
/// binding requirement key. Its content identity is the
/// `input_data_identities` entry with the same key; these are the rows, in the
/// order every REFIT and PREDICT invocation sends them. They share no sample
/// or origin with the training rows, nor with a PREDICT cohort.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialRefitProcedureReference {
    pub requirement_key: String,
    pub sample_ids: Vec<SampleId>,
    pub relations: Relations,
}

/// Requirement keys of the data bindings of chart procedure role ports.
pub fn procedure_reference_keys(plan: &ExecutionPlan) -> Result<BTreeSet<String>> {
    let mut keys = BTreeSet::new();
    for node in &plan.graph_plan.graph.nodes {
        if node.kind != NodeKind::Chart {
            continue;
        }
        let ports = crate::terminal_procedure::chart_procedure_role_ports(node)?;
        keys.extend(
            ports
                .iter()
                .map(|port| data_binding_requirement_key(&node.id, port)),
        );
    }
    Ok(keys)
}

/// Requirement keys of the data bindings of chart procedure row-paired role
/// ports ([`crate::terminal_procedure::chart_procedure_paired_ports`]), a
/// subset of [`procedure_reference_keys`]. Their recorded rows are exactly
/// the training rows, in order.
pub fn procedure_paired_keys(plan: &ExecutionPlan) -> Result<BTreeSet<String>> {
    let mut keys = BTreeSet::new();
    for node in &plan.graph_plan.graph.nodes {
        if node.kind != NodeKind::Chart {
            continue;
        }
        keys.extend(
            crate::terminal_procedure::chart_procedure_paired_ports(node)?
                .iter()
                .map(|port| data_binding_requirement_key(&node.id, port)),
        );
    }
    Ok(keys)
}

/// Requirement keys of the chart procedure inputs read with a target role
/// (see [`crate::terminal_procedure::chart_procedure_target_ports`]). Their
/// envelope must attest target content: the training envelope in REFIT, an
/// `external_test` predict cohort in PREDICT.
pub fn procedure_target_keys(plan: &ExecutionPlan) -> Result<BTreeSet<String>> {
    let mut keys = BTreeSet::new();
    for node in &plan.graph_plan.graph.nodes {
        keys.extend(
            crate::terminal_procedure::chart_procedure_target_ports(node)?
                .iter()
                .map(|port| data_binding_requirement_key(&node.id, port)),
        );
    }
    Ok(keys)
}

fn target_proof_error(key: &str, scope: &str) -> DagMlError {
    package_error(format!(
        "chart procedure input `{key}` is read with a target role and requires {scope}"
    ))
}

/// Check the recorded role rows of a plan: exactly one entry per role port
/// binding, in key order, each an exact unique order of its own relations
/// with no excluded sample. A reference shares no sample or origin with the
/// training rows (`training` holds their sample and origin identities); a
/// row-paired role input holds exactly the training rows, in their order
/// (`training_order`). Only a procedure-only plan binds role ports.
fn validate_procedure_references(
    plan: &ExecutionPlan,
    references: &[InitialRefitProcedureReference],
    training: &BTreeSet<SampleId>,
    training_order: &[SampleId],
) -> Result<()> {
    let keys = procedure_reference_keys(plan)?;
    let paired_keys = procedure_paired_keys(plan)?;
    if !keys.is_empty() && !is_procedure_only_plan(plan)? {
        return Err(package_error(
            "a chart procedure role input requires a procedure-only plan",
        ));
    }
    if references.len() != keys.len()
        || !references
            .iter()
            .map(|reference| &reference.requirement_key)
            .eq(keys.iter())
    {
        return Err(package_error(
            "initial full-refit procedure references do not exactly cover the role inputs of the plan",
        ));
    }
    for reference in references {
        reference.relations.validate()?;
        let ids = reference.sample_ids.iter().collect::<BTreeSet<_>>();
        if ids.is_empty()
            || ids.len() != reference.sample_ids.len()
            || ids
                != reference
                    .relations
                    .records
                    .iter()
                    .map(|record| &record.sample_id)
                    .collect::<BTreeSet<_>>()
            || !reference.relations.excluded_sample_ids().is_empty()
        {
            return Err(package_error(format!(
                "initial full-refit procedure reference `{}` rows differ from its relations",
                reference.requirement_key
            )));
        }
        if paired_keys.contains(&reference.requirement_key) {
            if reference.sample_ids != training_order {
                return Err(package_error(format!(
                    "initial full-refit row-paired procedure role input `{}` rows differ from the training rows",
                    reference.requirement_key
                )));
            }
            continue;
        }
        if relation_identities(Some(&reference.relations))
            .iter()
            .any(|id| training.contains(id))
        {
            return Err(package_error(format!(
                "initial full-refit procedure reference `{}` shares a sample or origin with the procedure rows",
                reference.requirement_key
            )));
        }
    }
    Ok(())
}

/// Reference rows by chart node and role port.
fn reference_rows<'a>(
    plan: &ExecutionPlan,
    references: &'a [InitialRefitProcedureReference],
) -> BTreeMap<(NodeId, String), &'a [SampleId]> {
    plan.node_plans
        .values()
        .flat_map(|node| node.data_bindings.iter())
        .filter_map(|binding| {
            let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
            references
                .iter()
                .find(|reference| reference.requirement_key == key)
                .map(|reference| {
                    (
                        (binding.node_id.clone(), binding.input_name.clone()),
                        reference.sample_ids.as_slice(),
                    )
                })
        })
        .collect()
}

/// Common view of the training and the input content identities.
struct ContentIdentity<'a> {
    requirement_key: &'a str,
    schema: &'a str,
    plan: &'a str,
    relation: &'a str,
    data: &'a str,
    target: Option<&'a str>,
}

/// Validate the identities a plan requires and return their common view: the
/// training identities, or the input identities of a procedure-only plan.
fn content_identities<'a>(
    plan: &ExecutionPlan,
    training: &'a [TrainingDataIdentity],
    inputs: &'a [ReplayDataIdentity],
) -> Result<Vec<ContentIdentity<'a>>> {
    if is_data_only_plan(plan) || is_procedure_only_plan(plan)? {
        if !training.is_empty() {
            return Err(package_error(
                "a model-less initial full refit requires input_data_identities",
            ));
        }
        inputs
            .iter()
            .map(|identity| {
                identity.validate()?;
                Ok(ContentIdentity {
                    requirement_key: &identity.requirement_key,
                    schema: &identity.schema_fingerprint,
                    plan: &identity.plan_fingerprint,
                    relation: &identity.relation_fingerprint,
                    data: &identity.data_content_fingerprint,
                    target: identity.target_content_fingerprint.as_deref(),
                })
            })
            .collect()
    } else {
        if !inputs.is_empty() {
            return Err(package_error(
                "only a procedure-only initial full refit or a data-only initial full refit records input_data_identities",
            ));
        }
        training
            .iter()
            .map(|identity| {
                identity.validate()?;
                Ok(ContentIdentity {
                    requirement_key: &identity.requirement_key,
                    schema: &identity.schema_fingerprint,
                    plan: &identity.plan_fingerprint,
                    relation: &identity.relation_fingerprint,
                    data: &identity.data_content_fingerprint,
                    target: Some(&identity.target_content_fingerprint),
                })
            })
            .collect()
    }
}

/// Input identity of one binding of a procedure-only plan, from the training
/// envelope: relation and feature content must be attested; a target proof is
/// kept only when attested. A provider that attests a training identity must
/// agree with it.
fn procedure_input_identity(
    binding: &DataBinding,
    envelope: &ExternalDataPlanEnvelope,
    provider_identity: Option<&TrainingDataIdentity>,
) -> Result<ReplayDataIdentity> {
    binding.validate_envelope(envelope)?;
    let requirement_key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
    let attested = |value: &Option<String>, label: &str| {
        value.clone().ok_or_else(|| {
            package_error(format!(
                "initial full-refit procedure input `{requirement_key}` requires an attested {label} fingerprint"
            ))
        })
    };
    let mut identity = ReplayDataIdentity {
        requirement_key: requirement_key.clone(),
        schema_fingerprint: envelope.schema_fingerprint.clone(),
        plan_fingerprint: envelope.plan_fingerprint.clone(),
        relation_fingerprint: attested(&envelope.relation_fingerprint, "relation")?,
        data_content_fingerprint: attested(&envelope.data_content_fingerprint, "data content")?,
        target_content_fingerprint: envelope.target_content_fingerprint.clone(),
        identity_fingerprint: "0".repeat(64),
    };
    identity.identity_fingerprint = identity.compute_fingerprint()?;
    identity.validate()?;
    if let Some(provider) = provider_identity {
        if provider.schema_fingerprint != identity.schema_fingerprint
            || provider.plan_fingerprint != identity.plan_fingerprint
            || provider.relation_fingerprint != identity.relation_fingerprint
            || provider.data_content_fingerprint != identity.data_content_fingerprint
            || Some(&provider.target_content_fingerprint)
                != identity.target_content_fingerprint.as_ref()
        {
            return Err(package_error(
                "initial full-refit provider identity does not match binding",
            ));
        }
    }
    Ok(identity)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialRefitArtifact {
    pub record: RefitArtifactRecord,
    pub load_mode: ArtifactLoadMode,
}

/// Portable control evidence for one full-training run with no split.
/// Host artifacts remain explicit sidecars; raw native payloads are embedded.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialFullRefitPackage {
    pub schema_version: u32,
    pub package_id: String,
    pub run_id: RunId,
    pub effective_plan: ExecutionPlan,
    pub effective_plan_fingerprint: String,
    pub execution_root_seed: Option<u64>,
    pub scheduler: InitialRefitScheduler,
    pub resource_limits: Option<TrainingResourceLimits>,
    /// The sole concrete variant is an execution identity, not a CV selection.
    pub variant_id: VariantId,
    /// Empty, as `training_relations`, in a package without samples, the form of a model in a
    /// file: see [`Self::without_samples`].
    pub training_sample_ids: Vec<SampleId>,
    pub training_relations: Relations,
    /// Reusable training schema/plan authority; a fresh V2 cohort is attached for PREDICT. It has
    /// no relations in a package without samples.
    pub training_envelope: ExternalDataPlanEnvelope,
    /// Training content identities (feature and target proof) of a plan that
    /// fits or predicts. Empty for a procedure-only plan.
    pub data_identities: Vec<TrainingDataIdentity>,
    /// Input content identities of a procedure-only plan (see
    /// [`is_procedure_only_plan`]): it fits nothing and reads no target, so,
    /// as for replay inputs, the target proof is kept only when the envelope
    /// attests one, never replaced by a sentinel. Absent for other plans, so
    /// their bytes and fingerprints are unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_data_identities: Vec<ReplayDataIdentity>,
    /// Ordered reference rows of the chart procedure role ports, in key
    /// order. Absent when the plan binds no role, so other packages keep
    /// their bytes and fingerprints.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub procedure_references: Vec<InitialRefitProcedureReference>,
    pub outputs: Vec<InitialRefitOutput>,
    /// Terminal Data observations of model nodes. Absent for prediction-only
    /// plans, so their package bytes and fingerprints are unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data_outputs: Vec<InitialRefitOutput>,
    /// Terminal procedure ports of model nodes with the digest of their REFIT
    /// results. Absent when the plan declares none, so other packages keep
    /// their bytes and fingerprints. Result values are never stored here.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub procedure_outputs: Vec<InitialRefitProcedureOutput>,
    pub artifacts: Vec<InitialRefitArtifact>,
    #[serde(default, skip_serializing_if = "crate::state_bytes::stand_beside")]
    pub raw_artifact_payloads: FittedStates,
    pub package_fingerprint: String,
}

fn fingerprint<T: Serialize>(value: &T, field: Option<&str>) -> Result<String> {
    signature(value, field.as_slice(), "initial full-refit package")
}

fn package_error(message: impl Into<String>) -> DagMlError {
    DagMlError::RuntimeValidation(message.into())
}

fn output_bindings(plan: &ExecutionPlan) -> Vec<InitialRefitOutput> {
    let mut outputs = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .flat_map(|node| {
            node.ports
                .outputs
                .iter()
                .filter(|port| port.kind == PortKind::Prediction)
                .map(|port| InitialRefitOutput {
                    output_id: format!("output:{}:{}", node.id, port.name),
                    node_id: node.id.clone(),
                    port_name: port.name.clone(),
                })
        })
        .collect::<Vec<_>>();
    outputs.sort_by(|left, right| left.output_id.cmp(&right.output_id));
    outputs
}

fn data_output_bindings(plan: &ExecutionPlan) -> Vec<InitialRefitOutput> {
    let mut outputs = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .flat_map(|node| {
            plan.terminal_data_output_ports(&node.id)
                .into_iter()
                .map(|port_name| InitialRefitOutput {
                    output_id: format!("output:{}:{port_name}", node.id),
                    node_id: node.id.clone(),
                    port_name,
                })
        })
        .collect::<Vec<_>>();
    outputs.sort_by(|left, right| left.output_id.cmp(&right.output_id));
    outputs
}

fn procedure_output_bindings(plan: &ExecutionPlan) -> Result<Vec<InitialRefitOutput>> {
    let mut outputs = Vec::new();
    for node in &plan.graph_plan.graph.nodes {
        for port_name in terminal_procedure_specs(node)?.into_keys() {
            outputs.push(InitialRefitOutput {
                output_id: format!("output:{}:{port_name}", node.id),
                node_id: node.id.clone(),
                port_name,
            });
        }
    }
    outputs.sort_by(|left, right| left.output_id.cmp(&right.output_id));
    Ok(outputs)
}

fn procedure_spec(
    plan: &ExecutionPlan,
    binding: &InitialRefitOutput,
) -> Result<TerminalProcedureSpec> {
    let node = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| node.id == binding.node_id)
        .ok_or_else(|| package_error("initial full-refit procedure node is missing"))?;
    terminal_procedure_specs(node)?
        .remove(&binding.port_name)
        .ok_or_else(|| package_error("initial full-refit procedure declaration is missing"))
}

/// Typed result of one terminal procedure in one REFIT or PREDICT invocation:
/// its stage (node, port, input port, phase), its declaration, the identities
/// of its input rows in order and its outputs in their native order. It holds
/// no fitted state and no artifact.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialRefitProcedureResult {
    pub output_id: String,
    pub node_id: NodeId,
    pub port_name: String,
    pub phase: Phase,
    pub operator: String,
    pub input_port: String,
    pub params: BTreeMap<String, serde_json::Value>,
    pub sample_ids: Vec<SampleId>,
    /// Declared role ports (`role_inputs`). Absent when none.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub role_inputs: BTreeMap<String, String>,
    /// Ordered rows received for each role: the reference rows of a
    /// reference role, or the procedure rows of a target or row-paired role.
    /// The feature axis has no row IDs. Absent when none.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub role_sample_ids: BTreeMap<String, Vec<SampleId>>,
    pub outputs: Vec<ProcedureOutput>,
    /// Lossless digest of everything above; see [`Self::compute_result_fingerprint`].
    pub result_fingerprint: String,
}

/// TCV1 preimage of a result's identity and declaration.
#[derive(Serialize)]
struct ProcedureResultIdentity<'a> {
    output_id: &'a str,
    node_id: &'a NodeId,
    port_name: &'a str,
    phase: Phase,
    operator: &'a str,
    input_port: &'a str,
    params: &'a BTreeMap<String, serde_json::Value>,
    sample_ids: &'a [SampleId],
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    role_inputs: &'a BTreeMap<String, String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    role_sample_ids: &'a BTreeMap<String, Vec<SampleId>>,
}

impl InitialRefitProcedureResult {
    /// SHA-256 over a domain tag, the TCV1 fingerprint of the identity,
    /// declaration and ordered row IDs, then the lossless binary encoding of
    /// the ordered typed outputs (`hash_procedure_outputs`). Unlike TCV1, it
    /// distinguishes `-0.0` from `0.0` and NFC from NFD strings.
    pub fn compute_result_fingerprint(&self) -> Result<String> {
        let identity = fingerprint(
            &ProcedureResultIdentity {
                output_id: &self.output_id,
                node_id: &self.node_id,
                port_name: &self.port_name,
                phase: self.phase,
                operator: &self.operator,
                input_port: &self.input_port,
                params: &self.params,
                sample_ids: &self.sample_ids,
                role_inputs: &self.role_inputs,
                role_sample_ids: &self.role_sample_ids,
            },
            None,
        )?;
        let mut hasher = Sha256::new();
        hasher.update(b"DAGML-PROCEDURE-RESULT-V1\0");
        hasher.update(identity.as_bytes());
        hash_procedure_outputs(&mut hasher, &self.outputs);
        Ok(format!("{:x}", hasher.finalize()))
    }

    /// Check the result against its plan declaration, phase, invocation rows
    /// and its own digest.
    fn validate_in_plan(
        &self,
        plan: &ExecutionPlan,
        binding: &InitialRefitOutput,
        phase: Phase,
        expected_rows: &[SampleId],
        references: &[InitialRefitProcedureReference],
    ) -> Result<()> {
        let spec = procedure_spec(plan, binding)?;
        let rows = reference_rows(plan, references);
        let mut row_roles = spec
            .role_inputs
            .iter()
            .filter(|(role, _)| *role != crate::terminal_procedure::PROCEDURE_AXIS_ROLE);
        let roles_match = self.role_inputs == spec.role_inputs
            && self
                .role_sample_ids
                .keys()
                .eq(row_roles.clone().map(|(role, _)| role))
            && row_roles.all(|(role, port)| {
                // A target or row-paired role reads the values of the
                // procedure rows.
                let expected = if crate::terminal_procedure::is_procedure_target_role(role)
                    || crate::terminal_procedure::is_procedure_paired_role(role)
                {
                    Some(expected_rows)
                } else {
                    rows.get(&(binding.node_id.clone(), port.clone())).copied()
                };
                expected.is_some_and(|expected| {
                    self.role_sample_ids.get(role).map(Vec::as_slice) == Some(expected)
                })
            });
        if self.output_id != binding.output_id
            || self.node_id != binding.node_id
            || self.port_name != binding.port_name
            || self.phase != phase
            || self.operator != spec.operator
            || self.input_port != spec.input_port
            || self.params != spec.params
            || !refit_output_rows_match(plan, phase, &self.sample_ids, expected_rows)
            || !roles_match
        {
            return Err(package_error(format!(
                "initial full-refit procedure result `{}` differs from its binding, declaration, phase or rows",
                self.output_id
            )));
        }
        TerminalProcedureResult {
            port_name: self.port_name.clone(),
            sample_ids: self.sample_ids.clone(),
            outputs: self.outputs.clone(),
            role_sample_ids: self.role_sample_ids.clone(),
        }
        .validate()?;
        if self.result_fingerprint != self.compute_result_fingerprint()? {
            return Err(package_error(format!(
                "initial full-refit procedure result `{}` differs from its result_fingerprint",
                self.output_id
            )));
        }
        Ok(())
    }

    /// Check a result against its package binding, as `validate_in_plan`.
    fn validate_against(
        &self,
        package: &InitialFullRefitPackage,
        phase: Phase,
        expected_rows: &[SampleId],
    ) -> Result<()> {
        let binding = package
            .procedure_outputs
            .iter()
            .find(|binding| binding.output_id == self.output_id)
            .ok_or_else(|| package_error("initial full-refit procedure result has no binding"))?;
        self.validate_in_plan(
            &package.effective_plan,
            &binding.binding(),
            phase,
            expected_rows,
            &package.procedure_references,
        )
    }
}

pub const INITIAL_REFIT_PROCEDURE_RECORD_SCHEMA_VERSION: u32 = 1;

/// Results-only record of the terminal procedures of one REFIT capture.
///
/// It is usable without the package: it carries the declared recipe (the
/// effective plan, whose controller manifests name the runtime identity and
/// admitted procedures), the ordered training rows, the training data content
/// identities and each typed result with its digest. It carries no fitted
/// state, artifact, payload or handle. A cold re-fit of the same recipe from
/// the stored inputs yields a second record that must reproduce it exactly
/// ([`Self::validate_reproduction`]). With the package, the result digests
/// must equal `procedure_outputs[*].result_fingerprint`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialRefitProcedureRecord {
    pub schema_version: u32,
    pub package_id: String,
    pub package_fingerprint: String,
    pub run_id: RunId,
    /// The declared recipe, copied from the package.
    pub effective_plan: ExecutionPlan,
    pub effective_plan_fingerprint: String,
    /// REFIT input rows, in order.
    pub training_sample_ids: Vec<SampleId>,
    /// Content identities of the training data, copied from the package.
    pub data_identities: Vec<TrainingDataIdentity>,
    /// Input content identities of a procedure-only plan, copied from the
    /// package; absent otherwise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_data_identities: Vec<ReplayDataIdentity>,
    /// Ordered reference rows of the chart procedure role ports, copied from
    /// the package; absent when the plan binds no role.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub procedure_references: Vec<InitialRefitProcedureReference>,
    pub procedure_results: Vec<InitialRefitProcedureResult>,
    pub record_fingerprint: String,
}

impl InitialRefitProcedureRecord {
    pub fn compute_fingerprint(&self) -> Result<String> {
        fingerprint(self, Some("record_fingerprint"))
    }

    /// Parse a record, check its fingerprint against the original JSON and
    /// validate it on its own.
    pub fn from_json(json: &str) -> Result<Self> {
        let raw = parse_typed_json(json)
            .map_err(|error| {
                package_error(format!(
                    "initial full-refit procedure record is not TCV1: {error}"
                ))
            })?
            .fingerprint_without("record_fingerprint")
            .map_err(|error| {
                package_error(format!(
                    "initial full-refit procedure record fingerprint preimage is invalid: {error}"
                ))
            })?;
        let record: Self = serde_json::from_str(json)?;
        if record.record_fingerprint != raw {
            return Err(package_error(
                "initial full-refit procedure record fingerprint does not match original JSON",
            ));
        }
        record.validate()?;
        Ok(record)
    }

    /// Standalone validation, without the package or any fitted state: the
    /// recipe and its fingerprint, the data identities of its bindings, one
    /// REFIT result per declared procedure in binding order, on the training
    /// rows, each matching its declaration and digest.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != INITIAL_REFIT_PROCEDURE_RECORD_SCHEMA_VERSION {
            return Err(package_error(
                "initial full-refit procedure record has unsupported schema_version",
            ));
        }
        RunId::new(self.package_id.clone())?;
        if !is_sha256_hex(&self.package_fingerprint) {
            return Err(package_error(
                "initial full-refit procedure record package_fingerprint is not SHA-256",
            ));
        }
        self.effective_plan.validate()?;
        if self.effective_plan_fingerprint != fingerprint(&self.effective_plan, None)? {
            return Err(package_error(
                "initial full-refit procedure record effective plan fingerprint mismatch",
            ));
        }
        let samples = self.training_sample_ids.iter().collect::<BTreeSet<_>>();
        if samples.is_empty() || samples.len() != self.training_sample_ids.len() {
            return Err(package_error(
                "initial full-refit procedure record training_sample_ids must be non-empty and unique",
            ));
        }
        validate_plan_data_identities(
            &self.effective_plan,
            &self.data_identities,
            &self.input_data_identities,
        )?;
        validate_procedure_references(
            &self.effective_plan,
            &self.procedure_references,
            &self.training_sample_ids.iter().cloned().collect(),
            &self.training_sample_ids,
        )?;
        let bindings = procedure_output_bindings(&self.effective_plan)?;
        if bindings.is_empty() || bindings.len() != self.procedure_results.len() {
            return Err(package_error(
                "initial full-refit procedure record needs one result per declared procedure",
            ));
        }
        for (result, binding) in self.procedure_results.iter().zip(&bindings) {
            result.validate_in_plan(
                &self.effective_plan,
                binding,
                Phase::Refit,
                &self.training_sample_ids,
                &self.procedure_references,
            )?;
        }
        if self.record_fingerprint != self.compute_fingerprint()? {
            return Err(package_error(
                "initial full-refit procedure record fingerprint mismatch",
            ));
        }
        Ok(())
    }

    /// Validate the record and bind it to its package: same identity, recipe,
    /// rows and data, and each result digest equal to the digest the package
    /// closed during the capture.
    pub fn validate_against(&self, package: &InitialFullRefitPackage) -> Result<()> {
        self.validate()?;
        package.validate()?;
        if self.package_id != package.package_id
            || self.package_fingerprint != package.package_fingerprint
            || self.run_id != package.run_id
            || self.effective_plan_fingerprint != package.effective_plan_fingerprint
            || self.training_sample_ids != package.training_sample_ids
            || self.data_identities != package.data_identities
            || self.input_data_identities != package.input_data_identities
            || self.procedure_references != package.procedure_references
            || self.procedure_results.len() != package.procedure_outputs.len()
            || self
                .procedure_results
                .iter()
                .zip(&package.procedure_outputs)
                .any(|(result, binding)| {
                    result.output_id != binding.output_id
                        || result.result_fingerprint != binding.result_fingerprint
                })
        {
            return Err(package_error(
                "initial full-refit procedure record differs from its package",
            ));
        }
        Ok(())
    }

    /// Check that `reproduction`, the record of a cold re-fit of the same
    /// recipe from the stored inputs, reproduces this record exactly: same
    /// recipe fingerprint (hence controller and runtime identity), rows and
    /// data identities, and bit-identical ordered typed outputs. Package and
    /// run IDs may differ.
    pub fn validate_reproduction(&self, reproduction: &Self) -> Result<()> {
        self.validate()?;
        reproduction.validate()?;
        if self.effective_plan_fingerprint != reproduction.effective_plan_fingerprint {
            return Err(package_error(
                "initial full-refit procedure re-fit uses a different recipe or controller identity",
            ));
        }
        if self.training_sample_ids != reproduction.training_sample_ids
            || self.data_identities != reproduction.data_identities
            || self.input_data_identities != reproduction.input_data_identities
            || self.procedure_references != reproduction.procedure_references
        {
            return Err(package_error(
                "initial full-refit procedure re-fit uses different training rows or data",
            ));
        }
        for (archived, fresh) in self
            .procedure_results
            .iter()
            .zip(&reproduction.procedure_results)
        {
            if archived.result_fingerprint != fresh.result_fingerprint {
                let output = archived
                    .outputs
                    .iter()
                    .zip(&fresh.outputs)
                    .find(|(left, right)| left != right)
                    .map(|(left, _)| left.name().to_string())
                    .unwrap_or_else(|| "output list".to_string());
                return Err(package_error(format!(
                    "initial full-refit procedure `{}` re-fit differs at `{output}`",
                    archived.output_id
                )));
            }
        }
        Ok(())
    }
}

/// Validate a results-only procedure record from its JSON, optionally bound to
/// its package and optionally against the record of a cold re-fit. This single
/// entry point backs every binding (PyO3, C ABI, WASM and CLI).
pub fn validate_initial_refit_procedure_record_json(
    record_json: &str,
    package_json: Option<&str>,
    reproduction_json: Option<&str>,
) -> Result<InitialRefitProcedureRecord> {
    let record = InitialRefitProcedureRecord::from_json(record_json)?;
    if let Some(package_json) = package_json {
        record.validate_against(&InitialFullRefitPackage::from_json(package_json)?)?;
    }
    if let Some(reproduction_json) = reproduction_json {
        record
            .validate_reproduction(&InitialRefitProcedureRecord::from_json(reproduction_json)?)?;
    }
    Ok(record)
}

/// Data identities must cover the plan's data bindings exactly, sorted, each
/// valid and naming the binding's schema, plan and relation fingerprints.
fn validate_plan_data_identities(
    plan: &ExecutionPlan,
    training: &[TrainingDataIdentity],
    inputs: &[ReplayDataIdentity],
) -> Result<()> {
    let identities = content_identities(plan, training, inputs)?;
    let bindings = plan
        .node_plans
        .values()
        .flat_map(|node| node.data_bindings.iter())
        .collect::<Vec<_>>();
    let expected = bindings
        .iter()
        .map(|binding| data_binding_requirement_key(&binding.node_id, &binding.input_name))
        .collect::<BTreeSet<_>>();
    if expected.is_empty()
        || expected.len() != identities.len()
        || !identities
            .windows(2)
            .all(|pair| pair[0].requirement_key < pair[1].requirement_key)
    {
        return Err(package_error(
            "initial full-refit data identities do not exactly cover plan bindings",
        ));
    }
    for identity in &identities {
        let binding = bindings
            .iter()
            .find(|binding| {
                data_binding_requirement_key(&binding.node_id, &binding.input_name)
                    == identity.requirement_key
            })
            .ok_or_else(|| package_error("initial full-refit data identity has no plan binding"))?;
        if identity.schema != binding.schema_fingerprint
            || identity.plan != binding.plan_fingerprint
            || Some(identity.relation) != binding.relation_fingerprint.as_deref()
        {
            return Err(package_error(
                "initial full-refit data identity differs from plan or relations",
            ));
        }
    }
    Ok(())
}

/// Add `procedure_record` to a binding's REFIT outcome only when the package
/// declares procedures, so other outcomes keep their exact shape.
pub fn attach_initial_refit_procedure_record(
    mut outcome: serde_json::Value,
    record: Option<&InitialRefitProcedureRecord>,
) -> Result<serde_json::Value> {
    if let Some(record) = record {
        let object = outcome
            .as_object_mut()
            .ok_or_else(|| package_error("initial full-refit outcome must be a JSON object"))?;
        object.insert("procedure_record".into(), serde_json::to_value(record)?);
    }
    Ok(outcome)
}

/// Add the execution's `node_timings` next to the package of an initial
/// full-refit outcome object; omitted when empty. Never part of the package.
pub fn attach_initial_refit_node_timings(
    mut outcome: serde_json::Value,
    timings: &[crate::runtime::NodeTiming],
) -> Result<serde_json::Value> {
    if !timings.is_empty() {
        let object = outcome
            .as_object_mut()
            .ok_or_else(|| package_error("initial full-refit outcome must be a JSON object"))?;
        object.insert("node_timings".into(), serde_json::to_value(timings)?);
    }
    Ok(outcome)
}

/// Explicit per-node request for the selected terminal procedures.
fn procedure_selection(
    plan: &ExecutionPlan,
    bindings: &[&InitialRefitOutput],
) -> Result<BTreeMap<NodeId, Vec<TerminalProcedureRequest>>> {
    let mut selection = BTreeMap::<NodeId, Vec<TerminalProcedureRequest>>::new();
    for binding in bindings {
        let spec = procedure_spec(plan, binding)?;
        selection
            .entry(binding.node_id.clone())
            .or_default()
            .push(TerminalProcedureRequest::new(&binding.port_name, &spec));
    }
    Ok(selection)
}

/// Collect the selected procedure results of one phase execution. Their input
/// rows must be the invocation's rows, in order.
fn collect_procedure_results(
    plan: &ExecutionPlan,
    bindings: &[&InitialRefitOutput],
    results: &[NodeResult],
    phase: Phase,
    expected_rows: &[SampleId],
    references: &[InitialRefitProcedureReference],
) -> Result<Vec<InitialRefitProcedureResult>> {
    let mut collected = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let mut produced = results
            .iter()
            .filter(|result| result.node_id == binding.node_id)
            .flat_map(|result| result.procedure_results.iter())
            .filter(|result| result.port_name == binding.port_name);
        let (Some(result), None) = (produced.next(), produced.next()) else {
            return Err(package_error(format!(
                "initial full-refit procedure `{}` needs exactly one result",
                binding.output_id
            )));
        };
        if !refit_output_rows_match(plan, phase, &result.sample_ids, expected_rows) {
            return Err(package_error(format!(
                "initial full-refit procedure `{}` did not receive the invocation rows in order",
                binding.output_id
            )));
        }
        let spec = procedure_spec(plan, binding)?;
        let mut collected_result = InitialRefitProcedureResult {
            output_id: binding.output_id.clone(),
            node_id: binding.node_id.clone(),
            port_name: binding.port_name.clone(),
            phase,
            operator: spec.operator,
            input_port: spec.input_port,
            params: spec.params,
            sample_ids: result.sample_ids.clone(),
            role_inputs: spec.role_inputs,
            role_sample_ids: result.role_sample_ids.clone(),
            outputs: result.outputs.clone(),
            result_fingerprint: String::new(),
        };
        collected_result.result_fingerprint = collected_result.compute_result_fingerprint()?;
        collected_result.validate_in_plan(plan, binding, phase, expected_rows, references)?;
        collected.push(collected_result);
    }
    Ok(collected)
}

/// Typed terminal Data observation of one REFIT or PREDICT invocation. The
/// core attests its producer, phase, declared representation and row identity;
/// the buffer itself stays behind the controller-owned handle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialRefitDataOutput {
    pub output_id: String,
    pub node_id: NodeId,
    pub port_name: String,
    pub phase: Phase,
    pub representation: Option<String>,
    /// Row identity of the opaque buffer, in row order.
    pub sample_ids: Vec<SampleId>,
}

/// A typed data observation and its invocation-local, controller-owned handle.
/// The host resolves and releases the handle; it is never package evidence.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialRefitDataOutputHandle {
    pub output: InitialRefitDataOutput,
    pub handle: HandleRef,
}

/// Add `data_outputs` to a binding's JSON outcome only when one was selected,
/// so prediction-only outcomes keep their exact shape in every host.
pub fn attach_initial_refit_data_outputs(
    mut outcome: serde_json::Value,
    data_outputs: &[InitialRefitDataOutputHandle],
) -> Result<serde_json::Value> {
    if !data_outputs.is_empty() {
        let object = outcome
            .as_object_mut()
            .ok_or_else(|| package_error("initial full-refit outcome must be a JSON object"))?;
        object.insert("data_outputs".into(), serde_json::to_value(data_outputs)?);
    }
    Ok(outcome)
}

/// Explicit per-node request for the selected terminal Data ports.
fn data_output_selection(bindings: &[&InitialRefitOutput]) -> BTreeMap<NodeId, Vec<String>> {
    let mut selection = BTreeMap::<NodeId, Vec<String>>::new();
    for binding in bindings {
        selection
            .entry(binding.node_id.clone())
            .or_default()
            .push(binding.port_name.clone());
    }
    selection
}

/// Collect the selected terminal Data outputs from one phase execution and
/// check their handles and row identity against the scheduler-derived views.
fn collect_data_outputs(
    plan: &ExecutionPlan,
    bindings: &[&InitialRefitOutput],
    results: &[NodeResult],
    context: &RunContext,
    phase: Phase,
    expected_rows: &[SampleId],
) -> Result<Vec<InitialRefitDataOutputHandle>> {
    let mut outputs = Vec::with_capacity(bindings.len());
    for binding in bindings {
        let mut produced = results
            .iter()
            .filter(|result| result.node_id == binding.node_id);
        let (Some(result), None) = (produced.next(), produced.next()) else {
            return Err(package_error(format!(
                "initial full-refit data output `{}` needs exactly one producer result",
                binding.output_id
            )));
        };
        let handle = result
            .outputs
            .get(&binding.port_name)
            .filter(|handle| {
                matches!(handle.kind, HandleKind::Data | HandleKind::DataView)
                    && handle.owner_controller == result.lineage.controller_id
            })
            .ok_or_else(|| {
                package_error(format!(
                    "initial full-refit data output `{}` is absent or not a producer-owned data handle",
                    binding.output_id
                ))
            })?;
        let view = context
            .data_output_cache
            .values()
            .find(|cached| {
                cached.lineage_id == result.lineage.record_id
                    && cached.handles.get(&binding.port_name) == Some(handle)
            })
            .and_then(|cached| cached.views.get(&binding.port_name))
            .ok_or_else(|| {
                package_error(format!(
                    "initial full-refit data output `{}` has no scheduler output view",
                    binding.output_id
                ))
            })?;
        let provenance = view.output_provenance()?.ok_or_else(|| {
            package_error("initial full-refit data output view has no provenance")
        })?;
        let sample_ids = view.sample_ids.clone().unwrap_or_default();
        if provenance.producer_node != binding.node_id
            || provenance.producer_port != binding.port_name
            || provenance.producer_phase != phase
            || provenance.fold_id.is_some()
            || !refit_output_rows_match(plan, phase, &sample_ids, expected_rows)
        {
            return Err(package_error(format!(
                "initial full-refit data output `{}` differs from its producer, phase or row identity",
                binding.output_id
            )));
        }
        let representation = plan
            .graph_plan
            .graph
            .nodes
            .iter()
            .find(|node| node.id == binding.node_id)
            .and_then(|node| {
                node.ports
                    .outputs
                    .iter()
                    .find(|port| port.name == binding.port_name)
            })
            .and_then(|port| port.representation.clone());
        outputs.push(InitialRefitDataOutputHandle {
            output: InitialRefitDataOutput {
                output_id: binding.output_id.clone(),
                node_id: binding.node_id.clone(),
                port_name: binding.port_name.clone(),
                phase,
                representation,
                sample_ids,
            },
            handle: handle.clone(),
        });
    }
    Ok(outputs)
}

impl InitialFullRefitPackage {
    pub fn compute_fingerprint(&self) -> Result<String> {
        fingerprint(self, Some("package_fingerprint"))
    }

    pub fn from_json(json: &str) -> Result<Self> {
        Self::from_json_beside(json, &StatesBeside::new())
    }

    /// [`Self::from_json`] of a text whose fitted states stand beside it.
    pub fn from_json_beside(json: &str, states: &StatesBeside) -> Result<Self> {
        let typed = parse_typed_json(json).map_err(|error| {
            package_error(format!(
                "initial full-refit package is not strict TCV1 JSON: {error}"
            ))
        })?;
        typed.require_version(
            "initial full-refit package",
            INITIAL_FULL_REFIT_PACKAGE_SCHEMA_VERSION,
        )?;
        let raw = signed_form(typed, &[])
            .fingerprint_without("package_fingerprint")
            .map_err(|error| {
                package_error(format!(
                    "initial full-refit package fingerprint preimage is invalid: {error}"
                ))
            })?;
        let mut package: Self = serde_json::from_str(json)?;
        let artifacts = package.artifacts.iter();
        let artifacts = artifacts.map(|artifact| &artifact.record.artifact);
        crate::state_bytes::attach(&mut package.raw_artifact_payloads, artifacts, states);
        if package.package_fingerprint != raw {
            return Err(package_error(
                "initial full-refit package fingerprint does not match original JSON",
            ));
        }
        package.validate_content()?;
        Ok(package)
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema_version != INITIAL_FULL_REFIT_PACKAGE_SCHEMA_VERSION {
            return Err(package_error(format!(
                "initial full-refit package uses unsupported schema_version {}, expected {INITIAL_FULL_REFIT_PACKAGE_SCHEMA_VERSION}", self.schema_version
            )));
        }
        self.validate_content()
    }

    fn validate_content(&self) -> Result<()> {
        RunId::new(self.package_id.clone())?;
        self.effective_plan.validate()?;
        if self.effective_plan.fold_set.is_some() || self.effective_plan.variants.len() != 1 {
            return Err(package_error(
                "initial full-refit package requires one concrete no-splitter plan",
            ));
        }
        if self.variant_id != self.effective_plan.variants[0].variant_id {
            return Err(package_error(
                "initial full-refit variant differs from its sole plan variant",
            ));
        }
        if self.effective_plan_fingerprint != fingerprint(&self.effective_plan, None)? {
            return Err(package_error(
                "initial full-refit effective plan fingerprint mismatch",
            ));
        }
        if matches!(
            self.scheduler,
            InitialRefitScheduler::Parallel { workers: 0 }
        ) || self
            .resource_limits
            .as_ref()
            .is_some_and(|limits| limits.cpu_threads == 0)
        {
            return Err(package_error(
                "initial full-refit execution resources are invalid",
            ));
        }
        self.validate_samples()?;
        let procedure_only = is_procedure_only_plan(&self.effective_plan)?;
        let data_only = is_data_only_plan(&self.effective_plan);
        let identities = content_identities(
            &self.effective_plan,
            &self.data_identities,
            &self.input_data_identities,
        )?;
        let expected_bindings = self
            .effective_plan
            .node_plans
            .values()
            .flat_map(|node| node.data_bindings.iter())
            .map(|binding| data_binding_requirement_key(&binding.node_id, &binding.input_name))
            .collect::<BTreeSet<_>>();
        let actual_bindings = identities
            .iter()
            .map(|identity| identity.requirement_key.to_string())
            .collect::<BTreeSet<_>>();
        if expected_bindings.is_empty()
            || expected_bindings != actual_bindings
            || identities.len() != actual_bindings.len()
            || !identities
                .windows(2)
                .all(|pair| pair[0].requirement_key < pair[1].requirement_key)
        {
            return Err(package_error(
                "initial full-refit data identities do not exactly cover plan bindings",
            ));
        }
        let reference_keys = procedure_reference_keys(&self.effective_plan)?;
        for identity in &identities {
            let binding = self
                .effective_plan
                .node_plans
                .values()
                .flat_map(|node| node.data_bindings.iter())
                .find(|binding| {
                    data_binding_requirement_key(&binding.node_id, &binding.input_name)
                        == identity.requirement_key
                })
                .ok_or_else(|| {
                    package_error("initial full-refit data identity has no plan binding")
                })?;
            if reference_keys.contains(identity.requirement_key) {
                // A role port is bound to its own reference population.
                if identity.schema != binding.schema_fingerprint
                    || identity.plan != binding.plan_fingerprint
                    || Some(identity.relation) != binding.relation_fingerprint.as_deref()
                {
                    return Err(package_error(
                        "initial full-refit procedure reference identity differs from its binding",
                    ));
                }
                continue;
            }
            if identity.schema != binding.schema_fingerprint
                || identity.plan != binding.plan_fingerprint
                || identity.schema != self.training_envelope.schema_fingerprint
                || identity.plan != self.training_envelope.plan_fingerprint
                || Some(identity.data) != self.training_envelope.data_content_fingerprint.as_deref()
                || identity.target != self.training_envelope.target_content_fingerprint.as_deref()
                || Some(identity.relation) != binding.relation_fingerprint.as_deref()
                || Some(identity.relation) != self.training_envelope.relation_fingerprint.as_deref()
            {
                return Err(package_error(
                    "initial full-refit data identity differs from plan or relations",
                ));
            }
        }
        if identities
            .iter()
            .filter(|identity| !reference_keys.contains(identity.requirement_key))
            .map(|identity| identity.relation)
            .collect::<BTreeSet<_>>()
            .len()
            != 1
        {
            return Err(package_error(
                "initial full-refit data identities disagree on training relations",
            ));
        }
        if !self.is_without_samples() {
            validate_procedure_references(
                &self.effective_plan,
                &self.procedure_references,
                &relation_identities(Some(&self.training_relations)),
                &self.training_sample_ids,
            )?;
        }
        // A target role is proven by the attested target content of its input.
        if let Some(key) = procedure_target_keys(&self.effective_plan)?
            .iter()
            .find(|key| {
                identities.iter().any(|identity| {
                    identity.requirement_key == key.as_str() && identity.target.is_none()
                })
            })
        {
            return Err(target_proof_error(
                key,
                "an attested target content fingerprint",
            ));
        }
        if (self.outputs.is_empty() && !procedure_only && !data_only)
            || self.outputs != output_bindings(&self.effective_plan)
        {
            return Err(package_error(
                "initial full-refit output bindings do not exactly match prediction ports",
            ));
        }
        if self.data_outputs != data_output_bindings(&self.effective_plan)
            || self.data_outputs.iter().any(|data| {
                self.outputs
                    .iter()
                    .any(|output| output.output_id == data.output_id)
            })
        {
            return Err(package_error(
                "initial full-refit data output bindings do not exactly match terminal data ports",
            ));
        }
        if self
            .procedure_outputs
            .iter()
            .map(InitialRefitProcedureOutput::binding)
            .collect::<Vec<_>>()
            != procedure_output_bindings(&self.effective_plan)?
            || self
                .procedure_outputs
                .iter()
                .any(|output| !is_sha256_hex(&output.result_fingerprint))
        {
            return Err(package_error(
                "initial full-refit procedure bindings do not exactly match terminal procedures",
            ));
        }
        if procedure_only {
            if !self.artifacts.is_empty() || !self.raw_artifact_payloads.is_empty() {
                return Err(package_error(
                    "a procedure-only initial full-refit package publishes no fitted state",
                ));
            }
        } else if (self.artifacts.is_empty()
            && (!data_only
                || self.effective_plan.node_plans.values().any(|node| {
                    node.controller_capabilities
                        .contains(&crate::ControllerCapability::Stateful)
                })))
            || !self
                .artifacts
                .windows(2)
                .all(|pair| pair[0].record.artifact.id < pair[1].record.artifact.id)
        {
            return Err(package_error(
                "initial full-refit artifacts must be non-empty and strictly sorted",
            ));
        }
        let mut raw_ids = BTreeSet::new();
        for artifact in &self.artifacts {
            artifact.record.validate()?;
            let node = self
                .effective_plan
                .node_plans
                .get(&artifact.record.node_id)
                .ok_or_else(|| {
                    package_error("initial full-refit artifact refers to an unknown node")
                })?;
            if artifact.record.controller_id != node.controller_id
                || artifact.record.params_fingerprint != node.params_fingerprint
            {
                return Err(package_error(
                    "initial full-refit artifact controller or parameters differ from plan",
                ));
            }
            match (artifact.record.artifact.backend, artifact.load_mode) {
                (Some(ArtifactBackend::Raw), ArtifactLoadMode::NativePortable) => {
                    let payload = self
                        .raw_artifact_payloads
                        .get(&artifact.record.artifact.id)
                        .ok_or_else(|| {
                            package_error("initial full-refit raw artifact payload is missing")
                        })?;
                    crate::state_bytes::check_state(&artifact.record.artifact, payload)?;
                    raw_ids.insert(artifact.record.artifact.id.clone());
                }
                (Some(ArtifactBackend::Raw), _) | (_, ArtifactLoadMode::NativePortable) => {
                    return Err(package_error(
                        "initial full-refit artifact load mode disagrees with backend",
                    ));
                }
                (_, ArtifactLoadMode::HostSidecar) => {}
            }
        }
        if raw_ids != self.raw_artifact_payloads.keys().cloned().collect() {
            return Err(package_error(
                "initial full-refit raw payload inventory contains an orphan",
            ));
        }
        if self.package_fingerprint != self.compute_fingerprint()? {
            return Err(package_error(
                "initial full-refit package fingerprint mismatch",
            ));
        }
        Ok(())
    }

    /// Whether the package is a model without the samples that trained it.
    pub fn is_without_samples(&self) -> bool {
        self.effective_plan.campaign.is_without_samples()
    }

    /// The training rows agree with each other, or none is there.
    fn validate_samples(&self) -> Result<()> {
        if self.is_without_samples() {
            let none = self.training_sample_ids.is_empty()
                && self.training_relations.records.is_empty()
                && self.training_envelope.coordinator_relations.is_none()
                && self.training_envelope.predict_cohort.is_none()
                && self.procedure_references.is_empty();
            return match none {
                true => Ok(()),
                false => Err(package_error(
                    "a full-refit package without samples still names some",
                )),
            };
        }
        let samples = self.training_sample_ids.iter().collect::<BTreeSet<_>>();
        if samples.is_empty() || samples.len() != self.training_sample_ids.len() {
            return Err(package_error(
                "initial full-refit training_sample_ids must be non-empty and unique",
            ));
        }
        self.training_relations.validate()?;
        self.training_envelope.validate()?;
        if self.training_envelope.schema_version != 1
            || self.training_envelope.predict_cohort.is_some()
            || self.training_envelope.coordinator_relations.as_ref()
                != Some(&self.training_relations)
        {
            return Err(package_error(
                "initial full-refit training envelope differs from its relations",
            ));
        }
        let related = self.training_relations.records.iter();
        let related = related.map(|record| &record.sample_id);
        if related.collect::<BTreeSet<_>>() != samples {
            return Err(package_error(
                "initial full-refit training samples differ from relations",
            ));
        }
        Ok(())
    }

    /// This package without the samples of its training, for a file: see
    /// [`PortablePredictorPackage::without_samples`](crate::PortablePredictorPackage::without_samples).
    pub fn without_samples(&self, host: crate::HostRecord<'_>) -> Result<Self> {
        if self.is_without_samples() {
            return Ok(self.clone());
        }
        if !self.procedure_references.is_empty() {
            return Err(package_error(
                "a chart procedure reads its reference samples again, so its package keeps them",
            ));
        }
        let mut package = self.clone();
        let (plan, _) = crate::without_samples::without_samples(&self.effective_plan, None, host)?;
        package.effective_plan_fingerprint = fingerprint(&plan, None)?;
        package.effective_plan = plan;
        package.training_sample_ids.clear();
        package.training_relations = Relations::default();
        package.training_envelope.coordinator_relations = None;
        let none = crate::without_samples::digest_of_no_rows()?;
        crate::without_samples::leave_out_content(&mut package.data_identities)?;
        for one in &mut package.input_data_identities {
            one.relation_fingerprint.clone_from(&none);
            one.data_content_fingerprint.clone_from(&none);
            let target = one.target_content_fingerprint.iter_mut();
            target.for_each(|digest| digest.clone_from(&none));
            one.identity_fingerprint = one.compute_fingerprint()?;
        }
        let envelope = &mut package.training_envelope;
        let digests = [
            &mut envelope.relation_fingerprint,
            &mut envelope.data_content_fingerprint,
            &mut envelope.target_content_fingerprint,
        ];
        let digests = digests.into_iter().flatten();
        digests.for_each(|digest| digest.clone_from(&none));
        package.package_fingerprint = package.compute_fingerprint()?;
        package.validate()?;
        Ok(package)
    }

    /// Attach an independent cohort to the closed training data-plan authority.
    pub fn predict_envelope(&self, cohort: PredictCohort) -> Result<ExternalDataPlanEnvelope> {
        self.validate()?;
        cohort.validate()?;
        let mut envelope = self.training_envelope.clone();
        if self.is_without_samples() {
            refuse_external_test(&cohort)?;
            envelope.coordinator_relations = Some(cohort.relations.clone());
        }
        envelope.schema_version = 2;
        envelope.predict_cohort = Some(cohort);
        envelope.validate()?;
        Ok(envelope)
    }
}

/// Without its samples, a model cannot tell that a test is new to it.
pub(crate) fn refuse_external_test(cohort: &PredictCohort) -> Result<()> {
    match cohort.role {
        PredictCohortRole::Inference => Ok(()),
        PredictCohortRole::ExternalTest => Err(crate::without_samples::no_samples(
            "whether the samples of an external test are new to the model cannot be checked",
        )),
    }
}

pub struct InitialFullRefitExecutionInput<'a> {
    pub package_id: String,
    pub run_id: RunId,
    pub plan: &'a ExecutionPlan,
    pub training_envelope: &'a ExternalDataPlanEnvelope,
    pub training_sample_ids: &'a [SampleId],
    pub controllers: &'a RuntimeControllerRegistry,
    pub data_provider: &'a dyn RuntimeDataProvider,
    pub root_seed: Option<u64>,
    pub resource_limits: Option<TrainingResourceLimits>,
    pub scheduler: InitialRefitScheduler,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum InitialRefitScheduler {
    Sequential,
    Parallel { workers: usize },
}

pub struct InitialFullRefitExecution {
    pub package: InitialFullRefitPackage,
    pub results: Vec<NodeResult>,
    /// Native resubstitution/test reports are execution evidence, never CV selection.
    pub scores: Option<ScoreSet>,
    /// Terminal REFIT data observations with the row identities of each output.
    pub data_outputs: Vec<InitialRefitDataOutputHandle>,
    pub selected_feature_indices: BTreeMap<NodeId, Vec<i64>>,
    /// Results of every declared terminal procedure; `None` when there is none.
    pub procedure_record: Option<InitialRefitProcedureRecord>,
    /// Controller call durations, in execution order; outside the package.
    pub node_timings: Vec<crate::runtime::NodeTiming>,
}

/// Execute REFIT exactly once and capture its independently attested package.
/// No CV, SELECT, parent package, or invented score participates in this path.
pub fn execute_initial_full_refit(
    input: InitialFullRefitExecutionInput<'_>,
) -> Result<InitialFullRefitExecution> {
    execute_initial_full_refit_with_procedure_references(input, &BTreeMap::new())
}

/// [`execute_initial_full_refit`] for a procedure-only plan whose chart
/// procedures bind native input roles: `references` supplies, per role port
/// binding requirement key, its explicitly bound reference population. The
/// keys must be exactly the role port bindings of the plan. Each reference is
/// attested by its own envelope, served in its stated order (the data
/// provider must agree), recorded in the package as an input identity and
/// ordered rows, and must share no sample or origin with the training rows.
pub fn execute_initial_full_refit_with_procedure_references(
    input: InitialFullRefitExecutionInput<'_>,
    references: &BTreeMap<String, ProcedureReferenceInput>,
) -> Result<InitialFullRefitExecution> {
    input.plan.campaign.require_materialized_split()?;
    input.plan.validate()?;
    input.training_envelope.validate()?;
    let mut training_envelope = input.training_envelope.clone();
    training_envelope.schema_version = 1;
    training_envelope.predict_cohort = None;
    training_envelope.validate()?;
    if input.plan.fold_set.is_some() || input.plan.variants.len() != 1 {
        return Err(package_error(
            "initial full refit requires one concrete no-splitter plan",
        ));
    }
    crate::runtime::refuse_fold_models(input.plan)?;
    let expected_relations = training_envelope
        .coordinator_relations
        .as_ref()
        .ok_or_else(|| package_error("initial full refit requires attested sample relations"))?;
    // C identifies the typed records, not the source-table replay key S.
    let canonical_key = expected_relations.fingerprint()?;
    let samples = input.training_sample_ids.iter().collect::<BTreeSet<_>>();
    if samples.is_empty() || samples.len() != input.training_sample_ids.len() {
        return Err(package_error(
            "initial full-refit training_sample_ids must be non-empty and unique",
        ));
    }
    let procedure_only = is_procedure_only_plan(input.plan)?;
    let data_only = is_data_only_plan(input.plan);
    if data_only && training_envelope.target_content_fingerprint.is_none() {
        for node in input.plan.node_plans.values() {
            if let Some(controller) = input.controllers.get(&node.controller_id) {
                if controller.requires_refit_target(node)? {
                    return Err(target_proof_error(
                        node.node_id.as_str(),
                        "an attested target content fingerprint",
                    ));
                }
            }
        }
    }
    let reference_keys = procedure_reference_keys(input.plan)?;
    if !reference_keys.is_empty() && !procedure_only {
        return Err(package_error(
            "a chart procedure role input requires a procedure-only plan",
        ));
    }
    if !references.keys().eq(reference_keys.iter()) {
        return Err(package_error(
            "initial full-refit procedure references must cover exactly the role inputs of the plan",
        ));
    }
    let target_keys = procedure_target_keys(input.plan)?;
    let paired_keys = procedure_paired_keys(input.plan)?;
    let training_identities = relation_identities(Some(expected_relations));
    let mut identities = Vec::new();
    let mut input_identities = Vec::new();
    let mut procedure_references = Vec::new();
    let mut training_relations = None;
    for binding in input
        .plan
        .node_plans
        .values()
        .flat_map(|node| node.data_bindings.iter())
    {
        let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
        if let Some(reference) = references.get(&key) {
            reference.validate(&key)?;
            binding.validate_envelope(&reference.envelope)?;
            let relations = reference
                .envelope
                .coordinator_relations
                .clone()
                .expect("validated reference relations");
            if paired_keys.contains(&key) {
                // Row-paired values: exactly the training rows and relations.
                if reference.sample_ids != input.training_sample_ids
                    || &relations != expected_relations
                {
                    return Err(package_error(format!(
                        "row-paired procedure role input `{key}` must hold exactly the training rows, in order, with the training relations"
                    )));
                }
            } else if reference
                .identities()
                .iter()
                .any(|id| training_identities.contains(id))
            {
                return Err(package_error(format!(
                    "procedure reference input `{key}` shares a sample or origin with the training rows; a reference is never pooled with them"
                )));
            }
            let provider_identity = input.data_provider.training_data_identity(binding)?;
            input_identities.push(procedure_input_identity(
                binding,
                &reference.envelope,
                provider_identity.as_ref(),
            )?);
            if input.data_provider.refit_sample_ids(binding)?.as_ref()
                != Some(&reference.sample_ids)
                || input.data_provider.coordinator_relations(binding)?.as_ref() != Some(&relations)
            {
                return Err(package_error(format!(
                    "initial full-refit provider does not serve procedure reference input `{key}` as attested"
                )));
            }
            procedure_references.push(InitialRefitProcedureReference {
                requirement_key: key,
                sample_ids: reference.sample_ids.clone(),
                relations,
            });
            continue;
        }
        binding.validate_envelope(&training_envelope)?;
        let provider_identity = input.data_provider.training_data_identity(binding)?;
        if procedure_only || data_only {
            // Feature content and relations suffice, unless a procedure reads
            // the targets of these rows: they need the attested target proof.
            if target_keys.contains(&key) && training_envelope.target_content_fingerprint.is_none()
            {
                return Err(target_proof_error(
                    &key,
                    "an attested target content fingerprint",
                ));
            }
            input_identities.push(procedure_input_identity(
                binding,
                &training_envelope,
                provider_identity.as_ref(),
            )?);
        } else {
            let identity = provider_identity.ok_or_else(|| {
                package_error("initial full refit requires attested feature and target content")
            })?;
            identity.validate()?;
            if identity != TrainingDataIdentity::from_binding_envelope(binding, &training_envelope)?
            {
                return Err(package_error(
                    "initial full-refit provider identity does not match binding",
                ));
            }
            identities.push(identity);
        }
        let provider_ids = input
            .data_provider
            .refit_sample_ids(binding)?
            .ok_or_else(|| {
                package_error("initial full refit requires explicit provider training order")
            })?;
        if provider_ids != input.training_sample_ids {
            return Err(package_error(
                "initial full-refit training order differs from provider attestation",
            ));
        }
        let relations = input
            .data_provider
            .coordinator_relations(binding)?
            .ok_or_else(|| {
                package_error("initial full refit requires attested sample relations")
            })?;
        relations.validate()?;
        if &relations != expected_relations {
            return Err(package_error(format!(
                "initial full-refit provider relations differ from training envelope ({canonical_key})"
            )));
        }
        if relations
            .records
            .iter()
            .map(|record| &record.sample_id)
            .collect::<BTreeSet<_>>()
            != samples
        {
            return Err(package_error(
                "initial full-refit sample identities differ from attested relations",
            ));
        }
        if let Some(existing) = training_relations.as_ref() {
            if existing != &relations {
                return Err(package_error(
                    "initial full-refit bindings disagree on training relations",
                ));
            }
        } else {
            training_relations = Some(relations);
        }
    }
    identities.sort_by(|left, right| left.requirement_key.cmp(&right.requirement_key));
    input_identities.sort_by(|left, right| left.requirement_key.cmp(&right.requirement_key));
    procedure_references.sort_by(|left, right| left.requirement_key.cmp(&right.requirement_key));
    for node in input.plan.node_plans.values() {
        if input.controllers.get(&node.controller_id).is_none() {
            return Err(package_error(format!(
                "initial full-refit controller `{}` is not registered",
                node.controller_id
            )));
        }
    }
    let mut context = RunContext::new(input.run_id.clone(), input.root_seed);
    context.variant_id = Some(input.plan.variants[0].variant_id.clone());
    context.resource_limits = input.resource_limits.clone();
    // The package captures every terminal data port declared by the plan.
    let data_bindings = data_output_bindings(input.plan);
    context.terminal_data_outputs =
        data_output_selection(&data_bindings.iter().collect::<Vec<_>>());
    // It also runs every terminal procedure declared by the plan.
    let procedure_bindings = procedure_output_bindings(input.plan)?;
    context.terminal_procedures =
        procedure_selection(input.plan, &procedure_bindings.iter().collect::<Vec<_>>())?;
    let mut store = InMemoryArtifactStore::new();
    let results = match input.scheduler {
        InitialRefitScheduler::Sequential => SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                input.plan,
                input.controllers,
                input.data_provider,
                &mut store,
                &mut context,
                Phase::Refit,
            )?,
        InitialRefitScheduler::Parallel { workers } => ParallelScheduler::new(workers)?
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                input.plan,
                input.controllers,
                input.data_provider,
                &mut store,
                &mut context,
                Phase::Refit,
            )?,
    };
    if procedure_only && !store.refit_artifacts().is_empty() {
        return Err(package_error(
            "a procedure-only initial full refit publishes no fitted state, but a chart controller emitted an artifact",
        ));
    }
    let mut artifacts = store
        .refit_artifacts()
        .into_iter()
        .map(|record| {
            let load_mode = if record.artifact.backend == Some(ArtifactBackend::Raw) {
                ArtifactLoadMode::NativePortable
            } else {
                ArtifactLoadMode::HostSidecar
            };
            InitialRefitArtifact { record, load_mode }
        })
        .collect::<Vec<_>>();
    artifacts.sort_by(|left, right| left.record.artifact.id.cmp(&right.record.artifact.id));
    let mut raw_artifact_payloads = BTreeMap::new();
    let mut selected_feature_indices = BTreeMap::new();
    for artifact in &artifacts {
        if artifact.load_mode == ArtifactLoadMode::NativePortable {
            let controller = input
                .controllers
                .get(&artifact.record.controller_id)
                .expect("validated controller");
            let payload = controller
                .export_artifact_payload(&artifact.record.artifact.id)?
                .ok_or_else(|| {
                    package_error("native full-refit controller omitted raw artifact payload")
                })?;
            if data_only {
                if let Some(indices) = controller.refit_selected_feature_indices(&payload)? {
                    selected_feature_indices.insert(artifact.record.node_id.clone(), indices);
                }
            }
            raw_artifact_payloads.insert(artifact.record.artifact.id.clone(), payload);
        }
    }
    // Procedure results are digested into the package before its fingerprint.
    let procedure_results = collect_procedure_results(
        input.plan,
        &procedure_bindings.iter().collect::<Vec<_>>(),
        &results,
        Phase::Refit,
        input.training_sample_ids,
        &procedure_references,
    )?;
    let procedure_outputs = procedure_bindings
        .iter()
        .zip(&procedure_results)
        .map(|(binding, result)| InitialRefitProcedureOutput {
            output_id: binding.output_id.clone(),
            node_id: binding.node_id.clone(),
            port_name: binding.port_name.clone(),
            result_fingerprint: result.result_fingerprint.clone(),
        })
        .collect();
    let mut package = InitialFullRefitPackage {
        schema_version: INITIAL_FULL_REFIT_PACKAGE_SCHEMA_VERSION,
        package_id: input.package_id,
        run_id: input.run_id,
        effective_plan: input.plan.clone(),
        effective_plan_fingerprint: fingerprint(input.plan, None)?,
        execution_root_seed: input.root_seed,
        scheduler: input.scheduler,
        resource_limits: input.resource_limits,
        variant_id: input.plan.variants[0].variant_id.clone(),
        training_sample_ids: input.training_sample_ids.to_vec(),
        training_relations: training_relations
            .ok_or_else(|| package_error("initial full refit has no training relations"))?,
        training_envelope,
        data_identities: identities,
        input_data_identities: input_identities,
        procedure_references,
        outputs: output_bindings(input.plan),
        data_outputs: data_output_bindings(input.plan),
        procedure_outputs,
        artifacts,
        raw_artifact_payloads,
        package_fingerprint: "0".repeat(64),
    };
    package.package_fingerprint = package.compute_fingerprint()?;
    package.validate()?;
    let data_outputs = collect_data_outputs(
        input.plan,
        &package.data_outputs.iter().collect::<Vec<_>>(),
        &results,
        &context,
        Phase::Refit,
        input.training_sample_ids,
    )?;
    let procedure_record = if procedure_results.is_empty() {
        None
    } else {
        let mut record = InitialRefitProcedureRecord {
            schema_version: INITIAL_REFIT_PROCEDURE_RECORD_SCHEMA_VERSION,
            package_id: package.package_id.clone(),
            package_fingerprint: package.package_fingerprint.clone(),
            run_id: package.run_id.clone(),
            effective_plan: package.effective_plan.clone(),
            effective_plan_fingerprint: package.effective_plan_fingerprint.clone(),
            training_sample_ids: package.training_sample_ids.clone(),
            data_identities: package.data_identities.clone(),
            input_data_identities: package.input_data_identities.clone(),
            procedure_references: package.procedure_references.clone(),
            procedure_results,
            record_fingerprint: "0".repeat(64),
        };
        record.record_fingerprint = record.compute_fingerprint()?;
        record.validate_against(&package)?;
        Some(record)
    };
    let scores = context.build_score_set(input.plan.id.clone(), None);
    Ok(InitialFullRefitExecution {
        package,
        results,
        scores,
        data_outputs,
        selected_feature_indices,
        procedure_record,
        node_timings: context.node_timings().to_vec(),
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialRefitReplayOutput {
    pub output_id: String,
    pub prediction: PredictionBlock,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialRefitReplayOutcome {
    pub schema_version: u32,
    pub package_id: String,
    pub package_fingerprint: String,
    pub run_id: RunId,
    pub cohort_fingerprint: String,
    pub outputs: Vec<InitialRefitReplayOutput>,
    /// Selected terminal data observations: identity and row alignment only.
    /// Absent for prediction-only replays, whose fingerprints are unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data_outputs: Vec<InitialRefitDataOutput>,
    /// Typed results of the selected terminal procedures on the cohort rows.
    /// Absent when none is selected, so other fingerprints are unchanged.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub procedure_results: Vec<InitialRefitProcedureResult>,
    pub outcome_fingerprint: String,
}

impl InitialRefitReplayOutcome {
    pub fn compute_fingerprint(&self) -> Result<String> {
        fingerprint(self, Some("outcome_fingerprint"))
    }

    pub fn validate_against(
        &self,
        package: &InitialFullRefitPackage,
        cohort: &PredictCohort,
    ) -> Result<()> {
        package.validate()?;
        cohort.validate()?;
        if self.schema_version != 1
            || self.package_id != package.package_id
            || self.package_fingerprint != package.package_fingerprint
            || self.cohort_fingerprint != cohort.cohort_fingerprint
            || (self.outputs.is_empty()
                && self.data_outputs.is_empty()
                && self.procedure_results.is_empty())
        {
            return Err(package_error(
                "initial full-refit replay identity does not match package/cohort",
            ));
        }
        let mut ids = BTreeSet::new();
        for output in &self.outputs {
            let binding = package
                .outputs
                .iter()
                .find(|binding| binding.output_id == output.output_id)
                .ok_or_else(|| {
                    package_error("initial full-refit replay has unknown output binding")
                })?;
            if !ids.insert(&output.output_id)
                || output.prediction.producer_node != binding.node_id
                || output.prediction.producer_port.as_deref() != Some(binding.port_name.as_str())
                || output.prediction.partition != PredictionPartition::Final
                || output.prediction.fold_id.is_some()
                || output.prediction.sample_ids != cohort.physical_sample_ids
                || output.prediction.target_names != cohort.target_names
            {
                return Err(package_error(
                    "initial full-refit replay output differs from selected binding/cohort",
                ));
            }
            output.prediction.validate_content()?;
        }
        for output in &self.data_outputs {
            let binding = package
                .data_outputs
                .iter()
                .find(|binding| binding.output_id == output.output_id)
                .ok_or_else(|| {
                    package_error("initial full-refit replay has unknown data output binding")
                })?;
            let representation = package
                .effective_plan
                .graph_plan
                .graph
                .nodes
                .iter()
                .find(|node| node.id == binding.node_id)
                .and_then(|node| {
                    node.ports
                        .outputs
                        .iter()
                        .find(|port| port.name == binding.port_name)
                })
                .and_then(|port| port.representation.as_ref());
            if !ids.insert(&output.output_id)
                || output.node_id != binding.node_id
                || output.port_name != binding.port_name
                || output.phase != Phase::Predict
                || output.representation.as_ref() != representation
                || output.sample_ids != cohort.physical_sample_ids
            {
                return Err(package_error(
                    "initial full-refit replay data output differs from selected binding/cohort",
                ));
            }
        }
        for result in &self.procedure_results {
            if !ids.insert(&result.output_id) {
                return Err(package_error(
                    "initial full-refit replay selects a procedure result twice",
                ));
            }
            result.validate_against(package, Phase::Predict, &cohort.physical_sample_ids)?;
        }
        if self.outcome_fingerprint != self.compute_fingerprint()? {
            return Err(package_error(
                "initial full-refit replay outcome fingerprint mismatch",
            ));
        }
        Ok(())
    }
}

pub struct InitialRefitReplayInput<'a> {
    pub package: &'a InitialFullRefitPackage,
    pub envelope: &'a ExternalDataPlanEnvelope,
    pub output_ids: &'a [String],
    pub run_id: RunId,
    pub controllers: &'a RuntimeControllerRegistry,
    pub data_provider: &'a dyn RuntimeDataProvider,
    pub artifact_store: &'a dyn RuntimeArtifactStore,
}

pub struct InitialRefitReplayExecution {
    pub outcome: InitialRefitReplayOutcome,
    pub results: Vec<NodeResult>,
    /// Selected data observations with their invocation-local handles.
    pub data_outputs: Vec<InitialRefitDataOutputHandle>,
}

struct InitialPayloadArtifactStore<'a> {
    package: &'a InitialFullRefitPackage,
    controllers: &'a RuntimeControllerRegistry,
    fallback: &'a dyn RuntimeArtifactStore,
    hydrated: Mutex<Vec<(ControllerId, HandleRef)>>,
}

impl RuntimeArtifactStore for InitialPayloadArtifactStore<'_> {
    fn materialize(&self, request: &ArtifactMaterializationRequest) -> Result<HandleRef> {
        let Some(payload) = self.package.raw_artifact_payloads.get(&request.artifact.id) else {
            return self.fallback.materialize(request);
        };
        let controller = self
            .controllers
            .get(&request.controller_id)
            .ok_or_else(|| {
                package_error("initial full-refit raw artifact controller is missing")
            })?;
        let handle = controller.hydrate_artifact_payload(request, payload)?;
        self.hydrated
            .lock()
            .map_err(|_| package_error("initial full-refit hydrated-handle registry poisoned"))?
            .push((request.controller_id.clone(), handle.clone()));
        Ok(handle)
    }
}

impl InitialPayloadArtifactStore<'_> {
    fn release_hydrated(&self) -> Result<()> {
        let handles =
            std::mem::take(&mut *self.hydrated.lock().map_err(|_| {
                package_error("initial full-refit hydrated-handle registry poisoned")
            })?);
        let mut failures = Vec::new();
        for (controller_id, handle) in handles.into_iter().rev() {
            let result = self
                .controllers
                .get(&controller_id)
                .ok_or_else(|| {
                    package_error("initial full-refit hydrated artifact controller disappeared")
                })
                .and_then(|controller| controller.release_hydrated_artifact_payload(&handle));
            if let Err(error) = result {
                failures.push(error.to_string());
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(package_error(format!(
                "initial full-refit hydrated artifact release failed: {}",
                failures.join("; ")
            )))
        }
    }
}

/// Row-paired role values are recorded for the REFIT rows only; another
/// cohort would need its own paired values, which no replay input carries.
fn refuse_paired_replay(plan: &ExecutionPlan) -> Result<()> {
    if let Some(key) = procedure_paired_keys(plan)?.iter().next() {
        return Err(package_error(format!(
            "initial full-refit PREDICT replay is refused: row-paired procedure role input `{key}` holds values of the REFIT rows only"
        )));
    }
    Ok(())
}

/// Owner metadata preflight shared by explicit execution and facet admission.
/// No provider, controller, hydration or numerical callback is invoked.
pub fn preflight_initial_full_refit_prediction(
    package: &InitialFullRefitPackage,
    envelope: &ExternalDataPlanEnvelope,
    output_ids: &[String],
) -> Result<()> {
    package.validate()?;
    require_terminal_predict_cohort(envelope)?;
    let canonical_key = match &envelope.predict_cohort {
        Some(cohort) if package.is_without_samples() => {
            refuse_external_test(cohort)?;
            None
        }
        _ => Some(package.training_relations.fingerprint()?),
    };
    let reference_keys = procedure_reference_keys(&package.effective_plan)?;
    refuse_paired_replay(&package.effective_plan)?;
    let training_relation = package
        .data_identities
        .first()
        .map(|identity| &identity.relation_fingerprint)
        .or_else(|| {
            package
                .input_data_identities
                .iter()
                .find(|identity| !reference_keys.contains(&identity.requirement_key))
                .map(|identity| &identity.relation_fingerprint)
        })
        .ok_or_else(|| package_error("initial full-refit package has no data identity"))?;
    envelope.validate_external_test_training_authority(
        Some(training_relation),
        canonical_key.as_deref(),
        None,
    )?;
    if output_ids.is_empty() || output_ids.iter().collect::<BTreeSet<_>>().len() != output_ids.len()
    {
        return Err(package_error(
            "initial full-refit replay requires distinct explicit output IDs",
        ));
    }
    let plan = &package.effective_plan;
    for output_id in output_ids {
        if package
            .data_outputs
            .iter()
            .map(|binding| &binding.output_id)
            .chain(
                package
                    .procedure_outputs
                    .iter()
                    .map(|binding| &binding.output_id),
            )
            .any(|binding| binding == output_id)
        {
            // A package-closed terminal Data or procedure port; no prediction
            // selector applies.
            continue;
        }
        let binding = package
            .outputs
            .iter()
            .find(|binding| binding.output_id == *output_id)
            .ok_or_else(|| {
                package_error(format!("unknown initial full-refit output `{output_id}`"))
            })?;
        // The paired authority was checked once above. Reuse the same terminal
        // selector checks without hashing the training records per output.
        validate_terminal_prediction_selector(
            plan,
            envelope,
            &TerminalPredictionSelector::new(binding.node_id.clone(), binding.port_name.clone())?,
        )?;
    }
    for node in plan.node_plans.values().filter(|node| {
        node.supported_phases.contains(&Phase::Predict)
            && node
                .controller_capabilities
                .contains(&crate::ControllerCapability::Stateful)
    }) {
        if !package
            .artifacts
            .iter()
            .any(|artifact| artifact.record.node_id == node.node_id)
        {
            return Err(package_error(format!(
                "initial full-refit stateful node `{}` has no captured artifact",
                node.node_id
            )));
        }
    }
    for binding in plan
        .node_plans
        .values()
        .flat_map(|node| node.data_bindings.iter())
    {
        // A role port is bound to its recorded reference population instead.
        if reference_keys.contains(&data_binding_requirement_key(
            &binding.node_id,
            &binding.input_name,
        )) {
            continue;
        }
        binding.validate_envelope(envelope)?;
    }
    // A selected procedure that reads targets needs a cohort with a target
    // proof: an inference cohort has none.
    if envelope
        .predict_cohort
        .as_ref()
        .is_some_and(|cohort| cohort.target_content_fingerprint.is_none())
    {
        for binding in &package.procedure_outputs {
            if !output_ids.contains(&binding.output_id) {
                continue;
            }
            let spec = procedure_spec(plan, &binding.binding())?;
            if spec
                .role_inputs
                .keys()
                .any(|role| crate::terminal_procedure::is_procedure_target_role(role))
            {
                let key = data_binding_requirement_key(&binding.node_id, &spec.input_port);
                return Err(target_proof_error(
                    &key,
                    "an external_test predict cohort with attested target content",
                ));
            }
        }
    }
    // The cohort is scored against the REFIT reference, never pooled into it.
    if let Some(cohort) = envelope.predict_cohort.as_ref() {
        for reference in &package.procedure_references {
            let pooled = relation_identities(Some(&reference.relations));
            if cohort
                .physical_sample_ids
                .iter()
                .chain(&cohort.origin_sample_ids)
                .any(|id| pooled.contains(id))
            {
                return Err(package_error(format!(
                    "initial full-refit PREDICT cohort shares a sample or origin with procedure reference `{}`",
                    reference.requirement_key
                )));
            }
        }
    }
    Ok(())
}

impl InitialFullRefitPackage {
    /// The recorded reference populations of the chart procedure role ports,
    /// re-bound for PREDICT from `envelopes` (keyed by requirement key). Each
    /// envelope must be V1 without a cohort, match its binding, attest exactly
    /// the recorded relations and reproduce the recorded input identity; the
    /// rows keep their recorded REFIT order.
    pub fn procedure_reference_inputs(
        &self,
        envelopes: &BTreeMap<String, ExternalDataPlanEnvelope>,
    ) -> Result<BTreeMap<String, ProcedureReferenceInput>> {
        self.validate()?;
        refuse_paired_replay(&self.effective_plan)?;
        if !envelopes
            .keys()
            .eq(self.procedure_references.iter().map(|r| &r.requirement_key))
        {
            return Err(package_error(
                "initial full-refit replay must re-bind exactly the recorded procedure references",
            ));
        }
        let mut inputs = BTreeMap::new();
        for reference in &self.procedure_references {
            let key = &reference.requirement_key;
            let envelope = &envelopes[key];
            let binding = self
                .effective_plan
                .node_plans
                .values()
                .flat_map(|node| node.data_bindings.iter())
                .find(|binding| {
                    data_binding_requirement_key(&binding.node_id, &binding.input_name) == *key
                })
                .ok_or_else(|| {
                    package_error("initial full-refit procedure reference has no binding")
                })?;
            let input = ProcedureReferenceInput {
                envelope: envelope.clone(),
                sample_ids: reference.sample_ids.clone(),
            };
            input.validate(key)?;
            binding.validate_envelope(envelope)?;
            let recorded = self
                .input_data_identities
                .iter()
                .find(|identity| identity.requirement_key == *key)
                .ok_or_else(|| {
                    package_error("initial full-refit procedure reference has no identity")
                })?;
            if envelope.coordinator_relations.as_ref() != Some(&reference.relations)
                || &procedure_input_identity(binding, envelope, None)? != recorded
            {
                return Err(package_error(format!(
                    "initial full-refit replay reference `{key}` differs from the recorded REFIT reference"
                )));
            }
            inputs.insert(key.clone(), input);
        }
        Ok(inputs)
    }
}

/// Run PREDICT from the captured REFIT artifacts and an independent V2 cohort.
/// No package-bound CV selection or training phase is replayed.
pub fn execute_initial_full_refit_prediction(
    input: InitialRefitReplayInput<'_>,
) -> Result<InitialRefitReplayExecution> {
    execute_initial_full_refit_prediction_with_procedure_references(input, &BTreeMap::new())
}

/// [`execute_initial_full_refit_prediction`] for a package whose chart
/// procedures bind native input roles. `references` re-binds each recorded
/// reference population by requirement key
/// ([`InitialFullRefitPackage::procedure_reference_inputs`]); the data provider
/// must serve it in its recorded order and never as a cohort. The procedures
/// describe the cohort rows against that fixed reference.
pub fn execute_initial_full_refit_prediction_with_procedure_references(
    input: InitialRefitReplayInput<'_>,
    references: &BTreeMap<String, ExternalDataPlanEnvelope>,
) -> Result<InitialRefitReplayExecution> {
    preflight_initial_full_refit_prediction(input.package, input.envelope, input.output_ids)?;
    let cohort = require_terminal_predict_cohort(input.envelope)?;
    let plan = &input.package.effective_plan;
    let reference_inputs = input.package.procedure_reference_inputs(references)?;
    for binding in plan
        .node_plans
        .values()
        .flat_map(|node| node.data_bindings.iter())
    {
        let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
        if let Some(reference) = reference_inputs.get(&key) {
            if input.data_provider.refit_sample_ids(binding)?.as_ref()
                != Some(&reference.sample_ids)
                || input
                    .data_provider
                    .predict_cohort(binding, Phase::Predict)?
                    .is_some()
            {
                return Err(package_error(format!(
                    "initial full-refit provider does not serve procedure reference `{key}` as recorded"
                )));
            }
            continue;
        }
        binding.validate_envelope(input.envelope)?;
        if input
            .data_provider
            .predict_cohort(binding, Phase::Predict)?
            .as_ref()
            != Some(cohort)
        {
            return Err(package_error(
                "initial full-refit provider cohort differs from replay envelope",
            ));
        }
    }
    let mut ctx = RunContext::new(input.run_id.clone(), input.package.execution_root_seed);
    ctx.variant_id = Some(input.package.variant_id.clone());
    ctx.resource_limits = input.package.resource_limits.clone();
    // Only explicitly selected data ports are requested; an unselected port is
    // neither computed nor retained by the controller.
    let selected_data = input
        .package
        .data_outputs
        .iter()
        .filter(|binding| input.output_ids.contains(&binding.output_id))
        .collect::<Vec<_>>();
    ctx.terminal_data_outputs = data_output_selection(&selected_data);
    let selected_procedure_bindings = input
        .package
        .procedure_outputs
        .iter()
        .filter(|binding| input.output_ids.contains(&binding.output_id))
        .map(InitialRefitProcedureOutput::binding)
        .collect::<Vec<_>>();
    let selected_procedures = selected_procedure_bindings.iter().collect::<Vec<_>>();
    ctx.terminal_procedures = procedure_selection(plan, &selected_procedures)?;
    let payload_store = InitialPayloadArtifactStore {
        package: input.package,
        controllers: input.controllers,
        fallback: input.artifact_store,
        hydrated: Mutex::new(Vec::new()),
    };
    let execution = SequentialScheduler.execute_initial_full_refit_predict(
        input.package,
        input.envelope,
        references,
        input.controllers,
        input.data_provider,
        &payload_store,
        &mut ctx,
    );
    let released = payload_store.release_hydrated();
    let results = match (execution, released) {
        (Ok(results), Ok(())) => results,
        (Err(error), Ok(())) | (Ok(_), Err(error)) => return Err(error),
        (Err(execution), Err(release)) => {
            return Err(DagMlError::RuntimeValidation(format!(
                "{execution}; additionally failed to release hydrated artifacts: {release}"
            )))
        }
    };
    let data_outputs = collect_data_outputs(
        plan,
        &selected_data,
        &results,
        &ctx,
        Phase::Predict,
        &cohort.physical_sample_ids,
    )?;
    let procedure_results = collect_procedure_results(
        plan,
        &selected_procedures,
        &results,
        Phase::Predict,
        &cohort.physical_sample_ids,
        &input.package.procedure_references,
    )?;
    let mut outputs = Vec::new();
    for output_id in input.output_ids {
        let Some(binding) = input
            .package
            .outputs
            .iter()
            .find(|binding| binding.output_id == *output_id)
        else {
            continue; // a selected data or procedure output, collected above
        };
        let mut matches = results
            .iter()
            .flat_map(|result| result.predictions.iter())
            .filter(|block| {
                block.producer_node == binding.node_id
                    && block.producer_port.as_deref() == Some(binding.port_name.as_str())
            });
        let prediction = matches
            .next()
            .ok_or_else(|| {
                package_error(format!(
                    "initial full-refit output `{output_id}` was not emitted"
                ))
            })?
            .clone();
        if matches.next().is_some() {
            return Err(package_error(format!(
                "initial full-refit output `{output_id}` was emitted more than once"
            )));
        }
        outputs.push(InitialRefitReplayOutput {
            output_id: output_id.clone(),
            prediction,
        });
    }
    let mut outcome = InitialRefitReplayOutcome {
        schema_version: 1,
        package_id: input.package.package_id.clone(),
        package_fingerprint: input.package.package_fingerprint.clone(),
        run_id: input.run_id,
        cohort_fingerprint: cohort.cohort_fingerprint.clone(),
        outputs,
        data_outputs: data_outputs
            .iter()
            .map(|output| output.output.clone())
            .collect(),
        procedure_results,
        outcome_fingerprint: "0".repeat(64),
    };
    outcome.outcome_fingerprint = outcome.compute_fingerprint()?;
    outcome.validate_against(input.package, cohort)?;
    Ok(InitialRefitReplayExecution {
        outcome,
        results,
        data_outputs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!(
        "../../../examples/fixtures/training/initial_full_refit_procedure_record.v1.json"
    );

    #[test]
    fn refingerprinted_package_cannot_unbind_a_chart_procedure_input() {
        let fixture: serde_json::Value = serde_json::from_str(FIXTURE).unwrap();
        let mut package: InitialFullRefitPackage =
            serde_json::from_value(fixture["procedure_only"]["package"].clone()).unwrap();
        package.validate().unwrap();
        let plan = &mut package.effective_plan;
        plan.campaign.data_bindings.clear();
        for node in plan.node_plans.values_mut() {
            node.data_bindings.clear();
        }
        plan.campaign_fingerprint = plan.campaign.fingerprint().unwrap();
        let error = package.validate().unwrap_err().to_string();
        assert!(
            error.contains("`chart:diagnostic` terminal procedure `diagnostic` input `x` must be directly bound"),
            "{error}"
        );
    }
}
