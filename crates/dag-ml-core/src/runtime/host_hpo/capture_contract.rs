/// Exact diagnostic for pending siblings of a candidate-planning failure.
/// Other failure edges keep their actual stage and cause.
pub const HOST_HPO_PLANNING_SIBLING_DIAGNOSTIC: &str =
    "not evaluated; owning window planning failed";

const CAPTURE_REQUEST_SCHEMA_VERSION: u32 = 2;
const CAPTURE_CHECKPOINT_SCHEMA_VERSION: u32 = 2;
const PROPOSAL_EVIDENCE_SCHEMA_VERSION: u32 = 1;

fn required_option<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    deserializer: D,
) -> std::result::Result<Option<T>, D::Error> {
    Option::deserialize(deserializer)
}

fn capture_hex(text: &str) -> String {
    crate::canonical::bytes_to_hex(text.as_bytes())
}

fn is_capture_hex(text: &str) -> bool {
    text.len().is_multiple_of(2)
        && text
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn is_nonempty_capture_hex(text: &str) -> bool {
    !text.is_empty() && is_capture_hex(text)
}

fn decode_capture_hex(text: &str) -> Option<Vec<u8>> {
    if !is_capture_hex(text) {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&text[index..index + 2], 16).ok())
        .collect()
}

fn is_terminal_status(status: Option<realization::TrialStatus>) -> bool {
    matches!(
        status,
        Some(
            realization::TrialStatus::Completed
                | realization::TrialStatus::Failed
                | realization::TrialStatus::Pruned
                | realization::TrialStatus::Cancelled
        )
    )
}

fn failure_stage_name(stage: realization::FailureStage) -> &'static str {
    match stage {
        realization::FailureStage::Ask => "ask",
        realization::FailureStage::ParameterResolution => "parameter_resolution",
        realization::FailureStage::ProposalConversion => "proposal_conversion",
        realization::FailureStage::CandidatePlanning => "candidate_planning",
        realization::FailureStage::RunContextCreation => "run_context_creation",
        realization::FailureStage::ProviderCreation => "provider_creation",
        realization::FailureStage::ControllerCreation => "controller_creation",
        realization::FailureStage::Evaluation => "evaluation",
        realization::FailureStage::Cleanup => "cleanup",
        realization::FailureStage::OrphanRecovery => "orphan_recovery",
    }
}

/// Whether a failed stage may have consumed owner randomness.
fn stage_consumption(stage: realization::FailureStage) -> realization::Consumption {
    match stage {
        realization::FailureStage::CandidatePlanning
        | realization::FailureStage::RunContextCreation => realization::Consumption::None,
        _ => realization::Consumption::Unknown,
    }
}

fn host_hpo_predecessor_refused(code: &str, detail: impl std::fmt::Display) -> DagMlError {
    DagMlError::HostHpoPredecessorRefused(format!("{code}: {detail}"))
}

fn evidence_refusal(error: &realization::CaptureError) -> DagMlError {
    DagMlError::RuntimeValidation(format!("realization evidence refused: {error}"))
}

fn proposal_scope(trial_index: u32) -> String {
    format!("proposal:{trial_index:010}")
}

fn terminal_scope(trial_index: u32) -> String {
    format!("terminal:{trial_index:010}")
}

fn visit_id(trial_index: u32) -> String {
    format!("visit:{trial_index:010}")
}

fn trial_id(trial_index: u32) -> String {
    format!("trial:{trial_index:010}")
}

/// A seed declared before any ask. `requested = None` is absence, not zero.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoSeedDeclaration {
    pub seed_id: String,
    #[serde(deserialize_with = "required_option")]
    pub requested: Option<realization::SeedValue>,
}

/// Capture declaration and failed-attempt provenance of the capture-gated route.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoCaptureDeclaration {
    pub capture_id: String,
    pub scope_id: String,
    pub search_scope_id: String,
    pub declaration_text: String,
    pub source_digest: String,
    pub node_ids: Vec<String>,
    pub seed_declarations: Vec<HostHpoSeedDeclaration>,
    pub failed_attempts: Vec<realization::FailedAttempt>,
}

/// Selects capture cleanup and evidence. `request` is the unchanged v1 document,
/// so scientific objective identity does not depend on capture lineage.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoCaptureSearchRequest {
    pub schema_version: u32,
    pub request: HostHpoSearchRequest,
    pub capture: HostHpoCaptureDeclaration,
}

impl HostHpoCaptureSearchRequest {
    /// Admit the declaration, prior attempts and seed declarations through the
    /// closed realization recorder, without writing any evidence.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != CAPTURE_REQUEST_SCHEMA_VERSION {
            return Err(DagMlError::RuntimeValidation(
                "captured host HPO requires request schema version 2".into(),
            ));
        }
        let mut recorder = realization::Recorder::new(
            std::io::sink(),
            &self.capture.capture_id,
            realization::Limits::default(),
        )
        .map_err(|error| capture_opening_refusal(&error, false))?;
        for event in capture_opening_events(&self.capture) {
            let provenance = matches!(event, realization::Event::CaptureProvenance { .. });
            recorder
                .record(&event)
                .map_err(|error| capture_opening_refusal(&error, provenance))?;
        }
        Ok(())
    }
}

fn capture_opening_refusal(error: &realization::CaptureError, provenance: bool) -> DagMlError {
    if provenance {
        host_hpo_predecessor_refused("failed_attempt", error)
    } else {
        DagMlError::RuntimeValidation(format!("host HPO capture declaration refused: {error}"))
    }
}

/// One located proposal value. `value_hex` is the UTF-8 JSON text of
/// `params[parameter]`, so restoration never reconstructs a choice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoLocatedChoice {
    pub choice_id: String,
    pub parameter: String,
    pub node_id: String,
    pub source_path_hex: Vec<String>,
    pub value_hex: String,
    pub semantics: realization::ChoiceSemantics,
    #[serde(deserialize_with = "required_option")]
    pub seed_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoSeedParent {
    pub seed_id: String,
    pub value_slot: realization::ValueSlot,
}

/// Effective seed fact. In a proposal it lists a seed first used there; in an
/// attempt it also covers earlier seeds the attempt references, with their first
/// use inside that attempt, so replay needs no reconstruction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoSeedResolution {
    pub seed_id: String,
    pub effective: realization::SeedValue,
    pub resolution: realization::ResolutionKind,
    #[serde(deserialize_with = "required_option")]
    pub parent: Option<HostHpoSeedParent>,
    #[serde(deserialize_with = "required_option")]
    pub policy: Option<realization::Policy>,
    pub first_actual_use_id: String,
}

/// A real draw from a seed that is not itself a located choice.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoSeedUse {
    pub use_id: String,
    pub seed_id: String,
    pub operation: realization::Policy,
}

/// Closed result of one captured ask. `Failed` is how failures in stages only
/// the host bridge can see reach the coordinator: `owned_attempt = None` is an
/// authoritative observation that no attempt exists, while an unknown attempt
/// keeps `ownership = unknown`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum HostHpoProposalOutcome {
    Proposed {
        owner_ref_hex: String,
        owner_evidence_hex: String,
        params: BTreeMap<String, serde_json::Value>,
        located_choices: Vec<HostHpoLocatedChoice>,
        seed_resolutions: Vec<HostHpoSeedResolution>,
        seed_uses: Vec<HostHpoSeedUse>,
    },
    /// A struct variant, because serde ignores unknown fields on an internally
    /// tagged unit variant.
    Exhausted {},
    Failed {
        failure_stage: realization::FailureStage,
        causal_diagnostic_hex: String,
        consumption: realization::Consumption,
        #[serde(deserialize_with = "required_option")]
        owned_attempt: Option<realization::OwnedAttempt>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoProposalEvidence {
    pub schema_version: u32,
    pub outcome: HostHpoProposalOutcome,
}

impl HostHpoProposalEvidence {
    /// Check the envelope and bind located values to the proposed parameters.
    /// Seed and node facts are judged by the closed recorder, not here.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != PROPOSAL_EVIDENCE_SCHEMA_VERSION {
            return Err(DagMlError::RuntimeValidation(
                "attempt_evidence: unsupported proposal evidence schema version".into(),
            ));
        }
        match &self.outcome {
            HostHpoProposalOutcome::Proposed {
                owner_ref_hex,
                owner_evidence_hex,
                params,
                located_choices,
                ..
            } => {
                if !is_nonempty_capture_hex(owner_ref_hex) {
                    return Err(DagMlError::RuntimeValidation(
                        "attempt_evidence: proposal has no owner reference".into(),
                    ));
                }
                validate_located_values(owner_evidence_hex, located_choices, params).map_err(
                    |detail| DagMlError::RuntimeValidation(format!("attempt_evidence: {detail}")),
                )
            }
            HostHpoProposalOutcome::Exhausted {} => Ok(()),
            HostHpoProposalOutcome::Failed {
                failure_stage,
                causal_diagnostic_hex,
                ..
            } => {
                let bridge_stage = matches!(
                    failure_stage,
                    realization::FailureStage::Ask
                        | realization::FailureStage::ParameterResolution
                        | realization::FailureStage::ProposalConversion
                );
                if !bridge_stage || !is_capture_hex(causal_diagnostic_hex) {
                    return Err(DagMlError::RuntimeValidation(
                        "attempt_evidence: proposal failure names a coordinator stage or an invalid diagnostic"
                            .into(),
                    ));
                }
                Ok(())
            }
        }
    }
}

fn duplicate_seed_id(seeds: &[HostHpoSeedResolution]) -> Option<&str> {
    let mut seen = BTreeSet::new();
    seeds
        .iter()
        .map(|seed| seed.seed_id.as_str())
        .find(|seed_id| !seen.insert(*seed_id))
}

fn validate_located_values(
    owner_evidence_hex: &str,
    choices: &[HostHpoLocatedChoice],
    params: &BTreeMap<String, serde_json::Value>,
) -> std::result::Result<(), String> {
    if !is_nonempty_capture_hex(owner_evidence_hex) {
        return Err("owner evidence is missing".into());
    }
    let mut located = BTreeSet::new();
    for choice in choices {
        let value = decode_capture_hex(&choice.value_hex)
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok());
        if value.is_none()
            || value.as_ref() != params.get(&choice.parameter)
            || !located.insert(choice.parameter.as_str())
        {
            return Err(format!(
                "located choice `{}` does not bind exactly one proposal value",
                choice.choice_id
            ));
        }
    }
    if located.len() != params.len() {
        return Err("every proposal value requires a located choice".into());
    }
    Ok(())
}

/// Observed owner proposal state. Reading it must not draw or mutate.
///
/// All resume safety rests on `owner_checkpoint_fingerprint`. It fills the
/// existing pair slot and must be a canonical 64-hex TCV1 digest of everything
/// that can change a future proposal: trial rows and status, sampler and RNG
/// state, pending parameters and owner configuration. A digest of rows alone is
/// insufficient wherever that state can move independently of them. An owner
/// that cannot expose and persist it reports `None`, which refuses qualified
/// resume; it must never guess or restore a seed to fill the gap.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoProposalState {
    /// `None` means no pairable owner state exists, which refuses resume.
    #[serde(deserialize_with = "required_option")]
    pub owner_checkpoint_fingerprint: Option<String>,
    #[serde(deserialize_with = "required_option")]
    pub structural_binding: Option<serde_json::Value>,
    /// Every trial the owner holds, terminal or still running.
    pub owner_trial_count: u64,
}

fn is_owner_state_digest(value: &str) -> bool {
    value.len() == 64 && is_capture_hex(value)
}

fn validate_owner_state(state: &HostHpoProposalState) -> Result<()> {
    if state
        .owner_checkpoint_fingerprint
        .as_deref()
        .is_some_and(|digest| !is_owner_state_digest(digest))
    {
        return Err(host_hpo_predecessor_refused(
            "owner_state_invalid",
            "owner state must be a canonical 64-hex digest",
        ));
    }
    Ok(())
}

/// Capture-gated proposal producer. Trials are addressed by the owner reference
/// the owner returned, never by a requested index.
pub trait HostHpoCaptureProposalSource {
    /// Read current owner state with no draw and no transition.
    fn proposal_state(&mut self) -> Result<HostHpoProposalState>;
    /// Register the owner trial before validating anything about it, and report
    /// a failure after a confirmed ask through a `Failed` outcome. A raised error
    /// keeps ownership unknown.
    ///
    /// A logical seed id has one immutable value across capture lineages. An
    /// owner that resumed may omit a seed the restored publication resolved, and
    /// the coordinator carries the sealed fact forward with no draw; if it
    /// restates that seed, the facts must match exactly.
    fn ask_evidence(
        &mut self,
        trial_index: u32,
        phase_index: Option<u32>,
    ) -> Result<HostHpoProposalEvidence>;
    fn tell(&mut self, owner_ref_hex: &str, score: f64) -> Result<()>;
    fn report_intermediate(
        &mut self,
        _owner_ref_hex: &str,
        _step: u32,
        _score: f64,
    ) -> Result<bool> {
        Ok(false)
    }
    fn pruned(&mut self, owner_ref_hex: &str) -> Result<()>;
    /// Query owner status first and transition only a RUNNING trial through the
    /// genuine Failed API. A terminal trial returns its observation unchanged.
    /// `stage = None` is an edge with no known stage. `diagnostic_hex` is the
    /// owner's own text, which may be truncated; return it as observed, or null.
    fn fail(
        &mut self,
        owner_ref_hex: &str,
        stage: Option<realization::FailureStage>,
        diagnostic: &str,
    ) -> Result<realization::OwnedAttempt>;
}

/// Identity of the planned candidate, taken from the actual candidate plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoCandidateEvidence {
    pub owner_variant_id: String,
    pub owner_fingerprint: String,
    pub active_node_ids: Vec<String>,
    pub parameters_hex: String,
}

fn candidate_parameters_hex(params: &BTreeMap<String, serde_json::Value>) -> Result<String> {
    Ok(crate::canonical::bytes_to_hex(&crate::stable_json::to_vec(
        params,
    )?))
}

fn candidate_evidence(
    plan: &ExecutionPlan,
    params: &BTreeMap<String, serde_json::Value>,
) -> Result<HostHpoCandidateEvidence> {
    let variant = &plan.variants[0];
    Ok(HostHpoCandidateEvidence {
        owner_variant_id: variant.variant_id.as_str().to_owned(),
        owner_fingerprint: variant.fingerprint.clone(),
        active_node_ids: plan
            .node_plans
            .keys()
            .map(|node| node.as_str().to_owned())
            .collect(),
        parameters_hex: candidate_parameters_hex(params)?,
    })
}

/// Real per-attempt evidence: everything the closed recorder needs to replay
/// this attempt, in the order it was recorded.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoAttemptEvidence {
    pub trial_index: u32,
    /// The capture that asked this trial. A replayed attempt keeps it.
    pub capture_id: String,
    pub scope_id: String,
    /// The Search scope its live seed facts were recorded in.
    pub search_scope_id: String,
    pub owner_ref_hex: String,
    pub owner_evidence_hex: String,
    #[serde(deserialize_with = "required_option")]
    pub phase_index: Option<u32>,
    pub seed_declarations: Vec<HostHpoSeedDeclaration>,
    pub seed_resolutions: Vec<HostHpoSeedResolution>,
    pub seed_uses: Vec<HostHpoSeedUse>,
    pub located_choices: Vec<HostHpoLocatedChoice>,
    /// Null is the honest `not_materialized` state.
    #[serde(deserialize_with = "required_option")]
    pub candidate: Option<HostHpoCandidateEvidence>,
    #[serde(deserialize_with = "required_option")]
    pub failure_stage: Option<realization::FailureStage>,
    #[serde(deserialize_with = "required_option")]
    pub causal_diagnostic_hex: Option<String>,
    /// The capture that observed the terminal transition; null while pending.
    #[serde(deserialize_with = "required_option")]
    pub terminal_capture_id: Option<String>,
    #[serde(deserialize_with = "required_option")]
    pub terminal_scope_id: Option<String>,
    pub owner_observation: realization::OwnedAttempt,
}

/// An asked trial still RUNNING at publication. It replays from these sealed
/// values, so resuming it never reaches the owner's ask.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoPendingAttempt {
    pub params: BTreeMap<String, serde_json::Value>,
    pub attempt: HostHpoAttemptEvidence,
}

/// Sealed v1 checkpoint plus the evidence needed to restore each attempt.
/// An aborted window publishes none of these.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoCaptureCheckpoint {
    pub schema_version: u32,
    pub checkpoint: HostHpoCheckpoint,
    pub source_digest: String,
    pub attempts: Vec<HostHpoAttemptEvidence>,
    pub pending_attempts: Vec<HostHpoPendingAttempt>,
    pub fingerprint: String,
}

impl HostHpoCaptureCheckpoint {
    fn seal(&mut self) -> Result<()> {
        self.fingerprint = stable_json_fingerprint(&(
            self.schema_version,
            &self.checkpoint.fingerprint,
            &self.source_digest,
            &self.attempts,
            &self.pending_attempts,
        ))?;
        Ok(())
    }

    pub fn verify_seal(&self) -> Result<()> {
        let mut sealed = self.clone();
        sealed.seal()?;
        if sealed.fingerprint != self.fingerprint {
            return Err(host_hpo_predecessor_refused(
                "checkpoint_seal",
                "captured checkpoint integrity fingerprint mismatch",
            ));
        }
        Ok(())
    }
}

/// TCV1 pair over observed owner state and the sealed checkpoint. This is the
/// existing `pair_fingerprint` preimage, with no new hash dimension. An absent
/// `structural_binding` is omitted from the preimage, not encoded as null, so
/// another producer must drop the key to reach the same digest.
pub fn host_hpo_capture_pair_fingerprint(
    checkpoint: &HostHpoCaptureCheckpoint,
    owner_checkpoint_fingerprint: &str,
    structural_binding: Option<&serde_json::Value>,
) -> Result<String> {
    let typed = |raw: String| {
        crate::canonical::parse_typed_json(&raw)
            .map_err(|error| DagMlError::RuntimeValidation(format!("pair canonical: {error}")))
    };
    let mut entries = vec![
        (
            "checkpoint_fingerprint".to_owned(),
            crate::canonical::TypedCanonicalValue::String(owner_checkpoint_fingerprint.to_owned()),
        ),
        (
            "native_checkpoint".to_owned(),
            typed(serde_json::to_string(checkpoint)?)?,
        ),
    ];
    if let Some(binding) = structural_binding {
        entries.push((
            "structural_binding".to_owned(),
            typed(serde_json::to_string(binding)?)?,
        ));
    }
    crate::canonical::tcv1_sha256(&crate::canonical::TypedCanonicalValue::Object(entries))
        .map_err(|error| DagMlError::RuntimeValidation(format!("pair canonical: {error}")))
}

/// One publication: a sealed checkpoint paired with the owner state observed
/// after the last transition. A null pair is honest and refuses resume.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HostHpoCapturePublication {
    pub checkpoint: HostHpoCaptureCheckpoint,
    #[serde(deserialize_with = "required_option")]
    pub owner_checkpoint_fingerprint: Option<String>,
    #[serde(deserialize_with = "required_option")]
    pub structural_binding: Option<serde_json::Value>,
    #[serde(deserialize_with = "required_option")]
    pub pair_fingerprint: Option<String>,
}

/// Failed-attempt provenance derived from a sealed publication, so a Failed
/// prefix stays resumable after the original report is gone.
pub fn host_hpo_capture_prefix_provenance(
    publication: &HostHpoCapturePublication,
) -> Result<Vec<realization::FailedAttempt>> {
    let Some(pair_fingerprint) = &publication.pair_fingerprint else {
        return Err(host_hpo_predecessor_refused(
            "pair_unavailable",
            "this publication has no owner pair",
        ));
    };
    let checkpoint = &publication.checkpoint;
    Ok(checkpoint
        .attempts
        .iter()
        .filter(|attempt| {
            attempt.owner_observation.status == Some(realization::TrialStatus::Failed)
        })
        .map(|attempt| realization::FailedAttempt {
            failed_capture_id: attempt.terminal_capture_id.clone(),
            failed_scope_id: attempt.terminal_scope_id.clone(),
            failure_stage: attempt.failure_stage,
            causal_diagnostic_hex: attempt.causal_diagnostic_hex.clone().unwrap_or_default(),
            owned_attempts: vec![attempt.owner_observation.clone()],
            trusted_prefix_ref: Some(realization::PrefixRef {
                owner_ref_hex: attempt.owner_ref_hex.clone(),
                checkpoint_fingerprint: checkpoint.fingerprint.clone(),
                pair_fingerprint: Some(pair_fingerprint.clone()),
            }),
        })
        .collect())
}

/// Durable publication of the capture route, with the ordinary ordering:
/// prepare the terminal, transition the owner, then publish. A prepared
/// checkpoint is prospective and never resumable.
pub trait HostHpoCaptureProgress {
    fn prepare_terminal(
        &mut self,
        _checkpoint: &HostHpoCaptureCheckpoint,
        _status: HostHpoSearchStatus,
    ) -> Result<()> {
        Ok(())
    }

    fn checkpoint(
        &mut self,
        publication: &HostHpoCapturePublication,
        status: HostHpoSearchStatus,
    ) -> Result<bool>;
}

pub struct HostHpoCaptureResumeOptions {
    pub data_fingerprint: String,
    pub publication: Option<HostHpoCapturePublication>,
}

impl HostHpoCaptureResumeOptions {
    fn ordinary(&self) -> HostHpoResumeOptions {
        HostHpoResumeOptions {
            data_fingerprint: self.data_fingerprint.clone(),
            checkpoint: self
                .publication
                .as_ref()
                .map(|publication| publication.checkpoint.checkpoint.clone()),
        }
    }
}

/// The real completion record and the commitment `verify_stream` checks it with.
#[derive(Clone, Debug, Serialize)]
pub struct HostHpoCaptureCompletion {
    pub completion: realization::Completion,
    pub expected_commitment: realization::ExpectedCohortCommitment,
}

/// A returned search outcome. `completion` is present once the stream closed
/// with every owner trial accounted for. A `Running` browser window has none
/// yet, and neither does a stream that `uncaptured_pending` lists trials for.
#[derive(Clone, Debug, Serialize)]
pub struct HostHpoCaptureOutcome {
    pub outcome: HostHpoSearchOutcome,
    pub publication: Option<HostHpoCapturePublication>,
    pub attempts: Vec<HostHpoAttemptEvidence>,
    pub failed_attempts: Vec<realization::FailedAttempt>,
    pub completion: Option<HostHpoCaptureCompletion>,
    /// Trials the owner still holds RUNNING that no stream closed, by index.
    pub uncaptured_pending: Vec<u32>,
    /// How the stream ended when it could not complete, including whether its
    /// prefix reached the sink.
    pub refusal: Option<crate::error::HostHpoCaptureEvidence>,
    /// Non-fatal failures, such as an owner state read that left a null pair.
    pub secondary_errors: Vec<crate::error::DagMlErrorDescriptor>,
    pub evidence_errors: Vec<crate::error::DagMlErrorDescriptor>,
}

/// How a returned status closed the stream.
#[derive(Default)]
struct HostHpoCaptureClosure {
    completion: Option<HostHpoCaptureCompletion>,
    uncaptured_pending: Vec<u32>,
    refusal: Option<crate::error::HostHpoCaptureEvidence>,
}
