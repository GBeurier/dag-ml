#[allow(clippy::too_many_arguments)]
fn proposal_attempt(
    capture: &HostHpoCaptureDeclaration,
    known: &BTreeMap<String, HostHpoSeedResolution>,
    trial_index: u32,
    phase_index: Option<u32>,
    owner_ref_hex: String,
    owner_evidence_hex: String,
    located_choices: Vec<HostHpoLocatedChoice>,
    seed_resolutions: &[HostHpoSeedResolution],
    seed_uses: Vec<HostHpoSeedUse>,
) -> HostHpoAttemptEvidence {
    HostHpoAttemptEvidence {
        trial_index,
        capture_id: capture.capture_id.clone(),
        scope_id: capture.scope_id.clone(),
        search_scope_id: capture.search_scope_id.clone(),
        owner_observation: realization::OwnedAttempt {
            owner_ref_hex: Some(owner_ref_hex.clone()),
            ownership: realization::Ownership::Confirmed,
            status: Some(realization::TrialStatus::Running),
            cleanup: realization::CleanupState::NotAttempted,
            diagnostic_hex: None,
        },
        owner_ref_hex,
        owner_evidence_hex,
        phase_index,
        seed_declarations: capture.seed_declarations.clone(),
        seed_resolutions: seed_closure(known, seed_resolutions, &seed_uses, &located_choices),
        seed_uses,
        located_choices,
        candidate: None,
        failure_stage: None,
        causal_diagnostic_hex: None,
        terminal_capture_id: None,
        terminal_scope_id: None,
    }
}

/// Judge a first proposal against a capture declaration through the closed
/// recorder, with no owner call. Codes are the recorder's own.
pub fn validate_host_hpo_capture_proposal(
    request: &HostHpoCaptureSearchRequest,
    proposal: &HostHpoProposalEvidence,
) -> Result<()> {
    request.validate()?;
    proposal.validate()?;
    if let HostHpoProposalOutcome::Proposed {
        owner_ref_hex,
        owner_evidence_hex,
        located_choices,
        seed_resolutions,
        seed_uses,
        ..
    } = &proposal.outcome
    {
        if let Some(seed_id) = duplicate_seed_id(seed_resolutions) {
            return Err(DagMlError::RuntimeValidation(format!(
                "attempt_evidence: seed_resolution_conflict: seed `{seed_id}` appears twice"
            )));
        }
        let attempt = proposal_attempt(
            &request.capture,
            &BTreeMap::new(),
            0,
            None,
            owner_ref_hex.clone(),
            owner_evidence_hex.clone(),
            located_choices.clone(),
            seed_resolutions,
            seed_uses.clone(),
        );
        dry_check_attempt(&request.capture, &attempt)
            .map_err(|error| DagMlError::RuntimeValidation(format!("attempt_evidence: {error}")))?;
    }
    Ok(())
}

/// Known limit: a publication does not name its publisher. A capture whose
/// publication holds only replayed attempts that never reached a terminal leaves
/// no sealed trace of its id, so reusing that id cannot be detected here.
fn validate_restored_attempt(
    capture_id: &str,
    attempt: &HostHpoAttemptEvidence,
    request: &HostHpoSearchRequest,
    owner_refs: &mut BTreeSet<String>,
) -> Result<()> {
    let observation = &attempt.owner_observation;
    if attempt.capture_id == capture_id
        || attempt.terminal_capture_id.as_deref() == Some(capture_id)
        || !is_nonempty_capture_hex(&attempt.owner_ref_hex)
        || !owner_refs.insert(attempt.owner_ref_hex.clone())
        || observation.owner_ref_hex.as_deref() != Some(attempt.owner_ref_hex.as_str())
        || observation.ownership != realization::Ownership::Confirmed
        || attempt.phase_index != request.phase_index(attempt.trial_index)
    {
        return Err(host_hpo_predecessor_refused(
            "attempt_identity",
            format!(
                "trial {} has no unique owned identity in a prior lineage",
                attempt.trial_index
            ),
        ));
    }
    Ok(())
}

fn same_seed_fact(left: &HostHpoSeedResolution, right: &HostHpoSeedResolution) -> bool {
    left.effective == right.effective
        && left.resolution == right.resolution
        && left.parent == right.parent
        && left.policy == right.policy
}

/// A logical seed id has one value across lineages. Restored seeds are restated
/// per Proposal, so the recorder cannot see two attempts disagreeing, and it
/// cannot compare a new declaration with a sealed one. First use stays local.
fn validate_restored_seed_facts(
    capture: &HostHpoCaptureDeclaration,
    restored: &HostHpoCaptureCheckpoint,
) -> Result<()> {
    let conflict = |seed_id: &str| {
        host_hpo_predecessor_refused(
            "seed_conflict",
            format!("seed `{seed_id}` is restated with a different value"),
        )
    };
    let mut declared: BTreeMap<&str, &Option<realization::SeedValue>> = capture
        .seed_declarations
        .iter()
        .map(|seed| (seed.seed_id.as_str(), &seed.requested))
        .collect();
    let mut resolved: BTreeMap<&str, &HostHpoSeedResolution> = BTreeMap::new();
    let attempts = restored.attempts.iter().chain(
        restored
            .pending_attempts
            .iter()
            .map(|pending| &pending.attempt),
    );
    for attempt in attempts {
        for seed in &attempt.seed_declarations {
            let known = declared
                .entry(seed.seed_id.as_str())
                .or_insert(&seed.requested);
            if *known != &seed.requested {
                return Err(conflict(&seed.seed_id));
            }
        }
        for seed in &attempt.seed_resolutions {
            let known = resolved.entry(seed.seed_id.as_str()).or_insert(seed);
            if !same_seed_fact(known, seed) {
                return Err(conflict(&seed.seed_id));
            }
        }
    }
    Ok(())
}

fn validate_restored_attempts(
    capture_id: &str,
    request: &HostHpoSearchRequest,
    restored: &HostHpoCaptureCheckpoint,
) -> Result<()> {
    let trials = &restored.checkpoint.trials;
    if restored.attempts.len() != trials.len()
        || restored
            .pending_attempts
            .iter()
            .enumerate()
            .any(|(offset, pending)| pending.attempt.trial_index as usize != trials.len() + offset)
    {
        return Err(host_hpo_predecessor_refused(
            "attempt_coverage",
            "every restored trial requires its attempt, and pending attempts must follow them",
        ));
    }
    if restored
        .pending_attempts
        .iter()
        .any(|pending| pending.attempt.trial_index >= request.trial_budget)
    {
        return Err(host_hpo_predecessor_refused(
            "pending_outside_budget",
            "this budget could never serve a pending attempt the owner still holds",
        ));
    }
    let mut owner_refs = BTreeSet::new();
    for (attempt, trial) in restored.attempts.iter().zip(trials) {
        if attempt.trial_index != trial.trial_index() {
            return Err(host_hpo_predecessor_refused(
                "attempt_identity",
                "attempt evidence is bound to another trial",
            ));
        }
        validate_restored_attempt(capture_id, attempt, request, &mut owner_refs)?;
        let (params, variant_id, status, cause) = match trial {
            HostHpoTerminalTrial::Complete { evidence } => (
                &evidence.params,
                &evidence.variant_id,
                realization::TrialStatus::Completed,
                None,
            ),
            HostHpoTerminalTrial::Pruned { evidence } => (
                &evidence.params,
                &evidence.variant_id,
                realization::TrialStatus::Pruned,
                None,
            ),
            HostHpoTerminalTrial::Failed {
                params,
                variant_id,
                error,
                ..
            } => (
                params,
                variant_id,
                realization::TrialStatus::Failed,
                Some(capture_hex(error)),
            ),
        };
        validate_located_values(
            &attempt.owner_evidence_hex,
            &attempt.located_choices,
            params,
        )
        .map_err(|detail| host_hpo_predecessor_refused("attempt_evidence", detail))?;
        let failed = status == realization::TrialStatus::Failed;
        let observation = &attempt.owner_observation;
        let candidate_bound = match &attempt.candidate {
            Some(candidate) => {
                candidate.owner_variant_id == variant_id.as_str()
                    && candidate.parameters_hex == candidate_parameters_hex(params)?
            }
            None => failed && attempt.failure_stage != Some(realization::FailureStage::Evaluation),
        };
        // The owner's own diagnostic may honestly differ, for example by
        // truncation; only the coordinator's cause binds to the trial error.
        if observation.status != Some(status)
            || (failed && observation.cleanup != realization::CleanupState::Confirmed)
            || failed != attempt.failure_stage.is_some()
            || attempt.causal_diagnostic_hex != cause
            || attempt.terminal_capture_id.is_none()
            || attempt.terminal_scope_id.is_none()
            || !candidate_bound
        {
            return Err(host_hpo_predecessor_refused(
                "attempt_terminal",
                format!(
                    "trial {} lacks its actual terminal evidence",
                    attempt.trial_index
                ),
            ));
        }
    }
    for pending in &restored.pending_attempts {
        let attempt = &pending.attempt;
        validate_restored_attempt(capture_id, attempt, request, &mut owner_refs)?;
        validate_located_values(
            &attempt.owner_evidence_hex,
            &attempt.located_choices,
            &pending.params,
        )
        .map_err(|detail| host_hpo_predecessor_refused("attempt_evidence", detail))?;
        if attempt.owner_observation.status != Some(realization::TrialStatus::Running)
            || attempt.failure_stage.is_some()
            || attempt.causal_diagnostic_hex.is_some()
            || attempt.terminal_capture_id.is_some()
            || attempt.terminal_scope_id.is_some()
        {
            return Err(host_hpo_predecessor_refused(
                "attempt_terminal",
                format!(
                    "pending trial {} is not a running attempt",
                    attempt.trial_index
                ),
            ));
        }
    }
    Ok(())
}

/// Known limit: a prior attempt of unknown ownership refuses even once the pair
/// verifies, so a host that reports a raised ask is refused while one that omits
/// it passes on the digest alone. This stays conservative until Root decides
/// otherwise, and it is safe only if the owner digest covers all proposal state.
fn validate_prior_attempts(
    capture: &HostHpoCaptureDeclaration,
    publication: &HostHpoCapturePublication,
) -> Result<()> {
    let checkpoint = &publication.checkpoint;
    let required = host_hpo_capture_prefix_provenance(publication)?;
    for failed in &capture.failed_attempts {
        let Some(prefix) = &failed.trusted_prefix_ref else {
            if failed.owned_attempts.is_empty() {
                continue;
            }
            return Err(host_hpo_predecessor_refused(
                "unbound_prior_attempts",
                "failed attempts without a trusted prefix cannot pair with this publication",
            ));
        };
        if prefix.checkpoint_fingerprint != checkpoint.fingerprint {
            return Err(host_hpo_predecessor_refused(
                "prefix_mismatch",
                "trusted prefix does not name the restored checkpoint",
            ));
        }
        if prefix.pair_fingerprint != publication.pair_fingerprint {
            return Err(host_hpo_predecessor_refused(
                "pair_mismatch",
                "trusted prefix names another owner pair",
            ));
        }
        if !checkpoint
            .attempts
            .iter()
            .any(|attempt| attempt.owner_ref_hex == prefix.owner_ref_hex)
        {
            return Err(host_hpo_predecessor_refused(
                "prefix_owner_mismatch",
                "trusted prefix owner reference is not a restored attempt",
            ));
        }
    }
    for failed in &capture.failed_attempts {
        for attempt in &failed.owned_attempts {
            if attempt.ownership != realization::Ownership::Confirmed
                || !is_terminal_status(attempt.status)
            {
                return Err(host_hpo_predecessor_refused(
                    "prior_attempt_uncertain",
                    "a prior attempt has unknown ownership or no terminal observation",
                ));
            }
            if !checkpoint.attempts.iter().any(|restored| {
                attempt.owner_ref_hex.as_deref() == Some(restored.owner_ref_hex.as_str())
                    && restored.owner_observation.status == attempt.status
            }) {
                return Err(host_hpo_predecessor_refused(
                    "prior_attempt_outside_prefix",
                    "a prior attempt mutated owner state outside the restored prefix",
                ));
            }
        }
    }
    if let Some(missing) = required
        .iter()
        .find(|failed| !capture.failed_attempts.contains(failed))
    {
        return Err(host_hpo_predecessor_refused(
            "unpaired_failed_trial",
            format!(
                "failed attempt of capture {:?} lacks its exact derived provenance",
                missing.failed_capture_id
            ),
        ));
    }
    if capture
        .failed_attempts
        .iter()
        .any(|failed| !failed.owned_attempts.is_empty() && !required.contains(failed))
    {
        return Err(host_hpo_predecessor_refused(
            "prior_attempt_outside_prefix",
            "extra failed-attempt provenance may not carry owned attempts",
        ));
    }
    Ok(())
}

/// Pure cross-binding of capture lineage, observed owner state, a restored
/// publication and prior failed attempts, in the order a resume must be judged.
/// Detail strings start with a stable refusal code. `observed = None` checks
/// self-consistency only, before an owner read is available.
pub fn validate_host_hpo_capture_lineage(
    request: &HostHpoCaptureSearchRequest,
    publication: Option<&HostHpoCapturePublication>,
    observed: Option<&HostHpoProposalState>,
) -> Result<()> {
    request.validate()?;
    if let Some(state) = observed {
        validate_owner_state(state)?;
    }
    let capture = &request.capture;
    if capture
        .failed_attempts
        .iter()
        .any(|failed| failed.failed_capture_id.as_deref() == Some(capture.capture_id.as_str()))
    {
        return Err(host_hpo_predecessor_refused(
            "capture_lineage_reused",
            "a resumed capture requires a new capture_id",
        ));
    }
    let Some(publication) = publication else {
        if capture
            .failed_attempts
            .iter()
            .any(|failed| failed.trusted_prefix_ref.is_some())
        {
            return Err(host_hpo_predecessor_refused(
                "prefix_mismatch",
                "a trusted prefix requires its restored publication",
            ));
        }
        if observed.is_some_and(|state| state.owner_trial_count != 0)
            || capture
                .failed_attempts
                .iter()
                .any(|failed| !failed.owned_attempts.is_empty())
        {
            return Err(host_hpo_predecessor_refused(
                "fresh_store_required",
                "a capture without a publication requires an empty owner store",
            ));
        }
        return Ok(());
    };
    let restored = &publication.checkpoint;
    if restored.schema_version != CAPTURE_CHECKPOINT_SCHEMA_VERSION {
        return Err(host_hpo_predecessor_refused(
            "checkpoint_version",
            "captured resume requires checkpoint schema version 2",
        ));
    }
    if restored.source_digest != capture.source_digest {
        return Err(host_hpo_predecessor_refused(
            "declaration_mismatch",
            "restored checkpoint belongs to another declaration",
        ));
    }
    restored.verify_seal()?;
    restored
        .checkpoint
        .verify_seal()
        .map_err(|error| host_hpo_predecessor_refused("checkpoint_seal", error))?;
    let (Some(pair), Some(stored_owner)) = (
        &publication.pair_fingerprint,
        &publication.owner_checkpoint_fingerprint,
    ) else {
        return Err(host_hpo_predecessor_refused(
            "pair_unavailable",
            "this publication has no owner pair",
        ));
    };
    if !is_owner_state_digest(stored_owner) {
        return Err(host_hpo_predecessor_refused(
            "owner_state_invalid",
            "stored owner state must be a canonical 64-hex digest",
        ));
    }
    let stored = host_hpo_capture_pair_fingerprint(
        restored,
        stored_owner,
        publication.structural_binding.as_ref(),
    )?;
    if &stored != pair {
        return Err(host_hpo_predecessor_refused(
            "pair_mismatch",
            "stored pair does not cover this publication",
        ));
    }
    if let Some(state) = observed {
        let Some(owner) = &state.owner_checkpoint_fingerprint else {
            return Err(host_hpo_predecessor_refused(
                "pair_unavailable",
                "the owner has no pairable state",
            ));
        };
        let current =
            host_hpo_capture_pair_fingerprint(restored, owner, state.structural_binding.as_ref())?;
        if &current != pair {
            return Err(host_hpo_predecessor_refused(
                "pair_mismatch",
                "observed owner state does not pair with this publication",
            ));
        }
        let expected = restored.checkpoint.trials.len() + restored.pending_attempts.len();
        if state.owner_trial_count != expected as u64 {
            return Err(host_hpo_predecessor_refused(
                "owner_row_mismatch",
                "the owner holds a different number of trials",
            ));
        }
    }
    validate_restored_attempts(&capture.capture_id, &request.request, restored)?;
    validate_restored_seed_facts(capture, restored)?;
    validate_prior_attempts(capture, publication)?;
    dry_replay_restored(capture, restored)
}

fn validate_restored_candidates(
    plan: &ExecutionPlan,
    request: &HostHpoSearchRequest,
    restored: &HostHpoCaptureCheckpoint,
) -> Result<()> {
    plan.validate()?;
    let objective = restored.checkpoint.binding.objective_fingerprint.as_str();
    let terminal = restored.attempts.iter().zip(&restored.checkpoint.trials);
    let mut bound = Vec::new();
    for (attempt, trial) in terminal {
        let params = match trial {
            HostHpoTerminalTrial::Complete { evidence } => &evidence.params,
            HostHpoTerminalTrial::Pruned { evidence } => &evidence.params,
            HostHpoTerminalTrial::Failed { params, .. } => params,
        };
        bound.push((attempt, params));
    }
    bound.extend(
        restored
            .pending_attempts
            .iter()
            .map(|pending| (&pending.attempt, &pending.params)),
    );
    for (attempt, params) in bound {
        if let Some(candidate) = &attempt.candidate {
            let planned = host_hpo_candidate_plan(
                plan,
                request,
                attempt.trial_index,
                params,
                objective,
                None,
            )
            .and_then(|plan| candidate_evidence(&plan, params))
            .map_err(|error| host_hpo_predecessor_refused("candidate_identity", error))?;
            if &planned != candidate {
                return Err(host_hpo_predecessor_refused(
                    "candidate_identity",
                    format!(
                        "trial {} candidate differs from its plan",
                        attempt.trial_index
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Complete qualified-resume validation. It calls no proposal, progress or
/// recovery operation, so hosts can run it before any owner mutation.
pub fn validate_host_hpo_capture_resume(
    plan: &ExecutionPlan,
    request: &HostHpoCaptureSearchRequest,
    options: Option<&HostHpoCaptureResumeOptions>,
    observed: Option<&HostHpoProposalState>,
) -> Result<()> {
    let publication = options.and_then(|options| options.publication.as_ref());
    validate_host_hpo_capture_lineage(request, publication, observed)?;
    if let Some(node) = plan.node_plans.keys().find(|node| {
        !request
            .capture
            .node_ids
            .iter()
            .any(|id| id == node.as_str())
    }) {
        return Err(DagMlError::RuntimeValidation(format!(
            "declaration_node_mismatch: plan node `{node}` is not declared"
        )));
    }
    if let Some(options) = options {
        prepare_host_hpo_checkpoint(plan, &request.request, &options.ordinary()).map_err(
            |error| {
                if publication.is_some() {
                    host_hpo_predecessor_refused("checkpoint_binding", error)
                } else {
                    error
                }
            },
        )?;
    }
    if let Some(publication) = publication {
        validate_restored_candidates(plan, &request.request, &publication.checkpoint)?;
    }
    Ok(())
}
