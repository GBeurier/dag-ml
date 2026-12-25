#[derive(Clone)]
struct HostHpoCapturePrimary {
    trial_index: Option<u32>,
    stage: Option<realization::FailureStage>,
    descriptor: crate::error::DagMlErrorDescriptor,
    causal_diagnostic_hex: String,
}

impl HostHpoCapturePrimary {
    fn new(
        trial_index: Option<u32>,
        stage: Option<realization::FailureStage>,
        error: &DagMlError,
        causal_diagnostic_hex: Option<String>,
    ) -> Self {
        let descriptor = error.descriptor();
        Self {
            trial_index,
            stage,
            causal_diagnostic_hex: causal_diagnostic_hex
                .unwrap_or_else(|| capture_hex(&descriptor.message)),
            descriptor,
        }
    }
}

#[derive(Default)]
struct HostHpoCaptureLedger {
    /// Confirmed attempts not yet known terminal. Only these may be cleaned.
    pending: BTreeMap<u32, HostHpoPendingAttempt>,
    /// Sealed pending attempts not yet served again.
    retained: BTreeMap<u32, HostHpoPendingAttempt>,
    settled: BTreeMap<u32, HostHpoAttemptEvidence>,
    /// Checkpoint reference of each pending attempt replayed from a publication.
    origins: BTreeMap<u32, String>,
    /// Attempts whose Proposal scope is open in the stream.
    open_proposals: BTreeSet<u32>,
    /// The actual failing stage of a trial, where it is known.
    staged: BTreeMap<u32, realization::FailureStage>,
    /// Seeds resolved in this lineage's Search scope.
    resolved: BTreeMap<String, HostHpoSeedResolution>,
    /// Sealed seed facts of the restored publication, carried forward with no
    /// draw when this lineage first references them.
    restored_seeds: BTreeMap<String, HostHpoSeedResolution>,
    owner_refs: BTreeSet<String>,
    /// Failure and cleanup observations for the abort report.
    observations: Vec<realization::OwnedAttempt>,
    primary: Option<HostHpoCapturePrimary>,
    secondary_errors: Vec<crate::error::DagMlErrorDescriptor>,
    cleanup_errors: Vec<crate::error::DagMlErrorDescriptor>,
    operation_recorded: bool,
    owner_state: Option<HostHpoProposalState>,
    published: Option<HostHpoCapturePublication>,
    terminal: bool,
}

impl HostHpoCaptureLedger {
    /// Refuse a proposal's own seed facts before they reach the live recorder.
    fn seed_restatement_refusal(&self, seeds: &[HostHpoSeedResolution]) -> Option<String> {
        if let Some(seed_id) = duplicate_seed_id(seeds) {
            return Some(format!(
                "seed_resolution_conflict: seed `{seed_id}` appears twice"
            ));
        }
        seeds.iter().find_map(|seed| {
            let seed_id = &seed.seed_id;
            if self.resolved.contains_key(seed_id) {
                return Some(format!(
                    "seed_resolution_conflict: seed `{seed_id}` is already resolved"
                ));
            }
            self.restored_seeds
                .get(seed_id)
                .filter(|restored| !same_seed_fact(restored, seed))
                .map(|_| format!("seed_conflict: seed `{seed_id}` differs from its restored value"))
        })
    }

    fn record_unowned(&mut self, owner_ref_hex: Option<String>, diagnostic: &str) {
        self.observations.push(realization::OwnedAttempt {
            owner_ref_hex,
            ownership: realization::Ownership::Unknown,
            status: None,
            cleanup: realization::CleanupState::NotAttempted,
            diagnostic_hex: Some(capture_hex(diagnostic)),
        });
    }

    fn close_transitioned(
        &mut self,
        capture: &HostHpoCaptureDeclaration,
        trial_index: u32,
        status: realization::TrialStatus,
    ) -> Option<HostHpoAttemptEvidence> {
        let mut attempt = self.pending.remove(&trial_index)?.attempt;
        attempt.owner_observation.status = Some(status);
        attempt.terminal_capture_id = Some(capture.capture_id.clone());
        attempt.terminal_scope_id = Some(capture.scope_id.clone());
        self.settled.insert(trial_index, attempt.clone());
        Some(attempt)
    }

    /// Retain what the owner actually reported, keeping an unusable reply and a
    /// raised cleanup error uncertain rather than treating either as cleaned.
    fn observe(
        &mut self,
        owner_ref_hex: &str,
        diagnostic: &str,
        observed: Result<realization::OwnedAttempt>,
    ) -> realization::OwnedAttempt {
        let uncertain = |cleanup, detail: &str| realization::OwnedAttempt {
            owner_ref_hex: Some(owner_ref_hex.to_owned()),
            ownership: realization::Ownership::Confirmed,
            status: None,
            cleanup,
            diagnostic_hex: Some(capture_hex(detail)),
        };
        let mut attempt = match observed {
            Ok(attempt) => attempt,
            Err(error) => {
                self.cleanup_errors.push(error.descriptor());
                return uncertain(realization::CleanupState::Failed, &error.to_string());
            }
        };
        let confirmed = attempt.cleanup == realization::CleanupState::Confirmed;
        if attempt.owner_ref_hex.as_deref() != Some(owner_ref_hex)
            || attempt.ownership != realization::Ownership::Confirmed
            || (confirmed && !is_terminal_status(attempt.status))
            || attempt
                .diagnostic_hex
                .as_deref()
                .is_some_and(|diagnostic| !is_capture_hex(diagnostic))
        {
            let error = DagMlError::RuntimeValidation(format!(
                "owner returned an unusable cleanup observation for attempt `{owner_ref_hex}`"
            ));
            self.cleanup_errors.push(error.descriptor());
            return uncertain(realization::CleanupState::Unknown, &error.to_string());
        }
        if confirmed
            && attempt.status == Some(realization::TrialStatus::Failed)
            && attempt.diagnostic_hex.is_none()
        {
            attempt.diagnostic_hex = Some(capture_hex(diagnostic));
        }
        attempt
    }
}

/// One capture lineage writing one realization evidence stream. It carries the
/// owned-attempt ledger across a browser worker window. Once the stream ends,
/// by completion or abort, the session accepts no further work.
pub struct HostHpoCaptureSession<'w> {
    capture: HostHpoCaptureDeclaration,
    durable: bool,
    /// The publication this lineage restored. Every restated fact cites it,
    /// even after this capture publishes its own checkpoints.
    restored_checkpoint_ref: Option<String>,
    recorder: RefCell<realization::Recorder<Box<dyn std::io::Write + 'w>>>,
    /// The closed recorder poisons itself on refusal, so only its first error
    /// is meaningful; later records are skipped rather than repeated.
    evidence_failed: std::cell::Cell<bool>,
    evidence_errors: RefCell<Vec<crate::error::DagMlErrorDescriptor>>,
    /// Stable closed-gate code of the first refusal.
    refusal_code: RefCell<Option<String>>,
    ledger: RefCell<HostHpoCaptureLedger>,
}

struct HostHpoCaptureBridge<'a, 'w> {
    session: &'a HostHpoCaptureSession<'w>,
    source: &'a mut dyn HostHpoCaptureProposalSource,
}

impl HostHpoCaptureBridge<'_, '_> {
    fn pending_owner(&self, trial_index: u32) -> Result<String> {
        self.session
            .ledger
            .borrow()
            .pending
            .get(&trial_index)
            .map(|pending| pending.attempt.owner_ref_hex.clone())
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "host HPO capture trial {trial_index} is not a pending owned attempt"
                ))
            })
    }

    /// Record the terminal scope, then read the owner state the next
    /// publication pairs with. Recording first means a refusal blocks the seal.
    fn after_transition(
        &mut self,
        attempt: &HostHpoAttemptEvidence,
        status: realization::TrialStatus,
    ) -> Result<()> {
        self.session.emit_all(&attempt_terminal_events(
            &self.session.capture,
            attempt,
            status,
            realization::OutcomeMode::Transition,
        ))?;
        self.session
            .ledger
            .borrow_mut()
            .open_proposals
            .remove(&attempt.trial_index);
        self.session.refresh_owner_state(&mut *self.source);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn bridge_failure(
        &self,
        trial_index: u32,
        phase_index: Option<u32>,
        validated: Result<()>,
        failure_stage: realization::FailureStage,
        causal_diagnostic_hex: String,
        consumption: realization::Consumption,
        owned_attempt: Option<realization::OwnedAttempt>,
    ) -> DagMlError {
        let session = self.session;
        if let Some(attempt) = owned_attempt {
            let live = attempt.ownership == realization::Ownership::Confirmed
                && matches!(
                    attempt.status,
                    None | Some(realization::TrialStatus::Running)
                );
            let mut ledger = session.ledger.borrow_mut();
            match attempt.owner_ref_hex.clone() {
                Some(owner_ref_hex)
                    if live
                        && is_nonempty_capture_hex(&owner_ref_hex)
                        && ledger.owner_refs.insert(owner_ref_hex.clone()) =>
                {
                    let attempt = proposal_attempt(
                        &session.capture,
                        &BTreeMap::new(),
                        trial_index,
                        phase_index,
                        owner_ref_hex,
                        String::new(),
                        Vec::new(),
                        &[],
                        Vec::new(),
                    );
                    ledger.pending.insert(
                        trial_index,
                        HostHpoPendingAttempt {
                            params: BTreeMap::new(),
                            attempt,
                        },
                    );
                }
                _ => ledger.observations.push(attempt),
            }
        }
        match validated {
            Ok(()) => {
                let cause = decode_capture_hex(&causal_diagnostic_hex).unwrap_or_default();
                let error = DagMlError::RuntimeValidation(format!(
                    "host HPO proposal failed: {}",
                    String::from_utf8_lossy(&cause)
                ));
                session.stage_failure(
                    trial_index,
                    failure_stage,
                    &error,
                    consumption,
                    Some(causal_diagnostic_hex),
                );
                error
            }
            Err(error) => {
                session.stage_failure(
                    trial_index,
                    realization::FailureStage::ProposalConversion,
                    &error,
                    realization::Consumption::Unknown,
                    None,
                );
                error
            }
        }
    }

    fn replay_retained(
        &self,
        trial_index: u32,
    ) -> Option<Result<BTreeMap<String, serde_json::Value>>> {
        let session = self.session;
        let mut ledger = session.ledger.borrow_mut();
        let pending = ledger.retained.remove(&trial_index)?;
        let checkpoint_ref = session.restored_checkpoint_ref.clone()?;
        let events = attempt_opening_events(
            &session.capture,
            &pending.attempt,
            Some(&checkpoint_ref),
            &[],
        );
        let params = pending.params.clone();
        ledger.origins.insert(trial_index, checkpoint_ref);
        ledger.pending.insert(trial_index, pending);
        if let Err(error) = session.emit_all(&events) {
            return Some(Err(error));
        }
        ledger.open_proposals.insert(trial_index);
        Some(Ok(params))
    }
}

impl HostHpoProposalSource for HostHpoCaptureBridge<'_, '_> {
    fn ask(&mut self, trial_index: u32) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
        self.ask_in_phase(trial_index, None)
    }

    fn ask_in_phase(
        &mut self,
        trial_index: u32,
        phase_index: Option<u32>,
    ) -> Result<Option<BTreeMap<String, serde_json::Value>>> {
        if self.session.ledger.borrow().terminal {
            return Err(DagMlError::RuntimeValidation(
                "host HPO capture session is terminal and accepts no further ask".into(),
            ));
        }
        if let Some(replayed) = self.replay_retained(trial_index) {
            return replayed.map(Some);
        }
        let proposal = match self.source.ask_evidence(trial_index, phase_index) {
            Ok(proposal) => proposal,
            Err(error) => {
                // No returned reference: the requested index proves nothing.
                self.session
                    .ledger
                    .borrow_mut()
                    .record_unowned(None, &error.to_string());
                self.session.stage_failure(
                    trial_index,
                    realization::FailureStage::Ask,
                    &error,
                    realization::Consumption::Unknown,
                    None,
                );
                return Err(error);
            }
        };
        let validated = proposal.validate();
        match proposal.outcome {
            HostHpoProposalOutcome::Exhausted {} => {
                validated?;
                // Exhausting the owner may move it, and the final publication
                // must pair with the state it actually ended in.
                self.session.refresh_owner_state(&mut *self.source);
                Ok(None)
            }
            HostHpoProposalOutcome::Failed {
                failure_stage,
                causal_diagnostic_hex,
                consumption,
                owned_attempt,
            } => Err(self.bridge_failure(
                trial_index,
                phase_index,
                validated,
                failure_stage,
                causal_diagnostic_hex,
                consumption,
                owned_attempt,
            )),
            HostHpoProposalOutcome::Proposed {
                owner_ref_hex,
                owner_evidence_hex,
                params,
                located_choices,
                seed_resolutions,
                seed_uses,
            } => {
                let session = self.session;
                let mut ledger = session.ledger.borrow_mut();
                let usable = is_nonempty_capture_hex(&owner_ref_hex);
                if !usable || !ledger.owner_refs.insert(owner_ref_hex.clone()) {
                    let error = DagMlError::RuntimeValidation(format!(
                        "host HPO proposal {trial_index} has an unusable or duplicate owner reference"
                    ));
                    ledger.record_unowned(usable.then_some(owner_ref_hex), &error.to_string());
                    drop(ledger);
                    session.stage_failure(
                        trial_index,
                        realization::FailureStage::ProposalConversion,
                        &error,
                        realization::Consumption::Unknown,
                        None,
                    );
                    return Err(error);
                }
                let mut known = ledger.restored_seeds.clone();
                known.extend(ledger.resolved.clone());
                let attempt = proposal_attempt(
                    &session.capture,
                    &known,
                    trial_index,
                    phase_index,
                    owner_ref_hex,
                    owner_evidence_hex,
                    located_choices,
                    &seed_resolutions,
                    seed_uses,
                );
                // Ownership is registered before any further validation.
                ledger.pending.insert(
                    trial_index,
                    HostHpoPendingAttempt {
                        params: params.clone(),
                        attempt: attempt.clone(),
                    },
                );
                // The recorder would refuse this live and lose the stream.
                let refused = ledger.seed_restatement_refusal(&seed_resolutions);
                drop(ledger);
                let checked = validated.and_then(|()| match refused {
                    Some(detail) => Err(DagMlError::RuntimeValidation(format!(
                        "attempt_evidence: {detail}"
                    ))),
                    None => dry_check_attempt(&session.capture, &attempt).map_err(|error| {
                        DagMlError::RuntimeValidation(format!("attempt_evidence: {error}"))
                    }),
                });
                if let Err(error) = checked {
                    session.stage_failure(
                        trial_index,
                        realization::FailureStage::ProposalConversion,
                        &error,
                        realization::Consumption::Unknown,
                        None,
                    );
                    return Err(error);
                }
                // First reference in this lineage, whether the owner stated the
                // seed or the restored publication supplied it.
                let fresh = {
                    let ledger = session.ledger.borrow();
                    attempt
                        .seed_resolutions
                        .iter()
                        .filter(|seed| !ledger.resolved.contains_key(&seed.seed_id))
                        .map(|seed| seed.seed_id.clone())
                        .collect::<Vec<_>>()
                };
                session.emit_all(&attempt_opening_events(
                    &session.capture,
                    &attempt,
                    None,
                    &fresh,
                ))?;
                let mut ledger = session.ledger.borrow_mut();
                ledger.open_proposals.insert(trial_index);
                for seed in &attempt.seed_resolutions {
                    if fresh.contains(&seed.seed_id) {
                        ledger.resolved.insert(seed.seed_id.clone(), seed.clone());
                    }
                }
                Ok(Some(params))
            }
        }
    }

    fn candidate_planned(&mut self, trial_index: u32, plan: &ExecutionPlan) -> Result<()> {
        let session = self.session;
        let mut ledger = session.ledger.borrow_mut();
        let origin = ledger.origins.get(&trial_index).cloned();
        let pending = ledger.pending.get_mut(&trial_index).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "host HPO capture trial {trial_index} is not a pending owned attempt"
            ))
        })?;
        let candidate = candidate_evidence(plan, &pending.params)?;
        if let Some(sealed) = &pending.attempt.candidate {
            if sealed != &candidate {
                return Err(DagMlError::RuntimeValidation(format!(
                    "host HPO capture trial {trial_index} replanned a different candidate"
                )));
            }
            // A sealed candidate was already restated with its restored trial.
            return Ok(());
        }
        pending.attempt.candidate = Some(candidate.clone());
        let attempt = pending.attempt.clone();
        drop(ledger);
        let proposal = proposal_scope(trial_index);
        session.emit_all(&[
            candidate_event(&attempt, &candidate, origin.as_deref()),
            realization::Event::TrialBind {
                scope_id: proposal.clone(),
                trial_ref: realization::Ref {
                    scope_id: proposal.clone(),
                    id: trial_id(trial_index),
                },
                candidate_ref: realization::Ref {
                    scope_id: proposal,
                    id: visit_id(trial_index),
                },
            },
        ])
    }

    fn tell(&mut self, trial_index: u32, score: f64) -> Result<()> {
        let owner_ref_hex = self.pending_owner(trial_index)?;
        self.source.tell(&owner_ref_hex, score)?;
        let closed = self.session.ledger.borrow_mut().close_transitioned(
            &self.session.capture,
            trial_index,
            realization::TrialStatus::Completed,
        );
        match closed {
            Some(attempt) => self.after_transition(&attempt, realization::TrialStatus::Completed),
            None => Ok(()),
        }
    }

    fn report_intermediate(&mut self, trial_index: u32, step: u32, score: f64) -> Result<bool> {
        let owner_ref_hex = self.pending_owner(trial_index)?;
        self.source.report_intermediate(&owner_ref_hex, step, score)
    }

    fn pruned(&mut self, trial_index: u32) -> Result<()> {
        let owner_ref_hex = self.pending_owner(trial_index)?;
        self.source.pruned(&owner_ref_hex)?;
        let closed = self.session.ledger.borrow_mut().close_transitioned(
            &self.session.capture,
            trial_index,
            realization::TrialStatus::Pruned,
        );
        match closed {
            Some(attempt) => self.after_transition(&attempt, realization::TrialStatus::Pruned),
            None => Ok(()),
        }
    }

    fn fail(&mut self, trial_index: u32, error: &str) -> Result<()> {
        let (stage, pending) = {
            let mut ledger = self.session.ledger.borrow_mut();
            // Native edges stage first. A returned worker failure may not have
            // a stage at all, and then none is claimed.
            let stage = ledger.staged.get(&trial_index).copied();
            if ledger.primary.is_none() {
                ledger.primary = Some(HostHpoCapturePrimary::new(
                    Some(trial_index),
                    stage,
                    &DagMlError::RuntimeValidation(error.to_owned()),
                    Some(capture_hex(error)),
                ));
            }
            let pending = ledger.pending.remove(&trial_index).ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "host HPO capture trial {trial_index} is not a pending owned attempt"
                ))
            })?;
            (stage, pending)
        };
        let mut attempt = pending.attempt;
        let observed = self.source.fail(&attempt.owner_ref_hex, stage, error);
        let observation = {
            let mut ledger = self.session.ledger.borrow_mut();
            let observation = ledger.observe(&attempt.owner_ref_hex, error, observed);
            ledger.observations.push(observation.clone());
            observation
        };
        if observation.status != Some(realization::TrialStatus::Failed)
            || observation.cleanup != realization::CleanupState::Confirmed
        {
            self.session.record_operation(
                realization::FailureStage::Cleanup,
                Some(trial_index),
                &capture_hex(error),
                Some(attempt.owner_ref_hex.clone()),
                realization::Consumption::Unknown,
            );
            return Err(DagMlError::RuntimeValidation(format!(
                "host HPO capture could not confirm Failed terminalization of trial {trial_index}"
            )));
        }
        attempt.failure_stage = stage;
        attempt.causal_diagnostic_hex = Some(capture_hex(error));
        attempt.terminal_capture_id = Some(self.session.capture.capture_id.clone());
        attempt.terminal_scope_id = Some(self.session.capture.scope_id.clone());
        attempt.owner_observation = observation;
        self.session
            .ledger
            .borrow_mut()
            .settled
            .insert(trial_index, attempt.clone());
        self.after_transition(&attempt, realization::TrialStatus::Failed)
    }

    fn stage_failure(
        &mut self,
        trial_index: u32,
        stage: realization::FailureStage,
        error: DagMlError,
    ) -> DagMlError {
        // A captured search stops at its first failed trial.
        let error = error.outside_cross_validation();
        self.session
            .stage_failure(trial_index, stage, &error, stage_consumption(stage), None);
        error
    }
}

struct HostHpoCapturePublisher<'a, 'w> {
    session: &'a HostHpoCaptureSession<'w>,
    progress: &'a mut dyn HostHpoCaptureProgress,
}

impl HostHpoCapturePublisher<'_, '_> {
    fn document(&self, checkpoint: &HostHpoCheckpoint) -> Result<HostHpoCaptureCheckpoint> {
        let ledger = self.session.ledger.borrow();
        let attempts = checkpoint
            .trials
            .iter()
            .map(|trial| {
                let trial_index = trial.trial_index();
                ledger
                    .settled
                    .get(&trial_index)
                    .or_else(|| ledger.pending.get(&trial_index).map(|p| &p.attempt))
                    .cloned()
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation(format!(
                            "host HPO capture trial {trial_index} has no attempt evidence"
                        ))
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let terminal = checkpoint.trials.len() as u32;
        let pending_attempts = ledger
            .pending
            .iter()
            .chain(ledger.retained.iter())
            .filter(|(trial_index, _)| **trial_index >= terminal)
            .map(|(trial_index, pending)| (*trial_index, pending.clone()))
            .collect::<BTreeMap<_, _>>()
            .into_values()
            .collect();
        let mut document = HostHpoCaptureCheckpoint {
            schema_version: CAPTURE_CHECKPOINT_SCHEMA_VERSION,
            checkpoint: checkpoint.clone(),
            source_digest: self.session.capture.source_digest.clone(),
            attempts,
            pending_attempts,
            fingerprint: String::new(),
        };
        document.seal()?;
        Ok(document)
    }

    fn publication(&self, checkpoint: &HostHpoCheckpoint) -> Result<HostHpoCapturePublication> {
        let document = self.document(checkpoint)?;
        let state = self.session.ledger.borrow().owner_state.clone();
        let owner_checkpoint_fingerprint = state
            .as_ref()
            .and_then(|state| state.owner_checkpoint_fingerprint.clone());
        let structural_binding = state.and_then(|state| state.structural_binding);
        let pair_fingerprint = owner_checkpoint_fingerprint
            .as_deref()
            .map(|owner| {
                host_hpo_capture_pair_fingerprint(&document, owner, structural_binding.as_ref())
            })
            .transpose()?;
        Ok(HostHpoCapturePublication {
            checkpoint: document,
            owner_checkpoint_fingerprint,
            structural_binding,
            pair_fingerprint,
        })
    }
}

impl HostHpoProgress for HostHpoCapturePublisher<'_, '_> {
    fn prepare_terminal(
        &mut self,
        checkpoint: &HostHpoCheckpoint,
        status: HostHpoSearchStatus,
    ) -> Result<()> {
        let document = self.document(checkpoint)?;
        self.progress.prepare_terminal(&document, status)
    }

    fn checkpoint(
        &mut self,
        checkpoint: &HostHpoCheckpoint,
        status: HostHpoSearchStatus,
    ) -> Result<bool> {
        let publication = self.publication(checkpoint)?;
        let proceed = self.progress.checkpoint(&publication, status)?;
        self.session.ledger.borrow_mut().published = Some(publication);
        Ok(proceed)
    }
}

impl<'w> HostHpoCaptureSession<'w> {
    /// Observe the owner once and validate the complete predecessor before any
    /// ask, then start the evidence stream. `options = None` is non-durable.
    pub fn open(
        plan: &ExecutionPlan,
        request: &HostHpoCaptureSearchRequest,
        options: Option<&HostHpoCaptureResumeOptions>,
        source: &mut dyn HostHpoCaptureProposalSource,
        sink: Box<dyn std::io::Write + 'w>,
    ) -> Result<Self> {
        let observed = source
            .proposal_state()
            .map_err(|error| host_hpo_predecessor_refused("owner_state_unavailable", error))?;
        validate_host_hpo_capture_resume(plan, request, options, Some(&observed))?;
        let capture = request.capture.clone();
        let refused = |error: realization::CaptureError| evidence_refusal(&error);
        let mut recorder =
            realization::Recorder::new(sink, &capture.capture_id, realization::Limits::default())
                .map_err(refused)?;
        let mut events = capture_opening_events(&capture);
        let mut ledger = HostHpoCaptureLedger::default();
        let mut restored_checkpoint_ref = None;
        if let Some(publication) = options.and_then(|options| options.publication.as_ref()) {
            let checkpoint = &publication.checkpoint;
            events.extend(restored_terminal_events(&capture, checkpoint)?);
            let pending_attempts = checkpoint.pending_attempts.iter().map(|p| &p.attempt);
            for attempt in checkpoint.attempts.iter().chain(pending_attempts) {
                ledger.owner_refs.insert(attempt.owner_ref_hex.clone());
                for seed in &attempt.seed_resolutions {
                    ledger
                        .restored_seeds
                        .entry(seed.seed_id.clone())
                        .or_insert_with(|| seed.clone());
                }
            }
            for attempt in &checkpoint.attempts {
                ledger.settled.insert(attempt.trial_index, attempt.clone());
            }
            for pending in &checkpoint.pending_attempts {
                ledger
                    .retained
                    .insert(pending.attempt.trial_index, pending.clone());
            }
            ledger.published = Some(publication.clone());
            restored_checkpoint_ref = Some(checkpoint.fingerprint.clone());
        }
        for event in &events {
            recorder.record(event).map_err(refused)?;
        }
        ledger.owner_state = Some(observed);
        Ok(Self {
            capture,
            durable: options.is_some(),
            restored_checkpoint_ref,
            recorder: RefCell::new(recorder),
            evidence_failed: std::cell::Cell::new(false),
            evidence_errors: RefCell::new(Vec::new()),
            refusal_code: RefCell::new(None),
            ledger: RefCell::new(ledger),
        })
    }

    fn evidence_refused(&self, error: &realization::CaptureError) -> DagMlError {
        self.evidence_failed.set(true);
        self.refusal_code
            .borrow_mut()
            .get_or_insert_with(|| error.code().to_owned());
        let error = evidence_refusal(error);
        self.evidence_errors.borrow_mut().push(error.descriptor());
        error
    }

    fn emit(&self, event: &realization::Event) -> Result<()> {
        if self.evidence_failed.get() {
            return Err(DagMlError::RuntimeValidation(
                "realization evidence stopped at an earlier refusal".into(),
            ));
        }
        self.recorder
            .borrow_mut()
            .record(event)
            .map_err(|error| self.evidence_refused(&error))
    }

    fn emit_all(&self, events: &[realization::Event]) -> Result<()> {
        events.iter().try_for_each(|event| self.emit(event))
    }

    /// A failed read leaves no pair, so the prefix is honestly not resumable.
    fn refresh_owner_state(&self, source: &mut dyn HostHpoCaptureProposalSource) {
        if !self.durable {
            return;
        }
        let observed = source
            .proposal_state()
            .and_then(|state| validate_owner_state(&state).map(|()| state));
        let mut ledger = self.ledger.borrow_mut();
        match observed {
            Ok(state) => ledger.owner_state = Some(state),
            Err(error) => {
                ledger.owner_state = None;
                ledger.secondary_errors.push(error.descriptor());
            }
        }
    }

    /// `OperationFailed` flushes, so the cause survives a later cleanup crash.
    /// A recording failure is kept as evidence and never interrupts the caller.
    fn record_operation(
        &self,
        stage: realization::FailureStage,
        trial_index: Option<u32>,
        diagnostic_hex: &str,
        owner_ref_hex: Option<String>,
        consumption: realization::Consumption,
    ) {
        let mut ledger = self.ledger.borrow_mut();
        let scope_id = trial_index
            .filter(|index| ledger.open_proposals.contains(index))
            .map_or_else(|| self.capture.search_scope_id.clone(), proposal_scope);
        let subject = trial_index.map_or_else(|| "search".to_owned(), |index| index.to_string());
        let ownership = if owner_ref_hex.is_some() {
            realization::Ownership::Confirmed
        } else {
            realization::Ownership::Unknown
        };
        let recorded = self.emit(&realization::Event::OperationFailed {
            scope_id,
            operation_id: format!("op:{}:{subject}", failure_stage_name(stage)),
            stage,
            diagnostic_hex: diagnostic_hex.to_owned(),
            owner_ref_hex,
            ownership,
            consumption,
        });
        ledger.operation_recorded |= recorded.is_ok();
    }

    fn stage_failure(
        &self,
        trial_index: u32,
        stage: realization::FailureStage,
        error: &DagMlError,
        consumption: realization::Consumption,
        causal_diagnostic_hex: Option<String>,
    ) {
        let (diagnostic_hex, owner_ref_hex) = {
            let mut ledger = self.ledger.borrow_mut();
            let refused = self.evidence_errors.borrow().contains(&error.descriptor());
            let current = HostHpoCapturePrimary::new(
                Some(trial_index),
                (!refused).then_some(stage),
                error,
                causal_diagnostic_hex,
            );
            let diagnostic_hex = current.causal_diagnostic_hex.clone();
            if !refused {
                ledger.staged.insert(trial_index, stage);
            }
            match &ledger.primary {
                Some(primary) if primary.descriptor != current.descriptor => {
                    ledger.secondary_errors.push(current.descriptor);
                }
                Some(_) => {}
                None => ledger.primary = Some(current),
            }
            let owner_ref_hex = ledger
                .pending
                .get(&trial_index)
                .map(|pending| pending.attempt.owner_ref_hex.clone());
            (diagnostic_hex, owner_ref_hex)
        };
        self.record_operation(
            stage,
            Some(trial_index),
            &diagnostic_hex,
            owner_ref_hex,
            consumption,
        );
    }

    fn trusted_prefix_ref(ledger: &HostHpoCaptureLedger) -> Option<realization::PrefixRef> {
        let published = ledger.published.as_ref()?;
        let checkpoint = &published.checkpoint;
        checkpoint
            .attempts
            .last()
            .map(|attempt| realization::PrefixRef {
                owner_ref_hex: attempt.owner_ref_hex.clone(),
                checkpoint_fingerprint: checkpoint.fingerprint.clone(),
                pair_fingerprint: published.pair_fingerprint.clone(),
            })
    }

    fn flush_status(&self) -> crate::error::HostHpoCaptureFlush {
        match self.recorder.borrow().refusal_flush_status() {
            realization::RefusalFlushStatus::NotAttempted => {
                crate::error::HostHpoCaptureFlush::NotAttempted
            }
            realization::RefusalFlushStatus::Flushed => crate::error::HostHpoCaptureFlush::Flushed,
            realization::RefusalFlushStatus::Failed(error) => {
                self.evidence_errors
                    .borrow_mut()
                    .push(evidence_refusal(error).descriptor());
                crate::error::HostHpoCaptureFlush::Failed
            }
        }
    }

    fn failure_report(
        &self,
        disposition: crate::error::HostHpoCaptureDisposition,
        primary: HostHpoCapturePrimary,
    ) -> DagMlError {
        let flush = self.flush_status();
        let mut ledger = self.ledger.borrow_mut();
        let failed_attempt = realization::FailedAttempt {
            failed_capture_id: Some(self.capture.capture_id.clone()),
            failed_scope_id: Some(self.capture.scope_id.clone()),
            failure_stage: primary.stage,
            causal_diagnostic_hex: primary.causal_diagnostic_hex,
            owned_attempts: std::mem::take(&mut ledger.observations),
            trusted_prefix_ref: Self::trusted_prefix_ref(&ledger),
        };
        DagMlError::HostHpoCaptureAbort(Box::new(crate::error::HostHpoCaptureAbortReport {
            disposition,
            primary_error: primary.descriptor,
            failed_attempt,
            secondary_errors: std::mem::take(&mut ledger.secondary_errors),
            cleanup_errors: std::mem::take(&mut ledger.cleanup_errors),
            evidence_errors: self.evidence_errors.take(),
            evidence: crate::error::HostHpoCaptureEvidence {
                refusal_code: self.refusal_code.take(),
                flush,
            },
            uncaptured_pending: ledger.retained.keys().copied().collect(),
        }))
    }

    /// Terminalize one pending attempt during an abort. Only a transition this
    /// cleanup confirmed closes its trial; anything else stays open and named.
    fn clean_attempt(
        &self,
        source: &mut dyn HostHpoCaptureProposalSource,
        primary: &HostHpoCapturePrimary,
        trial_index: u32,
        mut attempt: HostHpoAttemptEvidence,
    ) {
        let sibling = primary.stage == Some(realization::FailureStage::CandidatePlanning)
            && primary.trial_index != Some(trial_index);
        let diagnostic = if sibling {
            HOST_HPO_PLANNING_SIBLING_DIAGNOSTIC
        } else {
            primary.descriptor.message.as_str()
        };
        let observed = source.fail(&attempt.owner_ref_hex, primary.stage, diagnostic);
        let (observation, visited) = {
            let mut ledger = self.ledger.borrow_mut();
            let observation = ledger.observe(&attempt.owner_ref_hex, diagnostic, observed);
            ledger.observations.push(observation.clone());
            (observation, ledger.open_proposals.contains(&trial_index))
        };
        if !visited {
            return;
        }
        if observation.status == Some(realization::TrialStatus::Failed)
            && observation.cleanup == realization::CleanupState::Confirmed
        {
            attempt.failure_stage = primary.stage;
            attempt.causal_diagnostic_hex = Some(capture_hex(diagnostic));
            attempt.owner_observation = observation;
            let events = attempt_terminal_events(
                &self.capture,
                &attempt,
                realization::TrialStatus::Failed,
                realization::OutcomeMode::Transition,
            );
            if self.emit_all(&events).is_ok() {
                self.ledger.borrow_mut().open_proposals.remove(&trial_index);
            }
        } else {
            self.record_operation(
                realization::FailureStage::Cleanup,
                Some(trial_index),
                &capture_hex(diagnostic),
                Some(attempt.owner_ref_hex),
                realization::Consumption::Unknown,
            );
        }
    }

    /// End a stream that must not complete. `finish` is called once, as the
    /// refusal flush; an open Search or a recorded failure makes it refuse.
    fn refuse_stream(&self, primary: &HostHpoCapturePrimary) {
        let closable = {
            let ledger = self.ledger.borrow();
            ledger.operation_recorded
                && ledger.open_proposals.is_empty()
                && ledger.retained.is_empty()
        };
        if closable {
            // A refusal here is already retained by `emit`.
            let _closed = self.emit_all(&[
                realization::Event::SearchClose {
                    scope_id: self.capture.search_scope_id.clone(),
                    reason: realization::StopReason::Failed,
                    unvisited: None,
                    basis: realization::StopBasisKind::OperationError,
                    evidence: known_observation(Some(capture_hex(&primary.descriptor.message))),
                },
                realization::Event::ScopeClose {
                    scope_id: self.capture.scope_id.clone(),
                },
            ]);
        }
        self.restate_retained();
        self.finish_refused();
    }

    /// Show trials the owner still holds RUNNING without touching them. Their
    /// open trials keep the stream from closing, which is the honest result.
    fn restate_retained(&self) {
        let Some(checkpoint_ref) = self.restored_checkpoint_ref.as_deref() else {
            return;
        };
        let restated: Vec<realization::Event> = self
            .ledger
            .borrow()
            .retained
            .values()
            .flat_map(|pending| {
                attempt_opening_events(&self.capture, &pending.attempt, Some(checkpoint_ref), &[])
            })
            .collect();
        // A refusal here is already retained by `emit`.
        let _restated = self.emit_all(&restated);
    }

    fn finish_refused(&self) {
        if self.evidence_failed.get() {
            return;
        }
        match self.recorder.borrow_mut().finish() {
            Err(error) => {
                self.refusal_code
                    .borrow_mut()
                    .get_or_insert_with(|| error.code().to_owned());
            }
            Ok(_) => self.evidence_errors.borrow_mut().push(
                DagMlError::RuntimeValidation(
                    "an aborted capture reached completion; discard this stream".into(),
                )
                .descriptor(),
            ),
        }
    }

    /// Handle a propagated error: owner cleanup always runs, a recorder or sink
    /// failure cannot stop it, and nothing here seals or completes.
    fn abort(
        &self,
        error: DagMlError,
        source: &mut dyn HostHpoCaptureProposalSource,
    ) -> DagMlError {
        let (primary, pending) = {
            let mut ledger = self.ledger.borrow_mut();
            ledger.terminal = true;
            let returned = error.descriptor();
            let primary = match ledger.primary.clone() {
                Some(primary) => {
                    if returned != primary.descriptor
                        && !self.evidence_errors.borrow().contains(&returned)
                    {
                        ledger.secondary_errors.push(returned);
                    }
                    primary
                }
                None => HostHpoCapturePrimary::new(None, None, &error, None),
            };
            (primary, std::mem::take(&mut ledger.pending))
        };
        let cleaned = !pending.is_empty();
        for (trial_index, pending) in pending {
            self.clean_attempt(source, &primary, trial_index, pending.attempt);
        }
        // Cleanup moves the owner beyond the publication, so a prefix only stands
        // if nothing was cleaned and every observation is inside it.
        let published_failure = !cleaned && {
            let ledger = self.ledger.borrow();
            ledger.published.as_ref().is_some_and(|last| {
                let attempts = &last.checkpoint.attempts;
                let failure_published = primary.trial_index.is_some_and(|index| {
                    attempts.iter().any(|attempt| {
                        attempt.trial_index == index
                            && attempt.owner_observation.status
                                == Some(realization::TrialStatus::Failed)
                    })
                });
                failure_published
                    && ledger.observations.iter().all(|observed| {
                        attempts.iter().any(|attempt| {
                            observed.owner_ref_hex.as_deref()
                                == Some(attempt.owner_ref_hex.as_str())
                                && attempt.owner_observation.status == observed.status
                        })
                    })
            })
        };
        self.refuse_stream(&primary);
        let disposition = if published_failure {
            crate::error::HostHpoCaptureDisposition::PublishedFailedPrefix
        } else {
            crate::error::HostHpoCaptureDisposition::Aborted
        };
        self.failure_report(disposition, primary)
    }

    /// A trial the owner still holds RUNNING cannot be closed in a completed
    /// stream. Restate unserved attempts so the prefix shows them, then refuse,
    /// and report what actually reached the sink.
    fn refuse_uncaptured(&self) -> crate::error::HostHpoCaptureEvidence {
        self.restate_retained();
        self.finish_refused();
        let flush = self.flush_status();
        crate::error::HostHpoCaptureEvidence {
            refusal_code: self.refusal_code.take(),
            flush,
        }
    }

    /// Close and finish the stream of a returned status. A `Running` browser
    /// window keeps it open. Trials the owner still holds that no stream closed
    /// mean there is no completion.
    fn close_stream(&self, status: HostHpoSearchStatus) -> Result<HostHpoCaptureClosure> {
        let (reason, basis, evidence) = match status {
            HostHpoSearchStatus::Running => return Ok(HostHpoCaptureClosure::default()),
            HostHpoSearchStatus::Completed => (
                realization::StopReason::CountLimit,
                realization::StopBasisKind::OwnerStatus,
                None,
            ),
            HostHpoSearchStatus::Exhausted => (
                realization::StopReason::OwnerExhausted,
                realization::StopBasisKind::OwnerStatus,
                None,
            ),
            HostHpoSearchStatus::Cancelled => (
                realization::StopReason::Cancelled,
                realization::StopBasisKind::OwnerDecision,
                None,
            ),
            HostHpoSearchStatus::Failed => (
                realization::StopReason::Failed,
                realization::StopBasisKind::OwnerStatus,
                self.ledger
                    .borrow()
                    .primary
                    .as_ref()
                    .map(|primary| primary.causal_diagnostic_hex.clone()),
            ),
        };
        let uncaptured = {
            let mut ledger = self.ledger.borrow_mut();
            ledger.terminal = true;
            ledger
                .pending
                .keys()
                .chain(ledger.retained.keys())
                .copied()
                .collect::<BTreeSet<u32>>()
        };
        if !uncaptured.is_empty() {
            return Ok(HostHpoCaptureClosure {
                completion: None,
                uncaptured_pending: uncaptured.into_iter().collect(),
                refusal: Some(self.refuse_uncaptured()),
            });
        }
        self.emit_all(&[
            realization::Event::SearchClose {
                scope_id: self.capture.search_scope_id.clone(),
                reason,
                unvisited: None,
                basis,
                evidence: known_observation(evidence),
            },
            realization::Event::ScopeClose {
                scope_id: self.capture.scope_id.clone(),
            },
        ])?;
        let finished = self
            .recorder
            .borrow_mut()
            .finish()
            .map_err(|error| self.evidence_refused(&error))?;
        Ok(HostHpoCaptureClosure {
            completion: Some(HostHpoCaptureCompletion {
                completion: finished.completion().clone(),
                expected_commitment: finished.expected_commitment().clone(),
            }),
            ..HostHpoCaptureClosure::default()
        })
    }

    /// A returned outcome settles its failures, so they cannot be reported as
    /// the cause of a later abort in the same session.
    fn outcome(
        &self,
        outcome: HostHpoSearchOutcome,
        closure: HostHpoCaptureClosure,
    ) -> HostHpoCaptureOutcome {
        let mut ledger = self.ledger.borrow_mut();
        ledger.primary = None;
        ledger.observations.clear();
        let failed_attempts = ledger
            .published
            .as_ref()
            .and_then(|published| host_hpo_capture_prefix_provenance(published).ok())
            .unwrap_or_default();
        HostHpoCaptureOutcome {
            outcome,
            publication: ledger.published.clone(),
            attempts: ledger.settled.values().cloned().collect(),
            failed_attempts,
            completion: closure.completion,
            uncaptured_pending: closure.uncaptured_pending,
            refusal: closure.refusal,
            secondary_errors: std::mem::take(&mut ledger.secondary_errors),
            evidence_errors: self.evidence_errors.take(),
        }
    }

    fn conclude(
        &self,
        result: Result<HostHpoSearchOutcome>,
        source: &mut dyn HostHpoCaptureProposalSource,
    ) -> Result<HostHpoCaptureOutcome> {
        let outcome = result.map_err(|error| self.abort(error, source))?;
        match self.close_stream(outcome.status) {
            Ok(closure) => Ok(self.outcome(outcome, closure)),
            Err(error) => {
                let primary = HostHpoCapturePrimary::new(None, None, &error, None);
                Err(self.failure_report(
                    crate::error::HostHpoCaptureDisposition::EvidenceIncomplete,
                    primary,
                ))
            }
        }
    }

    fn run<F>(
        &self,
        options: Option<&HostHpoCaptureResumeOptions>,
        source: &mut dyn HostHpoCaptureProposalSource,
        progress: Option<&mut dyn HostHpoCaptureProgress>,
        search: F,
    ) -> Result<HostHpoCaptureOutcome>
    where
        F: FnOnce(
            &mut dyn HostHpoProposalSource,
            Option<(&HostHpoResumeOptions, &mut dyn HostHpoProgress)>,
        ) -> Result<HostHpoSearchOutcome>,
    {
        let ordinary = options.map(HostHpoCaptureResumeOptions::ordinary);
        let mut bridge = HostHpoCaptureBridge {
            session: self,
            source: &mut *source,
        };
        let mut publisher = progress.map(|progress| HostHpoCapturePublisher {
            session: self,
            progress,
        });
        let durable = ordinary
            .as_ref()
            .zip(publisher.as_mut())
            .map(|(options, publisher)| (options, publisher as &mut dyn HostHpoProgress));
        let result = search(&mut bridge as &mut dyn HostHpoProposalSource, durable);
        self.conclude(result, source)
    }

    /// `window = None` opens one; a window to complete must own exactly the
    /// pending attempts, and may be empty when the search has nothing to ask.
    fn admit_window(
        &self,
        request: &HostHpoCaptureSearchRequest,
        options: &HostHpoCaptureResumeOptions,
        window: Option<&HostHpoWorkerWindow>,
    ) -> Result<()> {
        let ledger = self.ledger.borrow();
        let published = ledger
            .published
            .as_ref()
            .map(|publication| publication.checkpoint.fingerprint.as_str());
        let supplied = options
            .publication
            .as_ref()
            .map(|publication| publication.checkpoint.fingerprint.as_str());
        let window_bound = match window {
            Some(window) => ledger
                .pending
                .keys()
                .copied()
                .eq(window.tasks.iter().map(|task| task.trial_index)),
            None => ledger.pending.is_empty(),
        };
        if !self.durable
            || ledger.terminal
            || !window_bound
            || request.capture.capture_id != self.capture.capture_id
            || supplied != published
        {
            return Err(DagMlError::RuntimeValidation(
                "host HPO capture window requires this open durable session, one window at a time and its published checkpoint"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Capture-gated [`prepare_host_hpo_worker_window`]. Asked trials stay
    /// pending in this session until their window completes, and a second
    /// window cannot open meanwhile.
    pub fn prepare_worker_window(
        &self,
        plan: &ExecutionPlan,
        request: &HostHpoCaptureSearchRequest,
        options: &HostHpoCaptureResumeOptions,
        source: &mut dyn HostHpoCaptureProposalSource,
        max_workers: usize,
    ) -> Result<HostHpoWorkerWindow> {
        self.admit_window(request, options, None)?;
        let ordinary = options.ordinary();
        let mut bridge = HostHpoCaptureBridge {
            session: self,
            source: &mut *source,
        };
        let result = prepare_host_hpo_worker_window(
            plan,
            &request.request,
            &ordinary,
            &mut bridge,
            max_workers,
        );
        result.map_err(|error| self.abort(error, source))
    }

    /// Capture-gated [`complete_host_hpo_worker_window`]. The v1 worker result
    /// stays stageless, so `failure_stages` carries the actual stage of each
    /// failure a worker could name. A failed trial left out of it claims no
    /// stage: it completes honestly but cannot resume, because qualified resume
    /// needs the actual stage. A returned `Failed` status is an observed outcome
    /// that completes the stream; only a propagated error aborts.
    #[allow(clippy::too_many_arguments)]
    pub fn complete_worker_window(
        &self,
        plan: &ExecutionPlan,
        request: &HostHpoCaptureSearchRequest,
        options: &HostHpoCaptureResumeOptions,
        window: HostHpoWorkerWindow,
        results: Vec<HostHpoWorkerResult>,
        failure_stages: BTreeMap<u32, realization::FailureStage>,
        source: &mut dyn HostHpoCaptureProposalSource,
        progress: &mut dyn HostHpoCaptureProgress,
    ) -> Result<HostHpoCaptureOutcome> {
        self.admit_window(request, options, Some(&window))?;
        for (trial_index, stage) in &failure_stages {
            let reported_failed = results.iter().any(|result| {
                matches!(
                    result,
                    HostHpoWorkerResult::Failed { trial_index: failed, .. } if failed == trial_index
                )
            });
            let worker_stage = matches!(
                stage,
                realization::FailureStage::RunContextCreation
                    | realization::FailureStage::ProviderCreation
                    | realization::FailureStage::ControllerCreation
                    | realization::FailureStage::Evaluation
            );
            if !reported_failed || !worker_stage {
                return Err(DagMlError::RuntimeValidation(format!(
                    "worker failure stage for trial {trial_index} is not a worker stage of a reported failure"
                )));
            }
        }
        self.ledger.borrow_mut().staged.extend(failure_stages);
        let ordinary = options.ordinary();
        let mut bridge = HostHpoCaptureBridge {
            session: self,
            source: &mut *source,
        };
        let mut publisher = HostHpoCapturePublisher {
            session: self,
            progress,
        };
        let result = complete_host_hpo_worker_window(
            plan,
            &request.request,
            &ordinary,
            window,
            results,
            &mut bridge,
            &mut publisher,
        );
        self.conclude(result, source)
    }
}
