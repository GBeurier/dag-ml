fn capture_opening_events(capture: &HostHpoCaptureDeclaration) -> Vec<realization::Event> {
    let mut events = vec![
        realization::Event::Declaration {
            scope_id: capture.scope_id.clone(),
            scope_kind: realization::ScopeKind::Declaration,
            parent_scope_id: None,
            declaration_text: capture.declaration_text.clone(),
            source_digest: capture.source_digest.clone(),
            node_ids: capture.node_ids.clone(),
        },
        realization::Event::CaptureProvenance {
            scope_id: capture.scope_id.clone(),
            failed_attempts: capture.failed_attempts.clone(),
        },
        realization::Event::ScopeOpen {
            scope_id: capture.search_scope_id.clone(),
            scope_kind: realization::ScopeKind::Search,
            parent_scope_id: capture.scope_id.clone(),
            declaration_ref: declaration_ref(capture),
        },
    ];
    events.extend(
        capture
            .seed_declarations
            .iter()
            .map(|seed| realization::Event::SeedDeclared {
                scope_id: capture.search_scope_id.clone(),
                seed_id: seed.seed_id.clone(),
                requested: seed.requested.clone(),
                provenance: attempt_provenance(None, None, ""),
            }),
    );
    events
}

fn declaration_ref(capture: &HostHpoCaptureDeclaration) -> realization::DeclarationRef {
    realization::DeclarationRef {
        scope_id: capture.scope_id.clone(),
        source_digest: capture.source_digest.clone(),
    }
}

/// `checkpoint_ref = None` is a new observation in this capture lineage.
fn attempt_provenance(
    attempt: Option<&HostHpoAttemptEvidence>,
    checkpoint_ref: Option<&str>,
    original_id: &str,
) -> realization::Provenance {
    match (attempt, checkpoint_ref) {
        (Some(attempt), Some(checkpoint_ref)) => realization::Provenance {
            observation: realization::Origin::Restored,
            original_capture_id: Some(attempt.capture_id.clone()),
            original_scope_id: Some(proposal_scope(attempt.trial_index)),
            original_id: Some(original_id.to_owned()),
            checkpoint_ref: Some(checkpoint_ref.to_owned()),
        },
        _ => realization::Provenance {
            observation: realization::Origin::New,
            original_capture_id: None,
            original_scope_id: None,
            original_id: None,
            checkpoint_ref: None,
        },
    }
}

fn candidate_event(
    attempt: &HostHpoAttemptEvidence,
    candidate: &HostHpoCandidateEvidence,
    checkpoint_ref: Option<&str>,
) -> realization::Event {
    let visit = visit_id(attempt.trial_index);
    realization::Event::Candidate {
        scope_id: proposal_scope(attempt.trial_index),
        provenance: attempt_provenance(Some(attempt), checkpoint_ref, &visit),
        visit_id: visit,
        owner_variant_id: candidate.owner_variant_id.clone(),
        owner_fingerprint: candidate.owner_fingerprint.clone(),
        active_node_ids: candidate.active_node_ids.clone(),
        parameters_hex: candidate.parameters_hex.clone(),
    }
}

/// The one builder of an attempt's pre-evaluation facts. The live path and the
/// restored dry replay both feed this to the closed recorder, so seed, first-use
/// and candidate rules have a single judge. Live seeds resolve in the Search
/// scope; restored seeds are restated inside their Proposal scope, because a
/// new draw on a restored resolution is refused.
fn attempt_opening_events(
    capture: &HostHpoCaptureDeclaration,
    attempt: &HostHpoAttemptEvidence,
    checkpoint_ref: Option<&str>,
    fresh_seed_ids: &[String],
) -> Vec<realization::Event> {
    let index = attempt.trial_index;
    let proposal = proposal_scope(index);
    let restored = checkpoint_ref.is_some();
    let seed_scope = if restored {
        proposal.clone()
    } else {
        capture.search_scope_id.clone()
    };
    let seed_ref = |seed_id: &str| realization::Ref {
        scope_id: seed_scope.clone(),
        id: seed_id.to_owned(),
    };
    let provenance = |id: &str| attempt_provenance(Some(attempt), checkpoint_ref, id);
    // Live seed facts were recorded in the Search scope, not the Proposal.
    let seed_provenance = |id: &str| {
        let mut provenance = provenance(id);
        if restored {
            provenance.original_scope_id = Some(attempt.search_scope_id.clone());
        }
        provenance
    };
    let mut events = vec![realization::Event::ScopeOpen {
        scope_id: proposal.clone(),
        scope_kind: realization::ScopeKind::Proposal,
        parent_scope_id: capture.search_scope_id.clone(),
        declaration_ref: declaration_ref(capture),
    }];
    if restored {
        events.extend(attempt.seed_declarations.iter().map(|seed| {
            realization::Event::SeedDeclared {
                scope_id: proposal.clone(),
                seed_id: seed.seed_id.clone(),
                requested: seed.requested.clone(),
                provenance: seed_provenance(&seed.seed_id),
            }
        }));
    }
    for seed in &attempt.seed_resolutions {
        if restored || fresh_seed_ids.contains(&seed.seed_id) {
            events.push(realization::Event::EffectiveSeedResolved {
                scope_id: seed_scope.clone(),
                seed_id: seed.seed_id.clone(),
                declared_ref: seed_ref(&seed.seed_id),
                effective: seed.effective.clone(),
                resolution: seed.resolution,
                parent: seed.parent.as_ref().map(|parent| realization::ParentSeed {
                    seed_ref: seed_ref(&parent.seed_id),
                    value_slot: parent.value_slot,
                }),
                policy: seed.policy.clone(),
                first_actual_use: realization::Ref {
                    scope_id: proposal.clone(),
                    id: seed.first_actual_use_id.clone(),
                },
                provenance: seed_provenance(&seed.seed_id),
            });
        }
    }
    for seed_use in &attempt.seed_uses {
        events.push(realization::Event::SeedUse {
            scope_id: proposal.clone(),
            use_id: seed_use.use_id.clone(),
            seed_ref: seed_ref(&seed_use.seed_id),
            operation: seed_use.operation.clone(),
            provenance: provenance(&seed_use.use_id),
        });
    }
    for choice in &attempt.located_choices {
        events.push(realization::Event::Choice {
            scope_id: proposal.clone(),
            choice_id: choice.choice_id.clone(),
            node_id: choice.node_id.clone(),
            source_path_hex: choice.source_path_hex.clone(),
            value_hex: choice.value_hex.clone(),
            semantics: choice.semantics,
            seed_ref: choice.seed_id.as_deref().map(seed_ref),
            provenance: provenance(&choice.choice_id),
        });
    }
    let visit = visit_id(index);
    let trial = trial_id(index);
    let visit_ref = realization::Ref {
        scope_id: proposal.clone(),
        id: visit.clone(),
    };
    events.push(realization::Event::Visit {
        scope_id: proposal.clone(),
        visit_id: visit.clone(),
        choice_ids: attempt
            .located_choices
            .iter()
            .map(|choice| choice.choice_id.clone())
            .collect(),
        provenance: provenance(&visit),
    });
    let restored_candidate = attempt.candidate.as_ref().filter(|_| restored);
    if let Some(candidate) = restored_candidate {
        events.push(candidate_event(attempt, candidate, checkpoint_ref));
    }
    let origin = if restored {
        realization::Origin::Restored
    } else {
        realization::Origin::New
    };
    events.push(realization::Event::TrialVisit {
        scope_id: proposal.clone(),
        trial_id: trial.clone(),
        visit_ref: visit_ref.clone(),
        owner_trial_ref_hex: attempt.owner_ref_hex.clone(),
        origin,
        candidate_ref: restored_candidate.map(|_| visit_ref),
        owner_status: attempt.owner_observation.status,
        owner_evidence_hex: attempt.owner_evidence_hex.clone(),
        provenance: provenance(&trial),
    });
    if restored {
        events.push(realization::Event::TrialResume {
            scope_id: proposal.clone(),
            trial_ref: realization::Ref {
                scope_id: proposal,
                id: trial.clone(),
            },
            observed_status: attempt.owner_observation.status,
            owner_evidence_hex: attempt.owner_evidence_hex.clone(),
            provenance: provenance(&trial),
        });
    }
    events
}

fn known_observation(value_hex: Option<String>) -> realization::Observation {
    realization::Observation {
        availability: if value_hex.is_some() {
            realization::Availability::Known
        } else {
            realization::Availability::Unknown
        },
        value_hex,
    }
}

/// Close one attempt that reached a terminal status.
fn attempt_terminal_events(
    capture: &HostHpoCaptureDeclaration,
    attempt: &HostHpoAttemptEvidence,
    status: realization::TrialStatus,
    mode: realization::OutcomeMode,
) -> Vec<realization::Event> {
    let index = attempt.trial_index;
    let proposal = proposal_scope(index);
    let terminal = terminal_scope(index);
    vec![
        realization::Event::ScopeOpen {
            scope_id: terminal.clone(),
            scope_kind: realization::ScopeKind::Terminal,
            parent_scope_id: proposal.clone(),
            declaration_ref: declaration_ref(capture),
        },
        realization::Event::TrialOutcome {
            scope_id: terminal.clone(),
            trial_ref: realization::Ref {
                scope_id: proposal.clone(),
                id: trial_id(index),
            },
            outcome: realization::Outcome {
                status,
                mode,
                stage: known_observation(
                    attempt
                        .failure_stage
                        .map(|stage| capture_hex(failure_stage_name(stage))),
                ),
                reason: known_observation(attempt.causal_diagnostic_hex.clone()),
                failure: None,
            },
            owner_evidence_hex: attempt.owner_evidence_hex.clone(),
        },
        realization::Event::ScopeClose { scope_id: terminal },
        realization::Event::ScopeClose { scope_id: proposal },
    ]
}

/// The complete restored stream of one publication, shared by the dry replay
/// and the real recorder.
fn restored_terminal_events(
    capture: &HostHpoCaptureDeclaration,
    checkpoint: &HostHpoCaptureCheckpoint,
) -> Result<Vec<realization::Event>> {
    let mut events = Vec::new();
    for attempt in &checkpoint.attempts {
        let status = attempt.owner_observation.status.ok_or_else(|| {
            host_hpo_predecessor_refused("attempt_terminal", "restored status is missing")
        })?;
        events.extend(attempt_opening_events(
            capture,
            attempt,
            Some(&checkpoint.fingerprint),
            &[],
        ));
        events.extend(attempt_terminal_events(
            capture,
            attempt,
            status,
            realization::OutcomeMode::RestoredObservation,
        ));
    }
    Ok(events)
}

fn dry_replay_restored(
    capture: &HostHpoCaptureDeclaration,
    checkpoint: &HostHpoCaptureCheckpoint,
) -> Result<()> {
    let refused =
        |error: realization::CaptureError| host_hpo_predecessor_refused("restored_evidence", error);
    let mut recorder = realization::Recorder::new(
        std::io::sink(),
        &capture.capture_id,
        realization::Limits::default(),
    )
    .map_err(refused)?;
    let mut events = capture_opening_events(capture);
    events.extend(restored_terminal_events(capture, checkpoint)?);
    for pending in &checkpoint.pending_attempts {
        events.extend(attempt_opening_events(
            capture,
            &pending.attempt,
            Some(&checkpoint.fingerprint),
            &[],
        ));
    }
    for event in &events {
        recorder.record(event).map_err(refused)?;
    }
    Ok(())
}

fn seed_fact<'a>(
    known: &'a BTreeMap<String, HostHpoSeedResolution>,
    fresh: &'a [HostHpoSeedResolution],
    seed_id: &str,
) -> Option<(&'a HostHpoSeedResolution, bool)> {
    fresh
        .iter()
        .find(|seed| seed.seed_id == seed_id)
        .map(|seed| (seed, true))
        .or_else(|| known.get(seed_id).map(|seed| (seed, false)))
}

/// Seeds an attempt references, parents first. A seed resolved by an earlier
/// proposal takes the first event here that reaches it; a fresh seed keeps the
/// first use the host declared, so a phantom one still refuses.
fn seed_closure(
    known: &BTreeMap<String, HostHpoSeedResolution>,
    fresh: &[HostHpoSeedResolution],
    seed_uses: &[HostHpoSeedUse],
    choices: &[HostHpoLocatedChoice],
) -> Vec<HostHpoSeedResolution> {
    let references = seed_uses
        .iter()
        .map(|seed_use| (seed_use.seed_id.as_str(), seed_use.use_id.as_str()))
        .chain(choices.iter().filter_map(|choice| {
            choice
                .seed_id
                .as_deref()
                .map(|seed_id| (seed_id, choice.choice_id.as_str()))
        }));
    let mut closure: Vec<HostHpoSeedResolution> = Vec::new();
    for (seed_id, event_id) in references {
        let mut chain: Vec<HostHpoSeedResolution> = Vec::new();
        let mut current = seed_fact(known, fresh, seed_id);
        while let Some((seed, is_fresh)) = current {
            if closure
                .iter()
                .chain(chain.iter())
                .any(|seen| seen.seed_id == seed.seed_id)
            {
                break;
            }
            let mut restated = seed.clone();
            if !is_fresh {
                restated.first_actual_use_id = event_id.to_owned();
            }
            chain.push(restated);
            current = seed
                .parent
                .as_ref()
                .filter(|parent| parent.value_slot == realization::ValueSlot::Effective)
                .and_then(|parent| seed_fact(known, fresh, &parent.seed_id));
        }
        chain.reverse();
        closure.extend(chain);
    }
    for seed in fresh {
        if !closure.iter().any(|seen| seen.seed_id == seed.seed_id) {
            closure.push(seed.clone());
        }
    }
    closure
}

/// Judge one proposal's seed, first-use and node facts through the closed
/// recorder before they can poison the real stream. Its restated shape closes
/// the Proposal scope, which is where an unused resolution refuses.
fn dry_check_attempt(
    capture: &HostHpoCaptureDeclaration,
    attempt: &HostHpoAttemptEvidence,
) -> std::result::Result<(), realization::CaptureError> {
    let mut recorder = realization::Recorder::new(
        std::io::sink(),
        &capture.capture_id,
        realization::Limits::default(),
    )?;
    for event in capture_opening_events(capture) {
        recorder.record(&event)?;
    }
    for event in attempt_opening_events(capture, attempt, Some("00"), &[]) {
        if !matches!(
            event,
            realization::Event::Visit { .. }
                | realization::Event::Candidate { .. }
                | realization::Event::TrialVisit { .. }
                | realization::Event::TrialResume { .. }
        ) {
            recorder.record(&event)?;
        }
    }
    recorder.record(&realization::Event::ScopeClose {
        scope_id: proposal_scope(attempt.trial_index),
    })
}
