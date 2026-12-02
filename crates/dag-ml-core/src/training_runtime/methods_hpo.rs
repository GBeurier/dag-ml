/// Training-owned state for a native Methods HPO invocation.
///
/// This object is deliberately constructed by [`execute_training`] and never
/// stored in [`RuntimeControllerRegistry`].  A Methods `Context`/`Optimizer`
/// is thread-affine, while the registry is long-lived and `Send + Sync`.  The
/// context therefore gives the eventual native session the exact invocation
/// evidence it is allowed to use without making any of it controller-global.
///
/// Native HPO is a typed campaign operation in `CampaignSpec.metadata`, bound
/// to a target model and a registered controller. It is intentionally outside
/// the predictor graph: candidate model tasks remain ordinary scheduler work.
struct HpoExecutionContext<'a> {
    request: &'a TrainingRequest,
    projection: &'a TrainingContractProjection,
    controllers: &'a RuntimeControllerRegistry,
    data_provider: &'a dyn RuntimeDataProvider,
    relations: &'a crate::relation::SampleRelationSet,
    training_influence: &'a TrainingInfluenceManifest,
    selection: &'a SelectionPolicy,
}

#[cfg(feature = "methods-optimizer")]
impl HpoExecutionContext<'_> {
    /// Assemble the explicit, attested scheduler contract for one native HPO
    /// campaign.  This is deliberately the only route from training into an
    /// execution-local tuner session: no native study is created or restored
    /// by training itself.
    fn runtime_context(
        &self,
        descriptor: &PortableMethodsHpoDescriptor,
        selection_metric: RegressionMetricKind,
        producer: &NodeId,
        producer_port: &str,
    ) -> Result<(RuntimeHpoExecutionContext, Option<MethodsHpoResumeState>)> {
        if self.projection.plan.variants.len() != 1 {
            return Err(DagMlError::RuntimeValidation(
                "native Methods HPO v1 requires a single unexpanded base variant".to_string(),
            ));
        }
        let controller_id = crate::ControllerId::new(descriptor.study.controller_id.clone())
            .map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "native Methods HPO has an invalid controller id: {error}"
                ))
            })?;
        let provenance = RuntimeHpoProvenance {
            graph_fingerprint: self.projection.plan.graph_fingerprint.clone(),
            campaign_fingerprint: crate::hpo::campaign_provenance_fingerprint(
                &self.projection.plan.campaign,
            )?,
            controller_fingerprint: self.projection.plan.controller_fingerprint.clone(),
            data_identities_fingerprint: tcv1_fingerprint(
                &self.request.data_identities,
                "native Methods HPO data identities",
            )?,
            fold_set_fingerprint: self
                .projection
                .plan
                .fold_set
                .as_ref()
                .map(stable_json_fingerprint)
                .transpose()?,
            training_influence_fingerprint: self.training_influence.manifest_fingerprint.clone(),
            relation_fingerprint: self.relations.fingerprint()?,
        };
        let resume_state = descriptor
            .resume_package_json
            .as_deref()
            .map(methods_hpo_resume_state_from_package_json)
            .transpose()?;
        if let Some(state) = &resume_state {
            validate_methods_hpo_resume_state(
                state,
                &self.projection.plan,
                descriptor.operation_id.as_str(),
                &controller_id,
                descriptor,
                self.selection.id.as_str(),
                selection_metric,
                producer,
                producer_port,
                &provenance,
            )?;
        }
        Ok((
            RuntimeHpoExecutionContext {
                proposal_namespace: None,
                operation_id: descriptor.operation_id.clone(),
                portable_profile: descriptor.native_profile.clone(),
                controller_id,
                target_node_id: descriptor.target_node_id.clone(),
                base_variant: self.projection.plan.variants[0].clone(),
                // This is the global optimizer budget, including trials held
                // only in the opaque restored checkpoint (failed/pruned
                // trials have no selectable proposal evidence). The scheduler
                // owns the typed history-count query and derives remaining
                // work; training must never subtract completed candidates.
                trial_budget_total: descriptor.trials,
                study: descriptor.study.clone(),
                parameter_paths: descriptor.parameter_paths.clone(),
                resume_checkpoint: resume_state.as_ref().map(|state| state.checkpoint.clone()),
                resume_variants: resume_state
                    .as_ref()
                    .map(|state| {
                        state
                            .completed_proposals
                            .iter()
                            .map(|proposal| {
                                (proposal.trial_id, proposal.variant.variant_id.clone())
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
                resume_terminal_trials: resume_state
                    .as_ref()
                    .map(|state| {
                        state
                            .terminal_trials
                            .iter()
                            .map(|evidence| crate::runtime::RuntimeHpoTerminalSnapshot {
                                trial: evidence.trial.clone(),
                                variant_id: evidence.variant_id.clone(),
                            })
                            .collect()
                    })
                    .unwrap_or_default(),
                selection: RuntimeHpoSelectionTarget {
                    producer_node: producer.clone(),
                    producer_port: producer_port.to_string(),
                    metric: selection_metric,
                    direction: match self.selection.metric.objective {
                        crate::selection::MetricObjective::Minimize => {
                            crate::hpo::HpoDirection::Minimize
                        }
                        crate::selection::MetricObjective::Maximize => {
                            crate::hpo::HpoDirection::Maximize
                        }
                    },
                },
                provenance,
            },
            resume_state,
        ))
    }

    /// Select once from the scheduler's completed candidate evidence.  Native
    /// optimizer state has already been terminalized by the session; this
    /// method only makes the normal DAG-ML selection decision and retains the
    /// report-grade OOF evidence it was based on.
    fn selection_from_campaign(
        &self,
        context: &RuntimeHpoExecutionContext,
        descriptor: &PortableMethodsHpoDescriptor,
        previous_resume_state: Option<MethodsHpoResumeState>,
        campaign: crate::runtime::RuntimeHpoCampaignResult,
    ) -> Result<(
        ExecutionPlan,
        VariantSelectionOutcome,
        MethodsHpoResumeState,
    )> {
        if campaign.operation_id != context.operation_id
            || campaign.controller_id != context.controller_id
            || campaign.target_node_id != context.target_node_id
        {
            return Err(DagMlError::RuntimeValidation(
                "native Methods HPO campaign operation identity mismatch".to_string(),
            ));
        }
        if campaign.checkpoint.provenance != context.provenance {
            return Err(DagMlError::RuntimeValidation(
                "native Methods HPO campaign checkpoint provenance does not match attested training evidence"
                    .to_string(),
            ));
        }
        let resume_selection = MethodsHpoResumeSelection {
            selection_id: self.selection.id.clone(),
            target_node_id: context.target_node_id.clone(),
            producer_port: context.selection.producer_port.clone(),
            metric: context.selection.metric.name().to_string(),
        };
        // Native checkpoint/history evidence is cumulative, whereas the
        // scheduler intentionally returns proposal/report/candidate evidence
        // only for this invocation. Join both halves before enforcing exact
        // completed-trial coverage; the constructor retains the strict final
        // validation and rejects incompatible or non-prefix prior state.
        let resume_state = MethodsHpoResumeState::from_runtime_checkpoint_with_previous(
            campaign.checkpoint.clone(),
            resume_selection,
            campaign.candidates.clone(),
            campaign.incumbent.clone(),
            campaign.terminal_trials.clone(),
            previous_resume_state,
        )?;
        let mut variants = resume_state
            .completed_proposals
            .iter()
            .map(|proposal| proposal.variant.clone())
            .collect::<Vec<_>>();
        variants.sort_by(|left, right| left.variant_id.cmp(&right.variant_id));
        if variants.is_empty() {
            return Err(DagMlError::RuntimeValidation(
                "native Methods HPO campaign completed no selectable candidates".to_string(),
            ));
        }
        let mut candidate_scores = resume_state
            .completed_reports
            .iter()
            .map(|completed| {
                completed
                    .report
                    .clone()
                    .into_candidate_score(completed.variant_id.as_str())
            })
            .collect::<Result<Vec<_>>>()?;
        candidate_scores.sort_by(|left, right| left.candidate_id.cmp(&right.candidate_id));
        if candidate_scores.len() != variants.len()
            || candidate_scores
                .iter()
                .map(|candidate| candidate.candidate_id.as_str())
                .collect::<BTreeSet<_>>()
                != variants
                    .iter()
                    .map(|variant| variant.variant_id.as_str())
                    .collect::<BTreeSet<_>>()
        {
            return Err(DagMlError::RuntimeValidation(
                "native Methods HPO completed reports do not exactly cover scheduler candidate variants"
                    .to_string(),
            ));
        }
        let decision = select_candidate(self.selection, &candidate_scores)?;
        let selected_variant_id =
            VariantId::new(decision.selected_candidate_id.clone()).map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "native Methods HPO selected invalid candidate variant: {error}"
                ))
            })?;
        let incumbent = &resume_state.incumbent;
        if incumbent.metric != self.selection.metric.name
            || incumbent.direction
                != match self.selection.metric.objective {
                    crate::selection::MetricObjective::Minimize => {
                        crate::hpo::HpoDirection::Minimize
                    }
                    crate::selection::MetricObjective::Maximize => {
                        crate::hpo::HpoDirection::Maximize
                    }
                }
            || (descriptor.schema_version != 2 && incumbent.variant_id != selected_variant_id)
        {
            return Err(DagMlError::RuntimeValidation(
                "native Methods HPO incumbent does not exactly match DAG-ML selection metric, direction, and variant"
                    .to_string(),
            ));
        }
        let incumbent_report = resume_state
            .completed_reports
            .iter()
            .find(|report| report.trial_id == incumbent.trial_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "native Methods HPO incumbent has no completed scheduler report".to_string(),
                )
            })?;
        if incumbent_report.variant_id != incumbent.variant_id
            || incumbent_report.score.to_bits() != incumbent.score.to_bits()
            || (descriptor.schema_version != 2
                && candidate_scores
                    .iter()
                    .filter(|candidate| {
                        candidate
                            .metrics
                            .get(&self.selection.metric.name)
                            .is_some_and(|score| score.to_bits() == incumbent.score.to_bits())
                    })
                    .count()
                    != 1)
        {
            return Err(DagMlError::RuntimeValidation(
                "native Methods HPO incumbent score is tied, drifted, or not uniquely attested by scheduler evidence"
                    .to_string(),
            ));
        }
        // HPOv2 has finite categorical spaces, so repeated winning trials are
        // expected. Preserve the native best trial/checkpoint unchanged and
        // attest the DAG's deterministic tie winner independently.
        if descriptor.schema_version == 2 {
            let selected_report = resume_state
                .completed_reports
                .iter()
                .find(|report| report.variant_id == selected_variant_id)
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(
                        "native Methods HPO selected variant has no completed report".into(),
                    )
                })?;
            if selected_report.score.to_bits() != incumbent.score.to_bits() {
                return Err(DagMlError::RuntimeValidation(
                    "native Methods HPO DAG winner differs from the native best score".into(),
                ));
            }
        }
        let validation_reports = resume_state
            .completed_reports
            .iter()
            .map(|completed| completed.report.clone())
            .collect::<Vec<_>>();
        let validation_predictions = campaign
            .candidates
            .iter()
            .map(|candidate| candidate.validation_predictions.clone())
            .collect::<Vec<_>>();
        let mut plan = self.projection.plan.clone();
        plan.variants = variants;
        plan.validate()?;
        Ok((
            plan,
            VariantSelectionOutcome {
                selection: VariantSelection {
                    selected_variant_id,
                    validation_reports,
                    variant_validation_predictions: validation_predictions,
                },
                decision,
            },
            resume_state,
        ))
    }
}

#[cfg(feature = "methods-optimizer")]
#[allow(clippy::too_many_arguments)]
fn validate_methods_hpo_resume_state(
    state: &MethodsHpoResumeState,
    plan: &ExecutionPlan,
    operation_id: &str,
    controller_id: &crate::ControllerId,
    descriptor: &PortableMethodsHpoDescriptor,
    selection_id: &str,
    selection_metric: RegressionMetricKind,
    producer: &NodeId,
    producer_port: &str,
    provenance: &RuntimeHpoProvenance,
) -> Result<()> {
    state.validate_against_plan(plan)?;
    let expected_fold = provenance.fold_set_fingerprint.as_deref().ok_or_else(|| {
        DagMlError::RuntimeValidation(
            "native Methods HPO resume requires an attested execution-plan fold set".to_string(),
        )
    })?;
    if state.operation_id != operation_id
        || state.controller_id != *controller_id
        || state.target_node_id != descriptor.target_node_id
        || state.checkpoint.binding.controller_id != descriptor.study.controller_id
        || state.checkpoint.binding.study_id != descriptor.study.study_id
        || state.provenance.graph_fingerprint != provenance.graph_fingerprint
        || state.provenance.campaign_fingerprint != provenance.campaign_fingerprint
        || state.provenance.controller_fingerprint != provenance.controller_fingerprint
        || state.provenance.data_identities_fingerprint != provenance.data_identities_fingerprint
        || state.provenance.fold_set_fingerprint != expected_fold
        || state.provenance.training_influence_fingerprint
            != provenance.training_influence_fingerprint
        || state.provenance.relation_fingerprint != provenance.relation_fingerprint
        || state.provenance.selection.selection_id != selection_id
        || state.provenance.selection.target_node_id != *producer
        || state.provenance.selection.producer_port != producer_port
        || state.provenance.selection.metric != selection_metric.name()
    {
        return Err(DagMlError::RuntimeValidation(
            "native Methods HPO resume state does not match this attested plan, data, fold, influence, or selection identity"
                .to_string(),
        ));
    }
    Ok(())
}

#[cfg(feature = "methods-optimizer")]
impl HpoExecutionContext<'_> {
    fn execute_fold_studies(
        &self,
        descriptor: &PortableMethodsHpoDescriptor,
        metric: RegressionMetricKind,
        producer: &NodeId,
        port: &str,
        run_id: &RunId,
    ) -> Result<(
        ExecutionPlan,
        VariantSelectionOutcome,
        crate::methods_fold_hpo::MethodsFoldHpoState,
    )> {
        use crate::methods_fold_hpo::*;
        let mut base_plan = self.projection.plan.clone();
        if let Some(operation) = base_plan.campaign.metadata.get_mut("methods_hpo_operation") {
            if let Some(raw) = operation.as_object_mut() {
                raw.remove("resume_package_json");
            }
            // preserve_order makes Map::remove swap entries. Keep the old
            // sorted dynamic-JSON contract before sealing a portable plan.
            operation.sort_all_objects();
        }
        base_plan.campaign_fingerprint = stable_json_fingerprint(&base_plan.campaign)?;
        let mut base_projection = self.projection.clone();
        base_projection.plan = base_plan.clone();
        let base_execution = HpoExecutionContext {
            projection: &base_projection,
            ..*self
        };
        let mut clean_descriptor = descriptor.clone();
        clean_descriptor.resume_package_json = None;
        let (root_context, _) =
            base_execution.runtime_context(&clean_descriptor, metric, producer, port)?;
        let provenance = crate::bundle::MethodsHpoResumeProvenance {
            graph_fingerprint: root_context.provenance.graph_fingerprint.clone(),
            campaign_fingerprint: root_context.provenance.campaign_fingerprint.clone(),
            controller_fingerprint: root_context.provenance.controller_fingerprint.clone(),
            data_identities_fingerprint: root_context
                .provenance
                .data_identities_fingerprint
                .clone(),
            fold_set_fingerprint: root_context
                .provenance
                .fold_set_fingerprint
                .clone()
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation("fold HPO missing root fold fingerprint".into())
                })?,
            training_influence_fingerprint: root_context
                .provenance
                .training_influence_fingerprint
                .clone(),
            relation_fingerprint: root_context.provenance.relation_fingerprint.clone(),
            selection: MethodsHpoResumeSelection {
                selection_id: self.selection.id.clone(),
                target_node_id: producer.clone(),
                producer_port: port.into(),
                metric: metric.name().into(),
            },
        };
        let previous = descriptor
            .resume_package_json
            .as_deref()
            .map(crate::replay::methods_hpo_fold_state_from_package_json)
            .transpose()?;
        if let Some(previous) = &previous {
            let normalized = |plan: &ExecutionPlan| -> Result<String> {
                let mut plan = plan.clone();
                if let Some(operation) = plan.campaign.metadata.get_mut("methods_hpo_operation") {
                    if let Some(raw) = operation.as_object_mut() {
                        raw.remove("trials");
                        raw.remove("resume_package_json");
                    }
                    operation.sort_all_objects();
                }
                plan.campaign_fingerprint = stable_json_fingerprint(&plan.campaign)?;
                stable_json_fingerprint(&plan)
            };
            if previous.provenance != provenance
                || previous.operation_id != descriptor.operation_id
                || normalized(&previous.base_plan)? != normalized(&base_plan)?
            {
                return Err(DagMlError::RuntimeValidation(
                    "native fold HPO resume root plan/data/folds/influence differs".into(),
                ));
            }
        }
        let mut outer_scopes = Vec::new();
        for (outer_id, nested) in &descriptor.inner_fold_sets {
            let scope_id = methods_fold_hpo_scope_id(&descriptor.operation_id, Some(outer_id));
            let prior = previous.as_ref().and_then(|p| {
                p.outer_scopes
                    .iter()
                    .find(|s| s.outer_fold_id.as_ref() == Some(outer_id))
            });
            outer_scopes.push(
                base_execution
                    .execute_fold_study(
                        &clean_descriptor,
                        &scope_id,
                        Some(outer_id),
                        &nested.inner_fold_set,
                        prior,
                        metric,
                        producer,
                        port,
                        run_id,
                    )?
                    .1,
            );
        }
        let scope_id = methods_fold_hpo_scope_id(&descriptor.operation_id, None);
        let (mut plan, refit_scope) = base_execution.execute_fold_study(
            &clean_descriptor,
            &scope_id,
            None,
            descriptor
                .refit_inner_fold_set
                .as_ref()
                .expect("validated REFIT folds"),
            previous.as_ref().map(|p| &p.refit_scope),
            metric,
            producer,
            port,
            run_id,
        )?;
        let selected_variant_id = refit_scope.winner_variant_id.clone();
        // Inner candidate variants belong to their local ledger. Only the
        // independently selected final predictor is a root candidate.
        plan.fold_set = base_plan.fold_set.clone();
        plan.campaign = base_plan.campaign.clone();
        plan.campaign_fingerprint = base_plan.campaign_fingerprint.clone();
        for (id, node) in &mut plan.node_plans {
            node.inner_cv = base_plan.node_plans[id].inner_cv.clone();
        }
        plan.variants
            .retain(|v| v.variant_id == selected_variant_id);
        let state = MethodsFoldHpoState {
            schema_version: 1,
            operation_id: descriptor.operation_id.clone(),
            target_node_id: descriptor.target_node_id.clone(),
            base_plan,
            selected_variant_id,
            provenance,
            relations: self.relations.clone(),
            outer_scopes,
            refit_scope,
        };
        state.validate()?;
        let selection = select_best_variant_outcome_by_cv_for_target(
            &plan,
            run_id,
            Some(self.request.options.seed),
            metric,
            producer,
            Some(port),
            PredictionLevel::Sample,
            |candidate, ctx| {
                ctx.resource_limits = Some(self.request.options.resources.clone());
                ctx.training_score_kinds = crate::runtime::training_score_kinds(
                    &self.request.graph,
                    &self.projection.outputs,
                );
                SequentialScheduler
                    .execute_fold_hpo_fit_cv(
                        candidate,
                        &state,
                        self.controllers,
                        self.data_provider,
                        ctx,
                    )
                    .map(|_| ())
            },
        )?
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "fold HPO outer evaluation emitted no selectable OOF score".into(),
            )
        })?;
        Ok((plan, selection, state))
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_fold_study(
        &self,
        descriptor: &PortableMethodsHpoDescriptor,
        scope_id: &str,
        outer: Option<&FoldId>,
        folds: &crate::fold::FoldSet,
        previous: Option<&crate::methods_fold_hpo::MethodsFoldHpoScopeState>,
        metric: RegressionMetricKind,
        producer: &NodeId,
        port: &str,
        run_id: &RunId,
    ) -> Result<(
        ExecutionPlan,
        crate::methods_fold_hpo::MethodsFoldHpoScopeState,
    )> {
        use crate::methods_fold_hpo::*;
        let study_plan = methods_fold_hpo_study_plan(&self.projection.plan, scope_id, folds)?;
        let relations = methods_fold_hpo_scope_relations(self.relations, folds);
        relations.validate_against_fold_set(folds, &study_plan.campaign.leakage_policy)?;
        if let Some(split) = &study_plan.campaign.split_invocation {
            relations.validate_against_fold_set(folds, &split.leakage_policy)?;
        }
        let scope_plan_fingerprint = stable_json_fingerprint(&study_plan)?;
        let local_descriptor: PortableMethodsHpoDescriptor =
            serde_json::from_value(study_plan.campaign.metadata["methods_hpo_operation"].clone())?;
        let mut projection = self.projection.clone();
        projection.plan = study_plan;
        let execution = HpoExecutionContext {
            projection: &projection,
            ..*self
        };
        let (mut context, _) =
            execution.runtime_context(&local_descriptor, metric, producer, port)?;
        context.proposal_namespace = Some(stable_json_fingerprint(&(
            scope_id,
            &self.projection.plan.variants[0].variant_id,
        ))?);
        if let Some(previous) = previous {
            validate_methods_hpo_resume_state(
                &previous.resume_state,
                &projection.plan,
                scope_id,
                &context.controller_id,
                &local_descriptor,
                self.selection.id.as_str(),
                metric,
                producer,
                port,
                &context.provenance,
            )?;
            context.resume_checkpoint = Some(previous.resume_state.checkpoint.clone());
            context.resume_variants = previous
                .resume_state
                .completed_proposals
                .iter()
                .map(|p| (p.trial_id, p.variant.variant_id.clone()))
                .collect();
            context.resume_terminal_trials = previous
                .resume_state
                .terminal_trials
                .iter()
                .map(|t| crate::runtime::RuntimeHpoTerminalSnapshot {
                    trial: t.trial.clone(),
                    variant_id: t.variant_id.clone(),
                })
                .collect();
        }
        let mut ctx = RunContext::new(run_id.clone(), Some(self.request.options.seed));
        ctx.resource_limits = Some(self.request.options.resources.clone());
        ctx.training_score_kinds =
            crate::runtime::training_score_kinds(&self.request.graph, &self.projection.outputs);
        let campaign = SequentialScheduler.execute_hpo_campaign(
            &projection.plan,
            self.controllers,
            self.data_provider,
            &ctx,
            &context,
        )?;
        let (plan, selection, resume_state) = execution.selection_from_campaign(
            &context,
            &local_descriptor,
            previous.map(|s| s.resume_state.clone()),
            campaign,
        )?;
        let winner_variant_id = selection.selection.selected_variant_id;
        let variant = plan
            .variants
            .iter()
            .find(|v| v.variant_id == winner_variant_id)
            .expect("selected proposal present");
        let winner_params = variant.choices["native_methods_hpo"].param_overrides[0]
            .params
            .clone();
        let mut params = self.projection.plan.node_plans[&descriptor.target_node_id]
            .params
            .clone();
        params.extend(winner_params.clone());
        let state = MethodsFoldHpoScopeState {
            scope_id: scope_id.into(),
            phase: if outer.is_some() {
                Phase::FitCv
            } else {
                Phase::Refit
            },
            outer_fold_id: outer.cloned(),
            inner_fold_set: folds.clone(),
            scope_plan_fingerprint,
            winner_variant_id,
            winner_params,
            params_fingerprint: stable_json_fingerprint(&params)?,
            resume_state,
        };
        Ok((plan, state))
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PortableMethodsHpoDescriptor {
    #[serde(default = "portable_methods_hpo_v1")]
    schema_version: u32,
    #[serde(default)]
    native_profile: Option<String>,
    operation_id: String,
    study: MethodsHpoStudyConfig,
    trials: u32,
    /// Optional complete portable predictor package from a previous,
    /// compatible campaign. A resume is accepted only after the package's
    /// cross-links validate through the replay-owned loader; callers cannot
    /// inject a free checkpoint, report, or proposal list here.
    #[serde(default)]
    #[cfg_attr(not(feature = "methods-optimizer"), allow(dead_code))]
    resume_package_json: Option<String>,
    target_node_id: NodeId,
    /// Native parameter name -> direct model parameter key.  Nested paths are
    /// deliberately not accepted in v1: a candidate patch must remain a
    /// replayable ordinary model parameter override.
    parameter_paths: BTreeMap<String, String>,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    inner_fold_sets: BTreeMap<FoldId, crate::fold::NestedFoldSet>,
    #[serde(default)]
    refit_inner_fold_set: Option<crate::fold::FoldSet>,
}

fn portable_methods_hpo_v1() -> u32 {
    1
}

impl HpoExecutionContext<'_> {
    /// Validate native-HPO ownership before any provider attestation or data
    /// view can be requested.  This is a hard preflight, not a soft fallback:
    /// an unsupported tuner must never be silently delegated to generic
    /// controller state.
    fn preflight(&self) -> Result<Option<PortableMethodsHpoDescriptor>> {
        let Some(raw) = self
            .projection
            .plan
            .campaign
            .metadata
            .get("methods_hpo_operation")
        else {
            return Ok(None);
        };
        let descriptor: PortableMethodsHpoDescriptor = serde_json::from_value(raw.clone())
            .map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "campaign methods_hpo_operation descriptor is invalid: {error}",
                ))
            })?;
        validate_portable_methods_hpo_descriptor(&descriptor, &self.projection.plan)?;
        validate_methods_hpo_selection_alignment(&descriptor, self.selection)?;
        if descriptor.schema_version == 3 && !self.request.options.refit {
            return Err(DagMlError::RuntimeValidation(
                "native fold HPO requires independent REFIT".into(),
            ));
        }

        // Check the feature-owned native runtime before consulting controller
        // registration or any provider capability.  A portable HPO descriptor
        // must fail closed when the local Methods overlay is absent, and that
        // refusal must not be masked by unrelated host state.
        methods_optimizer_preflight().map_err(|error| {
            DagMlError::RuntimeValidation(format!(
                "native Methods HPO availability check failed before data access: {error}"
            ))
        })?;

        let controller_id = crate::ControllerId::new(descriptor.study.controller_id.clone())
            .map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "native Methods HPO descriptor has invalid controller id: {error}"
                ))
            })?;
        if self.controllers.get(&controller_id).is_none() {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods HPO campaign controller `{controller_id}` is not registered",
            )));
        }

        let target = self
            .projection
            .plan
            .node_plans
            .get(&descriptor.target_node_id)
            .expect("portable Methods HPO descriptor target was validated");
        if descriptor.schema_version == 1
            && target.controller_id.as_str() != crate::hpo::METHODS_PLS_CONTROLLER_ID
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods HPO target `{}` must resolve to `{}`; host/plugin model controllers are refused",
                descriptor.target_node_id,
                crate::hpo::METHODS_PLS_CONTROLLER_ID,
            )));
        }
        if self.request.options.scheduler.kind != TrainingSchedulerKind::Sequential {
            return Err(DagMlError::RuntimeValidation(
                "native Methods HPO v1 requires the sequential scheduler because its approved provider numerical view is not Sync".to_string(),
            ));
        }
        self.data_provider.methods_pls_capability()?;

        // Keep all borrowed execution evidence live in this local context.
        // These accesses make the ownership relationship explicit and prevent
        // accidental construction from detached controller state.
        let _ = (
            self.request.request_id.as_str(),
            self.controllers,
            self.data_provider,
            self.relations,
            self.training_influence,
            self.selection.id.as_str(),
        );
        Ok(Some(descriptor))
    }
}

fn validate_portable_methods_hpo_descriptor(
    descriptor: &PortableMethodsHpoDescriptor,
    plan: &ExecutionPlan,
) -> Result<()> {
    if descriptor.schema_version != 3
        && (descriptor.scope.is_some()
            || !descriptor.inner_fold_sets.is_empty()
            || descriptor.refit_inner_fold_set.is_some())
    {
        return Err(DagMlError::RuntimeValidation(
            "campaign HPO cannot carry local fold fields".into(),
        ));
    }
    if descriptor.trials == 0 {
        return Err(DagMlError::RuntimeValidation(
            "native Methods HPO descriptor trials must be positive".to_string(),
        ));
    }
    if descriptor.operation_id.trim().is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "native Methods HPO operation_id must be non-empty".to_string(),
        ));
    }
    descriptor.study.search_space.validate().map_err(|error| {
        DagMlError::RuntimeValidation(format!(
            "native Methods HPO search space is invalid: {error}"
        ))
    })?;
    let target = plan
        .node_plans
        .get(&descriptor.target_node_id)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "native Methods HPO target model `{}` is absent from the execution plan",
                descriptor.target_node_id
            ))
        })?;
    if target.kind != NodeKind::Model {
        return Err(DagMlError::RuntimeValidation(format!(
            "native Methods HPO target `{}` must be a model node",
            descriptor.target_node_id
        )));
    }
    let graph_node = plan
        .graph_plan
        .graph
        .nodes
        .iter()
        .find(|node| node.id == descriptor.target_node_id)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "native Methods HPO target `{}` is absent from the graph",
                descriptor.target_node_id
            ))
        })?;
    if matches!(descriptor.schema_version, 2 | 3) {
        use crate::methods_phase_controls::*;
        if descriptor.native_profile.as_deref() != Some(METHODS_PLS_ROLE_PROFILE)
            || target.controller_id.as_str() != METHODS_NATIVE_REGRESSION_CONTROLLER
        {
            return Err(DagMlError::RuntimeValidation("native Methods HPOv2 requires the explicit closed PLS RolePipeline profile/controller".into()));
        }
        validate_native_pls_phase_plan(plan)?;
        validate_native_pls_hpo_space(&descriptor.study.search_space, &descriptor.parameter_paths)?;
        if descriptor.schema_version == 3 {
            if descriptor.trials > 256 || plan.variants.len() != 1 {
                return Err(DagMlError::RuntimeValidation(
                    "native fold HPO requires one unexpanded base and per-study budget 1..256"
                        .into(),
                ));
            }
            if descriptor.scope.as_deref() != Some("fold") {
                return Err(DagMlError::RuntimeValidation(
                    "native HPOv3 requires scope=fold".into(),
                ));
            }
            crate::methods_fold_hpo::validate_methods_fold_hpo_folds(
                plan,
                &descriptor.inner_fold_sets,
                descriptor.refit_inner_fold_set.as_ref().ok_or_else(|| {
                    DagMlError::RuntimeValidation("native fold HPO lacks REFIT inner folds".into())
                })?,
            )?;
        } else if descriptor.scope.is_some()
            || !descriptor.inner_fold_sets.is_empty()
            || descriptor.refit_inner_fold_set.is_some()
        {
            return Err(DagMlError::RuntimeValidation(
                "campaign HPO cannot carry fold-scope fields".into(),
            ));
        }
        let parsed = NativePlsRoleParams::from_params(&target.params)?;
        if parsed.phase_controls.as_ref().is_some_and(|p| {
            p.train_params
                .keys()
                .any(|key| descriptor.parameter_paths.contains_key(key))
        }) {
            return Err(DagMlError::RuntimeValidation("native PLS train/search parameter ownership collision before optimizer/data access".into()));
        }
        return Ok(());
    }
    if descriptor.schema_version != 1 || descriptor.native_profile.is_some() {
        return Err(DagMlError::RuntimeValidation(
            "unsupported portable Methods HPO descriptor version/profile".into(),
        ));
    }
    let portable_pls = graph_node
        .operator
        .as_ref()
        .and_then(serde_json::Value::as_str)
        .is_some_and(|operator| operator.eq_ignore_ascii_case("pls"));
    if !portable_pls {
        return Err(DagMlError::RuntimeValidation(format!(
            "native Methods HPO v1 supports only a portable `pls` target; `{}` is not one",
            descriptor.target_node_id
        )));
    }
    // This is an intentionally narrow portable projection.  The Methods PLS
    // controller and its execution-local tuner session can attest only the
    // direct `n_components` model parameter today; accepting an arbitrary
    // native search space here would create variants whose parameter effects
    // cannot be proven in the normal scheduler task/lineage path.
    let [crate::hpo::HpoParameter::Int {
        name,
        low,
        high,
        step,
        log,
    }] = descriptor.study.search_space.parameters.as_slice()
    else {
        return Err(DagMlError::RuntimeValidation(
            "native Methods HPO v1 supports exactly one integer `n_components` search parameter"
                .to_string(),
        ));
    };
    if name != "n_components" || *low != 1 || *high != 3 || *step != 1 || *log {
        return Err(DagMlError::RuntimeValidation(
            "native Methods HPO v1 requires active `n_components` integer bounds 1..=3, step=1, log=false"
                .to_string(),
        ));
    }
    if descriptor.parameter_paths
        != BTreeMap::from([("n_components".to_string(), "n_components".to_string())])
    {
        return Err(DagMlError::RuntimeValidation(
            "native Methods HPO v1 requires parameter_paths {`n_components`: `n_components`}"
                .to_string(),
        ));
    }
    Ok(())
}

fn validate_methods_hpo_selection_alignment(
    descriptor: &PortableMethodsHpoDescriptor,
    selection: &SelectionPolicy,
) -> Result<()> {
    let expected_metric = match selection.metric.name.as_str() {
        "rmse" => crate::hpo::HpoMetric::Rmse,
        "mse" => crate::hpo::HpoMetric::Mse,
        "mae" => crate::hpo::HpoMetric::Mae,
        "r2" => crate::hpo::HpoMetric::R2,
        "accuracy" => crate::hpo::HpoMetric::Accuracy,
        "balanced_accuracy" => crate::hpo::HpoMetric::BalancedAccuracy,
        other => {
            return Err(DagMlError::RuntimeValidation(format!(
                "native Methods HPO cannot align unsupported selection metric `{other}`"
            )))
        }
    };
    if descriptor.study.optimizer.metric != expected_metric {
        return Err(DagMlError::RuntimeValidation(format!(
            "native Methods HPO metric {:?} disagrees with selection metric `{}`",
            descriptor.study.optimizer.metric, selection.metric.name
        )));
    }
    let expected_direction = match selection.metric.objective {
        crate::selection::MetricObjective::Minimize => crate::hpo::HpoDirection::Minimize,
        crate::selection::MetricObjective::Maximize => crate::hpo::HpoDirection::Maximize,
    };
    if !matches!(
        descriptor.study.optimizer.direction,
        crate::hpo::HpoDirection::Auto
    ) && descriptor.study.optimizer.direction != expected_direction
    {
        return Err(DagMlError::RuntimeValidation(format!(
            "native Methods HPO direction {:?} disagrees with selection objective {:?}",
            descriptor.study.optimizer.direction, selection.metric.objective
        )));
    }
    Ok(())
}
