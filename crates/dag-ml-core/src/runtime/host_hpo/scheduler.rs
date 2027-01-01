impl SequentialScheduler {
    /// Execute candidate FIT_CV only; the caller's outer scope owns final fitting.
    /// Every trial gets an isolated context and the same already-attested folds.
    /// A controller failure propagates immediately: no retry or replacement score.
    pub fn execute_host_hpo_search(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
        request: &HostHpoSearchRequest,
        proposals: &mut dyn HostHpoProposalSource,
    ) -> Result<HostHpoSearchResult> {
        self.execute_host_hpo_search_inner(
            plan,
            controllers,
            provider,
            None,
            None,
            request,
            proposals,
            None,
        )?
        .result
        .ok_or_else(|| DagMlError::RuntimeValidation("host HPO has no successful candidate".into()))
    }

    /// Resume terminal native evidence and publish progress between trials.
    /// The budget is a total across calls; SELECT includes historical winners.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_resumable_host_hpo_search(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
        request: &HostHpoSearchRequest,
        proposals: &mut dyn HostHpoProposalSource,
        options: &HostHpoResumeOptions,
        progress: &mut dyn HostHpoProgress,
    ) -> Result<HostHpoSearchOutcome> {
        self.execute_host_hpo_search_inner(
            plan,
            controllers,
            provider,
            None,
            None,
            request,
            proposals,
            Some((options, progress)),
        )
    }

    /// Candidate-local provider variant of the durable host search. The
    /// factory is invoked only for trials that are actually evaluated, never
    /// for terminal trials restored from a checkpoint.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_resumable_host_hpo_search_with_provider_factory(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
        provider_factory: &dyn HostHpoCandidateProviderFactory,
        request: &HostHpoSearchRequest,
        proposals: &mut dyn HostHpoProposalSource,
        options: &HostHpoResumeOptions,
        progress: &mut dyn HostHpoProgress,
    ) -> Result<HostHpoSearchOutcome> {
        self.execute_host_hpo_search_inner(
            plan,
            controllers,
            provider,
            Some(provider_factory),
            None,
            request,
            proposals,
            Some((options, progress)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_resumable_host_hpo_search_with_candidate_factories(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
        provider_factory: &dyn HostHpoCandidateProviderFactory,
        controller_factory: &dyn HostHpoCandidateControllerFactory,
        request: &HostHpoSearchRequest,
        proposals: &mut dyn HostHpoProposalSource,
        options: &HostHpoResumeOptions,
        progress: &mut dyn HostHpoProgress,
    ) -> Result<HostHpoSearchOutcome> {
        self.execute_host_hpo_search_inner(
            plan,
            controllers,
            provider,
            Some(provider_factory),
            Some(controller_factory),
            request,
            proposals,
            Some((options, progress)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_host_hpo_search_inner(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
        provider_factory: Option<&dyn HostHpoCandidateProviderFactory>,
        controller_factory: Option<&dyn HostHpoCandidateControllerFactory>,
        request: &HostHpoSearchRequest,
        proposals: &mut dyn HostHpoProposalSource,
        mut durable: Option<(&HostHpoResumeOptions, &mut dyn HostHpoProgress)>,
    ) -> Result<HostHpoSearchOutcome> {
        request.validate_parallel_execution_for_plan(1, plan)?;
        plan.validate()?;
        crate::runtime::scheduler::admit_plan_fold_set(plan, provider)?;
        if request.trial_budget == 0 || request.optimizer_descriptor.is_empty() {
            return Err(DagMlError::RuntimeValidation(
                "host HPO requires a positive budget and explicit optimizer descriptor".into(),
            ));
        }
        if !request.phase_trial_budgets.is_empty()
            && (request.phase_trial_budgets.contains(&0)
                || request
                    .phase_trial_budgets
                    .iter()
                    .try_fold(0u32, |total, budget| total.checked_add(*budget))
                    != Some(request.trial_budget))
        {
            return Err(DagMlError::RuntimeValidation(
                "host HPO phase budgets must be positive and sum to trial_budget".into(),
            ));
        }
        let folds = plan.fold_set.as_ref().ok_or_else(|| {
            DagMlError::RuntimeValidation("host HPO requires explicit evaluation folds".into())
        })?;
        if plan.variants.len() != 1
            || !plan.variants[0].choices.is_empty()
            || plan
                .node_plans
                .get(&request.target_node)
                .is_none_or(|node| node.kind != NodeKind::Model)
        {
            return Err(DagMlError::RuntimeValidation(
                "host HPO requires one concrete base variant and a model target".into(),
            ));
        }
        request.validate_parameter_bindings(plan)?;
        let mut checkpoint = durable
            .as_ref()
            .map(|(options, _)| prepare_host_hpo_checkpoint(plan, request, options))
            .transpose()?;
        let request_fingerprint = stable_json_fingerprint(request)?;
        let mut trials = checkpoint
            .as_ref()
            .map(|checkpoint| {
                checkpoint
                    .trials
                    .iter()
                    .filter_map(|trial| match trial {
                        HostHpoTerminalTrial::Complete { evidence } => Some(evidence.clone()),
                        HostHpoTerminalTrial::Pruned { .. }
                        | HostHpoTerminalTrial::Failed { .. } => None,
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let mut pruned_trials = checkpoint
            .as_ref()
            .map(|checkpoint| {
                checkpoint
                    .trials
                    .iter()
                    .filter_map(|trial| match trial {
                        HostHpoTerminalTrial::Pruned { evidence } => Some(evidence.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let mut candidates = trials
            .iter()
            .map(|trial| host_hpo_candidate(plan, request, trial, &request_fingerprint))
            .collect::<Result<Vec<_>>>()?;
        let history_len = checkpoint
            .as_ref()
            .map_or(0, |checkpoint| checkpoint.trials.len() as u32);
        let mut status = if history_len == request.trial_budget {
            HostHpoSearchStatus::Completed
        } else {
            HostHpoSearchStatus::Running
        };
        if let (Some(checkpoint), Some((_, progress))) = (&checkpoint, &mut durable) {
            if !progress.checkpoint(checkpoint, status)? && status == HostHpoSearchStatus::Running {
                status = HostHpoSearchStatus::Cancelled;
            }
        }
        // Only a fixed graph with the same provider and controllers has common data.
        let mut shared = BTreeSet::new();
        if request.structural_catalogue.is_none()
            && provider_factory.is_none()
            && controller_factory.is_none()
        {
            let searched = request.parameter_bindings.values()
                .flat_map(HostHpoParameterBinding::nodes)
                .collect::<BTreeSet<_>>();
            for id in &plan.graph_plan.topological_order {
                let node = &plan.node_plans[id];
                if node.kind.prepares_data()
                    && !searched.contains(id)
                    && node.input_nodes.iter().all(|input| shared.contains(input))
                    && controllers.get(&node.controller_id).is_some_and(|controller| {
                        controller.trial_rng_policy(node) == crate::RngPolicy::IgnoresSeed
                    })
                {
                    shared.insert(id.clone());
                }
            }
        }
        let mut previous = None;
        let mut reusable_plan = None;
        let mut operator_failure = None;
        for trial_index in history_len..request.trial_budget {
            if status == HostHpoSearchStatus::Cancelled {
                break;
            }
            Observer::start_trials(trial_index);
            let Some(params) =
                proposals.ask_in_phase(trial_index, request.phase_index(trial_index))?
            else {
                status = HostHpoSearchStatus::Exhausted;
                break;
            };
            let candidate_plan = host_hpo_candidate_plan(
                plan,
                request,
                trial_index,
                &params,
                checkpoint
                    .as_ref()
                    .map_or(&request_fingerprint, |saved| &saved.binding.objective_fingerprint),
                reusable_plan.take(),
            )
            .and_then(|candidate_plan| {
                proposals.candidate_planned(trial_index, &candidate_plan)?;
                Ok(candidate_plan)
            })
            .map_err(|error| {
                proposals.stage_failure(
                    trial_index,
                    realization::FailureStage::CandidatePlanning,
                    error,
                )
            })?;
            let variant = &candidate_plan.variants[0];
            let mut context = RunContext::new(
                RunId::new(format!("run:host_hpo:{trial_index}")).map_err(|error| {
                    proposals.stage_failure(
                        trial_index,
                        realization::FailureStage::RunContextCreation,
                        error,
                    )
                })?,
                variant.seed.or(plan.campaign.root_seed),
            );
            context.variant_id = Some(variant.variant_id.clone());
            context.training_score_kinds = TrainingScoreKinds::searching(request.metric);
            context.resource_limits = crate::python_torch_profile::torch_resources(&candidate_plan);
            let candidate_provider = provider_factory
                .map(|factory| factory.create(trial_index))
                .transpose()
                .map_err(|error| {
                    proposals.stage_failure(
                        trial_index,
                        realization::FailureStage::ProviderCreation,
                        error,
                    )
                })?;
            let provider = candidate_provider
                .as_deref()
                .map(|provider| provider as &dyn RuntimeDataProvider)
                .unwrap_or(provider);
            let candidate_controllers = controller_factory
                .map(|factory| factory.create(trial_index))
                .transpose()
                .map_err(|error| {
                    proposals.stage_failure(
                        trial_index,
                        realization::FailureStage::ControllerCreation,
                        error,
                    )
                })?;
            let controllers = candidate_controllers.as_ref().unwrap_or(controllers);
            context.shared_trial_nodes = shared;
            // Transfer the cache while both trials hold their controllers' resources.
            if let Some((run, resources, outputs)) = previous.take() {
                context.retain_controller_resources(controllers, Some(&variant.variant_id))?;
                let to = (&context.run_id, &variant.variant_id);
                let outputs: BTreeMap<DataOutputScopeKey, CachedDataOutput> = outputs;
                for ((id, phase, from, fold, set), output) in outputs {
                    let controller = controllers.get(&plan.node_plans[&id].controller_id)
                        .expect("shared controller");
                    let from = (&run, from.as_ref().expect("trial"));
                    controller.share_trial_output(from, to, &output.handles)?;
                    let key = (id, phase, context.variant_id.clone(), fold, set);
                    context.data_output_cache.insert(key, output);
                }
                drop(resources);
            }
            let evaluated: Result<HostHpoEvaluation> = (|| {
                if request.progressive_pruning {
                    let mut intermediates = Vec::new();
                    let pruned = self.execute_host_hpo_candidate_fit_cv(
                        &candidate_plan,
                        controllers,
                        provider,
                        &mut context,
                        request,
                        &mut |step, score| {
                            intermediates.push(score);
                            let fold_scores = folds
                                .folds
                                .iter()
                                .zip(&intermediates)
                                .map(|(fold, value)| (fold.fold_id.as_str().to_owned(), *value))
                                .collect::<BTreeMap<_, _>>();
                            let aggregate = reduce_host_hpo_fold_scores(
                                &fold_scores,
                                request
                                    .fold_score_reduction
                                    .unwrap_or(HostHpoFoldReduction::Best),
                                request.direction,
                            )?;
                            proposals.report_intermediate(trial_index, step, aggregate)
                        },
                    )?;
                    if pruned {
                        let scores =
                            context
                                .build_score_set(plan.id.clone(), None)
                                .ok_or_else(|| {
                                    DagMlError::RuntimeValidation(
                                        "pruned host HPO trial lost native fold score evidence"
                                            .into(),
                                    )
                                })?;
                        return Ok(HostHpoEvaluation::Pruned(HostHpoPrunedTrialEvidence {
                            trial_index,
                            params: params.clone(),
                            variant_id: variant.variant_id.clone(),
                            scores,
                            intermediate_scores: intermediates,
                            generated_view_manifest: host_hpo_provider_manifest(provider)?,
                        }));
                    }
                } else {
                    self.execute_validated_campaign_phase(
                        &candidate_plan,
                        controllers,
                        provider,
                        &mut context,
                        Phase::FitCv,
                    )?;
                }
                context.collect_cross_fold_validation_scores_for_target(
                    plan_oof_partition_mode(plan),
                    request.metric,
                    Some(&request.target_node),
                )?;
                request.measure_intervals(&candidate_plan, &mut context)?;
                let scores = context
                    .build_score_set(plan.id.clone(), None)
                    .ok_or_else(|| {
                        DagMlError::RuntimeValidation("host HPO lost native score evidence".into())
                    })?;
                let (score, objective_fold_scores, candidate) =
                    host_hpo_score(&candidate_plan, request, &variant.variant_id, &scores)?;
                Ok(HostHpoEvaluation::Complete(
                    HostHpoTrialEvidence {
                        trial_index,
                        params: params.clone(),
                        score,
                        variant_id: variant.variant_id.clone(),
                        scores,
                        objective_fold_scores,
                        generated_view_manifest: host_hpo_provider_manifest(provider)?,
                    },
                    candidate,
                ))
            })();
            reusable_plan = Some(candidate_plan);
            shared = context.shared_trial_nodes;
            let mut outputs = context.data_output_cache;
            outputs.retain(|(node, ..), _| shared.contains(node));
            if !outputs.is_empty() {
                previous = Some((context.run_id, context.run_resources, outputs));
            }
            let manifest = match &evaluated {
                Err(DagMlError::OperatorFailure { pruned: true, .. }) => {
                    provider.generated_view_manifest_on_failure()?
                }
                _ => None,
            };
            let evaluated = pruned_by_operator(
                evaluated,
                plan,
                trial_index,
                &params,
                manifest,
                &mut operator_failure,
            );
            let evaluated = match evaluated {
                Ok(result) => result,
                // The trial has no result: a resumed search evaluates it again.
                Err(error) if Observer::stopped(&error) => return Err(error),
                Err(error) => {
                    let error = proposals.stage_failure(
                        trial_index,
                        realization::FailureStage::Evaluation,
                        error,
                    );
                    let continues = matches!(error, DagMlError::OperatorFailure { .. });
                    status = if !continues {
                        HostHpoSearchStatus::Failed
                    } else if trial_index + 1 == request.trial_budget {
                        HostHpoSearchStatus::Completed
                    } else {
                        HostHpoSearchStatus::Running
                    };
                    if let (Some(checkpoint), Some((_, progress))) = (&mut checkpoint, &mut durable)
                    {
                        let mut prepared = checkpoint.clone();
                        prepared.trials.push(HostHpoTerminalTrial::Failed {
                            trial_index,
                            params: params.clone(),
                            variant_id: context.variant_id.expect("trial variant"),
                            error: error.to_string(),
                            generated_view_manifest: provider
                                .generated_view_manifest_on_failure()?,
                        });
                        prepared.seal()?;
                        progress.prepare_terminal(&prepared, status)?;
                        proposals.fail(trial_index, &error.to_string())?;
                        *checkpoint = prepared;
                        if !progress.checkpoint(checkpoint, status)?
                            && status == HostHpoSearchStatus::Running
                        {
                            status = HostHpoSearchStatus::Cancelled;
                        }
                    } else if continues {
                        proposals.fail(trial_index, &error.to_string())?;
                    }
                    if !continues {
                        return Err(error);
                    }
                    operator_failure.get_or_insert(error);
                    continue;
                }
            };
            if let HostHpoEvaluation::Pruned(evidence) = evaluated {
                status = if trial_index + 1 == request.trial_budget {
                    HostHpoSearchStatus::Completed
                } else {
                    HostHpoSearchStatus::Running
                };
                let prospective =
                    if let (Some(checkpoint), Some((_, progress))) = (&checkpoint, &mut durable) {
                        let mut prepared = checkpoint.clone();
                        prepared.trials.push(HostHpoTerminalTrial::Pruned {
                            evidence: evidence.clone(),
                        });
                        prepared.seal()?;
                        progress.prepare_terminal(&prepared, status)?;
                        Some(prepared)
                    } else {
                        None
                    };
                proposals.pruned(trial_index)?;
                pruned_trials.push(evidence);
                if let (Some(checkpoint), Some((_, progress))) = (&mut checkpoint, &mut durable) {
                    *checkpoint = prospective.expect("durable search prepared terminal trial");
                    if !progress.checkpoint(checkpoint, status)?
                        && status == HostHpoSearchStatus::Running
                    {
                        status = HostHpoSearchStatus::Cancelled;
                    }
                }
                continue;
            }
            let HostHpoEvaluation::Complete(evidence, candidate) = evaluated else {
                unreachable!("pruned host HPO candidate was handled above")
            };
            status = if trial_index + 1 == request.trial_budget {
                HostHpoSearchStatus::Completed
            } else {
                HostHpoSearchStatus::Running
            };
            let prospective =
                if let (Some(checkpoint), Some((_, progress))) = (&checkpoint, &mut durable) {
                    let mut prepared = checkpoint.clone();
                    prepared.trials.push(HostHpoTerminalTrial::Complete {
                        evidence: evidence.clone(),
                    });
                    prepared.seal()?;
                    progress.prepare_terminal(&prepared, status)?;
                    Some(prepared)
                } else {
                    None
                };
            proposals.tell(trial_index, evidence.score)?;
            candidates.push(candidate);
            trials.push(evidence);
            if let (Some(checkpoint), Some((_, progress))) = (&mut checkpoint, &mut durable) {
                *checkpoint = prospective.expect("durable search prepared terminal trial");
                if !progress.checkpoint(checkpoint, status)?
                    && status == HostHpoSearchStatus::Running
                {
                    status = HostHpoSearchStatus::Cancelled;
                }
            }
        }
        if matches!(
            status,
            HostHpoSearchStatus::Cancelled | HostHpoSearchStatus::Exhausted
        ) {
            if let (Some(checkpoint), Some((_, progress))) = (&checkpoint, &mut durable) {
                progress.checkpoint(checkpoint, status)?;
            }
        }
        if candidates.is_empty() {
            if let Some(error) = operator_failure.filter(|_| status != HostHpoSearchStatus::Cancelled)
            {
                return Err(error);
            }
            return Ok(HostHpoSearchOutcome {
                result: None,
                status,
                checkpoint,
            });
        }
        let policy = SelectionPolicy {
            requested_rank: None,
            id: "select:host_hpo".into(),
            metric: SelectionMetric {
                name: request.objective_name().into(),
                objective: request.direction,
            },
            required_metric_level: None,
            require_finite: true,
            evaluation_scope: None,
            refit_slot_plan: None,
            stacking_fit_contract: None,
            reduction_id: None,
        };
        let selected = select_candidate(&policy, &candidates)?;
        let winner = trials
            .iter()
            .find(|trial| trial.variant_id.as_str() == selected.selected_candidate_id)
            .expect("selection returns an observed candidate");
        Ok(HostHpoSearchOutcome {
            result: Some(HostHpoSearchResult {
                profile: "host_optimizer_search_v1".into(),
                portable: false,
                request_fingerprint,
                graph_fingerprint: plan.graph_fingerprint.clone(),
                controller_fingerprint: plan.controller_fingerprint.clone(),
                campaign_fingerprint: plan.campaign_fingerprint.clone(),
                fold_set_fingerprint: stable_json_fingerprint(folds)?,
                selected_trial_index: winner.trial_index,
                selected_params: winner.params.clone(),
                trials,
                pruned_trials,
            }),
            status,
            checkpoint,
        })
    }

    /// Non-durable search with a separate provider and handle namespace for
    /// every evaluated candidate.
    pub fn execute_host_hpo_search_with_provider_factory(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
        provider_factory: &dyn HostHpoCandidateProviderFactory,
        request: &HostHpoSearchRequest,
        proposals: &mut dyn HostHpoProposalSource,
    ) -> Result<HostHpoSearchResult> {
        self.execute_host_hpo_search_inner(
            plan,
            controllers,
            provider,
            Some(provider_factory),
            None,
            request,
            proposals,
            None,
        )?
        .result
        .ok_or_else(|| DagMlError::RuntimeValidation("host HPO has no successful candidate".into()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_host_hpo_search_with_candidate_factories(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
        provider_factory: &dyn HostHpoCandidateProviderFactory,
        controller_factory: &dyn HostHpoCandidateControllerFactory,
        request: &HostHpoSearchRequest,
        proposals: &mut dyn HostHpoProposalSource,
    ) -> Result<HostHpoSearchResult> {
        self.execute_host_hpo_search_inner(
            plan,
            controllers,
            provider,
            Some(provider_factory),
            Some(controller_factory),
            request,
            proposals,
            None,
        )?
        .result
        .ok_or_else(|| DagMlError::RuntimeValidation("host HPO has no successful candidate".into()))
    }

    /// Evaluate bounded candidate windows while the coordinator alone owns all
    /// optimizer transitions. Intermediate fold reports cross a channel back
    /// to that coordinator; no optimizer object enters a worker thread.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_parallel_host_hpo_search_with_candidate_factories(
        &self,
        plan: &ExecutionPlan,
        provider_factory: &dyn HostHpoCandidateProviderFactory,
        controller_factory: &dyn HostHpoCandidateControllerFactory,
        request: &HostHpoSearchRequest,
        proposals: &mut dyn HostHpoProposalSource,
        max_parallel_trials: usize,
    ) -> Result<HostHpoSearchResult> {
        self.execute_parallel_host_hpo_search_inner(
            plan,
            provider_factory,
            controller_factory,
            request,
            proposals,
            max_parallel_trials,
            None,
        )?
        .result
        .ok_or_else(|| DagMlError::RuntimeValidation("host HPO has no successful candidate".into()))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_resumable_parallel_host_hpo_search_with_candidate_factories(
        &self,
        plan: &ExecutionPlan,
        provider_factory: &dyn HostHpoCandidateProviderFactory,
        controller_factory: &dyn HostHpoCandidateControllerFactory,
        request: &HostHpoSearchRequest,
        proposals: &mut dyn HostHpoProposalSource,
        max_parallel_trials: usize,
        options: &HostHpoResumeOptions,
        progress: &mut dyn HostHpoProgress,
    ) -> Result<HostHpoSearchOutcome> {
        self.execute_parallel_host_hpo_search_inner(
            plan,
            provider_factory,
            controller_factory,
            request,
            proposals,
            max_parallel_trials,
            Some((options, progress)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_parallel_host_hpo_search_inner(
        &self,
        plan: &ExecutionPlan,
        provider_factory: &dyn HostHpoCandidateProviderFactory,
        controller_factory: &dyn HostHpoCandidateControllerFactory,
        request: &HostHpoSearchRequest,
        proposals: &mut dyn HostHpoProposalSource,
        max_parallel_trials: usize,
        mut durable: Option<(&HostHpoResumeOptions, &mut dyn HostHpoProgress)>,
    ) -> Result<HostHpoSearchOutcome> {
        if max_parallel_trials <= 1 {
            return Err(DagMlError::RuntimeValidation(
                "parallel host HPO requires at least two workers".into(),
            ));
        }
        let parallel_resources =
            request.validate_parallel_execution_for_plan(max_parallel_trials, plan)?;
        plan.validate()?;
        if request.trial_budget == 0 || request.optimizer_descriptor.is_empty() {
            return Err(DagMlError::RuntimeValidation(
                "host HPO requires a positive budget and explicit optimizer descriptor".into(),
            ));
        }
        if !request.phase_trial_budgets.is_empty()
            && (request.phase_trial_budgets.contains(&0)
                || request
                    .phase_trial_budgets
                    .iter()
                    .try_fold(0u32, |sum, count| sum.checked_add(*count))
                    != Some(request.trial_budget))
        {
            return Err(DagMlError::RuntimeValidation(
                "host HPO phase budgets must be positive and sum to trial_budget".into(),
            ));
        }
        let folds = plan.fold_set.as_ref().ok_or_else(|| {
            DagMlError::RuntimeValidation("host HPO requires explicit evaluation folds".into())
        })?;
        if plan.variants.len() != 1
            || !plan.variants[0].choices.is_empty()
            || plan
                .node_plans
                .get(&request.target_node)
                .is_none_or(|node| node.kind != NodeKind::Model)
        {
            return Err(DagMlError::RuntimeValidation(
                "host HPO requires one concrete base variant and a model target".into(),
            ));
        }
        request.validate_parameter_bindings(plan)?;
        let mut checkpoint = durable
            .as_ref()
            .map(|(options, _)| prepare_host_hpo_checkpoint(plan, request, options))
            .transpose()?;
        let request_fingerprint = stable_json_fingerprint(request)?;
        let mut trials = checkpoint
            .as_ref()
            .map(|saved| {
                saved
                    .trials
                    .iter()
                    .filter_map(|trial| {
                        if let HostHpoTerminalTrial::Complete { evidence } = trial {
                            Some(evidence.clone())
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let mut pruned_trials = checkpoint
            .as_ref()
            .map(|saved| {
                saved
                    .trials
                    .iter()
                    .filter_map(|trial| {
                        if let HostHpoTerminalTrial::Pruned { evidence } = trial {
                            Some(evidence.clone())
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let mut candidates = trials
            .iter()
            .map(|trial| host_hpo_candidate(plan, request, trial, &request_fingerprint))
            .collect::<Result<Vec<_>>>()?;
        let mut next = checkpoint
            .as_ref()
            .map_or(0, |saved| saved.trials.len() as u32);
        let mut status = if next == request.trial_budget {
            HostHpoSearchStatus::Completed
        } else {
            HostHpoSearchStatus::Running
        };
        if let (Some(saved), Some((_, progress))) = (&checkpoint, &mut durable) {
            if !progress.checkpoint(saved, status)? && status == HostHpoSearchStatus::Running {
                status = HostHpoSearchStatus::Cancelled;
            }
        }
        let mut operator_failure = None;
        while next < request.trial_budget && status == HostHpoSearchStatus::Running {
            Observer::start_trials(next);
            let phase = request.phase_index(next);
            let mut pending = Vec::new();
            let mut exhausted = false;
            while pending.len() < max_parallel_trials
                && next < request.trial_budget
                && request.phase_index(next) == phase
            {
                let Some(params) = proposals.ask_in_phase(next, phase)? else {
                    exhausted = true;
                    break;
                };
                let candidate_plan = host_hpo_candidate_plan(
                    plan,
                    request,
                    next,
                    &params,
                    checkpoint
                        .as_ref()
                        .map_or(&request_fingerprint, |saved| &saved.binding.objective_fingerprint),
                    None,
                )
                .and_then(|candidate_plan| {
                    proposals.candidate_planned(next, &candidate_plan)?;
                    Ok(candidate_plan)
                })
                .map_err(|error| {
                    proposals.stage_failure(
                        next,
                        realization::FailureStage::CandidatePlanning,
                        error,
                    )
                })?;
                let variant = candidate_plan.variants[0].clone();
                let mut context = RunContext::new(
                    RunId::new(format!("run:host_hpo:{next}")).map_err(|error| {
                        proposals.stage_failure(
                            next,
                            realization::FailureStage::RunContextCreation,
                            error,
                        )
                    })?,
                    variant.seed.or(plan.campaign.root_seed),
                );
                context.resource_limits = parallel_resources.clone();
                context.variant_id = Some(variant.variant_id.clone());
                context.training_score_kinds = TrainingScoreKinds::searching(request.metric);
                pending.push((
                    next,
                    params,
                    variant,
                    candidate_plan,
                    context,
                    provider_factory.create(next).map_err(|error| {
                        proposals.stage_failure(
                            next,
                            realization::FailureStage::ProviderCreation,
                            error,
                        )
                    })?,
                    controller_factory.create(next).map_err(|error| {
                        proposals.stage_failure(
                            next,
                            realization::FailureStage::ControllerCreation,
                            error,
                        )
                    })?,
                ));
                next += 1;
            }
            let pending_params = pending
                .iter()
                .map(|(index, params, ..)| (*index, params.clone()))
                .collect::<BTreeMap<_, _>>();
            let count = pending.len();
            if count == 0 {
                status = HostHpoSearchStatus::Exhausted;
                break;
            }
            let (events_tx, events_rx) = std::sync::mpsc::channel();
            let mut completed = std::thread::scope(|scope| {
                let handles = pending.into_iter().map(|(trial_index, params, variant,
                    candidate_plan, mut context, provider, controllers)| {
                    let tx = events_tx.clone();
                    let handle = scope.spawn(move || {
                        let evaluated: Result<HostHpoEvaluation> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            if request.progressive_pruning {
                                let mut intermediates = Vec::new();
                                let pruned = self.execute_host_hpo_candidate_fit_cv(
                                    &candidate_plan, &controllers, provider.as_ref(), &mut context,
                                    request, &mut |step, score| {
                                        intermediates.push(score);
                                        let fold_scores = folds.folds.iter().zip(&intermediates)
                                            .map(|(fold, value)| (fold.fold_id.as_str().to_owned(), *value))
                                            .collect::<BTreeMap<_, _>>();
                                        let aggregate = reduce_host_hpo_fold_scores(
                                            &fold_scores,
                                            request.fold_score_reduction.unwrap_or(HostHpoFoldReduction::Best),
                                            request.direction,
                                        )?;
                                        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
                                        tx.send(ParallelHostHpoEvent::Intermediate {
                                            trial_index, step, score: aggregate, reply: reply_tx,
                                        }).map_err(|_| DagMlError::RuntimeValidation(
                                            "host HPO pruning coordinator disconnected".into()))?;
                                        reply_rx.recv().map_err(|_| DagMlError::RuntimeValidation(
                                            "host HPO pruning coordinator dropped feedback".into()))?
                                    },
                                )?;
                                if pruned {
                                    let scores = context.build_score_set(plan.id.clone(), None)
                                        .ok_or_else(|| DagMlError::RuntimeValidation(
                                            "pruned host HPO trial lost native fold score evidence".into()))?;
                                    return Ok(HostHpoEvaluation::Pruned(HostHpoPrunedTrialEvidence {
                                        trial_index, params, variant_id: variant.variant_id,
                                        scores, intermediate_scores: intermediates,
                                        generated_view_manifest: host_hpo_provider_manifest(provider.as_ref())?,
                                    }));
                                }
                            } else {
                                self.execute_validated_campaign_phase(&candidate_plan,
                                    &controllers, provider.as_ref(), &mut context, Phase::FitCv)?;
                            }
                            context.collect_cross_fold_validation_scores_for_target(plan_oof_partition_mode(plan), request.metric, Some(&request.target_node))?;
                            let scores = context.build_score_set(plan.id.clone(), None)
                                .ok_or_else(|| DagMlError::RuntimeValidation(
                                    "host HPO lost native score evidence".into()))?;
                            let (score, objective_fold_scores, candidate) =
                                host_hpo_score(&candidate_plan, request, &variant.variant_id, &scores)?;
                            Ok(HostHpoEvaluation::Complete(HostHpoTrialEvidence {
                                trial_index, params, score, variant_id: variant.variant_id,
                                scores, objective_fold_scores,
                                generated_view_manifest: host_hpo_provider_manifest(provider.as_ref())?,
                            }, candidate))
                        })).unwrap_or_else(|_| Err(DagMlError::RuntimeValidation(
                            "host HPO candidate worker panicked".into())));
                        let _ = tx.send(ParallelHostHpoEvent::Completed {
                            trial_index,
                            evaluated: Box::new(evaluated),
                        });
                    });
                    (trial_index, handle)
                }).collect::<Vec<_>>();
                drop(events_tx);
                let mut completed = BTreeMap::new();
                // Pruners observe a stable trial/step order even when workers
                // finish at different times. Each worker waits for its reply.
                let mut active_trial = next - count as u32;
                let mut buffered: BTreeMap<u32, std::collections::VecDeque<ParallelHostHpoEvent>> =
                    BTreeMap::new();
                while completed.len() < count {
                    let Ok(event) = events_rx.recv() else {
                        break;
                    };
                    let trial_index = match &event {
                        ParallelHostHpoEvent::Intermediate { trial_index, .. }
                        | ParallelHostHpoEvent::Completed { trial_index, .. } => *trial_index,
                    };
                    buffered.entry(trial_index).or_default().push_back(event);
                    while let Some(event) = buffered
                        .get_mut(&active_trial)
                        .and_then(|queue| queue.pop_front())
                    {
                        match event {
                            ParallelHostHpoEvent::Intermediate {
                                trial_index,
                                step,
                                score,
                                reply,
                            } => {
                                let decision =
                                    proposals.report_intermediate(trial_index, step, score);
                                let _ = reply.send(decision);
                            }
                            ParallelHostHpoEvent::Completed {
                                trial_index,
                                evaluated,
                            } => {
                                completed.insert(trial_index, *evaluated);
                                active_trial += 1;
                            }
                        }
                    }
                }
                for (trial_index, handle) in handles {
                    if handle.join().is_err() {
                        completed.insert(
                            trial_index,
                            Err(DagMlError::RuntimeValidation(
                                "host HPO candidate worker panicked".into(),
                            )),
                        );
                    }
                }
                completed
            });
            let batch_manifest = provider_factory
                .batch_generated_view_manifest(completed.values().any(Result::is_ok))?;
            let mut first_error = None;
            let mut cancel_requested = false;
            for trial_index in next - count as u32..next {
                let mut evaluated = completed.remove(&trial_index).unwrap_or_else(|| {
                    Err(DagMlError::RuntimeValidation(
                        "host HPO candidate worker returned no result".into(),
                    ))
                });
                if let Err(error) = evaluated {
                    if Observer::stopped(&error) {
                        // As in the sequential search: this trial and the next ones run again.
                        return Err(error);
                    }
                    evaluated = Err(error);
                }
                let evaluated = pruned_by_operator(
                    evaluated,
                    plan,
                    trial_index,
                    &pending_params[&trial_index],
                    None,
                    &mut operator_failure,
                );
                let evaluated = evaluated.map(|outcome| match outcome {
                    HostHpoEvaluation::Complete(mut evidence, candidate) => {
                        if let Some(manifest) = &batch_manifest {
                            evidence.generated_view_manifest = Some(manifest.clone());
                        }
                        HostHpoEvaluation::Complete(evidence, candidate)
                    }
                    HostHpoEvaluation::Pruned(mut evidence) => {
                        if let Some(manifest) = &batch_manifest {
                            evidence.generated_view_manifest = Some(manifest.clone());
                        }
                        HostHpoEvaluation::Pruned(evidence)
                    }
                });
                let evaluated = evaluated.map_err(|error| {
                    proposals.stage_failure(
                        trial_index,
                        realization::FailureStage::Evaluation,
                        error,
                    )
                });
                let continues = matches!(
                    evaluated,
                    Ok(_) | Err(DagMlError::OperatorFailure { .. })
                );
                let trial_status = if !continues || first_error.is_some() {
                    HostHpoSearchStatus::Failed
                } else if trial_index + 1 == request.trial_budget {
                    HostHpoSearchStatus::Completed
                } else {
                    HostHpoSearchStatus::Running
                };
                let prospective = if let Some(saved) = &checkpoint {
                    let terminal = match &evaluated {
                        Ok(HostHpoEvaluation::Complete(evidence, _)) => {
                            HostHpoTerminalTrial::Complete {
                                evidence: evidence.clone(),
                            }
                        }
                        Ok(HostHpoEvaluation::Pruned(evidence)) => HostHpoTerminalTrial::Pruned {
                            evidence: evidence.clone(),
                        },
                        Err(error) => HostHpoTerminalTrial::Failed {
                            trial_index,
                            params: pending_params
                                .get(&trial_index)
                                .expect("pending proposal")
                                .clone(),
                            variant_id: VariantId::new(format!(
                                "host_hpo:trial:{trial_index:010}"
                            ))?,
                            error: error.to_string(),
                            generated_view_manifest: batch_manifest.clone(),
                        },
                    };
                    let mut prepared = saved.clone();
                    prepared.trials.push(terminal);
                    prepared.seal()?;
                    if let Some((_, progress)) = &mut durable {
                        progress.prepare_terminal(&prepared, trial_status)?;
                    }
                    Some(prepared)
                } else {
                    None
                };
                match evaluated {
                    Ok(HostHpoEvaluation::Complete(evidence, candidate)) => {
                        proposals.tell(trial_index, evidence.score)?;
                        candidates.push(candidate);
                        trials.push(evidence);
                    }
                    Ok(HostHpoEvaluation::Pruned(evidence)) => {
                        proposals.pruned(trial_index)?;
                        pruned_trials.push(evidence);
                    }
                    Err(error) => {
                        proposals.fail(trial_index, &error.to_string())?;
                        let first = if continues {
                            &mut operator_failure
                        } else {
                            &mut first_error
                        };
                        first.get_or_insert(error);
                    }
                }
                checkpoint = prospective;
                if let (Some(saved), Some((_, progress))) = (&mut checkpoint, &mut durable) {
                    if !progress.checkpoint(saved, trial_status)?
                        && trial_status == HostHpoSearchStatus::Running
                    {
                        cancel_requested = true;
                    }
                }
            }
            if let Some(error) = first_error {
                return Err(error);
            }
            if cancel_requested {
                status = HostHpoSearchStatus::Cancelled;
            } else if exhausted {
                status = HostHpoSearchStatus::Exhausted;
            } else if next == request.trial_budget {
                status = HostHpoSearchStatus::Completed;
            }
        }
        if matches!(
            status,
            HostHpoSearchStatus::Cancelled | HostHpoSearchStatus::Exhausted
        ) {
            if let (Some(saved), Some((_, progress))) = (&checkpoint, &mut durable) {
                progress.checkpoint(saved, status)?;
            }
        }
        if candidates.is_empty() {
            if let Some(error) = operator_failure.filter(|_| status != HostHpoSearchStatus::Cancelled)
            {
                return Err(error);
            }
            return Ok(HostHpoSearchOutcome {
                result: None,
                status,
                checkpoint,
            });
        }
        let policy = SelectionPolicy {
            requested_rank: None,
            id: "select:host_hpo".into(),
            metric: SelectionMetric {
                name: request.objective_name().into(),
                objective: request.direction,
            },
            required_metric_level: None,
            require_finite: true,
            evaluation_scope: None,
            refit_slot_plan: None,
            stacking_fit_contract: None,
            reduction_id: None,
        };
        let selected = select_candidate(&policy, &candidates)?;
        let winner = trials
            .iter()
            .find(|trial| trial.variant_id.as_str() == selected.selected_candidate_id)
            .expect("selection returns an observed candidate");
        Ok(HostHpoSearchOutcome {
            result: Some(HostHpoSearchResult {
                profile: "host_optimizer_search_v1".into(),
                portable: false,
                request_fingerprint,
                graph_fingerprint: plan.graph_fingerprint.clone(),
                controller_fingerprint: plan.controller_fingerprint.clone(),
                campaign_fingerprint: plan.campaign_fingerprint.clone(),
                fold_set_fingerprint: stable_json_fingerprint(folds)?,
                selected_trial_index: winner.trial_index,
                selected_params: winner.params.clone(),
                trials,
                pruned_trials,
            }),
            status,
            checkpoint,
        })
    }
}
