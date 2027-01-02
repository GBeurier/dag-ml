/// Consume only the request's ephemeral package transport before any native
/// execution or durable plan/outcome is sealed. The parsed descriptor retains
/// the original package for all replay-owned resume/provenance validations.
fn consume_native_hpo_resume_transport(plan: &mut ExecutionPlan) -> Result<()> {
    let operation = plan
        .campaign
        .metadata
        .get_mut("native_hpo_operation")
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "native HPO lacks its validated descriptor".into(),
            )
        })?;
    let raw = operation.as_object_mut().ok_or_else(|| {
        DagMlError::RuntimeValidation("native HPO descriptor must be an object".into())
    })?;
    raw.remove("resume_package_json");
    // Preserve the dynamic JSON contract when serde uses preserve_order:
    // removing a member may otherwise swap the remaining member order.
    operation.sort_all_objects();
    plan.campaign_fingerprint = plan.campaign.fingerprint()?;
    plan.validate()
}

/// Execute COMPILE/PLAN -> FIT_CV -> SELECT -> optional REFIT and return the
/// complete portable W0 outcome.
///
/// Ordinary and operator candidates preserve the requested member's original
/// fold execution, including lineage, OOF caches and bound outputs. Native
/// HPO studies reconstruct their selected execution against trial evidence.
/// `SELECT` is called exactly once and `REFIT` at most once.
///
/// A recipe with `finetune_params` needs [`execute_training_with_search`].
pub fn execute_training(input: TrainingExecutionInput<'_>) -> Result<TrainingOutcome> {
    execute_ranks(input, None, &[], false, TrainingSupport::default())?.0.signed()
}

/// [`execute_training`] of a host that has an optimiser for `finetune_params`. Each
/// outer fold is fitted with the winner of a search on its own training rows.
pub fn execute_training_with_search(
    input: TrainingExecutionInput<'_>,
    optimizer: &ScopeOptimizer<'_>,
) -> Result<TrainingOutcome> {
    execute_ranks(input, Some(optimizer), &[], false, TrainingSupport::default())?.0.signed()
}

/// A pipeline that a run refitted beside its winner. It is what [`execute_training`]
/// gives for its `request`, whose `requested_rank` is this rank.
pub struct RankedTraining {
    pub request: TrainingRequest,
    pub outcome: TrainingOutcome,
    pub artifacts: InMemoryArtifactStore,
}

/// [`execute_training`], then the refit of the pipelines that the same
/// cross-validation that `refit` chooses after the first one, and of the best variant of each final model
/// that the recipe writes: one after the other, in the branches of a branch without a merge,
/// or in each source. Each gets its own outcome.
///
/// The first criterion of `refit` chooses the first outcome. Without a criterion it is the best
/// variant of the selection. When the refit of a compared variant fails, its outcome keeps the
/// cross-validation without a final model, and a warning says why.
///
/// `support` has the workers of the cross-validation and its checkpoint. They change
/// no score, no selection and no lineage.
///
/// The outcomes are not signed: the caller can still write in them, and then calls
/// [`TrainingOutcome::sign`].
pub fn execute_ranked_training(
    input: TrainingExecutionInput<'_>,
    optimizer: Option<&ScopeOptimizer<'_>>,
    refit: &[RefitCriterion],
    support: TrainingSupport<'_>,
) -> Result<(TrainingOutcome, Vec<RankedTraining>)> {
    let options = &input.request.options;
    let own = !matches!(refit, [] | [RefitCriterion { top_k: 1, ranking: RefitRanking::Pooled, metric: None }]);
    if own && (!options.refit || options.selection.requested_rank.is_some()) {
        return Err(DagMlError::RuntimeValidation(
            "criteria of a refit need a request with refit and no requested_rank"
                .into(),
        ));
    }
    let each_model = options.refit && options.selection.requested_rank.is_none();
    execute_ranks(input, optimizer, refit, each_model, support).map_err(|error| match error {
        DagMlError::RunStopped(message) => DagMlError::RunStopped(match support.checkpoint {
            Some(checkpoint) => format!("{message}; {}", checkpoint.advice()),
            None => message,
        }),
        error => error,
    })
}

/// FIT_CV of one candidate, with the searches of the training when its model has some.
type CandidateFit<'a> = dyn FnMut(&ExecutionPlan, &mut RunContext, Option<&mut FoldSearches<'_>>) -> Result<Vec<NodeResult>>
    + 'a;

/// What the refit of each ranked pipeline starts from.
#[derive(Clone)]
struct RankedVariants<'a> {
    projection: TrainingContractProjection,
    union: Option<&'a crate::training::OperatorUnion>,
    training_influence: Shared<TrainingInfluenceManifest>,
    selection: VariantSelectionOutcome,
    selection_metric: Criterion,
    /// What the ordinary reports of the run score, with the scales of its targets.
    kinds: crate::runtime::TrainingScoreKinds,
    record: SelectionRecord,
    metric_level: PredictionLevel,
    selection_output_id: String,
    selection_producer: NodeId,
    singleton: bool,
    native_hpo_descriptor: Option<&'a NativeHpoDescriptor>,
    native_hpo_parent_package_fingerprint: Option<String>,
    native_hpo_resume_state: Option<NativeHpoResumeState>,
    native_fold_hpo_state: Option<crate::NativeFoldHpoState>,
    fold_models: FoldModels,
    unpredicted: std::sync::Arc<crate::dsl::UnpredictedRows>,
    compared: ComparedVariants,
}

fn execute_ranks(
    input: TrainingExecutionInput<'_>,
    optimizer: Option<&ScopeOptimizer<'_>>,
    criteria: &[RefitCriterion],
    each_model: bool,
    support: TrainingSupport<'_>,
) -> Result<(TrainingOutcome, Vec<RankedTraining>)> {
    if !input.artifact_store.is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "native training requires an empty artifact store for an isolated outcome".to_string(),
        ));
    }
    RunId::new(input.outcome_id.clone()).map_err(|error| {
        DagMlError::RuntimeValidation(format!(
            "native training outcome_id is not a portable identifier: {error}"
        ))
    })?;
    validate_sorted_unique_text("training execution warnings", &input.warnings)?;
    crate::campaign::refuse_retired_wire_keys(&input.diagnostics, "training diagnostics")?;
    if contains_runtime_handle(&serde_json::Value::Object(
        input.diagnostics.clone().into_iter().collect(),
    )) {
        return Err(DagMlError::RuntimeValidation(
            "native training diagnostics cannot contain runtime handles".to_string(),
        ));
    }

    input.request.campaign.require_materialized_split()?;
    let unpredicted = crate::dsl::UnpredictedRows::of(input.request, input.relations)?;
    let unpredicted = std::sync::Arc::new(unpredicted);
    let of_host = support.projection.cloned();
    let of_host = of_host.filter(|one| one.request_fingerprint == input.request.request_fingerprint);
    let mut projection = of_host.map_or_else(|| input.request.project(), Ok)?;
    crate::dsl::refuse_unstackable_folds(&projection.plan)?;
    projection.plan = materialize_request_parameter_patches(projection.plan, input.request, input.controllers)?;
    projection.validate()?;
    validate_native_training_options(input.request)?;
    let warm_start_folds = crate::dsl::warm_start_folds(&projection.plan)?;
    let fold_models = match input.request.options.artifacts.cv_artifacts {
        CvArtifactRetention::Retain => FoldModels::All,
        CvArtifactRetention::Discard
            if input.request.options.refit && !nodes_kept_by_fold(&projection.plan)?.is_empty() =>
        {
            FoldModels::Kept
        }
        CvArtifactRetention::Discard => FoldModels::Dropped,
    };
    if fold_models == FoldModels::All {
        if projection.plan.fold_set.is_none() {
            return Err(DagMlError::RuntimeValidation(
                "the models of the folds cannot be kept, because the run has no folds".into(),
            ));
        }
        if let Some((fold, node)) = unpredicted.an_unfitted() {
            return Err(DagMlError::RuntimeValidation(format!(
                "the models of the folds cannot be kept: the training part of the fold `{fold}` has no row of the group of `{node}`, so this fold has no model for the group. Use folds that keep each group in training, or keep the models of the refits only"
            )));
        }
    }
    crate::python_torch_profile::validate_torch_outputs(&projection.plan, input.request)?;
    if crate::python_torch_profile::has_torch_profile(&projection.plan)
        && (input.request.options.resources.cpu_threads != 1
            || !input.request.options.resources.gpu_devices.is_empty())
    {
        return Err(DagMlError::RuntimeValidation(
            "Python Torch topology requires serial CPU training resources".into(),
        ));
    }
    let runtime_training_influence = TrainingInfluenceManifest::derive_for_projection(
        &projection,
        input.request,
        input.relations,
    )?;
    let declared = input.training_influence;
    if let Some(declared) = declared.filter(|declared| **declared != *runtime_training_influence) {
        declared.validate_for_projection(&projection, input.request, input.relations)?;
        return Err(DagMlError::RuntimeValidation(
            "native training influence manifest does not match runtime-derived evidence"
                .to_string(),
        ));
    }
    // Native HPO is preflighted before provider attestation/materialization so
    // unsupported model or tuning descriptors cannot incur any data cost.
    let native_hpo_descriptor = HpoExecutionContext {
        request: input.request,
        projection: &projection,
        controllers: input.controllers,
        data_provider: input.data_provider,
        relations: input.relations,
        training_influence: &runtime_training_influence,
        selection: &input.request.options.selection,
    }
    .preflight()?;
    let studies = native_hpo_descriptor.as_ref().map(|study| study.schema_version);
    if fold_models == FoldModels::All && studies == Some(3) {
        return Err(DagMlError::RuntimeValidation(
            "the models of the folds cannot be kept when a native study searches the parameters of each fold: keep the models of the refits only".into(),
        ));
    }
    let native_hpo_parent_package_fingerprint = native_hpo_descriptor
        .as_ref()
        .and_then(|descriptor| descriptor.resume_package_json.as_deref())
        .map(PortablePredictorPackage::from_json)
        .transpose()?
        .map(|package| package.package_fingerprint);
    if native_hpo_descriptor.is_some() {
        consume_native_hpo_resume_transport(&mut projection.plan)?;
        projection.validate()?;
        // Removing transport must never change which scientific rows can
        // influence fitting, selection or refitting. Keep the original signed
        // request fingerprint and all data/relation identities unchanged.
        let normalized_influence = TrainingInfluenceManifest::derive_for_projection(
            &projection,
            input.request,
            input.relations,
        )?;
        if normalized_influence != runtime_training_influence {
            return Err(DagMlError::RuntimeValidation(
                "native HPO transport normalization changes training influence".into(),
            ));
        }
    }
    if criteria.iter().map(|one| one.top_k).max().unwrap_or(1).max(input.request.options.selection.requested_rank.unwrap_or(1)) > 1
        && native_hpo_descriptor.is_some()
    {
        return Err(DagMlError::RuntimeValidation(
            "ranked refit requires concrete campaign variants, not a dynamic HPO study".into(),
        ));
    }
    validate_provider_attestations(
        &projection,
        input.request,
        input.data_provider,
        input.relations,
    )?;
    for node_plan in projection.plan.node_plans.values() {
        if input.controllers.get(&node_plan.controller_id).is_none() {
            return Err(DagMlError::RuntimeValidation(format!(
                "native training controller `{}` for node `{}` is not registered",
                node_plan.controller_id, node_plan.node_id
            )));
        }
    }
    let executable_nodes = projection
        .plan
        .node_plans
        .values()
        .filter(|node| !node.supported_phases.is_empty())
        .map(|node| node.node_id.clone())
        .collect::<BTreeSet<_>>();
    if projection.predictor_node_ids != executable_nodes {
        return Err(DagMlError::RuntimeValidation(
            "native training currently requires the predictor closure to equal the executable plan; refusing to persist unrelated nodes"
                .to_string(),
        ));
    }
    if projection.plan.variants.iter().any(|variant| {
        variant
            .choices
            .values()
            .any(|choice| !choice.param_overrides.is_empty())
    }) && !runtime_training_influence
        .entries
        .iter()
        .any(|entry| entry.kind == TrainingInfluenceKind::HpoSelection)
    {
        return Err(DagMlError::RuntimeValidation(
            "selectable parameter overrides require predeclared hpo_selection influence"
                .to_string(),
        ));
    }
    let workers = training_workers(input.request, &projection, &support)?;
    let selection_metric = input.controllers.criterion(&input.request.options.selection.metric)?;
    let ranking = &input.request.options.selection.metric;
    let metric_level = effective_selection_metric_level(input.request)?;
    let selection_output = projection
        .outputs
        .iter()
        .find(|output| output.output_id == input.request.options.selection_output_id)
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "training selection output was not resolved by projection".to_string(),
            )
        })?;
    let selection_output_id = selection_output.output_id.clone();
    let selection_producer = selection_output.node_id.clone();
    let selection_producer_port = selection_output.port_name.clone();
    selection_metric.admit(selection_output.prediction_kind)?;
    let mut kinds = crate::runtime::training_score_kinds(&input.request.graph, &projection.outputs)
        .selecting(&selection_metric);
    for metric in criteria.iter().filter_map(|one| one.metric.as_ref()) {
        metric.admit(selection_output.prediction_kind)?;
        // An HPO study ranks its trials by its own metric alone.
        if native_hpo_descriptor.is_some() {
            continue;
        }
        kinds = kinds.selecting(&input.controllers.criterion(metric)?);
    }
    kinds.measure_targets(&projection.plan, input.data_provider, &selection_producer)?;
    let singleton = native_hpo_descriptor.is_none() && projection.plan.variants.len() == 1;
    let rank = input.request.options.selection.requested_rank.unwrap_or(1);
    let mut retained = crate::cv_refit::RetainedCv::for_rank(rank).by(criteria);
    if each_model {
        retained.keep_each_written_model();
    }
    let mut fold_searches = FoldSearches::new(
        input.request,
        input.relations,
        input.controllers,
        input.data_provider,
        optimizer,
    )?;
    let maker = UnitMaker {
        controllers: input.controllers,
        searcher: fold_searches.as_ref().map(|searches| searches.searcher.clone()),
        run_id: &input.run_id,
        seed: input.request.options.seed,
        limits: &input.request.options.resources,
        kinds: kinds.clone(),
        warm_start_folds: match input.request.options.refit {
            true => warm_start_folds,
            false => BTreeMap::new(),
        },
        fold_models,
        unpredicted: unpredicted.clone(),
    };
    let union = crate::training::training_operator_union_plan(&projection.plan)?;
    let (candidates, models) = union
        .as_ref()
        .map_or((&projection.plan, &[][..]), |(plan, models)| (plan, models.as_slice()));
    let compared = ComparedVariants::of(candidates, models, &selection_producer, &unpredicted)?;
    for criterion in criteria {
        if !criterion.follows(ranking) && !compared.uncompared.is_empty() {
            return Err(DagMlError::RuntimeValidation(
                "the variants do not predict the same rows, so only the metric and the ranking of the selection can compare them: remove `ranking` and `metric` from `refit`".into(),
            ));
        }
    }
    let mut select = |fit: &mut CandidateFit<'_>| {
        select_training_variants(candidates, models, &input.run_id, input.request.options.seed,
            &selection_metric, &selection_producer, selection_producer_port.as_str(), metric_level,
            &mut retained, &compared, |plan, ctx| {
                maker.prepare(ctx);
                let searches = match FoldSearches::applies(plan)? {
                    true => fold_searches.as_mut(),
                    false => None,
                };
                fit(plan, ctx, searches)
            })?
        .ok_or_else(|| DagMlError::RuntimeValidation(
            "native training SELECT received no scored candidate; controllers must emit targets".to_string(),
        ))
    };
    let mut native_hpo_resume_state = None;
    let mut native_fold_hpo_state = None;
    let selection = if let Some(descriptor) = native_hpo_descriptor.as_ref() {
        if support.checkpoint.is_some() || workers > 1 {
            return Err(DagMlError::RuntimeValidation(
                "a native HPO study has one worker and its own resume state: train it without \
                 a run checkpoint and without other workers"
                    .into(),
            ));
        }
        let trial_metric = selection_metric.native();
        let trial_metric = trial_metric.expect("the preflight admits metrics of this library only");
        let hpo_execution = HpoExecutionContext {
            request: input.request,
            projection: &projection,
            controllers: input.controllers,
            data_provider: input.data_provider,
            relations: input.relations,
            training_influence: &runtime_training_influence,
            selection: &input.request.options.selection,
        };
        if descriptor.schema_version == 3 {
            let (plan, selection, state) = hpo_execution.execute_fold_studies(
                descriptor,
                trial_metric,
                &selection_producer,
                &selection_producer_port,
                &input.run_id,
            )?;
            projection.plan = plan;
            native_fold_hpo_state = Some(state);
            selection
        } else {
            let (context, previous_resume_state) = hpo_execution.runtime_context(
                descriptor,
                trial_metric,
                &selection_producer,
                &selection_producer_port,
            )?;
            let mut campaign_context =
                RunContext::new(input.run_id.clone(), Some(input.request.options.seed));
            campaign_context.resource_limits = Some(input.request.options.resources.clone());
            campaign_context.training_score_kinds = kinds.clone();
            let campaign = SequentialScheduler.execute_hpo_campaign(
                &projection.plan,
                input.controllers,
                input.data_provider,
                &campaign_context,
                &context,
            )?;
            let (plan, selection, resume_state) = hpo_execution.selection_from_campaign(
                &context,
                descriptor,
                previous_resume_state,
                campaign,
            )?;
            projection.plan = plan;
            native_hpo_resume_state = Some(resume_state);
            selection
        }
    } else if workers == 1 && support.checkpoint.is_none() {
        let observer = Observer::current();
        let folds = candidates.fold_set.as_ref().map_or(1, |set| set.folds.len());
        if let Some(observer) = &observer {
            observer.plan_folds(candidates.variants.len() * folds);
        }
        let mut reached = 0;
        select(&mut |plan, ctx, searches| {
            ctx.counts_folds = observer.is_some();
            let results = match searches {
                Some(searches) => searches.fit_cv(plan, ctx).inspect(|_| score_one_fold(plan, ctx)),
                None => fit_cv(plan, input.controllers, input.data_provider, ctx),
            };
            ctx.counts_folds = false;
            reached += folds;
            if let Some(observer) = &observer {
                observer.reach_folds(reached);
            }
            results
        })?
    } else {
        let stored = support.checkpoint;
        let stored = stored.map(|file| file.start(&support, input.request)).transpose()?;
        with_units(&maker, (candidates, models), input.data_provider, workers, support.worker, stored.as_ref(), |units| {
            select(&mut |plan, ctx, searches| {
                let results = units.fit_cv(plan, ctx, searches)?;
                score_one_fold(plan, ctx);
                Ok(results)
            })
        })?
    };
    if union.is_none() {
        validate_selection_report_levels(
            &selection.selection.validation_reports,
            &selection_producer,
            &Some(selection_producer_port.clone()),
            metric_level,
        )?;
    }
    let ranked = selection.decision.ranked_candidates.len();
    let mut warnings = input.warnings.clone();
    if let Some(top_k) = criteria.iter().map(|one| one.top_k).find(|top_k| *top_k > ranked.max(1)) {
        warnings.push(format!(
            "`refit` asks for the {top_k} best pipelines, but the cross-validation ranks {ranked}: \
             every ranked pipeline is refitted"
        ));
    }
    if let Some(searches) = &mut fold_searches {
        warnings.append(&mut searches.warnings);
    }
    let folds = projection.plan.fold_set.iter().flat_map(|set| &set.folds);
    let validated = folds.flat_map(|fold| &fold.validation_sample_ids);
    let validated = validated.collect::<BTreeSet<_>>().len();
    let split = input.request.campaign.split_invocation.as_ref();
    let held_out =
        split.is_some_and(|split| split.refit_scope == crate::plan::RefitScope::HoldoutTrain);
    let scales = kinds.further.scales.as_deref();
    let record = SelectionRecord::of(&selection, held_out, scales, |chosen| {
        compared.common_rows(validated, chosen)
    });
    let mut shared = RankedVariants {
        projection,
        union: union.as_ref(),
        training_influence: runtime_training_influence,
        selection,
        selection_metric,
        kinds,
        record,
        metric_level,
        selection_output_id,
        selection_producer,
        singleton,
        native_hpo_descriptor: native_hpo_descriptor.as_ref(),
        native_hpo_parent_package_fingerprint,
        native_hpo_resume_state,
        native_fold_hpo_state,
        fold_models,
        unpredicted,
        compared,
    };
    let mut ranks = Vec::new();
    let mut refits = Vec::new();
    if criteria.len() > 1 || criteria.iter().any(|one| !one.follows(ranking) || one.top_k > 1) || each_model {
        let candidates = &shared.selection.decision.ranked_candidates;
        let rank = |id: &str| candidates.iter().position(|one| one.candidate_id == id);
        for chosen in retained.chosen(ranking, |id| rank(id).is_some())? {
            ranks.extend(rank(&chosen.candidate_id).map(|place| place + 1));
            refits.push(chosen);
        }
    }
    let options = &input.request.options;
    if options.refit && refits.is_empty() {
        let rank = options.selection.requested_rank.unwrap_or(1);
        let selected = shared.selection.decision.ranked_candidates.get(rank - 1);
        refits.extend(selected.map(|selected| crate::cv_refit::ChosenRefit {
            candidate_id: selected.candidate_id.clone(),
            selected_by: RefitCriterion::best(1).score_name(ranking),
        }));
    }
    shared.record.refits = refits
        .into_iter()
        .map(|chosen| {
            Ok(SelectedRefit {
                variant_id: VariantId::new(chosen.candidate_id)?,
                selected_by: score_name(chosen.selected_by, held_out),
            })
        })
        .collect::<Result<_>>()?;
    let requested = input.request.options.selection.requested_rank.unwrap_or(1);
    let taken = match ranks.as_slice() {
        [] => vec![requested],
        ranks => ranks.to_vec(),
    };
    let candidates = &shared.selection.decision.ranked_candidates;
    let taken = taken.iter().filter_map(|rank| candidates.get(rank - 1));
    retained.keep_only(&taken.map(|one| one.candidate_id.as_str()).collect());
    // The first outcome takes the artifacts and the identity of the run, and comes last.
    let first = (!ranks.is_empty()).then(|| ranks.remove(0)).filter(|rank| *rank != 1);
    let mut others = Vec::new();
    for rank in ranks {
        let request = ranked_request(input.request, rank)?;
        let mut artifacts = InMemoryArtifactStore::new();
        let member = TrainingExecutionInput {
            request: &request,
            outcome_id: format!("{}:rank:{rank}", input.outcome_id),
            run_id: input.run_id.clone(),
            bundle_id: BundleId::new(format!("{}:rank:{rank}", input.bundle_id))?,
            controllers: input.controllers,
            data_provider: input.data_provider,
            relations: input.relations,
            training_influence: None,
            artifact_store: &mut artifacts,
            warnings: Vec::new(),
            diagnostics: input.diagnostics.clone(),
        };
        let (outcome, without_refit) =
            complete_rank(member, shared.clone(), &mut retained, &mut fold_searches)?;
        let request = without_refit.unwrap_or(request);
        others.push(RankedTraining { request, outcome, artifacts });
    }
    let first = first.map(|rank| ranked_request(input.request, rank)).transpose()?;
    let request = first.as_ref().unwrap_or(input.request);
    let input = TrainingExecutionInput { request, warnings, ..input };
    let (mut first, _) = complete_rank(input, shared, &mut retained, &mut fold_searches)?;
    first.node_timings.0.append(&mut retained.other_calls());
    Ok((first, others))
}

/// The request of the member of the ranking at `rank`, from 1.
fn ranked_request(request: &TrainingRequest, rank: usize) -> Result<TrainingRequest> {
    let mut request = request.clone();
    request.options.selection.requested_rank = Some(rank);
    request.request_fingerprint = request.compute_fingerprint()?;
    Ok(request)
}

/// The signed member of the ranking, its optional REFIT and its outcome. The request comes back
/// without its refit when that one failed.
fn complete_rank(
    input: TrainingExecutionInput<'_>,
    shared: RankedVariants<'_>,
    retained: &mut crate::cv_refit::RetainedCv,
    fold_searches: &mut Option<FoldSearches<'_>>,
) -> Result<(TrainingOutcome, Option<TrainingRequest>)> {
    let RankedVariants {
        mut projection,
        union,
        training_influence: runtime_training_influence,
        selection,
        selection_metric,
        kinds,
        record,
        metric_level,
        selection_output_id,
        selection_producer,
        singleton,
        native_hpo_descriptor,
        native_hpo_parent_package_fingerprint,
        native_hpo_resume_state,
        native_fold_hpo_state,
        fold_models,
        unpredicted,
        compared,
    } = shared;
    let without_refit = std::cell::OnceCell::new();
    let mut request = input.request;
    projection.request_fingerprint = request.request_fingerprint.clone();
    let requested_rank = request.options.selection.requested_rank;
    let rank = requested_rank.unwrap_or(1);
    let mut decision = selection.decision;
    bind_selection_decision(&mut decision, request, metric_level)?;
    // SELECT has already scored and ranked every concrete variant. Choose the
    // signed one-based member without changing that evidence or its ordering.
    let member = decision.ranked_candidates.get(rank - 1).ok_or_else(|| {
        DagMlError::RuntimeValidation(format!(
            "selection requested_rank {rank} exceeds {} scored variants",
            decision.ranked_candidates.len()
        ))
    })?;
    decision.selected_candidate_id = member.candidate_id.clone();
    decision.selected_score = member.score;
    decision.requested_rank = requested_rank;
    decision.validate()?;
    let selected_variant_id = VariantId::new(decision.selected_candidate_id.clone())?;
    let mut effective_plan = if let Some((union, models)) = union {
        let selected = union
            .variants
            .iter()
            .find(|variant| variant.variant_id == selected_variant_id)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(
                    "selected operator variant is absent from compiler inventory".into(),
                )
            })?;
        let mut pruned = crate::plan::Pruning::operators(union, models).candidate(models, selected)?;
        // Full ranked IDs remain part of the signed replay identity, while the
        // actual executable graph and artifacts contain only selected operators.
        pruned.variants.clone_from(&union.variants);
        for output in &mut projection.outputs {
            let index = projection
                .plan
                .graph_plan
                .graph
                .nodes
                .iter()
                .find(|node| node.id == output.node_id)
                .and_then(|node| node.metadata.get("source_index"))
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation("operator output source index is absent".into())
                })?;
            let node = source_output_node(&pruned, index)?;
            output.port_name = crate::training::terminal_port(node, &output.port_name).to_string();
            output.node_id = node.id.clone();
        }
        pruned.validate()?;
        pruned
    } else {
        materialize_selected_variant(projection.plan, &selected_variant_id)?
    };
    // Keep the original union variants for replay/identity while pinning every
    // retained execution through RunContext.variant_id.
    let selected_variant = effective_plan
        .variants
        .iter()
        .find(|variant| variant.variant_id == selected_variant_id)
        .cloned()
        .ok_or_else(|| {
            DagMlError::RuntimeValidation(
                "selected variant disappeared while materializing the plan".to_string(),
            )
        })?;
    let mut warnings = input.warnings;
    let nodes = effective_plan.node_plans.keys();
    warnings.extend(nodes.filter_map(|node| unpredicted.warning(node)));
    let mut diagnostics = input.diagnostics;
    let nodes = effective_plan.node_plans.keys();
    let missing = nodes.flat_map(|node| unpredicted.rows(node));
    let missing = missing.collect::<BTreeSet<_>>().len();
    if missing > 0 {
        let key = crate::dsl::UNPREDICTED_ROWS.to_string();
        diagnostics.insert(key, serde_json::json!(missing));
    }
    let uncompared = compared.uncompared(&selected_variant_id);
    if !uncompared.is_empty() {
        let key = crate::common_rows::UNCOMPARED_ROWS.to_string();
        diagnostics.insert(key, serde_json::json!(uncompared));
    }
    // A variant that wins a comparison keeps its scores when its refit fails.
    let compares = request.options.refit && decision.ranked_candidates.len() > 1;
    let without_refit_params = compares.then(|| effective_plan.clone());
    let mut fold_searches = match fold_searches {
        Some(searches) => {
            let refit = request.options.refit;
            let done = searches.select(&mut effective_plan, &selected_variant, refit)?;
            warnings.append(&mut searches.warnings);
            done
        }
        None => Vec::new(),
    };
    if request.options.refit {
        crate::dsl::apply_refit_params(&mut effective_plan)?;
    }
    effective_plan.validate()?;

    let (mut selected_ctx, mut fit_cv_results) = if native_hpo_descriptor.is_none() {
        retained.take(&selected_variant_id)?
    } else {
        let mut ctx = RunContext::new(input.run_id.clone(), Some(request.options.seed));
        ctx.resource_limits = Some(request.options.resources.clone());
        ctx.training_score_kinds = kinds;
        ctx.variant_id = Some(selected_variant_id.clone());
        ctx.warm_start_folds = crate::dsl::warm_start_folds(&effective_plan)?;
        ctx.fold_models = fold_models;
        let results = if let Some(state) = &native_fold_hpo_state {
            SequentialScheduler.execute_fold_hpo_fit_cv(
                &effective_plan,
                state,
                input.controllers,
                input.data_provider,
                &mut ctx,
            )?
        } else {
            fit_cv(
                &effective_plan,
                input.controllers,
                input.data_provider,
                &mut ctx,
            )?
        };
        ctx.collect_cross_fold_validation_scores_for_target(
            &effective_plan,
            &selection_metric,
            Some(&selection_producer),
        )?;
        (ctx, results)
    };
    validate_selected_rerun_reports(
        &selection.selection.validation_reports,
        &selected_ctx.score_collector,
        &selected_variant_id,
        &selected_ctx.training_score_kinds,
    )?;

    let oof_caches = |effective_plan: &ExecutionPlan, selected_ctx: &RunContext, request: &TrainingRequest| -> Result<_> {
        let prediction_requirements = build_oof_prediction_requirements(
        effective_plan,
        selected_ctx.prediction_store.blocks(),
        selected_ctx.aggregated_prediction_store.blocks(),
    )?;
    let retain_caches =
        request.options.artifacts.prediction_caches == PredictionCacheRetention::Retain;
    let (prediction_caches, portable_prediction_caches) = if retain_caches {
        let mut records = build_oof_prediction_cache_records(
            &prediction_requirements,
            selected_ctx.prediction_store.blocks(),
            selected_ctx.aggregated_prediction_store.blocks(),
        )?;
        let mut payloads = build_oof_prediction_cache_payloads(
            &prediction_requirements,
            selected_ctx.prediction_store.blocks(),
            selected_ctx.aggregated_prediction_store.blocks(),
        )?;
        attach_oof_prediction_cache_namespaces(
            effective_plan,
            &request.data_identities,
            &selected_variant_id,
            request.options.seed,
            &prediction_requirements,
            (&mut records, &mut payloads),
            native_fold_hpo_state.as_ref(),
        )?;
        (
            records,
            Some(BundlePredictionCachePayloadSet {
                bundle_id: input.bundle_id.clone(),
                schema_version: PREDICTION_CACHE_PAYLOAD_SCHEMA_VERSION,
                caches: payloads,
            }),
        )
    } else {
        (Vec::new(), None)
    };
        Ok((prediction_requirements, prediction_caches, portable_prediction_caches))
    };
    let (mut prediction_requirements, mut prediction_caches, mut portable_prediction_caches) =
        oof_caches(&effective_plan, &selected_ctx, request)?;

    let mut staged_artifact_store = InMemoryArtifactStore::new();
    let mut refit_results = Vec::new();
    if request.options.refit {
        let before = compares.then(|| selected_ctx.clone());
        let refitted = SequentialScheduler
            .execute_campaign_phase_with_data_provider_and_artifact_store(
                &effective_plan,
                input.controllers,
                input.data_provider,
                &mut staged_artifact_store,
                &mut selected_ctx,
                Phase::Refit,
            );
        match (refitted, before, without_refit_params) {
            (Ok(results), ..) => refit_results = results,
            (Err(DagMlError::OperatorFailure { message, .. }), Some(before), Some(plan)) => {
                let models = union.map_or(&[][..], |(_, models)| models.as_slice());
                let choices = crate::runtime::describe_variant(&selected_variant, &plan, models);
                warnings.push(format!(
                    "The variant {choices} has no final model, because its refit on all the training rows failed: {message}. \
                     Its cross-validation is kept"
                ));
                diagnostics.insert(crate::cv_refit::REFIT_FAILURE.into(), message.into());
                let mut without = request.clone();
                without.options.refit = false;
                without.options.refit_strategy = None;
                without.request_fingerprint = without.compute_fingerprint()?;
                request = without_refit.get_or_init(|| without);
                selected_ctx = before;
                effective_plan = plan;
                fold_searches.retain(|search| search.fold_id.is_some());
                staged_artifact_store = InMemoryArtifactStore::new();
                (prediction_requirements, prediction_caches, portable_prediction_caches) =
                    oof_caches(&effective_plan, &selected_ctx, request)?;
            }
            (Err(error), ..) => return Err(error),
        }
    }
    let results = fit_cv_results.iter_mut().chain(&mut refit_results);
    let tested = selected_ctx.leave_out_failed_rows(&effective_plan, results)?;
    // SELECT owns the validation reports across all candidates. The selected
    // run owns the actual REFIT final/test reports; attach those only after
    // REFIT has executed so the outcome retains the same scored partitions as
    // a normal native CV+refit campaign. Native HPO has a strict terminal-OOF
    // score contract and keeps its existing validation-only ScoreSet.
    let mut reports = selection.selection.validation_reports;
    if native_hpo_descriptor.is_none() {
        selected_ctx.collect_cross_fold_train_scores(&selection_metric)?;
        selected_ctx.collect_cross_fold_test_scores(&selection_metric)?;
        reports.extend(
            selected_ctx
                .score_collector
                .iter()
                .filter(|report| report.partition != PredictionPartition::Validation)
                .cloned()
                .map(|mut report| {
                    crate::runtime::retain_metric_families(
                        &selected_ctx.training_score_kinds,
                        std::slice::from_mut(&mut report),
                    );
                    report
                }),
        );
    }
    let mut measured = selection.selection.measured;
    measured.retain(|variant| variant.predictions.variant_id != selected_variant_id);
    for variant in &mut measured {
        reports.append(&mut variant.reports);
    }
    let score_set = ScoreSet {
        schema_version: SCORE_SET_SCHEMA_VERSION,
        plan_id: effective_plan.id.clone(),
        selection_metric: Some(selection_metric.name().to_string()),
        reports,
        failed_variants: selection.selection.failed.variants,
    };
    score_set.validate()?;
    warnings.extend(selection.selection.failed.warning);

    let mut artifacts = staged_artifact_store.refit_artifacts();
    // Without a refit, no stack answers for new rows with the models that it reads.
    let fold_models = match fold_models {
        FoldModels::Kept if !request.options.refit => FoldModels::Dropped,
        fold_models => fold_models,
    };
    let kept = folds_to_keep(
        &effective_plan,
        fold_models,
        &score_set.reports,
        &selected_variant_id,
    )?;
    let of_folds = fold_artifact_records(
        &effective_plan,
        &kept,
        &selected_variant_id,
        &fit_cv_results,
        &artifacts,
        &prediction_requirements,
    )?;
    artifacts.extend(of_folds);
    let mut execution_bundle = crate::bundle::stage_execution_bundle(
        input.bundle_id.clone(),
        &effective_plan,
        Some(selected_variant_id.clone()),
        BTreeMap::from([(request.options.selection.id.clone(), decision)]),
        artifacts,
        prediction_requirements,
        prediction_caches,
    )?;
    {
        execution_bundle.native_hpo_resume_state = native_hpo_resume_state.clone();
        // The final sealed bundle retains the exact validated parent's
        // identity without nesting its bytes in the normalized campaign.
        if let Some(parent) = native_hpo_parent_package_fingerprint {
            execution_bundle.metadata.insert(
                "native_hpo_resumed_from_package_fingerprint".into(),
                serde_json::Value::String(parent),
            );
        }
    }
    execution_bundle.native_fold_hpo_state = native_fold_hpo_state.clone();
    let params = fold_model_params(&effective_plan, &kept, &selected_variant_id, &fold_searches)?;
    if !params.is_empty() {
        let params = serde_json::to_value(params)?;
        execution_bundle.metadata.insert(FOLD_PARAMS.into(), params);
    }
    if fold_models == FoldModels::All {
        execution_bundle.name_all_fold_models(&selected_ctx.fold_weights)?;
    }
    if request.options.refit || fold_models == FoldModels::All {
        let choices = stack_choices(&effective_plan, &selected_ctx, &kept, &selected_variant_id);
        if !choices.is_empty() {
            let choices = serde_json::to_value(choices)?;
            execution_bundle.metadata.insert(STACK_CHOICES.into(), choices);
        }
    }
    let residual_gates = selected_ctx.residual_gate_records();
    if !residual_gates.is_empty() {
        execution_bundle.metadata.insert(
            "residual_gates".into(),
            serde_json::to_value(residual_gates)?,
        );
    }
    if !execution_bundle.prediction_caches.is_empty() {
        execution_bundle.metadata.insert(
            "oof_cache_namespace_seed".into(),
            serde_json::json!(request.options.seed),
        );
    }
    // RAW is a generic portable-artifact contract.
    // Host controllers (including WASM) must transfer these payloads before
    // the bundle's mandatory exact-coverage/hash validation.
    for record in &execution_bundle.refit_artifacts {
        if record.artifact.backend == Some(crate::runtime::ArtifactBackend::Raw) {
            let controller = input
                .controllers
                .get(&record.controller_id)
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "missing controller `{}` for RAW artifact export",
                        record.controller_id
                    ))
                })?;
            let bytes = controller
                .export_artifact_payload(&record.artifact.id)?
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "controller did not export durable RAW payload `{}`",
                        record.artifact.id
                    ))
                })?;
            execution_bundle
                .raw_artifact_payloads
                .insert(record.artifact.id.clone(), bytes);
        }
    }
    execution_bundle.scores = Some(score_set.clone());
    execution_bundle.validate_against_plan(&effective_plan)?;
    if let Some(caches) = &portable_prediction_caches {
        caches.validate_against_bundle(&execution_bundle)?;
    }

    let outputs = bind_training_outputs(
        &projection.outputs,
        request,
        &effective_plan,
        &fit_cv_results,
        &refit_results,
        &selected_ctx,
        input.data_provider,
    )?;
    let mut lineage = selected_ctx
        .lineage
        .records()
        .filter(|record| projection.predictor_node_ids.contains(&record.node_id))
        .cloned()
        .collect::<Vec<_>>();
    for record in &mut lineage {
        record.input_lineage.sort();
        if record.phase == Phase::FitCv {
            let states = &execution_bundle.refit_artifacts;
            // The fit of a fold names the states that the bundle has.
            record
                .artifact_refs
                .retain(|artifact| states.iter().any(|state| state.artifact == *artifact));
        }
        record
            .artifact_refs
            .sort_by(|left, right| left.id.cmp(&right.id));
    }
    lineage.sort_by(|left, right| left.record_id.cmp(&right.record_id));

    let effective_plan_fingerprint =
        signature(&effective_plan, &[], "training outcome effective plan")?;
    let parameter_patches =
        merge_training_parameter_patches(&request.parameter_patches, &selected_variant)?;
    // Derive the honest replayable phases from the *full effective predictor
    // closure* and the artifacts/caches actually retained by this run, never
    // from the refit flag alone. `derive_replayable_phases` is the single shared
    // helper that standalone validation re-runs, so construction cannot advertise
    // a capability the closure and retained state do not support.
    let predictor_closure_nodes = predictor_closure(
        &effective_plan,
        outputs.iter().map(|output| output.binding.node_id.clone()),
    )?;
    let refit_outcome = TrainingRefitOutcome {
        requested: request.options.refit,
        status: if request.options.refit {
            TrainingRefitStatus::Completed
        } else {
            TrainingRefitStatus::Skipped
        },
        strategy: request.options.refit_strategy,
    };
    let replayable_phases = derive_replayable_phases(
        &effective_plan,
        &predictor_closure_nodes,
        &refit_outcome,
        &execution_bundle,
        portable_prediction_caches.as_ref(),
    )?;
    // Native HPO persists only the terminal OOF report for each completed
    // trial. The selected rerun may also compute weighted averages, but those
    // are not part of that signed terminal score transcript. Expose only OOF
    // blocks with an exact selected-variant score report in the outcome.
    let oof_averages = selected_ctx
        .oof_average_blocks
        .iter()
        .filter(|average| {
            native_hpo_descriptor.is_none()
                || score_set.reports.iter().any(|report| {
                    report.variant_id.as_ref() == Some(&selected_variant_id)
                        && report.producer_node == average.predictions.producer_node
                        && report.producer_port == average.predictions.producer_port
                        && report.partition == average.predictions.partition
                        && report.fold_id == average.predictions.fold_id
                        && report.level == average.predictions.level
                })
        })
        .cloned()
        .collect();
    let variant_oof_averages = selection
        .selection
        .variant_validation_predictions
        .iter()
        .filter(|variant| variant.variant_id != selected_variant_id)
        .filter_map(|variant| {
            let oof_averages = variant
                .oof_averages
                .iter()
                .filter(|average| {
                    native_hpo_descriptor.is_none()
                        || score_set.reports.iter().any(|report| {
                            report.variant_id.as_ref() == Some(&variant.variant_id)
                                && report.producer_node == average.predictions.producer_node
                                && report.producer_port == average.predictions.producer_port
                                && report.partition == average.predictions.partition
                                && report.fold_id == average.predictions.fold_id
                                && report.level == average.predictions.level
                        })
                })
                .cloned()
                .collect::<Vec<_>>();
            (!oof_averages.is_empty()).then(|| VariantOofAverages {
                variant_id: variant.variant_id.clone(),
                oof_averages,
            })
        })
        .collect();
    warnings.extend(crate::fold_rules::fold_warning(&effective_plan.campaign)?);
    let split = effective_plan.campaign.split_invocation.as_ref();
    let split = split.filter(|split| split.refit_scope == crate::plan::RefitScope::FoldRows);
    if let Some(folds) = split.and_then(|split| split.fold_set.as_ref()) {
        let declared = folds.sample_ids.len();
        let left_out = declared - folds.used_sample_ids().len();
        warnings.push(format!("{left_out} of {declared} training rows are in no fold, so the final model does not learn from them either"));
    }
    let failed = &selected_ctx.rows_without_prediction;
    if !failed.is_empty() {
        let shown = failed.iter().take(FAILED_ROWS_SHOWN);
        let mut shown = Vec::from_iter(shown.map(|(row, why)| format!("{row} ({why})")));
        if failed.len() > shown.len() {
            shown.push(format!("and {} more", failed.len() - shown.len()));
        }
        warnings.push(format!("{} of {tested} test rows have no prediction and are left out of the test scores, because a step cannot compute them: {}", failed.len(), shown.join(", ")));
    }
    warnings.sort();
    warnings.dedup();
    let holdout = effective_plan
        .campaign
        .split_invocation
        .as_ref()
        .filter(|split| split.refit_scope == crate::plan::RefitScope::HoldoutTrain)
        .map(|split| HoldoutEvaluation {
            fold_id: effective_plan.fold_set.as_ref().expect("validated holdout fold set").folds
                [0]
            .fold_id
            .clone(),
            independent_test: singleton && !effective_plan.chosen_by_score(),
            split_method_id: split
                .split_record
                .as_ref()
                .and_then(|record| record.method_id.clone()),
        });
    let mut outcome = TrainingOutcome {
        schema_version: TRAINING_OUTCOME_SCHEMA_VERSION,
        outcome_id: input.outcome_id,
        run_id: input.run_id,
        training_request_fingerprint: request.request_fingerprint.clone(),
        data_identities: request
            .data_identities
            .iter()
            .filter(|identity| {
                execution_bundle
                    .data_requirements
                    .iter()
                    .any(|requirement| requirement.key() == identity.requirement_key)
            })
            .cloned()
            .collect(),
        selection_output_id,
        effective_plan,
        effective_plan_fingerprint,
        selected_variant_id,
        selected_variant_fingerprint: selected_variant.fingerprint,
        parameter_patches,
        refit: refit_outcome,
        score_set,
        oof_averages,
        variant_oof_averages,
        ensemble_averages: selected_ctx
            .train_ensemble_blocks
            .iter()
            .chain(selected_ctx.test_ensemble_blocks.iter())
            .cloned()
            .collect(),
        outputs,
        lineage,
        portable_prediction_caches,
        training_influence: runtime_training_influence,
        execution_bundle,
        conformal_calibration: None,
        conformal_calibration_replay: None,
        native_hpo_resume_state,
        native_fold_hpo_state,
        replayable_phases,
        warnings,
        test_rows_without_prediction: selected_ctx.rows_without_prediction.clone(),
        diagnostics,
        node_timings: NodeTimings(selected_ctx.node_timings.clone()),
        variant_records: selection.selection.variant_records,
        fold_searches,
        fold_predictions: FoldPredictions::default(),
        selection: None,
        holdout,
        outcome_fingerprint: zero_fingerprint(),
    };
    let weights = measured
        .iter()
        .map(|variant| (&variant.predictions.variant_id, &variant.fold_weights));
    let selected = (&outcome.selected_variant_id, &selected_ctx.fold_weights);
    let mut weights = weights.chain([selected]).collect::<BTreeMap<_, _>>();
    weights.retain(|_, weights| !weights.is_empty());
    if !weights.is_empty() {
        let weights = serde_json::to_value(&weights)?;
        let key = crate::metrics::FOLD_WEIGHTS.to_string();
        outcome.diagnostics.insert(key, weights);
    }
    outcome.validate_structure()?;
    let selected = &outcome.selected_variant_id;
    let mut fold_predictions = selection.selection.variant_validation_predictions;
    fold_predictions.retain(|variant| variant.variant_id != *selected);
    fold_predictions.extend(measured.into_iter().map(|variant| variant.predictions));
    fold_predictions.push(capture_scored_predictions(
        selected,
        None,
        &selected_ctx,
        |_| true,
    ));
    outcome.fold_predictions = FoldPredictions(fold_predictions);
    outcome.selection = Some(record);
    *input.artifact_store = staged_artifact_store;
    Ok((outcome, without_refit.into_inner()))
}


fn zero_fingerprint() -> String {
    "0".repeat(64)
}
