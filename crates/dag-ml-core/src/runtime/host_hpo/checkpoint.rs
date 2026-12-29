fn host_hpo_objective_fingerprint(request: &HostHpoSearchRequest) -> Result<String> {
    let mut value = serde_json::to_value(request)?;
    let object = value.as_object_mut().expect("request is an object");
    object.remove("trial_budget");
    if let Some(serde_json::Value::Object(descriptor)) = object.get_mut("optimizer_descriptor") {
        for key in ["n_trials", "trial_budget", "resume", "storage"] {
            descriptor.remove(key);
        }
    }
    // With serde_json/preserve_order, Map::remove swaps the last entry into
    // the removed slot. Resume-only keys must not reorder the scientific
    // objective or change its identity. Preserve the canonical object order
    // of the historical BTreeMap-backed Python binding, including nested maps.
    value.sort_all_objects();
    stable_json_fingerprint(&value)
}

/// Verify a resume checkpoint against the exact plan, request and data
/// envelope before a host invokes any external data-view recheck callback.
pub fn prepare_host_hpo_checkpoint(
    plan: &ExecutionPlan,
    request: &HostHpoSearchRequest,
    options: &HostHpoResumeOptions,
) -> Result<HostHpoCheckpoint> {
    request.validate_parameter_bindings(plan)?;
    if options.data_fingerprint.trim().is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "durable host HPO requires a data fingerprint".into(),
        ));
    }
    let binding = HostHpoCheckpointBinding {
        objective_fingerprint: host_hpo_objective_fingerprint(request)?,
        graph_fingerprint: plan.graph_fingerprint.clone(),
        controller_fingerprint: plan.controller_fingerprint.clone(),
        campaign_fingerprint: stable_json_fingerprint(&plan.campaign)?,
        fold_set_fingerprint: stable_json_fingerprint(&plan.fold_set)?,
        data_fingerprint: options.data_fingerprint.clone(),
        structural_catalogue_fingerprint: request
            .structural_catalogue
            .as_ref()
            .map(|catalogue| catalogue.catalogue_fingerprint.clone()),
    };
    let mut checkpoint = options.checkpoint.clone().unwrap_or(HostHpoCheckpoint {
        schema_version: 1,
        binding: binding.clone(),
        trials: Vec::new(),
        fingerprint: String::new(),
    });
    if options.checkpoint.is_none() {
        checkpoint.seal()?;
    }
    if checkpoint.schema_version != 1 || checkpoint.binding != binding {
        let known = &checkpoint.binding;
        let same_folds = known.fold_set_fingerprint == binding.fold_set_fingerprint;
        let same_structures =
            known.structural_catalogue_fingerprint == binding.structural_catalogue_fingerprint;
        // The campaign has the folds too.
        let same_recipe = known.graph_fingerprint == binding.graph_fingerprint
            && known.controller_fingerprint == binding.controller_fingerprint
            && same_structures
            && (known.campaign_fingerprint == binding.campaign_fingerprint || !same_folds);
        // The objective has the structures too.
        let same_options =
            known.objective_fingerprint == binding.objective_fingerprint || !same_structures;
        let same_data = known.data_fingerprint == binding.data_fingerprint;
        let differs = [
            (same_options, "other options of the search (its space, its fixed parameters, its metric or its sampler)"),
            (same_recipe, "another recipe (its steps, their parameters, its random state or the data that these name)"),
            (same_data, "other data"),
            (same_folds, "other folds"),
        ];
        let differs = differs.iter().filter(|(same, _)| !same);
        let differs = differs.map(|(_, what)| *what).collect::<Vec<_>>();
        return Err(DagMlError::RuntimeValidation(format!(
            "the finished trials belong to another search: {}. Start a new search, or continue with what the first one had; only the number of trials can change (host HPO checkpoint objective/graph/controller/data/fold binding mismatch)",
            differs.join(", ")
        )));
    }
    let expected = checkpoint.fingerprint.clone();
    checkpoint.seal()?;
    if checkpoint.fingerprint != expected {
        return Err(DagMlError::RuntimeValidation(
            "host HPO checkpoint integrity fingerprint mismatch".into(),
        ));
    }
    if checkpoint.trials.len() > request.trial_budget as usize {
        return Err(DagMlError::RuntimeValidation(
            "host HPO total budget is smaller than checkpoint terminal history".into(),
        ));
    }
    for (index, trial) in checkpoint.trials.iter().enumerate() {
        if trial.trial_index() as usize != index {
            return Err(DagMlError::RuntimeValidation(
                "host HPO checkpoint trial indices must be unique and contiguous".into(),
            ));
        }
        let interrupted_without_params = matches!(trial, HostHpoTerminalTrial::Failed {
            params, error, ..
        } if params.is_empty() && error == "interrupted_before_native_evaluation");
        let (params, variant_id) = match trial {
            HostHpoTerminalTrial::Complete { evidence } => {
                host_hpo_candidate(plan, request, evidence, &binding.objective_fingerprint)?;
                (&evidence.params, &evidence.variant_id)
            }
            HostHpoTerminalTrial::Pruned { evidence } => {
                let target_node = match &request.structural_catalogue {
                    Some(catalogue) => &catalogue.recipe(&evidence.params)?.target_node,
                    None => &request.target_node,
                };
                evidence.scores.validate()?;
                // An operator can end its trial before the score of a fold.
                if evidence.scores.plan_id != plan.id
                    || evidence.intermediate_scores.len()
                        > plan
                            .fold_set
                            .as_ref()
                            .expect("validated FoldSet")
                            .folds
                            .len()
                    || evidence
                        .intermediate_scores
                        .iter()
                        .any(|value| !value.is_finite())
                    || evidence.scores.reports.iter().any(|report| {
                        report
                            .variant_id
                            .as_ref()
                            .is_some_and(|id| id != &evidence.variant_id)
                    })
                {
                    return Err(DagMlError::RuntimeValidation(
                        "host HPO checkpoint pruned trial has invalid native intermediate evidence"
                            .into(),
                    ));
                }
                for (fold, recorded) in plan
                    .fold_set
                    .as_ref()
                    .expect("validated FoldSet")
                    .folds
                    .iter()
                    .zip(&evidence.intermediate_scores)
                {
                    let reports = evidence
                        .scores
                        .reports
                        .iter()
                        .filter(|report| {
                            report.producer_node == *target_node
                                && report_matches_statistical_policy(report, plan)
                                && report.partition == PredictionPartition::Validation
                                && report.fold_id.as_ref() == Some(&fold.fold_id)
                        })
                        .collect::<Vec<_>>();
                    let [report] = reports.as_slice() else {
                        return Err(DagMlError::RuntimeValidation(
                            "host HPO pruned checkpoint lacks one native score per observed fold"
                                .into(),
                        ));
                    };
                    if host_hpo_metric(report, request.objective_name())? != *recorded {
                        return Err(DagMlError::RuntimeValidation(
                            "host HPO pruned checkpoint intermediate differs from native score"
                                .into(),
                        ));
                    }
                }
                (&evidence.params, &evidence.variant_id)
            }
            HostHpoTerminalTrial::Failed {
                params,
                variant_id,
                error,
                ..
            } => {
                if error.trim().is_empty() {
                    return Err(DagMlError::RuntimeValidation(
                        "host HPO failed trial requires error evidence".into(),
                    ));
                }
                (params, variant_id)
            }
        };
        if (params.is_empty() && !interrupted_without_params)
            || params.keys().any(|key| key.trim().is_empty())
            || variant_id.as_str() != format!("host_hpo:trial:{index:010}")
        {
            return Err(DagMlError::RuntimeValidation(
                "host HPO checkpoint has invalid parameter/variant identity".into(),
            ));
        }
        if !interrupted_without_params {
            request.parameter_overrides(params)?;
        }
    }
    Ok(checkpoint)
}

pub(super) fn host_hpo_candidate(
    plan: &ExecutionPlan,
    request: &HostHpoSearchRequest,
    trial: &HostHpoTrialEvidence,
    objective: &str,
) -> Result<crate::selection::CandidateScore> {
    if trial.trial_index >= request.trial_budget
        || trial.variant_id.as_str() != format!("host_hpo:trial:{:010}", trial.trial_index)
    {
        return Err(DagMlError::RuntimeValidation(
            "host HPO trial/variant identity mismatch".into(),
        ));
    }
    trial.scores.validate()?;
    if trial.scores.plan_id != plan.id
        || trial.scores.reports.iter().any(|report| {
            report
                .variant_id
                .as_ref()
                .is_some_and(|id| id != &trial.variant_id)
        })
    {
        return Err(DagMlError::RuntimeValidation(
            "host HPO checkpoint score plan/variant mismatch".into(),
        ));
    }
    let structural;
    let candidate_plan = if request.structural_catalogue.is_some() {
        structural = host_hpo_candidate_plan(
            plan, request, trial.trial_index, &trial.params, objective, None,
        )?;
        let candidate_plan = &structural;
        let target = request.target_for_plan(candidate_plan)?;
        let mut producers = BTreeSet::from([target.clone()]);
        // The models that the scored one reads keep their scores as evidence.
        // host_hpo_score still requires those of the scored model.
        loop {
            let before = producers.len();
            for edge in &candidate_plan.graph_plan.graph.edges {
                if producers.contains(&edge.target.node_id)
                    && candidate_plan.node_plans.contains_key(&edge.source.node_id)
                {
                    producers.insert(edge.source.node_id.clone());
                }
            }
            if producers.len() == before {
                break;
            }
        }
        producers.retain(|id| {
            candidate_plan.node_plans.get(id).is_some_and(|node| {
                node.kind == NodeKind::Model
                    && node
                        .controller_capabilities
                        .contains(&ControllerCapability::EmitsPredictions)
            })
        });
        if trial
            .scores
            .reports
            .iter()
            .any(|report| !producers.contains(&report.producer_node))
        {
            return Err(DagMlError::RuntimeValidation(
                "structural HPO score producer is outside selected recipe".into(),
            ));
        }
        candidate_plan
    } else {
        plan
    };
    let (score, fold_scores, candidate) =
        host_hpo_score(candidate_plan, request, &trial.variant_id, &trial.scores)?;
    if !trial.score.is_finite()
        || score != trial.score
        || fold_scores != trial.objective_fold_scores
    {
        return Err(DagMlError::RuntimeValidation(
            "host HPO checkpoint scalar/fold scores differ from native reports".into(),
        ));
    }
    Ok(candidate)
}
