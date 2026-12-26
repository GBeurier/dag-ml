/// A request of one fold is ranked on the validation rows of that fold,
/// whichever rows the refit uses.
fn score_one_fold(plan: &ExecutionPlan, ctx: &mut RunContext) {
    let folds = plan.fold_set.as_ref();
    ctx.holdout_scoring |= folds.is_some_and(|set| set.folds.len() == 1);
}

/// The worker threads of the cross-validation.
fn training_workers(
    request: &TrainingRequest,
    projection: &TrainingContractProjection,
    support: &TrainingSupport<'_>,
) -> Result<usize> {
    if let Some(workers) = support.workers {
        let options = TrainingSchedulerOptions {
            kind: TrainingSchedulerKind::Parallel,
            backend: (workers > 1).then_some(TrainingSchedulerBackend::Threads),
            workers: request.options.scheduler.workers,
        };
        crate::training::validate_scheduler_capabilities(
            &options,
            &projection.plan,
            &projection.predictor_node_ids,
        )?;
        return Ok(workers.max(1));
    }
    let options = &request.options.scheduler;
    if options.backend == Some(TrainingSchedulerBackend::Processes) {
        return Err(DagMlError::RuntimeValidation(
            "native training has no processes scheduler backend: use threads, where a host \
             gives each worker its own process"
                .to_string(),
        ));
    }
    usize::try_from(options.workers).map_err(|_| {
        DagMlError::RuntimeValidation(
            "training scheduler worker count does not fit usize".to_string(),
        )
    })
}

fn fit_cv(
    plan: &ExecutionPlan,
    controllers: &RuntimeControllerRegistry,
    data_provider: &dyn RuntimeDataProvider,
    ctx: &mut RunContext,
) -> Result<Vec<NodeResult>> {
    // Register target/group aggregation before executing the folds.  The runtime applies this
    // only after the raw sample OOF rows have been reassembled, so an aggregate unit is never
    // accidentally reduced one fold at a time.
    ctx.configure_global_oof_aggregation(plan, data_provider)?;
    let results = SequentialScheduler.execute_campaign_phase_with_data_provider(
        plan,
        controllers,
        data_provider,
        ctx,
        Phase::FitCv,
    )?;
    score_one_fold(plan, ctx);
    Ok(results)
}
