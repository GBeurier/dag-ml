//! The parts of a cross-validation that can be computed in any order.
//!
//! A unit is one fold of one candidate, or a whole candidate when its folds share
//! predictions, as those of a stack do. A worker, or the thread of the run itself,
//! computes a unit in a context of its own and keeps the results of its controller calls.
//! The thread of the run then executes the plan in its usual order and takes these results
//! instead of calling the controllers. So the number of workers, and a stop between two
//! units, change nothing in the scores, the ranking or the lineage.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::run_checkpoint::CheckpointRun;
use super::*;

/// Prepares one worker thread, then calls the function that works until the end.
pub type WorkerSetup<'a> = dyn Fn(&mut dyn FnMut()) -> Result<()> + Sync + 'a;

/// What a host gives to a training beside its data and its controllers.
#[derive(Clone, Copy, Default)]
pub struct TrainingSupport<'a> {
    /// Threads that compute the folds. They are no part of the signed request, because they
    /// change nothing in its outcome. Absent: those of the scheduler of the request.
    pub workers: Option<usize>,
    /// Keeps the finished folds, and has those of an earlier run that was stopped.
    pub checkpoint: Option<&'a RunCheckpoint>,
    /// The name of this training among those that share the checkpoint.
    pub place: &'a str,
    /// Versions of the libraries of the host that compute. A training does not go on from a
    /// checkpoint with others, because the scores could differ.
    pub versions: Option<&'a BTreeMap<String, String>>,
    /// Called on each worker thread. Without it the workers use the controllers as they are.
    pub worker: Option<&'a WorkerSetup<'a>>,
}

/// One controller call, in the order of its unit.
#[derive(Debug)]
pub(crate) struct UnitCall {
    pub(crate) node_id: NodeId,
    pub(crate) result: Result<NodeResult>,
    pub(crate) elapsed: Option<Duration>,
}

#[derive(Debug, Default)]
pub(crate) struct KnownCalls {
    calls: VecDeque<UnitCall>,
    /// The error of a unit that ended without an error of its last call.
    error: Option<DagMlError>,
}

/// Where the results of the controller calls of a [`RunContext`] come from.
#[derive(Clone, Debug, Default)]
pub(crate) enum Calls {
    #[default]
    Live,
    /// The controllers compute them, for the unit that keeps them.
    Kept(Arc<Mutex<Vec<UnitCall>>>),
    /// The units computed them before.
    Known(Arc<Mutex<KnownCalls>>),
}

/// The notes of the controllers: see [`RuntimeController::take_notes`].
pub(crate) type Notes = Vec<(ControllerId, serde_json::Value)>;

thread_local! {
    /// The notes of the unit that this thread computes.
    static NOTES: RefCell<Option<Notes>> = const { RefCell::new(None) };
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Calls {
    /// The result of `task`, with the time that its controller took.
    pub(crate) fn call(
        &self,
        task: &NodeTask,
        controller: &dyn RuntimeController,
        invoke: impl FnOnce() -> Result<NodeResult>,
    ) -> Result<(Result<NodeResult>, Option<Duration>)> {
        let node_id = &task.node_plan.node_id;
        if let Self::Known(known) = self {
            let mut known = lock(known);
            return match known.calls.pop_front() {
                Some(call) if &call.node_id == node_id => Ok((call.result, call.elapsed)),
                Some(call) => Err(DagMlError::RuntimeValidation(format!(
                    "the finished fold has a result of node `{}` where the plan runs `{node_id}`",
                    call.node_id
                ))),
                None => Err(known.error.take().unwrap_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "the finished fold has no result of node `{node_id}`"
                    ))
                })),
            };
        }
        let clock = CallClock::start();
        let result = invoke();
        let elapsed = clock.elapsed();
        if let Some(notes) = controller.take_notes()? {
            let id = controller.controller_id();
            let kept = NOTES.with(|unit| match unit.borrow_mut().as_mut() {
                Some(unit) => {
                    unit.push((id.clone(), notes.clone()));
                    true
                }
                None => false,
            });
            if !kept {
                controller.record_notes(notes)?;
            }
        }
        let Self::Kept(calls) = self else {
            return Ok((result, elapsed));
        };
        let (result, kept) = match result {
            Ok(result) => (Ok(result.clone()), Ok(result)),
            // The caller only learns that the call failed: the error is that of the unit.
            Err(error) => (
                Err(DagMlError::RuntimeValidation(error.to_string())),
                Err(error),
            ),
        };
        lock(calls).push(UnitCall {
            node_id: node_id.clone(),
            result: kept,
            elapsed,
        });
        Ok((result, elapsed))
    }
}

/// The variant and the fold of a unit. No fold: every fold of the variant.
pub(crate) type UnitKey = (VariantId, Option<FoldId>);

#[derive(Debug, Default)]
pub(crate) struct Unit {
    pub(crate) calls: Vec<UnitCall>,
    /// The searches of `finetune_params` for this fold, each with its warning.
    pub(crate) searches: Vec<(FoldSearch, Option<String>)>,
    pub(crate) notes: Notes,
    pub(crate) error: Option<DagMlError>,
    /// Keeps the outputs of the controllers until the run takes the unit.
    pub(crate) resources: BTreeMap<Option<VariantId>, ControllerResources>,
    /// The outputs of its controllers belong to an earlier process.
    pub(crate) stored: bool,
}

/// Computes one unit after the other. The workers share it.
pub(crate) struct UnitMaker<'a> {
    pub(crate) controllers: &'a RuntimeControllerRegistry,
    pub(crate) searcher: Option<Arc<FoldSearcher<'a>>>,
    pub(crate) run_id: &'a RunId,
    pub(crate) seed: u64,
    pub(crate) limits: &'a TrainingResourceLimits,
    pub(crate) kinds: TrainingScoreKinds,
    pub(crate) warm_start_folds: BTreeMap<NodeId, FoldId>,
    pub(crate) fold_models: FoldModels,
    pub(crate) unpredicted: Arc<crate::dsl::UnpredictedRows>,
}

impl UnitMaker<'_> {
    pub(crate) fn prepare(&self, ctx: &mut RunContext) {
        ctx.resource_limits = Some(self.limits.clone());
        ctx.training_score_kinds = self.kinds.clone();
        ctx.warm_start_folds = self.warm_start_folds.clone();
        ctx.fold_models = self.fold_models;
        ctx.unpredicted = self.unpredicted.clone();
    }

    /// Write a unit without an error in the checkpoint. A resumed run computes again a fold that
    /// gives its fitted model to the final fit: the checkpoint has no fitted model.
    fn keep(
        &self,
        stored: Option<&CheckpointRun<'_>>,
        key: &UnitKey,
        unit: &mut Unit,
    ) -> Result<()> {
        let mut sources = self.warm_start_folds.values();
        let gives_model = self.fold_models == FoldModels::Kept
            || sources.any(|fold| key.1.as_ref().is_none_or(|own| own == fold));
        match (stored, &unit.error) {
            (Some(run), None) if !gives_model => run.keep(key, unit),
            _ => Ok(()),
        }
    }

    /// The search inside the folds of `plan`. A choice can hold a model without one.
    fn searcher(&self, plan: &ExecutionPlan) -> Result<Option<&FoldSearcher<'_>>> {
        Ok(match FoldSearches::applies(plan)? {
            true => self.searcher.as_deref(),
            false => None,
        })
    }

    /// The units of a candidate, in the order of the run.
    fn folds(&self, plan: &ExecutionPlan) -> Result<Vec<Option<FoldId>>> {
        let edges = &plan.graph_plan.graph.edges;
        let linked = edges.iter().any(|edge| edge.contract.requires_oof)
            || !nested_stacking_campaign_plans(plan)?.is_empty();
        Ok(match &plan.fold_set {
            Some(set) if !linked => {
                let folds = set.folds.iter();
                folds.map(|fold| Some(fold.fold_id.clone())).collect()
            }
            _ => vec![None],
        })
    }

    fn run(
        &self,
        plan: &ExecutionPlan,
        fold: Option<&FoldId>,
        provider: &dyn RuntimeDataProvider,
    ) -> Unit {
        let calls = Arc::new(Mutex::default());
        let mut ctx = RunContext::new(self.run_id.clone(), Some(self.seed));
        self.prepare(&mut ctx);
        ctx.calls = Calls::Kept(calls.clone());
        let mut searches = Vec::new();
        let mut fit = || {
            let variant = only_variant(plan)?;
            ctx.variant_id = Some(variant.variant_id.clone());
            if let Some(searcher) = self.searcher(plan)? {
                searches = searcher.search_folds(plan, variant, fold, provider)?;
                ctx.use_searches(searches.iter().map(|(search, _)| search));
            }
            let Some(fold) = fold else {
                return SequentialScheduler.execute_campaign_phase_with_data_provider(
                    plan,
                    self.controllers,
                    provider,
                    &mut ctx,
                    Phase::FitCv,
                );
            };
            SequentialScheduler.execute_fit_cv_fold(
                plan,
                fold,
                self.controllers,
                provider,
                &mut ctx,
            )
        };
        let before = NOTES.with(|notes| notes.borrow_mut().replace(Notes::new()));
        let error = fit().err();
        let notes = NOTES.with(|notes| std::mem::replace(&mut *notes.borrow_mut(), before));
        let resources = std::mem::take(&mut ctx.run_resources);
        drop(ctx);
        let calls = std::mem::take(&mut *lock(&calls));
        Unit {
            calls,
            searches,
            notes: notes.unwrap_or_default(),
            error,
            resources,
            stored: false,
        }
    }
}

/// The units that no worker has started, in the order of the run.
struct Waiting<'a> {
    plan: &'a ExecutionPlan,
    union: Option<(ExecutionPlan, Vec<OperatorVariantModel>)>,
    next: usize,
    current: Option<(Arc<ExecutionPlan>, VecDeque<UnitKey>)>,
}

impl Waiting<'_> {
    fn take(
        &mut self,
        maker: &UnitMaker<'_>,
        stored: Option<&CheckpointRun<'_>>,
    ) -> Result<Option<(Arc<ExecutionPlan>, UnitKey)>> {
        loop {
            if let Some((plan, units)) = &mut self.current {
                if let Some(key) = units.pop_front() {
                    return Ok(Some((plan.clone(), key)));
                }
            }
            let (variants, index) = match &self.union {
                Some((union, _)) => (&union.variants, self.next),
                None => (&self.plan.variants, self.next),
            };
            let Some(variant) = variants.get(index) else {
                return Ok(None);
            };
            let plan = match &self.union {
                Some((union, models)) => pruned_plan_for_operator_models(union, models, variant)?,
                None => ExecutionPlan {
                    variants: vec![variant.clone()],
                    ..self.plan.clone()
                },
            };
            let units = maker.folds(&plan)?.into_iter();
            let units = units.map(|fold| (variant.variant_id.clone(), fold));
            let units = units.filter(|key| !stored.is_some_and(|run| run.has(key)));
            self.next += 1;
            self.current = Some((Arc::new(plan), units.collect()));
        }
    }
}

#[derive(Default)]
struct Shared {
    ready: BTreeMap<UnitKey, Unit>,
    events: Vec<TaskEvent>,
    /// The error of a worker that no unit has.
    error: Option<DagMlError>,
    working: usize,
    stop: bool,
}

#[derive(Default)]
struct Pool {
    shared: Mutex<Shared>,
    changed: Condvar,
}

impl Pool {
    fn update(&self, change: impl FnOnce(&mut Shared)) {
        change(&mut lock(&self.shared));
        self.changed.notify_all();
    }

    fn stopping(&self) -> bool {
        lock(&self.shared).stop
    }

    /// Wait for a unit. The events of all the workers go to the host meanwhile.
    fn take(&self, key: &UnitKey, observer: Option<&Observer>) -> Result<Unit> {
        loop {
            let mut shared = lock(&self.shared);
            if shared.events.is_empty()
                && shared.error.is_none()
                && shared.working > 0
                && !shared.ready.contains_key(key)
            {
                let pause = Duration::from_millis(100);
                let waited = self.changed.wait_timeout(shared, pause);
                shared = waited.unwrap_or_else(PoisonError::into_inner).0;
            }
            let events = std::mem::take(&mut shared.events);
            let unit = shared.ready.remove(key);
            let ended = shared.working == 0;
            let error = match unit {
                None => shared.error.take(),
                Some(_) => None,
            };
            drop(shared);
            if let Some(observer) = observer {
                observer.forward(&events)?;
            }
            match (unit, error) {
                (Some(unit), _) => return Ok(unit),
                (None, Some(error)) => return Err(error),
                (None, None) if ended => {
                    let message = "the workers ended without every fold of the cross-validation";
                    return Err(DagMlError::RuntimeValidation(message.into()));
                }
                (None, None) => {}
            }
        }
    }
}

/// Tells the run that a worker ended, also after a panic.
struct Working(Arc<Pool>);

impl Drop for Working {
    fn drop(&mut self) {
        let panicked = std::thread::panicking();
        self.0.update(|shared| {
            shared.working -= 1;
            if panicked {
                let message = "a worker of the run ended with a panic".into();
                let error = DagMlError::RuntimeValidation(message);
                shared.error.get_or_insert(error);
            }
        });
    }
}

/// Ends the workers when the run has its result or an error.
struct EndWorkers<'a>(&'a Pool);

impl Drop for EndWorkers<'_> {
    fn drop(&mut self) {
        self.0.update(|shared| shared.stop = true);
    }
}

/// The units of one cross-validation, for the thread of the run.
pub(crate) struct Units<'a> {
    maker: &'a UnitMaker<'a>,
    provider: &'a dyn RuntimeDataProvider,
    pool: Option<&'a Pool>,
    stored: Option<&'a CheckpointRun<'a>>,
    observer: Option<Observer>,
}

/// Give the units of the candidates of `plan` to `rank`, computed by `workers` threads.
/// With one worker the thread of the run computes them when it needs them.
pub(crate) fn with_units<T>(
    maker: &UnitMaker<'_>,
    plan: &ExecutionPlan,
    provider: &dyn RuntimeDataProvider,
    workers: usize,
    setup: Option<&WorkerSetup<'_>>,
    stored: Option<&CheckpointRun<'_>>,
    rank: impl FnOnce(&Units<'_>) -> Result<T>,
) -> Result<T> {
    let observer = Observer::current();
    let union = crate::training::training_operator_union_plan(plan)?;
    let candidates = union.as_ref().map_or(plan, |(union, _)| union);
    let folds = plan.fold_set.as_ref().map_or(1, |set| set.folds.len());
    if let Some(observer) = &observer {
        observer.plan_folds(candidates.variants.len() * folds);
        observer.finish_folds(stored.map_or(0, |run| run.folds(folds)));
    }
    let mut units = Units {
        maker,
        provider,
        pool: None,
        stored,
        observer,
    };
    if workers < 2 {
        return rank(&units);
    }
    if cfg!(target_arch = "wasm32") {
        return Err(DagMlError::RuntimeValidation(
            "a run in WebAssembly has one worker: set `n_jobs` to 1".into(),
        ));
    }
    let pool = Arc::new(Pool::default());
    let waiting = Mutex::new(Waiting {
        plan,
        union,
        next: 0,
        current: None,
    });
    let result = std::thread::scope(|scope| {
        let _end = EndWorkers(&pool);
        for _ in 0..workers {
            pool.update(|shared| shared.working += 1);
            let (working, waiting) = (Working(pool.clone()), &waiting);
            let observer = worker_observer(units.observer.as_ref(), &pool);
            scope.spawn(move || {
                let pool = &working.0;
                let mut work = || {
                    let work = || -> Result<()> {
                        while !pool.stopping() {
                            let Some((plan, key)) = lock(waiting).take(maker, stored)? else {
                                break;
                            };
                            let mut unit = maker.run(&plan, key.1.as_ref(), provider);
                            maker.keep(stored, &key, &mut unit)?;
                            observer.finish_folds(key.1.as_ref().map_or(folds, |_| 1));
                            pool.update(|shared| {
                                shared.ready.insert(key, unit);
                            });
                        }
                        Ok(())
                    };
                    if let Err(error) = observer.clone().during(work) {
                        pool.update(|shared| {
                            shared.error.get_or_insert(error);
                        });
                    }
                };
                let worked = match setup {
                    Some(setup) => setup(&mut work),
                    None => {
                        work();
                        Ok(())
                    }
                };
                if let Err(error) = worked {
                    pool.update(|shared| {
                        shared.error.get_or_insert(error);
                    });
                }
            });
        }
        units.pool = Some(&pool);
        rank(&units)
    })?;
    // The tasks of candidates that failed in an earlier fold.
    if let Some(observer) = &units.observer {
        let left = std::mem::take(&mut lock(&pool.shared).events);
        observer.forward(&left)?;
    }
    Ok(result)
}

/// The tasks of a worker go to the thread of the run, which alone calls the host.
fn worker_observer(run: Option<&Observer>, pool: &Arc<Pool>) -> Observer {
    let (events, ended) = (pool.clone(), pool.clone());
    let watched = run.is_some();
    let listener = RunListener {
        on_task: Arc::new(move |event| {
            if watched {
                events.update(|shared| shared.events.push(event.clone()));
            }
        }),
        stop: Arc::new(move || ended.stopping()),
    };
    match run {
        Some(run) => run.with_listener(listener),
        None => Observer::new(listener),
    }
}

impl Units<'_> {
    /// FIT_CV of one candidate, from its units.
    pub(crate) fn fit_cv(
        &self,
        plan: &ExecutionPlan,
        ctx: &mut RunContext,
        searches: Option<&mut FoldSearches<'_>>,
    ) -> Result<Vec<NodeResult>> {
        let variant = &only_variant(plan)?.variant_id;
        let folds = self.maker.folds(plan)?;
        let mut known = KnownCalls::default();
        let mut found = Vec::new();
        let mut resources = Vec::new();
        let mut stored = false;
        for (index, fold) in folds.iter().enumerate() {
            let unit = self.unit(plan, (variant.clone(), fold.clone()))?;
            for (id, notes) in unit.notes {
                let controller = self.maker.controllers.get(&id).ok_or_else(|| {
                    let message = format!("runtime controller `{id}` is not registered");
                    DagMlError::RuntimeValidation(message)
                })?;
                controller.record_notes(notes)?;
            }
            known.calls.extend(unit.calls);
            resources.push(unit.resources);
            stored |= unit.stored;
            if let Some(error) = unit.error {
                if let (Some(observer), None) = (&self.observer, self.pool) {
                    observer.finish_folds(folds.len() - index - 1);
                }
                // A search that failed has no fit after it.
                if searches.is_some() && unit.searches.is_empty() {
                    return Err(error);
                }
                known.error = Some(error);
                found.extend(unit.searches);
                break;
            }
            found.extend(unit.searches);
        }
        ctx.observer = None;
        ctx.calls = Calls::Known(Arc::new(Mutex::new(known)));
        let results = match searches {
            Some(searches) => searches.fit_searched(plan, found, ctx),
            None => {
                ctx.configure_global_oof_aggregation(plan, self.provider)?;
                SequentialScheduler.execute_campaign_phase_with_data_provider(
                    plan,
                    self.maker.controllers,
                    self.provider,
                    ctx,
                    Phase::FitCv,
                )
            }
        }?;
        ctx.calls = Calls::Live;
        ctx.observer = self.observer.clone();
        if stored {
            // The final fit computes again what it needs of an earlier process.
            ctx.data_output_cache.clear();
        }
        Ok(results)
    }

    fn unit(&self, plan: &ExecutionPlan, key: UnitKey) -> Result<Unit> {
        if let Some(unit) = self
            .stored
            .and_then(|run| run.take(&key, self.maker.run_id))
        {
            return Ok(unit);
        }
        if let Some(pool) = self.pool {
            return pool.take(&key, self.observer.as_ref());
        }
        let mut unit = self.maker.run(plan, key.1.as_ref(), self.provider);
        if matches!(unit.error, Some(DagMlError::RunStopped(_))) {
            return Err(unit.error.expect("checked above"));
        }
        self.maker.keep(self.stored, &key, &mut unit)?;
        if let Some(observer) = &self.observer {
            let folds = plan.fold_set.as_ref().map_or(1, |set| set.folds.len());
            observer.finish_folds(key.1.as_ref().map_or(folds, |_| 1));
        }
        Ok(unit)
    }
}
