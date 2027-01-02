//! The same training with several workers, and with stops between its folds.
use super::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

type Trained = Result<(Run, Vec<RankedTraining>)>;

pub(super) fn with_workers(mut request: TrainingRequest, workers: u32) -> TrainingRequest {
    request.options.scheduler = TrainingSchedulerOptions {
        kind: TrainingSchedulerKind::Parallel,
        backend: Some(TrainingSchedulerBackend::Threads),
        workers,
    };
    request.options.resources.cpu_threads = workers;
    request
}

/// A checkpoint path of this test alone.
pub(super) struct Scratch(pub(super) PathBuf);

impl Scratch {
    pub(super) fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let name = format!(
            "dag-ml-run-{}-{}.jsonl",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst)
        );
        Self(std::env::temp_dir().join(name))
    }

    pub(super) fn open(&self) -> RunCheckpoint {
        RunCheckpoint::open(&self.0).unwrap()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Train, and ask for a stop after `limit` tasks. Also gives the tasks.
pub(super) fn watched<T>(limit: usize, train: impl FnOnce() -> T) -> (T, Vec<TaskEvent>) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let (seen, count) = (events.clone(), Arc::new(AtomicUsize::new(0)));
    let asked = count.clone();
    let listener = RunListener {
        on_task: Arc::new(move |event| {
            assert!(event.folds_done <= event.folds_total);
            // The host hears nothing more after it asked for the stop.
            assert!(count.fetch_add(1, Ordering::SeqCst) < limit);
            seen.lock().unwrap().push(event.clone());
        }),
        stop: Arc::new(move || asked.load(Ordering::SeqCst) >= limit),
    };
    let result = observe_tasks(listener, train);
    let events = std::mem::take(&mut *events.lock().unwrap());
    (result, events)
}

/// Every result of a training, without the times and what names the scheduler.
fn content(trained: &Trained) -> std::result::Result<Vec<Value>, String> {
    let (run, others) = trained.as_ref().map_err(ToString::to_string)?;
    let others = others.iter().map(|one| &one.outcome);
    let outcomes = std::iter::once(&run.outcome).chain(others);
    Ok(outcomes
        .map(|outcome| {
            let mut outcome = serde_json::to_value(outcome).unwrap();
            strip(&mut outcome);
            outcome
        })
        .collect())
}

fn strip(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            fields.retain(|key, _| {
                !key.ends_with("fingerprint")
                    && !key.ends_with("elapsed_ns")
                    && key != "node_timings"
            });
            fields.values_mut().for_each(strip);
        }
        Value::Array(items) => items.iter_mut().for_each(strip),
        _ => {}
    }
}

/// Train `request` again with workers, then with stops and a checkpoint: the results are
/// those of `direct`, or its error.
pub(super) fn assert_units_agree(
    direct: &Trained,
    train: impl Fn(TrainingRequest, TrainingSupport<'_>) -> Trained,
    request: &TrainingRequest,
) {
    if request.options.scheduler.kind != TrainingSchedulerKind::Sequential {
        return;
    }
    let expected = content(direct);
    let same = |trained: &Trained, how: &str| match (&expected, content(trained)) {
        (Ok(expected), Ok(found)) => {
            for (expected, found) in expected.iter().zip(&found) {
                for (key, value) in expected.as_object().unwrap() {
                    assert_eq!(value, &found[key], "{how}: {key}");
                }
            }
            assert_eq!(expected.len(), found.len(), "{how}");
        }
        (expected, found) => assert_eq!(expected, &found, "{how}"),
    };
    let workers = TrainingSupport {
        workers: Some(3),
        ..TrainingSupport::default()
    };
    let (parallel, tasks) = watched(usize::MAX, || train(request.clone(), workers));
    same(&parallel, "3 workers");
    // A refusal comes before the folds, and the largest recipes only repeat the others.
    if matches!(direct, Err(DagMlError::TrainingRecipeRefused(_))) || tasks.len() > 40 {
        return;
    }
    let scratch = Scratch::new();
    let attempt = |limit: usize, workers: usize| {
        let file = scratch.open();
        let support = TrainingSupport {
            workers: Some(workers),
            checkpoint: Some(&file),
            ..TrainingSupport::default()
        };
        watched(limit, || train(request.clone(), support)).0
    };
    match attempt((tasks.len() * 2 / 3).max(1), 1) {
        Err(DagMlError::RunStopped(message)) => assert!(message.contains("checkpoint")),
        other => same(&other, "a run that ends before the stop"),
    }
    // The run that goes on has its own name.
    let file = std::fs::read_to_string(&scratch.0).unwrap();
    std::fs::write(&scratch.0, file.replace("run:dsl", "run:before")).unwrap();
    let resumed = attempt(usize::MAX, 2);
    same(&resumed, "resumed");
    for other in [parallel, resumed] {
        if let (Ok((run, _)), Ok((other, _))) = (direct, &other) {
            let signed = &run.outcome.outcome_fingerprint;
            assert_eq!(signed, &other.outcome.outcome_fingerprint);
        }
    }
}

fn attempt(
    dsl: &str,
    facts: &TrainingDataFacts,
    support: TrainingSupport<'_>,
    edit: impl FnOnce(&mut TrainingRequest),
) -> Trained {
    let mut request = declared(dsl, facts).unwrap();
    edit(&mut request);
    try_train_supported(request, facts, &[], None, &[], support)
}

fn from_file(file: &RunCheckpoint) -> TrainingSupport<'_> {
    TrainingSupport {
        checkpoint: Some(file),
        ..TrainingSupport::default()
    }
}

/// The folds of the candidates whose tasks are in `events`.
fn folds(events: &[TaskEvent]) -> BTreeMap<(String, String), usize> {
    let mut folds = BTreeMap::new();
    for event in events {
        let variant = event.variant_id.as_ref().unwrap().to_string();
        if let Some(fold) = &event.fold_id {
            *folds.entry((variant, fold.to_string())).or_default() += 1;
        }
    }
    folds
}

#[test]
fn a_run_stopped_after_any_task_goes_on_from_its_finished_folds() {
    let facts = facts();
    let whole = attempt(SWEEP, &facts, TrainingSupport::default(), |_| {})
        .unwrap()
        .0;
    let direct = || attempt(SWEEP, &facts, TrainingSupport::default(), |_| {});
    let (_, all) = watched(usize::MAX, direct);
    let (last, planned) = (all.last().unwrap(), folds(&all));
    assert_eq!(
        (last.folds_done, last.folds_total),
        (planned.len(), planned.len())
    );
    assert_eq!((last.phase, &last.fold_id), (Phase::Refit, &None));
    for limit in 1..=all.len() {
        let scratch = Scratch::new();
        let run = |limit| {
            let file = scratch.open();
            let run = watched(limit, || attempt(SWEEP, &facts, from_file(&file), |_| {}));
            (run.0, run.1, file.notice(""))
        };
        let (stopped, before, notice) = run(limit);
        assert_eq!(notice, None);
        let Err(DagMlError::RunStopped(message)) = stopped else {
            panic!("task {limit} did not stop the run")
        };
        assert_eq!(before, all_times(&all[..limit], &before));
        // A fold whose last task stops the run is not in the file.
        let mut finished = folds(&before[..limit - 1]);
        finished.retain(|fold, tasks| *tasks == planned[fold]);
        let expected = match finished.len() == planned.len() {
            true => "during its final fit".to_string(),
            false => format!("after {} of the {} folds", finished.len(), planned.len()),
        };
        assert!(message.contains(&expected), "{message}");
        let (resumed, after, notice) = run(usize::MAX);
        let taken = format!("computed {} folds", finished.len());
        assert!(match notice {
            Some(notice) => notice.contains(&taken),
            None => finished.is_empty(),
        });
        assert_eq!(
            resumed.unwrap().0.outcome.outcome_fingerprint,
            whole.outcome.outcome_fingerprint
        );
        let again = folds(&after);
        assert!(finished.keys().all(|fold| !again.contains_key(fold)));
        assert_eq!(finished.len() + again.len(), planned.len());
    }
}

/// `expected` with the times of `found`.
fn all_times(expected: &[TaskEvent], found: &[TaskEvent]) -> Vec<TaskEvent> {
    let pairs = expected.iter().zip(found);
    let timed = pairs.map(|(expected, found)| TaskEvent {
        elapsed_ns: found.elapsed_ns,
        ..expected.clone()
    });
    timed.collect()
}

#[test]
fn workers_send_one_event_for_each_task_to_the_thread_of_the_run() {
    let run = |workers: u32| {
        let home = std::thread::current().id();
        let events = Arc::new(Mutex::new(Vec::new()));
        let seen = events.clone();
        let listener = RunListener {
            on_task: Arc::new(move |event| {
                assert_eq!(std::thread::current().id(), home);
                seen.lock().unwrap().push(event.clone());
            }),
            stop: Arc::new(move || {
                assert_eq!(std::thread::current().id(), home);
                false
            }),
        };
        let facts = facts();
        let threads = Mutex::new(BTreeSet::new());
        let setup = |work: &mut dyn FnMut()| {
            let id = format!("{:?}", std::thread::current().id());
            threads.lock().unwrap().insert(id);
            work();
            Ok(())
        };
        let support = TrainingSupport {
            worker: Some(&setup),
            ..TrainingSupport::default()
        };
        observe_tasks(listener, || {
            attempt(SWEEP, &facts, support, |request| {
                if workers > 1 {
                    *request = with_workers(request.clone(), workers);
                }
            })
        })
        .unwrap();
        let events = std::mem::take(&mut *events.lock().unwrap());
        let last = events.last().unwrap();
        assert_eq!(last.folds_done, last.folds_total);
        let threads = threads.into_inner().unwrap().len();
        assert_eq!(threads, if workers > 1 { workers as usize } else { 0 });
        folds(&events)
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn a_checkpoint_of_another_run_is_refused_with_its_difference() {
    let data = facts();
    let scratch = Scratch::new();
    let seeded = |seed| {
        move |request: &mut TrainingRequest| {
            request.options.seed = seed;
            request.campaign.root_seed = Some(seed);
        }
    };
    let run = |dsl: &str, facts: &TrainingDataFacts, seed| {
        let file = scratch.open();
        let (result, _) = watched(3, || attempt(dsl, facts, from_file(&file), seeded(seed)));
        result.err().unwrap().to_string()
    };
    assert!(run(SWEEP, &data, 7).contains("was stopped after"));
    let written = std::fs::read(&scratch.0).unwrap();
    let mut other = facts();
    other.envelope.data_content_fingerprint = Some("a".repeat(64));
    let other_recipe = SWEEP.replace("0.1", "0.2");
    assert_ne!(other_recipe, SWEEP);
    for (error, what) in [
        (
            run(SWEEP, &other, 7),
            "its run has other data: use the same data",
        ),
        (
            run(SWEEP, &data, 8),
            "its run has the random state 7, not 8",
        ),
        (run(&other_recipe, &data, 7), "its run has another recipe"),
    ] {
        assert!(error.contains(what), "{error}");
        assert!(
            error.contains("or give another file for this run"),
            "{error}"
        );
    }
    let versions = BTreeMap::from([("toy".into(), "2".into())]);
    let file = scratch.open();
    let support = TrainingSupport {
        versions: Some(&versions),
        ..from_file(&file)
    };
    let error = attempt(SWEEP, &data, support, seeded(7)).err().unwrap();
    assert!(error.to_string().contains("`toy` none, not 2"), "{error}");
    // A refusal writes nothing.
    assert_eq!(std::fs::read(&scratch.0).unwrap(), written);
}

#[test]
fn a_checkpoint_loses_only_an_unfinished_last_line() {
    let data = facts();
    let scratch = Scratch::new();
    let run = |limit| {
        let file = scratch.open();
        watched(limit, || attempt(SWEEP, &data, from_file(&file), |_| {}))
    };
    let (whole, tasks) = run(usize::MAX);
    let whole = whole.unwrap().0.outcome.outcome_fingerprint;
    // The folds of a finished run serve again; the final fit does not come from the file.
    let (again, left) = run(usize::MAX);
    assert_eq!(again.unwrap().0.outcome.outcome_fingerprint, whole);
    assert!(folds(&left).is_empty() && !left.is_empty());
    let written = std::fs::read(&scratch.0).unwrap();
    std::fs::write(&scratch.0, &written[..written.len() - 9]).unwrap();
    let (torn, left) = run(usize::MAX);
    assert_eq!(torn.unwrap().0.outcome.outcome_fingerprint, whole);
    assert_eq!((folds(&left).len(), folds(&tasks).len()), (1, 12));
    let open = || RunCheckpoint::open(&scratch.0).unwrap_err();
    let mut damaged = written.clone();
    let middle = damaged.iter().position(|byte| *byte == b'\n').unwrap() + 5;
    damaged[middle] = b'\n';
    std::fs::write(&scratch.0, damaged).unwrap();
    assert!(open().to_string().contains("line 2 is damaged"));
    std::fs::write(&scratch.0, "sample,protein\n1,12.5\n").unwrap();
    assert!(open().to_string().contains("not a checkpoint of a run"));
}

#[test]
fn each_place_of_a_checkpoint_has_its_own_run() {
    let data = facts();
    let scratch = Scratch::new();
    let run = |file: &RunCheckpoint, place: &str, dsl: &str| {
        let support = TrainingSupport {
            place,
            ..from_file(file)
        };
        let trained = attempt(dsl, &data, support, |_| {});
        trained.map(|(run, _)| run.outcome.outcome_fingerprint)
    };
    let file = scratch.open();
    let first = run(&file, "1", SWEEP).unwrap();
    let second = run(&file, "2", STACK).unwrap();
    let (again, tasks) = watched(usize::MAX, || {
        let file = scratch.open();
        [
            run(&file, "1", SWEEP).unwrap(),
            run(&file, "2", STACK).unwrap(),
        ]
    });
    assert_eq!(again, [first, second]);
    let outer = tasks.iter().filter(|task| task.phase == Phase::FitCv);
    // Only the inner folds of the final fit of the stack.
    assert!(outer
        .clone()
        .all(|task| task.folds_done == task.folds_total));
    let error = run(&scratch.open(), "2", SWEEP).unwrap_err().to_string();
    assert!(error.contains("another recipe"), "{error}");
}

#[test]
fn a_worker_that_fails_ends_the_run_with_its_error() {
    let data = facts();
    let refuse = |_: &mut dyn FnMut()| Err(DagMlError::RuntimeValidation("no host".into()));
    let panic = |_: &mut dyn FnMut()| panic!("a defect");
    let lazy = |_: &mut dyn FnMut()| Ok(());
    let run = |setup: &WorkerSetup<'_>| {
        let support = TrainingSupport {
            worker: Some(setup),
            ..TrainingSupport::default()
        };
        let workers = |request: &mut TrainingRequest| *request = with_workers(request.clone(), 2);
        attempt(SWEEP, &data, support, workers)
            .err()
            .unwrap()
            .to_string()
    };
    assert!(run(&refuse).contains("no host"));
    assert!(run(&lazy).contains("the workers ended without every fold"));
    let defect = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&panic)));
    assert!(defect.is_err());
}
