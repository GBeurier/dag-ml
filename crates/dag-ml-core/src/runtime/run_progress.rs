//! What a host sees of a run while it goes on, and its way to stop it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use super::*;

/// A finished task: one step of a pipeline in one fold, or in the final fit.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskEvent {
    pub node_id: NodeId,
    pub phase: Phase,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_id: Option<VariantId>,
    /// Absent: a task of the final fit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold_id: Option<FoldId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ns: Option<u64>,
    /// The finished folds of all the candidates of the cross-validation.
    pub folds_done: usize,
    /// 0 before the cross-validation, during the search of the structure of a pipeline.
    pub folds_total: usize,
}

/// The two functions of a host. Both are called on the thread that started the run.
#[derive(Clone)]
pub struct RunListener {
    /// Called once for each finished task.
    pub on_task: Arc<dyn Fn(&TaskEvent) + Send + Sync>,
    /// Asked after each task, and regularly while the workers compute. True stops the run.
    pub stop: Arc<dyn Fn() -> bool + Send + Sync>,
}

#[derive(Default)]
struct Folds {
    done: AtomicUsize,
    total: AtomicUsize,
    /// 1 and the finished trials of the search that goes on. 0 outside a search.
    trials: AtomicUsize,
}

/// The receiver of the finished tasks of a [`RunContext`].
#[derive(Clone)]
pub(crate) struct Observer {
    listener: RunListener,
    folds: Arc<Folds>,
}

impl std::fmt::Debug for Observer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Observer")
    }
}

thread_local! {
    static CURRENT: RefCell<Option<Observer>> = const { RefCell::new(None) };
}

/// Call `run` with `listener`, which gets the tasks of every training that `run` starts:
/// those of the trials of a search, of the cross-validation and of the final fit.
pub fn observe_tasks<T>(listener: RunListener, run: impl FnOnce() -> T) -> T {
    Observer::new(listener).during(run)
}

impl Observer {
    pub(crate) fn new(listener: RunListener) -> Self {
        let folds = Arc::default();
        Self { listener, folds }
    }

    pub(crate) fn current() -> Option<Self> {
        CURRENT.with(|current| current.borrow().clone())
    }

    /// Give this observer to the contexts that `run` makes on this thread.
    pub(crate) fn during<T>(self, run: impl FnOnce() -> T) -> T {
        struct Restore(Option<Observer>);
        impl Drop for Restore {
            fn drop(&mut self) {
                let before = self.0.take();
                CURRENT.with(|current| *current.borrow_mut() = before);
            }
        }
        let _restore = Restore(CURRENT.with(|current| current.borrow_mut().replace(self)));
        run()
    }

    /// An observer with the same counts and another receiver.
    pub(crate) fn with_listener(&self, listener: RunListener) -> Self {
        let folds = self.folds.clone();
        Self { listener, folds }
    }

    pub(crate) fn plan_folds(&self, total: usize) {
        self.folds.done.store(0, Ordering::SeqCst);
        self.folds.total.store(total, Ordering::SeqCst);
        self.folds.trials.store(0, Ordering::SeqCst);
    }

    /// A search starts new trials, after `finished` ones.
    pub(crate) fn start_trials(finished: u32) {
        if let Some(observer) = Self::current() {
            let trials = finished as usize + 1;
            observer.folds.trials.store(trials, Ordering::SeqCst);
        }
    }

    pub(crate) fn finish_folds(&self, count: usize) {
        self.folds.done.fetch_add(count, Ordering::SeqCst);
    }

    /// The run is at the end of its fold `count`, whatever it counted before.
    pub(crate) fn reach_folds(&self, count: usize) {
        self.folds.done.store(count, Ordering::SeqCst);
    }

    /// Tell that `task` is finished. An error when the run must stop.
    pub(crate) fn finish(
        &self,
        task: &NodeTask,
        elapsed: Option<std::time::Duration>,
    ) -> Result<()> {
        self.send(&TaskEvent {
            node_id: task.node_plan.node_id.clone(),
            phase: task.phase,
            variant_id: task.variant_id.clone(),
            fold_id: task.fold_id.clone(),
            elapsed_ns: elapsed.map(duration_ns),
            folds_done: self.folds.done.load(Ordering::SeqCst),
            folds_total: self.folds.total.load(Ordering::SeqCst),
        });
        self.check()
    }

    fn send(&self, event: &TaskEvent) {
        (self.listener.on_task)(event);
    }

    /// Tell the tasks that a worker finished, until the host stops the run.
    pub(crate) fn forward(&self, events: &[TaskEvent]) -> Result<()> {
        for event in events {
            self.send(event);
            self.check()?;
        }
        self.check()
    }

    /// Whether `error` comes from a stop of the run by its host, and not from the work itself:
    /// a host can also interrupt the operator that computes.
    pub(crate) fn stopped(error: &DagMlError) -> bool {
        matches!(error, DagMlError::RunStopped(_))
            || Self::current().is_some_and(|observer| (observer.listener.stop)())
    }

    pub(crate) fn check(&self) -> Result<()> {
        if !(self.listener.stop)() {
            return Ok(());
        }
        let done = self.folds.done.load(Ordering::SeqCst);
        let total = self.folds.total.load(Ordering::SeqCst);
        let trials = self.folds.trials.load(Ordering::SeqCst);
        if total == 0 && trials > 0 {
            return Err(DagMlError::RunStopped(format!(
                "the search is cancelled during a trial, after {} finished ones: no pipeline was \
                 chosen or refitted",
                trials - 1
            )));
        }
        let left = if total == 0 {
            "before its cross-validation: no pipeline was chosen or refitted".to_string()
        } else if done < total {
            format!(
                "after {done} of the {total} folds of its cross-validation: no pipeline was \
                 chosen or refitted"
            )
        } else {
            "during its final fit: there is no final model".to_string()
        };
        let message = format!("the run was stopped {left}");
        Err(DagMlError::RunStopped(message))
    }
}
