//! Operator and optimizer process adapters for host hyperparameter search.

use super::process_adapter::{
    process_adapter_command, spawn_persistent_stdout_reader, PersistentReadEvent,
    ProcessAdapterMode, ProcessAdapterRuntimeConfig,
};
use super::*;

struct CliHpoProviderFactory {
    envelope: ExternalDataPlanEnvelope,
}

impl HostHpoCandidateProviderFactory for CliHpoProviderFactory {
    fn create(
        &self,
        _trial_index: u32,
    ) -> dag_ml_core::Result<Box<dyn RuntimeDataProvider + Send>> {
        Ok(Box::new(InMemoryDataProvider::with_envelope(
            ControllerId::new("controller:data.provider")?,
            self.envelope.clone(),
        )?))
    }
}

struct CliHpoControllerFactory {
    plan: dag_ml_core::ExecutionPlan,
    adapter: PathBuf,
    persistent: bool,
    timeout: Duration,
}

impl HostHpoCandidateControllerFactory for CliHpoControllerFactory {
    fn create(&self, _trial_index: u32) -> dag_ml_core::Result<RuntimeControllerRegistry> {
        process_runtime_controllers_for_mode(
            &self.plan,
            self.adapter.clone(),
            self.persistent,
            ProcessAdapterRuntimeConfig {
                process_workers: 1,
                timeout: self.timeout,
                retries: 0,
            },
            SchedulerConfig {
                scheduler: CliScheduler::Sequential,
                workers: 1,
            },
        )
        .map_err(|error| DagMlError::RuntimeValidation(error.to_string()))
    }
}

struct CliHpoOptimizer {
    child: Child,
    stdin: ChildStdin,
    stdout_rx: Receiver<PersistentReadEvent>,
    timeout: Duration,
}

impl CliHpoOptimizer {
    fn spawn(path: &Path, timeout: Duration) -> Result<Self> {
        if timeout.is_zero() {
            bail!("--adapter-timeout-ms must be positive");
        }
        let mut command = process_adapter_command(path, ProcessAdapterMode::OneShot);
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = command
            .spawn()
            .with_context(|| format!("spawn HPO optimizer adapter {}", path.display()))?;
        let stdin = child
            .stdin
            .take()
            .context("HPO optimizer adapter has no stdin")?;
        let stdout = child
            .stdout
            .take()
            .context("HPO optimizer adapter has no stdout")?;
        Ok(Self {
            child,
            stdin,
            stdout_rx: spawn_persistent_stdout_reader(stdout),
            timeout,
        })
    }

    fn call(&mut self, event: serde_json::Value) -> dag_ml_core::Result<serde_json::Value> {
        serde_json::to_writer(&mut self.stdin, &event).map_err(|error| {
            DagMlError::RuntimeValidation(format!("write HPO optimizer event: {error}"))
        })?;
        self.stdin
            .write_all(b"\n")
            .and_then(|()| self.stdin.flush())
            .map_err(|error| {
                DagMlError::RuntimeValidation(format!("flush HPO optimizer event: {error}"))
            })?;
        let line = match self.stdout_rx.recv_timeout(self.timeout) {
            Ok(PersistentReadEvent::Line(line)) => line,
            Ok(PersistentReadEvent::Eof) => {
                return Err(DagMlError::RuntimeValidation(
                    "HPO optimizer adapter exited before responding".into(),
                ))
            }
            Ok(PersistentReadEvent::Error(error)) => {
                return Err(DagMlError::RuntimeValidation(format!(
                    "read HPO optimizer adapter: {error}"
                )))
            }
            Err(RecvTimeoutError::Timeout) => {
                return Err(DagMlError::RuntimeValidation(
                    "HPO optimizer adapter timed out".into(),
                ))
            }
            Err(RecvTimeoutError::Disconnected) => {
                return Err(DagMlError::RuntimeValidation(
                    "HPO optimizer adapter disconnected".into(),
                ))
            }
        };
        let reply: serde_json::Value = decode_hpo_adapter_reply(&line)?;
        if let Some(error) = reply.get("error").and_then(serde_json::Value::as_str) {
            return Err(DagMlError::RuntimeValidation(format!(
                "HPO optimizer adapter: {error}"
            )));
        }
        Ok(reply)
    }
}

fn decode_hpo_adapter_reply<T: serde::de::DeserializeOwned + Serialize>(
    raw: &str,
) -> dag_ml_core::Result<T> {
    let label = "HPO optimizer adapter reply";
    dag_ml_core::deserialize_external_contract(raw, label, DagMlError::RuntimeValidation).map_err(
        |error| match error {
            DagMlError::Serialization(error) => {
                DagMlError::RuntimeValidation(format!("{label}: {error}"))
            }
            error => error,
        },
    )
}

fn decode_hpo_adapter_value<T: serde::de::DeserializeOwned + Serialize>(
    value: serde_json::Value,
) -> dag_ml_core::Result<T> {
    let label = "HPO optimizer adapter reply";
    dag_ml_core::deserialize_external_value(value, label, DagMlError::RuntimeValidation).map_err(
        |error| match error {
            DagMlError::Serialization(error) => {
                DagMlError::RuntimeValidation(format!("{label}: {error}"))
            }
            error => error,
        },
    )
}

impl Drop for CliHpoOptimizer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct CliHpoProposals(Rc<RefCell<CliHpoOptimizer>>);

impl HostHpoProposalSource for CliHpoProposals {
    fn ask(
        &mut self,
        trial_index: u32,
    ) -> dag_ml_core::Result<Option<BTreeMap<String, serde_json::Value>>> {
        self.ask_in_phase(trial_index, None)
    }

    fn ask_in_phase(
        &mut self,
        trial_index: u32,
        phase_index: Option<u32>,
    ) -> dag_ml_core::Result<Option<BTreeMap<String, serde_json::Value>>> {
        let reply = self.0.borrow_mut().call(serde_json::json!({
            "operation": "ask", "trial_index": trial_index, "phase_index": phase_index,
        }))?;
        decode_hpo_adapter_value(reply.get("params").cloned().ok_or_else(|| {
            DagMlError::RuntimeValidation("HPO optimizer ask reply lacks params".into())
        })?)
    }

    fn tell(&mut self, trial_index: u32, score: f64) -> dag_ml_core::Result<()> {
        cli_hpo_ack(self.0.borrow_mut().call(serde_json::json!({
            "operation": "tell", "trial_index": trial_index, "score": score,
        }))?)
    }

    fn report_intermediate(
        &mut self,
        trial_index: u32,
        step: u32,
        score: f64,
    ) -> dag_ml_core::Result<bool> {
        self.0.borrow_mut().call(serde_json::json!({
            "operation": "report_intermediate", "trial_index": trial_index, "step": step, "score": score,
        }))?.get("prune").and_then(serde_json::Value::as_bool).ok_or_else(||
            DagMlError::RuntimeValidation("HPO optimizer intermediate reply lacks prune boolean".into()))
    }

    fn pruned(&mut self, trial_index: u32) -> dag_ml_core::Result<()> {
        cli_hpo_ack(self.0.borrow_mut().call(serde_json::json!({
            "operation": "pruned", "trial_index": trial_index,
        }))?)
    }

    fn fail(&mut self, trial_index: u32, error: &str) -> dag_ml_core::Result<()> {
        cli_hpo_ack(self.0.borrow_mut().call(serde_json::json!({
            "operation": "fail", "trial_index": trial_index, "error": error,
        }))?)
    }
}

fn cli_hpo_ack(reply: serde_json::Value) -> dag_ml_core::Result<()> {
    if reply.get("ok").and_then(serde_json::Value::as_bool) == Some(true) {
        Ok(())
    } else {
        Err(DagMlError::RuntimeValidation(
            "HPO optimizer adapter did not acknowledge transition".into(),
        ))
    }
}

struct CliHpoProgress {
    optimizer: Rc<RefCell<CliHpoOptimizer>>,
    checkpoint_path: PathBuf,
}

impl HostHpoProgress for CliHpoProgress {
    fn prepare_terminal(
        &mut self,
        checkpoint: &HostHpoCheckpoint,
        status: HostHpoSearchStatus,
    ) -> dag_ml_core::Result<()> {
        cli_hpo_ack(self.optimizer.borrow_mut().call(serde_json::json!({
            "operation": "prepare_terminal", "checkpoint": checkpoint, "status": status,
        }))?)
    }

    fn checkpoint(
        &mut self,
        checkpoint: &HostHpoCheckpoint,
        status: HostHpoSearchStatus,
    ) -> dag_ml_core::Result<bool> {
        let reply = self.optimizer.borrow_mut().call(serde_json::json!({
            "operation": "checkpoint", "checkpoint": checkpoint, "status": status,
        }))?;
        cli_hpo_ack(reply.clone())?;
        let bytes = serde_json::to_vec_pretty(checkpoint).map_err(DagMlError::Serialization)?;
        let staging = self.checkpoint_path.with_extension("json.tmp");
        std::fs::write(&staging, bytes)
            .and_then(|()| std::fs::rename(&staging, &self.checkpoint_path))
            .map_err(|error| {
                DagMlError::RuntimeValidation(format!(
                    "publish HPO checkpoint {}: {error}",
                    self.checkpoint_path.display()
                ))
            })?;
        Ok(reply
            .get("continue")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_host_hpo_cli(
    plan_path: &Path,
    envelope_path: &Path,
    request_path: &Path,
    operator_adapter: &Path,
    operator_persistent: bool,
    optimizer_adapter: &Path,
    parallel_trials: usize,
    checkpoint_path: Option<&Path>,
    output: Option<&Path>,
    timeout: Duration,
    operator_timeout: Duration,
) -> Result<()> {
    if parallel_trials == 0 {
        bail!("--parallel-trials must be positive");
    }
    let plan: dag_ml_core::ExecutionPlan =
        read_json(&plan_path.to_path_buf(), "HPO execution plan")?;
    plan.validate()?;
    let envelope: ExternalDataPlanEnvelope =
        read_json(&envelope_path.to_path_buf(), "HPO data envelope")?;
    // The core HPO entry admits the FoldSet against the provider relations.
    envelope.validate()?;
    let request: HostHpoSearchRequest = read_json(&request_path.to_path_buf(), "HPO request")?;
    let provider_factory = CliHpoProviderFactory {
        envelope: envelope.clone(),
    };
    let controller_factory = CliHpoControllerFactory {
        plan: plan.clone(),
        adapter: operator_adapter.to_path_buf(),
        persistent: operator_persistent,
        timeout: operator_timeout,
    };
    let optimizer = Rc::new(RefCell::new(CliHpoOptimizer::spawn(
        optimizer_adapter,
        timeout,
    )?));
    let saved: Option<HostHpoCheckpoint> = checkpoint_path
        .filter(|path| path.exists())
        .map(|path| read_json(&path.to_path_buf(), "HPO checkpoint"))
        .transpose()?;
    let init = optimizer.borrow_mut().call(serde_json::json!({
        "operation": "init", "request": request, "checkpoint": saved,
    }))?;
    let prepared: Option<HostHpoCheckpoint> = decode_hpo_adapter_value(
        init.get("prepared_checkpoint")
            .cloned()
            .unwrap_or(serde_json::Value::Null),
    )?;
    let interrupted = decode_hpo_adapter_value(
        init.get("interrupted")
            .cloned()
            .unwrap_or_else(|| serde_json::json!([])),
    )?;
    let saved = match saved {
        Some(saved) => Some(saved.recover_interrupted_trials(prepared, interrupted)?),
        None if prepared.is_none() && interrupted.is_empty() => None,
        None => {
            bail!("HPO optimizer returned interrupted trials without a native checkpoint file")
        }
    };
    let mut proposals = CliHpoProposals(optimizer.clone());
    let scheduler = SequentialScheduler;
    let result = if let Some(checkpoint_path) = checkpoint_path {
        let options = HostHpoResumeOptions::from_envelope(&envelope, saved)?;
        let mut progress = CliHpoProgress {
            optimizer,
            checkpoint_path: checkpoint_path.to_path_buf(),
        };
        if parallel_trials > 1 {
            serde_json::to_value(
                scheduler.execute_resumable_parallel_host_hpo_search_with_candidate_factories(
                    &plan,
                    &provider_factory,
                    &controller_factory,
                    &request,
                    &mut proposals,
                    parallel_trials,
                    &options,
                    &mut progress,
                )?,
            )?
        } else {
            let provider = InMemoryDataProvider::with_envelope(
                ControllerId::new("controller:data.provider")?,
                envelope,
            )?;
            serde_json::to_value(
                scheduler.execute_resumable_host_hpo_search_with_candidate_factories(
                    &plan,
                    &RuntimeControllerRegistry::new(),
                    &provider,
                    &provider_factory,
                    &controller_factory,
                    &request,
                    &mut proposals,
                    &options,
                    &mut progress,
                )?,
            )?
        }
    } else if parallel_trials > 1 {
        serde_json::to_value(
            scheduler.execute_parallel_host_hpo_search_with_candidate_factories(
                &plan,
                &provider_factory,
                &controller_factory,
                &request,
                &mut proposals,
                parallel_trials,
            )?,
        )?
    } else {
        let provider = InMemoryDataProvider::with_envelope(
            ControllerId::new("controller:data.provider")?,
            envelope,
        )?;
        serde_json::to_value(scheduler.execute_host_hpo_search_with_candidate_factories(
            &plan,
            &RuntimeControllerRegistry::new(),
            &provider,
            &provider_factory,
            &controller_factory,
            &request,
            &mut proposals,
        )?)?
    };
    let bytes = serde_json::to_vec_pretty(&result)?;
    if let Some(path) = output {
        std::fs::write(path, bytes)
            .with_context(|| format!("write HPO result {}", path.display()))?;
    } else {
        println!("{}", String::from_utf8(bytes)?);
    }
    Ok(())
}
