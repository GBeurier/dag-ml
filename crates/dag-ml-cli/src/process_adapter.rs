//! One-shot and persistent JSONL controller adapters, including worker lifetime and timeouts.

use super::*;

const PROCESS_ADAPTER_DESCRIPTION_SCHEMA_VERSION: u32 = 1;
const PROCESS_ADAPTER_PROTOCOL: &str = "dag-ml-process-adapter";
const PROCESS_ADAPTER_MODE_ONE_SHOT: &str = "one_shot";
const PROCESS_ADAPTER_MODE_JSONL: &str = "jsonl";
const PROCESS_ADAPTER_CAP_NODE_TASK_JSON: &str = "node_task_json_v1";
const PROCESS_ADAPTER_CAP_NODE_RESULT_JSON: &str = "node_result_json_v1";
const PROCESS_ADAPTER_CAP_CONTROL_FRAMES: &str = "control_frames_v1";
const PROCESS_ADAPTER_CAP_PARALLEL_INVOCATION: &str = "parallel_invocation_v1";
const PROCESS_ADAPTER_CAP_PERSISTENT_WORKERS: &str = "persistent_workers";
const PROCESS_ADAPTER_CAP_WORKER_ENV: &str = "worker_env";
const PROCESS_ADAPTER_CAP_PORTABLE_ARTIFACT_BRIDGE: &str = "portable_artifact_bridge_v1";
const PROCESS_ADAPTER_FRAME_SCHEMA_VERSION: u32 = 1;
/// Bounded retry budget for adapter `spawn`/`output` calls that transiently
/// fail with `ENOENT`/`EACCES` because the host just wrote+chmod'd the shim
/// (a fork/exec race that self-heals on the next attempt).
pub(super) const PROCESS_ADAPTER_SPAWN_MAX_ATTEMPTS: usize = 5;
/// Base backoff between transient spawn retries; the delay escalates linearly
/// per attempt (10ms, 20ms, 30ms, ...), capped by the attempt budget.
const PROCESS_ADAPTER_SPAWN_RETRY_BASE: Duration = Duration::from_millis(10);

struct ProcessRuntimeController {
    id: ControllerId,
    adapter: PathBuf,
    config: ProcessAdapterRuntimeConfig,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProcessAdapterDescription {
    schema_version: u32,
    protocol: String,
    adapter_id: String,
    supported_modes: BTreeSet<String>,
    capabilities: BTreeSet<String>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ProcessAdapterRuntimeConfig {
    pub(super) process_workers: usize,
    pub(super) timeout: Duration,
    pub(super) retries: usize,
}

pub(super) struct PersistentProcessRuntimeController {
    pub(super) id: ControllerId,
    pub(super) adapter: PathBuf,
    pub(super) config: ProcessAdapterRuntimeConfig,
    pub(super) sessions: Vec<Mutex<PersistentProcessSession>>,
    pub(super) portable_artifact_bridge: bool,
    pub(super) refit_artifact_workers: Mutex<BTreeMap<ArtifactId, usize>>,
    pub(super) hydrated_artifact_workers: Mutex<BTreeMap<HandleRef, usize>>,
}

pub(super) struct PersistentProcessSession {
    child: Child,
    stdin: ChildStdin,
    stdout_rx: Receiver<PersistentReadEvent>,
    close_timeout: Duration,
}

pub(super) enum PersistentReadEvent {
    Line(String),
    Eof,
    Error(std::io::Error),
}

struct PersistentWorkerFailure {
    restartable: bool,
    message: String,
    /// Text of the operator, for an error frame with the code `operator_failure`.
    operator_error: Option<String>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ProcessAdapterRequestFrame<'a> {
    Init {
        schema_version: u32,
        controller_id: &'a str,
        worker_index: usize,
        worker_count: usize,
    },
    Task {
        schema_version: u32,
        task: &'a NodeTask,
    },
    PortableArtifact {
        schema_version: u32,
        task: &'a PortableArtifactBridgeTask,
    },
    Close {
        schema_version: u32,
    },
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ProcessAdapterResponseFrame {
    Ack {
        schema_version: u32,
        status: String,
    },
    Result {
        schema_version: u32,
        result: Box<NodeResult>,
    },
    PortableArtifact {
        schema_version: u32,
        result: PortableArtifactBridgeResult,
    },
    Error {
        schema_version: u32,
        error: ProcessAdapterErrorFrame,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct ProcessAdapterErrorFrame {
    code: String,
    message: String,
    #[serde(default)]
    retryable: bool,
}

impl ProcessAdapterResponseFrame {
    fn kind(&self) -> &'static str {
        match self {
            Self::Ack { .. } => "ack",
            Self::Result { .. } => "result",
            Self::PortableArtifact { .. } => "portable_artifact",
            Self::Error { .. } => "error",
        }
    }
}

impl PersistentWorkerFailure {
    fn restartable(message: impl Into<String>) -> Self {
        Self {
            restartable: true,
            message: message.into(),
            operator_error: None,
        }
    }

    fn terminal(message: impl Into<String>) -> Self {
        Self {
            restartable: false,
            message: message.into(),
            operator_error: None,
        }
    }
}

fn decode_process_adapter_json<T: serde::de::DeserializeOwned + Serialize>(
    raw: &str,
    label: &str,
) -> std::result::Result<T, String> {
    dag_ml_core::deserialize_external_contract(raw, label, DagMlError::RuntimeValidation).map_err(
        |error| match error {
            DagMlError::RuntimeValidation(reason) => reason,
            DagMlError::Serialization(error) => format!("{label}: {error}"),
            error => error.to_string(),
        },
    )
}

pub(super) fn execute_staged_selection_process(
    request: &Path,
    adapter: &Path,
    output: &Path,
    process_timeout_ms: u64,
) -> Result<()> {
    let request_json = std::fs::read_to_string(request).context("read staged selection request")?;
    let request = dag_ml_core::parse_staged_selection_request(&request_json)?;
    let controller = ControllerId::new("controller:staged.selection")?;
    let timeout = Duration::from_millis(process_timeout_ms);
    let mut session = None;
    let outcome = dag_ml_core::execute_staged_selection(&request, |task| {
        let session = match &mut session {
            Some(session) => session,
            slot => slot.insert(PersistentProcessSession::spawn(
                &controller,
                adapter,
                0,
                1,
                timeout,
            )?),
        };
        let line = session
            .write_json_line(&controller, task)
            .and_then(|_| session.read_response_line(&controller, adapter, timeout))
            .map_err(|error| DagMlError::RuntimeValidation(error.message))?;
        dag_ml_core::deserialize_external_contract(
            &line,
            "staged selection result",
            DagMlError::RuntimeValidation,
        )
    })?;
    std::fs::write(output, serde_json::to_vec_pretty(&outcome)?)
        .context("write staged selection outcome")
}

impl PersistentProcessSession {
    pub(super) fn spawn(
        controller_id: &ControllerId,
        adapter: &Path,
        worker_index: usize,
        worker_count: usize,
        timeout: Duration,
    ) -> dag_ml_core::Result<Self> {
        Self::start(
            controller_id,
            adapter,
            worker_index,
            worker_count,
            timeout,
            process_adapter_command(adapter, ProcessAdapterMode::Jsonl),
        )
    }

    fn start(
        controller_id: &ControllerId,
        adapter: &Path,
        worker_index: usize,
        worker_count: usize,
        timeout: Duration,
        mut command: ProcessCommand,
    ) -> dag_ml_core::Result<Self> {
        command.stdin(Stdio::piped());
        command.stdout(Stdio::piped());
        command.stderr(Stdio::inherit());
        worker_identity(&mut command, controller_id, worker_index, worker_count);
        let mut child = spawn_adapter_with_retry(|| command.spawn()).map_err(|err| {
            DagMlError::RuntimeValidation(format!(
                "controller `{controller_id}` failed to spawn persistent adapter `{}` worker {worker_index}/{worker_count} after {PROCESS_ADAPTER_SPAWN_MAX_ATTEMPTS} attempt(s): {err}",
                adapter.display()
            ))
        })?;
        let stdin = child.stdin.take().ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "controller `{controller_id}` persistent adapter worker {worker_index}/{worker_count} stdin was not available"
            ))
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            DagMlError::RuntimeValidation(format!(
                "controller `{controller_id}` persistent adapter worker {worker_index}/{worker_count} stdout was not available"
            ))
        })?;
        let mut session = Self {
            child,
            stdin,
            stdout_rx: spawn_persistent_stdout_reader(stdout),
            close_timeout: if timeout.is_zero() {
                Duration::from_millis(250)
            } else {
                timeout.min(Duration::from_millis(250))
            },
        };
        session
            .init(controller_id, adapter, worker_index, worker_count, timeout)
            .map_err(|failure| {
                session.terminate();
                DagMlError::RuntimeValidation(format!(
                    "controller `{controller_id}` failed to initialize persistent adapter `{}` worker {worker_index}/{worker_count}: {}",
                    adapter.display(),
                    failure.message
                ))
            })?;
        Ok(session)
    }

    fn init(
        &mut self,
        controller_id: &ControllerId,
        adapter: &Path,
        worker_index: usize,
        worker_count: usize,
        timeout: Duration,
    ) -> Result<(), PersistentWorkerFailure> {
        self.write_json_line(
            controller_id,
            ProcessAdapterRequestFrame::Init {
                schema_version: PROCESS_ADAPTER_FRAME_SCHEMA_VERSION,
                controller_id: controller_id.as_str(),
                worker_index,
                worker_count,
            },
        )?;
        match self.read_response_frame(controller_id, adapter, timeout)? {
            ProcessAdapterResponseFrame::Ack {
                schema_version,
                status,
            } if schema_version == PROCESS_ADAPTER_FRAME_SCHEMA_VERSION
                && status == "initialized" =>
            {
                Ok(())
            }
            ProcessAdapterResponseFrame::Error {
                schema_version,
                error,
            } if schema_version == PROCESS_ADAPTER_FRAME_SCHEMA_VERSION => {
                Err(PersistentWorkerFailure {
                    restartable: error.retryable,
                    message: format!(
                        "adapter init returned error `{}`: {}",
                        error.code, error.message
                    ),
                    operator_error: None,
                })
            }
            frame => Err(PersistentWorkerFailure::terminal(format!(
                "adapter init returned unexpected frame `{}`",
                frame.kind()
            ))),
        }
    }

    fn invoke_once(
        &mut self,
        controller_id: &ControllerId,
        adapter: &Path,
        task: &NodeTask,
        timeout: Duration,
    ) -> Result<NodeResult, PersistentWorkerFailure> {
        self.write_json_line(
            controller_id,
            ProcessAdapterRequestFrame::Task {
                schema_version: PROCESS_ADAPTER_FRAME_SCHEMA_VERSION,
                task,
            },
        )?;
        match self.read_response_frame(controller_id, adapter, timeout)? {
            ProcessAdapterResponseFrame::Result {
                schema_version,
                result,
            } if schema_version == PROCESS_ADAPTER_FRAME_SCHEMA_VERSION => Ok(*result),
            ProcessAdapterResponseFrame::Error {
                schema_version,
                error,
            } if schema_version == PROCESS_ADAPTER_FRAME_SCHEMA_VERSION => {
                Err(PersistentWorkerFailure {
                    restartable: error.retryable,
                    message: format!(
                        "adapter task returned error `{}`: {}",
                        error.code, error.message
                    ),
                    operator_error: (error.code == "operator_failure").then_some(error.message),
                })
            }
            frame => Err(PersistentWorkerFailure::terminal(format!(
                "adapter task returned unexpected frame `{}`",
                frame.kind()
            ))),
        }
    }

    fn invoke_portable_artifact(
        &mut self,
        controller_id: &ControllerId,
        adapter: &Path,
        task: &PortableArtifactBridgeTask,
        timeout: Duration,
    ) -> Result<PortableArtifactBridgeResult, PersistentWorkerFailure> {
        self.write_json_line(
            controller_id,
            ProcessAdapterRequestFrame::PortableArtifact {
                schema_version: PROCESS_ADAPTER_FRAME_SCHEMA_VERSION,
                task,
            },
        )?;
        match self.read_response_frame(controller_id, adapter, timeout)? {
            ProcessAdapterResponseFrame::PortableArtifact {
                schema_version,
                result,
            } if schema_version == PROCESS_ADAPTER_FRAME_SCHEMA_VERSION => Ok(result),
            ProcessAdapterResponseFrame::Error {
                schema_version,
                error,
            } if schema_version == PROCESS_ADAPTER_FRAME_SCHEMA_VERSION => {
                Err(PersistentWorkerFailure::terminal(format!(
                    "adapter portable artifact operation returned error `{}`: {}",
                    error.code, error.message
                )))
            }
            frame => Err(PersistentWorkerFailure::terminal(format!(
                "adapter portable artifact operation returned unexpected frame `{}`",
                frame.kind()
            ))),
        }
    }

    fn write_json_line<T: Serialize>(
        &mut self,
        controller_id: &ControllerId,
        value: T,
    ) -> Result<(), PersistentWorkerFailure> {
        serde_json::to_writer(&mut self.stdin, &value).map_err(|err| {
            PersistentWorkerFailure::terminal(format!(
                "controller `{controller_id}` failed to serialize persistent adapter JSON: {err}"
            ))
        })?;
        self.stdin.write_all(b"\n").map_err(|err| {
            PersistentWorkerFailure::restartable(format!(
                "controller `{controller_id}` failed to write persistent adapter JSON: {err}"
            ))
        })?;
        self.stdin.flush().map_err(|err| {
            PersistentWorkerFailure::restartable(format!(
                "controller `{controller_id}` failed to flush persistent adapter JSON: {err}"
            ))
        })
    }

    fn read_response_frame(
        &mut self,
        controller_id: &ControllerId,
        adapter: &Path,
        timeout: Duration,
    ) -> Result<ProcessAdapterResponseFrame, PersistentWorkerFailure> {
        let line = self.read_response_line(controller_id, adapter, timeout)?;
        decode_process_adapter_json(&line, "process adapter response frame").map_err(|reason| {
            let frame: serde_json::Value = serde_json::from_str(&line).unwrap_or_default();
            PersistentWorkerFailure {
                operator_error: dag_ml_core::null_predictions(&frame["result"]),
                ..PersistentWorkerFailure::terminal(format!(
                    "controller `{controller_id}` persistent adapter `{}` returned invalid response frame JSON: {reason}",
                    adapter.display()
                ))
            }
        })
    }

    fn read_response_line(
        &mut self,
        controller_id: &ControllerId,
        adapter: &Path,
        timeout: Duration,
    ) -> Result<String, PersistentWorkerFailure> {
        let response = if timeout.is_zero() {
            self.stdout_rx
                .recv()
                .map_err(|_| RecvTimeoutError::Disconnected)
        } else {
            self.stdout_rx.recv_timeout(timeout)
        };
        match response {
            Ok(PersistentReadEvent::Line(line)) => Ok(line),
            Ok(PersistentReadEvent::Eof) => {
                let status = self
                    .child
                    .try_wait()
                    .map(|status| status.map(|status| status.to_string()))
                    .unwrap_or_else(|err| Some(format!("status unavailable: {err}")))
                    .unwrap_or_else(|| "still running".to_string());
                Err(PersistentWorkerFailure::restartable(format!(
                    "controller `{controller_id}` persistent adapter `{}` returned EOF ({status})",
                    adapter.display()
                )))
            }
            Ok(PersistentReadEvent::Error(err)) if err.kind() == std::io::ErrorKind::InvalidData => {
                Err(PersistentWorkerFailure::terminal(format!(
                    "controller `{controller_id}` persistent adapter `{}` returned invalid response frame JSON: process adapter response frame is not valid UTF-8: {err}",
                    adapter.display()
                )))
            }
            Ok(PersistentReadEvent::Error(err)) => {
                Err(PersistentWorkerFailure::restartable(format!(
                    "controller `{controller_id}` failed to read persistent adapter `{}`: {err}",
                    adapter.display()
                )))
            }
            Err(RecvTimeoutError::Timeout) => {
                self.terminate();
                Err(PersistentWorkerFailure::restartable(format!(
                    "controller `{controller_id}` persistent adapter `{}` timed out after {} ms",
                    adapter.display(),
                    timeout.as_millis()
                )))
            }
            Err(RecvTimeoutError::Disconnected) => {
                Err(PersistentWorkerFailure::restartable(format!(
                    "controller `{controller_id}` persistent adapter `{}` stdout reader disconnected",
                    adapter.display()
                )))
            }
        }
    }

    fn terminate(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn close_gracefully(&mut self) {
        let Ok(controller_id) = ControllerId::new("controller:process.close") else {
            return;
        };
        if self
            .write_json_line(
                &controller_id,
                ProcessAdapterRequestFrame::Close {
                    schema_version: PROCESS_ADAPTER_FRAME_SCHEMA_VERSION,
                },
            )
            .is_err()
        {
            return;
        }
        let _ = self.stdout_rx.recv_timeout(self.close_timeout);
    }
}

impl Drop for PersistentProcessSession {
    fn drop(&mut self) {
        self.close_gracefully();
        self.terminate();
    }
}

pub(super) fn spawn_persistent_stdout_reader(stdout: ChildStdout) -> Receiver<PersistentReadEvent> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => {
                    let _ = tx.send(PersistentReadEvent::Eof);
                    break;
                }
                Ok(_) => {
                    if tx.send(PersistentReadEvent::Line(line)).is_err() {
                        break;
                    }
                }
                Err(err) => {
                    let _ = tx.send(PersistentReadEvent::Error(err));
                    break;
                }
            }
        }
    });
    rx
}

fn spawn_pipe_reader<R>(mut reader: R) -> std::thread::JoinHandle<std::io::Result<Vec<u8>>>
where
    R: Read + Send + 'static,
{
    std::thread::spawn(move || {
        let mut buffer = Vec::new();
        reader.read_to_end(&mut buffer)?;
        Ok(buffer)
    })
}

fn join_pipe_reader(
    handle: std::thread::JoinHandle<std::io::Result<Vec<u8>>>,
    controller_id: &ControllerId,
    adapter: &Path,
    stream_name: &str,
) -> dag_ml_core::Result<Vec<u8>> {
    handle
        .join()
        .map_err(|_| {
            DagMlError::RuntimeValidation(format!(
                "controller `{controller_id}` adapter `{}` {stream_name} reader panicked",
                adapter.display()
            ))
        })?
        .map_err(|err| {
            DagMlError::RuntimeValidation(format!(
                "controller `{controller_id}` failed to read adapter `{}` {stream_name}: {err}",
                adapter.display()
            ))
        })
}

fn wait_with_output_timeout(
    mut child: Child,
    timeout: Duration,
    controller_id: &ControllerId,
    adapter: &Path,
) -> dag_ml_core::Result<std::process::Output> {
    let stdout = child.stdout.take().ok_or_else(|| {
        DagMlError::RuntimeValidation(format!(
            "controller `{controller_id}` adapter `{}` stdout was not available",
            adapter.display()
        ))
    })?;
    let stderr = child.stderr.take().ok_or_else(|| {
        DagMlError::RuntimeValidation(format!(
            "controller `{controller_id}` adapter `{}` stderr was not available",
            adapter.display()
        ))
    })?;
    let stdout_reader = spawn_pipe_reader(stdout);
    let stderr_reader = spawn_pipe_reader(stderr);
    if timeout.is_zero() {
        let status = match child.wait() {
            Ok(status) => status,
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = join_pipe_reader(stdout_reader, controller_id, adapter, "stdout");
                let _ = join_pipe_reader(stderr_reader, controller_id, adapter, "stderr");
                return Err(DagMlError::RuntimeValidation(format!(
                    "controller `{controller_id}` failed while waiting for adapter `{}`: {err}",
                    adapter.display()
                )));
            }
        };
        let stdout = join_pipe_reader(stdout_reader, controller_id, adapter, "stdout")?;
        let stderr = join_pipe_reader(stderr_reader, controller_id, adapter, "stderr")?;
        return Ok(std::process::Output {
            status,
            stdout,
            stderr,
        });
    }
    let started_at = Instant::now();

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let stdout = join_pipe_reader(stdout_reader, controller_id, adapter, "stdout")?;
                let stderr = join_pipe_reader(stderr_reader, controller_id, adapter, "stderr")?;
                return Ok(std::process::Output {
                    status,
                    stdout,
                    stderr,
                });
            }
            Ok(None) => {}
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = join_pipe_reader(stdout_reader, controller_id, adapter, "stdout");
                let _ = join_pipe_reader(stderr_reader, controller_id, adapter, "stderr");
                return Err(DagMlError::RuntimeValidation(format!(
                    "controller `{controller_id}` failed while waiting for adapter `{}`: {err}",
                    adapter.display()
                )));
            }
        }

        let elapsed = started_at.elapsed();
        if elapsed >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            let _ = join_pipe_reader(stdout_reader, controller_id, adapter, "stdout");
            let _ = join_pipe_reader(stderr_reader, controller_id, adapter, "stderr");
            return Err(DagMlError::RuntimeValidation(format!(
                "controller `{controller_id}` adapter `{}` timed out after {} ms",
                adapter.display(),
                timeout.as_millis()
            )));
        }
        std::thread::sleep((timeout - elapsed).min(Duration::from_millis(10)));
    }
}

impl RuntimeController for ProcessRuntimeController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> dag_ml_core::Result<NodeResult> {
        let mut command = process_adapter_command(&self.adapter, ProcessAdapterMode::OneShot);
        command.stdin(Stdio::piped());
        command.stdout(Stdio::piped());
        command.stderr(Stdio::piped());

        let mut child = spawn_adapter_with_retry(|| command.spawn()).map_err(|err| {
            DagMlError::RuntimeValidation(format!(
                "controller `{}` failed to spawn adapter `{}` after {PROCESS_ADAPTER_SPAWN_MAX_ATTEMPTS} attempt(s): {err}",
                self.id,
                self.adapter.display()
            ))
        })?;

        let written = (|| -> dag_ml_core::Result<()> {
            let mut stdin = child.stdin.take().ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "controller `{}` adapter stdin was not available",
                    self.id
                ))
            })?;
            serde_json::to_writer(&mut stdin, task).map_err(|err| {
                DagMlError::RuntimeValidation(format!(
                    "controller `{}` failed to serialize task JSON: {err}",
                    self.id
                ))
            })?;
            stdin.write_all(b"\n").map_err(|err| {
                DagMlError::RuntimeValidation(format!(
                    "controller `{}` failed to write task JSON: {err}",
                    self.id
                ))
            })?;
            Ok(())
        })();
        if let Err(error) = written {
            let _ = child.kill();
            let diagnostic = child
                .wait_with_output()
                .ok()
                .map(|output| String::from_utf8_lossy(&output.stderr).trim().to_string())
                .unwrap_or_default();
            return Err(DagMlError::RuntimeValidation(format!(
                "{error}; adapter stderr: {diagnostic}"
            )));
        }

        let output = wait_with_output_timeout(child, self.config.timeout, &self.id, &self.adapter)?;
        if !output.status.success() {
            return Err(DagMlError::RuntimeValidation(format!(
                "controller `{}` adapter `{}` exited with status {}: {}",
                self.id,
                self.adapter.display(),
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        if output.stdout.is_empty() {
            return Err(DagMlError::RuntimeValidation(format!(
                "controller `{}` adapter `{}` returned empty stdout",
                self.id,
                self.adapter.display()
            )));
        }
        let raw = std::str::from_utf8(&output.stdout).map_err(|err| {
            DagMlError::RuntimeValidation(format!(
                "controller `{}` adapter `{}` returned invalid NodeResult JSON: process adapter NodeResult is not valid UTF-8: {err}",
                self.id,
                self.adapter.display()
            ))
        })?;
        decode_process_adapter_json(raw, "process adapter NodeResult").map_err(|reason| {
            DagMlError::RuntimeValidation(format!(
                "controller `{}` adapter `{}` returned invalid NodeResult JSON: {reason}",
                self.id,
                self.adapter.display()
            ))
        })
    }

    fn create_tuner_session(
        &self,
        task: &dag_ml_core::RuntimeHpoCampaignTask,
        _context: &dag_ml_core::RuntimeHpoExecutionContext,
    ) -> dag_ml_core::Result<Box<dyn RuntimeTunerSession>> {
        Err(DagMlError::RuntimeValidation(format!(
            "process adapter controller `{}` cannot create a native HPO tuner session for node `{}`; the process-adapter protocol does not attest optimizer state, trial history, checkpoints, or terminalization",
            self.id, task.target_node_id
        )))
    }
}

impl RuntimeController for PersistentProcessRuntimeController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> dag_ml_core::Result<NodeResult> {
        if self.sessions.is_empty() {
            return Err(DagMlError::RuntimeValidation(format!(
                "controller `{}` persistent adapter pool has no workers",
                self.id
            )));
        }
        let worker_index = process_worker_index_for_task(task, self.sessions.len());
        let mut session = self.sessions[worker_index].lock().map_err(|_| {
            DagMlError::RuntimeValidation(format!(
                "controller `{}` persistent adapter worker {worker_index}/{} is poisoned",
                self.id, self.config.process_workers
            ))
        })?;
        for attempt in 0..=self.config.retries {
            match session.invoke_once(&self.id, &self.adapter, task, self.config.timeout) {
                Ok(result) => {
                    if task.phase == Phase::Refit && !result.artifact_handles.is_empty() {
                        let mut owners = self.refit_artifact_workers.lock().map_err(|_| {
                            DagMlError::RuntimeValidation(format!(
                                "controller `{}` REFIT artifact worker registry is poisoned",
                                self.id
                            ))
                        })?;
                        for artifact_id in result.artifact_handles.keys() {
                            if owners
                                .insert(artifact_id.clone(), worker_index)
                                .is_some_and(|old| old != worker_index)
                            {
                                return Err(DagMlError::RuntimeValidation(format!(
                                    "controller `{}` emitted REFIT artifact `{artifact_id}` from multiple workers",
                                    self.id
                                )));
                            }
                        }
                    }
                    return Ok(result);
                }
                Err(failure) => {
                    if failure.restartable {
                        session.terminate();
                        if attempt < self.config.retries {
                            let lost_refit = self
                                .refit_artifact_workers
                                .lock()
                                .map_err(|_| {
                                    DagMlError::RuntimeValidation(
                                        "artifact registry lock poisoned".into(),
                                    )
                                })?
                                .values()
                                .any(|owner| *owner == worker_index);
                            let lost_hydrated = self
                                .hydrated_artifact_workers
                                .lock()
                                .map_err(|_| {
                                    DagMlError::RuntimeValidation(
                                        "hydration registry lock poisoned".into(),
                                    )
                                })?
                                .values()
                                .any(|owner| *owner == worker_index);
                            if lost_refit || lost_hydrated {
                                return Err(DagMlError::RuntimeValidation(format!("{}; artifact lost on worker restart; cannot retry a worker holding fitted artifacts", failure.message)));
                            }
                            let replacement = PersistentProcessSession::spawn(
                                &self.id,
                                &self.adapter,
                                worker_index,
                                self.config.process_workers,
                                self.config.timeout,
                            )
                            .map_err(|restart_err| {
                                DagMlError::RuntimeValidation(format!(
                                    "{}; additionally failed to restart persistent worker {}/{}: {restart_err}",
                                    failure.message, worker_index, self.config.process_workers
                                ))
                            })?;
                            *session = replacement;
                            continue;
                        }
                    }
                    let message = format!("{} after {} attempt(s)", failure.message, attempt + 1);
                    return Err(match failure.operator_error {
                        Some(error) => DagMlError::operator_failure(message, &error),
                        None => DagMlError::RuntimeValidation(message),
                    });
                }
            }
        }
        Err(DagMlError::RuntimeValidation(format!(
            "controller `{}` persistent adapter `{}` exhausted retry budget",
            self.id,
            self.adapter.display()
        )))
    }

    fn export_artifact_payload(
        &self,
        artifact_id: &ArtifactId,
    ) -> dag_ml_core::Result<Option<dag_ml_core::StateBytes>> {
        if !self.portable_artifact_bridge {
            return Ok(None);
        }
        let worker_index = self
            .refit_artifact_workers
            .lock()
            .map_err(|_| {
                DagMlError::RuntimeValidation(format!(
                    "controller `{}` REFIT artifact worker registry is poisoned",
                    self.id
                ))
            })?
            .get(artifact_id)
            .copied()
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "controller `{}` has no live worker for REFIT artifact `{artifact_id}`",
                    self.id
                ))
            })?;
        let mut session = self.sessions[worker_index].lock().map_err(|_| {
            DagMlError::RuntimeValidation(format!(
                "controller `{}` portable artifact worker is poisoned",
                self.id
            ))
        })?;
        let task = PortableArtifactBridgeTask::ExportArtifactPayload {
            schema_version: dag_ml_core::PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
            artifact_id: artifact_id.clone(),
        };
        match session
            .invoke_portable_artifact(&self.id, &self.adapter, &task, self.config.timeout)
            .map_err(|failure| DagMlError::RuntimeValidation(failure.message))?
        {
            PortableArtifactBridgeResult::ExportedArtifactPayload {
                schema_version,
                payload,
            } if schema_version == dag_ml_core::PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION => {
                Ok(Some(payload.into()))
            }
            other => Err(DagMlError::RuntimeValidation(format!(
                "controller `{}` returned unexpected portable artifact export result {other:?}",
                self.id
            ))),
        }
    }

    fn hydrate_artifact_payload(
        &self,
        request: &ArtifactMaterializationRequest,
        payload: &dag_ml_core::StateBytes,
    ) -> dag_ml_core::Result<HandleRef> {
        if !self.portable_artifact_bridge {
            return Err(DagMlError::RuntimeValidation(format!(
                "controller `{}` adapter lacks `{PROCESS_ADAPTER_CAP_PORTABLE_ARTIFACT_BRIDGE}`",
                self.id
            )));
        }
        let variant = request
            .variant_id
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_else(|| "base".to_string());
        let worker_index = (stable_handle(&format!("{}:{variant}", request.node_id)) as usize)
            % self.sessions.len();
        let task = PortableArtifactBridgeTask::HydrateArtifactPayload {
            schema_version: dag_ml_core::PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
            request: Box::new(request.clone()),
            payload: payload.to_vec(),
        };
        let mut session = self.sessions[worker_index].lock().map_err(|_| {
            DagMlError::RuntimeValidation(format!(
                "controller `{}` portable artifact worker is poisoned",
                self.id
            ))
        })?;
        let handle = match session
            .invoke_portable_artifact(&self.id, &self.adapter, &task, self.config.timeout)
            .map_err(|failure| DagMlError::RuntimeValidation(failure.message))?
        {
            PortableArtifactBridgeResult::HydratedArtifactPayload {
                schema_version,
                handle,
            } if schema_version == dag_ml_core::PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION => handle,
            other => {
                return Err(DagMlError::RuntimeValidation(format!(
                "controller `{}` returned unexpected portable artifact hydrate result {other:?}",
                self.id
            )))
            }
        };
        if handle.owner_controller != self.id
            || !matches!(handle.kind, HandleKind::Model | HandleKind::Artifact)
        {
            return Err(DagMlError::RuntimeValidation(format!(
                "controller `{}` returned an invalid hydrated artifact handle",
                self.id
            )));
        }
        self.hydrated_artifact_workers
            .lock()
            .map_err(|_| {
                DagMlError::RuntimeValidation(format!(
                    "controller `{}` hydrated artifact worker registry is poisoned",
                    self.id
                ))
            })?
            .insert(handle.clone(), worker_index);
        Ok(handle)
    }

    fn release_hydrated_artifact_payload(&self, handle: &HandleRef) -> dag_ml_core::Result<()> {
        let worker_index = self
            .hydrated_artifact_workers
            .lock()
            .map_err(|_| {
                DagMlError::RuntimeValidation(format!(
                    "controller `{}` hydrated artifact worker registry is poisoned",
                    self.id
                ))
            })?
            .remove(handle)
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "controller `{}` has no live worker for hydrated artifact handle {}",
                    self.id, handle.handle
                ))
            })?;
        let task = PortableArtifactBridgeTask::ReleaseHydratedArtifactPayload {
            schema_version: dag_ml_core::PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION,
            handle: handle.clone(),
        };
        let mut session = self.sessions[worker_index].lock().map_err(|_| {
            DagMlError::RuntimeValidation(format!(
                "controller `{}` portable artifact worker is poisoned",
                self.id
            ))
        })?;
        match session
            .invoke_portable_artifact(&self.id, &self.adapter, &task, self.config.timeout)
            .map_err(|failure| DagMlError::RuntimeValidation(failure.message))?
        {
            PortableArtifactBridgeResult::ReleasedHydratedArtifactPayload { schema_version }
                if schema_version == dag_ml_core::PORTABLE_ARTIFACT_BRIDGE_SCHEMA_VERSION =>
            {
                Ok(())
            }
            other => Err(DagMlError::RuntimeValidation(format!(
                "controller `{}` returned unexpected portable artifact release result {other:?}",
                self.id
            ))),
        }
    }

    fn create_tuner_session(
        &self,
        task: &dag_ml_core::RuntimeHpoCampaignTask,
        _context: &dag_ml_core::RuntimeHpoExecutionContext,
    ) -> dag_ml_core::Result<Box<dyn RuntimeTunerSession>> {
        Err(DagMlError::RuntimeValidation(format!(
            "persistent process adapter controller `{}` cannot create a native HPO tuner session for node `{}`; the process-adapter protocol does not attest optimizer state, trial history, checkpoints, or terminalization",
            self.id, task.target_node_id
        )))
    }
}

fn worker_identity(
    command: &mut ProcessCommand,
    controller_id: &ControllerId,
    worker_index: usize,
    worker_count: usize,
) {
    command.env("DAG_ML_CONTROLLER_ID", controller_id.as_str());
    command.env("DAG_ML_PROCESS_WORKER_INDEX", worker_index.to_string());
    command.env("DAG_ML_PROCESS_WORKER_COUNT", worker_count.to_string());
}

/// Launch paths are local CLI arguments, never fields on a plan or package.
#[derive(Debug, clap::Args)]
#[group(required = true, multiple = false)]
pub(super) struct AdapterSelection {
    /// One adapter serving all controllers.
    #[arg(long)]
    adapter: Option<PathBuf>,
    /// Repeat for each controller. Requires absolute, allowlisted executable launchers.
    #[arg(long, value_name = "ID=PATH")]
    controller_adapter: Vec<String>,
}

impl AdapterSelection {
    pub(super) fn start(
        self,
        plan: &dag_ml_core::ExecutionPlan,
        config: ProcessAdapterRuntimeConfig,
        scheduler: SchedulerConfig,
        replay: bool,
    ) -> Result<RuntimeControllerRegistry> {
        if let Some(adapter) = self.adapter {
            if replay {
                require_portable_process_adapter(&adapter)?;
            }
            return process_runtime_controllers_for_mode(plan, adapter, true, config, scheduler);
        }
        if !cfg!(unix) {
            bail!("controller-specific process launchers require POSIX");
        }
        let allow = std::env::var_os("DAGML_ADAPTER_ALLOWLIST").unwrap_or_default();
        let routes = controller_launchers(
            &self.controller_adapter,
            plan.controller_manifests.keys(),
            &allow,
        )?;
        // These commands use exactly one persistent worker per controller.
        // Validate every description before opening the first stateful session.
        validate_process_runtime_config(true, &config)?;
        if config.process_workers != 1 || config.retries != 0 {
            bail!("controller adapters require one worker per controller without retries");
        }
        let mut ready = Vec::new();
        for (id, path) in routes {
            let mut probe = isolated_launcher(&path, "--describe");
            worker_identity(&mut probe, &id, 0, 1);
            let description = describe_command(&path, ProcessAdapterMode::Jsonl, probe)?;
            validate_process_adapter_execution_capabilities(&path, &description, true, scheduler)?;
            if replay
                && !description
                    .capabilities
                    .contains(PROCESS_ADAPTER_CAP_PORTABLE_ARTIFACT_BRIDGE)
            {
                bail!("controller {id} needs portable_artifact_bridge_v1 for replay");
            }
            ready.push((id, path, description));
        }
        let mut registry = RuntimeControllerRegistry::new();
        for (id, path, description) in ready {
            let session = PersistentProcessSession::start(
                &id,
                &path,
                0,
                1,
                config.timeout,
                isolated_launcher(&path, "--jsonl"),
            )?;
            register_session_pool(
                &mut registry,
                &id,
                &path,
                config,
                vec![Mutex::new(session)],
                &description,
            )?;
        }
        Ok(registry)
    }
}

fn controller_launchers<'a>(
    entries: &[String],
    required: impl Iterator<Item = &'a ControllerId>,
    allow: &std::ffi::OsStr,
) -> Result<BTreeMap<ControllerId, PathBuf>> {
    let allowed: BTreeSet<_> = std::env::split_paths(allow)
        .filter(|p| p.is_absolute())
        .collect();
    let mut routes = BTreeMap::new();
    for entry in entries {
        let (id, path) = entry
            .split_once('=')
            .context("expected --controller-adapter ID=PATH")?;
        let id = ControllerId::new(id)?;
        let path = PathBuf::from(path);
        if !allowed.contains(&path) || !path.is_file() {
            bail!("controller {id} needs an absolute file on DAGML_ADAPTER_ALLOWLIST");
        }
        if path.is_symlink() {
            bail!("controller {id} needs a regular launcher, not a symlink");
        }
        let path = path.canonicalize()?;
        #[cfg(unix)]
        if std::os::unix::fs::PermissionsExt::mode(&path.metadata()?.permissions()) & 0o111 == 0 {
            bail!("controller {id} launcher is not executable");
        }
        if routes.insert(id, path).is_some() {
            bail!("duplicate controller adapter");
        }
    }
    if routes.is_empty() || routes.keys().ne(required) {
        bail!("controller adapters must exactly cover the plan controller IDs");
    }
    let directories: BTreeSet<_> = routes.values().map(|p| p.parent()).collect();
    if directories.len() != routes.len() {
        bail!("each controller requires its own launcher directory");
    }
    Ok(routes)
}

fn isolated_launcher(path: &Path, mode: &str) -> ProcessCommand {
    // The host provisions a private directory and an executable that selects
    // its own interpreter, library roots and resource settings.
    let directory = path.parent().expect("absolute launcher file");
    let mut command = ProcessCommand::new(path);
    command
        .env_clear()
        .current_dir(directory)
        .env("HOME", directory)
        .env("TMPDIR", directory)
        .arg(mode);
    #[cfg(unix)]
    command.env("PATH", "/usr/bin:/bin");
    command
}

pub(super) fn require_portable_process_adapter(adapter: &Path) -> Result<()> {
    let description = validate_process_adapter_description(adapter, ProcessAdapterMode::Jsonl)?;
    if !description
        .capabilities
        .contains(PROCESS_ADAPTER_CAP_PORTABLE_ARTIFACT_BRIDGE)
    {
        bail!("loaded process replay requires portable_artifact_bridge_v1");
    }
    Ok(())
}

fn process_runtime_controllers(
    plan: &dag_ml_core::ExecutionPlan,
    adapter: PathBuf,
    config: ProcessAdapterRuntimeConfig,
    scheduler: SchedulerConfig,
) -> Result<RuntimeControllerRegistry> {
    process_runtime_controllers_for_ids(
        plan.controller_manifests.keys(),
        adapter,
        config,
        scheduler,
    )
}

pub(super) fn process_runtime_controllers_for_ids<'a>(
    controller_ids: impl Iterator<Item = &'a ControllerId>,
    adapter: PathBuf,
    config: ProcessAdapterRuntimeConfig,
    scheduler: SchedulerConfig,
) -> Result<RuntimeControllerRegistry> {
    let description = validate_process_adapter_description(&adapter, ProcessAdapterMode::OneShot)?;
    validate_process_adapter_execution_capabilities(&adapter, &description, false, scheduler)?;
    let mut registry = RuntimeControllerRegistry::new();
    for controller_id in controller_ids {
        if registry.get(controller_id).is_some() {
            continue;
        }
        registry.register(Box::new(ProcessRuntimeController {
            id: controller_id.clone(),
            adapter: adapter.clone(),
            config,
        }))?;
    }
    Ok(registry)
}

pub(super) fn process_runtime_controllers_for_mode(
    plan: &dag_ml_core::ExecutionPlan,
    adapter: PathBuf,
    persistent: bool,
    config: ProcessAdapterRuntimeConfig,
    scheduler: SchedulerConfig,
) -> Result<RuntimeControllerRegistry> {
    validate_process_runtime_config(persistent, &config)?;
    if persistent {
        persistent_process_runtime_controllers(plan, adapter, config, scheduler)
    } else {
        process_runtime_controllers(plan, adapter, config, scheduler)
    }
}

pub(super) fn persistent_process_runtime_controllers(
    plan: &dag_ml_core::ExecutionPlan,
    adapter: PathBuf,
    config: ProcessAdapterRuntimeConfig,
    scheduler: SchedulerConfig,
) -> Result<RuntimeControllerRegistry> {
    persistent_process_runtime_controllers_for_ids(
        plan.controller_manifests.keys(),
        adapter,
        config,
        scheduler,
    )
}

pub(super) fn persistent_process_runtime_controllers_for_ids<'a>(
    controller_ids: impl Iterator<Item = &'a ControllerId>,
    adapter: PathBuf,
    config: ProcessAdapterRuntimeConfig,
    scheduler: SchedulerConfig,
) -> Result<RuntimeControllerRegistry> {
    validate_process_runtime_config(true, &config)?;
    let description = validate_process_adapter_description(&adapter, ProcessAdapterMode::Jsonl)?;
    validate_process_adapter_execution_capabilities(&adapter, &description, true, scheduler)?;
    let mut registry = RuntimeControllerRegistry::new();
    for controller_id in controller_ids {
        if registry.get(controller_id).is_some() {
            continue;
        }
        let mut sessions = Vec::with_capacity(config.process_workers);
        for worker_index in 0..config.process_workers {
            sessions.push(Mutex::new(PersistentProcessSession::spawn(
                controller_id,
                &adapter,
                worker_index,
                config.process_workers,
                config.timeout,
            )?));
        }
        register_session_pool(
            &mut registry,
            controller_id,
            &adapter,
            config,
            sessions,
            &description,
        )?;
    }
    Ok(registry)
}

fn register_session_pool(
    registry: &mut RuntimeControllerRegistry,
    controller_id: &ControllerId,
    adapter: &Path,
    config: ProcessAdapterRuntimeConfig,
    sessions: Vec<Mutex<PersistentProcessSession>>,
    description: &ProcessAdapterDescription,
) -> Result<()> {
    registry.register(Box::new(PersistentProcessRuntimeController {
        id: controller_id.clone(),
        adapter: adapter.to_owned(),
        config,
        sessions,
        portable_artifact_bridge: description
            .capabilities
            .contains(PROCESS_ADAPTER_CAP_PORTABLE_ARTIFACT_BRIDGE),
        refit_artifact_workers: Mutex::new(BTreeMap::new()),
        hydrated_artifact_workers: Mutex::new(BTreeMap::new()),
    }))?;
    Ok(())
}

fn validate_process_adapter_execution_capabilities(
    adapter: &Path,
    description: &ProcessAdapterDescription,
    persistent: bool,
    scheduler: SchedulerConfig,
) -> Result<()> {
    if scheduler.scheduler == CliScheduler::Parallel
        && scheduler.workers > 1
        && !description
            .capabilities
            .contains(PROCESS_ADAPTER_CAP_PARALLEL_INVOCATION)
    {
        bail!(
            "adapter `{}` is missing required parallel scheduler capability `{}`",
            adapter.display(),
            PROCESS_ADAPTER_CAP_PARALLEL_INVOCATION
        );
    }
    if persistent {
        for capability in [
            PROCESS_ADAPTER_CAP_CONTROL_FRAMES,
            PROCESS_ADAPTER_CAP_PERSISTENT_WORKERS,
            PROCESS_ADAPTER_CAP_WORKER_ENV,
        ] {
            if !description.capabilities.contains(capability) {
                bail!(
                    "adapter `{}` is missing required persistent capability `{}`",
                    adapter.display(),
                    capability
                );
            }
        }
    }
    Ok(())
}

pub(super) fn process_adapter_runtime_config(
    process_workers: usize,
    process_timeout_ms: u64,
    process_retries: usize,
) -> Result<ProcessAdapterRuntimeConfig> {
    Ok(ProcessAdapterRuntimeConfig {
        process_workers,
        timeout: Duration::from_millis(process_timeout_ms),
        retries: process_retries,
    })
}

fn validate_process_runtime_config(
    persistent: bool,
    config: &ProcessAdapterRuntimeConfig,
) -> Result<()> {
    if config.process_workers == 0 {
        bail!("--process-workers must be at least 1");
    }
    if !persistent && config.process_workers != 1 {
        bail!("--process-workers > 1 requires --persistent");
    }
    if !persistent && config.retries != 0 {
        bail!("--process-retries requires --persistent");
    }
    Ok(())
}

fn validate_process_adapter_description(
    adapter: &Path,
    mode: ProcessAdapterMode,
) -> Result<ProcessAdapterDescription> {
    describe_command(
        adapter,
        mode,
        process_adapter_command(adapter, ProcessAdapterMode::Describe),
    )
}

fn describe_command(
    adapter: &Path,
    mode: ProcessAdapterMode,
    mut command: ProcessCommand,
) -> Result<ProcessAdapterDescription> {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let output = spawn_adapter_with_retry(|| command.output()).with_context(|| {
        format!(
            "failed to run adapter `{}` describe handshake after {PROCESS_ADAPTER_SPAWN_MAX_ATTEMPTS} attempt(s)",
            adapter.display()
        )
    })?;
    if !output.status.success() {
        bail!(
            "adapter `{}` describe handshake exited with status {}: {}",
            adapter.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    if output.stdout.is_empty() {
        bail!(
            "adapter `{}` describe handshake returned empty stdout",
            adapter.display()
        );
    }
    let description: ProcessAdapterDescription = std::str::from_utf8(&output.stdout)
        .map_err(|error| format!("process adapter description is not valid UTF-8: {error}"))
        .and_then(|raw| decode_process_adapter_json(raw, "process adapter description"))
        .map_err(|reason| {
            anyhow::anyhow!(
                "adapter `{}` describe handshake returned invalid JSON: {reason}",
                adapter.display()
            )
        })?;
    if description.schema_version != PROCESS_ADAPTER_DESCRIPTION_SCHEMA_VERSION {
        bail!(
            "adapter `{}` has unsupported description schema version {}",
            adapter.display(),
            description.schema_version
        );
    }
    if description.protocol != PROCESS_ADAPTER_PROTOCOL {
        bail!(
            "adapter `{}` has unsupported protocol `{}`",
            adapter.display(),
            description.protocol
        );
    }
    if description.adapter_id.trim().is_empty() {
        bail!(
            "adapter `{}` returned an empty adapter_id",
            adapter.display()
        );
    }
    let mode_name = mode.describe_name();
    if !description.supported_modes.contains(mode_name) {
        bail!(
            "adapter `{}` does not support required mode `{}`",
            adapter.display(),
            mode_name
        );
    }
    for capability in [
        PROCESS_ADAPTER_CAP_NODE_TASK_JSON,
        PROCESS_ADAPTER_CAP_NODE_RESULT_JSON,
    ] {
        if !description.capabilities.contains(capability) {
            bail!(
                "adapter `{}` is missing required capability `{}`",
                adapter.display(),
                capability
            );
        }
    }
    Ok(description)
}

fn process_worker_index_for_task(task: &NodeTask, worker_count: usize) -> usize {
    debug_assert!(worker_count > 0);
    let variant = task
        .variant_id
        .as_ref()
        .map(ToString::to_string)
        .unwrap_or_else(|| "base".to_string());
    let key = if task.phase == Phase::FitCv {
        format!(
            "{}:{}:{}",
            task.node_plan.node_id,
            variant,
            task.fold_id
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_else(|| "nofold".to_string())
        )
    } else {
        format!("{}:{}", task.node_plan.node_id, variant)
    };
    (stable_handle(&key) as usize) % worker_count
}

pub(super) fn observed_process_worker_count(ctx: &RunContext) -> usize {
    ctx.lineage
        .records()
        .filter_map(|record| record.metrics.get("process_worker_index"))
        .map(|value| *value as u64)
        .collect::<BTreeSet<_>>()
        .len()
}

pub(super) fn configured_persistent_process_workers(
    persistent: bool,
    process_workers: usize,
) -> usize {
    if persistent {
        process_workers
    } else {
        0
    }
}

pub(super) fn observed_persistent_process_worker_count(
    persistent: bool,
    ctx: &RunContext,
) -> usize {
    if persistent {
        observed_process_worker_count(ctx)
    } else {
        0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ProcessAdapterMode {
    OneShot,
    Jsonl,
    Describe,
}

impl ProcessAdapterMode {
    fn describe_name(self) -> &'static str {
        match self {
            Self::OneShot => PROCESS_ADAPTER_MODE_ONE_SHOT,
            Self::Jsonl => PROCESS_ADAPTER_MODE_JSONL,
            Self::Describe => "describe",
        }
    }
}

pub(super) fn process_adapter_command(adapter: &Path, mode: ProcessAdapterMode) -> ProcessCommand {
    let interpreter = match adapter.extension().and_then(|extension| extension.to_str()) {
        Some("py") => Some("python3"),
        #[cfg(windows)]
        Some(extension) if extension.eq_ignore_ascii_case("r") => Some("Rscript"),
        _ => None,
    };
    let mut command = if let Some(program) = interpreter {
        let mut command = ProcessCommand::new(program);
        command.arg(adapter);
        command
    } else {
        ProcessCommand::new(adapter.as_os_str())
    };
    match mode {
        ProcessAdapterMode::OneShot => {}
        ProcessAdapterMode::Jsonl => {
            command.arg("--jsonl");
        }
        ProcessAdapterMode::Describe => {
            command.arg("--describe");
        }
    }
    command
}

/// Whether an adapter spawn error is the transient fork/exec race we retry.
///
/// A freshly written+chmod'd shim can transiently surface `ENOENT`
/// (`NotFound`) or `EACCES` (`PermissionDenied`) on `execve`; both self-heal
/// once the host's write+chmod is fully visible to the kernel.
pub(super) fn is_transient_spawn_error(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
    )
}

/// Run an adapter spawn-like operation with a bounded retry on the transient
/// fork/exec ENOENT/EACCES race, escalating the backoff per attempt.
///
/// Non-transient errors fail immediately. If every attempt raises a transient
/// error the final error is returned to the caller, which wraps it in a
/// structured `RuntimeValidation` message — never a bare panic.
pub(super) fn spawn_adapter_with_retry<T>(
    mut operation: impl FnMut() -> std::io::Result<T>,
) -> std::io::Result<T> {
    let mut attempt = 0;
    loop {
        attempt += 1;
        match operation() {
            Ok(value) => return Ok(value),
            Err(err) => {
                if attempt >= PROCESS_ADAPTER_SPAWN_MAX_ATTEMPTS || !is_transient_spawn_error(&err)
                {
                    return Err(err);
                }
                std::thread::sleep(PROCESS_ADAPTER_SPAWN_RETRY_BASE * attempt as u32);
            }
        }
    }
}

#[cfg(test)]
mod controller_adapter_tests {
    use super::*;

    #[test]
    fn exact_controller_bindings_precede_any_launch() {
        let ids = [
            ControllerId::new("controller:a").unwrap(),
            ControllerId::new("controller:b").unwrap(),
        ];
        let path = std::env::current_exe().unwrap();
        let allowed = std::env::join_paths([&path]).unwrap();
        let routes = ids
            .iter()
            .rev()
            .map(|id| format!("{id}={}", path.display()))
            .collect::<Vec<_>>();
        let bound = controller_launchers(&routes[..1], ids[1..].iter(), &allowed).unwrap();
        assert_eq!(bound[&ids[1]], path.canonicalize().unwrap());
        assert!(controller_launchers(&routes, ids.iter(), &allowed)
            .unwrap_err()
            .to_string()
            .contains("own launcher directory"));
        assert!(controller_launchers(&routes, ids.iter(), std::ffi::OsStr::new("")).is_err());
        assert!(controller_launchers(&routes[0..1], ids.iter(), &allowed).is_err());
        assert!(controller_launchers(&routes, ids[..1].iter(), &allowed).is_err());
        let duplicate = [routes[0].clone(), routes[0].clone()];
        assert!(controller_launchers(&duplicate, ids.iter(), &allowed).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn isolated_launch_drops_parent_search_paths_and_uses_the_launcher_directory() {
        let mut command = isolated_launcher(Path::new("/bin/sh"), "-c");
        worker_identity(
            &mut command,
            &ControllerId::new("controller:a").unwrap(),
            0,
            1,
        );
        let out = command.arg(r#"test -z "${PYTHONPATH+x}${R_LIBS_USER+x}${DAGML_ADAPTER_ALLOWLIST+x}" &&
           test "$HOME" = /bin && test "$TMPDIR" = /bin && test "$PATH" = /usr/bin:/bin &&
           test "$DAG_ML_CONTROLLER_ID:$DAG_ML_PROCESS_WORKER_INDEX:$DAG_ML_PROCESS_WORKER_COUNT" = controller:a:0:1"#).output().unwrap();
        assert!(out.status.success());
    }
}
