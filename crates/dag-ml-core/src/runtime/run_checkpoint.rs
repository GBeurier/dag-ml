//! The finished folds of a run on disk, so that a run that was stopped goes on from them.
//!
//! The file has one JSON object for each line: the format, then the header of each training
//! and its finished units. It holds what the controllers returned, never a fitted model, a
//! ranking or a score of a pipeline: it is not a result, and no reader takes it for one.

use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::run_units::{Notes, Unit, UnitCall, UnitKey};
use super::*;
use crate::training::TrainingRequest;

const FORMAT: &str = "dag-ml.run_checkpoint.v1";

/// What makes two trainings the same, in the order in which a refusal names them. The
/// folds follow the data, the random state and the recipe: they are the last.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    place: String,
    data: String,
    seed: u64,
    recipe: String,
    folds: String,
    /// Versions of what computes: DAG-ML and what the host declares.
    versions: BTreeMap<String, String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredCall {
    result: NodeResult,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    elapsed_ns: Option<u64>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredUnit {
    /// The place of its header among those of the file.
    run: usize,
    variant_id: VariantId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fold_id: Option<FoldId>,
    calls: Vec<StoredCall>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    searches: Vec<(FoldSearch, Option<String>)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    notes: Notes,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Line {
    Format(String),
    Run(Header),
    Fold(StoredUnit),
}

#[derive(Debug)]
struct Content {
    file: File,
    headers: Vec<Header>,
    /// None for a unit that the run took: no worker computes it again.
    units: BTreeMap<(usize, UnitKey), Option<StoredUnit>>,
    /// The trainings that this process started, by place.
    started: BTreeMap<String, usize>,
}

/// A checkpoint file. One file serves every training of a run: an attempt that follows
/// another, and each pair of a pipeline and a dataset under its own place.
#[derive(Debug)]
pub struct RunCheckpoint {
    path: PathBuf,
    content: Mutex<Content>,
}

impl RunCheckpoint {
    /// Open `path`, or create it.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        let content = Self::read(&path)
            .map_err(|error| DagMlError::RuntimeValidation(describe_error(&path, error)))?;
        Ok(Self {
            path,
            content: Mutex::new(content),
        })
    }

    fn read(path: &Path) -> std::result::Result<Content, String> {
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error.to_string()),
        };
        let first = json_line(&Line::Format(FORMAT.into()))?;
        let foreign = "this file is not a checkpoint of a run: give another file";
        let known = bytes.len().min(first.len());
        if bytes[..known] != first[..known] {
            return Err(foreign.into());
        }
        // A stop during a write leaves a last line without its end: that fold runs again.
        let whole = bytes.iter().rposition(|byte| *byte == b'\n');
        let whole = whole.map_or(0, |end| end + 1);
        if whole < bytes.len() {
            // Windows denies set_len on an append-only handle. Open for writing
            // only to remove the torn tail, then keep the usual append semantics.
            OpenOptions::new()
                .write(true)
                .open(path)
                .and_then(|file| file.set_len(whole as u64))
                .map_err(|error| error.to_string())?;
        }
        let mut content = Content {
            file: {
                let mut options = OpenOptions::new();
                let options = options.create(true).append(true);
                options.open(path).map_err(|error| error.to_string())?
            },
            headers: Vec::new(),
            units: BTreeMap::new(),
            started: BTreeMap::new(),
        };
        if whole == 0 {
            content.write(&first)?;
            return Ok(content);
        }
        let lines = bytes[..whole - 1].split(|byte| *byte == b'\n');
        for (index, line) in lines.enumerate().skip(1) {
            let damaged = |error: String| {
                format!(
                    "line {} is damaged ({error}): delete the file to start the run again",
                    index + 1
                )
            };
            match serde_json::from_slice(line).map_err(|error| damaged(error.to_string()))? {
                Line::Format(_) => return Err(damaged("a second format".into())),
                Line::Run(header) => content.headers.push(header),
                Line::Fold(unit) if unit.run < content.headers.len() => {
                    let key = (unit.variant_id.clone(), unit.fold_id.clone());
                    content.units.insert((unit.run, key), Some(unit));
                }
                Line::Fold(_) => return Err(damaged("a fold without its run".into())),
            }
        }
        Ok(content)
    }

    fn error(&self, error: impl std::fmt::Display) -> DagMlError {
        DagMlError::RuntimeValidation(describe_error(&self.path, error))
    }

    fn content(&self) -> MutexGuard<'_, Content> {
        self.content.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The finished folds of `request`, which is the next training of its place. A file
    /// with another training there is refused.
    pub(crate) fn start(
        &self,
        support: &TrainingSupport<'_>,
        request: &TrainingRequest,
    ) -> Result<CheckpointRun<'_>> {
        let place = support.place;
        let mut header = Header::of(place, request)?;
        header.versions = support.versions.cloned().unwrap_or_default();
        let version = env!("CARGO_PKG_VERSION");
        header.versions.insert("dag-ml".into(), version.into());
        let mut content = self.content();
        let started = content.started.entry(place.into()).or_default();
        let order = std::mem::replace(started, *started + 1);
        let headers = content.headers.iter().enumerate();
        let mut headers = headers.filter(|(_, header)| header.place == place);
        let index = match headers.nth(order) {
            Some((index, stored)) => {
                if let Some(difference) = stored.difference(&header) {
                    return Err(self.error(difference));
                }
                index
            }
            None => {
                let index = content.headers.len();
                let line = json_line(&Line::Run(header.clone()));
                let write = line.and_then(|line| content.write(&line));
                write.map_err(|error| self.error(error))?;
                content.headers.push(header);
                index
            }
        };
        Ok(CheckpointRun {
            checkpoint: self,
            index,
        })
    }

    /// The number of folds that the trainings of `place` took from the file of an earlier
    /// attempt. They are no part of the outcome, which is the one of a run without a stop.
    pub fn notice(&self, place: &str) -> Option<String> {
        let content = self.content();
        let units = content.units.iter();
        let taken =
            units.filter(|((run, _), unit)| unit.is_none() && content.headers[*run].place == place);
        let taken = taken.count();
        (taken > 0).then(|| {
            format!(
                "an earlier attempt computed {taken} folds of this run, read from the checkpoint `{}`",
                self.path.display()
            )
        })
    }

    /// What to do after a stop.
    pub(crate) fn advice(&self) -> String {
        format!(
            "run the same recipe on the same data with the checkpoint `{}` to go on from its \
             finished folds",
            self.path.display()
        )
    }
}

fn describe_error(path: &Path, error: impl std::fmt::Display) -> String {
    format!("run checkpoint `{}`: {error}", path.display())
}

fn json_line(line: &Line) -> std::result::Result<Vec<u8>, String> {
    let mut bytes = serde_json::to_vec(line).map_err(|error| error.to_string())?;
    bytes.push(b'\n');
    Ok(bytes)
}

impl Content {
    fn write(&mut self, line: &[u8]) -> std::result::Result<(), String> {
        let written = self.file.write_all(line);
        written.map_err(|error| error.to_string())
    }
}

impl Header {
    fn of(place: &str, request: &TrainingRequest) -> Result<Self> {
        let data = request.data_identities.iter().map(|data| {
            let features = &data.data_content_fingerprint;
            let targets = &data.target_content_fingerprint;
            (features, targets, &data.relation_fingerprint)
        });
        let mut campaign = request.campaign.clone();
        campaign.root_seed = None;
        let folds = campaign.split_invocation.as_mut();
        let folds = folds.map(|split| (split.fold_set.take(), split.split_record.take()));
        // The number of workers and their limits change no result.
        let mut options = serde_json::to_value(&request.options)?;
        if let Some(options) = options.as_object_mut() {
            for free in ["seed", "scheduler", "resources"] {
                options.remove(free);
            }
        }
        let recipe = (
            (&request.graph, campaign, options),
            (&request.parameter_patches, &request.patch_policies),
            (&request.controller_manifests, &request.training_losses),
            &request.influence_requirements,
        );
        Ok(Self {
            place: place.into(),
            data: stable_json_fingerprint(&data.collect::<BTreeSet<_>>())?,
            seed: request.options.seed,
            recipe: stable_json_fingerprint(&recipe)?,
            folds: stable_json_fingerprint(&folds)?,
            versions: BTreeMap::new(),
        })
    }

    /// Why the training `now` cannot go on from this one.
    fn difference(&self, now: &Self) -> Option<String> {
        let other = |what: &str, same: &str| {
            Some(format!(
                "its run has {what}: use {same}, or give another file for this run"
            ))
        };
        if self.data != now.data {
            return other("other data", "the same data");
        }
        if self.seed != now.seed {
            return other(
                &format!("the random state {}, not {}", self.seed, now.seed),
                "the same random state",
            );
        }
        if self.recipe != now.recipe {
            return other("another recipe", "the same recipe");
        }
        if self.folds != now.folds {
            return other("other folds", "the same folds");
        }
        let names = self.versions.keys().chain(now.versions.keys());
        let changed = names.collect::<BTreeSet<_>>().into_iter().find_map(|name| {
            let version = |of: &Self| of.versions.get(name).cloned();
            let (then, now) = (version(self), version(now));
            (then != now).then(|| {
                let text = |version: Option<String>| version.unwrap_or_else(|| "none".into());
                format!("`{name}` {}, not {}", text(then), text(now))
            })
        });
        changed.and_then(|changed| other(&changed, "the same version"))
    }
}

/// The finished units of one training.
pub(crate) struct CheckpointRun<'a> {
    checkpoint: &'a RunCheckpoint,
    index: usize,
}

impl CheckpointRun<'_> {
    pub(crate) fn has(&self, key: &UnitKey) -> bool {
        let content = self.checkpoint.content();
        content.units.contains_key(&(self.index, key.clone()))
    }

    /// The number of finished folds, with `all` for a unit of every fold.
    pub(crate) fn folds(&self, all: usize) -> usize {
        let content = self.checkpoint.content();
        let units = content.units.keys();
        let units = units.filter(|(run, _)| *run == self.index);
        units
            .map(|(_, (_, fold))| fold.as_ref().map_or(all, |_| 1))
            .sum()
    }

    /// The finished unit `key`, as the run `run_id` computes it.
    pub(crate) fn take(&self, key: &UnitKey, run_id: &RunId) -> Option<Unit> {
        let unit = self
            .checkpoint
            .content()
            .units
            .get_mut(&(self.index, key.clone()))?
            .take()?;
        let calls = unit.calls.into_iter().map(|mut call| {
            // They name buffers of the process that ended.
            let result = &mut call.result;
            result.lineage.run_id = run_id.clone();
            let handles = result.outputs.values_mut();
            handles
                .chain(result.artifact_handles.values_mut())
                .for_each(|one| one.handle = 0);
            UnitCall {
                node_id: call.result.node_id.clone(),
                result: Ok(call.result),
                elapsed: call.elapsed_ns.map(Duration::from_nanos),
            }
        });
        Some(Unit {
            calls: calls.collect(),
            searches: unit.searches,
            notes: unit.notes,
            stored: true,
            ..Unit::default()
        })
    }

    /// Write a finished unit, before the run uses it.
    pub(crate) fn keep(&self, key: &UnitKey, unit: &mut Unit) -> Result<()> {
        let calls = std::mem::take(&mut unit.calls).into_iter();
        let calls = calls.map(|call| {
            Ok(StoredCall {
                elapsed_ns: call.elapsed.map(duration_ns),
                result: call.result?,
            })
        });
        let line = Line::Fold(StoredUnit {
            run: self.index,
            variant_id: key.0.clone(),
            fold_id: key.1.clone(),
            calls: calls.collect::<Result<_>>()?,
            searches: unit.searches.clone(),
            notes: unit.notes.clone(),
        });
        let write = json_line(&line).and_then(|bytes| {
            // JSON has no value that is not finite: such a fold cannot be read again.
            let read = serde_json::from_slice::<Line>(&bytes);
            let read = read.map_err(|error| format!("a fold cannot be written: {error}"));
            read.and_then(|_| self.checkpoint.content().write(&bytes))
        });
        write.map_err(|error| self.checkpoint.error(error))?;
        let Line::Fold(stored) = line else {
            unreachable!("made above")
        };
        let calls = stored.calls.into_iter().map(|call| UnitCall {
            node_id: call.result.node_id.clone(),
            result: Ok(call.result),
            elapsed: call.elapsed_ns.map(Duration::from_nanos),
        });
        unit.calls = calls.collect();
        Ok(())
    }
}
