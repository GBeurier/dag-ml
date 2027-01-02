//! The folder of a run: one readable text and a few Parquet files, which pandas, polars, R and
//! Excel read without this library.
//!
//! Lines are called by their names. Only `evaluations.parquet`, the index of the predictions,
//! holds positions: with it the predictions of one model are found without reading the others.
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use arrow_array::{ArrayRef, BooleanArray, RecordBatch};
use arrow_schema::Schema;
use bytes::Bytes;
use dag_ml_core::{Matrix, RegressionMetricKind, Undefined};
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::arrow::ArrowWriter;
use parquet::file::metadata::PageIndexPolicy;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::columns::{
    cells, coded, in_file, labels, lists, texts, word, writer, Growing, Lines, Sheet, BATCH,
};
use crate::store::{
    Basis, Evaluation, Excluded, Failure, Fit, FitState, Fold, Interval, Kept, Metric, Model,
    ModelRole, Output, Partition, Places, Predicted, PredictionSource, Predictor, Probabilities,
    RowRole, RunHeader, RunStore, Samples, Score, ScoreKey, Search, Selection, Target, Trial, Unit,
};

/// The version of the files that this code writes, and the only one that it reads.
pub const FORMAT: u32 = 1;

const RUN: &str = "run.json";
const MODELS: &str = "models.parquet";
const FITS: &str = "fits.parquet";
const SCORES: &str = "scores.parquet";
const SAMPLES: &str = "samples.parquet";
const FOLDS: &str = "folds.parquet";
const EVALUATIONS: &str = "evaluations.parquet";
const PREDICTIONS: &str = "predictions.parquet";
const SEARCHES: &str = "searches.parquet";

/// Why a file cannot be written or read. People read this text.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct FileError(pub String);

pub type Result<T> = std::result::Result<T, FileError>;

/// Gives the bytes of a file by its name: from an archive, a workspace or memory.
pub type ReadFile = Arc<dyn Fn(&str) -> io::Result<Vec<u8>> + Send + Sync>;

impl From<FileError> for String {
    fn from(error: FileError) -> Self {
        error.0
    }
}

/// What the files hold beside the description of the run, its models and its scores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Parts {
    pub samples: SampleColumns,
    pub measured: bool,
    /// The partitions whose predictions are written.
    pub predictions: Vec<Partition>,
    pub predictors: Predictors,
    /// The rows of each fold. The names of the folds are always there.
    pub folds: bool,
    pub searches: bool,
    /// The digest of the whole dataset. Who has the dataset without one value finds this value
    /// with it.
    pub identity: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SampleColumns {
    All,
    /// Among `name`, `group`, `repetition` and the metadata columns.
    Only(Vec<String>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Predictors {
    #[default]
    All,
    /// The refit, or a program outside the run.
    Refit,
    /// The models of the folds and their means.
    Folds,
}

impl Parts {
    pub fn all() -> Self {
        Self {
            samples: SampleColumns::All,
            measured: true,
            predictions: PARTITIONS.iter().map(|(_, one)| *one).collect(),
            predictors: Predictors::All,
            folds: true,
            searches: true,
            identity: true,
        }
    }

    /// Nothing of the samples: no name, no measured value, no metadata and no prediction.
    pub fn model() -> Self {
        Self {
            samples: SampleColumns::Only(Vec::new()),
            measured: false,
            predictions: Vec::new(),
            predictors: Predictors::All,
            folds: false,
            searches: false,
            identity: false,
        }
    }

    fn column(&self, name: &str) -> bool {
        match &self.samples {
            SampleColumns::All => true,
            SampleColumns::Only(names) => names.iter().any(|one| one == name),
        }
    }

    fn holds(&self, evaluation: &Evaluation) -> bool {
        let of_folds = matches!(
            evaluation.predictor,
            Predictor::Fold(_) | Predictor::Average | Predictor::WeightedAverage
        );
        let predictor = match self.predictors {
            Predictors::All => true,
            Predictors::Refit => !of_folds,
            Predictors::Folds => of_folds,
        };
        predictor && self.predictions.contains(&evaluation.partition)
    }
}

/// A part that a file can leave out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Samples,
    Measured,
    Predictions,
    Folds,
    Searches,
    Identity,
    /// Warnings, notices and errors: they can name samples and give measured values.
    Messages,
}

impl Part {
    pub fn name(self) -> &'static str {
        match self {
            Self::Samples => "samples",
            Self::Measured => "measured",
            Self::Predictions => "predictions",
            Self::Folds => "folds",
            Self::Searches => "searches",
            Self::Identity => "identity",
            Self::Messages => "messages",
        }
    }
}

/// Where a run names its samples that look like the number of a row, `s12`, although the user gave
/// this name. In [`RunHeader::extra`]; it goes with the names.
pub const GIVEN_NUMBERS: &str = "given_numbers";
/// The library and the program of each step that a host ran, in [`RunHeader::extra`]. It says
/// nothing of the samples: every file keeps it.
pub const OPERATORS: &str = "operators";
/// Where a run whose files leave parts out names them, in [`RunHeader::extra`].
const LEFT_OUT: &str = "left_out";
/// The number of predictions that the files do not hold.
const NOT_THERE: u32 = u32::MAX;
const HIDDEN_TEXT: &str =
    "this text was left out of the file: it could name samples or give measured values";

const PARTITIONS: [(&str, Partition); 5] = [
    ("cv", Partition::Cv),
    ("validation", Partition::Validation),
    ("test", Partition::Test),
    ("train", Partition::Train),
    ("new", Partition::New),
];
const PREDICTORS: [(&str, Predictor); 5] = [
    ("refit", Predictor::Refit),
    ("fold", Predictor::Fold(0)),
    ("average", Predictor::Average),
    ("weighted_average", Predictor::WeightedAverage),
    ("external", Predictor::External),
];
const BASES: [(&str, Basis); 7] = [
    ("pooled", Basis::Pooled),
    ("mean", Basis::Mean),
    ("weighted", Basis::Weighted),
    ("min", Basis::Min),
    ("max", Basis::Max),
    ("average", Basis::Average),
    ("weighted_average", Basis::WeightedAverage),
];
const UNITS: [(&str, Unit); 2] = [("scan", Unit::Scan), ("sample", Unit::Sample)];
const ROW_ROLES: [(&str, RowRole); 4] = [
    ("train", RowRole::Train),
    ("validation", RowRole::Validation),
    ("test", RowRole::Test),
    ("unused", RowRole::Unused),
];
const MODEL_ROLES: [(&str, ModelRole); 3] = [
    ("candidate", ModelRole::Candidate),
    ("input", ModelRole::Input),
    ("part", ModelRole::Part),
];
const STATES: [(&str, u8); 3] = [("completed", 0), ("failed", 1), ("skipped", 2)];
/// Whether the predictions of an evaluation are in the file.
const PRESENCES: [(&str, Presence); 3] = [
    ("kept", Presence::Kept),
    ("dropped", Presence::Dropped),
    ("left_out", Presence::LeftOut),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Presence {
    Kept,
    /// By the option `keep_predictions` of the run.
    Dropped,
    /// By the parts that were chosen for the files.
    LeftOut,
}

/// `run.json`.
#[derive(Serialize, Deserialize)]
struct RunFile<'a> {
    format: u32,
    /// The other files of the folder, with the SHA-256 of each one.
    files: BTreeMap<Cow<'a, str>, String>,
    run: Cow<'a, RunHeader>,
    targets: Cow<'a, [Target]>,
    /// Its models are line numbers of `models.parquet`, from 0.
    selection: Option<Cow<'a, Selection>>,
    failures: Cow<'a, [Failure]>,
    folds: Vec<FoldName<'a>>,
}

#[derive(Serialize, Deserialize)]
struct FoldName<'a> {
    name: Cow<'a, str>,
    cv_repetition: u32,
    held_out: bool,
}

/// An output in `models.parquet`, with the names of its targets.
#[derive(Clone, Serialize, Deserialize)]
struct OutputNames {
    name: Option<String>,
    targets: Vec<String>,
}

/// The name of the column of a target: a single target needs no name.
fn column(kind: &str, targets: &[Target], target: u32) -> String {
    match targets {
        [_] => kind.to_string(),
        _ => format!("{kind}.{}", targets[target as usize].name),
    }
}

fn probability_column(targets: &[Target], target: u32, class: u32) -> String {
    let start = column("probability", targets, target);
    let names = targets[target as usize].classes.as_deref();
    match names.and_then(|names| names.get(class as usize)) {
        Some(name) => format!("{start}.{name}"),
        None => format!("{start}.{class}"),
    }
}

fn limit_columns(targets: &[Target], target: u32, coverage: f64) -> [String; 2] {
    ["lower", "upper"].map(|side| column(&format!("{side}.{coverage}"), targets, target))
}

fn growing(target: &Target) -> Growing {
    match &target.classes {
        Some(names) => Growing::coded(names),
        None => Growing::Numbers(Vec::new()),
    }
}

/// The values of a target, with the number of each class. An empty cell is not a number.
fn target_values(lines: &Lines, name: &str, target: &Target) -> Result<Vec<f64>> {
    let Some(classes) = &target.classes else {
        return lines.numbers(name);
    };
    let known = positions(classes);
    let values = lines.mapped(name, |class| known.get(class).map(|&code| f64::from(code)))?;
    let values = values.into_iter().map(|value| value.unwrap_or(f64::NAN));
    Ok(values.collect())
}

fn positions<S: AsRef<str>>(names: &[S]) -> HashMap<&str, u32> {
    names.iter().map(S::as_ref).zip(0..).collect()
}

/// A matrix from its columns.
fn side_by_side(columns: Vec<Vec<f64>>) -> Matrix {
    let rows = columns.first().map_or(0, Vec::len);
    let values = match <[_; 1]>::try_from(columns) {
        Ok([only]) => only,
        Err(columns) => (0..rows)
            .flat_map(|row| columns.iter().map(move |column| column[row]))
            .collect(),
    };
    Matrix::new(values, rows).expect("the columns have the same number of rows")
}

fn json<T: Serialize + ?Sized>(value: &T) -> String {
    serde_json::to_string(value).expect("names and values have a JSON form")
}

/// The JSON of a list or of a record, and nothing when it is empty.
fn json_unless<T: Serialize + ?Sized>(empty: bool, value: &T) -> Option<String> {
    (!empty).then(|| json(value))
}

/// A cross-validation fits in one column of the samples when each row is predicted by one fold
/// at most, and each fold learns the other training rows.
fn learned_by<'a>(
    column: &'a [Option<u32>],
    role: &'a [RowRole],
    fold: u32,
) -> impl Iterator<Item = u32> + 'a {
    let rows = (0..).zip(column.iter().zip(role));
    rows.filter(move |(_, (by, role))| **role == RowRole::Train && **by != Some(fold))
        .map(|(row, _)| row)
}

fn predicted_by(column: &[Option<u32>], fold: u32) -> impl Iterator<Item = u32> + '_ {
    let rows = (0..).zip(column);
    rows.filter(move |(_, by)| **by == Some(fold))
        .map(|(row, _)| row)
}

fn fold_column(repetitions: usize, repetition: u32) -> String {
    match repetitions {
        1 => "fold".into(),
        _ => format!("fold.{repetition}"),
    }
}

/// For each repetition, the fold that predicts each row.
type FoldColumns = BTreeMap<u32, Vec<Option<u32>>>;

impl RunStore {
    /// The files of this run, with their names. `parts` says what they hold of the samples.
    pub fn files(&self, parts: &Parts) -> Result<Vec<(String, Vec<u8>)>> {
        Writing::new(self, parts)?.files()
    }

    /// Read the files that `read` gives by name. The predictions are read when they are asked for.
    pub fn open(read: ReadFile) -> Result<Self> {
        Self::open_source(Source::Files(read))
    }

    /// Read the files of a folder. Of the predictions, only the parts that are asked for are read.
    pub fn open_folder(folder: impl Into<PathBuf>) -> Result<Self> {
        Self::open_source(Source::Folder(folder.into()))
    }

    /// Refuse a question that needs a part that the files of this run left out.
    pub fn need(&self, part: Part) -> Result<()> {
        if !self.left_out(part) {
            return Ok(());
        }
        let name = part.name();
        Err(FileError(format!(
            "this file does not hold the part `{name}` of the run: write it again with `{name}`"
        )))
    }

    /// Whether the files of this run left out a part, or a piece of it.
    pub fn left_out(&self, part: Part) -> bool {
        let names = self.run.extra.get(LEFT_OUT).and_then(Value::as_array);
        names.is_some_and(|names| names.iter().any(|name| name == part.name()))
    }
}

/// What the files are made from.
struct Writing<'a> {
    store: &'a RunStore,
    parts: &'a Parts,
    left_out: Vec<Part>,
    models: ArrayRef,
    folds: ArrayRef,
    targets: ArrayRef,
}

impl<'a> Writing<'a> {
    fn new(store: &'a RunStore, parts: &'a Parts) -> Result<Self> {
        let samples = &store.samples;
        if let SampleColumns::Only(names) = &parts.samples {
            let mut known = vec!["name", "group", "repetition"];
            known.extend(samples.metadata.iter().map(|(name, _)| name.as_str()));
            if let Some(name) = names.iter().find(|name| !known.contains(&name.as_str())) {
                let known = known.join("`, `");
                let text = format!("the samples have no column `{name}`. They have `{known}`");
                return Err(FileError(text));
            }
        }
        let mut writing = Self {
            store,
            parts,
            left_out: Vec::new(),
            models: texts(&store.models.iter().map(|m| &*m.id).collect::<Vec<_>>()),
            folds: texts(&store.folds.iter().map(|f| &*f.name).collect::<Vec<_>>()),
            targets: texts(&samples.targets.iter().map(|t| &*t.name).collect::<Vec<_>>()),
        };
        let predictions = store.evaluations.iter().all(|one| writing.holds(one));
        let complete = parts.samples == SampleColumns::All && parts.measured;
        writing.left_out = [
            (Part::Samples, parts.samples == SampleColumns::All),
            (Part::Measured, parts.measured),
            (Part::Predictions, predictions),
            (Part::Folds, parts.folds || store.folds.is_empty()),
            (Part::Searches, parts.searches || store.searches.is_empty()),
            (Part::Identity, parts.identity),
            (Part::Messages, complete),
        ]
        .into_iter()
        .filter(|(part, there)| !there || store.left_out(*part))
        .map(|(part, _)| part)
        .collect();
        Ok(writing)
    }

    fn holds(&self, evaluation: &Evaluation) -> bool {
        self.parts.holds(evaluation) && evaluation.predicted != Kept::InFile(NOT_THERE)
    }

    fn without(&self, part: Part) -> bool {
        self.left_out.contains(&part)
    }

    /// A message of the run. It can hold anything, so it follows the samples and their values.
    fn message<'t>(&self, text: &'t str) -> &'t str {
        match self.without(Part::Messages) {
            true => HIDDEN_TEXT,
            false => text,
        }
    }

    fn files(&self) -> Result<Vec<(String, Vec<u8>)>> {
        let store = self.store;
        let mut files = vec![
            (MODELS, self.models()?),
            (FITS, self.fits()?),
            (SCORES, self.scores()?),
        ];
        let folds = !self.without(Part::Folds) && !store.folds.is_empty();
        let columns = folds.then(|| self.fold_columns()).flatten();
        if folds && columns.is_none() {
            files.push((FOLDS, self.fold_rows()?));
        }
        let some_rows = folds || store.evaluations.iter().any(|one| self.holds(one));
        let samples = self.samples(columns.unwrap_or_default())?;
        if some_rows || samples.1 > 0 {
            files.push((SAMPLES, samples.0.bytes(SAMPLES, &[])?));
        }
        if !store.evaluations.is_empty() {
            let (evaluations, predictions) = self.evaluations()?;
            files.push((EVALUATIONS, evaluations));
            files.extend(predictions.map(|bytes| (PREDICTIONS, bytes)));
        }
        if self.parts.searches && !store.searches.is_empty() {
            files.push((SEARCHES, self.searches()?));
        }
        let known = files.iter();
        let known = known.map(|(name, bytes)| (Cow::Borrowed(*name), sha256(bytes)));
        let run = self.run(known.collect())?;
        files.insert(0, (RUN, run));
        let files = files.into_iter().map(|(name, bytes)| (name.into(), bytes));
        Ok(files.collect())
    }

    fn run(&self, files: BTreeMap<Cow<'_, str>, String>) -> Result<Vec<u8>> {
        let store = self.store;
        let mut run = Cow::Borrowed(&store.run);
        let mut selection = store.selection.as_ref().map(Cow::Borrowed);
        let mut failures = Cow::Borrowed(&store.failures[..]);
        if self.without(Part::Identity) {
            run.to_mut().dataset_id.clear();
        }
        if self.without(Part::Messages) {
            let run = run.to_mut();
            run.warnings.clear();
            run.notices.clear();
            let named = self.parts.column("name");
            run.extra
                .retain(|name, _| name == OPERATORS || named && name == GIVEN_NUMBERS);
            for failure in failures.to_mut() {
                failure.message = HIDDEN_TEXT.into();
            }
            if let Some(selection) = &mut selection {
                for excluded in &mut selection.to_mut().excluded {
                    excluded.reason = HIDDEN_TEXT.into();
                }
            }
        }
        if !self.left_out.is_empty() {
            let names = self.left_out.iter().map(|part| part.name());
            let names = names.collect::<Vec<_>>().into();
            run.to_mut().extra.insert(LEFT_OUT.into(), names);
        }
        let folds = store.folds.iter().map(|fold| FoldName {
            name: Cow::Borrowed(&fold.name),
            cv_repetition: fold.cv_repetition,
            held_out: fold.held_out,
        });
        let file = RunFile {
            format: FORMAT,
            files,
            run,
            targets: Cow::Borrowed(&store.samples.targets),
            selection,
            failures,
            folds: folds.collect(),
        };
        serde_json::to_vec_pretty(&file).map_err(|error| in_file(RUN, error))
    }

    /// The model, and the fold with its repetition: two repetitions can use the same names.
    fn add_fold(&self, sheet: &mut Sheet, folds: impl Iterator<Item = Option<u32>> + Clone) {
        sheet.add("fold", coded(&self.folds, folds.clone()));
        let repetition = |fold: u32| i64::from(self.store.folds[fold as usize].cv_repetition);
        sheet.integers("cv_repetition", folds.map(|fold| fold.map(repetition)));
    }

    fn output(&self, model: u32, output: u32) -> &'a Output {
        &self.store.models[model as usize].outputs[output as usize]
    }

    fn models(&self) -> Result<Vec<u8>> {
        let models = &self.store.models;
        let mut sheet = Sheet::default();
        sheet.text("id", models.iter().map(|m| Some(&m.id)));
        sheet.text("name", models.iter().map(|m| Some(&m.name)));
        sheet.text("operator", models.iter().map(|m| m.operator.as_ref()));
        sheet.text(
            "preprocessings",
            models.iter().map(|m| Some(&m.preprocessings)),
        );
        let depth = models.iter().map(|m| m.branch.len()).max().unwrap_or(0);
        for level in 0..depth {
            let names = models.iter().map(|m| m.branch.get(level));
            sheet.text(format!("branch_{}", level + 1), names);
        }
        sheet.text("source", models.iter().map(|m| m.source.as_ref()));
        sheet.text("group", models.iter().map(|m| m.group.as_ref()));
        sheet.words("role", &MODEL_ROLES, models.iter().map(|m| m.role));
        let params = |m: &Model| json_unless(m.params.is_empty(), &m.params);
        sheet.text("params", models.iter().map(params));
        let params = |m: &Model| json_unless(m.default_params.is_empty(), &m.default_params);
        sheet.text("default_params", models.iter().map(params));
        let params = |m: &Model| json_unless(m.refit_params.is_empty(), &m.refit_params);
        sheet.text("refit_params", models.iter().map(params));
        let choices = |m: &Model| json_unless(m.choices.is_empty(), &m.choices);
        sheet.text("choices", models.iter().map(choices));
        let steps = |m: &Model| json_unless(m.steps.is_empty(), &m.steps);
        sheet.text("steps", models.iter().map(steps));
        let inputs = models.iter().map(|m| {
            let ids = m.inputs.iter().map(|&input| &models[input as usize].id);
            json_unless(m.inputs.is_empty(), &ids.collect::<Vec<_>>())
        });
        sheet.text("inputs", inputs);
        let targets = &self.store.samples.targets;
        let outputs = models.iter().map(|m| {
            let outputs = m.outputs.iter().map(|output| {
                let names = output.targets.iter();
                OutputNames {
                    name: output.name.clone(),
                    targets: names.map(|&t| targets[t as usize].name.clone()).collect(),
                }
            });
            json_unless(m.outputs.is_empty(), &outputs.collect::<Vec<_>>())
        });
        sheet.text("outputs", outputs);
        sheet.text("recipe_id", models.iter().map(|m| Some(&m.recipe_id)));
        sheet.text("variant", models.iter().map(|m| Some(&m.variant)));
        sheet.text("node", models.iter().map(|m| Some(&m.node)));
        sheet.bytes(MODELS, &[])
    }

    fn fits(&self) -> Result<Vec<u8>> {
        let fits = &self.store.fits;
        let mut sheet = Sheet::default();
        sheet.add(
            "model",
            coded(&self.models, fits.iter().map(|f| Some(f.model))),
        );
        self.add_fold(&mut sheet, fits.iter().map(|f| f.fold));
        let states = fits.iter().map(|f| match f.state {
            FitState::Completed => 0,
            FitState::Failed(_) => 1,
            FitState::Skipped(_) => 2,
        });
        sheet.words("state", &STATES, states);
        let params = |f: &Fit| json_unless(f.params.is_empty(), &f.params);
        sheet.text("params", fits.iter().map(params));
        sheet.integers("n_learned", fits.iter().map(|f| Some(f.n_learned.into())));
        sheet.integers("n_excluded", fits.iter().map(|f| Some(f.n_excluded.into())));
        sheet.integers(
            "n_features",
            fits.iter().map(|f| f.n_features.map(i64::from)),
        );
        sheet.numbers("seconds", fits.iter().map(|f| f.seconds));
        sheet.numbers("weight_test", fits.iter().map(|f| f.weight_test));
        sheet.numbers("weight_train", fits.iter().map(|f| f.weight_train));
        sheet.text("classes_id", fits.iter().map(|f| f.classes_id.as_ref()));
        let errors = fits.iter().map(|f| match &f.state {
            FitState::Completed => None,
            FitState::Failed(text) | FitState::Skipped(text) => Some(self.message(text)),
        });
        sheet.text("error", errors);
        sheet.bytes(FITS, &[])
    }

    fn scores(&self) -> Result<Vec<u8>> {
        let scores = &self.store.scores;
        let mut sheet = Sheet::default();
        sheet.add(
            "model",
            coded(&self.models, scores.iter().map(|s| Some(s.key.model))),
        );
        let output = |s: &Score| self.output(s.key.model, s.key.output);
        sheet.text("output", scores.iter().map(|s| output(s).name.as_ref()));
        sheet.words(
            "partition",
            &PARTITIONS,
            scores.iter().map(|s| s.key.partition),
        );
        sheet.words("basis", &BASES, scores.iter().map(|s| s.key.basis));
        self.add_fold(&mut sheet, scores.iter().map(|s| s.key.fold));
        sheet.words("unit", &UNITS, scores.iter().map(|s| s.key.unit));
        let target = |s: &Score| Some(output(s).targets[s.key.target? as usize]);
        sheet.add("target", coded(&self.targets, scores.iter().map(target)));
        let metrics = scores.iter().map(|s| match &s.metric {
            Metric::Native(kind) => Some(kind.name()),
            Metric::Custom(name) => Some(name.as_str()),
        });
        sheet.text("metric", metrics);
        // A function of the user can have the name of a metric of this library.
        let custom = |s: &Score| matches!(s.metric, Metric::Custom(_));
        if scores.iter().any(custom) {
            let custom = scores.iter().map(|s| Some(custom(s)));
            sheet.push("custom_metric", Arc::new(custom.collect::<BooleanArray>()));
        }
        sheet.numbers(
            "value",
            scores.iter().map(|s| s.value.as_ref().ok().copied()),
        );
        sheet.integers("count", scores.iter().map(|s| Some(s.count.into())));
        // The reasons of this library are fixed texts that can repeat the message of a fit. A
        // function of the user can say anything.
        let hidden = self.without(Part::Messages);
        let messages = self.store.fits.iter().filter_map(|fit| match &fit.state {
            FitState::Failed(text) | FitState::Skipped(text) => Some(text.as_str()),
            FitState::Completed => None,
        });
        let messages = messages.filter(|text| hidden && !text.is_empty());
        let messages = messages.collect::<BTreeSet<_>>();
        let reasons = scores.iter().map(|s| match (&s.value, &s.metric) {
            (Ok(_), _) => None,
            (Err(reason), Metric::Native(_)) => {
                let told = messages.iter().filter(|text| reason.0.contains(**text));
                // One message can be a part of another one.
                Some(match told.max_by_key(|text| text.len()) {
                    Some(text) => Cow::Owned(reason.0.replace(*text, HIDDEN_TEXT)),
                    None => Cow::Borrowed(reason.0.as_str()),
                })
            }
            (Err(reason), Metric::Custom(_)) => Some(Cow::Borrowed(self.message(&reason.0))),
        });
        let reasons = reasons.collect::<Vec<_>>();
        sheet.text("reason", reasons.iter().map(Option::as_deref));
        sheet.bytes(SCORES, &[])
    }

    /// The columns of the samples, and how many there are beside the role of each row.
    fn samples(&self, folds: FoldColumns) -> Result<(Sheet, usize)> {
        let (samples, parts) = (&self.store.samples, self.parts);
        let mut sheet = Sheet::default();
        let mut count = 0;
        let mut push = |sheet: &mut Sheet, name: String, column: ArrayRef| {
            sheet.push(name, column);
            count += 1;
        };
        if parts.column("name") && !samples.names.is_empty() {
            push(&mut sheet, "name".into(), texts(&samples.names));
        }
        let columns = [
            ("sample", "repetition", &samples.sample),
            ("group", "group", &samples.group),
            // The names of other rows.
            ("origin", "name", &samples.origin),
        ];
        for (name, part, column) in columns {
            if let Some(column) = column.as_ref().filter(|_| parts.column(part)) {
                push(&mut sheet, name.into(), labels(column));
            }
        }
        let roles = samples.role.iter().map(|role| word(&ROW_ROLES, role));
        sheet.push(
            "role",
            coded(&texts(&ROW_ROLES.map(|(name, _)| name)), roles),
        );
        for (repetition, column) in &folds {
            let name = fold_column(folds.len(), *repetition);
            sheet.push(name, coded(&self.folds, column.iter().copied()));
        }
        for (name, column) in &samples.metadata {
            if parts.column(name) {
                push(&mut sheet, format!("metadata.{name}"), cells(column));
            }
        }
        if parts.measured && !samples.measured.is_empty() {
            let targets = &samples.targets;
            let width = samples.measured.width();
            for (at, target) in targets.iter().enumerate() {
                let values = samples.measured.iter().enumerate().map(|(row, values)| {
                    let mask = samples.mask.as_deref();
                    let hidden = mask.is_some_and(|mask| !mask[row * width + at]);
                    if hidden {
                        f64::NAN
                    } else {
                        values[at]
                    }
                });
                let mut cells = growing(target);
                let wrong = |value| not_a_class(SAMPLES, target, value);
                cells.values(values).map_err(wrong)?;
                push(
                    &mut sheet,
                    column("measured", targets, at as u32),
                    cells.take(),
                );
            }
        }
        Ok((sheet, count))
    }

    /// The folds as columns of the samples. None when a column cannot say all of them, such as
    /// folds drawn at random, or folds that leave out training rows.
    fn fold_columns(&self) -> Option<FoldColumns> {
        let (role, folds) = (&self.store.samples.role, &self.store.folds);
        let mut columns = FoldColumns::new();
        for (fold, place) in folds.iter().zip(0..) {
            let column = columns.entry(fold.cv_repetition);
            let column = column.or_insert_with(|| vec![None; role.len()]);
            for &row in fold.predicted.iter() {
                *column.get_mut(row as usize)? = Some(place);
            }
        }
        let same = folds.iter().zip(0..).all(|(fold, place)| {
            let column = &columns[&fold.cv_repetition];
            predicted_by(column, place).eq(fold.predicted.iter().copied())
                && learned_by(column, role, place).eq(fold.learned.iter().copied())
        });
        same.then_some(columns)
    }

    /// The folds as one line for each row that a fold learns or predicts.
    fn fold_rows(&self) -> Result<Vec<u8>> {
        let folds = self.store.folds.iter().zip(0..);
        let lines = folds.flat_map(|(fold, place)| {
            let learned = fold.learned.iter().map(move |&row| (place, 0, row));
            learned.chain(fold.predicted.iter().map(move |&row| (place, 1, row)))
        });
        let mut sheet = Sheet::default();
        self.add_fold(&mut sheet, lines.clone().map(|(fold, _, _)| Some(fold)));
        let roles = texts(&["learned", "predicted"]);
        sheet.add(
            "role",
            coded(&roles, lines.clone().map(|(_, role, _)| Some(role))),
        );
        let names = &self.store.samples.names;
        if self.parts.column("name") && !names.is_empty() {
            let rows = lines.clone().map(|(_, _, row)| Some(row));
            sheet.add("name", coded(&texts(names), rows));
        }
        // Two rows can have the same name, and the names can be left out.
        sheet.integers("row", lines.map(|(_, _, row)| Some(row.into())));
        sheet.bytes(FOLDS, &[])
    }

    fn searches(&self) -> Result<Vec<u8>> {
        // A search without a trial has one line, without a number of trial.
        let searches = self.store.searches.iter().zip(0_i64..);
        type Line<'a> = (&'a Search, i64, Option<(i64, &'a Trial)>);
        let lines: Vec<Line<'_>> = searches
            .flat_map(|(search, number)| {
                let trials = (0..).zip(&search.trials).map(Some);
                let none = search.trials.is_empty().then_some(None);
                trials.chain(none).map(move |trial| (search, number, trial))
            })
            .collect();
        let trials = || {
            lines
                .iter()
                .map(|(_, _, trial)| trial.map(|(_, trial)| trial))
        };
        let mut sheet = Sheet::default();
        sheet.integers("search", lines.iter().map(|line| Some(line.1)));
        let models = lines.iter().map(|line| line.0.model);
        sheet.add("model", coded(&self.models, models));
        self.add_fold(&mut sheet, lines.iter().map(|line| line.0.fold));
        sheet.integers("trial", lines.iter().map(|line| Some(line.2?.0)));
        let models = trials().map(|trial| trial?.model);
        sheet.add("trial_model", coded(&self.models, models));
        let operators = |t: &Trial| json_unless(t.operators.is_empty(), &t.operators);
        sheet.text("operators", trials().map(|trial| operators(trial?)));
        sheet.text("state", trials().map(|trial| Some(&trial?.state)));
        sheet.text("metric", lines.iter().map(|line| Some(&line.0.metric)));
        sheet.numbers("score", trials().map(|trial| trial?.score));
        sheet.numbers("seconds", trials().map(|trial| trial?.seconds));
        let params = |t: &Trial| json_unless(t.params.is_empty(), &t.params);
        sheet.text("params", trials().map(|trial| params(trial?)));
        let errors = trials().map(|trial| Some(self.message(trial?.error.as_ref()?)));
        sheet.text("error", errors);
        sheet.numbers("best_score", lines.iter().map(|line| line.0.score));
        let params = |s: &Search| json_unless(s.params.is_empty(), &s.params);
        sheet.text("best_params", lines.iter().map(|line| params(line.0)));
        let optimizer = |s: &Search| json_unless(s.optimizer.is_empty(), &s.optimizer);
        sheet.text("optimizer", lines.iter().map(|line| optimizer(line.0)));
        sheet.bytes(SEARCHES, &[])
    }

    /// The index of the predictions, and the predictions when the files hold some.
    fn evaluations(&self) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
        let store = self.store;
        let evaluations = &store.evaluations;
        let held: Vec<bool> = evaluations.iter().map(|one| self.holds(one)).collect();
        let predicted = evaluations.iter().zip(&held).map(|(one, held)| {
            Ok(match &one.predicted {
                Kept::Here(predicted) if *held => Some(Arc::clone(predicted)),
                Kept::InFile(number) if *held => Some(Arc::new(load(store, *number)?)),
                _ => None,
            })
        });
        let predicted = predicted.collect::<Result<Vec<_>>>()?;
        let (first_lines, predictions) = self.predictions(&held, &predicted)?;

        let mut sheet = Sheet::default();
        let models = evaluations.iter().map(|one| Some(one.model));
        sheet.add("model", coded(&self.models, models));
        let outputs = evaluations.iter().map(|e| self.output(e.model, e.output));
        sheet.text("output", outputs.map(|output| output.name.as_ref()));
        let partitions = evaluations.iter().map(|one| one.partition);
        sheet.words("partition", &PARTITIONS, partitions);
        let predictors = evaluations.iter().map(|one| match one.predictor {
            Predictor::Fold(_) => Predictor::Fold(0),
            other => other,
        });
        sheet.words("predictor", &PREDICTORS, predictors);
        self.add_fold(&mut sheet, evaluations.iter().map(fold_of));
        let presences =
            evaluations
                .iter()
                .zip(&held)
                .map(|(one, held)| match (&one.predicted, held) {
                    (Kept::Dropped, _) => Presence::Dropped,
                    (_, true) => Presence::Kept,
                    (_, false) => Presence::LeftOut,
                });
        sheet.words("predictions", &PRESENCES, presences);
        let held_rows = || {
            evaluations
                .iter()
                .zip(&held)
                .map(|(e, held)| held.then_some(&*e.rows))
        };
        let counts = held_rows().map(|rows| Some(rows?.len() as i64));
        sheet.integers("n_rows", counts);
        sheet.integers("first_line", first_lines);
        // Most models predict the same rows: a list is written once.
        let mut known = HashMap::new();
        let same: Vec<Option<i64>> = (0..)
            .zip(held_rows())
            .map(|(line, rows)| {
                let first = *known.entry(rows?).or_insert(line);
                (first != line).then_some(first)
            })
            .collect();
        let rows = held_rows().zip(&same);
        let rows = rows.map(|(rows, same)| rows.filter(|_| same.is_none()));
        sheet.push("rows", lists(rows));
        sheet.integers("same_rows_as", same);
        let probabilities = predicted.iter().map(|p| p.as_ref()?.probabilities.as_ref());
        let classes = probabilities.map(|p| Some(json(&p?.classes[..])));
        sheet.text("classes", classes);
        let coverages = predicted.iter().map(|one| {
            let intervals = &one.as_ref()?.intervals;
            let coverages: Vec<f64> = intervals.iter().map(|one| one.coverage).collect();
            json_unless(coverages.is_empty(), &coverages)
        });
        sheet.text("coverages", coverages);
        let measured = evaluations.iter().zip(&held).map(|(one, held)| {
            (*held && self.parts.measured && one.measured.is_some()).then_some(true)
        });
        sheet.add("own_measured", Arc::new(measured.collect::<BooleanArray>()));
        let unpredicted = evaluations.iter().zip(&held).map(|(one, held)| {
            let rows = one.unpredicted.iter();
            let rows: Vec<_> = rows.map(|(row, why)| (row, self.message(why))).collect();
            json_unless(rows.is_empty() || !held, &rows)
        });
        sheet.text("unpredicted", unpredicted);
        Ok((sheet.bytes(EVALUATIONS, &[])?, predictions))
    }

    /// The first line of each evaluation in `predictions.parquet`, and this file.
    #[allow(clippy::type_complexity)]
    fn predictions(
        &self,
        held: &[bool],
        predicted: &[Option<Arc<Predicted>>],
    ) -> Result<(Vec<Option<i64>>, Option<Vec<u8>>)> {
        let store = self.store;
        let targets = &store.samples.targets;
        let evaluations = store.evaluations.iter().zip(held).zip(predicted);
        let evaluations = evaluations.map(|((one, held), predicted)| {
            let measured = one
                .measured
                .as_ref()
                .filter(|_| *held && self.parts.measured);
            (one, measured, predicted.as_deref())
        });

        // The columns that the evaluations need, all of them together.
        let mut measured_of = BTreeSet::<u32>::new();
        let mut predicted_of = BTreeSet::<u32>::new();
        let mut classes_of = BTreeSet::<(u32, u32)>::new();
        let mut limits_of = Vec::<(f64, u32)>::new();
        let mut outputs = BTreeSet::<&str>::new();
        for (one, measured, predicted) in evaluations.clone() {
            let output = self.output(one.model, one.output);
            if measured.is_some() {
                measured_of.extend(&output.targets);
            }
            let Some(predicted) = predicted else { continue };
            outputs.extend(output.name.as_deref());
            predicted_of.extend(&output.targets);
            if let (Some(p), Some(&target)) = (&predicted.probabilities, output.targets.first()) {
                classes_of.extend(p.classes.iter().map(|&class| (target, class)));
            }
            for interval in &predicted.intervals {
                for &target in &output.targets {
                    if !limits_of.contains(&(interval.coverage, target)) {
                        limits_of.push((interval.coverage, target));
                    }
                }
            }
        }
        limits_of.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let outputs: Vec<&str> = outputs.into_iter().collect();

        let empty = || Growing::Numbers(Vec::new());
        let mut file = PredictionLines::default();
        file.add(
            "model",
            Growing::Coded(Arc::clone(&self.models), Vec::new()),
        );
        if !outputs.is_empty() {
            file.add("output", Growing::coded(&outputs));
        }
        let words = PARTITIONS.map(|(name, _)| name);
        file.add("partition", Growing::coded(&words));
        let words = PREDICTORS.map(|(name, _)| name);
        file.add("predictor", Growing::coded(&words));
        if !store.folds.is_empty() {
            file.add("fold", Growing::Coded(Arc::clone(&self.folds), Vec::new()));
            file.add("cv_repetition", Growing::Integers(Vec::new()));
        }
        let names = self.parts.column("name") && !store.samples.names.is_empty();
        if names {
            file.add("name", Growing::coded(&store.samples.names));
        }
        for target in measured_of {
            let cells = growing(&targets[target as usize]);
            file.add(&column("measured", targets, target), cells);
        }
        for target in predicted_of {
            let cells = growing(&targets[target as usize]);
            file.add(&column("predicted", targets, target), cells);
        }
        for (target, class) in classes_of {
            file.add(&probability_column(targets, target, class), empty());
        }
        for (coverage, target) in limits_of {
            for name in limit_columns(targets, target, coverage) {
                file.add(&name, empty());
            }
        }

        let mut first_lines = Vec::with_capacity(store.evaluations.len());
        for (one, measured, predicted) in evaluations {
            let rows = one.rows.len();
            if rows == 0 || (measured.is_none() && predicted.is_none()) {
                first_lines.push(None);
                continue;
            }
            first_lines.push(Some((file.written + file.waiting) as i64));
            let output = self.output(one.model, one.output);
            let end = file.waiting + rows;
            file.get("model").fill(Some(one.model), end);
            if let Some(name) = &output.name {
                let code = outputs.binary_search(&name.as_str()).ok();
                if let Some(code) = code {
                    file.get("output").fill(Some(code as u32), end);
                }
            }
            file.get("partition")
                .fill(word(&PARTITIONS, &one.partition), end);
            let (predictor, fold) = match one.predictor {
                Predictor::Fold(fold) => (Predictor::Fold(0), Some(fold)),
                other => (other, None),
            };
            file.get("predictor")
                .fill(word(&PREDICTORS, &predictor), end);
            if let Some(fold) = fold {
                file.get("fold").fill(Some(fold), end);
                let repetition = store.folds[fold as usize].cv_repetition;
                file.get("cv_repetition").fill(Some(repetition), end);
            }
            if names {
                if let Growing::Coded(_, codes) = file.get("name") {
                    codes.extend(one.rows.iter().map(|&row| Some(row)));
                }
            }
            let model = &store.models[one.model as usize].id;
            let mut add = |name: &str, matrix: &Matrix, at: usize, width: usize, target: u32| {
                if (matrix.len(), matrix.width()) != (rows, width) {
                    let (lines, columns) = (matrix.len(), matrix.width());
                    return Err(in_file(PREDICTIONS, format!(
                        "the model `{model}` gives {lines} x {columns} values of `{name}` for {rows} rows and {width} columns"
                    )));
                }
                let values = matrix.iter().map(|row| row[at]);
                let wrong = |value| not_a_class(PREDICTIONS, &targets[target as usize], value);
                file.get(name).values(values).map_err(wrong)
            };
            let width = output.targets.len();
            for (at, &target) in output.targets.iter().enumerate() {
                if let Some(measured) = measured {
                    add(
                        &column("measured", targets, target),
                        measured,
                        at,
                        width,
                        target,
                    )?;
                }
                let Some(predicted) = predicted else { continue };
                let name = column("predicted", targets, target);
                add(&name, &predicted.values, at, width, target)?;
                for Interval {
                    coverage,
                    lower,
                    upper,
                } in &predicted.intervals
                {
                    let [low, high] = limit_columns(targets, target, *coverage);
                    add(&low, lower, at, width, target)?;
                    add(&high, upper, at, width, target)?;
                }
            }
            let probabilities = predicted.and_then(|one| one.probabilities.as_ref());
            if let (Some(p), Some(&target)) = (probabilities, output.targets.first()) {
                for (at, &class) in p.classes.iter().enumerate() {
                    let name = probability_column(targets, target, class);
                    add(&name, &p.values, at, p.classes.len(), target)?;
                }
            }
            file.end(end)?;
        }
        Ok((first_lines, file.bytes()?))
    }
}

fn fold_of(evaluation: &Evaluation) -> Option<u32> {
    match evaluation.predictor {
        Predictor::Fold(fold) => Some(fold),
        _ => None,
    }
}

fn not_a_class(file: &str, target: &Target, value: f64) -> FileError {
    let count = target.classes.as_ref().map_or(0, Vec::len);
    let name = &target.name;
    in_file(
        file,
        format!("{value} is not the number of one of the {count} classes of `{name}`"),
    )
}

fn load(store: &RunStore, number: u32) -> Result<Predicted> {
    let source = store.source.as_ref();
    let source = source.ok_or_else(|| FileError("the file of the predictions is closed".into()))?;
    source.read(number).map_err(FileError)
}

/// `predictions.parquet` while it is written. Evaluations follow each other in large groups, where
/// a name is there once. A reader goes straight to the pages that hold its lines.
#[derive(Default)]
struct PredictionLines {
    names: Vec<String>,
    columns: Vec<Growing>,
    places: HashMap<String, usize>,
    /// Lines that are in the columns and not yet in the file.
    waiting: usize,
    written: usize,
    writer: Option<ArrowWriter<Vec<u8>>>,
}

impl PredictionLines {
    fn add(&mut self, name: &str, column: Growing) {
        self.places.insert(name.into(), self.columns.len());
        self.names.push(name.into());
        self.columns.push(column);
    }

    fn get(&mut self, name: &str) -> &mut Growing {
        &mut self.columns[self.places[name]]
    }

    /// End an evaluation: the columns that it does not use have empty cells.
    fn end(&mut self, lines: usize) -> Result<()> {
        for column in &mut self.columns {
            column.fill(None, lines);
        }
        self.waiting = lines;
        match lines >= BATCH {
            true => self.write(),
            false => Ok(()),
        }
    }

    fn write(&mut self) -> Result<()> {
        let fields = self.names.iter().zip(&self.columns);
        let fields: Vec<_> = fields.map(|(name, column)| column.field(name)).collect();
        let schema = Arc::new(Schema::new(fields));
        let columns = self.columns.iter_mut().map(Growing::take).collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns)
            .map_err(|error| in_file(PREDICTIONS, error))?;
        let mut file = match self.writer.take() {
            Some(file) => file,
            None => writer(PREDICTIONS, schema)?,
        };
        let written = file.write(&batch);
        written.map_err(|error| in_file(PREDICTIONS, error))?;
        self.writer = Some(file);
        self.written += std::mem::take(&mut self.waiting);
        Ok(())
    }

    fn bytes(mut self) -> Result<Option<Vec<u8>>> {
        if self.waiting > 0 {
            self.write()?;
        }
        let bytes = self.writer.map(ArrowWriter::into_inner).transpose();
        bytes.map_err(|error| in_file(PREDICTIONS, error))
    }
}

/// Where the files are.
#[derive(Clone)]
enum Source {
    Folder(PathBuf),
    Files(ReadFile),
}

impl Source {
    fn read(&self, name: &str) -> Result<Vec<u8>> {
        let bytes = match self {
            Self::Folder(folder) => std::fs::read(folder.join(name)),
            Self::Files(read) => read(name),
        };
        bytes.map_err(|error| in_file(name, error))
    }
}

fn sha256(bytes: &[u8]) -> String {
    hex(Sha256::digest(bytes))
}

fn hex(digest: impl AsRef<[u8]>) -> String {
    let bytes = digest.as_ref().iter();
    bytes.map(|byte| format!("{byte:02x}")).collect()
}

/// Refuse a file with another SHA-256 than the one that the run wrote.
fn same_file(name: &str, known: &str, found: &str) -> Result<()> {
    if found == known {
        return Ok(());
    }
    Err(in_file(
        name,
        "this is not the file that the run wrote: it is damaged, or it was changed. Put back the \
         file, or save the results again",
    ))
}

/// The predictions of a file, read when they are asked for.
struct PredictionFile {
    source: Source,
    /// The SHA-256 of the file.
    sha256: String,
    targets: Vec<Target>,
    /// By evaluation.
    places: Vec<Place>,
    /// The description of the file, and its bytes when it is not in a folder.
    opened: OnceLock<Result<(Bytes, ArrowReaderMetadata)>>,
}

/// Where the predictions of an evaluation are, and what they have.
struct Place {
    lines: std::ops::Range<usize>,
    targets: Vec<u32>,
    classes: Option<Vec<u32>>,
    coverages: Vec<f64>,
}

impl std::fmt::Debug for PredictionFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PredictionFile({} evaluations)", self.places.len())
    }
}

impl PredictionSource for PredictionFile {
    fn read(&self, number: u32) -> std::result::Result<Predicted, String> {
        let place = self.places.get(number as usize).ok_or(
            "this file does not hold these predictions: write it again with their partition in `predictions`",
        )?;
        Ok(self.predicted(place)?)
    }
}

impl PredictionFile {
    fn open(&self) -> Result<(Bytes, ArrowReaderMetadata)> {
        let options = ArrowReaderOptions::new().with_offset_index_policy(PageIndexPolicy::Optional);
        let (bytes, metadata) = match &self.source {
            Source::Folder(folder) => {
                let (mut file, mut digest) = (open_file(folder)?, Sha256::new());
                io::copy(&mut file, &mut digest).map_err(|error| in_file(PREDICTIONS, error))?;
                same_file(PREDICTIONS, &self.sha256, &hex(digest.finalize()))?;
                (Bytes::new(), ArrowReaderMetadata::load(&file, options))
            }
            Source::Files(_) => {
                let bytes = Bytes::from(self.source.read(PREDICTIONS)?);
                same_file(PREDICTIONS, &self.sha256, &sha256(&bytes))?;
                let metadata = ArrowReaderMetadata::load(&bytes, options);
                (bytes, metadata)
            }
        };
        Ok((
            bytes,
            metadata.map_err(|error| in_file(PREDICTIONS, error))?,
        ))
    }

    fn lines(&self, place: &Place, columns: &[String]) -> Result<Lines> {
        let opened = self.opened.get_or_init(|| self.open());
        let (bytes, metadata) = opened.as_ref().map_err(Clone::clone)?;
        let (metadata, lines) = (metadata.clone(), place.lines.clone());
        match &self.source {
            // A reader moves the position of its file: each one has its own.
            Source::Folder(folder) => {
                Lines::part(PREDICTIONS, open_file(folder)?, metadata, lines, columns)
            }
            Source::Files(_) => Lines::part(PREDICTIONS, bytes.clone(), metadata, lines, columns),
        }
    }

    /// The columns of a kind, one for each target of the output.
    fn of_targets(&self, kind: &str, place: &Place) -> Vec<String> {
        let targets = place.targets.iter();
        targets
            .map(|&target| column(kind, &self.targets, target))
            .collect()
    }

    fn values(&self, lines: &Lines, names: &[String], place: &Place) -> Result<Matrix> {
        let columns = names.iter().zip(&place.targets);
        let columns =
            columns.map(|(name, &t)| target_values(lines, name, &self.targets[t as usize]));
        Ok(side_by_side(columns.collect::<Result<_>>()?))
    }

    fn measured(&self, place: &Place) -> Result<Matrix> {
        if place.lines.is_empty() {
            return Ok(Matrix::default());
        }
        let names = self.of_targets("measured", place);
        self.values(&self.lines(place, &names)?, &names, place)
    }

    fn predicted(&self, place: &Place) -> Result<Predicted> {
        let classes = place.classes.as_deref();
        if place.lines.is_empty() {
            return Ok(Predicted {
                probabilities: classes.map(|classes| Probabilities {
                    classes: classes.into(),
                    values: Matrix::default(),
                }),
                ..Predicted::default()
            });
        }
        let values = self.of_targets("predicted", place);
        let probabilities = classes
            .zip(place.targets.first())
            .map(|(classes, &target)| {
                let names = classes.iter();
                let names = names.map(|&class| probability_column(&self.targets, target, class));
                names.collect::<Vec<_>>()
            });
        let limits = place.coverages.iter().map(|&coverage| {
            let pairs = place.targets.iter();
            let pairs = pairs.map(|&target| limit_columns(&self.targets, target, coverage));
            let (lower, upper): (Vec<_>, Vec<_>) = pairs.map(|[low, high]| (low, high)).unzip();
            (coverage, lower, upper)
        });
        let limits: Vec<_> = limits.collect();

        let mut names = values.clone();
        names.extend(probabilities.iter().flatten().cloned());
        names.extend(
            limits
                .iter()
                .flat_map(|(_, low, high)| low.iter().chain(high).cloned()),
        );
        let lines = self.lines(place, &names)?;
        let numbers = |names: &[String]| -> Result<Matrix> {
            let columns = names.iter().map(|name| lines.numbers(name));
            Ok(side_by_side(columns.collect::<Result<_>>()?))
        };
        let probabilities = probabilities.map(|names| -> Result<_> {
            Ok(Probabilities {
                classes: classes.unwrap_or_default().into(),
                values: numbers(&names)?,
            })
        });
        let intervals = limits.iter().map(|(coverage, lower, upper)| {
            Ok(Interval {
                coverage: *coverage,
                lower: numbers(lower)?,
                upper: numbers(upper)?,
            })
        });
        Ok(Predicted {
            values: self.values(&lines, &values, place)?,
            probabilities: probabilities.transpose()?,
            intervals: intervals.collect::<Result<_>>()?,
        })
    }
}

fn open_file(folder: &std::path::Path) -> Result<File> {
    File::open(folder.join(PREDICTIONS)).map_err(|error| in_file(PREDICTIONS, error))
}

/// The folds by name and repetition.
type FoldNames<'a> = HashMap<(&'a str, u32), u32>;

fn read_folds(lines: &Lines, known: &FoldNames) -> Result<Vec<Option<u32>>> {
    let names = lines.labels("fold")?;
    let repetitions = lines.counts("cv_repetition")?;
    // A fold has many lines: its name is looked up once.
    let mut found = HashMap::new();
    let folds = names
        .codes
        .iter()
        .zip(repetitions)
        .map(|(&code, repetition)| {
            let Some(name) = names.values.get(code as usize) else {
                return Ok(None);
            };
            let repetition = repetition.unwrap_or(0);
            if let Some(&fold) = found.get(&(code, repetition)) {
                return Ok(Some(fold));
            }
            let fold = known.get(&(name.as_str(), repetition)).copied();
            let fold = fold.ok_or_else(|| lines.error(format!("{RUN} has no fold `{name}`")))?;
            found.insert((code, repetition), fold);
            Ok(Some(fold))
        });
    folds.collect()
}

impl RunStore {
    fn open_source(source: Source) -> Result<Self> {
        let text = source.read(RUN)?;
        check_format(&text)?;
        let file: RunFile<'static> =
            serde_json::from_slice(&text).map_err(|error| in_file(RUN, error))?;
        let maybe = |name: &str| {
            let known = file.files.get(name);
            let lines = known.map(|known| {
                let bytes = source.read(name)?;
                same_file(name, known, &sha256(&bytes))?;
                Lines::read(name, bytes)
            });
            lines.transpose()
        };
        let read = |name: &str| {
            let lines = maybe(name)?;
            lines.ok_or_else(|| in_file(RUN, format!("the results have no file `{name}`")))
        };
        let targets = file.targets.into_owned();

        let lines = read(MODELS)?;
        let models = read_models(&lines, &targets)?;
        let ids: Vec<&str> = models.iter().map(|model| model.id.as_str()).collect();
        let known = positions(&ids);
        if known.len() < models.len() {
            return Err(lines.error("two models have the same `id`"));
        }
        let folds: Vec<Fold> = file
            .folds
            .into_iter()
            .map(|fold| Fold {
                name: fold.name.into_owned(),
                cv_repetition: fold.cv_repetition,
                held_out: fold.held_out,
                ..Fold::default()
            })
            .collect();
        let names = folds
            .iter()
            .map(|fold| (fold.name.as_str(), fold.cv_repetition));
        let names: FoldNames = names.zip(0..).collect();
        if names.len() < folds.len() {
            return Err(in_file(RUN, "two folds have the same name"));
        }

        let fits = read_fits(&read(FITS)?, &known, &names)?;
        let scores = read_scores(&read(SCORES)?, &known, &names, &models, &targets)?;
        let searches = match maybe(SEARCHES)? {
            Some(lines) => read_searches(&lines, &known, &names)?,
            None => Vec::new(),
        };
        let sample_lines = maybe(SAMPLES)?;
        let mut samples = match &sample_lines {
            Some(lines) => read_samples(lines, &targets)?,
            None => Samples::default(),
        };
        let rows = samples.role.len();
        let placed = match (maybe(FOLDS)?, &sample_lines) {
            (Some(lines), _) => read_fold_rows(&lines, &names, rows)?,
            (None, Some(lines)) => read_fold_columns(lines, &names, &folds, &samples.role)?,
            (None, None) => Vec::new(),
        };
        let (mut evaluations, mut places) = (Vec::new(), Vec::new());
        let mut measured = Vec::new();
        if let Some(lines) = maybe(EVALUATIONS)? {
            (evaluations, places) = read_evaluations(&lines, &known, &names, &models, rows)?;
            measured = lines.bools("own_measured")?;
        }
        let predictions = PredictionFile {
            source: source.clone(),
            sha256: file.files.get(PREDICTIONS).cloned().unwrap_or_default(),
            targets: targets.clone(),
            places,
            opened: OnceLock::new(),
        };
        for (number, _) in measured
            .iter()
            .enumerate()
            .filter(|(_, own)| **own == Some(true))
        {
            let values = predictions.measured(&predictions.places[number])?;
            evaluations[number].measured = Some(values);
        }
        drop(names);
        let mut folds = folds;
        for (fold, (learned, predicted)) in folds.iter_mut().zip(placed) {
            (fold.learned, fold.predicted) = (learned.into(), predicted.into());
        }
        samples.targets = targets;
        let selection = file.selection.map(Cow::into_owned);
        let failures = file.failures.into_owned();
        check_models(selection.as_ref(), &failures, models.len())?;
        Ok(Self {
            run: file.run.into_owned(),
            samples,
            folds,
            models,
            fits,
            evaluations,
            scores,
            selection,
            searches,
            failures,
            source: Some(Arc::new(predictions)),
        })
    }
}

fn check_format(text: &[u8]) -> Result<()> {
    #[derive(Deserialize)]
    struct Format {
        format: Option<u32>,
    }
    let found: Format = serde_json::from_slice(text).map_err(|error| in_file(RUN, error))?;
    match found.format {
        Some(FORMAT) => Ok(()),
        Some(other) => Err(in_file(
            RUN,
            format!("these results have the format {other}, and this version of nirs4all reads the format {FORMAT}"),
        )),
        None => Err(in_file(RUN, "it does not describe the results of a run: it has no `format`")),
    }
}

/// The models that `run.json` calls by their line must be there.
fn check_models(selection: Option<&Selection>, failures: &[Failure], count: usize) -> Result<()> {
    let mut models: Vec<u32> = failures
        .iter()
        .filter_map(|failure| failure.model)
        .collect();
    if let Some(selection) = selection {
        models.extend(selection.ranked.iter().map(|one| one.model));
        models.extend(selection.excluded.iter().map(|one: &Excluded| one.model));
        models.extend(selection.refits.iter().map(|one| one.model));
        models.extend(selection.chosen.iter().chain(&selection.effective));
    }
    match models.iter().find(|&&model| model as usize >= count) {
        Some(model) => Err(in_file(
            RUN,
            format!("there is no model {model} in {MODELS}"),
        )),
        None => Ok(()),
    }
}

fn read_models(lines: &Lines, targets: &[Target]) -> Result<Vec<Model>> {
    type Params = BTreeMap<String, Value>;
    let text = |name: &str| lines.all(name, lines.texts(name)?);
    let ids = text("id")?;
    let known = positions(&ids);
    let target_names: Vec<&str> = targets.iter().map(|target| target.name.as_str()).collect();
    let target_places = positions(&target_names);

    let mut branches = vec![Vec::new(); lines.rows];
    for level in 1.. {
        let name = format!("branch_{level}");
        if !lines.has(&name) {
            break;
        }
        for (branch, name) in branches.iter_mut().zip(lines.texts(&name)?) {
            branch.extend(name);
        }
    }
    let mut names = text("name")?.into_iter();
    let mut operators = lines.texts("operator")?.into_iter();
    let mut preprocessings = text("preprocessings")?.into_iter();
    let mut sources = lines.texts("source")?.into_iter();
    let mut groups = lines.texts("group")?.into_iter();
    let roles = lines.words("role", &MODEL_ROLES)?;
    let mut params = lines.json::<Params>("params")?.into_iter();
    let mut default_params = lines.json::<Params>("default_params")?.into_iter();
    let mut refit_params = lines.json::<Params>("refit_params")?.into_iter();
    let mut choices = lines.json::<Params>("choices")?.into_iter();
    let mut steps = lines.json("steps")?.into_iter();
    let inputs = lines.json::<Vec<String>>("inputs")?;
    let outputs = lines.json::<Vec<OutputNames>>("outputs")?;
    let mut recipe_ids = text("recipe_id")?.into_iter();
    let mut variants = text("variant")?.into_iter();
    let mut nodes = text("node")?.into_iter();

    let place = |known: &HashMap<&str, u32>, name: &String| {
        let found = known.get(name.as_str()).copied();
        found.ok_or_else(|| lines.error(format!("`{name}` is not known")))
    };
    let mut models = Vec::with_capacity(lines.rows);
    for (line, id) in ids.iter().enumerate() {
        let inputs = inputs[line].iter().map(|name| place(&known, name));
        let outputs = outputs[line].iter().map(|output| {
            let targets = output.targets.iter();
            let targets = targets.map(|name| place(&target_places, name));
            Ok(Output {
                name: output.name.clone(),
                targets: targets.collect::<Result<_>>()?,
            })
        });
        models.push(Model {
            id: id.clone(),
            recipe_id: recipe_ids.next().unwrap_or_default(),
            name: names.next().unwrap_or_default(),
            operator: operators.next().flatten(),
            branch: std::mem::take(&mut branches[line]),
            source: sources.next().flatten(),
            group: groups.next().flatten(),
            steps: steps.next().unwrap_or_default(),
            preprocessings: preprocessings.next().unwrap_or_default(),
            params: params.next().unwrap_or_default(),
            default_params: default_params.next().unwrap_or_default(),
            refit_params: refit_params.next().unwrap_or_default(),
            choices: choices.next().unwrap_or_default(),
            role: roles[line],
            inputs: inputs.collect::<Result<_>>()?,
            outputs: outputs.collect::<Result<_>>()?,
            variant: variants.next().unwrap_or_default(),
            node: nodes.next().unwrap_or_default(),
        });
    }
    Ok(models)
}

/// The model of each line.
fn read_model_places(lines: &Lines, known: &HashMap<&str, u32>) -> Result<Vec<u32>> {
    let models = lines.mapped("model", |id| known.get(id).copied())?;
    lines.all("model", models)
}

fn read_fits(lines: &Lines, known: &HashMap<&str, u32>, names: &FoldNames) -> Result<Vec<Fit>> {
    let models = read_model_places(lines, known)?;
    let folds = read_folds(lines, names)?;
    let states = lines.words("state", &STATES)?;
    let mut params = lines.json("params")?.into_iter();
    let learned = lines.all("n_learned", lines.counts("n_learned")?)?;
    let excluded = lines.all("n_excluded", lines.counts("n_excluded")?)?;
    let features = lines.counts("n_features")?;
    let seconds = lines.maybe_numbers("seconds")?;
    let weights_test = lines.maybe_numbers("weight_test")?;
    let weights_train = lines.maybe_numbers("weight_train")?;
    let mut classes = lines.texts("classes_id")?.into_iter();
    let mut errors = lines.texts("error")?.into_iter();
    let fits = (0..lines.rows).map(|line| {
        let error = errors.next().flatten().unwrap_or_default();
        Fit {
            model: models[line],
            fold: folds[line],
            params: params.next().unwrap_or_default(),
            n_learned: learned[line],
            n_excluded: excluded[line],
            n_features: features[line],
            seconds: seconds[line],
            weight_test: weights_test[line],
            weight_train: weights_train[line],
            state: match states[line] {
                0 => FitState::Completed,
                1 => FitState::Failed(error),
                _ => FitState::Skipped(error),
            },
            classes_id: classes.next().flatten(),
        }
    });
    Ok(fits.collect())
}

/// The position of the output of each line in its model.
fn read_outputs(lines: &Lines, places: &[u32], models: &[Model]) -> Result<Vec<u32>> {
    let names = lines.labels("output")?;
    let outputs = places
        .iter()
        .zip(names.codes.iter())
        .map(|(&model, &code)| {
            let name = names.values.get(code as usize);
            let outputs = &models[model as usize].outputs;
            let place = outputs
                .iter()
                .position(|output| output.name.as_ref() == name);
            let id = &models[model as usize].id;
            let place = place.ok_or_else(|| lines.error(format!("`{id}` misses an output")))?;
            Ok(place as u32)
        });
    outputs.collect()
}

fn read_scores(
    lines: &Lines,
    known: &HashMap<&str, u32>,
    names: &FoldNames,
    models: &[Model],
    targets: &[Target],
) -> Result<Vec<Score>> {
    let places = read_model_places(lines, known)?;
    let outputs = read_outputs(lines, &places, models)?;
    let partitions = lines.words("partition", &PARTITIONS)?;
    let bases = lines.words("basis", &BASES)?;
    let folds = read_folds(lines, names)?;
    let units = lines.words("unit", &UNITS)?;
    let target_names: Vec<&str> = targets.iter().map(|target| target.name.as_str()).collect();
    let target_places = positions(&target_names);
    let targets = lines.mapped("target", |name| target_places.get(name).copied())?;
    let metrics = lines.labels("metric")?;
    let natives: Vec<_> = metrics
        .values
        .iter()
        .map(|name| RegressionMetricKind::from_name(name))
        .collect();
    let custom = lines.bools("custom_metric")?;
    let values = lines.numbers("value")?;
    let counts = lines.all("count", lines.counts("count")?)?;
    let mut reasons = lines.texts("reason")?.into_iter();
    let scores = (0..lines.rows).map(|line| {
        let (model, output) = (places[line], outputs[line]);
        let target = targets[line].map(|target| {
            let of_output = &models[model as usize].outputs[output as usize].targets;
            let place = of_output.iter().position(|&one| one == target);
            let wrong = || lines.error("a score is about a target that its model does not predict");
            place.map(|place| place as u32).ok_or_else(wrong)
        });
        let code = metrics.codes[line] as usize;
        let name = metrics.values.get(code);
        let name = name.ok_or_else(|| lines.error("a line has no `metric`"))?;
        let metric = match (custom[line], natives[code]) {
            (Some(true), _) => Metric::Custom(name.clone()),
            (_, Some(kind)) => Metric::Native(kind),
            _ => return Err(lines.error(format!("the metric `{name}` is not known"))),
        };
        Ok(Score {
            key: ScoreKey {
                model,
                output,
                partition: partitions[line],
                basis: bases[line],
                fold: folds[line],
                unit: units[line],
                target: target.transpose()?,
            },
            metric,
            value: match reasons.next().flatten() {
                Some(reason) => Err(Undefined(reason)),
                None => Ok(values[line]),
            },
            count: counts[line],
        })
    });
    scores.collect()
}

fn read_searches(
    lines: &Lines,
    known: &HashMap<&str, u32>,
    names: &FoldNames,
) -> Result<Vec<Search>> {
    let place = |id: &str| known.get(id).copied();
    let numbers = lines.all("search", lines.integers("search")?)?;
    let models = lines.mapped("model", place)?;
    let folds = read_folds(lines, names)?;
    let trials = lines.integers("trial")?;
    let trial_models = lines.mapped("trial_model", place)?;
    let mut operators = lines.json::<Vec<String>>("operators")?.into_iter();
    let mut states = lines.texts("state")?.into_iter();
    let metrics = lines.all("metric", lines.texts("metric")?)?;
    let scores = lines.maybe_numbers("score")?;
    let seconds = lines.maybe_numbers("seconds")?;
    let mut params = lines.json("params")?.into_iter();
    let mut errors = lines.texts("error")?.into_iter();
    let best_scores = lines.maybe_numbers("best_score")?;
    let best_params = lines.json::<BTreeMap<String, Value>>("best_params")?;
    let optimizers = lines.json::<BTreeMap<String, Value>>("optimizer")?;
    let mut searches: Vec<Search> = Vec::new();
    for line in 0..lines.rows {
        if line == 0 || numbers[line] != numbers[line - 1] {
            searches.push(Search {
                model: models[line],
                fold: folds[line],
                metric: metrics[line].clone(),
                optimizer: optimizers[line].clone(),
                params: best_params[line].clone(),
                score: best_scores[line],
                trials: Vec::new(),
            });
        }
        let trial = Trial {
            model: trial_models[line],
            operators: operators.next().unwrap_or_default(),
            state: states.next().flatten().unwrap_or_default(),
            params: params.next().unwrap_or_default(),
            score: scores[line],
            seconds: seconds[line],
            error: errors.next().flatten(),
        };
        if let (Some(search), Some(_)) = (searches.last_mut(), trials[line]) {
            search.trials.push(trial);
        }
    }
    Ok(searches)
}

fn read_samples(lines: &Lines, targets: &[Target]) -> Result<Samples> {
    let maybe = |name: &str| lines.has(name).then(|| lines.labels(name)).transpose();
    let names = match lines.has("name") {
        true => lines.all("name", lines.plain_texts("name")?)?,
        false => Vec::new(),
    };
    let metadata = lines.names_after("metadata.").map(|name| {
        let column = lines.column(&format!("metadata.{name}"))?;
        Ok((name.to_string(), column))
    });
    let measured: Vec<String> = (0..targets.len() as u32)
        .map(|target| column("measured", targets, target))
        .collect();
    let mut samples = Samples {
        names: names.into(),
        sample: maybe("sample")?,
        group: maybe("group")?,
        origin: maybe("origin")?,
        metadata: metadata.collect::<Result<_>>()?,
        role: lines.words("role", &ROW_ROLES)?,
        ..Samples::default()
    };
    if !measured.is_empty() && measured.iter().all(|name| lines.has(name)) {
        let columns = measured.iter().zip(targets);
        let columns = columns.map(|(name, target)| target_values(lines, name, target));
        let mut values = side_by_side(columns.collect::<Result<_>>()?);
        if values.values().iter().any(|value| value.is_nan()) {
            let known = values.values().iter().map(|value| !value.is_nan());
            samples.mask = Some(known.collect());
            for value in values
                .values_mut()
                .iter_mut()
                .filter(|value| value.is_nan())
            {
                *value = 0.0;
            }
        }
        samples.measured = values;
    }
    Ok(samples)
}

/// The rows that a fold learns, and those that it predicts.
type FoldRows = (Vec<u32>, Vec<u32>);

fn read_fold_columns(
    lines: &Lines,
    names: &FoldNames,
    folds: &[Fold],
    role: &[RowRole],
) -> Result<Vec<FoldRows>> {
    let repetitions: BTreeSet<u32> = folds.iter().map(|fold| fold.cv_repetition).collect();
    let mut columns = FoldColumns::new();
    for &repetition in &repetitions {
        let name = fold_column(repetitions.len(), repetition);
        if !lines.has(&name) {
            // The rows of the folds were left out.
            return Ok(Vec::new());
        }
        let column = lines.mapped(&name, |fold| names.get(&(fold, repetition)).copied())?;
        columns.insert(repetition, column);
    }
    let rows = folds.iter().zip(0..).map(|(fold, place)| {
        let column = &columns[&fold.cv_repetition];
        let learned = learned_by(column, role, place).collect();
        (learned, predicted_by(column, place).collect())
    });
    Ok(rows.collect())
}

fn read_fold_rows(lines: &Lines, names: &FoldNames, rows: usize) -> Result<Vec<FoldRows>> {
    let folds = lines.all("fold", read_folds(lines, names)?)?;
    let predicted = lines.words("role", &[("learned", false), ("predicted", true)])?;
    let places = lines.all("row", lines.counts("row")?)?;
    check_rows(lines, &places, rows)?;
    let mut read = vec![FoldRows::default(); names.len()];
    for ((fold, predicted), row) in folds.into_iter().zip(predicted).zip(places) {
        let (learned, of_fold) = &mut read[fold as usize];
        match predicted {
            true => of_fold.push(row),
            false => learned.push(row),
        }
    }
    Ok(read)
}

fn check_rows(lines: &Lines, places: &[u32], rows: usize) -> Result<()> {
    match places.iter().find(|&&row| row as usize >= rows) {
        Some(row) => Err(lines.error(format!("there is no row {row} in {SAMPLES}"))),
        None => Ok(()),
    }
}

fn read_evaluations(
    lines: &Lines,
    known: &HashMap<&str, u32>,
    names: &FoldNames,
    models: &[Model],
    n_samples: usize,
) -> Result<(Vec<Evaluation>, Vec<Place>)> {
    let places = read_model_places(lines, known)?;
    let outputs = read_outputs(lines, &places, models)?;
    let partitions = lines.words("partition", &PARTITIONS)?;
    let predictors = lines.words("predictor", &PREDICTORS)?;
    let folds = read_folds(lines, names)?;
    let presences = lines.words("predictions", &PRESENCES)?;
    let first_lines = lines.counts("first_line")?;
    let lists = lines.lists("rows")?;
    let same = lines.counts("same_rows_as")?;
    let classes = lines.mapped::<Vec<u32>>("classes", |text| serde_json::from_str(text).ok())?;
    let coverages = lines.json::<Vec<f64>>("coverages")?;
    let mut unpredicted = lines.json::<Vec<(u32, String)>>("unpredicted")?.into_iter();

    let mut evaluations: Vec<Evaluation> = Vec::with_capacity(lines.rows);
    let mut read = Vec::with_capacity(lines.rows);
    for (line, list) in lists.into_iter().enumerate() {
        let rows: Places = match (list, same[line]) {
            (Some(list), _) => {
                check_rows(lines, &list, n_samples)?;
                list
            }
            (None, Some(other)) => {
                let other = evaluations.get(other as usize);
                let other =
                    other.ok_or_else(|| lines.error("`same_rows_as` must name a line before"))?;
                Arc::clone(&other.rows)
            }
            (None, None) => Places::default(),
        };
        let model = &models[places[line] as usize];
        let first = first_lines[line].unwrap_or(0) as usize;
        read.push(Place {
            lines: first..first + rows.len(),
            targets: model.outputs[outputs[line] as usize].targets.clone(),
            classes: classes[line].clone(),
            coverages: coverages[line].clone(),
        });
        let fold = || folds[line].ok_or_else(|| lines.error("a line has no `fold`"));
        evaluations.push(Evaluation {
            model: places[line],
            output: outputs[line],
            predictor: match predictors[line] {
                Predictor::Fold(_) => Predictor::Fold(fold()?),
                other => other,
            },
            partition: partitions[line],
            rows,
            measured: None,
            predicted: match presences[line] {
                Presence::Kept => Kept::InFile(line as u32),
                Presence::Dropped => Kept::Dropped,
                Presence::LeftOut => Kept::InFile(NOT_THERE),
            },
            unpredicted: unpredicted.next().unwrap_or_default(),
        });
    }
    Ok((evaluations, read))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use dag_ml_core::MetricObjective;
    use serde_json::json;

    use super::*;
    use crate::store::{Column, Labels, Ranked, Refit, Step, Task};

    type Files = Vec<(String, Vec<u8>)>;

    fn labels(values: &[&str], codes: &[u32]) -> Labels {
        Labels {
            values: values.iter().map(|value| value.to_string()).collect(),
            codes: codes.into(),
        }
    }

    fn matrix<const N: usize>(rows: &[[f64; N]]) -> Matrix {
        Matrix::from_rows(rows).unwrap()
    }

    fn record(value: Value) -> BTreeMap<String, Value> {
        serde_json::from_value(value).unwrap()
    }

    fn open(files: Files) -> Result<RunStore> {
        let files: HashMap<String, Vec<u8>> = files.into_iter().collect();
        RunStore::open(Arc::new(move |name: &str| {
            let missing = || io::Error::new(io::ErrorKind::NotFound, "no such file");
            files.get(name).cloned().ok_or_else(missing)
        }))
    }

    /// The store with its predictions in memory.
    fn loaded(mut store: RunStore) -> RunStore {
        let source = store.source.clone().unwrap();
        for one in &mut store.evaluations {
            if let Kept::InFile(number) = one.predicted {
                one.predicted = Kept::Here(Arc::new(source.read(number).unwrap()));
            }
        }
        store
    }

    fn names(files: &Files) -> Vec<&str> {
        files.iter().map(|(name, _)| name.as_str()).collect()
    }

    fn file(files: &Files, name: &str) -> Lines {
        let (_, bytes) = files.iter().find(|(one, _)| one == name).unwrap();
        Lines::read(name, bytes.clone()).unwrap()
    }

    fn here(values: Matrix) -> Kept {
        Kept::Here(Arc::new(Predicted {
            values,
            ..Predicted::default()
        }))
    }

    fn fold(name: &str, cv_repetition: u32, learned: &[u32], predicted: &[u32]) -> Fold {
        Fold {
            name: name.into(),
            cv_repetition,
            learned: learned.into(),
            predicted: predicted.into(),
            held_out: false,
        }
    }

    /// Six scans of three samples, two targets, two repetitions of two folds and a test.
    fn regression() -> RunStore {
        const NONE: u32 = Labels::NONE;
        let samples = Samples {
            names: (0..6).map(|row| format!("SCAN-{row}")).collect(),
            sample: Some(labels(&["PLOT-A", "PLOT-B", "PLOT-C"], &[0, 0, 1, 1, 2, 2])),
            group: Some(labels(&["FARM-X", "FARM-Y"], &[0, 0, 0, NONE, 1, 1])),
            origin: Some(labels(&["SCAN-0"], &[NONE, 0, NONE, NONE, NONE, NONE])),
            metadata: vec![
                (
                    "site".into(),
                    Column::Text(labels(&["MAUGUIO", "LUNEL"], &[0, 1, 0, 1, NONE, 0])),
                ),
                (
                    "height".into(),
                    Column::Number([1.5, 2.5, 3.5, 4.5, 5.5, 6.5].into()),
                ),
                (
                    "year".into(),
                    Column::Integer([Some(2025), None, Some(2026), None, None, None].into()),
                ),
                (
                    "organic".into(),
                    Column::Bool([Some(true), Some(false), None, None, None, None].into()),
                ),
            ],
            role: [[RowRole::Train; 4].as_slice(), &[RowRole::Test; 2]].concat(),
            targets: vec![
                Target {
                    name: "protein".into(),
                    unit: Some("%".into()),
                    ..Target::default()
                },
                Target {
                    name: "fat".into(),
                    ..Target::default()
                },
            ],
            measured: matrix(&[
                [12.34567, 1.0],
                [12.5, 1.5],
                [13.0, 0.0],
                [13.5, 2.5],
                [14.0, 3.0],
                [14.5, 3.5],
            ]),
            mask: Some((0..12).map(|cell| cell != 5).collect()),
        };
        let model = |id: &str, outputs: Vec<Output>| Model {
            id: id.into(),
            recipe_id: format!("recipe of {id}"),
            name: format!("PLS {id}"),
            outputs,
            variant: "v".into(),
            node: "model:pls".into(),
            ..Model::default()
        };
        let output = |name: Option<&str>, targets: &[u32]| Output {
            name: name.map(str::to_string),
            targets: targets.to_vec(),
        };
        let mut models = vec![
            model("m-both", vec![output(None, &[0, 1])]),
            model(
                "m-named",
                vec![output(Some("first"), &[0]), output(Some("second"), &[1])],
            ),
            model("m-stack", vec![output(None, &[0])]),
        ];
        models[0].operator = Some("PLSRegression".into());
        models[0].branch = vec!["snv".into(), "a/b".into()];
        models[0].source = Some("nir".into());
        models[0].steps = vec![Step {
            name: "SNV".into(),
            operator: "snv".into(),
            params: record(json!({"ddof": 0})),
            seed: json!(3),
        }];
        models[0].preprocessings = "SNV".into();
        models[0].params = record(json!({"n_components": 5, "tol": 1e-6}));
        models[0].default_params = record(json!({"scale": true}));
        models[0].refit_params = record(json!({"max_iter": 10}));
        models[0].choices = record(json!({"0.snv": true}));
        models[1].role = ModelRole::Input;
        models[2].inputs = vec![0, 1];

        let evaluation =
            |model, output, predictor, partition, rows: &[u32], predicted| Evaluation {
                model,
                output,
                predictor,
                partition,
                rows: rows.into(),
                predicted,
                ..Evaluation::default()
            };
        let with_limits = Kept::Here(Arc::new(Predicted {
            values: matrix(&[[11.98765, 1.1], [12.6, 1.4]]),
            probabilities: None,
            intervals: vec![
                Interval {
                    coverage: 0.95,
                    lower: matrix(&[[10.0, 0.5], [11.0, 0.6]]),
                    upper: matrix(&[[14.0, f64::INFINITY], [15.0, 2.6]]),
                },
                Interval {
                    coverage: 0.8,
                    lower: matrix(&[[11.0, 0.8], [12.0, 0.9]]),
                    upper: matrix(&[[13.0, 1.8], [14.0, 1.9]]),
                },
            ],
        }));
        use Partition::{Cv, Test, Train};
        let mut evaluations = vec![
            evaluation(0, 0, Predictor::Fold(0), Cv, &[0, 1], with_limits),
            evaluation(
                0,
                0,
                Predictor::Fold(3),
                Cv,
                &[1, 3],
                here(matrix(&[[1.0, 2.0], [3.0, 4.0]])),
            ),
            evaluation(0, 0, Predictor::Fold(3), Train, &[0, 2], Kept::Dropped),
            evaluation(1, 1, Predictor::Refit, Test, &[4], here(matrix(&[[3.25]]))),
            evaluation(
                1,
                1,
                Predictor::Average,
                Test,
                &[4, 5],
                here(matrix(&[[3.5], [3.75]])),
            ),
            evaluation(
                2,
                0,
                Predictor::Refit,
                Test,
                &[4, 5],
                here(matrix(&[[14.1], [14.2]])),
            ),
        ];
        evaluations[3].unpredicted = vec![(5, "no spectrum for SCAN-5".into())];
        evaluations[5].measured = Some(matrix(&[[7.125], [8.125]]));

        let key = |model, output, partition, fold, target| ScoreKey {
            model,
            output,
            partition,
            fold,
            target,
            ..ScoreKey::default()
        };
        let score = |key, metric, value| Score {
            key,
            metric,
            value,
            count: 2,
        };
        let rmse = || Metric::Native(RegressionMetricKind::Rmse);
        let undefined = |text: &str| Err(Undefined(text.into()));
        let scores = vec![
            score(key(0, 0, Cv, None, None), rmse(), Ok(0.5)),
            score(key(0, 0, Cv, Some(3), Some(1)), rmse(), Ok(0.1 + 0.2)),
            score(
                key(0, 0, Cv, None, None),
                Metric::Custom("rmse".into()),
                undefined("SCAN-1 failed"),
            ),
            score(
                key(1, 1, Test, None, Some(0)),
                rmse(),
                undefined("constant target"),
            ),
        ];
        let trial = |state: &str, score| Trial {
            state: state.into(),
            params: record(json!({"n_components": 4})),
            score,
            seconds: Some(0.5),
            ..Trial::default()
        };
        let mut failed = trial("failed", None);
        failed.error = Some("SCAN-2 is wrong".into());
        failed.model = Some(1);
        failed.operators = vec!["snv".into(), "pls".into()];
        RunStore {
            run: RunHeader {
                id: "run-1".into(),
                dataset: "wheat".into(),
                dataset_id: "FINGERPRINT".into(),
                recipe: json!({"pipeline": ["snv", "pls"]}),
                task: Task::Regression,
                n_features: 100,
                random_state: json!({"seed": 42}),
                versions: [("nirs4all".to_string(), "1.11.0".to_string())].into(),
                warnings: vec!["SCAN-3 is an outlier".into()],
                notices: vec!["PLOT-A has 2 scans".into()],
                extra: record(
                    json!({"cut_points": [12.34567], "given_numbers": ["SCAN-1"],
                    "operators": {"model:1": {"library": "scikit-learn 1.7.2"}}}),
                ),
                ..RunHeader::default()
            },
            samples,
            folds: vec![
                fold("fold0", 0, &[2, 3], &[0, 1]),
                fold("fold1", 0, &[0, 1], &[2, 3]),
                fold("fold0", 1, &[1, 3], &[0, 2]),
                fold("fold1", 1, &[0, 2], &[1, 3]),
            ],
            models,
            fits: vec![
                Fit {
                    model: 0,
                    fold: Some(0),
                    params: record(json!({"n_components": 3})),
                    n_learned: 2,
                    n_excluded: 1,
                    n_features: Some(100),
                    seconds: Some(0.25),
                    weight_test: Some(0.5),
                    ..Fit::default()
                },
                Fit {
                    model: 0,
                    fold: Some(2),
                    state: FitState::Failed("SCAN-4 has no value".into()),
                    classes_id: Some("c1".into()),
                    ..Fit::default()
                },
                Fit {
                    model: 1,
                    state: FitState::Skipped("not chosen".into()),
                    ..Fit::default()
                },
            ],
            evaluations,
            scores,
            selection: Some(Selection {
                score: "cv.rmse".into(),
                objective: Some(MetricObjective::Minimize),
                scales: Some(vec![0.1, 0.3]),
                ranked: vec![Ranked {
                    model: 2,
                    value: 0.5,
                }],
                excluded: vec![Excluded {
                    model: 1,
                    reason: "SCAN-0 is not predicted".into(),
                }],
                chosen: Some(2),
                effective: Some(0),
                refits: vec![Refit {
                    model: 2,
                    selected_by: "cv.rmse".into(),
                }],
                ..Selection::default()
            }),
            searches: vec![
                Search {
                    model: Some(0),
                    fold: Some(2),
                    metric: "rmse".into(),
                    optimizer: record(json!({"engine": "n4m"})),
                    params: record(json!({"n_components": 4})),
                    score: Some(0.4),
                    trials: vec![trial("completed", Some(0.4)), failed],
                },
                Search {
                    metric: "mae".into(),
                    ..Search::default()
                },
            ],
            failures: vec![Failure {
                model: Some(0),
                stage: "fold".into(),
                fold: Some("fold0".into()),
                message: "SCAN-4 has no value".into(),
            }],
            source: None,
        }
    }

    fn classification() -> RunStore {
        let probabilities = |classes: &[u32], values| {
            Some(Probabilities {
                classes: classes.into(),
                values,
            })
        };
        let evaluation = |predictor, rows: &[u32], values, probabilities| Evaluation {
            predictor,
            partition: Partition::Cv,
            rows: rows.into(),
            predicted: Kept::Here(Arc::new(Predicted {
                values,
                probabilities,
                intervals: Vec::new(),
            })),
            ..Evaluation::default()
        };
        RunStore {
            run: RunHeader {
                task: Task::Classification,
                ..RunHeader::default()
            },
            samples: Samples {
                names: ["a", "b", "c"].map(String::from).into(),
                role: vec![RowRole::Train; 3],
                targets: vec![Target {
                    name: "species".into(),
                    classes: Some(vec!["wheat".into(), "rye".into(), "oat".into()]),
                    class_values: Some(vec![1.0, 2.0, 5.0]),
                    ..Target::default()
                }],
                measured: matrix(&[[2.0], [0.0], [1.0]]),
                ..Samples::default()
            },
            folds: vec![
                fold("fold0", 0, &[2], &[0, 1]),
                fold("fold1", 0, &[0, 1], &[2]),
            ],
            models: vec![Model {
                id: "m".into(),
                outputs: vec![Output {
                    name: None,
                    targets: vec![0],
                }],
                ..Model::default()
            }],
            evaluations: vec![
                evaluation(
                    Predictor::Fold(0),
                    &[0, 1],
                    matrix(&[[2.0], [0.0]]),
                    probabilities(&[0, 2], matrix(&[[0.25, 0.75], [1.0, 0.0]])),
                ),
                evaluation(
                    Predictor::Fold(1),
                    &[2],
                    matrix(&[[1.0]]),
                    probabilities(&[2, 1], matrix(&[[0.5, 0.5]])),
                ),
            ],
            ..RunStore::default()
        }
    }

    #[test]
    fn a_regression_comes_back_from_its_files() {
        let store = regression();
        let files = store.files(&Parts::all()).unwrap();
        let expected = [
            RUN,
            MODELS,
            FITS,
            SCORES,
            SAMPLES,
            EVALUATIONS,
            PREDICTIONS,
            SEARCHES,
        ];
        assert_eq!(names(&files), expected);
        let opened = open(files).unwrap();
        assert!(matches!(opened.evaluations[0].predicted, Kept::InFile(0)));
        // The list of rows that two evaluations have in common is there once.
        let rows = |at: usize| &opened.evaluations[at].rows;
        assert!(Arc::ptr_eq(rows(4), rows(5)));
        // The files of an opened store are those of the run.
        assert_eq!(
            loaded(open(opened.files(&Parts::all()).unwrap()).unwrap()),
            store
        );
        assert_eq!(loaded(opened), store);
    }

    #[test]
    fn classes_are_written_by_name_and_come_back_as_numbers() {
        let store = classification();
        let files = store.files(&Parts::all()).unwrap();
        let samples = file(&files, SAMPLES);
        let text = |lines: &Lines, name: &str| {
            let cells = lines.texts(name).unwrap().into_iter();
            cells.map(Option::unwrap_or_default).collect::<Vec<_>>()
        };
        assert_eq!(text(&samples, "measured"), ["oat", "wheat", "rye"]);
        assert_eq!(text(&samples, "fold"), ["fold0", "fold0", "fold1"]);
        let predictions = file(&files, PREDICTIONS);
        assert_eq!(text(&predictions, "name"), ["a", "b", "c"]);
        assert_eq!(text(&predictions, "predicted"), ["oat", "wheat", "rye"]);
        let oat = predictions.maybe_numbers("probability.oat").unwrap();
        assert_eq!(oat, [Some(0.75), Some(0.0), Some(0.5)]);
        let rye = predictions.maybe_numbers("probability.rye").unwrap();
        assert_eq!(rye, [None, None, Some(0.5)]);
        assert_eq!(loaded(open(files).unwrap()), store);
    }

    #[test]
    fn a_number_without_a_class_is_refused() {
        let mut store = classification();
        store.samples.measured = matrix(&[[2.0], [3.0], [1.0]]);
        let error = store.files(&Parts::all()).unwrap_err();
        assert!(
            error
                .0
                .contains("3 is not the number of one of the 3 classes"),
            "{error}"
        );
    }

    #[test]
    fn samples_without_names_come_back() {
        let mut store = regression();
        store.samples.names = Arc::default();
        let files = store.files(&Parts::all()).unwrap();
        assert!(!file(&files, PREDICTIONS).has("name"));
        assert_eq!(loaded(open(files).unwrap()), store);
    }

    #[test]
    fn classes_without_any_measured_value_come_back() {
        let mut store = classification();
        let rows = store.samples.measured.len();
        store.samples.measured = Matrix::new(vec![f64::NAN; rows], rows).unwrap();
        let opened = loaded(open(store.files(&Parts::all()).unwrap()).unwrap());
        assert_eq!(opened.samples.mask.as_deref(), Some(&[false; 3][..]));
    }

    #[test]
    fn folds_that_a_column_cannot_say_have_their_file() {
        let cases = [
            // A bootstrap learns a row twice.
            fold("fold0", 0, &[2, 2, 3], &[0, 1]),
            // A row that no fold learns or predicts.
            fold("fold0", 0, &[2], &[0, 1]),
            // Another order.
            fold("fold0", 0, &[2, 3], &[1, 0]),
        ];
        for changed in cases {
            let mut store = regression();
            store.folds[0] = changed;
            let files = store.files(&Parts::all()).unwrap();
            assert!(names(&files).contains(&FOLDS));
            assert!(!file(&files, SAMPLES).has("fold.0"));
            assert_eq!(loaded(open(files).unwrap()), store);
        }
        let files = regression().files(&Parts::all()).unwrap();
        assert!(file(&files, SAMPLES).has("fold.0") && file(&files, SAMPLES).has("fold.1"));
    }

    #[test]
    fn a_holdout_is_a_column() {
        let mut store = regression();
        store.samples.role[3] = RowRole::Validation;
        store.folds = vec![Fold {
            held_out: true,
            ..fold("holdout", 0, &[0, 1, 2], &[3])
        }];
        store.fits.clear();
        store.evaluations.clear();
        store.scores.clear();
        store.searches.clear();
        let files = store.files(&Parts::all()).unwrap();
        assert!(!names(&files).contains(&FOLDS) && file(&files, SAMPLES).has("fold"));
        assert_eq!(loaded(open(files).unwrap()), store);
    }

    #[test]
    fn an_exported_model_holds_nothing_of_the_samples() {
        let store = regression();
        let all = store.files(&Parts::all()).unwrap();
        let files = store.files(&Parts::model()).unwrap();
        assert_eq!(names(&files), [RUN, MODELS, FITS, SCORES, EVALUATIONS]);
        let secrets: Vec<Vec<u8>> = [
            "SCAN-",
            "PLOT-",
            "FARM-",
            "MAUGUIO",
            "LUNEL",
            "site",
            "organic",
            "FINGERPRINT",
            "12.34567",
        ]
        .iter()
        .map(|text| text.as_bytes().to_vec())
        .chain([12.34567_f64, 11.98765, 7.125, 14.1].map(|value| value.to_le_bytes().to_vec()))
        .collect();
        let holds = |files: &Files, secret: &[u8]| {
            let mut files = files.iter();
            files.any(|(_, bytes)| bytes.windows(secret.len()).any(|window| window == secret))
        };
        for secret in &secrets {
            let text = String::from_utf8_lossy(secret);
            assert!(
                holds(&all, secret),
                "the test looks for {text}, which no file holds"
            );
            assert!(!holds(&files, secret), "a file holds {text}");
        }

        let opened = open(files).unwrap();
        assert_eq!(opened.models, store.models);
        assert_eq!(opened.scores[0], store.scores[0]);
        assert_eq!(opened.scores[3], store.scores[3]);
        assert_eq!(opened.folds[1].name, "fold1");
        for part in [
            Part::Samples,
            Part::Measured,
            Part::Predictions,
            Part::Folds,
            Part::Searches,
            Part::Identity,
            Part::Messages,
        ] {
            let error = opened.need(part).unwrap_err();
            assert!(error.0.contains(part.name()), "{error}");
        }
        let Kept::InFile(number) = opened.evaluations[0].predicted else {
            panic!("predictions that were left out")
        };
        let error = opened.source.as_ref().unwrap().read(number).unwrap_err();
        assert!(error.contains("`predictions`"), "{error}");
        // What was left out once cannot come back.
        let again = open(opened.files(&Parts::all()).unwrap()).unwrap();
        assert!(again.need(Part::Measured).is_err());
        assert_eq!(again.models, store.models);
    }

    #[test]
    fn the_user_chooses_columns_partitions_and_predictors() {
        let store = regression();
        let parts = Parts {
            samples: SampleColumns::Only(vec!["name".into(), "site".into()]),
            measured: false,
            predictions: vec![Partition::Test],
            predictors: Predictors::Refit,
            ..Parts::all()
        };
        let files = store.files(&parts).unwrap();
        let samples = file(&files, SAMPLES);
        assert!(samples.has("name") && samples.has("metadata.site") && samples.has("fold.0"));
        for name in ["sample", "group", "metadata.year", "measured.protein"] {
            assert!(!samples.has(name), "{name}");
        }
        // The values that a fit makes itself are measured values too.
        assert!(!file(&files, PREDICTIONS).has("measured.protein"));
        let opened = open(files).unwrap();
        // Who gave the names goes with them, and the values of the other records stay out.
        assert_eq!(opened.run.extra[GIVEN_NUMBERS], json!(["SCAN-1"]));
        assert!(!opened.run.extra.contains_key("cut_points"));
        assert!(opened.run.extra.contains_key(OPERATORS));
        assert_eq!(opened.evaluations[5].measured, None);
        let source = opened.source.as_ref().unwrap();
        let there = opened.evaluations.iter().map(|one| match one.predicted {
            Kept::InFile(number) => source.read(number).is_ok(),
            _ => false,
        });
        assert_eq!(
            there.collect::<Vec<_>>(),
            [false, false, false, true, false, true]
        );

        let parts = Parts {
            samples: SampleColumns::Only(vec!["sites".into()]),
            ..Parts::all()
        };
        let error = store.files(&parts).unwrap_err();
        assert!(
            error.0.contains("`sites`") && error.0.contains("`site`"),
            "{error}"
        );
    }

    #[test]
    fn predictions_are_read_when_they_are_asked_for() {
        let files: HashMap<_, _> = classification()
            .files(&Parts::all())
            .unwrap()
            .into_iter()
            .collect();
        let asked = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&asked);
        let opened = RunStore::open(Arc::new(move |name: &str| {
            seen.lock().unwrap().push(name.to_string());
            Ok(files[name].clone())
        }))
        .unwrap();
        let times = || {
            asked
                .lock()
                .unwrap()
                .iter()
                .filter(|name| *name == PREDICTIONS)
                .count()
        };
        assert_eq!(times(), 0);
        let source = opened.source.unwrap();
        source.read(1).unwrap();
        source.read(0).unwrap();
        assert_eq!(times(), 1);
    }

    #[test]
    fn a_damaged_file_is_refused_by_name() {
        let written = regression().files(&Parts::all()).unwrap();
        for at in 1..written.len() {
            let mut files = written.clone();
            let name = files[at].0.clone();
            let middle = files[at].1.len() / 2;
            files[at].1[middle] ^= 1;
            // The predictions are read when a question needs them.
            let error = match open(files) {
                Err(error) => error.to_string(),
                Ok(store) => store.block(0).unwrap_err().to_string(),
            };
            assert!(
                error.contains(&name) && error.contains("it is damaged, or it was changed"),
                "{name}: {error}"
            );
        }
    }

    #[test]
    fn a_folder_gives_the_same_store() {
        let store = regression();
        let folder = std::env::temp_dir().join(format!("n4a-results-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for (name, bytes) in store.files(&Parts::all()).unwrap() {
            std::fs::write(folder.join(name), bytes).unwrap();
        }
        let opened = loaded(RunStore::open_folder(&folder).unwrap());
        std::fs::remove_dir_all(&folder).unwrap();
        assert_eq!(opened, store);
    }

    #[test]
    fn an_empty_run_comes_back() {
        let store = RunStore::default();
        assert_eq!(open(store.files(&Parts::all()).unwrap()).unwrap(), store);
    }

    #[test]
    fn another_format_or_a_wrong_file_is_refused() {
        let with = |from: &str, to: &str| {
            let mut files = regression().files(&Parts::all()).unwrap();
            let text = String::from_utf8(files[0].1.clone()).unwrap();
            assert!(text.contains(from));
            files[0].1 = text.replacen(from, to, 1).into_bytes();
            open(files).unwrap_err().0
        };
        assert!(with("\"format\": 1", "\"format\": 2").contains("format 2"));
        assert!(with("\"format\": 1", "\"other\": 1").contains("no `format`"));
        assert!(with("\"chosen\": 2", "\"chosen\": 9").contains("no model 9"));
        let mut files = regression().files(&Parts::all()).unwrap();
        files.retain(|(name, _)| name != FITS);
        assert!(open(files).unwrap_err().0.starts_with(FITS));
        let mut files = regression().files(&Parts::all()).unwrap();
        files[1].1.truncate(100);
        assert!(open(files).unwrap_err().0.starts_with(MODELS));
    }
}
