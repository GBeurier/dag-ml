//! The results of one run, with the model as their unit. A store does not change after the run.
//!
//! Rows, models, folds and targets are named once and then called by their position. The
//! predictions share their numbers with the run that made them.
use std::collections::BTreeMap;
use std::sync::Arc;

use dag_ml_core::{Matrix, MetricObjective, NodeTimings, RegressionMetricKind, Undefined};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Positions in a list of the store, in the order that their owner gives.
pub type Places = Arc<[u32]>;

/// Everything that a run leaves, except its fitted models.
#[derive(Clone, Debug, Default)]
pub struct RunStore {
    pub run: RunHeader,
    pub samples: Samples,
    pub folds: Vec<Fold>,
    pub models: Vec<Model>,
    /// By model, then by fold, the refit last.
    pub fits: Vec<Fit>,
    /// By model, output, partition and predictor.
    pub evaluations: Vec<Evaluation>,
    /// The scores of the run, by key and metric. Those of a question are computed when it is asked.
    pub scores: Vec<Score>,
    pub selection: Option<Selection>,
    pub searches: Vec<Search>,
    pub failures: Vec<Failure>,
    /// Where the predictions are when they are not in memory.
    pub source: Option<Arc<dyn PredictionSource>>,
}

impl RunStore {
    /// Whether these are predictions of a program outside nirs4all, which has no fitted model.
    pub fn is_given(&self) -> bool {
        let given = |model: &Model| model.node.is_empty();
        self.fits.is_empty() && !self.models.is_empty() && self.models.iter().all(given)
    }
}

/// What reads the predictions that are [`Kept::InFile`].
pub trait PredictionSource: std::fmt::Debug + Send + Sync {
    fn read(&self, number: u32) -> Result<Predicted, String>;
}

/// Two stores are equal when they say the same thing, wherever their predictions are read.
impl PartialEq for RunStore {
    fn eq(&self, other: &Self) -> bool {
        // Without `..`, a new field cannot be forgotten here.
        let Self {
            run,
            samples,
            folds,
            models,
            fits,
            evaluations,
            scores,
            selection,
            searches,
            failures,
            source: _,
        } = self;
        *run == other.run
            && *samples == other.samples
            && *folds == other.folds
            && *models == other.models
            && *fits == other.fits
            && *evaluations == other.evaluations
            && *scores == other.scores
            && *selection == other.selection
            && *searches == other.searches
            && *failures == other.failures
    }
}

/// Who, when and how. People read it in `run.json`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RunHeader {
    pub id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    pub dataset: String,
    /// The fingerprint of the rows, of their names and of their measured values.
    pub dataset_id: String,
    /// What the recipe is, whatever the dataset and the parameters that a search finds.
    pub recipe_id: String,
    pub recipe: Value,
    pub task: Task,
    /// RFC 3339, in UTC.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed: Option<String>,
    pub n_features: usize,
    /// How the scans of a sample give one prediction. None when each scan counts by itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joins_scans: Option<ScanRule>,
    /// The seed of the run, who set it, and the seed of each step.
    pub random_state: Value,
    /// Package name to version.
    pub versions: BTreeMap<String, String>,
    pub warnings: Vec<String>,
    pub notices: Vec<String>,
    pub keep_predictions: KeepPredictions,
    #[serde(default, skip_serializing_if = "NodeTimings::is_empty")]
    pub timings: NodeTimings,
    /// Records that only some recipes have, by name: `transfer_choice`, `cut_points`, `choices`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    #[default]
    Regression,
    Classification,
}

/// What makes one prediction of the scans of a sample, named by [`Samples::sample`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScanRule {
    /// The column that names the sample of each scan.
    pub by: String,
    pub method: ScanMethod,
    /// Confidence level of the modified z-score that leaves a scan out. It never applies to classes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outlier_level: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScanMethod {
    #[default]
    Mean,
    Median,
    /// The most frequent class.
    Vote,
}

/// The predictions that a run keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeepPredictions {
    /// `cv`, `validation` and `test` of every model; `train` of the refitted ones.
    #[default]
    Default,
    /// Also the training rows of each fold.
    All,
    /// Those of the refitted models alone.
    Scores,
}

/// The rows of the dataset, one for each scan, in its order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Samples {
    /// The name of each row.
    pub names: Arc<[String]>,
    /// The physical sample of each row, when the run declares several scans for a sample.
    pub sample: Option<Labels>,
    pub group: Option<Labels>,
    /// The row that an added row was made from.
    pub origin: Option<Labels>,
    pub metadata: Vec<(String, Column)>,
    /// What the dataset or the recipe says of each row.
    pub role: Vec<RowRole>,
    pub targets: Vec<Target>,
    /// The measured values: a column for each target. A class is its number in
    /// [`Target::classes`]. A hidden value is zero.
    pub measured: Matrix,
    /// The cells of `measured` that have a value, row after row. All of them when absent.
    pub mask: Option<Arc<[bool]>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowRole {
    #[default]
    Train,
    /// A held-out row that chooses the model.
    Validation,
    Test,
    /// A row that no model of the run reads.
    Unused,
}

/// Texts with few values: each one is written once.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Labels {
    pub values: Arc<[String]>,
    /// The value of each row. `NONE` is a row without a value.
    pub codes: Places,
}

impl Labels {
    pub const NONE: u32 = u32::MAX;
}

/// A column of a table or of the metadata.
#[derive(Clone, Debug, PartialEq)]
pub enum Column {
    /// Not a number is an empty cell.
    Number(Arc<[f64]>),
    /// Whole numbers, such as a count or a rank.
    Integer(Arc<[Option<i64>]>),
    Bool(Arc<[Option<bool>]>),
    Text(Labels),
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Target {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// The names of the classes, by number. None for a measured quantity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classes: Option<Vec<String>>,
    /// The target value of each class, when the user gave numbers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_values: Option<Vec<f64>>,
}

/// One part of a cross-validation, or the held-out rows of a run without folds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fold {
    pub name: String,
    /// Which cross-validation, when the recipe repeats it.
    pub cv_repetition: u32,
    pub learned: Places,
    pub predicted: Places,
    /// The rows of `predicted` take no part in the learning of any fold.
    pub held_out: bool,
}

/// One complete candidate: its steps, its operator and its parameters, or the search of them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Model {
    /// The same in every reading of the run, and different from those of another run.
    pub id: String,
    /// What the same candidate has in common over datasets and runs.
    pub recipe_id: String,
    pub name: String,
    /// The class of the model, as its owner names it. None for a mean of models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator: Option<String>,
    /// The branch of each nested `branch`, from the outer one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branch: Vec<String>,
    /// The source or the group of rows that the model reads, when it is the model of one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    pub steps: Vec<Step>,
    /// The steps before the model, in one line.
    pub preprocessings: String,
    pub params: BTreeMap<String, Value>,
    /// What its operator declares for the parameters that the recipe does not write.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub default_params: BTreeMap<String, Value>,
    /// The parameters that the recipe gives to the refit alone.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub refit_params: BTreeMap<String, Value>,
    /// The parameters that a generator chose for this candidate, by path.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub choices: BTreeMap<String, Value>,
    pub role: ModelRole,
    /// The models that this one reads: those of a stack, of a mean or of each group.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<u32>,
    pub outputs: Vec<Output>,
    /// Where the model is in the executed graph.
    pub variant: String,
    pub node: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelRole {
    /// A model that the run compares with the others.
    #[default]
    Candidate,
    /// A model that another one reads.
    Input,
    /// A part that predicts something else than the target, such as a correction.
    Part,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub name: String,
    pub operator: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub seed: Value,
}

/// A quantity that a model predicts. Most models have one, without a name.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Output {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Positions in [`Samples::targets`].
    pub targets: Vec<u32>,
}

/// One training of a model: on the rows of a fold, or the refit on all the training rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fit {
    pub model: u32,
    /// None for the refit.
    pub fold: Option<u32>,
    /// The parameters used, when a search chose them for this fit.
    pub params: BTreeMap<String, Value>,
    /// The rows of the dataset that the model read to learn.
    pub n_learned: u32,
    /// The rows that the steps `exclude` took out of this fit.
    pub n_excluded: u32,
    /// The columns that the model read.
    pub n_features: Option<u32>,
    pub seconds: Option<f64>,
    /// The part of this fold in a weighted mean of predictions, for each partition.
    pub weight_test: Option<f64>,
    pub weight_train: Option<f64>,
    pub state: FitState,
    /// Folds that learn their own classes do not predict the same thing.
    pub classes_id: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum FitState {
    #[default]
    Completed,
    /// With its error.
    Failed(String),
    /// With the reason.
    Skipped(String),
}

/// The rows that are predicted.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    /// Training rows, each one predicted by folds that did not learn it.
    #[default]
    Cv,
    /// Rows kept for the choice of the model, outside the folds.
    Validation,
    Test,
    Train,
    /// Samples that are predicted after the run.
    New,
}

/// Who predicts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Predictor {
    #[default]
    Refit,
    /// A position in [`RunStore::folds`].
    Fold(u32),
    /// The mean of the predictions of the folds.
    Average,
    WeightedAverage,
    /// A program outside the run.
    External,
}

/// The predictions of a fit for the rows of a partition, one for each scan.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Evaluation {
    pub model: u32,
    /// A position in [`Model::outputs`].
    pub output: u32,
    pub predictor: Predictor,
    pub partition: Partition,
    /// Positions in [`Samples::names`].
    pub rows: Places,
    /// The measured values of `rows` when the fit made the classes itself, such as the intervals of a
    /// discretizer that learns them in each fold: a column for each target of the output, not a
    /// number for a hidden value. Otherwise they are in [`Samples::measured`].
    pub measured: Option<Matrix>,
    pub predicted: Kept,
    /// The rows that the model could not predict, with the reason.
    pub unpredicted: Vec<(u32, String)>,
}

/// Where the predictions of an evaluation are.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Kept {
    Here(Arc<Predicted>),
    /// In the file that [`RunStore::open`] reads, under this number.
    InFile(u32),
    /// The option `keep_predictions` of the run left them out.
    #[default]
    Dropped,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Predicted {
    /// A row for each of the rows, a column for each target of the output.
    pub values: Matrix,
    pub probabilities: Option<Probabilities>,
    pub intervals: Vec<Interval>,
}

/// The limits of the measured value, for one coverage.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Interval {
    pub coverage: f64,
    pub lower: Matrix,
    pub upper: Matrix,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Probabilities {
    /// The class number of each column.
    pub classes: Places,
    pub values: Matrix,
}

/// How a score of a partition is made. In the text of a score, the partition and this word come
/// first: `cv.rmse`, `cv_mean.rmse`, `test_average.rmse`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    /// The score of all the predicted rows together: `cv`, `validation`, `test`, `train`.
    #[default]
    Pooled,
    /// Of the scores of the folds.
    Mean,
    Weighted,
    Min,
    Max,
    /// The score of the mean prediction.
    Average,
    WeightedAverage,
}

/// What one prediction is made for.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Unit {
    #[default]
    Scan,
    /// The physical sample: its scans give one prediction.
    Sample,
}

/// Where a score is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScoreKey {
    pub model: u32,
    pub output: u32,
    pub partition: Partition,
    pub basis: Basis,
    /// The score of one fold. None for a score of the model.
    pub fold: Option<u32>,
    pub unit: Unit,
    /// A position in the targets of the output. None for all of them together.
    pub target: Option<u32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Score {
    pub key: ScoreKey,
    pub metric: Metric,
    pub value: Result<f64, Undefined>,
    /// The predictions that have a measured value.
    pub count: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Metric {
    Native(RegressionMetricKind),
    /// A metric of the user, by its name.
    Custom(String),
}

/// What the run chose, and why. A later question does not change it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Selection {
    /// The score that ranks: `cv.rmse`.
    pub score: String,
    pub objective: Option<MetricObjective>,
    pub unit: Unit,
    /// The divisor of each of [`Samples::targets`], when the errors of several targets make one
    /// score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scales: Option<Vec<f64>>,
    /// The candidates, best first.
    pub ranked: Vec<Ranked>,
    pub excluded: Vec<Excluded>,
    /// The rows that the ranked candidates have in common, when one of them misses some.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub common_rows: Option<u32>,
    /// The model of `best`.
    pub chosen: Option<u32>,
    /// The model that predicts. Another one than `chosen` when the refit of that one failed.
    pub effective: Option<u32>,
    /// The models that the run refits, with the score that chose each one.
    pub refits: Vec<Refit>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Ranked {
    pub model: u32,
    /// On the rows in common.
    pub value: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Excluded {
    pub model: u32,
    pub reason: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Refit {
    pub model: u32,
    /// The score that chose it: `cv.rmse`, `cv_mean.rmse`, or `each model`.
    pub selected_by: String,
}

/// A search of parameters: of the whole run, or inside a fold or the refit.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Search {
    /// None for a search over the whole run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<u32>,
    /// None for the refit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold: Option<u32>,
    pub metric: String,
    /// Engine, sampler, pruner and seed.
    pub optimizer: BTreeMap<String, Value>,
    pub params: BTreeMap<String, Value>,
    pub score: Option<f64>,
    pub trials: Vec<Trial>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    /// The model of the trial, when a search over the whole run keeps its predictions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<u32>,
    /// The operators of the steps that the trial chose, its model the last. Empty when the search only
    /// changes the parameters of one model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub operators: Vec<String>,
    /// `completed`, `failed` or `pruned`.
    pub state: String,
    pub params: BTreeMap<String, Value>,
    pub score: Option<f64>,
    pub seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Failure {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<u32>,
    /// `fold`, `refit` or `recipe`.
    pub stage: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fold: Option<String>,
    pub message: String,
}
