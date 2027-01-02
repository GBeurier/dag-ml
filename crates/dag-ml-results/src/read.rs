//! Reading the predictions of a store: of a fit, of the folds together or of their mean, for
//! each scan or for each sample.
//!
//! The measured value of a sample comes from all its scans, before any prediction. When they
//! differ it is their mean, or their most frequent class. Each fit then reduces its own
//! predictions of the scans, and the fits are averaged last.
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use dag_ml_core::{aggregate_prediction_groups, HostMetric, Matrix};

use crate::store::{
    Column, Evaluation, Fit, FitState, Interval, Kept, Labels, Partition, Places, Predicted,
    Predictor, Probabilities, RowRole, RunStore, Samples, ScanMethod, Task, Unit,
};

/// Which predictions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Wanted {
    pub model: u32,
    /// A position in the outputs of the model.
    pub output: u32,
    pub partition: Partition,
    /// None: the folds for `cv` and `validation`, the refit for the others.
    pub predictor: Option<Predictor>,
    pub scans: Scans,
}

/// What one line stands for.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Scans {
    #[default]
    Apart,
    Joined(Joining),
}

/// How the scans of a sample make one prediction.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Joining {
    pub by: JoinBy,
    /// The mean of classes is the class with the largest mean probability, or the vote of a model
    /// without probabilities.
    pub method: ScanMethod,
    /// Leave out the scans that are far from the others of their sample at this level. Classes
    /// have no distance, so they ignore it.
    pub outlier_level: Option<f64>,
    /// The column of the metadata that says how much each scan counts in a mean.
    pub weights: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum JoinBy {
    /// What the run declares.
    #[default]
    Sample,
    /// The rows with the same values in these columns of the metadata.
    Metadata(Vec<String>),
}

/// Predictions ready for a score, a table or a chart, in the order of the dataset. One line for
/// each scan or for each sample, and for each fold that predicts it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Rows {
    pub names: Vec<String>,
    /// The position of the scan in the dataset, or of the first scan of the sample.
    pub places: Vec<u32>,
    /// The predicted scans of each sample: the most that one fit has, in a mean of fits.
    pub n_scans: Option<Vec<u32>>,
    /// Those that are left out for at least one target.
    pub n_excluded: Option<Vec<u32>>,
    /// A column for each target of the output. A hidden value is zero.
    pub measured: Matrix,
    /// The cells of `measured` that have a value. All of them when absent.
    pub mask: Option<Vec<bool>>,
    /// Not a number for a target that another program did not predict.
    pub predicted: Matrix,
    pub probabilities: Option<Probabilities>,
    /// The fold that predicts each line, when folds do. [`Labels::NONE`] in a cross-validation
    /// that puts the scans of a sample in several folds: these folds then give one prediction.
    pub fold: Option<Vec<u32>>,
    /// Those of one fit: a mean of predictions has none.
    pub intervals: Vec<Interval>,
    /// Names without a prediction, with the reason.
    pub unpredicted: Vec<(String, String)>,
}

/// Why predictions are not there. Its text names the option or the call to use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Missing {
    NotKept,
    /// With what happened to the refit.
    NoRefit(String),
    NoRows(Partition),
    NoOutput,
    NoModel,
    /// Why the scans cannot make samples.
    NotJoined(String),
    /// Folds that learn their own classes have no common prediction.
    OwnClasses,
    /// The folds have no weight on this partition.
    NoWeights(Partition),
    /// The error of the file.
    Unreadable(String),
}

impl fmt::Display for Missing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotKept => f.write_str(
                "the run did not keep these predictions: `keep_predictions=\"default\"` keeps \
                 those of every model except the training rows of the folds, and \
                 `keep_predictions=\"all\"` keeps these too",
            ),
            Self::NoRefit(why) => write!(
                f,
                "{why}: ask for a fold, or for the `average` of the folds, as the predictor"
            ),
            Self::NoRows(partition) => write!(f, "this model has no prediction on `{partition}`"),
            Self::NoOutput => f.write_str("the model has no such output: see its `outputs`"),
            Self::NoModel => f.write_str("the run has no such model: see the table of its models"),
            Self::NotJoined(why) => f.write_str(why),
            Self::OwnClasses => f.write_str(
                "each fold learned its own classes, so the folds do not predict the same thing: \
                 ask for one fold, or for the mean of the scores of the folds (`cv_mean`)",
            ),
            Self::NoWeights(partition) => write!(
                f,
                "the folds have no weights on `{partition}`: ask for their `average`"
            ),
            Self::Unreadable(error) => write!(f, "the predictions cannot be read: {error}"),
        }
    }
}

impl std::error::Error for Missing {}

/// The predictions of one output of a model on a partition.
#[derive(Clone, Copy)]
pub(crate) struct Of {
    pub model: u32,
    pub output: u32,
    pub partition: Partition,
}

impl From<&Wanted> for Of {
    fn from(wanted: &Wanted) -> Self {
        Self {
            model: wanted.model,
            output: wanted.output,
            partition: wanted.partition,
        }
    }
}

/// Who predicts a partition when the question does not say it.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Who {
    Folds,
    One(Predictor),
}

/// What an output predicts.
pub(crate) struct Shape<'a> {
    /// Positions in the targets of the dataset.
    pub targets: &'a [u32],
    /// The number of declared classes, for a classification.
    pub classes: Option<usize>,
    /// The classes of each target that the training rows have. Empty without declared classes.
    pub learned: Vec<Vec<f64>>,
}

impl RunStore {
    /// The unit that the run declares: samples when it joins scans, else scans.
    pub fn unit(&self) -> Unit {
        match self.run.joins_scans {
            Some(_) => Unit::Sample,
            None => Unit::Scan,
        }
    }

    /// What `unit` means in this run, with the method that the run declares.
    pub fn scans(&self, unit: Unit) -> Scans {
        let rule = self.run.joins_scans.as_ref();
        match unit {
            Unit::Scan => Scans::Apart,
            Unit::Sample => Scans::Joined(Joining {
                by: JoinBy::Sample,
                method: rule.map(|rule| rule.method).unwrap_or_default(),
                outlier_level: rule.and_then(|rule| rule.outlier_level),
                weights: None,
            }),
        }
    }

    pub fn rows(&self, wanted: &Wanted) -> Result<Rows, Missing> {
        self.reader(&wanted.scans)?.rows(wanted)
    }

    /// Prepare the lines of `scans` once, for questions on many models.
    pub fn reader(&self, scans: &Scans) -> Result<Reader<'_>, Missing> {
        let joined = match scans {
            Scans::Apart => None,
            Scans::Joined(joining) => Some(Joined::new(self, joining)?),
        };
        Ok(Reader {
            store: self,
            resampled: joined.is_some() && self.is_resampled(),
            joined,
            keep: Vec::new(),
            own: Vec::new(),
        })
    }

    /// The first fold without which the cross-validation of a model is not complete, and what
    /// happened to it. A trained fold without predictions had no row for the model.
    pub fn missing_fold(&self, model: u32, output: u32) -> Option<(u32, String)> {
        let partition = Partition::Cv;
        let of = Of {
            model,
            output,
            partition,
        };
        self.missing_folds(of).next()
    }

    pub(crate) fn missing_folds(&self, of: Of) -> impl Iterator<Item = (u32, String)> + '_ {
        let found = &self.evaluations[self.evaluations_of(of)];
        let folds = self.folds.iter().enumerate();
        folds.filter_map(move |(at, fold)| {
            let required = match of.partition {
                Partition::Cv => !fold.held_out,
                Partition::Validation => fold.held_out,
                _ => false,
            };
            let at = at as u32;
            let predicted = |one: &Evaluation| one.predictor == Predictor::Fold(at);
            if !required || found.iter().any(predicted) {
                return None;
            }
            let name = &fold.name;
            let why = match self.fit(of.model, Some(at)).map(|fit| &fit.state) {
                Some(FitState::Completed) => return None,
                Some(FitState::Failed(error)) => format!("the fold `{name}` failed: {error}"),
                Some(FitState::Skipped(why)) => format!("the fold `{name}` was skipped: {why}"),
                None => format!("the model was not trained on the fold `{name}`"),
            };
            Some((at, why))
        })
    }

    /// The rows of each partition that a model predicts, or had to predict.
    fn rows_of_partitions(&self) -> BTreeMap<Partition, Vec<bool>> {
        let count = self.samples.names.len();
        let mut found = BTreeMap::<Partition, Vec<bool>>::new();
        let mut add = |partition, rows: &mut dyn Iterator<Item = u32>| {
            let of_partition = found.entry(partition).or_insert_with(|| vec![false; count]);
            rows.for_each(|row| of_partition[row as usize] = true);
        };
        // The models of a run share their lists of rows.
        let mut read = BTreeSet::new();
        for one in &self.evaluations {
            if read.insert((one.partition, one.rows.as_ptr(), one.rows.len())) {
                add(one.partition, &mut one.rows.iter().copied());
            }
            add(
                one.partition,
                &mut one.unpredicted.iter().map(|(row, _)| *row),
            );
        }
        for fold in &self.folds {
            let partition = match fold.held_out {
                true => Partition::Validation,
                false => Partition::Cv,
            };
            add(partition, &mut fold.predicted.iter().copied());
        }
        found
    }

    /// Whether the folds of one cross-validation predict a row more than once, as shuffled and
    /// bootstrap splits do. Each prediction then counts.
    fn is_resampled(&self) -> bool {
        let mut last = vec![u32::MAX; self.samples.names.len()];
        let mut folds = self.folds.iter().filter(|fold| !fold.held_out);
        folds.any(|fold| {
            let repetition = fold.cv_repetition;
            let mut rows = fold.predicted.iter();
            rows.any(|row| {
                let before = std::mem::replace(&mut last[*row as usize], repetition);
                before == repetition
            })
        })
    }

    pub(crate) fn evaluations_of(&self, of: Of) -> Range<usize> {
        let wanted = (of.model, of.output, of.partition);
        let place = |one: &Evaluation| (one.model, one.output, one.partition);
        let start = self.evaluations.partition_point(|one| place(one) < wanted);
        let count = self.evaluations[start..].partition_point(|one| place(one) == wanted);
        start..start + count
    }

    pub(crate) fn fit(&self, model: u32, fold: Option<u32>) -> Option<&Fit> {
        let start = self.fits.partition_point(|fit| fit.model < model);
        let fits = self.fits[start..].iter();
        fits.take_while(|fit| fit.model == model)
            .find(|fit| fit.fold == fold)
    }

    pub(crate) fn who(&self, of: Of) -> Who {
        let found = &self.evaluations[self.evaluations_of(of)];
        let has = |predictor| found.iter().any(|one| one.predictor == predictor);
        let by_folds = matches!(of.partition, Partition::Cv | Partition::Validation);
        let fold = |one: &Evaluation| matches!(one.predictor, Predictor::Fold(_));
        if by_folds && found.iter().any(fold) {
            Who::Folds
        } else if has(Predictor::External) && !has(Predictor::Refit) {
            Who::One(Predictor::External)
        } else if by_folds && !has(Predictor::Refit) {
            Who::Folds
        } else {
            Who::One(Predictor::Refit)
        }
    }

    pub(crate) fn shape(&self, model: u32, output: u32) -> Result<Shape<'_>, Missing> {
        let model = self.models.get(model as usize).ok_or(Missing::NoModel)?;
        let output = model.outputs.get(output as usize);
        let targets = &output.ok_or(Missing::NoOutput)?.targets;
        let known = |target: &u32| self.samples.targets[*target as usize].classes.as_ref();
        let declared = targets.iter().filter_map(known).map(Vec::len).max();
        // Classes that each fold learns have no names in the dataset.
        let learned = self.run.task == Task::Classification
            && self.samples.targets.iter().all(|one| one.classes.is_none());
        Ok(Shape {
            targets,
            classes: declared.or(learned.then_some(0)),
            learned: match declared {
                Some(_) => targets
                    .iter()
                    .map(|one| self.learned_classes(*one))
                    .collect(),
                None => Vec::new(),
            },
        })
    }

    /// The classes of a target that the training rows have, by number: the first of two is the
    /// negative one. A class that only the test has changes no score of other rows. All of them
    /// when the store has no training row.
    fn learned_classes(&self, target: u32) -> Vec<f64> {
        let samples = &self.samples;
        let classes = samples.targets[target as usize]
            .classes
            .as_ref()
            .map_or(0, Vec::len);
        let truth = Truth::of(self);
        let (mut seen, mut count) = (vec![false; classes], 0);
        for (row, role) in samples.role.iter().enumerate() {
            if count == classes {
                break;
            }
            if !matches!(role, RowRole::Train | RowRole::Validation) {
                continue;
            }
            let class = truth.cell(row as u32, target);
            if let Some(seen) = class.and_then(|class| seen.get_mut(class as usize)) {
                count += usize::from(!std::mem::replace(seen, true));
            }
        }
        let numbers = (0..classes).filter(|class| count == 0 || seen[*class]);
        numbers.map(|class| class as f64).collect()
    }

    /// The predictions of an evaluation, from the file when they are there.
    pub fn block(&self, evaluation: usize) -> Result<Arc<Predicted>, Missing> {
        match &self.evaluations[evaluation].predicted {
            Kept::Here(predicted) => Ok(predicted.clone()),
            Kept::InFile(number) => {
                let source = self.source.as_ref();
                let source = source.ok_or_else(|| Missing::Unreadable("no file is open".into()))?;
                let read = source.read(*number);
                read.map(Arc::new).map_err(Missing::Unreadable)
            }
            Kept::Dropped => Err(Missing::NotKept),
        }
    }
}

impl JoinBy {
    /// The name of the sample of each scan.
    pub fn names<'a>(&self, samples: &'a Samples) -> Result<Cow<'a, Labels>, Missing> {
        Ok(match self {
            JoinBy::Sample => Cow::Borrowed(samples.sample.as_ref().ok_or_else(|| {
                Missing::NotJoined(
                    "the run does not say which scans are of one sample: name the column of the \
                     metadata that does, `average_scans(by=...)`"
                        .into(),
                )
            })?),
            JoinBy::Metadata(names) => match &names[..] {
                [name] => labels(metadata(samples, name)?),
                _ => {
                    let columns = names
                        .iter()
                        .map(|name| Ok(labels(metadata(samples, name)?)));
                    Cow::Owned(together(&columns.collect::<Result<Vec<_>, Missing>>()?))
                }
            },
        })
    }
}

/// The samples that the scans of a dataset make. A sample is a line, in the order of its first
/// scan.
struct Joined {
    method: ScanMethod,
    outlier_level: Option<f64>,
    /// How much each row of the dataset counts.
    weights: Option<Vec<f64>>,
    /// The line of each row of the dataset.
    of_row: Vec<u32>,
    first: Vec<u32>,
    names: Vec<String>,
    /// The measured values of the samples on each partition, from their scans there.
    measured: BTreeMap<Partition, Measured>,
    /// The samples whose scans on one partition do not have the same measured value.
    disagreeing: usize,
}

/// The measured values of some samples.
struct Measured {
    values: Matrix,
    mask: Vec<bool>,
}

impl Joined {
    fn new(store: &RunStore, joining: &Joining) -> Result<Self, Missing> {
        let samples = &store.samples;
        let labels = match joining.by.names(samples) {
            Err(_) if store.left_out(crate::files::Part::Samples) => {
                return Err(Missing::NotJoined(
                    "the file does not hold this score, and its samples were left out: export it \
                     again with the part `samples`"
                        .into(),
                ))
            }
            labels => labels?,
        };
        let weights = joining.weights.as_ref().map(|name| {
            let cells = match metadata(samples, name)? {
                Column::Number(cells) => cells.to_vec(),
                Column::Integer(cells) => {
                    let cells = cells.iter();
                    cells
                        .map(|cell| cell.map_or(f64::NAN, |cell| cell as f64))
                        .collect()
                }
                _ => {
                    return Err(Missing::NotJoined(format!(
                        "the weights `{name}` are no numbers"
                    )))
                }
            };
            match cells.iter().all(|cell| cell.is_finite() && *cell >= 0.0) {
                true => Ok(cells),
                false => Err(Missing::NotJoined(format!(
                    "the weights `{name}` need a number for each scan, zero or more"
                ))),
            }
        });
        let weights = weights.transpose()?;
        let mut line_of = vec![Labels::NONE; labels.values.len()];
        let mut of_row = Vec::with_capacity(labels.codes.len());
        let (mut first, mut names) = (Vec::new(), Vec::new());
        for (row, code) in labels.codes.iter().enumerate() {
            let line = match line_of.get_mut(*code as usize) {
                Some(line) if *line != Labels::NONE => *line,
                known => {
                    let line = first.len() as u32;
                    first.push(row as u32);
                    // A scan without a sample is a sample by itself.
                    let name = labels.values.get(*code as usize);
                    names.push(name.unwrap_or(&samples.names[row]).clone());
                    if let Some(known) = known {
                        *known = line;
                    }
                    line
                }
            };
            of_row.push(line);
        }
        let mut joined = Self {
            method: joining.method,
            outlier_level: joining.outlier_level,
            weights,
            of_row,
            first,
            names,
            measured: BTreeMap::new(),
            disagreeing: 0,
        };
        let mut differ = vec![false; joined.first.len()];
        for (partition, rows) in store.rows_of_partitions() {
            let measured = joined.measure(store, &rows, &mut differ);
            joined.measured.insert(partition, measured);
        }
        joined.disagreeing = differ.into_iter().filter(|differs| *differs).count();
        Ok(joined)
    }

    /// The measured value of each sample, from all its scans among these rows. The rows that an
    /// augmentation added are not measures.
    fn measure(&self, store: &RunStore, rows: &[bool], differ: &mut [bool]) -> Measured {
        let samples = &store.samples;
        let (lines, width) = (self.first.len(), samples.targets.len());
        let truth = Truth::of(store);
        let added = samples.origin.as_ref().map(|origin| &origin.codes);
        let scans = self.of_row.iter().enumerate();
        let scans = scans
            .filter(|(row, _)| rows[*row] && added.is_none_or(|added| added[*row] == Labels::NONE));
        let mut values = vec![0.0; lines * width];
        let mut mask = vec![false; lines * width];
        for (target, described) in samples.targets.iter().enumerate() {
            let cells = scans.clone().filter_map(|(row, line)| {
                let value = truth.cell(row as u32, target as u32)?;
                Some((*line as usize, value))
            });
            let (mut sums, mut counts) = (vec![0.0; lines], vec![0u32; lines]);
            let mut differs = vec![false; lines];
            for (line, value) in cells.clone() {
                let at = line * width + target;
                if !mask[at] {
                    mask[at] = true;
                    values[at] = value;
                }
                differs[line] |= values[at] != value;
                sums[line] += value;
                counts[line] += 1;
            }
            if !differs.contains(&true) {
                continue;
            }
            // Equal values stay as they are: the rounding of a mean could change them.
            let votes = described.classes.is_some().then(|| {
                let ballots = cells.map(|(line, class)| (line, 0, class, 1.0));
                vote(lines, 1, ballots)
            });
            for line in (0..lines).filter(|line| differs[*line]) {
                differ[line] = true;
                values[line * width + target] = match &votes {
                    Some(votes) => votes[line],
                    None => sums[line] / f64::from(counts[line]),
                };
            }
        }
        Measured {
            values: matrix(values, lines),
            mask,
        }
    }
}

fn metadata<'a>(samples: &'a Samples, name: &str) -> Result<&'a Column, Missing> {
    let found = samples.metadata.iter().find(|(column, _)| column == name);
    found.map(|(_, column)| column).ok_or_else(|| {
        let known = samples.metadata.iter().map(|(name, _)| name.as_str());
        let known = known.collect::<Vec<_>>().join("`, `");
        Missing::NotJoined(format!(
            "the metadata has no column `{name}`; its columns are `{known}`"
        ))
    })
}

/// Samples that several columns name together. A scan without one of them has no name.
fn together(columns: &[Cow<'_, Labels>]) -> Labels {
    let rows = columns.first().map_or(0, |one| one.codes.len());
    let (mut values, mut known) = (Vec::new(), BTreeMap::new());
    let codes = (0..rows).map(|row| {
        let codes = columns.iter().map(|one| one.codes[row]).collect::<Vec<_>>();
        if codes.contains(&Labels::NONE) {
            return Labels::NONE;
        }
        *known.entry(codes).or_insert_with_key(|codes| {
            let words = columns.iter().zip(codes);
            let words = words.map(|(one, code)| one.values[*code as usize].as_str());
            values.push(words.collect::<Vec<_>>().join(" / "));
            values.len() as u32 - 1
        })
    });
    let codes = codes.collect::<Places>();
    Labels {
        values: values.into(),
        codes,
    }
}

/// The values of a column as the names of samples.
fn labels(column: &Column) -> Cow<'_, Labels> {
    fn named(cells: impl Iterator<Item = Option<String>>) -> Labels {
        let (mut values, mut known) = (Vec::new(), BTreeMap::new());
        let codes = cells.map(|cell| {
            let Some(cell) = cell else {
                return Labels::NONE;
            };
            *known.entry(cell).or_insert_with_key(|cell| {
                values.push(cell.clone());
                values.len() as u32 - 1
            })
        });
        let codes = codes.collect::<Places>();
        Labels {
            values: values.into(),
            codes,
        }
    }
    match column {
        Column::Text(labels) => Cow::Borrowed(labels),
        Column::Number(cells) => {
            let cells = cells.iter();
            Cow::Owned(named(
                cells.map(|cell| (!cell.is_nan()).then(|| cell.to_string())),
            ))
        }
        Column::Integer(cells) => Cow::Owned(named(
            cells.iter().map(|cell| Some(cell.as_ref()?.to_string())),
        )),
        Column::Bool(cells) => Cow::Owned(named(
            cells.iter().map(|cell| Some(cell.as_ref()?.to_string())),
        )),
    }
}

/// The measured values of the lines of a reader.
struct Truth<'a> {
    measured: &'a Matrix,
    mask: Option<&'a [bool]>,
}

impl<'a> Truth<'a> {
    fn of(store: &'a RunStore) -> Self {
        Self {
            measured: &store.samples.measured,
            mask: store.samples.mask.as_deref(),
        }
    }

    /// None for a hidden value, and for new samples that nobody measured.
    fn cell(&self, line: u32, target: u32) -> Option<f64> {
        let at = line as usize * self.measured.width() + target as usize;
        if self.mask.is_some_and(|mask| !mask[at]) {
            return None;
        }
        self.measured.values().get(at).copied()
    }
}

/// The predictions of one fit, or a mean of them, by line of a reader.
#[derive(Clone)]
pub(crate) struct Part {
    partition: Partition,
    pub fold: Option<u32>,
    pub lines: Places,
    /// When the fit made the classes itself. Not a number is a hidden value.
    measured: Option<Matrix>,
    predicted: Arc<Predicted>,
    /// For each sample, the scans that are predicted and those that are left out.
    scans: Option<(Vec<u32>, Vec<u32>)>,
}

impl Part {
    /// Some of its rows, before its scans are joined.
    fn at(&self, rows: &[usize]) -> Self {
        let taken = |matrix: &Matrix| matrix.at(rows.iter().copied());
        let Predicted {
            values,
            probabilities,
            intervals,
        } = &*self.predicted;
        let intervals = intervals.iter().map(|one| Interval {
            coverage: one.coverage,
            lower: taken(&one.lower),
            upper: taken(&one.upper),
        });
        Self {
            partition: self.partition,
            fold: self.fold,
            lines: rows.iter().map(|row| self.lines[*row]).collect(),
            measured: self.measured.as_ref().map(taken),
            predicted: Arc::new(Predicted {
                values: taken(values),
                probabilities: probabilities.as_ref().map(|one| Probabilities {
                    classes: one.classes.clone(),
                    values: taken(&one.values),
                }),
                intervals: intervals.collect(),
            }),
            scans: None,
        }
    }
}

/// Reads the predictions of a store for one meaning of a line: a scan, or a sample. Questions on
/// many models share it. It ignores the `scans` of a [`Wanted`], which made it.
pub struct Reader<'a> {
    pub(crate) store: &'a RunStore,
    joined: Option<Joined>,
    resampled: bool,
    /// The lines that count, for every target or for one target of an output. All of them when
    /// it is empty.
    pub(crate) keep: Vec<(Option<u32>, Vec<bool>)>,
    /// The metrics of the user that can be computed here.
    pub(crate) own: Vec<Arc<dyn HostMetric>>,
}

impl Reader<'_> {
    /// Compute the scores of this name with a metric of the user.
    pub fn measure_with(&mut self, metric: Arc<dyn HostMetric>) {
        self.own = vec![metric];
    }

    /// Keep the lines with these names alone: scans, or samples when the scans are joined.
    pub fn keep(&mut self, names: &BTreeSet<&str>) {
        self.keep_for(None, names);
    }

    /// [`keep`](Self::keep) for one target of the output, when the targets count other lines.
    pub fn keep_for(&mut self, target: Option<u32>, names: &BTreeSet<&str>) {
        let lines = 0..self.len() as u32;
        let kept = lines.map(|line| names.contains(self.name(line))).collect();
        self.keep.push((target, kept));
    }

    /// Whether a line counts for this target of an output.
    fn keeps(&self, line: u32, target: u32) -> bool {
        let mut own = self.keep.iter();
        own.all(|(of, kept)| of.is_some_and(|of| of != target) || kept[line as usize])
    }

    /// The samples whose scans have several measured values, which their mean or their most
    /// frequent class replaces.
    pub fn disagreeing(&self) -> usize {
        self.joined.as_ref().map_or(0, |joined| joined.disagreeing)
    }

    pub(crate) fn len(&self) -> usize {
        match &self.joined {
            Some(joined) => joined.first.len(),
            None => self.store.samples.names.len(),
        }
    }

    pub(crate) fn name(&self, line: u32) -> &str {
        match &self.joined {
            Some(joined) => &joined.names[line as usize],
            None => &self.store.samples.names[line as usize],
        }
    }

    fn line(&self, row: u32) -> u32 {
        match &self.joined {
            Some(joined) => joined.of_row[row as usize],
            None => row,
        }
    }

    /// The measured values of the lines on this partition.
    fn truth(&self, partition: Partition) -> Truth<'_> {
        let joined = self.joined.as_ref();
        let samples = joined.and_then(|joined| joined.measured.get(&partition));
        match samples {
            Some(samples) => Truth {
                measured: &samples.values,
                mask: Some(&samples.mask),
            },
            None => Truth::of(self.store),
        }
    }

    pub fn rows(&self, wanted: &Wanted) -> Result<Rows, Missing> {
        let of = Of::from(wanted);
        let shape = self.store.shape(of.model, of.output)?;
        let who = match wanted.predictor {
            Some(predictor) => Who::One(predictor),
            None => self.store.who(of),
        };
        let folds;
        let parts: Vec<Cow<'_, Part>> = match who {
            Who::Folds => {
                folds = self.folds(of)?;
                let repetitions = self.repetitions(of, &shape, &folds);
                repetitions
                    .into_iter()
                    .flat_map(|(_, parts)| parts)
                    .collect()
            }
            Who::One(predictor) => vec![Cow::Owned(self.one(of, &shape, predictor)?)],
        };
        let parts = parts.iter().map(|part| &**part).collect::<Vec<_>>();
        let mut cells = Cells::default();
        cells.fill(self, &shape, &parts);

        let count = cells.from.len();
        let mut order = (0..count).collect::<Vec<_>>();
        // A stable sort leaves the predictions of one line in the order of the folds.
        order.sort_by_key(|at| cells.line(&parts, *at));
        let lines = order.iter().map(|at| cells.line(&parts, *at));
        let lines = lines.collect::<Vec<_>>();
        let width = shape.targets.len();
        type Counts = (Vec<u32>, Vec<u32>);
        let of_scans = |which: fn(&Counts) -> &Vec<u32>| {
            self.joined.as_ref()?;
            let counted = order.iter().map(|at| {
                let (part, row) = cells.from[*at];
                let scans = parts[part as usize].scans.as_ref();
                scans.map_or(0, |scans| which(scans)[row as usize])
            });
            Some(counted.collect::<Vec<_>>())
        };
        let by_fold = parts.iter().any(|part| part.fold.is_some()) || who == Who::Folds;
        let fold = |at: &usize| {
            let part = parts[cells.from[*at].0 as usize];
            part.fold.unwrap_or(Labels::NONE)
        };
        let intervals = match &parts[..] {
            [part] => &part.predicted.intervals[..],
            _ => &[],
        };
        let of_fit = |limit: &Matrix| limit.at(order.iter().map(|at| cells.from[*at].1 as usize));
        let intervals = intervals.iter().map(|one| Interval {
            coverage: one.coverage,
            lower: of_fit(&one.lower),
            upper: of_fit(&one.upper),
        });
        Ok(Rows {
            names: lines.iter().map(|line| self.name(*line).into()).collect(),
            places: match &self.joined {
                Some(joined) => lines.iter().map(|at| joined.first[*at as usize]).collect(),
                None => lines.clone(),
            },
            n_scans: of_scans(|scans| &scans.0),
            n_excluded: of_scans(|scans| &scans.1),
            measured: matrix(ordered(&cells.measured, width, &order), count),
            mask: cells
                .hidden_measures()
                .map(|mask| ordered(mask, width, &order)),
            predicted: matrix(ordered(&cells.predicted, width, &order), count),
            probabilities: (!cells.columns.is_empty()).then(|| Probabilities {
                classes: cells.columns.clone().into(),
                values: matrix(
                    ordered(&cells.probabilities, cells.columns.len(), &order),
                    count,
                ),
            }),
            fold: by_fold.then(|| order.iter().map(fold).collect()),
            intervals: intervals.collect(),
            unpredicted: self.unpredicted(of, who, &lines),
        })
    }

    /// The names without a prediction among `predicted`, when something says why.
    fn unpredicted(&self, of: Of, who: Who, predicted: &[u32]) -> Vec<(String, String)> {
        let store = self.store;
        let mut told = vec![false; self.len()];
        for (_, kept) in self.keep.iter().filter(|(target, _)| target.is_none()) {
            let lines = told.iter_mut().zip(kept);
            lines.for_each(|(told, kept)| *told |= !kept);
        }
        predicted
            .iter()
            .for_each(|line| told[*line as usize] = true);
        let mut names = Vec::new();
        let mut tell = |row: u32, why: &str| {
            let line = self.line(row);
            if !std::mem::replace(&mut told[line as usize], true) {
                names.push((self.name(line).to_string(), why.to_string()));
            }
        };
        let of_folds = matches!(
            who,
            Who::Folds | Who::One(Predictor::Average | Predictor::WeightedAverage)
        );
        for one in &store.evaluations[store.evaluations_of(of)] {
            let by_fold = matches!(one.predictor, Predictor::Fold(_));
            if of_folds && by_fold || who == Who::One(one.predictor) {
                one.unpredicted
                    .iter()
                    .for_each(|(row, why)| tell(*row, why));
            }
        }
        if of_folds {
            for (fold, why) in store.missing_folds(of) {
                let rows = &store.folds[fold as usize].predicted;
                rows.iter().for_each(|row| tell(*row, &why));
            }
        }
        if of_folds && of.partition == Partition::Cv {
            let samples = &store.samples;
            let mut in_fold = vec![false; samples.names.len()];
            let folds = store.folds.iter().filter(|fold| !fold.held_out);
            for row in folds.flat_map(|fold| fold.predicted.iter()) {
                in_fold[*row as usize] = true;
            }
            let added = samples.origin.as_ref().map(|origin| &origin.codes);
            for (row, role) in samples.role.iter().enumerate() {
                let original = added.is_none_or(|added| added[row] == Labels::NONE);
                if *role == RowRole::Train && original && !in_fold[row] {
                    tell(row as u32, "no fold predicts this row");
                }
            }
        }
        names
    }

    /// The lines that a question reads and that have a measured value, without reading a
    /// prediction. The error says why the model has no complete answer.
    pub(crate) fn covered(&self, wanted: &Wanted, target: Option<u32>) -> Result<Vec<u32>, String> {
        let (store, of) = (self.store, Of::from(wanted));
        let shape = store.shape(of.model, of.output);
        let shape = shape.map_err(|missing| missing.to_string())?;
        let who = match wanted.predictor {
            Some(Predictor::Average | Predictor::WeightedAverage) => Who::Folds,
            Some(predictor) => Who::One(predictor),
            None => store.who(of),
        };
        if who == Who::Folds {
            if let Some((_, why)) = store.missing_folds(of).next() {
                return Err(why);
            }
        }
        let asked = match target {
            Some(target) => &shape.targets[target as usize..=target as usize],
            None => shape.targets,
        };
        let truth = self.truth(of.partition);
        let mut seen = vec![false; self.len()];
        let mut found = false;
        for number in store.evaluations_of(of) {
            let one = &store.evaluations[number];
            let read = match who {
                Who::Folds => matches!(one.predictor, Predictor::Fold(_)),
                Who::One(predictor) => one.predictor == predictor,
            };
            if !read {
                continue;
            }
            found = true;
            // Another program can leave one target of a row without a prediction.
            let given = (one.predictor == Predictor::External && shape.targets.len() > 1)
                .then(|| store.block(number).ok());
            let given = given.flatten();
            let predicted = |at: usize, place: u32| {
                let target = shape.targets.iter().position(|one| *one == place);
                let cell = given.as_ref().zip(target);
                cell.is_none_or(|(given, target)| !given.values[at][target].is_nan())
            };
            let rows = self.learned(one);
            let rows = rows.unwrap_or_else(|| (0..one.rows.len()).collect());
            for at in rows {
                let line = self.line(one.rows[at]);
                let known = match &one.measured {
                    Some(own) => match target {
                        Some(target) => !own[at][target as usize].is_nan(),
                        None => own[at].iter().any(|value| !value.is_nan()),
                    },
                    None => asked.iter().any(|target| {
                        truth.cell(line, *target).is_some() && predicted(at, *target)
                    }),
                };
                seen[line as usize] |= known;
            }
        }
        if !found {
            let missing = match who {
                Who::One(predictor) => self.absent(of, predictor),
                Who::Folds => Missing::NoRows(of.partition),
            };
            return Err(missing.to_string());
        }
        Ok((0..seen.len() as u32)
            .filter(|line| seen[*line as usize])
            .collect())
    }

    /// The predictions of each fold.
    pub(crate) fn folds(&self, of: Of) -> Result<Vec<Part>, Missing> {
        let shape = self.store.shape(of.model, of.output)?;
        let found = self.store.evaluations_of(of);
        let by_fold =
            found.filter(|at| matches!(self.store.evaluations[*at].predictor, Predictor::Fold(_)));
        let parts = by_fold.map(|at| self.part(&shape, at));
        let parts = parts.collect::<Result<Vec<_>, _>>()?;
        match parts.is_empty() {
            true => Err(Missing::NoRows(of.partition)),
            false => Ok(parts),
        }
    }

    pub(crate) fn one(
        &self,
        of: Of,
        shape: &Shape<'_>,
        predictor: Predictor,
    ) -> Result<Part, Missing> {
        if matches!(predictor, Predictor::Average | Predictor::WeightedAverage) {
            let weighted = predictor == Predictor::WeightedAverage;
            return self.average(of, shape, &self.folds(of)?, weighted);
        }
        let mut found = self.store.evaluations_of(of);
        let found = found.find(|at| self.store.evaluations[*at].predictor == predictor);
        self.part(shape, found.ok_or_else(|| self.absent(of, predictor))?)
    }

    fn absent(&self, of: Of, predictor: Predictor) -> Missing {
        let nobody_learned = matches!(of.partition, Partition::Test | Partition::New);
        if predictor != Predictor::Refit || !(nobody_learned || of.partition == Partition::Train) {
            return Missing::NoRows(of.partition);
        }
        match self.store.fit(of.model, None).map(|fit| &fit.state) {
            Some(FitState::Completed) => Missing::NoRows(of.partition),
            Some(FitState::Failed(error)) => {
                Missing::NoRefit(format!("the refit of this model failed: {error}"))
            }
            Some(FitState::Skipped(why)) => {
                Missing::NoRefit(format!("the run did not refit this model: {why}"))
            }
            None => Missing::NoRefit("the run did not refit this model".into()),
        }
    }

    fn part(&self, shape: &Shape<'_>, evaluation: usize) -> Result<Part, Missing> {
        let store = self.store;
        let read = &store.evaluations[evaluation];
        let fold = match read.predictor {
            Predictor::Fold(fold) => Some(fold),
            _ => None,
        };
        let mut part = Part {
            partition: read.partition,
            fold,
            lines: read.rows.clone(),
            measured: read.measured.clone(),
            predicted: store.block(evaluation)?,
            scans: None,
        };
        if let Some(rows) = self.learned(read) {
            part = part.at(&rows);
        }
        match &self.joined {
            Some(joined) => join(joined, shape, &part),
            None => Ok(part),
        }
    }

    /// A fold can predict the whole training set. Its training score, and the mean of the folds
    /// on `train`, read the rows that it learned: these places in the rows of the evaluation.
    /// None when they are all of them.
    fn learned(&self, read: &Evaluation) -> Option<Vec<usize>> {
        let (Predictor::Fold(fold), Partition::Train) = (read.predictor, read.partition) else {
            return None;
        };
        let learned = &self.store.folds[fold as usize].learned;
        if read.rows == *learned {
            return None;
        }
        let mut is_learned = vec![false; self.store.samples.names.len()];
        learned
            .iter()
            .for_each(|row| is_learned[*row as usize] = true);
        let rows = read.rows.iter().enumerate();
        let rows = rows.filter(|(_, row)| is_learned[**row as usize]);
        Some(rows.map(|(at, _)| at).collect())
    }

    /// The mean prediction of each line over the folds that predict it.
    pub(crate) fn average(
        &self,
        of: Of,
        shape: &Shape<'_>,
        folds: &[Part],
        weighted: bool,
    ) -> Result<Part, Missing> {
        if self.own_classes(of, shape, folds) {
            return Err(Missing::OwnClasses);
        }
        let weight = |part: &Part| {
            let fit = self.store.fit(of.model, part.fold)?;
            match of.partition {
                Partition::Test | Partition::New => fit.weight_test,
                Partition::Train => fit.weight_train,
                // A weight comes from the score of the fold on these very rows.
                Partition::Cv | Partition::Validation => None,
            }
        };
        let weights = match weighted {
            true => folds.iter().map(weight).collect::<Option<Vec<_>>>(),
            false => Some(vec![1.0; folds.len()]),
        };
        let weights = weights.ok_or(Missing::NoWeights(of.partition))?;
        let folds = folds.iter().collect::<Vec<_>>();
        Ok(self.merge(shape, &folds, &weights, weighted))
    }

    fn merge(&self, shape: &Shape<'_>, parts: &[&Part], weights: &[f64], weighted: bool) -> Part {
        let all = parts.iter().flat_map(|part| part.lines.iter().copied());
        let lines = Lines::new(self.len(), all);
        let sources = parts.iter().zip(weights);
        let sources = sources.map(|(part, weight)| Source {
            part,
            line_of: None,
            weight: *weight,
        });
        let sources = sources.collect::<Vec<_>>();
        let scans = self.joined.is_some().then(|| {
            let mut most = (vec![0; lines.count.len()], vec![0; lines.count.len()]);
            for part in parts {
                let Some((read, left_out)) = &part.scans else {
                    continue;
                };
                for (at, line) in part.lines.iter().enumerate() {
                    let slot = lines.slot[*line as usize] as usize;
                    most.0[slot] = read[at].max(most.0[slot]);
                    most.1[slot] = left_out[at].max(most.1[slot]);
                }
            }
            most
        });
        Part {
            partition: parts[0].partition,
            fold: None,
            measured: None,
            predicted: Arc::new(mean(shape, &lines, &sources, weighted, false)),
            lines: lines.lines.into(),
            scans,
        }
    }

    /// Whether the folds answer different questions: the number of a class then has no common
    /// meaning.
    pub(crate) fn own_classes(&self, of: Of, shape: &Shape<'_>, folds: &[Part]) -> bool {
        if shape.classes.is_none() || folds.len() < 2 {
            return false;
        }
        let id = |part: &Part| self.store.fit(of.model, part.fold)?.classes_id.as_deref();
        let first = id(&folds[0]);
        folds
            .iter()
            .any(|part| part.measured.is_some() || id(part) != first)
    }

    /// The folds of each cross-validation. A sample whose scans are in several folds of one has
    /// one prediction, the mean of these folds.
    pub(crate) fn repetitions<'p>(
        &self,
        of: Of,
        shape: &Shape<'_>,
        folds: &'p [Part],
    ) -> Vec<(u32, Vec<Cow<'p, Part>>)> {
        let mut repetitions = BTreeMap::<u32, Vec<&Part>>::new();
        for part in folds {
            let fold = part.fold.map(|fold| &self.store.folds[fold as usize]);
            let repetition = fold.map_or(0, |fold| fold.cv_repetition);
            repetitions.entry(repetition).or_default().push(part);
        }
        let split = self.joined.is_some()
            && of.partition == Partition::Cv
            && !self.resampled
            && !self.own_classes(of, shape, folds);
        let repetitions = repetitions.into_iter().map(|(repetition, parts)| {
            if split && self.is_repeated(&parts) {
                let merged = self.merge(shape, &parts, &vec![1.0; parts.len()], false);
                return (repetition, vec![Cow::Owned(merged)]);
            }
            (repetition, parts.into_iter().map(Cow::Borrowed).collect())
        });
        repetitions.collect()
    }

    /// Whether a line is in several parts.
    pub(crate) fn is_repeated(&self, parts: &[&Part]) -> bool {
        let mut seen = vec![false; self.len()];
        let mut lines = parts.iter().flat_map(|part| part.lines.iter());
        lines.any(|line| std::mem::replace(&mut seen[*line as usize], true))
    }
}

/// The mean of what several fits predict for the same rows, as the results make it for the folds.
/// With `weights`, one for each fit, it is the weighted mean. `classes` is the number of declared
/// classes of a classification, whose values are class numbers.
pub fn mean_of_fits(
    targets: usize,
    classes: Option<usize>,
    fits: Vec<Predicted>,
    weights: Option<&[f64]>,
) -> Predicted {
    let rows = fits.first().map_or(0, |fit| fit.values.len()) as u32;
    let parts = fits.into_iter().map(|predicted| Part {
        partition: Partition::New,
        fold: None,
        lines: (0..rows).collect::<Vec<_>>().into(),
        measured: None,
        predicted: Arc::new(predicted),
        scans: None,
    });
    let parts = parts.collect::<Vec<_>>();
    let sources = parts.iter().enumerate().map(|(at, part)| Source {
        part,
        line_of: None,
        weight: weights.map_or(1.0, |weights| weights[at]),
    });
    let sources = sources.collect::<Vec<_>>();
    let targets = (0..targets as u32).collect::<Vec<_>>();
    let shape = Shape {
        targets: &targets,
        classes,
        learned: classes.map_or(Vec::new(), |classes| {
            vec![(0..classes).map(|class| class as f64).collect(); targets.len()]
        }),
    };
    let lines = Lines::new(
        rows as usize,
        parts.iter().flat_map(|part| part.lines.iter().copied()),
    );
    mean(&shape, &lines, &sources, weights.is_some(), false)
}

/// The lines that some predictions are for, each one once, in the order of the dataset.
struct Lines {
    lines: Vec<u32>,
    /// The place in `lines` of each line of the reader.
    slot: Vec<u32>,
    /// The predictions of each of `lines`.
    count: Vec<u32>,
}

impl Lines {
    fn new(all: usize, predicted: impl Iterator<Item = u32>) -> Self {
        let mut slot = vec![0; all];
        predicted.for_each(|line| slot[line as usize] += 1);
        let (mut lines, mut count) = (Vec::new(), Vec::new());
        for (line, slot) in slot.iter_mut().enumerate().filter(|(_, slot)| **slot > 0) {
            count.push(std::mem::replace(slot, lines.len() as u32));
            lines.push(line as u32);
        }
        Self { lines, slot, count }
    }
}

/// The predictions of a part that go into a mean.
#[derive(Clone, Copy)]
struct Source<'a> {
    part: &'a Part,
    /// The line of each row of the dataset, when the part still has one for each scan.
    line_of: Option<&'a [u32]>,
    weight: f64,
}

impl<'a> Source<'a> {
    /// Each row of the part with its place in `lines`.
    fn slots(self, lines: &'a Lines) -> impl Iterator<Item = (usize, usize)> + Clone + 'a {
        self.part.lines.iter().enumerate().map(move |(row, line)| {
            let line = self.line_of.map_or(*line, |of| of[*line as usize]);
            (row, lines.slot[line as usize] as usize)
        })
    }
}

/// One prediction for each line of `lines`: the mean of its numbers, the class with the largest
/// mean probability, or the most frequent class without probabilities or with `vote_only`. Equal
/// classes give the first one. A class that a fit did not learn has the probability zero there.
/// In a `weighted` mean of distributions, each one also counts by its largest probability. A line
/// with one prediction keeps it.
fn mean(
    shape: &Shape<'_>,
    lines: &Lines,
    sources: &[Source<'_>],
    weighted: bool,
    vote_only: bool,
) -> Predicted {
    let (width, count) = (shape.targets.len(), lines.lines.len());
    if shape.classes.is_none() {
        let (mut values, mut total) = (vec![0.0; count * width], vec![0.0; count * width]);
        for source in sources {
            let predicted = &source.part.predicted.values;
            for (row, slot) in source.slots(lines) {
                let cells = slot * width..(slot + 1) * width;
                let sums = values[cells.clone()].iter_mut().zip(&mut total[cells]);
                for ((sum, total), value) in sums.zip(&predicted[row]) {
                    // A target without a prediction counts for nothing.
                    if !value.is_nan() {
                        *sum += source.weight * value;
                        *total += source.weight;
                    }
                }
            }
        }
        for (value, total) in values.iter_mut().zip(total) {
            *value /= total;
        }
        return Predicted {
            values: matrix(values, count),
            ..Predicted::default()
        };
    }
    let parts = sources.iter().map(|source| source.part);
    let axis = match width == 1 && !vote_only {
        true => axis(parts, shape),
        false => None,
    };
    let Some(axis) = axis else {
        let ballots = sources.iter().flat_map(|source| {
            source.slots(lines).flat_map(move |(row, slot)| {
                let row = source.part.predicted.values[row].iter().enumerate();
                row.map(move |(target, class)| (slot, target, *class, source.weight))
            })
        });
        return Predicted {
            values: matrix(vote(count, width, ballots), count),
            ..Predicted::default()
        };
    };
    let size = axis.len();
    let (mut sums, mut total) = (vec![0.0; count * size], vec![0.0; count]);
    let (mut decided, mut row_of_one) = (vec![0.0; count], vec![0.0; size]);
    for source in sources {
        let Some(given) = &source.part.predicted.probabilities else {
            continue;
        };
        let columns = Columns::new(given, &axis, shape);
        for (row, slot) in source.slots(lines) {
            columns.write(&given.values[row], &mut row_of_one);
            let confidence = match weighted {
                true => row_of_one.iter().copied().fold(0.0, f64::max),
                false => 1.0,
            };
            let weight = source.weight * confidence;
            let sums = &mut sums[slot * size..][..size];
            for (sum, value) in sums.iter_mut().zip(&row_of_one) {
                *sum += weight * value;
            }
            total[slot] += weight;
            decided[slot] = source.part.predicted.values[row][0];
        }
    }
    for (slot, row) in sums.chunks_exact_mut(size).enumerate() {
        row.iter_mut().for_each(|value| *value /= total[slot]);
        if lines.count[slot] > 1 {
            let best = row.iter().copied().fold(0.0, f64::max);
            let largest = axis.iter().zip(&*row).filter(|(_, value)| **value == best);
            let first = largest.map(|(class, _)| *class).min();
            decided[slot] = f64::from(first.unwrap_or_default());
        }
    }
    Predicted {
        values: matrix(decided, count),
        probabilities: Some(Probabilities {
            classes: axis.into(),
            values: matrix(sums, count),
        }),
        intervals: Vec::new(),
    }
}

/// The most frequent class of each target of each line, the first one when several are. A ballot
/// is a line, a target, a class and a weight. A class that is not a number is no ballot, and the
/// class of a target without one is not a number.
fn vote(
    lines: usize,
    width: usize,
    ballots: impl Iterator<Item = (usize, usize, f64, f64)> + Clone,
) -> Vec<f64> {
    let ballots = ballots.filter(|(_, _, class, _)| !class.is_nan());
    let mut sizes = vec![0; width];
    for (_, target, class, _) in ballots.clone() {
        sizes[target] = sizes[target].max(class as usize + 1);
    }
    let starts = sizes.iter().scan(0, |next, size| {
        *next += size;
        Some(*next - size)
    });
    let starts = starts.collect::<Vec<_>>();
    let all = sizes.iter().sum::<usize>();
    let mut votes = vec![0.0; lines * all];
    for (line, target, class, weight) in ballots {
        votes[line * all + starts[target] + class as usize] += weight;
    }
    let mut winners = Vec::with_capacity(lines * width);
    for line in 0..lines {
        for (start, size) in starts.iter().zip(&sizes) {
            let (mut winner, mut most) = (f64::NAN, 0.0);
            for (class, votes) in votes[line * all + start..][..*size].iter().enumerate() {
                if *votes > most {
                    (winner, most) = (class as f64, *votes);
                }
            }
            winners.push(winner);
        }
    }
    winners
}

/// One prediction for each sample, from the scans that one fit predicts.
fn join(joined: &Joined, shape: &Shape<'_>, part: &Part) -> Result<Part, Missing> {
    let classes = shape.classes.is_some();
    if classes && joined.method == ScanMethod::Median {
        return Err(Missing::NotJoined(
            "classes have no median: join the scans with `mean` or `vote`".into(),
        ));
    }
    if joined.weights.is_some() && (classes || joined.method != ScanMethod::Mean) {
        return Err(Missing::NotJoined(
            "`weights` count in the mean of measured quantities only".into(),
        ));
    }
    let to = part.lines.iter().map(|row| joined.of_row[*row as usize]);
    let lines = Lines::new(joined.first.len(), to);
    let source = Source {
        part,
        line_of: Some(&joined.of_row),
        weight: 1.0,
    };
    let (width, count) = (shape.targets.len(), lines.lines.len());
    let mut left_out = vec![0; count];
    let measured = part.measured.as_ref().map(|own| {
        let ballots = source.slots(&lines).flat_map(|(row, slot)| {
            let classes = own[row].iter().enumerate();
            classes.map(move |(target, class)| (slot, target, *class, 1.0))
        });
        matrix(vote(count, width, ballots), count)
    });
    let weights = joined.weights.as_ref().map(|weights| {
        let rows = part.lines.iter();
        rows.map(|row| weights[*row as usize]).collect::<Vec<_>>()
    });
    let simple =
        joined.method == ScanMethod::Mean && joined.outlier_level.is_none() && weights.is_none();
    let predicted = if classes || simple {
        let vote_only = joined.method == ScanMethod::Vote;
        mean(shape, &lines, &[source], false, vote_only)
    } else {
        let method = match joined.method {
            ScanMethod::Mean if weights.is_some() => "weighted_mean",
            ScanMethod::Mean => "mean",
            ScanMethod::Median => "median",
            ScanMethod::Vote => "vote",
        };
        let groups = source.slots(&lines).map(|(_, slot)| slot);
        let groups = groups.collect::<Vec<_>>();
        let mut values = vec![f64::NAN; count * width];
        // The targets of each scan that have a prediction, and that the sample leaves out.
        let mut unused = vec![0; groups.len()];
        for target in 0..width {
            let column = part.predicted.values.iter().map(|row| row[target]);
            let column = column.collect::<Vec<_>>();
            let rows = (0..groups.len()).filter(|row| !column[*row].is_nan());
            let rows = rows.collect::<Vec<_>>();
            // The samples with a prediction of this target, in the order of their first one.
            let (mut number, mut slots) = (BTreeMap::new(), Vec::new());
            let numbers = rows.iter().map(|row| {
                *number.entry(groups[*row]).or_insert_with_key(|slot| {
                    slots.push(*slot);
                    slots.len() - 1
                })
            });
            let numbers = numbers.collect::<Vec<_>>();
            if rows.is_empty() {
                continue;
            }
            let own = |all: &[f64]| rows.iter().map(|row| all[*row]).collect::<Vec<_>>();
            let reduced = aggregate_prediction_groups(
                &own(&column),
                &numbers,
                None,
                None,
                method,
                Some(false),
                joined.outlier_level,
                weights.as_deref().map(own).as_deref(),
            );
            let reduced = reduced.map_err(|error| Missing::NotJoined(error.to_string()))?;
            for (slot, value) in slots.iter().zip(&reduced.predictions) {
                values[slot * width + target] = *value;
            }
            rows.iter().for_each(|row| unused[*row] += 1);
            let used = reduced.rows.iter().flatten();
            used.for_each(|at| unused[rows[*at]] -= 1);
        }
        for (slot, unused) in groups.iter().zip(unused) {
            left_out[*slot] += u32::from(unused > 0);
        }
        Predicted {
            values: matrix(values, count),
            ..Predicted::default()
        }
    };
    Ok(Part {
        partition: part.partition,
        fold: part.fold,
        lines: lines.lines.into(),
        measured,
        predicted: Arc::new(predicted),
        scans: Some((lines.count, left_out)),
    })
}

/// The classes of the probability columns of several fits together: their own order when it is
/// the same, else all their classes by number. None when a fit gives no probability.
fn axis<'a>(parts: impl Iterator<Item = &'a Part>, shape: &Shape<'_>) -> Option<Vec<u32>> {
    let axes = parts.map(|part| {
        let given = part.predicted.probabilities.as_ref()?;
        Some(match is_one_of_two(given, shape) {
            true => vec![0, 1],
            false => given.classes.to_vec(),
        })
    });
    let axes = axes.collect::<Option<Vec<_>>>()?;
    let first = axes.first()?;
    if axes.iter().all(|axis| axis == first) {
        return Some(first.clone());
    }
    let all = axes.into_iter().flatten().collect::<BTreeSet<_>>();
    Some(all.into_iter().collect())
}

/// Two classes need one probability: the other one is its complement.
fn is_one_of_two(given: &Probabilities, shape: &Shape<'_>) -> bool {
    given.classes.len() == 1 && shape.learned == [[0.0, 1.0]]
}

/// Where the probabilities of a fit go in those of several fits.
struct Columns {
    to: Vec<usize>,
    complement: Option<usize>,
}

impl Columns {
    fn new(given: &Probabilities, axis: &[u32], shape: &Shape<'_>) -> Self {
        let place = |class: &u32| axis.iter().position(|other| other == class);
        let to = given.classes.iter().filter_map(place).collect::<Vec<_>>();
        Self {
            complement: is_one_of_two(given, shape).then(|| 1 - to[0]),
            to,
        }
    }

    fn write(&self, given: &[f64], row: &mut [f64]) {
        row.fill(0.0);
        for (to, value) in self.to.iter().zip(given) {
            row[*to] = *value;
        }
        if let Some(complement) = self.complement {
            row[complement] = 1.0 - given[0];
        }
    }
}

/// The cells of some parts, one part after the other, as a scorer reads them.
#[derive(Default)]
pub(crate) struct Cells {
    pub measured: Vec<f64>,
    pub mask: Vec<bool>,
    pub predicted: Vec<f64>,
    /// The class of each probability column. Empty without probabilities.
    pub columns: Vec<u32>,
    pub probabilities: Vec<f64>,
    /// The part and the row in it that each line comes from.
    from: Vec<(u32, u32)>,
    /// The cells of `measured` that have a value, with or without a prediction. All of them when
    /// it is empty.
    has_measure: Vec<bool>,
    /// The lines with a measured value and a prediction, for each target and for any of them.
    pub known: Vec<u32>,
    pub known_any: u32,
}

impl Cells {
    /// Read `parts`. The vectors are used again, because a run scores thousands of parts.
    pub fn fill(&mut self, reader: &Reader<'_>, shape: &Shape<'_>, parts: &[&Part]) {
        let width = shape.targets.len();
        self.measured.clear();
        self.mask.clear();
        self.predicted.clear();
        self.columns.clear();
        self.probabilities.clear();
        self.from.clear();
        self.has_measure.clear();
        self.known.clear();
        self.known.resize(width, 0);
        self.known_any = 0;
        if shape.classes.is_some() && width == 1 {
            self.columns = axis(parts.iter().copied(), shape).unwrap_or_default();
        }
        for (at, part) in parts.iter().enumerate() {
            let truth = reader.truth(part.partition);
            let given = part.predicted.probabilities.as_ref();
            let given = given.filter(|_| !self.columns.is_empty());
            let given = given.map(|given| (given, Columns::new(given, &self.columns, shape)));
            for (row, line) in part.lines.iter().enumerate() {
                let keeps = |target| reader.keeps(*line, target);
                if !reader.keep.is_empty() && !(0..width as u32).any(keeps) {
                    continue;
                }
                self.from.push((at as u32, row as u32));
                let mut any = false;
                let predicted = &part.predicted.values[row];
                for (target, place) in shape.targets.iter().enumerate() {
                    let value = match &part.measured {
                        Some(own) => Some(own[row][target]).filter(|value| !value.is_nan()),
                        None => truth.cell(*line, *place),
                    };
                    let known =
                        value.is_some() && !predicted[target].is_nan() && keeps(target as u32);
                    if value.is_some() != known && self.has_measure.is_empty() {
                        self.has_measure.clone_from(&self.mask);
                    }
                    if value.is_some() != known || !self.has_measure.is_empty() {
                        self.has_measure.push(value.is_some());
                    }
                    self.measured.push(value.unwrap_or_default());
                    self.mask.push(known);
                    self.known[target] += u32::from(known);
                    any |= known;
                }
                self.known_any += u32::from(any);
                self.predicted.extend_from_slice(predicted);
                if let Some((given, columns)) = &given {
                    let start = self.probabilities.len();
                    self.probabilities.resize(start + self.columns.len(), 0.0);
                    columns.write(&given.values[row], &mut self.probabilities[start..]);
                }
            }
        }
    }

    /// The cells that have a measured value, when some have none.
    fn hidden_measures(&self) -> Option<&[bool]> {
        let mask = match self.has_measure.is_empty() {
            true => &self.mask,
            false => &self.has_measure,
        };
        mask.contains(&false).then_some(mask)
    }

    /// Whether a cell has no measured value or no prediction.
    pub fn hides(&self) -> bool {
        self.known
            .iter()
            .any(|known| *known as usize != self.from.len())
    }

    fn line(&self, parts: &[&Part], at: usize) -> u32 {
        let (part, row) = self.from[at];
        parts[part as usize].lines[row as usize]
    }
}

fn ordered<T: Copy>(cells: &[T], width: usize, order: &[usize]) -> Vec<T> {
    let mut taken = Vec::with_capacity(cells.len());
    for at in order {
        taken.extend_from_slice(&cells[at * width..][..width]);
    }
    taken
}

fn matrix(values: Vec<f64>, rows: usize) -> Matrix {
    Matrix::new(values, rows).expect("each row has a value for each column")
}

/// Small stores for the tests of the crate.
#[cfg(test)]
pub(crate) mod synthetic {
    use super::*;
    use crate::store::{Fold, Model, Output, Samples, Target};

    /// The rows `r0`, `r1`… with one numeric target.
    pub(crate) fn regression(measured: &[f64]) -> RunStore {
        let rows = measured.len();
        RunStore {
            samples: Samples {
                names: (0..rows).map(|row| format!("r{row}")).collect(),
                role: vec![RowRole::Train; rows],
                targets: vec![Target {
                    name: "protein".into(),
                    ..Target::default()
                }],
                measured: matrix(measured.to_vec(), rows),
                ..Samples::default()
            },
            ..RunStore::default()
        }
    }

    pub(crate) fn classification(measured: &[f64], classes: &[&str]) -> RunStore {
        let mut store = regression(measured);
        store.run.task = Task::Classification;
        let classes = classes.iter().map(|name| name.to_string());
        store.samples.targets[0].classes = Some(classes.collect());
        store
    }

    pub(crate) fn labels(values: &[&str], codes: &[u32]) -> Labels {
        Labels {
            values: values.iter().map(|value| value.to_string()).collect(),
            codes: codes.into(),
        }
    }

    pub(crate) trait Maker {
        /// The measured values become rows of `width` targets.
        fn several_targets(&mut self, width: usize);
        /// A fold that learns the rows that it does not predict.
        fn add_fold(&mut self, repetition: u32, predicted: &[u32]) -> u32;
        /// A model of all the targets.
        fn add_model(&mut self) -> u32;
        /// The training on a fold, or the refit. It is added when it is not there.
        fn fitted(&mut self, model: u32, fold: Option<u32>) -> &mut Fit;
        fn predict(
            &mut self,
            model: u32,
            partition: Partition,
            predictor: Predictor,
            rows: &[u32],
            values: &[f64],
        ) -> &mut Evaluation;
        /// Classes with their probabilities, a column for each of `classes`.
        fn predict_classes(
            &mut self,
            model: u32,
            at: (Partition, Predictor),
            rows: &[u32],
            values: &[f64],
            probabilities: (&[u32], &[f64]),
        );
    }

    impl Maker for RunStore {
        fn several_targets(&mut self, width: usize) {
            let rows = self.samples.names.len() / width;
            let values = self.samples.measured.values().to_vec();
            self.samples.measured = matrix(values, rows);
            self.samples.names = Arc::from(&self.samples.names[..rows]);
            self.samples.role.truncate(rows);
            let target = self.samples.targets[0].clone();
            self.samples.targets = vec![target; width];
        }

        fn add_fold(&mut self, repetition: u32, predicted: &[u32]) -> u32 {
            let rows = 0..self.samples.names.len() as u32;
            self.folds.push(Fold {
                name: format!("fold{}", self.folds.len()),
                cv_repetition: repetition,
                learned: rows.filter(|row| !predicted.contains(row)).collect(),
                predicted: predicted.into(),
                held_out: false,
            });
            self.folds.len() as u32 - 1
        }

        fn add_model(&mut self) -> u32 {
            self.models.push(Model {
                outputs: vec![Output {
                    name: None,
                    targets: (0..self.samples.targets.len() as u32).collect(),
                }],
                ..Model::default()
            });
            self.models.len() as u32 - 1
        }

        fn fitted(&mut self, model: u32, fold: Option<u32>) -> &mut Fit {
            let found = |fit: &Fit| fit.model == model && fit.fold == fold;
            if !self.fits.iter().any(found) {
                self.fits.push(Fit {
                    model,
                    fold,
                    ..Fit::default()
                });
                self.fits
                    .sort_by_key(|fit| (fit.model, fit.fold.is_none(), fit.fold));
            }
            let at = self.fits.iter().position(found).unwrap();
            &mut self.fits[at]
        }

        fn predict(
            &mut self,
            model: u32,
            partition: Partition,
            predictor: Predictor,
            rows: &[u32],
            values: &[f64],
        ) -> &mut Evaluation {
            match predictor {
                Predictor::Fold(fold) => {
                    self.fitted(model, Some(fold));
                }
                Predictor::Refit => {
                    self.fitted(model, None);
                }
                _ => {}
            }
            let place = |one: &Evaluation| (one.model, one.output, one.partition, one.predictor);
            let made = Evaluation {
                model,
                predictor,
                partition,
                rows: rows.into(),
                predicted: Kept::Here(Arc::new(Predicted {
                    values: matrix(values.to_vec(), rows.len()),
                    ..Predicted::default()
                })),
                ..Evaluation::default()
            };
            let wanted = place(&made);
            let at = self.evaluations.partition_point(|one| place(one) < wanted);
            self.evaluations.insert(at, made);
            &mut self.evaluations[at]
        }

        fn predict_classes(
            &mut self,
            model: u32,
            (partition, predictor): (Partition, Predictor),
            rows: &[u32],
            values: &[f64],
            (classes, probabilities): (&[u32], &[f64]),
        ) {
            let one = self.predict(model, partition, predictor, rows, values);
            one.predicted = Kept::Here(Arc::new(Predicted {
                values: matrix(values.to_vec(), rows.len()),
                probabilities: Some(Probabilities {
                    classes: classes.into(),
                    values: matrix(probabilities.to_vec(), rows.len()),
                }),
                intervals: Vec::new(),
            }));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::synthetic::{classification, labels, regression, Maker};
    use super::*;
    use crate::store::Partition::{Cv, Test, Train};
    use crate::store::Predictor::{Average, Refit, WeightedAverage};
    use crate::store::{Basis, Metric, PredictionSource, ScanRule, Target};
    use dag_ml_core::RegressionMetricKind;

    fn wanted(partition: Partition, predictor: Option<Predictor>) -> Wanted {
        Wanted {
            partition,
            predictor,
            ..Wanted::default()
        }
    }

    /// Samples `a` and `b`, with the scans of each one given by `codes`.
    fn with_samples(store: &mut RunStore, codes: &[u32], method: ScanMethod, level: Option<f64>) {
        store.samples.sample = Some(labels(&["a", "b"], codes));
        store.run.joins_scans = Some(ScanRule {
            by: "sample".into(),
            method,
            outlier_level: level,
        });
    }

    fn by_sample(store: &RunStore, partition: Partition, predictor: Option<Predictor>) -> Wanted {
        Wanted {
            scans: store.scans(Unit::Sample),
            ..wanted(partition, predictor)
        }
    }

    #[test]
    fn the_folds_together_follow_the_dataset() {
        let mut store = regression(&[1.0, 2.0, 3.0, 4.0]);
        let folds = [store.add_fold(0, &[2, 0]), store.add_fold(0, &[1])];
        let model = store.add_model();
        store.predict(model, Cv, Predictor::Fold(folds[0]), &[2, 0], &[30.0, 10.0]);
        store.predict(model, Cv, Predictor::Fold(folds[1]), &[1], &[20.0]);
        let rows = store.rows(&wanted(Cv, None)).unwrap();
        assert_eq!(rows.names, ["r0", "r1", "r2"]);
        assert_eq!(rows.places, [0, 1, 2]);
        assert_eq!(rows.measured.values(), [1.0, 2.0, 3.0]);
        assert_eq!(rows.predicted.values(), [10.0, 20.0, 30.0]);
        assert_eq!(rows.fold, Some(vec![0, 1, 0]));
        assert_eq!((rows.mask, rows.n_scans), (None, None));
        let why = "no fold predicts this row".to_string();
        assert_eq!(rows.unpredicted, [("r3".to_string(), why)]);
        // One fold keeps the order of the dataset too.
        let one = store.rows(&wanted(Cv, Some(Predictor::Fold(0)))).unwrap();
        assert_eq!(one.predicted.values(), [10.0, 30.0]);
    }

    #[test]
    fn a_failed_fold_leaves_the_others_readable() {
        let mut store = regression(&[1.0, 2.0, 3.0]);
        let folds = [store.add_fold(0, &[0, 1]), store.add_fold(0, &[2])];
        let model = store.add_model();
        let one = store.predict(model, Cv, Predictor::Fold(folds[0]), &[0], &[5.0]);
        one.unpredicted = vec![(1, "a missing band".into())];
        store.fitted(model, Some(folds[1])).state = FitState::Failed("singular".into());
        let rows = store.rows(&wanted(Cv, None)).unwrap();
        assert_eq!(rows.names, ["r0"]);
        let told = [
            ("r1", "a missing band"),
            ("r2", "the fold `fold1` failed: singular"),
        ];
        let told = told.map(|(name, why)| (name.to_string(), why.to_string()));
        assert_eq!(rows.unpredicted, told);
        assert_eq!(store.missing_fold(model, 0).unwrap().0, 1);
        // A trained fold without a row for the model is complete.
        store.fitted(model, Some(folds[1])).state = FitState::Completed;
        assert_eq!(store.missing_fold(model, 0), None);
    }

    #[test]
    fn a_mean_of_folds_uses_their_weights_and_the_rows_that_they_predict() {
        let mut store = regression(&[1.0, 2.0, 3.0]);
        let model = store.add_model();
        for (row, weight) in [(0, 0.25), (1, 0.75)] {
            let fold = store.add_fold(0, &[row]);
            let value = [1.0, 3.0][fold as usize];
            store.predict(model, Test, Predictor::Fold(fold), &[2], &[value]);
            // Each fold predicts the whole training set, and learned all but one row.
            store.predict(model, Train, Predictor::Fold(fold), &[0, 1, 2], &[value; 3]);
            let fit = store.fitted(model, Some(fold));
            (fit.weight_test, fit.weight_train) = (Some(weight), Some(weight));
        }
        let values = |partition, predictor| {
            let rows = store.rows(&wanted(partition, Some(predictor))).unwrap();
            assert_eq!(rows.fold, None);
            rows.predicted.values().to_vec()
        };
        assert_eq!(values(Test, Average), [2.0]);
        assert_eq!(values(Test, WeightedAverage), [2.5]);
        // The first fold did not learn the first row, nor the second one the second row.
        assert_eq!(values(Train, Average), [3.0, 1.0, 2.0]);
        assert_eq!(values(Train, WeightedAverage), [3.0, 1.0, 2.5]);
        let one = store
            .rows(&wanted(Train, Some(Predictor::Fold(0))))
            .unwrap();
        assert_eq!(one.names, ["r1", "r2"]);
    }

    #[test]
    fn the_mean_of_some_fits_is_the_one_of_their_folds() {
        // Two fits of three classes, and the second one did not learn the class 2.
        let mut store = classification(&[0.0, 1.0, 2.0], &["a", "b", "c"]);
        let model = store.add_model();
        let learned: [&[u32]; 2] = [&[0, 1, 2], &[0, 1]];
        let sure: [&[f64]; 2] = [&[0.2, 0.2, 0.6, 0.5, 0.3, 0.2], &[0.9, 0.1, 0.2, 0.8]];
        let (decided, weights) = ([[2.0, 0.0], [0.0, 1.0]], [0.3, 0.7]);
        for at in 0..2 {
            let fold = store.add_fold(0, &[0]);
            let place = (Test, Predictor::Fold(fold));
            store.predict_classes(model, place, &[1, 2], &decided[at], (learned[at], sure[at]));
            store.fitted(model, Some(fold)).weight_test = Some(weights[at]);
        }
        let fits = store.evaluations.iter().map(|one| match &one.predicted {
            Kept::Here(predicted) => Predicted::clone(predicted),
            _ => unreachable!(),
        });
        let fits = fits.collect::<Vec<_>>();
        for (predictor, weights) in [(Average, None), (WeightedAverage, Some(&weights[..]))] {
            let read = store.rows(&wanted(Test, Some(predictor))).unwrap();
            let made = mean_of_fits(1, Some(3), fits.clone(), weights);
            assert_eq!(made.values, read.predicted);
            assert_eq!(made.probabilities, read.probabilities);
        }
    }

    /// Two targets and two samples of two scans. One scan alone has a prediction of the first target.
    #[test]
    fn a_missing_prediction_hides_its_own_cell() {
        let mut store = regression(&[0.0, 0.0, 0.0, 0.0]);
        store.samples.targets.push(Target::default());
        store.samples.measured = Matrix::new(vec![0.0; 8], 4).unwrap();
        store.samples.sample = Some(labels(&["a", "b"], &[0, 0, 1, 1]));
        let model = store.add_model();
        store.models[0].outputs[0].targets = vec![0, 1];
        store.evaluations.push(Evaluation {
            model,
            predictor: Predictor::External,
            partition: Test,
            rows: [0, 1, 2, 3].into(),
            predicted: Kept::Here(Arc::new(Predicted {
                values: Matrix::new(
                    vec![f64::NAN, 2.0, 6.0, 4.0, f64::NAN, 1.0, f64::NAN, 3.0],
                    4,
                )
                .unwrap(),
                ..Predicted::default()
            })),
            ..Evaluation::default()
        });
        let rows = store.rows(&wanted(Test, None)).unwrap();
        // Each value was measured, and the cell without a prediction is the only one to go.
        assert_eq!(rows.mask, None);
        for method in [ScanMethod::Mean, ScanMethod::Median] {
            let joined = Wanted {
                scans: Scans::Joined(Joining {
                    method,
                    ..Joining::default()
                }),
                ..wanted(Test, None)
            };
            let rows = store.rows(&joined).unwrap();
            assert_eq!(rows.predicted[0], [6.0, 3.0]);
            assert!(rows.predicted[1][0].is_nan());
            assert_eq!(rows.predicted[1][1], 2.0);
            assert_eq!(rows.n_excluded, Some(vec![0, 0]));
        }
        let score = |target| {
            let rmse = Metric::Native(RegressionMetricKind::Rmse);
            let score = store.score(
                &wanted(Test, None),
                Basis::Pooled,
                &rmse,
                Some(target),
                None,
            );
            (score.value.unwrap(), score.count)
        };
        // The errors are 6, then 2, 4, 1 and 3.
        assert_eq!(score(0), (6.0, 1));
        assert_eq!(score(1), (7.5_f64.sqrt(), 4));
        let reader = store.reader(&Scans::Apart).unwrap();
        assert_eq!(reader.covered(&wanted(Test, None), Some(0)), Ok(vec![1]));
        assert_eq!(
            reader.covered(&wanted(Test, None), None),
            Ok(vec![0, 1, 2, 3])
        );
    }

    #[test]
    fn a_refit_that_is_not_there_says_why() {
        let mut store = regression(&[1.0]);
        let fold = store.add_fold(0, &[0]);
        let model = store.add_model();
        store.predict(model, Cv, Predictor::Fold(fold), &[0], &[1.0]);
        let error = |store: &RunStore, partition, predictor| {
            store.rows(&wanted(partition, predictor)).unwrap_err()
        };
        let none = error(&store, Test, None);
        assert!(matches!(none, Missing::NoRefit(_)));
        assert!(none.to_string().contains("`average`"));
        store.fitted(model, None).state = FitState::Failed("no memory".into());
        assert!(error(&store, Test, None).to_string().contains("no memory"));
        store.fitted(model, None).state = FitState::Completed;
        assert_eq!(error(&store, Test, None), Missing::NoRows(Test));
        assert_eq!(error(&store, Cv, Some(Refit)), Missing::NoRows(Cv));
        let weights = error(&store, Cv, Some(WeightedAverage));
        assert_eq!(weights, Missing::NoWeights(Cv));
        let other = Wanted {
            model: 4,
            ..Wanted::default()
        };
        assert_eq!(store.rows(&other), Err(Missing::NoModel));
    }

    #[test]
    fn the_measured_value_of_a_sample_does_not_depend_on_the_model() {
        // The scans of `a` were measured 1, 2, 3 and 6, whose mean is 3. `b` has one scan.
        let mut store = regression(&[1.0, 2.0, 3.0, 6.0, 7.0]);
        with_samples(&mut store, &[0, 0, 0, 0, 1], ScanMethod::Mean, Some(0.95));
        // Each model has another scan that is far from the others.
        for values in [[1.0, 1.25, 0.75, 9.0, 7.5], [9.0, 2.0, 2.25, 1.75, 6.5]] {
            let model = store.add_model();
            store.predict(model, Test, Refit, &[0, 1, 2, 3, 4], &values);
        }
        for (model, predicted) in [(0, [1.0, 7.5]), (1, [2.0, 6.5])] {
            let asked = Wanted {
                model,
                ..by_sample(&store, Test, None)
            };
            let rows = store.rows(&asked).unwrap();
            assert_eq!(rows.names, ["a", "b"]);
            assert_eq!(rows.places, [0, 4]);
            assert_eq!(rows.measured.values(), [3.0, 7.0]);
            assert_eq!(rows.predicted.values(), predicted);
            assert_eq!(rows.n_scans, Some(vec![4, 1]));
            assert_eq!(rows.n_excluded, Some(vec![1, 0]));
        }
        let scans = store.scans(Unit::Sample);
        assert_eq!(store.reader(&scans).unwrap().disagreeing(), 1);
        // The run joins its scans, and the scans stay readable.
        assert_eq!(store.unit(), Unit::Sample);
        assert_eq!(store.rows(&wanted(Test, None)).unwrap().names.len(), 5);
    }

    /// The sample `a` was measured 0 in the training rows and 10 in the test ones.
    #[test]
    fn the_measured_value_of_a_sample_is_the_one_of_its_partition() {
        let mut store = regression(&[0.0, 10.0]);
        with_samples(&mut store, &[0, 0], ScanMethod::Mean, None);
        store.samples.role[1] = RowRole::Test;
        let fold = store.add_fold(0, &[0]);
        for answer in [0.0, 5.0] {
            let model = store.add_model();
            store.predict(model, Cv, Predictor::Fold(fold), &[0], &[answer]);
            store.predict(model, Test, Refit, &[1], &[answer]);
        }
        let ask = |model, partition| {
            let asked = Wanted {
                model,
                ..by_sample(&store, partition, None)
            };
            let rmse = Metric::Native(RegressionMetricKind::Rmse);
            let measured = store.rows(&asked).unwrap().measured.values().to_vec();
            (
                measured,
                store
                    .score(&asked, Basis::Pooled, &rmse, None, None)
                    .value
                    .unwrap(),
            )
        };
        // A measured value of 5, the mean of the two, would choose the second model.
        assert_eq!(
            (ask(0, Cv), ask(1, Cv)),
            ((vec![0.0], 0.0), (vec![0.0], 5.0))
        );
        assert_eq!(
            (ask(0, Test), ask(1, Test)),
            ((vec![10.0], 10.0), (vec![10.0], 5.0))
        );
        let reader = store.reader(&store.scans(Unit::Sample)).unwrap();
        assert_eq!(reader.disagreeing(), 0);
    }

    #[test]
    fn scans_are_joined_in_each_fit_before_the_fits() {
        let mut store = regression(&[1.0; 4]);
        with_samples(&mut store, &[0, 0, 0, 1], ScanMethod::Median, None);
        let model = store.add_model();
        for values in [[0.0, 1.0, 9.0, 4.0], [9.0, 2.0, 3.0, 6.0]] {
            let fold = store.add_fold(0, &[]);
            store.predict(model, Test, Predictor::Fold(fold), &[0, 1, 2, 3], &values);
        }
        // Medians 1 and 3, whose mean is 2. The means of the fits, 4.5, 1.5 and 6, have the median 4.5.
        let rows = store.rows(&by_sample(&store, Test, Some(Average))).unwrap();
        assert_eq!(rows.predicted.values(), [2.0, 5.0]);
        assert_eq!(rows.n_scans, Some(vec![3, 1]));
    }

    #[test]
    fn a_sample_with_scans_in_two_folds_counts_once() {
        let mut store = regression(&[1.0, 1.0, 2.0]);
        with_samples(&mut store, &[0, 0, 1], ScanMethod::Mean, None);
        let folds = [store.add_fold(0, &[0, 2]), store.add_fold(0, &[1])];
        let model = store.add_model();
        store.predict(model, Cv, Predictor::Fold(folds[0]), &[0, 2], &[1.0, 5.0]);
        store.predict(model, Cv, Predictor::Fold(folds[1]), &[1], &[3.0]);
        let rows = store.rows(&by_sample(&store, Cv, None)).unwrap();
        assert_eq!(rows.names, ["a", "b"]);
        assert_eq!(rows.predicted.values(), [2.0, 5.0]);
        assert_eq!(rows.fold, Some(vec![Labels::NONE; 2]));
        // In shuffled splits the same scan comes back, and each prediction counts.
        store.folds[1].predicted = [0].into();
        store.evaluations[1].rows = [0].into();
        let rows = store.rows(&by_sample(&store, Cv, None)).unwrap();
        assert_eq!(rows.names, ["a", "a", "b"]);
        assert_eq!(rows.fold, Some(vec![0, 1, 0]));
    }

    #[test]
    fn a_column_of_the_metadata_names_the_samples() {
        let mut store = regression(&[1.0, 3.0, 5.0]);
        let lots = Column::Number([7.0, f64::NAN, 7.0].into());
        store.samples.metadata = vec![("lot".into(), lots)];
        let model = store.add_model();
        store.predict(model, Test, Refit, &[0, 1, 2], &[1.0, 2.0, 3.0]);
        let by = |name: &str| Wanted {
            scans: Scans::Joined(Joining {
                by: JoinBy::Metadata(vec![name.into()]),
                ..Joining::default()
            }),
            ..wanted(Test, None)
        };
        let rows = store.rows(&by("lot")).unwrap();
        // A scan without a lot is a sample by itself.
        assert_eq!(rows.names, ["7", "r1"]);
        assert_eq!(rows.measured.values(), [3.0, 3.0]);
        assert_eq!(rows.predicted.values(), [2.0, 2.0]);
        let error = store.rows(&by("site")).unwrap_err().to_string();
        assert!(error.contains("`site`") && error.contains("`lot`"));
        let none = store.rows(&by_sample(&store, Test, None));
        assert!(matches!(none, Err(Missing::NotJoined(_))));
    }

    #[test]
    fn several_columns_name_samples_whose_scans_have_weights() {
        let mut store = regression(&[1.0, 3.0, 5.0]);
        let lots = Column::Number([7.0, 7.0, 7.0].into());
        let sites = Column::Text(Labels {
            values: ["north".to_string(), "south".to_string()].into(),
            codes: [0, 0, 1].into_iter().collect(),
        });
        let masses = Column::Integer([1, 3, 1].map(Some).into());
        store.samples.metadata = vec![
            ("lot".into(), lots),
            ("site".into(), sites),
            ("mass".into(), masses),
        ];
        let model = store.add_model();
        store.predict(model, Test, Refit, &[0, 1, 2], &[1.0, 2.0, 3.0]);
        let by = |weights: Option<&str>| Wanted {
            scans: Scans::Joined(Joining {
                by: JoinBy::Metadata(vec!["lot".into(), "site".into()]),
                weights: weights.map(str::to_owned),
                ..Joining::default()
            }),
            ..wanted(Test, None)
        };
        let rows = store.rows(&by(None)).unwrap();
        assert_eq!(rows.names, ["7 / north", "7 / south"]);
        assert_eq!(rows.predicted.values(), [1.5, 3.0]);
        // (1 x 1 + 2 x 3) / 4. The weights do not change the measured value.
        let rows = store.rows(&by(Some("mass"))).unwrap();
        assert_eq!(rows.predicted.values(), [1.75, 3.0]);
        assert_eq!(rows.measured.values(), [2.0, 5.0]);
        let error = store.rows(&by(Some("site"))).unwrap_err().to_string();
        assert!(error.contains("no numbers"), "{error}");
    }

    #[test]
    fn hidden_values_stay_hidden_for_each_target() {
        let mut store = regression(&[1.0, 0.0, 3.0, 30.0]);
        store.several_targets(2);
        store.samples.mask = Some(vec![true, false, true, true].into());
        with_samples(&mut store, &[0, 0], ScanMethod::Mean, None);
        let model = store.add_model();
        store.predict(model, Test, Refit, &[0, 1], &[1.0, 2.0, 3.0, 4.0]);
        let rows = store.rows(&wanted(Test, None)).unwrap();
        assert_eq!(rows.mask, Some(vec![true, false, true, true]));
        assert_eq!(rows.measured.width(), 2);
        // The second target of the sample comes from its only measured scan.
        let rows = store.rows(&by_sample(&store, Test, None)).unwrap();
        assert_eq!(
            (rows.mask, rows.measured.values()),
            (None, &[2.0, 30.0][..])
        );
        assert_eq!(rows.predicted.values(), [2.0, 3.0]);
    }

    #[test]
    fn probabilities_are_averaged_before_the_class_is_chosen() {
        let mut store = classification(&[0.0], &["a", "b", "c"]);
        let model = store.add_model();
        let folds: [(f64, &[u32], &[f64]); 2] =
            [(0.0, &[0, 1], &[0.6, 0.4]), (2.0, &[1, 2], &[0.3, 0.7])];
        for (class, classes, values) in folds {
            let fold = store.add_fold(0, &[]);
            let at = (Test, Predictor::Fold(fold));
            store.predict_classes(model, at, &[0], &[class], (classes, values));
        }
        let rows = store.rows(&wanted(Test, Some(Average))).unwrap();
        let mean = rows.probabilities.unwrap();
        // A class that a fold did not learn has no probability there.
        assert_eq!(*mean.classes, [0, 1, 2]);
        assert_eq!(mean.values.values(), [0.3, 0.35, 0.35]);
        // Equal probabilities give the first class.
        assert_eq!(rows.predicted.values(), [1.0]);
    }

    #[test]
    fn one_column_has_the_probability_of_one_of_two_classes() {
        let mut store = classification(&[0.0, 1.0], &["a", "b"]);
        let model = store.add_model();
        let values: (&[u32], &[f64]) = (&[1], &[0.25, 0.75]);
        store.predict_classes(model, (Test, Refit), &[0, 1], &[0.0, 1.0], values);
        let rows = store.rows(&wanted(Test, None)).unwrap();
        let both = rows.probabilities.unwrap();
        assert_eq!(*both.classes, [0, 1]);
        assert_eq!(both.values.values(), [0.75, 0.25, 0.25, 0.75]);
    }

    #[test]
    fn classes_without_probabilities_vote_and_have_no_outlier() {
        // The scans of `a` are measured 1, 1, 0; those of `b` 2 and 0, whose tie gives 0.
        let mut store = classification(&[1.0, 1.0, 0.0, 2.0, 0.0], &["x", "y", "z"]);
        with_samples(&mut store, &[0, 0, 0, 1, 1], ScanMethod::Mean, Some(0.95));
        let model = store.add_model();
        store.predict(
            model,
            Test,
            Refit,
            &[0, 1, 2, 3, 4],
            &[2.0, 0.0, 2.0, 2.0, 1.0],
        );
        let rows = store.rows(&by_sample(&store, Test, None)).unwrap();
        assert_eq!(rows.measured.values(), [1.0, 0.0]);
        assert_eq!(rows.predicted.values(), [2.0, 1.0]);
        assert_eq!(rows.n_excluded, Some(vec![0, 0]));
        store.run.joins_scans.as_mut().unwrap().method = ScanMethod::Median;
        let median = store.rows(&by_sample(&store, Test, None));
        assert!(matches!(median, Err(Missing::NotJoined(_))));
    }

    #[test]
    fn folds_that_make_their_classes_are_read_with_their_own_measured_values() {
        let mut store = regression(&[1.0, 9.0]);
        store.run.task = Task::Classification;
        let model = store.add_model();
        for (row, class) in [(0, 0.0), (1, 2.0)] {
            let fold = store.add_fold(0, &[row]);
            let one = store.predict(model, Cv, Predictor::Fold(fold), &[row], &[1.0]);
            one.measured = Some(matrix(vec![class], 1));
            store.fitted(model, Some(fold)).classes_id = Some(format!("cuts{fold}"));
        }
        let rows = store.rows(&wanted(Cv, None)).unwrap();
        assert_eq!(rows.measured.values(), [0.0, 2.0]);
        let average = store.rows(&wanted(Cv, Some(Average)));
        assert_eq!(average, Err(Missing::OwnClasses));
    }

    #[derive(Debug)]
    struct File;
    impl PredictionSource for File {
        fn read(&self, number: u32) -> Result<Predicted, String> {
            let values = matrix(vec![f64::from(number)], 1);
            match number {
                0 => Err("the file is cut".into()),
                _ => Ok(Predicted {
                    values,
                    ..Predicted::default()
                }),
            }
        }
    }

    #[test]
    fn predictions_come_from_the_file_or_say_why_they_do_not() {
        let mut store = regression(&[1.0]);
        let model = store.add_model();
        store.predict(model, Test, Refit, &[0], &[1.0]);
        let mut read = |kept| {
            store.evaluations[0].predicted = kept;
            store.source = Some(Arc::new(File));
            store.rows(&wanted(Test, None))
        };
        assert_eq!(read(Kept::InFile(8)).unwrap().predicted.values(), [8.0]);
        let error = read(Kept::InFile(0)).unwrap_err().to_string();
        assert!(error.contains("the file is cut"));
        let dropped = read(Kept::Dropped).unwrap_err();
        assert!(dropped.to_string().contains("keep_predictions"));
    }

    #[test]
    fn the_intervals_of_a_fit_follow_its_rows() {
        let mut store = regression(&[1.0, 2.0]);
        let model = store.add_model();
        let one = store.predict(model, Test, Refit, &[1, 0], &[2.0, 1.0]);
        one.predicted = Kept::Here(Arc::new(Predicted {
            values: matrix(vec![2.0, 1.0], 2),
            probabilities: None,
            intervals: vec![Interval {
                coverage: 0.9,
                lower: matrix(vec![1.5, 0.5], 2),
                upper: matrix(vec![2.5, 1.5], 2),
            }],
        }));
        let rows = store.rows(&wanted(Test, None)).unwrap();
        assert_eq!(rows.intervals[0].lower.values(), [0.5, 1.5]);
        assert_eq!(rows.intervals[0].upper.values(), [1.5, 2.5]);
    }
}
