//! The scores of a store: those that the run keeps, and those of a question.
//!
//! - Pooled: all the predicted rows together. A repeated cross-validation has the mean of the
//!   scores of its repetitions. A shuffled or bootstrap split counts each prediction.
//! - Mean, weighted, min, max: of the scores of the folds. The weights are the rows of each fold.
//! - Average, weighted average: the score of the mean prediction of the folds.
use std::collections::BTreeSet;
use std::sync::Arc;

use dag_ml_core::metrics::ScoredRows;
use dag_ml_core::{HostMetric, RegressionMetricKind, Undefined};

use crate::names::ScoreName;
use crate::read::{Cells, Missing, Of, Part, Reader, Scans, Shape, Wanted, Who};
use crate::store::{
    Basis, FitState, KeepPredictions, Kept, Metric, ModelRole, Partition, Predictor, RunStore,
    Score, ScoreKey, Unit,
};

/// A score and the predictions that it reads.
type Measure = (Result<f64, Undefined>, u32);
/// A metric, and one target of the output or all of them together.
type Asked = (Metric, Option<u32>);

/// The metrics that sort the rows. A sealed run has them only when they chose a model, or when
/// its predictions go: a question computes them.
const SORTS: [RegressionMetricKind; 4] = [
    RegressionMetricKind::MedianAe,
    RegressionMetricKind::SpearmanR,
    RegressionMetricKind::Rpiq,
    RegressionMetricKind::RocAuc,
];

impl RunStore {
    /// One score. `only` keeps the lines with these names, after the scans are joined. A score
    /// that the run keeps reads no prediction. For many models, share a
    /// [`reader`](RunStore::reader).
    pub fn score(
        &self,
        wanted: &Wanted,
        basis: Basis,
        metric: &Metric,
        target: Option<u32>,
        only: Option<&BTreeSet<&str>>,
    ) -> Score {
        let question = Question::new(self, wanted, basis, target);
        if only.is_none() {
            if let Some(score) = question.stored(self, metric) {
                return score;
            }
        }
        match self.reader(&wanted.scans) {
            Ok(mut reader) => {
                if let Some(names) = only {
                    reader.keep(names);
                }
                question.compute(&reader, metric)
            }
            Err(missing) => question.score(metric, (Err(why(missing)), 0)),
        }
    }

    /// Order the store, fill `scores` with the metrics of the task, then drop what
    /// `keep_predictions` does not keep. Scores of a metric of the user that are there stay.
    pub fn seal(&mut self) {
        self.seal_with(&[]);
    }

    /// [`seal`](Self::seal), with the scores of these metrics of the user too.
    pub fn seal_with(&mut self, own: &[Arc<dyn HostMetric>]) {
        self.fits
            .sort_by_key(|fit| (fit.model, fit.fold.is_none(), fit.fold));
        self.evaluations
            .sort_by_key(|one| (one.model, one.output, one.partition, one.predictor));
        let mut scores = std::mem::take(&mut self.scores);
        scores.retain(|score| match &score.metric {
            Metric::Native(_) => false,
            Metric::Custom(name) => own.iter().all(|metric| metric.name() != name),
        });
        for unit in [Unit::Scan, Unit::Sample] {
            if unit == Unit::Scan || self.unit() == Unit::Sample {
                // Without the names of the samples, each question says why it has no score.
                if let Ok(mut reader) = self.reader(&self.scans(unit)) {
                    reader.own = own.to_vec();
                    seal_unit(&reader, unit, &mut scores);
                }
            }
        }
        scores.sort_by(|left, right| (left.key, &left.metric).cmp(&(right.key, &right.metric)));
        self.scores = scores;
        self.drop_predictions();
    }

    fn drop_predictions(&mut self) {
        let keep = self.run.keep_predictions;
        if keep == KeepPredictions::All {
            return;
        }
        let mut refitted = vec![false; self.models.len()];
        for fit in &self.fits {
            refitted[fit.model as usize] |= fit.fold.is_none() && fit.state == FitState::Completed;
        }
        for one in &mut self.evaluations {
            let of_fold = matches!(one.predictor, Predictor::Fold(_));
            let learned = one.partition == Partition::Train && of_fold;
            let not_refitted = keep == KeepPredictions::Scores
                && one.predictor != Predictor::External
                && !refitted[one.model as usize];
            if learned || not_refitted {
                one.predicted = Kept::Dropped;
            }
        }
    }

    fn stored(&self, key: ScoreKey, metric: &Metric) -> Option<&Score> {
        let order = |score: &Score| (score.key, &score.metric).cmp(&(key, metric));
        let at = self.scores.binary_search_by(order).ok()?;
        Some(&self.scores[at])
    }

    /// The metrics that chose a model.
    fn criteria(&self) -> Vec<Metric> {
        let Some(selection) = &self.selection else {
            return Vec::new();
        };
        let refits = selection.refits.iter().map(|refit| &refit.selected_by);
        let names = refits.chain([&selection.score]);
        let names = names.filter_map(|name| name.parse::<ScoreName>().ok());
        names.map(|name| name.metric).collect()
    }
}

impl Reader<'_> {
    /// [`RunStore::score`] on the lines that the reader keeps.
    pub fn score(
        &self,
        wanted: &Wanted,
        basis: Basis,
        metric: &Metric,
        target: Option<u32>,
    ) -> Score {
        let question = Question::new(self.store, wanted, basis, target);
        // The metric that a question brings counts, and not a former one of the same name.
        let stored = match (&self.keep[..], &self.own[..]) {
            ([_, ..], _) | (_, [_, ..]) => None,
            _ => question.stored(self.store, metric),
        };
        stored.unwrap_or_else(|| question.compute(self, metric))
    }

    /// The scores of some parts together.
    fn measure(
        &self,
        shape: &Shape<'_>,
        parts: &[&Part],
        asked: &[Asked],
        cells: &mut Cells,
    ) -> Vec<Measure> {
        cells.fill(self, shape, parts);
        let scales = self.store.selection.as_ref();
        let scales = scales.and_then(|selection| selection.scales.as_ref());
        let scales = scales.map(|scales| {
            let of_output = shape.targets.iter().map(|target| scales[*target as usize]);
            of_output.collect::<Vec<_>>()
        });
        let classes = shape.classes;
        let columns = cells.columns.iter().map(|class| f64::from(*class));
        let columns = columns.collect::<Vec<_>>();
        let hides = cells.hides();
        let decisions = ScoredRows {
            truth: &cells.measured,
            mask: hides.then_some(&cells.mask[..]),
            predicted: &cells.predicted,
            width: shape.targets.len(),
            classes: (!shape.learned.is_empty()).then_some(&shape.learned[..]),
            class_labels: None,
            probabilities: &[],
            scales: scales.as_deref(),
        };
        // The probabilities have the classes that the model learned: a class that only the test
        // has is wrong for each decision, and has no probability.
        let distributions = ScoredRows {
            class_labels: Some(&columns[..]),
            probabilities: &cells.probabilities,
            ..decisions
        };
        // The metrics that read probabilities, then the others: one reading of the rows for each.
        let mut made = [Vec::new(), Vec::new()].map(Vec::into_iter);
        for (rows, soft) in [(&decisions, false), (&distributions, true)] {
            let asked = asked.iter().filter_map(|(metric, target)| match metric {
                Metric::Native(kind) if kind.is_regression() == classes.is_none() => {
                    (kind.needs_probabilities() == soft)
                        .then_some((*kind, target.map(|target| target as usize)))
                }
                _ => None,
            });
            let asked = asked.collect::<Vec<_>>();
            if !asked.is_empty() {
                made[usize::from(soft)] = rows.scores(&asked).into_iter();
            }
        }
        let measures = asked.iter().map(|(metric, target)| {
            let count = match target {
                Some(target) => cells.known[*target as usize],
                None => cells.known_any,
            };
            let value = match metric {
                Metric::Native(kind) if kind.is_regression() == classes.is_some() => {
                    let (of, here) = match classes {
                        Some(_) => ("numbers", "classes"),
                        None => ("classes", "numbers"),
                    };
                    let name = kind.name();
                    Err(Undefined(format!(
                        "`{name}` is a metric of {of}, and the model predicts {here}"
                    )))
                }
                Metric::Native(kind) => {
                    let of_kind = &mut made[usize::from(kind.needs_probabilities())];
                    of_kind.next().expect("one score for each question")
                }
                Metric::Custom(name) => match self.own.iter().find(|own| own.name() == name) {
                    Some(own) => {
                        decisions.score_by(own.as_ref(), target.map(|target| target as usize))
                    }
                    None => Err(not_computed(name, classes.is_some())),
                },
            };
            (value, count)
        });
        measures.collect()
    }

    /// The score of the folds together.
    fn pooled(
        &self,
        of: Of,
        shape: &Shape<'_>,
        folds: &[Part],
        asked: &[Asked],
        cells: &mut Cells,
    ) -> Vec<Measure> {
        self.over_repetitions(of, shape, folds, asked.len(), &mut |parts| {
            self.measure(shape, parts, asked, cells)
        })
    }

    /// The mean over the repetitions of the cross-validation of `count` numbers that `measure`
    /// reads in the folds of one.
    fn over_repetitions(
        &self,
        of: Of,
        shape: &Shape<'_>,
        folds: &[Part],
        count: usize,
        measure: &mut dyn FnMut(&[&Part]) -> Vec<Measure>,
    ) -> Vec<Measure> {
        if self.own_classes(of, shape, folds) {
            let why = "each fold learned its own classes, so only the mean of the scores of the \
                       folds has a meaning";
            return vec![(Err(Undefined(why.into())), 0); count];
        }
        let repetitions = self.repetitions(of, shape, folds);
        let (names, mut scores): (Vec<_>, Vec<_>) = repetitions
            .iter()
            .map(|(repetition, parts)| {
                let parts = parts.iter().map(|part| &**part).collect::<Vec<_>>();
                let name = format!("repetition {}", repetition + 1);
                (name, measure(&parts))
            })
            .unzip();
        if scores.len() == 1 {
            return scores.remove(0);
        }
        let reduced = (0..count).map(|at| reduce(&scores, &names, at, Basis::Mean));
        reduced.collect()
    }

    /// The precision, the recall and the F1 of each class of a target of the output, each one with
    /// the rows that it counts: those predicted in the class, or those measured in it. They follow
    /// the rules of [`Basis::Pooled`].
    pub fn class_scores(&self, wanted: &Wanted, target: u32) -> Vec<[Measure; 3]> {
        let question = Question::new(self.store, wanted, Basis::Pooled, Some(target));
        let shape = self.store.shape(wanted.model, wanted.output);
        let Ok(shape) = shape else {
            return Vec::new();
        };
        let declared = &self.store.samples.targets[shape.targets[target as usize] as usize];
        let classes = declared.classes.as_ref().map_or(0, Vec::len);
        let (width, cells) = (shape.targets.len(), &mut Cells::default());
        let mut counted = vec![[0; 3]; classes];
        let mut measure = |parts: &[&Part]| {
            cells.fill(self, &shape, parts);
            // The rows predicted in the class, those measured in it, and those that are both.
            let mut counts = vec![[0_u32; 3]; classes];
            for at in (target as usize..cells.mask.len()).step_by(width) {
                if !cells.mask[at] {
                    continue;
                }
                let (is, said) = (cells.measured[at] as usize, cells.predicted[at] as usize);
                let of_said = counts.get_mut(said);
                of_said.into_iter().for_each(|count| count[0] += 1);
                if let Some([_, real, hits]) = counts.get_mut(is) {
                    *real += 1;
                    *hits += u32::from(is == said);
                }
            }
            let rows = cells.known[target as usize];
            let scores = counts
                .iter()
                .enumerate()
                .flat_map(|(class, [given, real, hits])| {
                    let (all, hits) = (given + real, f64::from(*hits));
                    let share = |part: f64, of: u32, why: &str| match of {
                        0 => Err(Undefined(why.into())),
                        _ => Ok(part / f64::from(of)),
                    };
                    let total = counted[class].iter_mut().zip([given, real, real]);
                    total.for_each(|(total, rows)| *total += rows);
                    [
                        (
                            share(hits, *given, "no sample is predicted in this class"),
                            rows,
                        ),
                        (
                            share(hits, *real, "no sample is measured in this class"),
                            rows,
                        ),
                        (
                            share(
                                2.0 * hits,
                                all,
                                "no sample is measured or predicted in this class",
                            ),
                            rows,
                        ),
                    ]
                });
            scores.collect::<Vec<_>>()
        };
        let scores = question.pooled(self, &shape, 3 * classes, &mut measure);
        let scores = scores.unwrap_or_else(|why| vec![(Err(why), 0); 3 * classes]);
        let scores = scores.chunks(3).zip(counted);
        let scores =
            scores.map(|(scores, counted)| [0, 1, 2].map(|at| (scores[at].0.clone(), counted[at])));
        scores.collect()
    }

    fn fold_names(&self, folds: &[Part]) -> Vec<String> {
        let folds = folds.iter().filter_map(|part| part.fold);
        folds.map(|fold| fold_name(self.store, fold)).collect()
    }
}

/// A question about one score, with its key when the run can keep the answer.
struct Question {
    key: ScoreKey,
    who: Who,
    /// The run keeps the scores of its own units and of the usual predictor.
    is_kept: bool,
}

impl Question {
    fn new(store: &RunStore, wanted: &Wanted, basis: Basis, target: Option<u32>) -> Self {
        let usual = store.who(Of::from(wanted));
        let (basis, fold, who) = match (basis, wanted.predictor) {
            (Basis::Pooled, Some(Predictor::Average)) => (Basis::Average, None, usual),
            (Basis::Pooled, Some(Predictor::WeightedAverage)) => {
                (Basis::WeightedAverage, None, usual)
            }
            (Basis::Pooled, Some(Predictor::Fold(fold))) => {
                (basis, Some(fold), Who::One(Predictor::Fold(fold)))
            }
            (Basis::Pooled, Some(predictor)) => (basis, None, Who::One(predictor)),
            _ => (basis, None, usual),
        };
        let model = store.models.get(wanted.model as usize);
        let output = model.and_then(|model| model.outputs.get(wanted.output as usize));
        let several = output.is_some_and(|output| output.targets.len() > 1);
        let unit = match wanted.scans {
            Scans::Apart => Unit::Scan,
            Scans::Joined(_) => Unit::Sample,
        };
        let of_run = wanted.scans == store.scans(unit);
        Self {
            key: ScoreKey {
                model: wanted.model,
                output: wanted.output,
                partition: wanted.partition,
                basis,
                fold,
                unit,
                // A single target and all of them are the same score, kept once.
                target: target.filter(|_| several),
            },
            who,
            is_kept: of_run && (fold.is_some() || who == usual),
        }
    }

    fn of(&self) -> Of {
        Of {
            model: self.key.model,
            output: self.key.output,
            partition: self.key.partition,
        }
    }

    fn score(&self, metric: &Metric, (value, count): Measure) -> Score {
        Score {
            key: self.key,
            metric: metric.clone(),
            value,
            count,
        }
    }

    /// What to compute for a metric: the mean of several targets comes after the folds, so it
    /// needs the score of each target.
    fn asked(&self, metric: &Metric, width: usize) -> Vec<Asked> {
        let mut asked = vec![(metric.clone(), self.key.target)];
        if self.key.target.is_none() && width > 1 && is_mean(self.key.basis) {
            asked.extend((0..width as u32).map(|target| (metric.clone(), Some(target))));
        }
        asked
    }

    /// The score that the run keeps, or that the kept scores of its folds give.
    fn stored(&self, store: &RunStore, metric: &Metric) -> Option<Score> {
        if !self.is_kept {
            return None;
        }
        if let Some(score) = store.stored(self.key, metric) {
            return Some(score.clone());
        }
        let of = self.of();
        if !of_fold_scores(self.key.basis) || store.missing_folds(of).next().is_some() {
            return None;
        }
        let asked = self.asked(metric, store.shape(of.model, of.output).ok()?.targets.len());
        let (mut names, mut scores) = (Vec::new(), Vec::new());
        for one in &store.evaluations[store.evaluations_of(of)] {
            let Predictor::Fold(fold) = one.predictor else {
                continue;
            };
            let measures = asked.iter().map(|(metric, target)| {
                let key = ScoreKey {
                    basis: Basis::Pooled,
                    fold: Some(fold),
                    target: *target,
                    ..self.key
                };
                let score = store.stored(key, metric)?;
                Some((score.value.clone(), score.count))
            });
            scores.push(measures.collect::<Option<Vec<_>>>()?);
            names.push(fold_name(store, fold));
        }
        if scores.is_empty() {
            return None;
        }
        Some(self.score(
            metric,
            over_folds(&scores, &names, &asked, 0, self.key.basis),
        ))
    }

    fn compute(&self, reader: &Reader<'_>, metric: &Metric) -> Score {
        let measure = self.measure(reader, metric);
        self.score(metric, measure.unwrap_or_else(|why| (Err(why), 0)))
    }

    /// Whether the model has what the question reads.
    fn admit(&self, store: &RunStore) -> Result<(), Undefined> {
        let of = self.of();
        if store.models[of.model as usize].role == ModelRole::Part {
            return Err(Undefined(
                "this part of a model predicts something else than the target".into(),
            ));
        }
        let needs_folds = self.key.basis != Basis::Pooled || self.who == Who::Folds;
        if needs_folds {
            if let Some((_, why)) = store.missing_folds(of).next() {
                return Err(Undefined(why));
            }
        }
        Ok(())
    }

    /// `count` numbers that `measure` reads in the predictions together.
    fn pooled(
        &self,
        reader: &Reader<'_>,
        shape: &Shape<'_>,
        count: usize,
        measure: &mut dyn FnMut(&[&Part]) -> Vec<Measure>,
    ) -> Result<Vec<Measure>, Undefined> {
        self.admit(reader.store)?;
        let of = self.of();
        if let Who::One(predictor) = self.who {
            let part = reader.one(of, shape, predictor).map_err(why)?;
            return Ok(measure(&[&part]));
        }
        let folds = reader.folds(of).map_err(why)?;
        Ok(reader.over_repetitions(of, shape, &folds, count, measure))
    }

    fn measure(&self, reader: &Reader<'_>, metric: &Metric) -> Result<Measure, Undefined> {
        let (store, of, key) = (reader.store, self.of(), self.key);
        let shape = store.shape(of.model, of.output).map_err(why)?;
        let asked = self.asked(metric, shape.targets.len());
        let cells = &mut Cells::default();
        if key.basis == Basis::Pooled {
            let scores = self.pooled(reader, &shape, asked.len(), &mut |parts| {
                reader.measure(&shape, parts, &asked, cells)
            });
            return Ok(scores?.remove(0));
        }
        self.admit(store)?;
        let folds = reader.folds(of).map_err(why)?;
        Ok(match key.basis {
            Basis::Pooled => unreachable!("it has its own rule"),
            Basis::Average | Basis::WeightedAverage => {
                let weighted = key.basis == Basis::WeightedAverage;
                let part = reader.average(of, &shape, &folds, weighted).map_err(why)?;
                reader.measure(&shape, &[&part], &asked, cells).remove(0)
            }
            Basis::Mean | Basis::Weighted | Basis::Min | Basis::Max => {
                let scores = folds.iter();
                let scores = scores.map(|part| reader.measure(&shape, &[part], &asked, cells));
                let scores = scores.collect::<Vec<_>>();
                let names = reader.fold_names(&folds);
                over_folds(&scores, &names, &asked, 0, key.basis)
            }
        })
    }
}

fn why(missing: Missing) -> Undefined {
    Undefined(missing.to_string())
}

fn fold_name(store: &RunStore, fold: u32) -> String {
    format!("the fold `{}`", store.folds[fold as usize].name)
}

fn not_computed(name: &str, classification: bool) -> Undefined {
    let known = RegressionMetricKind::for_task(classification).map(RegressionMetricKind::name);
    let known = known.collect::<Vec<_>>().join("`, `");
    Undefined(format!(
        "the run has no score `{name}`. The score of a function of yours needs this function. The \
         metrics are `{known}`"
    ))
}

fn of_fold_scores(basis: Basis) -> bool {
    is_mean(basis) || matches!(basis, Basis::Min | Basis::Max)
}

fn is_mean(basis: Basis) -> bool {
    matches!(basis, Basis::Mean | Basis::Weighted)
}

/// One number from the scores `at` a place of several folds or repetitions. One without a
/// measured row does not count. One with rows and without a score leaves no number.
fn reduce(scores: &[Vec<Measure>], names: &[String], at: usize, basis: Basis) -> Measure {
    let count = scores.iter().map(|scores| scores[at].1).sum();
    let mut counted = Vec::with_capacity(scores.len());
    for (scores, name) in scores.iter().zip(names) {
        match &scores[at] {
            (_, 0) => {}
            (Ok(score), rows) => counted.push((*score, f64::from(*rows))),
            (Err(Undefined(why)), _) => return (Err(Undefined(format!("{name}: {why}"))), count),
        }
    }
    if counted.is_empty() {
        // All of them say the same thing: nothing is measured.
        let first = scores.first().map(|scores| scores[at].0.clone());
        let first = first.filter(Result::is_err);
        return (
            first.unwrap_or_else(|| Err(Undefined("no row has a measured value".into()))),
            count,
        );
    }
    let values = counted.iter().map(|(score, _)| *score);
    let value = match basis {
        Basis::Weighted => {
            let rows = counted.iter().map(|(_, rows)| rows).sum::<f64>();
            counted
                .iter()
                .map(|(score, rows)| score * rows)
                .sum::<f64>()
                / rows
        }
        Basis::Min => values.fold(f64::INFINITY, f64::min),
        Basis::Max => values.fold(f64::NEG_INFINITY, f64::max),
        _ => values.sum::<f64>() / counted.len() as f64,
    };
    (Ok(value), count)
}

/// [`reduce`] over the folds. The mean of several targets is taken last, because a fold can miss
/// the values of one of them: `asked` then holds each target too.
fn over_folds(
    scores: &[Vec<Measure>],
    names: &[String],
    asked: &[Asked],
    at: usize,
    basis: Basis,
) -> Measure {
    let (metric, target) = &asked[at];
    let of_targets = asked.iter().enumerate();
    let of_targets = of_targets.filter(|(_, one)| one.0 == *metric && one.1.is_some());
    let of_targets = of_targets.map(|(at, _)| at).collect::<Vec<_>>();
    if target.is_some() || of_targets.is_empty() || !is_mean(basis) {
        return reduce(scores, names, at, basis);
    }
    let count = scores.iter().map(|scores| scores[at].1).sum();
    let mut sum = 0.0;
    for (target, at) in of_targets.iter().enumerate() {
        match reduce(scores, names, *at, basis).0 {
            Ok(score) => sum += score,
            Err(Undefined(why)) => {
                let why = format!("target {}: {why}", target + 1);
                return (Err(Undefined(why)), count);
            }
        }
    }
    (Ok(sum / of_targets.len() as f64), count)
}

/// The scores of every model for one unit: of each fold, pooled, the mean of the folds, and of
/// the mean predictions. The scores of the folds give the others without a prediction.
fn seal_unit(reader: &Reader<'_>, unit: Unit, scores: &mut Vec<Score>) {
    let store = reader.store;
    let all = store.run.keep_predictions == KeepPredictions::Scores;
    let criteria = store.criteria();
    let has_scales = (store.selection.as_ref()).is_some_and(|one| one.scales.is_some());
    let cells = &mut Cells::default();
    for (model, described) in store.models.iter().enumerate() {
        if described.role == ModelRole::Part {
            continue;
        }
        for output in 0..described.outputs.len() {
            let (model, output) = (model as u32, output as u32);
            let Ok(shape) = store.shape(model, output) else {
                continue;
            };
            let width = shape.targets.len();
            let metrics = RegressionMetricKind::for_task(shape.classes.is_some())
                .filter(|kind| *kind != RegressionMetricKind::RmseScaled || width > 1 && has_scales)
                .map(|kind| (kind, Metric::Native(kind)))
                .filter(|(kind, metric)| all || !SORTS.contains(kind) || criteria.contains(metric))
                .map(|(_, metric)| metric)
                .chain(
                    reader
                        .own
                        .iter()
                        .map(|own| Metric::Custom(own.name().into())),
                );
            let each = (width > 1).then_some(0..width as u32);
            let asked = metrics.flat_map(|metric| {
                let each = each.clone().into_iter().flatten().map(Some);
                let targets = std::iter::once(None).chain(each);
                targets.map(move |target| (metric.clone(), target))
            });
            let asked = asked.collect::<Vec<Asked>>();
            for partition in [
                Partition::Cv,
                Partition::Validation,
                Partition::Test,
                Partition::Train,
                Partition::New,
            ] {
                let of = Of {
                    model,
                    output,
                    partition,
                };
                let mut push = |basis, fold, measures: Vec<Measure>| {
                    for ((metric, target), (value, count)) in asked.iter().zip(measures) {
                        scores.push(Score {
                            key: ScoreKey {
                                model,
                                output,
                                partition,
                                basis,
                                fold,
                                unit,
                                target: *target,
                            },
                            metric: metric.clone(),
                            value,
                            count,
                        });
                    }
                };
                seal_partition(reader, of, &shape, &asked, all, cells, &mut push);
            }
        }
    }
}

fn seal_partition(
    reader: &Reader<'_>,
    of: Of,
    shape: &Shape<'_>,
    asked: &[Asked],
    all: bool,
    cells: &mut Cells,
    push: &mut dyn FnMut(Basis, Option<u32>, Vec<Measure>),
) {
    let store = reader.store;
    if store.evaluations_of(of).is_empty() {
        return;
    }
    let who = store.who(of);
    if let Who::One(predictor) = who {
        if let Ok(part) = reader.one(of, shape, predictor) {
            push(
                Basis::Pooled,
                None,
                reader.measure(shape, &[&part], asked, cells),
            );
        }
    }
    let Ok(folds) = reader.folds(of) else {
        return;
    };
    let by_fold = folds.iter();
    let by_fold = by_fold.map(|part| reader.measure(shape, &[part], asked, cells));
    let by_fold = by_fold.collect::<Vec<_>>();
    let names = reader.fold_names(&folds);
    if let Some((_, why)) = store.missing_folds(of).next() {
        // The model has no score, and its folds keep theirs.
        let none = vec![(Err(Undefined(why)), 0); asked.len()];
        push(Basis::Pooled, None, none.clone());
        push(Basis::Mean, None, none);
    } else {
        if who == Who::Folds {
            let pooled = match &by_fold[..] {
                [one] => one.clone(),
                _ => reader.pooled(of, shape, &folds, asked, cells),
            };
            push(Basis::Pooled, None, pooled);
        }
        let means = 0..asked.len();
        let means = means.map(|at| over_folds(&by_fold, &names, asked, at, Basis::Mean));
        push(Basis::Mean, None, means.collect());
        // The mean prediction of a plain cross-validation is its prediction.
        let parts = folds.iter().collect::<Vec<_>>();
        if all || who != Who::Folds || reader.is_repeated(&parts) {
            for (basis, weighted) in [(Basis::Average, false), (Basis::WeightedAverage, true)] {
                if let Ok(part) = reader.average(of, shape, &folds, weighted) {
                    push(basis, None, reader.measure(shape, &[&part], asked, cells));
                }
            }
        }
    }
    for (part, scores) in folds.iter().zip(by_fold) {
        push(Basis::Pooled, part.fold, scores);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::synthetic::{classification, labels, regression, Maker};
    use crate::store::Partition::{Cv, Test, Train};
    use crate::store::{RowRole, ScanMethod, ScanRule, Selection};
    use dag_ml_core::RegressionMetricKind::{
        Accuracy, LogLoss, Mae, MedianAe, Rmse, RmseScaled, Rpiq, Specificity, R2,
    };

    fn of(model: u32, partition: Partition) -> Wanted {
        Wanted {
            model,
            partition,
            ..Wanted::default()
        }
    }

    fn ask(
        store: &RunStore,
        wanted: &Wanted,
        basis: Basis,
        kind: RegressionMetricKind,
    ) -> Result<f64, String> {
        let score = store.score(wanted, basis, &Metric::Native(kind), None, None);
        score.value.map_err(|Undefined(why)| why)
    }

    fn near(score: Result<f64, String>, expected: f64) {
        let score = score.unwrap();
        assert!(
            (score - expected).abs() < 1e-12,
            "{score} is not {expected}"
        );
    }

    /// The error is 1 on the 90 rows of a fold and 5 on the 10 rows of the other one.
    fn two_folds() -> RunStore {
        let mut store = regression(&(0..100).map(f64::from).collect::<Vec<_>>());
        let model = store.add_model();
        for (rows, error) in [(0..90, 1.0), (90..100, 5.0)] {
            let rows = rows.collect::<Vec<u32>>();
            let fold = store.add_fold(0, &rows);
            let values = rows.iter().map(|row| f64::from(*row) + error);
            let values = values.collect::<Vec<_>>();
            store.predict(model, Cv, Predictor::Fold(fold), &rows, &values);
        }
        store
    }

    #[test]
    fn the_error_of_all_rows_is_not_the_mean_of_the_folds() {
        let mut store = two_folds();
        for sealed in [false, true] {
            if sealed {
                store.seal();
                // What the folds give needs no prediction.
                store
                    .evaluations
                    .iter_mut()
                    .for_each(|one| one.predicted = Kept::Dropped);
            }
            let score = |basis| ask(&store, &of(0, Cv), basis, Rmse);
            near(score(Basis::Pooled), 3.4_f64.sqrt());
            near(score(Basis::Mean), 3.0);
            near(score(Basis::Weighted), 1.4);
            near(score(Basis::Min), 1.0);
            near(score(Basis::Max), 5.0);
        }
        let rmse = Metric::Native(Rmse);
        let counted = store.score(&of(0, Cv), Basis::Mean, &rmse, None, None);
        assert_eq!(counted.count, 100);
        let fold = Wanted {
            predictor: Some(Predictor::Fold(1)),
            ..of(0, Cv)
        };
        let fold = store.score(&fold, Basis::Pooled, &rmse, None, None);
        assert_eq!((fold.key.fold, fold.count), (Some(1), 10));
        near(fold.value.map_err(|why| why.0), 5.0);
    }

    #[test]
    fn some_rows_alone_have_their_own_scores() {
        let mut store = two_folds();
        store.seal();
        let only = BTreeSet::from(["r0", "r90", "r91"]);
        let score = |basis| {
            let rmse = Metric::Native(Rmse);
            store.score(&of(0, Cv), basis, &rmse, None, Some(&only))
        };
        assert_eq!(score(Basis::Pooled).count, 3);
        near(
            score(Basis::Pooled).value.map_err(|why| why.0),
            17_f64.sqrt(),
        );
        near(score(Basis::Mean).value.map_err(|why| why.0), 3.0);
        // A fold without one of these rows does not count.
        let only = BTreeSet::from(["r90"]);
        let rmse = Metric::Native(Rmse);
        let one = store.score(&of(0, Cv), Basis::Mean, &rmse, None, Some(&only));
        assert_eq!((one.value, one.count), (Ok(5.0), 1));
    }

    /// The training rows have two classes. The third one is in the test only.
    #[test]
    fn a_class_of_the_test_alone_changes_no_score_of_the_cross_validation() {
        let mut store = classification(&[0.0, 0.0, 1.0, 1.0, 2.0], &["no", "yes", "maybe"]);
        store.samples.role[4] = RowRole::Test;
        let fold = store.add_fold(0, &[0, 1, 2, 3]);
        for answers in [[0.0; 4], [0.0, 1.0, 1.0, 1.0]] {
            let model = store.add_model();
            store.predict(model, Cv, Predictor::Fold(fold), &[0, 1, 2, 3], &answers);
            store.predict(model, Test, Predictor::Refit, &[4], &[1.0]);
        }
        let score =
            |model, partition, kind| ask(&store, &of(model, partition), Basis::Pooled, kind);
        // With the third class, they would be 0.5 and 0.75: the other model would win.
        near(score(0, Cv, Specificity), 1.0);
        near(score(1, Cv, Specificity), 0.5);
        near(score(0, Test, Accuracy), 0.0);
        assert!(score(0, Test, Specificity)
            .unwrap_err()
            .contains("negative class"));
    }

    /// One column is the probability of the second of the two classes of the training rows.
    #[test]
    fn one_probability_stands_for_two_classes_beside_a_class_of_the_test() {
        let mut store = classification(&[0.0, 1.0, 2.0], &["no", "yes", "maybe"]);
        store.samples.role[2] = RowRole::Test;
        let fold = store.add_fold(0, &[0, 1]);
        let model = store.add_model();
        let at = (Cv, Predictor::Fold(fold));
        store.predict_classes(model, at, &[0, 1], &[0.0, 1.0], (&[1], &[0.2, 0.9]));
        let loss = -(0.8_f64.ln() + 0.9_f64.ln()) / 2.0;
        near(ask(&store, &of(0, Cv), Basis::Pooled, LogLoss), loss);
    }

    /// The measured classes are A, B, B. The first repetition is exact, the second one says A.
    #[test]
    fn the_scores_of_a_class_are_the_mean_of_the_repetitions() {
        let mut store = classification(&[0.0, 1.0, 1.0], &["A", "B"]);
        let model = store.add_model();
        for (repetition, answers) in [[0.0, 1.0, 1.0], [0.0; 3]].iter().enumerate() {
            let fold = store.add_fold(repetition as u32, &[0, 1, 2]);
            store.predict(model, Cv, Predictor::Fold(fold), &[0, 1, 2], answers);
        }
        let reader = store.reader(&Scans::Apart).unwrap();
        let [[precision, recall, f1], [none, half, mean]] = &reader.class_scores(&of(0, Cv), 0)[..]
        else {
            panic!("two classes")
        };
        // The rows of the two repetitions together have a precision of 2 / 4.
        near(
            precision.0.clone().map_err(|why| why.0),
            (1.0 + 1.0 / 3.0) / 2.0,
        );
        near(recall.0.clone().map_err(|why| why.0), 1.0);
        near(f1.0.clone().map_err(|why| why.0), (1.0 + 0.5) / 2.0);
        assert_eq!((precision.1, recall.1, f1.1), (4, 2, 2));
        // The second repetition predicts no B: it has no precision of this class to count.
        let why = &none.0.as_ref().unwrap_err().0;
        assert!(
            why.starts_with("repetition 2: no sample is predicted"),
            "{why}"
        );
        near(half.0.clone().map_err(|why| why.0), 0.5);
        near(mean.0.clone().map_err(|why| why.0), 0.5);

        // A model without all its folds has no score of a class either.
        store.evaluations.pop();
        store.fitted(model, Some(1)).state = FitState::Failed("singular".into());
        let reader = store.reader(&Scans::Apart).unwrap();
        let scores = reader.class_scores(&of(0, Cv), 0);
        assert!(scores[0][1].0.as_ref().unwrap_err().0.contains("singular"));
    }

    /// The errors of the first model are (0, 10) on a fold and (10, 0) on the other one. The worst
    /// fold has the error 5, and the same is true when each target keeps its own rows.
    #[test]
    fn targets_with_their_own_rows_are_joined_as_in_the_usual_score() {
        let mut store = regression(&[0.0; 6]);
        store.several_targets(2);
        let model = store.add_model();
        for (row, answers) in [(0, [0.0, 10.0]), (1, [10.0, 0.0])] {
            let fold = store.add_fold(0, &[row]);
            store.predict(model, Cv, Predictor::Fold(fold), &[row], &answers);
        }
        let usual = |basis| ask(&store, &of(0, Cv), basis, Rmse);
        near(usual(Basis::Max), 5.0);
        let mut reader = store.reader(&Scans::Apart).unwrap();
        reader.keep_for(Some(0), &BTreeSet::from(["r0", "r1"]));
        reader.keep_for(Some(1), &BTreeSet::from(["r0", "r1", "r2"]));
        let rmse = Metric::Native(Rmse);
        for basis in [Basis::Max, Basis::Min, Basis::Mean, Basis::Pooled] {
            let score = reader.score(&of(0, Cv), basis, &rmse, None);
            near(score.value.map_err(|why| why.0), usual(basis).unwrap());
        }
        // The second target alone loses a row.
        let mut reader = store.reader(&Scans::Apart).unwrap();
        reader.keep_for(Some(1), &BTreeSet::from(["r1"]));
        let score = |target| reader.score(&of(0, Cv), Basis::Pooled, &rmse, target);
        near(score(Some(0)).value.map_err(|why| why.0), 50_f64.sqrt());
        assert_eq!((score(Some(1)).value, score(Some(1)).count), (Ok(0.0), 1));
    }

    #[test]
    fn a_repeated_cross_validation_has_the_mean_of_its_repetitions() {
        let mut store = regression(&[0.0, 0.0]);
        let model = store.add_model();
        // The errors are 1 in the first repetition and -3 in the second one.
        for (repetition, error) in [(0, 1.0), (1, -3.0)] {
            for row in [0, 1] {
                let fold = store.add_fold(repetition, &[row]);
                store.predict(model, Cv, Predictor::Fold(fold), &[row], &[error]);
            }
        }
        store.seal();
        near(ask(&store, &of(0, Cv), Basis::Pooled, Rmse), 2.0);
        // The mean prediction of each row is -1.
        near(ask(&store, &of(0, Cv), Basis::Average, Rmse), 1.0);
        let average = Wanted {
            predictor: Some(Predictor::Average),
            ..of(0, Cv)
        };
        near(ask(&store, &average, Basis::Pooled, Rmse), 1.0);
        let weighted = ask(&store, &of(0, Cv), Basis::WeightedAverage, Rmse);
        assert!(weighted.unwrap_err().contains("no weights"));
        // The same folds as random splits: the four predictions count together.
        store
            .folds
            .iter_mut()
            .for_each(|fold| fold.cv_repetition = 0);
        store.seal();
        near(ask(&store, &of(0, Cv), Basis::Pooled, Rmse), 5_f64.sqrt());
        let rmse = Metric::Native(Rmse);
        let score = store.score(&of(0, Cv), Basis::Pooled, &rmse, None, None);
        assert_eq!(score.count, 4);
    }

    #[test]
    fn the_mean_prediction_can_be_worse_than_the_mean_score() {
        let mut store = classification(&[1.0], &["a", "b"]);
        let model = store.add_model();
        for (repetition, second) in [0.51, 0.51, 0.0].into_iter().enumerate() {
            let fold = store.add_fold(repetition as u32, &[0]);
            let class = f64::from(u8::from(second > 0.5));
            let both = [1.0 - second, second];
            let at = (Cv, Predictor::Fold(fold));
            store.predict_classes(model, at, &[0], &[class], (&[0, 1], &both));
        }
        near(ask(&store, &of(0, Cv), Basis::Pooled, Accuracy), 2.0 / 3.0);
        near(ask(&store, &of(0, Cv), Basis::Average, Accuracy), 0.0);
    }

    #[test]
    fn a_missing_fold_leaves_the_model_without_a_score() {
        let mut store = two_folds();
        let model = store.add_model();
        store.predict(model, Cv, Predictor::Fold(0), &[0], &[2.0]);
        store.fitted(model, Some(1)).state = FitState::Failed("singular".into());
        store.seal();
        for basis in [Basis::Pooled, Basis::Mean, Basis::Max, Basis::Average] {
            let why = ask(&store, &of(model, Cv), basis, Rmse).unwrap_err();
            assert_eq!(why, "the fold `fold1` failed: singular");
        }
        let fold = Wanted {
            predictor: Some(Predictor::Fold(0)),
            ..of(model, Cv)
        };
        near(ask(&store, &fold, Basis::Pooled, Rmse), 2.0);
    }

    #[test]
    fn several_targets_have_the_mean_of_their_scores() {
        // The errors of the targets are (0, 10) for a model and (6, 6) for the other one.
        let mut store = regression(&[0.0; 4]);
        store.several_targets(2);
        for values in [[0.0, 10.0, 0.0, 10.0], [6.0, 6.0, 6.0, 6.0]] {
            let model = store.add_model();
            store.predict(model, Test, Predictor::Refit, &[0, 1], &values);
        }
        store.selection = Some(Selection {
            scales: Some(vec![1.0, 10.0]),
            ..Selection::default()
        });
        store.seal();
        near(ask(&store, &of(0, Test), Basis::Pooled, Rmse), 5.0);
        near(ask(&store, &of(1, Test), Basis::Pooled, Rmse), 6.0);
        near(ask(&store, &of(0, Test), Basis::Pooled, RmseScaled), 0.5);
        near(ask(&store, &of(1, Test), Basis::Pooled, RmseScaled), 3.3);
        let rmse = Metric::Native(Rmse);
        let second = store.score(&of(0, Test), Basis::Pooled, &rmse, Some(1), None);
        assert_eq!((second.value, second.key.target), (Ok(10.0), Some(1)));
    }

    #[test]
    fn the_targets_are_joined_after_the_folds() {
        // The second target is measured in the rows 2 and 3 alone, which are the second fold.
        let mut store = regression(&[0.0; 8]);
        store.several_targets(2);
        let mask = [true, false, true, false, true, true, true, true];
        store.samples.mask = Some(mask.into());
        let model = store.add_model();
        for (rows, errors) in [([0, 1], [1.0, 9.0]), ([2, 3], [3.0, 4.0])] {
            let fold = store.add_fold(0, &rows);
            let values = [errors, errors].concat();
            store.predict(model, Cv, Predictor::Fold(fold), &rows, &values);
        }
        store.seal();
        // The first target has (1 + 3) / 2 and the second one 4.
        near(ask(&store, &of(0, Cv), Basis::Mean, Mae), 3.0);
        near(ask(&store, &of(0, Cv), Basis::Weighted, Mae), 3.0);
        near(ask(&store, &of(0, Cv), Basis::Pooled, Mae), 3.0);
        let mae = Metric::Native(Mae);
        let second = store.score(&of(0, Cv), Basis::Mean, &mae, Some(1), None);
        assert_eq!((second.value, second.count), (Ok(4.0), 2));
    }

    #[test]
    fn a_fold_without_a_value_prevents_the_mean_and_not_the_pooled_score() {
        // Each fold has one row, whose R2 is not defined.
        let mut store = regression(&[0.0, 2.0]);
        let model = store.add_model();
        for row in [0, 1] {
            let fold = store.add_fold(0, &[row]);
            store.predict(model, Cv, Predictor::Fold(fold), &[row], &[1.0]);
        }
        store.seal();
        // Residual squares 1 + 1 over total squares 1 + 1.
        near(ask(&store, &of(0, Cv), Basis::Pooled, R2), 0.0);
        let why = ask(&store, &of(0, Cv), Basis::Mean, R2).unwrap_err();
        assert!(why.starts_with("the fold `fold0`: "), "{why}");
    }

    #[test]
    fn folds_with_their_own_classes_have_a_mean_and_no_pooled_score() {
        let mut store = classification(&[0.0, 1.0], &["a", "b"]);
        let model = store.add_model();
        for (row, class) in [(0, 0.0), (1, 0.0)] {
            let fold = store.add_fold(0, &[row]);
            store.predict(model, Cv, Predictor::Fold(fold), &[row], &[class]);
            store.fitted(model, Some(fold)).classes_id = Some(format!("cuts{fold}"));
        }
        store.seal();
        near(ask(&store, &of(0, Cv), Basis::Mean, Accuracy), 0.5);
        let why = ask(&store, &of(0, Cv), Basis::Pooled, Accuracy).unwrap_err();
        assert!(why.contains("its own classes"));
    }

    #[test]
    fn a_class_that_only_the_test_has_is_wrong_and_has_no_loss() {
        let mut store = classification(&[0.0, 2.0], &["a", "b", "c"]);
        let model = store.add_model();
        let given: (&[u32], &[f64]) = (&[0, 1], &[0.9, 0.1, 0.2, 0.8]);
        store.predict_classes(model, (Test, Predictor::Refit), &[0, 1], &[0.0, 1.0], given);
        near(ask(&store, &of(0, Test), Basis::Pooled, Accuracy), 0.5);
        assert!(ask(&store, &of(0, Test), Basis::Pooled, LogLoss).is_err());
        // Numbers and classes have their own metrics.
        let why = ask(&store, &of(0, Test), Basis::Pooled, Rmse).unwrap_err();
        assert!(why.contains("metric of numbers"));
    }

    #[test]
    fn scans_and_samples_have_their_scores() {
        // Two scans of `a`, with errors 1 and -1, and one of `b`, with the error 2.
        let mut store = regression(&[5.0, 5.0, 7.0]);
        store.samples.sample = Some(labels(&["a", "b"], &[0, 0, 1]));
        store.run.joins_scans = Some(ScanRule {
            by: "sample".into(),
            method: ScanMethod::Mean,
            outlier_level: None,
        });
        let model = store.add_model();
        store.predict(model, Test, Predictor::Refit, &[0, 1, 2], &[6.0, 4.0, 9.0]);
        store.seal();
        near(ask(&store, &of(0, Test), Basis::Pooled, Rmse), 2_f64.sqrt());
        let samples = Wanted {
            scans: store.scans(Unit::Sample),
            ..of(0, Test)
        };
        near(ask(&store, &samples, Basis::Pooled, Rmse), 2_f64.sqrt());
        near(ask(&store, &samples, Basis::Pooled, Mae), 1.0);
        near(ask(&store, &of(0, Test), Basis::Pooled, Mae), 4.0 / 3.0);
        let only = BTreeSet::from(["a"]);
        let mae = Metric::Native(Mae);
        let a = store.score(&samples, Basis::Pooled, &mae, None, Some(&only));
        assert_eq!((a.value, a.count, a.key.unit), (Ok(0.0), 1, Unit::Sample));
    }

    /// A model with the predictions of a fold and of a refit, and another one without a refit.
    fn kept(keep: KeepPredictions) -> RunStore {
        let mut store = regression(&[1.0, 2.0, 4.0]);
        store.run.keep_predictions = keep;
        let fold = store.add_fold(0, &[0, 1]);
        for _ in 0..2 {
            let model = store.add_model();
            let by_fold = Predictor::Fold(fold);
            store.predict(model, Cv, by_fold, &[0, 1], &[2.0, 4.0]);
            store.predict(model, Train, by_fold, &[2], &[4.5]);
            store.predict(model, Test, by_fold, &[2], &[4.25]);
        }
        store.predict(0, Train, Predictor::Refit, &[0, 1, 2], &[1.0, 2.0, 4.5]);
        store.seal();
        store
    }

    #[test]
    fn a_sealed_run_drops_what_it_does_not_keep_after_scoring_it() {
        let has = |store: &RunStore, model, partition, predictor| {
            let mut found = store.evaluations.iter();
            let found = found.find(|one| {
                (one.model, one.partition, one.predictor) == (model, partition, predictor)
            });
            found.unwrap().predicted != Kept::Dropped
        };
        let fold = Predictor::Fold(0);
        let all = kept(KeepPredictions::All);
        assert!(has(&all, 1, Train, fold) && has(&all, 1, Cv, fold));
        let default = kept(KeepPredictions::Default);
        assert!(!has(&default, 0, Train, fold) && has(&default, 1, Cv, fold));
        assert!(has(&default, 0, Train, Predictor::Refit));
        let scores = kept(KeepPredictions::Scores);
        assert!(has(&scores, 0, Cv, fold) && has(&scores, 0, Train, Predictor::Refit));
        assert!(!has(&scores, 1, Cv, fold) && !has(&scores, 1, Test, fold));

        // Errors 1 and 2 in the fold, so the median is 1.5.
        for store in [&all, &default, &scores] {
            let fold = Wanted {
                predictor: Some(fold),
                ..of(1, Train)
            };
            near(ask(store, &fold, Basis::Pooled, Mae), 0.5);
            near(ask(store, &of(1, Cv), Basis::Pooled, MedianAe), 1.5);
            near(ask(store, &of(1, Cv), Basis::Max, MedianAe), 1.5);
            near(ask(store, &of(1, Test), Basis::Average, Mae), 0.25);
        }
        // Without its predictions, a model has no score on other rows.
        let only = BTreeSet::from(["r0"]);
        let mae = Metric::Native(Mae);
        let score = scores.score(&of(1, Cv), Basis::Pooled, &mae, None, Some(&only));
        assert!(score.value.unwrap_err().0.contains("keep_predictions"));
    }

    #[test]
    fn the_scores_that_sort_are_kept_when_they_choose() {
        let mut store = two_folds();
        store.seal();
        let has = |store: &RunStore, kind| {
            let mut scores = store.scores.iter();
            scores.any(|score| score.metric == Metric::Native(kind))
        };
        assert!(has(&store, Rmse) && !has(&store, Rpiq) && !has(&store, MedianAe));
        // The quartiles of 0 to 99 are 24.75 and 74.25.
        let expected = 49.5 / 3.4_f64.sqrt();
        near(ask(&store, &of(0, Cv), Basis::Pooled, Rpiq), expected);
        store.selection = Some(Selection {
            score: "cv_mean.rpiq".into(),
            ..Selection::default()
        });
        store.seal();
        assert!(has(&store, Rpiq) && !has(&store, MedianAe));
        near(ask(&store, &of(0, Cv), Basis::Pooled, Rpiq), expected);
    }

    #[test]
    fn a_score_of_the_user_stays_and_cannot_be_invented() {
        let mut store = two_folds();
        let wanted = of(0, Cv);
        let mine = Metric::Custom("my_error".into());
        let none = store.score(&wanted, Basis::Pooled, &mine, None, None);
        assert!(none.value.as_ref().unwrap_err().0.contains("`rmse`"));
        store.scores = vec![Score {
            value: Ok(8.0),
            ..none
        }];
        store.seal();
        store.seal();
        let kept = store.score(&wanted, Basis::Pooled, &mine, None, None);
        assert_eq!(kept.value, Ok(8.0));
    }

    #[test]
    fn a_part_of_a_model_has_no_score() {
        let mut store = two_folds();
        store.models[0].role = ModelRole::Part;
        store.seal();
        assert!(store.scores.is_empty());
        let why = ask(&store, &of(0, Cv), Basis::Pooled, Rmse).unwrap_err();
        assert!(why.contains("something else"));
    }
}
