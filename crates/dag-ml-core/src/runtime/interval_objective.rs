//! The objective of a search over the width or the coverage of the intervals. Each trial has a
//! temporary calibrator: its model predicts the calibration rows, which it never fitted. They give
//! the width of the intervals, and the rows that score the trial measure everything else.
use super::*;
use crate::conformal::aligned::{apply, calibrate_units, evaluate, AlignedMetrics};
use crate::conformal::ConformalMultiTargetPolicy;
use crate::selection::MetricObjective;

/// What a search can measure on the intervals of a trial.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum IntervalMetric {
    #[serde(rename = "conformal_mean_width")]
    MeanWidth,
    #[serde(rename = "conformal_median_width")]
    MedianWidth,
    /// The mean of the width and of the penalty of the missed rows.
    #[serde(
        rename = "conformal_mean_interval_score",
        alias = "conformal_interval_score"
    )]
    MeanIntervalScore,
    #[serde(rename = "conformal_abs_coverage_gap")]
    AbsCoverageGap,
    #[serde(rename = "conformal_missed_rate")]
    MissedRate,
    #[serde(rename = "conformal_observed_coverage")]
    ObservedCoverage,
}

impl IntervalMetric {
    /// The measure `name`, or None when it is a metric of the predictions.
    pub fn named(name: &str) -> Option<Self> {
        serde_json::from_value(name.into()).ok()
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::MeanWidth => "conformal_mean_width",
            Self::MedianWidth => "conformal_median_width",
            Self::MeanIntervalScore => "conformal_mean_interval_score",
            Self::AbsCoverageGap => "conformal_abs_coverage_gap",
            Self::MissedRate => "conformal_missed_rate",
            Self::ObservedCoverage => "conformal_observed_coverage",
        }
    }

    pub fn objective(self) -> MetricObjective {
        match self {
            Self::ObservedCoverage => MetricObjective::Maximize,
            _ => MetricObjective::Minimize,
        }
    }

    /// The width is the same for every row, so the calibration rows give it alone.
    pub fn reads_score_rows(self) -> bool {
        !matches!(self, Self::MeanWidth | Self::MedianWidth)
    }

    /// A calibration gives every trial the asked coverage, so these measures differ between the
    /// trials by the draw of the score rows only.
    pub fn ranks_the_draw(self) -> bool {
        matches!(
            self,
            Self::AbsCoverageGap | Self::MissedRate | Self::ObservedCoverage
        )
    }

    /// None without a bound: the calibration rows are too few for the coverage.
    fn of(self, measured: &AlignedMetrics) -> Option<f64> {
        match self {
            Self::MeanWidth => measured.mean_width,
            Self::MedianWidth => measured.median_width,
            Self::MeanIntervalScore => measured.mean_interval_score,
            Self::AbsCoverageGap => Some(measured.coverage_gap.abs()),
            Self::MissedRate => Some(1.0 - measured.observed_coverage),
            Self::ObservedCoverage => Some(measured.observed_coverage),
        }
    }
}

/// The intervals that score the trials of a search with one fold. The fold validates the
/// calibration rows too, so that each trial predicts them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IntervalObjective {
    pub metric: IntervalMetric,
    pub coverage: f64,
    pub calibration_sample_ids: BTreeSet<SampleId>,
}

impl HostHpoSearchRequest {
    /// The name of the score of a trial.
    pub(super) fn objective_name(&self) -> &str {
        let intervals = self.intervals.as_ref();
        intervals.map_or(&self.metric, |own| own.metric.name())
    }

    /// The direction of a metric of the host is the one that the request says.
    pub(super) fn objective(&self) -> MetricObjective {
        if let Some(own) = &self.intervals {
            return own.metric.objective();
        }
        let known = RegressionMetricKind::from_name(&self.metric);
        let known = known.and_then(RegressionMetricKind::objective);
        known.unwrap_or(self.direction)
    }

    /// The metric of the trials, and what their reports score. The scales of the targets come from
    /// the training rows of `plan`, and every trial has the same ones.
    pub(super) fn scoring(
        &self,
        plan: &ExecutionPlan,
        controllers: &RuntimeControllerRegistry,
        provider: &dyn RuntimeDataProvider,
    ) -> Result<(Criterion, TrainingScoreKinds)> {
        let intervals = self.intervals.is_some();
        let criterion = match intervals {
            true => controllers.metric(&self.metric)?,
            false => controllers.criterion(&SelectionMetric {
                name: self.metric.clone(),
                objective: self.direction,
            })?,
        };
        let mut kinds = TrainingScoreKinds::default().selecting(&criterion);
        if !intervals {
            let producer = self.target_for_plan(plan).unwrap_or(&self.target_node);
            kinds.measure_targets(plan, provider, producer)?;
        }
        Ok((criterion, kinds))
    }

    /// Replace the scores of a finished trial by the measure of its intervals. The other scores
    /// would read the calibration rows.
    pub(super) fn measure_intervals(
        &self,
        plan: &ExecutionPlan,
        context: &mut RunContext,
    ) -> Result<()> {
        let Some(intervals) = &self.intervals else {
            return Ok(());
        };
        let refuse = |detail: &str| {
            let name = intervals.metric.name();
            DagMlError::RuntimeValidation(format!("`{name}`: {detail}"))
        };
        let target = self.target_for_plan(plan)?;
        let folds = plan.fold_set.as_ref();
        let Some([fold]) = folds.map(|set| set.folds.as_slice()) else {
            return Err(refuse(
                "the trials need one fold, with the rows that score them",
            ));
        };
        let validation = PredictionPartition::Validation;
        let mut blocks = context.prediction_store.blocks().iter().filter(|block| {
            block.producer_node == *target
                && block.partition == validation
                && block.fold_id.as_ref() == Some(&fold.fold_id)
        });
        let (Some(block), None) = (blocks.next(), blocks.next()) else {
            return Err(refuse("a trial needs one output of its model"));
        };
        let mut records = context.regression_target_records.iter();
        let truth = records.find(|record| {
            record.producer_node == *target
                && record.partition == validation
                && record.fold_id.as_ref() == Some(&fold.fold_id)
                && record.block.level == PredictionLevel::Sample
        });
        let truth = &truth
            .ok_or_else(|| refuse("the rows have no target"))?
            .block;
        if truth
            .validity_masks
            .iter()
            .flatten()
            .flatten()
            .any(|observed| !observed)
        {
            return Err(refuse("a row has no value for one of the targets"));
        }
        let known = truth.unit_ids.iter().zip(&truth.values);
        let known = known.filter_map(|(unit, values)| match unit {
            PredictionUnitId::Sample(id) => Some((id, values)),
            _ => None,
        });
        let known = known.collect::<BTreeMap<_, _>>();
        // The rows of one group or sample are one unit: they are not independent.
        let groups = &folds.expect("read above").sample_groups;
        let unit = |id: &SampleId| match groups.get(id) {
            Some(group) => group.to_string(),
            None => id.to_string(),
        };
        let (mut calibration, mut scored) = (Rows::default(), Rows::default());
        for (id, point) in block.sample_ids.iter().zip(&block.values) {
            let truth = known.get(id).ok_or_else(|| refuse("a row has no target"))?;
            let part = match intervals.calibration_sample_ids.contains(id) {
                true => &mut calibration,
                false => &mut scored,
            };
            part.units.push(unit(id));
            part.points.push(point.to_vec());
            part.truth.push(truth.to_vec());
        }
        if calibration.units.len() != intervals.calibration_sample_ids.len() {
            return Err(refuse("a trial did not predict every calibration row"));
        }
        let measure = || {
            let calibrated = calibrate_units(
                &calibration.truth,
                &calibration.points,
                &[intervals.coverage],
                ConformalMultiTargetPolicy::JointMax,
                None,
                &calibration.units,
            )?;
            let radius = calibrated.all.radii[0];
            let read = match intervals.metric.reads_score_rows() {
                true => &scored,
                false => &calibration,
            };
            let made = apply(&read.points, intervals.coverage, radius, None)?;
            evaluate(&read.truth, &made)
        };
        let measured = measure().map_err(|error| refuse(&error.to_string()))?;
        let score = intervals.metric.of(&measured);
        let score = score.ok_or_else(|| {
            refuse("the intervals have no bound: give more calibration rows, or a lower coverage")
        })?;
        for report in &mut context.score_collector {
            if report.producer_node == *target && report.partition == validation {
                report.metrics = BTreeMap::from([(intervals.metric.name().to_owned(), score)]);
                report.undefined_metrics.clear();
            }
        }
        Ok(())
    }
}

/// The rows of one part, in one order.
#[derive(Default)]
struct Rows {
    units: Vec<String>,
    points: Vec<Vec<f64>>,
    truth: Vec<Vec<f64>>,
}
