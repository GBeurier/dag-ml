//! What ranks the models: a metric of this crate, or one that the host gives.
use std::fmt;
use std::sync::Arc;

use super::{RegressionMetricKind, ScoredRows, Undefined};
use crate::error::{DagMlError, Result};
use crate::selection::{MetricObjective, SelectionMetric};
use crate::training::PredictionKind;

/// A metric of the host. A recipe names it where it names a metric of this crate, with its
/// direction. Register it beside the controllers:
/// [`RuntimeControllerRegistry::register_metric`](crate::RuntimeControllerRegistry::register_metric).
pub trait HostMetric: Send + Sync {
    /// Its name in the recipe and in the results.
    fn name(&self) -> &str;
    fn objective(&self) -> MetricObjective;
    /// `measured` and `predicted` have `width` targets in each row, and every value is measured.
    /// An error, or a value that is not a finite number, leaves the rows without a score.
    fn score(
        &self,
        measured: &[f64],
        predicted: &[f64],
        width: usize,
    ) -> std::result::Result<f64, String>;
}

impl fmt::Debug for dyn HostMetric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The metric that ranks models.
#[derive(Clone, Debug)]
pub enum Criterion {
    Native(RegressionMetricKind),
    Host(Arc<dyn HostMetric>),
}

/// A name has one meaning in a run.
impl PartialEq for Criterion {
    fn eq(&self, other: &Self) -> bool {
        self.name() == other.name()
    }
}

impl From<RegressionMetricKind> for Criterion {
    fn from(metric: RegressionMetricKind) -> Self {
        Self::Native(metric)
    }
}

impl Criterion {
    pub fn name(&self) -> &str {
        match self {
            Self::Native(metric) => metric.name(),
            Self::Host(metric) => metric.name(),
        }
    }

    pub fn native(&self) -> Option<RegressionMetricKind> {
        match self {
            Self::Native(metric) => Some(*metric),
            Self::Host(_) => None,
        }
    }

    pub fn objective(&self) -> Result<MetricObjective> {
        match self {
            Self::Native(metric) => metric.ranking_objective(),
            Self::Host(metric) => Ok(metric.objective()),
        }
    }

    /// Its name and its direction, as a selection keeps them.
    pub fn selection(&self) -> Result<SelectionMetric> {
        Ok(SelectionMetric {
            name: self.name().into(),
            objective: self.objective()?,
        })
    }

    /// See [`SelectionMetric::admit`].
    pub(crate) fn admit(&self, kind: PredictionKind) -> Result<()> {
        self.selection()?.admit(kind)
    }

    /// The score of the rows, for one target or for all of them.
    pub fn score(
        &self,
        rows: &ScoredRows<'_>,
        target: Option<usize>,
    ) -> std::result::Result<f64, Undefined> {
        match self {
            Self::Native(metric) => rows.score(*metric, target),
            Self::Host(metric) => rows.score_by(metric.as_ref(), target),
        }
    }
}

impl Criterion {
    /// The metric of this name among those of this crate and of the host.
    pub(crate) fn named(name: &str, host: &[Arc<dyn HostMetric>]) -> Result<Self> {
        let native = RegressionMetricKind::from_name(name).map(Self::Native);
        let own = host.iter().find(|metric| metric.name() == name);
        native
            .or_else(|| own.cloned().map(Self::Host))
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "the recipe ranks by `{name}`: this library has no such metric, and the host \
                     gives none with this name"
                ))
            })
    }
}

impl SelectionMetric {
    /// Refuse a metric of another task, or with the opposite direction. A name that this crate
    /// does not know is a metric of the host, which can score every task.
    pub(crate) fn admit(&self, kind: PredictionKind) -> Result<()> {
        if RegressionMetricKind::from_name(&self.name).is_some() {
            let Self { name, objective } = self;
            RegressionMetricKind::resolve_for_prediction_kind(name, *objective, kind)?;
        }
        Ok(())
    }

    /// The metric of this name, when it has this direction.
    pub(crate) fn resolve(&self, host: &[Arc<dyn HostMetric>]) -> Result<Criterion> {
        let criterion = Criterion::named(&self.name, host)?;
        if criterion.objective()? != self.objective {
            return Err(DagMlError::RuntimeValidation(format!(
                "the recipe ranks by `{}` with the direction {:?}, and the metric has the opposite one",
                self.name, self.objective
            )));
        }
        Ok(criterion)
    }
}

/// The scores to compute for each prediction.
#[derive(Clone, Debug, Default)]
pub(crate) struct Scoring {
    pub(crate) metrics: Vec<RegressionMetricKind>,
    pub(crate) host: Vec<Arc<dyn HostMetric>>,
    /// The classes of each target in the training rows, when a metric needs them.
    pub(crate) classes: Option<Arc<[Vec<f64>]>>,
    /// The divisors of `rmse_scaled`. No controller receives them.
    pub(crate) scales: Option<Arc<[f64]>>,
}

impl From<&[RegressionMetricKind]> for Scoring {
    fn from(metrics: &[RegressionMetricKind]) -> Self {
        Self {
            metrics: metrics.to_vec(),
            ..Self::default()
        }
    }
}

impl Scoring {
    /// Add the score of a criterion, once.
    pub(crate) fn add(&mut self, criterion: &Criterion) {
        match criterion {
            Criterion::Native(metric) if !self.metrics.contains(metric) => {
                self.metrics.push(*metric);
            }
            Criterion::Host(metric) if !self.host.iter().any(|one| one.name() == metric.name()) => {
                self.host.push(metric.clone());
            }
            _ => {}
        }
    }

    /// These scores after the ones that every run stores. A class has no numeric error.
    pub(crate) fn after(&self, stored: &[RegressionMetricKind]) -> Self {
        let classes = !stored[0].is_regression();
        let own = self.metrics.iter().copied();
        let own = own.filter(|metric| !(classes && metric.is_regression()));
        let own = own.filter(|metric| !stored.contains(metric));
        Self {
            metrics: stored.iter().copied().chain(own).collect(),
            ..self.clone()
        }
    }
}
