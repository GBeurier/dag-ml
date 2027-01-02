//! The words of the results: `cv_mean.rmse`, `test`, `weighted_average`.
use std::fmt;
use std::str::FromStr;

use dag_ml_core::{describe_score_metric, RegressionMetricKind};

use crate::store::{Basis, Metric, Partition, Predictor, RunStore};

/// The text of a score, `{partition}[_{basis}].{metric}`: `cv.rmse`, `cv_mean.rmse`,
/// `test_average.rmse`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScoreName {
    pub partition: Partition,
    pub basis: Basis,
    pub metric: Metric,
}

const PARTITIONS: [(Partition, &str); 5] = [
    (Partition::Cv, "cv"),
    (Partition::Validation, "validation"),
    (Partition::Test, "test"),
    (Partition::Train, "train"),
    (Partition::New, "new"),
];

const BASES: [(Basis, &str); 7] = [
    (Basis::Pooled, "pooled"),
    (Basis::Mean, "mean"),
    (Basis::Weighted, "weighted"),
    (Basis::Min, "min"),
    (Basis::Max, "max"),
    (Basis::Average, "average"),
    (Basis::WeightedAverage, "weighted_average"),
];

const PREDICTORS: [(Predictor, &str); 4] = [
    (Predictor::Refit, "refit"),
    (Predictor::Average, "average"),
    (Predictor::WeightedAverage, "weighted_average"),
    (Predictor::External, "external"),
];

fn word<T: PartialEq>(words: &[(T, &'static str)], value: &T) -> Option<&'static str> {
    let found = words.iter().find(|(known, _)| known == value);
    found.map(|(_, word)| *word)
}

fn read<T: Copy>(what: &str, words: &[(T, &str)], text: &str) -> Result<T, String> {
    let found = words.iter().find(|(_, word)| *word == text);
    found.map(|(value, _)| *value).ok_or_else(|| {
        let known = words.iter().map(|(_, word)| *word).collect::<Vec<_>>();
        format!("`{text}` is not a {what}: use `{}`", known.join("`, `"))
    })
}

impl fmt::Display for Partition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(word(&PARTITIONS, self).unwrap_or_default())
    }
}

impl FromStr for Partition {
    type Err = String;
    fn from_str(text: &str) -> Result<Self, String> {
        read("partition", &PARTITIONS, text)
    }
}

impl fmt::Display for Basis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(word(&BASES, self).unwrap_or_default())
    }
}

impl FromStr for Basis {
    type Err = String;
    fn from_str(text: &str) -> Result<Self, String> {
        read("way to make a score", &BASES, text)
    }
}

impl fmt::Display for Metric {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Native(kind) => kind.name(),
            Self::Custom(name) => name,
        })
    }
}

/// A name that is not one of a metric is the name of a function of the user. A score that the run
/// does not have under this name says which metrics there are.
impl From<&str> for Metric {
    fn from(name: &str) -> Self {
        let known = RegressionMetricKind::from_name(name);
        let known = known.or_else(|| describe_score_metric(name)?.native_selection);
        known.map_or_else(|| Self::Custom(name.into()), Self::Native)
    }
}

impl fmt::Display for ScoreName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            partition,
            basis,
            metric,
        } = self;
        match basis {
            Basis::Pooled => write!(f, "{partition}.{metric}"),
            _ => write!(f, "{partition}_{basis}.{metric}"),
        }
    }
}

impl FromStr for ScoreName {
    type Err = String;
    fn from_str(text: &str) -> Result<Self, String> {
        let Some((place, metric)) = text.split_once('.') else {
            return Err(format!(
                "`{text}` does not name a partition: write `cv.{text}` or `test.{text}`"
            ));
        };
        if metric.is_empty() {
            return Err(format!(
                "`{text}` does not name a metric: write `{place}.rmse`"
            ));
        }
        let (partition, basis) = match place.split_once('_') {
            Some((partition, basis)) => (partition, basis.parse()?),
            None => (place, Basis::Pooled),
        };
        Ok(Self {
            partition: partition.parse()?,
            basis,
            metric: metric.into(),
        })
    }
}

impl ScoreName {
    /// A metric alone, `rmse`, takes `partition`.
    pub fn read(text: &str, partition: Partition) -> Result<Self, String> {
        match text.contains('.') {
            true => text.parse(),
            false => Ok(Self {
                partition,
                basis: Basis::Pooled,
                metric: text.into(),
            }),
        }
    }
}

impl RunStore {
    /// `refit`, `average`, `weighted_average`, `external`, or the name of a fold of this run.
    pub fn predictor(&self, text: &str) -> Result<Predictor, String> {
        if let Some(fold) = self.folds.iter().position(|fold| fold.name == text) {
            return Ok(Predictor::Fold(fold as u32));
        }
        read("predictor", &PREDICTORS, text).map_err(|error| {
            let folds = self.folds.iter().map(|fold| fold.name.as_str());
            let folds = folds.collect::<Vec<_>>();
            match folds.is_empty() {
                true => error,
                false => format!("{error}, or a fold: `{}`", folds.join("`, `")),
            }
        })
    }

    pub fn predictor_name(&self, predictor: Predictor) -> &str {
        match predictor {
            Predictor::Fold(fold) => &self.folds[fold as usize].name,
            _ => word(&PREDICTORS, &predictor).unwrap_or_default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::synthetic::{regression, Maker};

    #[test]
    fn a_score_is_written_as_it_is_read() {
        for (partition, partition_word) in PARTITIONS {
            for (basis, basis_word) in BASES {
                let name = ScoreName {
                    partition,
                    basis,
                    metric: Metric::Native(RegressionMetricKind::Rmse),
                };
                let text = match basis {
                    Basis::Pooled => format!("{partition_word}.rmse"),
                    _ => format!("{partition_word}_{basis_word}.rmse"),
                };
                assert_eq!(name.to_string(), text);
                assert_eq!(text.parse(), Ok(name));
            }
        }
        let custom = "test_weighted_average.my_error"
            .parse::<ScoreName>()
            .unwrap();
        assert_eq!(custom.metric, Metric::Custom("my_error".into()));
        assert_eq!(custom.basis, Basis::WeightedAverage);
        let alias = "cv.mcc".parse::<ScoreName>().unwrap();
        assert_eq!(alias.to_string(), "cv.matthews_corrcoef");
    }

    #[test]
    fn a_metric_alone_takes_the_partition_of_the_question() {
        let name = ScoreName::read("rmse", Partition::Validation).unwrap();
        assert_eq!(name.to_string(), "validation.rmse");
        let name = ScoreName::read("test.rmse", Partition::Validation).unwrap();
        assert_eq!(name.to_string(), "test.rmse");
    }

    #[test]
    fn an_unknown_word_says_which_ones_there_are() {
        let error = "val.rmse".parse::<ScoreName>().unwrap_err();
        assert!(error.contains("`cv`, `validation`, `test`, `train`, `new`"));
        let error = "cv_median.rmse".parse::<ScoreName>().unwrap_err();
        assert!(error.contains("`mean`") && error.contains("`weighted_average`"));
        assert!("rmse"
            .parse::<ScoreName>()
            .unwrap_err()
            .contains("`cv.rmse`"));
        assert!("cv.".parse::<ScoreName>().is_err());
    }

    #[test]
    fn a_predictor_is_a_word_or_a_fold_of_the_run() {
        let mut store = regression(&[1.0, 2.0]);
        store.add_fold(0, &[0]);
        store.add_fold(0, &[1]);
        for predictor in [Predictor::Fold(1), Predictor::Refit, Predictor::Average] {
            let name = store.predictor_name(predictor);
            assert_eq!(store.predictor(name), Ok(predictor));
        }
        let error = store.predictor("final").unwrap_err();
        assert!(error.contains("`refit`") && error.contains("`fold1`"));
    }
}
