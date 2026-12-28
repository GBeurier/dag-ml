//! Presentation policies for descriptive regression and classification reports.
//! This profile compares columns evaluated on the same aligned sample cohort.
//! A pooled score across folds has a different input and reduction contract.

use super::score_metric_descriptors;
use crate::error::{DagMlError, Result};
use std::collections::BTreeMap;

/// Reduce complete scalar reports from the descriptive regression procedure.
/// All targets contribute equally, including those with undefined diagnostics.
/// R² requires two observations. Undefined correlations stay undefined.
pub fn aggregate_regression_diagnostics(
    reports: &[BTreeMap<String, f64>],
    sample_count: usize,
) -> Result<BTreeMap<String, f64>> {
    reduce_regression_diagnostics(reports, sample_count, None)
}

/// Reduce a single requested scalar without evaluating unrelated order
/// statistics, or the complete descriptive report when no metric is given.
pub fn reduce_regression_diagnostics(
    reports: &[BTreeMap<String, f64>],
    sample_count: usize,
    requested: Option<&str>,
) -> Result<BTreeMap<String, f64>> {
    if reports.is_empty() || sample_count == 0 {
        return Err(DagMlError::RuntimeValidation(
            "descriptive regression requires at least one sample and one target".into(),
        ));
    }
    let mut scores = BTreeMap::new();
    for metric in score_metric_descriptors() {
        if requested.is_some_and(|name| name != metric.canonical_name) {
            continue;
        }
        let Some(output) = metric.descriptive_regression else {
            continue;
        };
        let mut sum = 0.0;
        for (target, report) in reports.iter().enumerate() {
            sum += report.get(output).ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "descriptive regression target {target} lacks scalar {output}"
                ))
            })?;
        }
        let count = reports.len() as f64;
        let value = if metric.canonical_name == "r2" && sample_count < 2 {
            f64::NAN
        } else if sum.is_infinite() && reports.iter().all(|report| report[output].is_finite()) {
            // The sum of finite terms can overflow even for a representable mean.
            reports.iter().map(|report| report[output] / count).sum()
        } else {
            sum / count
        };
        scores.insert(metric.canonical_name.to_owned(), value);
    }
    if scores.is_empty() {
        return Err(DagMlError::RuntimeValidation(
            "unknown descriptive regression metric".into(),
        ));
    }
    Ok(scores)
}

/// Lowest column on ties. The caller validates a non-empty distribution.
pub(crate) fn first_maximum(values: impl Iterator<Item = f64>) -> usize {
    values
        .enumerate()
        .fold((0, f64::NEG_INFINITY), |best, next| {
            if next.1 > best.1 {
                next
            } else {
                best
            }
        })
        .0
}

/// Decide one class in column order. A single column contains the probability
/// of class 1. The implicit first class wins exact binary ties. Full rows use
/// the same decision as class fusion and scoring in the execution graph.
pub fn probability_class(mut values: impl ExactSizeIterator<Item = f64>) -> Result<usize> {
    let count = values.len();
    let mut total = 0.0;
    let mut valid = count > 0;
    let mut checked = values.by_ref().inspect(|value| {
        valid &= (0.0..=1.0).contains(value);
        total += value;
    });
    let best = if count == 1 {
        usize::from(checked.next().expect("single probability") > 0.5)
    } else {
        first_maximum(checked)
    };
    let tolerance = crate::class_vocabulary::probability_sum_tolerance();
    if !valid || (count > 1 && (total - 1.0).abs() > tolerance) {
        return Err(DagMlError::RuntimeValidation(
            "expected one positive probability or a distribution summing to one".into(),
        ));
    }
    Ok(best)
}

/// Name the descriptive hard-label scores. Weighted recall and balanced
/// accuracy intentionally differ. A declared binary order also defines
/// the negative class when only one class occurs. A declared multiclass
/// task uses macro specificity even in folds with fewer observed classes.
pub fn project_classification_diagnostics(
    mut report: BTreeMap<String, f64>,
    multiclass: bool,
) -> Result<BTreeMap<String, f64>> {
    let mut take = |output: &str| {
        report.remove(output).ok_or_else(|| {
            DagMlError::RuntimeValidation(format!("classification report lacks scalar {output}"))
        })
    };
    let mut scores = BTreeMap::new();
    for key in [
        "accuracy",
        "balanced_accuracy",
        "precision_micro",
        "precision_macro",
        "recall_micro",
        "recall_macro",
        "f1_micro",
        "f1_macro",
        "hamming_loss",
        "cohen_kappa",
        "matthews_corrcoef",
    ] {
        scores.insert(key.to_owned(), take(key)?);
    }
    for key in ["precision", "recall", "f1", "jaccard"] {
        scores.insert(key.to_owned(), take(&format!("{key}_weighted"))?);
    }
    let binary = take("specificity_binary")?;
    let multiple = take("specificity_macro")?;
    scores.insert(
        "specificity".into(),
        if multiclass || binary.is_nan() {
            multiple
        } else {
            binary
        },
    );
    Ok(scores)
}

/// Operand of a descriptive diagnostic.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ValidationOperand {
    /// Each complete target cell contributes to one common PRESS denominator.
    TargetCells,
    Labels,
    Probabilities,
}

/// Reporting only. Never feed mean-fold or cell-pooled values into model
/// selection in place of the run's scored validation population.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidationDiagnosticPlan {
    pub metric: &'static str,
    pub operand: ValidationOperand,
    pub mean_fold_score: Option<f64>,
}

/// Plan a report over paired validation observations. A repeated fold
/// appearance is a distinct observation in this profile. For regression,
/// the reported RMSECV is independent of the run's primary ranking metric.
/// Only complete finite per-fold scores define a mean-fold score.
pub fn validation_diagnostic_plan(
    task: &str,
    metric: &str,
    fold_scores: &[Option<f64>],
) -> Result<ValidationDiagnosticPlan> {
    let (metric, operand) = match task {
        "regression" => ("rmse", ValidationOperand::TargetCells),
        "classification" | "binary_classification" | "multiclass_classification" => {
            super::describe_score_metric(metric)
                .and_then(|entry| Some((entry.canonical_name, entry.diagnostic_operand?)))
                .filter(|(_, operand)| *operand != ValidationOperand::TargetCells)
                .ok_or_else(|| {
                    DagMlError::RuntimeValidation(format!(
                        "unsupported classification validation score {metric}"
                    ))
                })?
        }
        _ => {
            return Err(DagMlError::RuntimeValidation(format!(
                "unsupported validation task {task}"
            )))
        }
    };
    let count = fold_scores.len() as f64;
    let mean_fold_score = (!fold_scores.is_empty()
        && fold_scores
            .iter()
            .all(|score| score.is_some_and(f64::is_finite)))
    .then(|| {
        fold_scores
            .iter()
            .flatten()
            .map(|value| value / count)
            .sum()
    });
    Ok(ValidationDiagnosticPlan {
        metric,
        operand,
        mean_fold_score,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_operands_do_not_replace_scores_or_pool_partial_folds() {
        let diagnostic =
            validation_diagnostic_plan("regression", "r2", &[Some(0.25), Some(0.5)]).unwrap();
        assert_eq!(diagnostic.metric, "rmse");
        assert_eq!(diagnostic.operand, ValidationOperand::TargetCells);
        assert_eq!(diagnostic.mean_fold_score, Some(0.375));
        let ranking =
            validation_diagnostic_plan("binary_classification", "AUC", &[None, Some(1.0)]).unwrap();
        assert_eq!(ranking.metric, "roc_auc");
        assert_eq!(ranking.operand, ValidationOperand::Probabilities);
        assert_eq!(ranking.mean_fold_score, None);
        let labels = validation_diagnostic_plan("multiclass_classification", "mcc", &[]).unwrap();
        assert_eq!(labels.operand, ValidationOperand::Labels);
        assert!(validation_diagnostic_plan("classification", "rmse", &[]).is_err());
    }

    #[test]
    fn probability_decisions_use_the_first_maximum() {
        for (row, expected) in [
            (vec![0.5], 0),
            (vec![0.7], 1),
            (vec![0.5, 0.5], 0),
            (vec![0.2, 0.4, 0.4], 1),
        ] {
            assert_eq!(probability_class(row.into_iter()).unwrap(), expected);
        }
        // GaussianNB of scikit-learn on f32 spectra, one row and its mean with another fold.
        let single = [0.3_f32, 0.700_002_f32].map(f64::from);
        let mean = [(single[0] + 0.1) / 2.0, (single[1] + 0.900_002) / 2.0];
        for row in [single, mean] {
            assert!((row.iter().sum::<f64>() - 1.0).abs() > 1e-6);
            assert_eq!(probability_class(row.into_iter()).unwrap(), 1);
        }
        for row in [
            vec![],
            vec![0.3, 0.701],
            vec![f64::NAN],
            vec![1.01],
            vec![0.0, 0.1],
            vec![-0.1, 1.1],
        ] {
            assert!(probability_class(row.into_iter()).is_err());
        }
        assert!(project_classification_diagnostics(BTreeMap::new(), false).is_err());
    }

    #[test]
    fn descriptive_diagnostics_use_named_divisors_and_uniform_target_weights() {
        let fast = [
            BTreeMap::from([("rmse".into(), 1.)]),
            BTreeMap::from([("rmse".into(), 3.)]),
        ];
        assert_eq!(
            reduce_regression_diagnostics(&fast, 12, Some("rmse")).unwrap()["rmse"],
            2.
        );
        assert!(reduce_regression_diagnostics(&fast, 12, Some("rpd")).is_err());
        assert!(reduce_regression_diagnostics(&fast, 12, Some("unknown")).is_err());
        assert!(aggregate_regression_diagnostics(&fast, 12).is_err());
        let mut first: BTreeMap<_, _> = score_metric_descriptors()
            .filter_map(|metric| metric.descriptive_regression)
            .map(|name| (name.to_owned(), 0.0))
            .collect();
        first.insert("sep".into(), 99.0);
        first.insert("nrmse".into(), -9.0);
        first.insert("rpd".into(), 14.0);
        first.insert("bias".into(), 1e308);
        let mut second = first.clone();
        second.insert("sep_population".into(), 1.0);
        second.insert("rpd_population".into(), 2.0);
        second.insert("nrmse_range".into(), 3.0);
        second.insert("spearman_r".into(), f64::NAN);
        let scores = aggregate_regression_diagnostics(&[first.clone(), second], 3).unwrap();
        assert_eq!(scores["sep"], 0.5);
        assert_eq!(scores["rpd"], 1.0);
        assert_eq!(scores["nrmse"], 1.5);
        assert_eq!(scores["bias"], 1e308);
        assert!(scores["spearman_r"].is_nan());
        assert!(!scores.contains_key("rpiq"));
        assert!(
            aggregate_regression_diagnostics(std::slice::from_ref(&first), 1).unwrap()["r2"]
                .is_nan()
        );
        first.remove("sep_population");
        assert!(aggregate_regression_diagnostics(&[first], 3).is_err());
        assert!(aggregate_regression_diagnostics(&[], 3).is_err());
    }
}
