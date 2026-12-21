//! Ranking metadata for persisted scores. Looking up an objective never runs a metric.
use super::{RegressionMetricKind, ValidationOperand};
use crate::selection::MetricObjective;
use serde::Serialize;

/// Presentation metadata for one metric name. Compare only values with the same
/// partition, aggregation, target, units and metric parameters. A missing
/// objective denotes a diagnostic, such as signed bias, with no total ranking.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ScoreMetricDescriptor {
    pub canonical_name: &'static str,
    pub aliases: &'static [&'static str],
    pub objective: Option<MetricObjective>,
    /// Native selection kind, where the metric has an executable DAG definition.
    /// The caller must still check its prediction kind and scoring context.
    pub native_selection: Option<RegressionMetricKind>,
    /// Scalar name in the descriptive regression procedure, if applicable.
    /// This is a reporting convention independent of native model selection.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub descriptive_regression: Option<&'static str>,
    /// Operand needed to compute the aligned descriptive score. A stored
    /// context-specific score need not be derivable from prediction arrays.
    pub diagnostic_operand: Option<ValidationOperand>,
}

fn descriptive_output(name: &'static str) -> Option<&'static str> {
    match name {
        "sep" => Some("sep_population"),
        "rpd" => Some("rpd_population"),
        "nrmse" => Some("nrmse_range"),
        "mse" | "rmse" | "mae" | "r2" | "bias" | "max_error" | "mape" | "median_ae"
        | "pearson_r" | "spearman_r" | "explained_variance" | "nmse" | "nmae" | "consistency" => {
            Some(name)
        }
        _ => None,
    }
}

fn diagnostic_operand(name: &'static str) -> Option<ValidationOperand> {
    match name {
        "rmsecv" | "rmsep" | "rpiq" => None,
        "roc_auc" | "log_loss" => Some(ValidationOperand::Probabilities),
        _ if descriptive_output(name).is_some() => Some(ValidationOperand::TargetCells),
        _ => Some(ValidationOperand::Labels),
    }
}

/// Known native and report-only score names. User-defined metrics carry their
/// own MetricSpec. Unknown names have no inferred direction.
pub fn score_metric_descriptors() -> impl Iterator<Item = ScoreMetricDescriptor> {
    use MetricObjective::{Maximize, Minimize};
    use RegressionMetricKind::*;

    const NATIVE: &[(RegressionMetricKind, &[&str])] = &[
        (Mse, &["mean_squared_error"]),
        (Rmse, &["root_mean_squared_error"]),
        (Mae, &["mean_absolute_error"]),
        (R2, &["r2_score"]),
        (Accuracy, &["accuracy_score"]),
        (BalancedAccuracy, &["balanced_accuracy_score"]),
        (F1, &["f1_weighted", "f1_score"]),
    ];
    const REPORTED: &[(&str, &[&str], Option<MetricObjective>)] = &[
        ("mape", &["mean_absolute_percentage_error"], Some(Minimize)),
        ("median_ae", &["median_absolute_error"], Some(Minimize)),
        ("nrmse", &[], Some(Minimize)),
        ("nmse", &[], Some(Minimize)),
        ("nmae", &[], Some(Minimize)),
        ("max_error", &[], Some(Minimize)),
        ("hamming_loss", &[], Some(Minimize)),
        ("log_loss", &[], Some(Minimize)),
        ("sep", &[], Some(Minimize)),
        ("rmsecv", &[], Some(Minimize)),
        ("rmsep", &[], Some(Minimize)),
        ("roc_auc", &["roc_auc_score", "auc"], Some(Maximize)),
        ("precision", &[], Some(Maximize)),
        ("precision_micro", &[], Some(Maximize)),
        ("precision_macro", &["balanced_precision"], Some(Maximize)),
        ("recall", &[], Some(Maximize)),
        ("recall_micro", &[], Some(Maximize)),
        ("recall_macro", &["balanced_recall"], Some(Maximize)),
        ("f1_micro", &[], Some(Maximize)),
        ("f1_macro", &[], Some(Maximize)),
        ("specificity", &[], Some(Maximize)),
        ("matthews_corrcoef", &["mcc"], Some(Maximize)),
        ("cohen_kappa", &["kappa"], Some(Maximize)),
        ("jaccard", &["jaccard_score"], Some(Maximize)),
        ("rpd", &[], Some(Maximize)),
        ("rpiq", &[], Some(Maximize)),
        ("pearson_r", &[], Some(Maximize)),
        ("spearman_r", &[], Some(Maximize)),
        ("consistency", &[], Some(Maximize)),
        (
            "explained_variance",
            &["explained_variance_score"],
            Some(Maximize),
        ),
        ("bias", &[], None),
    ];
    NATIVE
        .iter()
        .map(|&(kind, aliases)| ScoreMetricDescriptor {
            canonical_name: kind.name(),
            aliases,
            objective: Some(kind.objective()),
            native_selection: Some(kind),
            descriptive_regression: descriptive_output(kind.name()),
            diagnostic_operand: diagnostic_operand(kind.name()),
        })
        .chain(REPORTED.iter().map(
            |&(canonical_name, aliases, objective)| ScoreMetricDescriptor {
                canonical_name,
                aliases,
                objective,
                native_selection: None,
                descriptive_regression: descriptive_output(canonical_name),
                diagnostic_operand: diagnostic_operand(canonical_name),
            },
        ))
}

/// Look up a stored metric name or alias using ASCII case-insensitive matching.
pub fn describe_score_metric(name: &str) -> Option<ScoreMetricDescriptor> {
    let name = name.trim();
    score_metric_descriptors().find(|entry| {
        entry.canonical_name.eq_ignore_ascii_case(name)
            || entry
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(name))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn ranking_names_are_unique_and_native_objectives_match_the_executable_catalog() {
        let mut keys = BTreeSet::new();
        let executable = crate::builtin_metric_catalog().unwrap();
        let mut native = 0;
        for descriptor in score_metric_descriptors() {
            for name in
                std::iter::once(descriptor.canonical_name).chain(descriptor.aliases.iter().copied())
            {
                assert!(keys.insert(name));
                assert_eq!(describe_score_metric(name), Some(descriptor));
            }
            if let Some(kind) = descriptor.native_selection {
                let spec = &executable[&format!("dagml.metric.{}@1", kind.name())];
                assert_eq!(descriptor.objective, Some(spec.objective));
                native += 1;
            }
        }
        assert_eq!(native, executable.len());
        assert_eq!(
            describe_score_metric(" LOG_LOSS ").unwrap().objective,
            Some(MetricObjective::Minimize)
        );
        assert_eq!(
            describe_score_metric("root_mean_squared_error")
                .unwrap()
                .canonical_name,
            "rmse"
        );
        assert!(describe_score_metric("rmsecv")
            .unwrap()
            .native_selection
            .is_none());
        assert!(describe_score_metric("bias").unwrap().objective.is_none());
        assert!(describe_score_metric("custom_report").is_none());
        for (name, operand) in [
            ("accuracy_score", Some(ValidationOperand::Labels)),
            ("auc", Some(ValidationOperand::Probabilities)),
            ("log_loss", Some(ValidationOperand::Probabilities)),
            ("rmse", Some(ValidationOperand::TargetCells)),
            ("rmsecv", None),
        ] {
            assert_eq!(
                describe_score_metric(name).unwrap().diagnostic_operand,
                operand
            );
        }
    }
}
