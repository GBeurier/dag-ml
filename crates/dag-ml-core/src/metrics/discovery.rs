//! What each score is, for a reader and for a ranking. Looking up a score never computes it.
use super::{RegressionMetricKind, ValidationOperand};
use crate::dsl::TrainingTask;
use crate::selection::MetricObjective;
use serde::Serialize;

/// The unit of a score.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoreUnit {
    /// That of the target.
    Target,
    /// The square of that of the target.
    TargetSquared,
    Dimensionless,
}

/// Presentation metadata for one metric name. Compare only values with the same
/// partition, aggregation, target, units and metric parameters. A missing
/// objective denotes a diagnostic, such as signed bias, with no total ranking.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct ScoreMetricDescriptor {
    pub canonical_name: &'static str,
    pub title: &'static str,
    /// The definition, with the divisor of a ratio.
    pub definition: &'static str,
    pub task: TrainingTask,
    pub unit: ScoreUnit,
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
        "rmsecv" | "rmsep" | "rpiq" | "rpd_rmse" | "rmse_scaled" => None,
        "roc_auc" | "log_loss" => Some(ValidationOperand::Probabilities),
        _ if descriptive_output(name).is_some() => Some(ValidationOperand::TargetCells),
        _ => Some(ValidationOperand::Labels),
    }
}

/// The title and the definition of a metric. `SD` is the population standard deviation of the
/// measured values that are scored.
fn meaning(metric: RegressionMetricKind) -> (&'static str, &'static str) {
    use RegressionMetricKind::*;
    match metric {
        Mse => ("Mean squared error", "Mean of the squared errors."),
        Rmse => (
            "Root mean squared error",
            "Square root of the mean of the squared errors.",
        ),
        Mae => ("Mean absolute error", "Mean of the absolute errors."),
        R2 => (
            "Coefficient of determination",
            "1 minus the sum of the squared errors over the sum of the squared deviations of the measured values from their mean.",
        ),
        Accuracy => ("Accuracy", "Share of the rows with the right class."),
        BalancedAccuracy => (
            "Balanced accuracy",
            "Mean of the recall of each measured class.",
        ),
        F1 => (
            "F1, weighted",
            "Mean of the F1 of each class, weighted by its number of measured rows.",
        ),
        Mape => (
            "Mean absolute percentage error",
            "Mean of the absolute error over the absolute measured value, as a fraction.",
        ),
        MedianAe => ("Median absolute error", "Median of the absolute errors."),
        MaxError => ("Maximum error", "Largest absolute error."),
        ExplainedVariance => (
            "Explained variance",
            "1 minus the variance of the errors over that of the measured values.",
        ),
        Sep => (
            "Standard error of prediction",
            "Population standard deviation of the errors, without their bias.",
        ),
        Rpd => (
            "RPD (SD / SEP)",
            "SD over the standard error of prediction. The bias does not count.",
        ),
        PearsonR => (
            "Pearson correlation",
            "Linear correlation between the measured and the predicted values.",
        ),
        SpearmanR => (
            "Spearman correlation",
            "Correlation between the ranks of the measured and of the predicted values.",
        ),
        Nrmse => (
            "Normalized RMSE",
            "RMSE over the range of the measured values.",
        ),
        Nmse => (
            "Normalized MSE",
            "Mean squared error over the variance of the measured values.",
        ),
        Nmae => (
            "Normalized MAE",
            "Mean absolute error over the range of the measured values.",
        ),
        Consistency => ("Consistency", "1 minus the RMSE over SD."),
        Bias => (
            "Bias",
            "Mean of the predicted minus the measured values, with its sign.",
        ),
        RpdRmse => ("RPD (SD / RMSE)", "SD over the RMSE. The bias counts."),
        Rpiq => (
            "RPIQ",
            "Interquartile range of the measured values over the RMSE. The quartiles are interpolated linearly.",
        ),
        RmseScaled => (
            "Scaled RMSE",
            "RMSE of each target over the population standard deviation of its measured values in the training samples of the run; the mean of the targets.",
        ),
        Precision => (
            "Precision, weighted",
            "Mean of the precision of each class, weighted by its number of measured rows.",
        ),
        PrecisionMicro => (
            "Precision, micro",
            "Precision of all the classes counted together; equal to the accuracy.",
        ),
        PrecisionMacro => (
            "Precision, macro",
            "Mean of the precision of each class. A class never predicted counts as 0.",
        ),
        Recall => (
            "Recall, weighted",
            "Mean of the recall of each class, weighted by its number of measured rows.",
        ),
        RecallMicro => (
            "Recall, micro",
            "Recall of all the classes counted together; equal to the accuracy.",
        ),
        RecallMacro => (
            "Recall, macro",
            "Mean of the recall of each measured or predicted class.",
        ),
        F1Micro => (
            "F1, micro",
            "F1 of all the classes counted together; equal to the accuracy.",
        ),
        F1Macro => ("F1, macro", "Mean of the F1 of each class."),
        Specificity => (
            "Specificity",
            "Recall of the negative class, the first one. Three classes or more: mean of each class against the others.",
        ),
        MatthewsCorrcoef => (
            "Matthews correlation",
            "Correlation between the measured and the predicted classes.",
        ),
        CohenKappa => (
            "Cohen kappa",
            "Agreement beyond the one that chance gives, over its largest value.",
        ),
        Jaccard => (
            "Jaccard index, weighted",
            "Right rows of a class over the rows measured or predicted in it, weighted by its number of measured rows.",
        ),
        HammingLoss => ("Hamming loss", "Share of the rows with a wrong class."),
        RocAuc => (
            "ROC AUC",
            "Probability that a row of a class ranks above a row of another one. Three classes or more: each class against the others, weighted by its rows.",
        ),
        LogLoss => (
            "Log loss",
            "Mean of minus the logarithm of the probability given to the measured class.",
        ),
    }
}

fn unit(metric: RegressionMetricKind) -> ScoreUnit {
    use RegressionMetricKind::*;
    match metric {
        Mse => ScoreUnit::TargetSquared,
        Rmse | Mae | MedianAe | MaxError | Sep | Bias => ScoreUnit::Target,
        _ => ScoreUnit::Dimensionless,
    }
}

/// Known native and report-only score names. User-defined metrics carry their
/// own name and direction. Unknown names have no inferred direction.
pub fn score_metric_descriptors() -> impl Iterator<Item = ScoreMetricDescriptor> {
    use RegressionMetricKind::*;

    let native = RegressionMetricKind::ALL.into_iter().map(|kind| {
        let aliases: &'static [&'static str] = match kind {
            Mse => &["mean_squared_error"],
            Rmse => &["root_mean_squared_error"],
            Mae => &["mean_absolute_error"],
            R2 => &["r2_score"],
            Accuracy => &["accuracy_score"],
            BalancedAccuracy => &["balanced_accuracy_score"],
            F1 => &["f1_weighted", "f1_score"],
            Mape => &["mean_absolute_percentage_error"],
            MedianAe => &["median_absolute_error"],
            ExplainedVariance => &["explained_variance_score"],
            PrecisionMacro => &["balanced_precision"],
            RecallMacro => &["balanced_recall"],
            MatthewsCorrcoef => &["mcc"],
            CohenKappa => &["kappa"],
            Jaccard => &["jaccard_score"],
            RocAuc => &["roc_auc_score", "auc"],
            _ => &[],
        };
        let (title, definition) = meaning(kind);
        let name = kind.name();
        ScoreMetricDescriptor {
            canonical_name: name,
            title,
            definition,
            task: match kind.is_regression() {
                true => TrainingTask::Regression,
                false => TrainingTask::Classification,
            },
            unit: unit(kind),
            aliases,
            objective: kind.objective(),
            native_selection: Some(kind),
            descriptive_regression: descriptive_output(name),
            diagnostic_operand: diagnostic_operand(name),
        }
    });
    let reported = [
        (
            "rmsecv",
            "RMSE of cross-validation",
            "RMSE of the validation rows of all the folds together.",
        ),
        (
            "rmsep",
            "RMSE of prediction",
            "RMSE of the rows of an external test set.",
        ),
    ];
    let reported = reported.map(|(name, title, definition)| ScoreMetricDescriptor {
        canonical_name: name,
        title,
        definition,
        task: TrainingTask::Regression,
        unit: ScoreUnit::Target,
        aliases: &[],
        objective: Some(MetricObjective::Minimize),
        native_selection: None,
        descriptive_regression: None,
        diagnostic_operand: None,
    });
    native.chain(reported)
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
            let kind = descriptor.native_selection;
            let spec = kind.map(|kind| format!("dagml.metric.{}@1", kind.name()));
            if let Some(spec) = spec.and_then(|id| executable.get(&id)) {
                assert_eq!(descriptor.objective, Some(spec.objective));
                native += 1;
            }
            assert!(descriptor.definition.ends_with('.'), "{descriptor:?}");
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
        let bias = describe_score_metric("bias").unwrap();
        assert!(bias.objective.is_none() && bias.unit == ScoreUnit::Target);
        let scaled = describe_score_metric("rmse_scaled").unwrap();
        assert_eq!(scaled.unit, ScoreUnit::Dimensionless);
        assert_eq!(scaled.objective, Some(MetricObjective::Minimize));
        assert!(describe_score_metric("custom_report").is_none());
        for (name, operand) in [
            ("accuracy_score", Some(ValidationOperand::Labels)),
            ("auc", Some(ValidationOperand::Probabilities)),
            ("log_loss", Some(ValidationOperand::Probabilities)),
            ("rmse", Some(ValidationOperand::TargetCells)),
            ("rmsecv", None),
            ("rpiq", None),
        ] {
            assert_eq!(
                describe_score_metric(name).unwrap().diagnostic_operand,
                operand
            );
        }
    }

    #[test]
    fn each_task_has_its_metrics_in_the_order_of_the_documentation() {
        let names = |classification| {
            let metrics = RegressionMetricKind::for_task(classification);
            metrics.map(RegressionMetricKind::name).collect::<Vec<_>>()
        };
        let (numbers, classes) = (names(false), names(true));
        assert_eq!(numbers[..4], ["mse", "rmse", "mae", "r2"]);
        assert_eq!(
            numbers[numbers.len() - 4..],
            ["bias", "rpd_rmse", "rpiq", "rmse_scaled"]
        );
        assert_eq!(classes[..3], ["accuracy", "balanced_accuracy", "f1"]);
        assert_eq!(
            numbers.len() + classes.len(),
            RegressionMetricKind::ALL.len()
        );
    }
}
