//! Opt-in reporting definitions, separate from the selectable metric catalog.
use super::*;

pub const POPULATION_RMSE_RATIOS_PROFILE: &str = "regression_report.population_rmse_ratios.v1";
/// Report-set profile: one unchanged `population_rmse_ratios.v1` report per
/// declared target. It defines no pooled bias, R² or ratio across targets.
pub const POPULATION_RMSE_RATIOS_PER_TARGET_PROFILE: &str =
    "regression_report.population_rmse_ratios.per_target.v1";

/// Report-only profile. Undefined diagnostics carry reasons instead of numbers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RegressionReportProfile {
    #[serde(rename = "regression_report.population_rmse_ratios.v1")]
    PopulationRmseRatiosV1,
    /// Explicit multi-target holdout reporting. Each produced report is a
    /// `PopulationRmseRatiosV1` report on one named target column; this ID is
    /// never stored as a report's `metric_profile`.
    #[serde(rename = "regression_report.population_rmse_ratios.per_target.v1")]
    PopulationRmseRatiosPerTargetV1,
}

impl RegressionReportProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PopulationRmseRatiosV1 => POPULATION_RMSE_RATIOS_PROFILE,
            Self::PopulationRmseRatiosPerTargetV1 => POPULATION_RMSE_RATIOS_PER_TARGET_PROFILE,
        }
    }
}

/// Profile reports use the finite owner ScoreSet representation. The alias
/// preserves the named Rust return type; diagnostics live in metrics/reasons.
pub type PopulationRmseRatiosReport = RegressionMetricReport;

/// Score one complete scalar target, joining by identity and retaining prediction
/// order for every sum. Missing/nonfinite cells are refused, never filtered.
/// Ratios and bias have no selectable metric references or objective directions.
pub fn score_regression_prediction_block_with_profile(
    predictions: &PredictionBlock,
    targets: &RegressionTargetBlock,
    profile: RegressionReportProfile,
) -> Result<PopulationRmseRatiosReport> {
    if profile != RegressionReportProfile::PopulationRmseRatiosV1 {
        return Err(DagMlError::OofValidation(
            "the per-target profile produces one report per target; use score_regression_prediction_block_per_target".into(),
        ));
    }
    let width = predictions.validate_content()?;
    let target_width = targets.validate_shape()?;
    targets.require_complete_targets("population RMSE ratio report")?;
    if width != 1 || target_width != 1 || targets.level != PredictionLevel::Sample {
        return Err(DagMlError::OofValidation(
            "population RMSE ratio report requires one sample-level scalar target".into(),
        ));
    }
    if !predictions.target_names.is_empty()
        && !targets.target_names.is_empty()
        && predictions.target_names != targets.target_names
    {
        return Err(DagMlError::OofValidation(
            "report target names differ".into(),
        ));
    }
    let by_unit = targets
        .unit_ids
        .iter()
        .zip(&targets.values)
        .collect::<BTreeMap<_, _>>();
    if by_unit.len() != predictions.sample_ids.len() {
        return Err(DagMlError::OofValidation(
            "report target identities differ".into(),
        ));
    }
    let actual = predictions
        .sample_ids
        .iter()
        .map(|id| {
            by_unit
                .get(&PredictionUnitId::Sample(id.clone()))
                .map(|row| row[0])
                .ok_or_else(|| {
                    DagMlError::OofValidation(format!("report target missing sample `{id}`"))
                })
        })
        .collect::<Result<Vec<_>>>()?;
    let n = actual.len();
    let mut total = 0.0;
    for value in &actual {
        total += value;
    }
    let mean = total / n as f64;
    let mut sse = 0.0;
    let mut sst = 0.0;
    let mut residual_sum = 0.0;
    for (row, value) in predictions.values.iter().zip(&actual) {
        let residual = row[0] - value;
        sse += residual * residual;
        let centered = value - mean;
        sst += centered * centered;
        residual_sum += residual;
    }
    if !mean.is_finite() || !sse.is_finite() || !sst.is_finite() {
        return Err(DagMlError::OofValidation(
            "population report moments are not finite".into(),
        ));
    }
    let rmse = (sse / n as f64).sqrt();
    let mut sorted = actual;
    sorted.sort_by(f64::total_cmp);
    let quantile = |q: f64| {
        let pos = (n - 1) as f64 * q;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
    };
    let mut metrics = BTreeMap::from([
        ("rmse".to_string(), rmse),
        ("bias".to_string(), residual_sum / n as f64),
    ]);
    let mut undefined_metrics = BTreeMap::new();
    if sst > 0.0 {
        metrics.insert("r2".into(), 1.0 - sse / sst);
    } else {
        undefined_metrics.insert("r2".into(), "constant_target".into());
    }
    if rmse > 0.0 {
        metrics.insert("rpd".into(), (sst / n as f64).sqrt() / rmse);
        metrics.insert("rpiq".into(), (quantile(0.75) - quantile(0.25)) / rmse);
    } else {
        undefined_metrics.insert("rpd".into(), "zero_rmse".into());
        undefined_metrics.insert("rpiq".into(), "zero_rmse".into());
    }
    let report = RegressionMetricReport {
        target_domain: None,
        grouping_key: None,
        prediction_id: predictions.prediction_id.clone(),
        producer_node: predictions.producer_node.clone(),
        producer_port: predictions.producer_port.clone(),
        variant_id: None,
        variant_label: None,
        partition: predictions.partition.clone(),
        fold_id: predictions.fold_id.clone(),
        level: PredictionLevel::Sample,
        row_count: n,
        target_width: 1,
        target_names: if predictions.target_names.is_empty() {
            targets.target_names.clone()
        } else {
            predictions.target_names.clone()
        },
        metrics,
        metric_profile: Some(profile.as_str().into()),
        undefined_metrics,
    };
    report.validate()?;
    Ok(report)
}

/// Apply the unchanged `population_rmse_ratios.v1` definition to every
/// declared target column, in declared target order. Target columns are
/// identified by explicit, unique names that must be equal, in order, on the
/// predictions and the targets; there is no positional fallback. Samples join
/// by identity as in v1. Each report has `target_width` 1, its own target name
/// and the v1 `metric_profile`, so bias, R², RPD and RPIQ are only defined
/// within one target's unit. No pooled cross-target value is produced.
pub fn score_regression_prediction_block_per_target(
    predictions: &PredictionBlock,
    targets: &RegressionTargetBlock,
) -> Result<Vec<PopulationRmseRatiosReport>> {
    let width = predictions.validate_content()?;
    let target_width = targets.validate_shape()?;
    targets.require_complete_targets("per-target population RMSE ratio report")?;
    if width != target_width || targets.level != PredictionLevel::Sample {
        return Err(DagMlError::OofValidation(
            "per-target report requires sample-level targets of the prediction width".into(),
        ));
    }
    let mut seen = BTreeSet::new();
    if predictions.target_names.len() != width
        || targets.target_names.len() != width
        || predictions
            .target_names
            .iter()
            .any(|name| name.trim().is_empty() || !seen.insert(name.as_str()))
    {
        return Err(DagMlError::OofValidation(
            "per-target report requires explicit unique target names on predictions and targets"
                .into(),
        ));
    }
    if predictions.target_names != targets.target_names {
        return Err(DagMlError::OofValidation(
            "per-target report target names differ".into(),
        ));
    }
    (0..width)
        .map(|column| {
            let name = vec![predictions.target_names[column].clone()];
            let mut prediction = predictions.clone();
            prediction.values = predictions
                .values
                .iter()
                .map(|row| vec![row[column]])
                .collect();
            prediction.target_names = name.clone();
            let target = RegressionTargetBlock {
                level: targets.level,
                unit_ids: targets.unit_ids.clone(),
                values: targets.values.iter().map(|row| vec![row[column]]).collect(),
                validity_masks: None,
                target_names: name,
            };
            score_regression_prediction_block_with_profile(
                &prediction,
                &target,
                RegressionReportProfile::PopulationRmseRatiosV1,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks(actual: &[f64], predicted: &[f64]) -> (PredictionBlock, RegressionTargetBlock) {
        let samples = (0..actual.len())
            .map(|i| crate::ids::SampleId::new(format!("s{i}")).unwrap())
            .collect::<Vec<_>>();
        (
            PredictionBlock {
                prediction_id: None,
                producer_node: NodeId::new("model:report").unwrap(),
                producer_port: Some("pred".into()),
                partition: PredictionPartition::Validation,
                fold_id: Some(FoldId::new("holdout").unwrap()),
                sample_ids: samples.clone(),
                values: predicted.iter().map(|v| vec![*v]).collect(),
                target_names: vec!["y".into()],
            },
            RegressionTargetBlock {
                level: PredictionLevel::Sample,
                unit_ids: samples.into_iter().map(PredictionUnitId::Sample).collect(),
                values: actual.iter().map(|v| vec![*v]).collect(),
                validity_masks: None,
                target_names: vec!["y".into()],
            },
        )
    }

    #[test]
    fn amended_literal_population_reports() {
        // Literal accepted amendment cases. Historical Quali zeros are retained
        // below as a frozen named test baseline, never used as profile values.
        let cases: &[(&[f64], &[f64], serde_json::Value, serde_json::Value)] = &[
            (
                &[0.0, 2.0],
                &[0.0, 2.0],
                serde_json::json!({"rmse":0.0,"bias":0.0,"r2":1.0}),
                serde_json::json!({"rpd":"zero_rmse","rpiq":"zero_rmse"}),
            ),
            (
                &[2.0, 2.0],
                &[2.0, 2.0],
                serde_json::json!({"rmse":0.0,"bias":0.0}),
                serde_json::json!({"r2":"constant_target","rpd":"zero_rmse","rpiq":"zero_rmse"}),
            ),
            (
                &[2.0, 2.0],
                &[1.0, 3.0],
                serde_json::json!({"rmse":1.0,"bias":0.0,"rpd":0.0,"rpiq":0.0}),
                serde_json::json!({"r2":"constant_target"}),
            ),
            (
                &[0.0, 2.0],
                &[1.0, 3.0],
                serde_json::json!({"rmse":1.0,"bias":1.0,"r2":0.0,"rpd":1.0,"rpiq":1.0}),
                serde_json::json!({}),
            ),
        ];
        let frozen_historical_quali_r2_rpd_rpiq = [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0],
        ];
        for (index, (actual, predicted, expected, undefined)) in cases.iter().enumerate() {
            let (block, truth) = blocks(actual, predicted);
            let report = score_regression_prediction_block_with_profile(
                &block,
                &truth,
                RegressionReportProfile::PopulationRmseRatiosV1,
            )
            .unwrap();
            assert_eq!(serde_json::to_value(&report.metrics).unwrap(), *expected);
            assert_eq!(
                serde_json::to_value(&report.undefined_metrics).unwrap(),
                *undefined
            );
            assert_eq!(
                report.metric_profile.as_deref(),
                Some(POPULATION_RMSE_RATIOS_PROFILE)
            );
            for (column, metric) in ["r2", "rpd", "rpiq"].iter().enumerate() {
                if report.undefined_metrics.contains_key(*metric) {
                    assert!(!report.metrics.contains_key(*metric));
                    assert_eq!(frozen_historical_quali_r2_rpd_rpiq[index][column], 0.0);
                }
            }
            let mut shuffled = truth.clone();
            shuffled.unit_ids.reverse();
            shuffled.values = shuffled.values.at((0..shuffled.values.len()).rev());
            assert_eq!(
                report,
                score_regression_prediction_block_with_profile(
                    &block,
                    &shuffled,
                    RegressionReportProfile::PopulationRmseRatiosV1
                )
                .unwrap()
            );
            let legacy =
                score_regression_prediction_block(&block, &truth, &[RegressionMetricKind::Rmse])
                    .unwrap();
            assert_eq!(
                legacy.metrics["rmse"].to_bits(),
                report.metrics["rmse"].to_bits()
            );
            // A report is directly serializable in the existing owner ScoreSet.
            let set = ScoreSet {
                schema_version: SCORE_SET_SCHEMA_VERSION,
                plan_id: "plan:profile.literal".into(),
                selection_metric: Some("rmse".into()),
                reports: vec![report],
                failed_variants: Vec::new(),
            };
            set.validate().unwrap();
            let json = serde_json::to_string(&set).unwrap();
            assert!(!json.contains("NaN") && !json.contains("Infinity"));
            let back: ScoreSet = serde_json::from_str(&json).unwrap();
            back.validate().unwrap();
            assert_eq!(set, back);
        }
        // Existing built-in constant-target R² remains 1 for a perfect fit.
        let (block, truth) = blocks(&[2.0, 2.0], &[2.0, 2.0]);
        assert_eq!(
            score_regression_prediction_block(&block, &truth, &[RegressionMetricKind::R2])
                .unwrap()
                .metrics["r2"],
            1.0
        );
    }

    #[test]
    fn population_report_tiny_positive_interpolation_and_nonfinite() {
        // Exact binary residual: no epsilon clamp, positive RMSE, large finite ratios.
        let tiny = 9.094947017729282e-13;
        let (block, truth) = blocks(&[0.0, 2.0], &[tiny, 2.0 + tiny]);
        let report = score_regression_prediction_block_with_profile(
            &block,
            &truth,
            RegressionReportProfile::PopulationRmseRatiosV1,
        )
        .unwrap();
        assert_eq!(report.metrics["rmse"].to_bits(), tiny.to_bits());
        assert_eq!(report.metrics["rpd"], 1099511627776.0);
        assert_eq!(report.metrics["rpiq"], 1099511627776.0);
        assert!(report.undefined_metrics.is_empty());
        // Population SD (not sample SD) and linear quartiles for two/four rows.
        let (block, truth) = blocks(&[0.0, 0.0, 4.0, 4.0], &[2.0, 2.0, 6.0, 6.0]);
        let report = score_regression_prediction_block_with_profile(
            &block,
            &truth,
            RegressionReportProfile::PopulationRmseRatiosV1,
        )
        .unwrap();
        assert_eq!(report.metrics["rpd"], 1.0);
        assert_eq!(report.metrics["rpiq"], 2.0);
        let (mut block, mut truth) = blocks(&[0.0, 2.0], &[1.0, 3.0]);
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            block.values[0][0] = value;
            assert!(score_regression_prediction_block_with_profile(
                &block,
                &truth,
                RegressionReportProfile::PopulationRmseRatiosV1
            )
            .is_err());
            block.values[0][0] = 1.0;
            truth.values[0][0] = value;
            assert!(score_regression_prediction_block_with_profile(
                &block,
                &truth,
                RegressionReportProfile::PopulationRmseRatiosV1
            )
            .is_err());
            truth.values[0][0] = 0.0;
        }
        truth.validity_masks = Some(vec![vec![false], vec![true]]);
        assert!(score_regression_prediction_block_with_profile(
            &block,
            &truth,
            RegressionReportProfile::PopulationRmseRatiosV1
        )
        .is_err());
    }

    #[test]
    fn profile_validation_selection_and_legacy_bytes() {
        const LEGACY: &str = r#"{"prediction_id":null,"producer_node":"model:report","partition":"validation","fold_id":"holdout","level":"sample","row_count":2,"target_width":1,"target_names":["y"],"metrics":{"r2":1.0,"rmse":0.0}}"#;
        let legacy: RegressionMetricReport = serde_json::from_str(LEGACY).unwrap();
        legacy.validate().unwrap();
        assert_eq!(serde_json::to_string(&legacy).unwrap(), LEGACY);
        let (block, truth) = blocks(&[2.0, 2.0], &[2.0, 2.0]);
        let report = score_regression_prediction_block_with_profile(
            &block,
            &truth,
            RegressionReportProfile::PopulationRmseRatiosV1,
        )
        .unwrap();
        let mut invalid = report.clone();
        invalid.metrics.insert("rpd".into(), 0.0);
        assert!(invalid.validate().is_err());
        let mut invalid = report.clone();
        invalid.metric_profile = None;
        assert!(invalid.validate().is_err());
        let mut invalid = report.clone();
        invalid.metric_profile = Some("unknown.v1".into());
        assert!(invalid.validate().is_err());
        for (metric, reason) in [
            ("", "zero_rmse"),
            ("unknown", "zero_rmse"),
            ("r2", ""),
            ("r2", "unknown"),
            ("r2", "zero_rmse"),
            ("rpd", "constant_target"),
        ] {
            let mut invalid = report.clone();
            invalid
                .undefined_metrics
                .insert(metric.into(), reason.into());
            assert!(invalid.validate().is_err());
        }
        let mut invalid = report.clone();
        invalid.metrics.remove("rmse");
        assert!(invalid.validate().is_err());
        let mut invalid = report.clone();
        invalid.metrics.insert("rmse".into(), f64::INFINITY);
        assert!(invalid.validate().is_err());
        let candidate = report
            .clone()
            .into_candidate_score("candidate:profile")
            .unwrap();
        assert_eq!(candidate.metrics, BTreeMap::from([("rmse".into(), 0.0)]));
        for metric in ["r2", "rpd", "rpiq", "bias"] {
            let policy: crate::selection::SelectionPolicy =
                serde_json::from_value(serde_json::json!({
                    "id":"select:profile", "metric":{"name":metric,"objective":"maximize"}
                }))
                .unwrap();
            assert!(
                crate::selection::select_candidate(&policy, std::slice::from_ref(&candidate))
                    .is_err()
            );
            let set = ScoreSet {
                schema_version: SCORE_SET_SCHEMA_VERSION,
                plan_id: "plan:profile".into(),
                selection_metric: Some(metric.into()),
                reports: vec![report.clone()],
                failed_variants: Vec::new(),
            };
            assert!(set.validate().is_err());
        }
        let policy: crate::selection::SelectionPolicy = serde_json::from_value(serde_json::json!({
            "id":"select:profile", "metric":{"name":"rmse","objective":"minimize"}
        }))
        .unwrap();
        assert_eq!(
            crate::selection::select_candidate(&policy, &[candidate])
                .unwrap()
                .selected_score,
            0.0
        );
    }

    /// Two targets in unequal units (percent and g/kg), validation rows in a
    /// non-sorted identity order and targets supplied in another order.
    fn two_target_blocks() -> (PredictionBlock, RegressionTargetBlock) {
        let sample = |id: &str| crate::ids::SampleId::new(id).unwrap();
        let order = ["s4", "s2", "s3", "s5"];
        let truth_order = ["s5", "s3", "s2", "s4"];
        let actual = BTreeMap::from([
            ("s4", vec![10.0, 100.0]),
            ("s2", vec![12.0, 300.0]),
            ("s3", vec![14.0, 200.0]),
            ("s5", vec![16.0, 400.0]),
        ]);
        (
            PredictionBlock {
                prediction_id: None,
                producer_node: NodeId::new("model:report").unwrap(),
                producer_port: Some("pred".into()),
                partition: PredictionPartition::Validation,
                fold_id: Some(FoldId::new("holdout").unwrap()),
                sample_ids: order.iter().map(|id| sample(id)).collect(),
                values: vec![
                    vec![11.0, 110.0],
                    vec![11.0, 290.0],
                    vec![15.0, 230.0],
                    vec![15.0, 370.0],
                ]
                .into(),
                target_names: vec!["protein".into(), "moisture".into()],
            },
            RegressionTargetBlock {
                level: PredictionLevel::Sample,
                unit_ids: truth_order
                    .iter()
                    .map(|id| PredictionUnitId::Sample(sample(id)))
                    .collect(),
                values: truth_order.iter().map(|id| actual[id].clone()).collect(),
                validity_masks: None,
                target_names: vec!["protein".into(), "moisture".into()],
            },
        )
    }

    fn column(
        block: &PredictionBlock,
        truth: &RegressionTargetBlock,
        index: usize,
    ) -> (PredictionBlock, RegressionTargetBlock) {
        let mut scalar = block.clone();
        scalar.values = block.values.iter().map(|row| vec![row[index]]).collect();
        scalar.target_names = vec![block.target_names[index].clone()];
        let mut target = truth.clone();
        target.values = truth.values.iter().map(|row| vec![row[index]]).collect();
        target.target_names = vec![truth.target_names[index].clone()];
        (scalar, target)
    }

    #[test]
    fn per_target_reports_apply_v1_to_each_named_target_without_pooling() {
        let (block, truth) = two_target_blocks();
        let reports = score_regression_prediction_block_per_target(&block, &truth).unwrap();
        assert_eq!(reports.len(), 2);
        // Literal population values, each in its own unit.
        let protein = serde_json::json!({
            "rmse": 1.0, "bias": 0.0, "r2": 1.0 - 4.0 / 20.0,
            "rpd": (20.0f64 / 4.0).sqrt() / 1.0, "rpiq": 3.0
        });
        let moisture_rmse = (2000.0f64 / 4.0).sqrt();
        let moisture = serde_json::json!({
            "rmse": moisture_rmse, "bias": 0.0, "r2": 1.0 - 2000.0 / 50000.0,
            "rpd": (50000.0f64 / 4.0).sqrt() / moisture_rmse, "rpiq": 150.0 / moisture_rmse
        });
        for (index, (report, expected)) in reports.iter().zip([protein, moisture]).enumerate() {
            assert_eq!(serde_json::to_value(&report.metrics).unwrap(), expected);
            assert!(report.undefined_metrics.is_empty());
            assert_eq!(report.target_width, 1);
            assert_eq!(report.target_names, vec![block.target_names[index].clone()]);
            assert_eq!(report.row_count, 4);
            assert_eq!(
                report.metric_profile.as_deref(),
                Some(POPULATION_RMSE_RATIOS_PROFILE)
            );
            // Exactly the unchanged v1 report of that scalar target column.
            let (scalar, target) = column(&block, &truth, index);
            assert_eq!(
                *report,
                score_regression_prediction_block_with_profile(
                    &scalar,
                    &target,
                    RegressionReportProfile::PopulationRmseRatiosV1
                )
                .unwrap()
            );
            // And the generic native per-output RMSE component, bit for bit.
            let native =
                score_regression_prediction_block(&block, &truth, &[RegressionMetricKind::Rmse])
                    .unwrap();
            assert_eq!(
                native.metrics[&format!("rmse:{}", block.target_names[index])].to_bits(),
                report.metrics["rmse"].to_bits()
            );
        }
        // The native aggregate is the catalog's per-output mean, not a pooled cell RMSE.
        let native =
            score_regression_prediction_block(&block, &truth, &[RegressionMetricKind::Rmse])
                .unwrap();
        assert_eq!(
            native.metrics["rmse"].to_bits(),
            ((1.0 + moisture_rmse) / 2.0).to_bits()
        );
        assert_ne!(native.metrics["rmse"], ((4.0 + 2000.0) / 8.0f64).sqrt());
        // A rescaled target (g/kg -> mg/kg) never changes another target's report.
        let mut rescaled = (block.clone(), truth.clone());
        for row in rescaled.0.values.iter_mut() {
            row[1] *= 1000.0;
        }
        for row in rescaled.1.values.iter_mut() {
            row[1] *= 1000.0;
        }
        let rescaled_reports =
            score_regression_prediction_block_per_target(&rescaled.0, &rescaled.1).unwrap();
        assert_eq!(rescaled_reports[0], reports[0]);
        assert_eq!(
            rescaled_reports[1].metrics["rmse"].to_bits(),
            (2_000_000_000.0f64 / 4.0).sqrt().to_bits()
        );
        // One named target: identical to the v1 profile report.
        let (scalar, target) = column(&block, &truth, 1);
        assert_eq!(
            score_regression_prediction_block_per_target(&scalar, &target).unwrap(),
            vec![score_regression_prediction_block_with_profile(
                &scalar,
                &target,
                RegressionReportProfile::PopulationRmseRatiosV1
            )
            .unwrap()]
        );
        // The v1 profile still refuses several targets with its exact message.
        assert_eq!(
            score_regression_prediction_block_with_profile(
                &block,
                &truth,
                RegressionReportProfile::PopulationRmseRatiosV1
            )
            .unwrap_err()
            .to_string(),
            DagMlError::OofValidation(
                "population RMSE ratio report requires one sample-level scalar target".into()
            )
            .to_string()
        );
        // The report-set ID never becomes a single report profile.
        assert!(score_regression_prediction_block_with_profile(
            &block,
            &truth,
            RegressionReportProfile::PopulationRmseRatiosPerTargetV1
        )
        .unwrap_err()
        .to_string()
        .contains("one report per target"));
        assert_eq!(
            serde_json::to_value(RegressionReportProfile::PopulationRmseRatiosPerTargetV1).unwrap(),
            serde_json::json!(POPULATION_RMSE_RATIOS_PER_TARGET_PROFILE)
        );
    }

    #[test]
    fn per_target_reports_refuse_positional_incomplete_or_ambiguous_targets() {
        let (block, truth) = two_target_blocks();
        let refused = |block: &PredictionBlock, truth: &RegressionTargetBlock, text: &str| {
            let error = score_regression_prediction_block_per_target(block, truth)
                .unwrap_err()
                .to_string();
            assert!(error.contains(text), "{error}");
        };
        let names = "explicit unique target names";
        let mut unnamed = block.clone();
        unnamed.target_names.clear();
        refused(&unnamed, &truth, names);
        let mut unnamed_truth = truth.clone();
        unnamed_truth.target_names.clear();
        refused(&block, &unnamed_truth, names);
        let mut duplicate = (block.clone(), truth.clone());
        duplicate.0.target_names[1] = "protein".into();
        duplicate.1.target_names[1] = "protein".into();
        refused(&duplicate.0, &duplicate.1, names);
        let mut blank = (block.clone(), truth.clone());
        blank.0.target_names[0] = " ".into();
        blank.1.target_names[0] = " ".into();
        refused(&blank.0, &blank.1, names);
        // Target identity is the name, never the column position.
        let mut swapped = truth.clone();
        swapped.target_names.reverse();
        refused(&block, &swapped, "target names differ");
        let mut narrow = truth.clone();
        narrow.values = narrow.values.iter().map(|row| [row[0]]).collect();
        narrow.target_names.truncate(1);
        refused(&block, &narrow, "prediction width");
        let mut masked = truth.clone();
        masked.validity_masks = Some(vec![vec![true, true]; 4]);
        masked.validity_masks.as_mut().unwrap()[2][1] = false;
        refused(&block, &masked, "masked regression targets are unsupported");
        let mut foreign = truth.clone();
        foreign.unit_ids[0] = PredictionUnitId::Sample(crate::ids::SampleId::new("s9").unwrap());
        refused(&block, &foreign, "report target");
        let mut nonfinite = block.clone();
        nonfinite.values[3][1] = f64::NAN;
        refused(&nonfinite, &truth, "non-finite");
    }
}
