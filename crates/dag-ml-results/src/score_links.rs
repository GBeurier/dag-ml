//! Optional report links for sample-level V2 projections. The original
//! ScoreSet remains the byte-authoritative input to the manifest digest.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{
    metrics::{ScoreReportKey, ScoreSet},
    oof::PredictionPartition,
    policy::PredictionLevel,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{validation, NativePredictionRow, NativeResultsView, Result};

impl NativeResultsView {
    /// Does this producer report an off-fold REFIT output for the named variant?
    ///
    /// Linked projections must expose the actual terminal measurement. A
    /// base model's final report can be present without its prediction rows.
    /// Unlinked views can establish only an unambiguous training REFIT.
    pub fn has_refit_output(&self, producer: &str, variant: &str) -> bool {
        if self.manifest.get("score_links").is_none() {
            let Some(reports) = self.score_set["reports"].as_array() else {
                return false;
            };
            let mut finals = reports
                .iter()
                .filter(|r| {
                    r["variant_id"] == variant
                        && r["partition"] == "final"
                        && r["fold_id"].is_null()
                })
                .peekable();
            return finals.peek().is_some() && finals.all(|r| r["producer_node"] == producer);
        }
        self.predictions.iter().any(|row| {
            let Some(links) = &row.score_links else {
                return false;
            };
            let (Some(link), partition) = (match row.partition.as_str() {
                "train" => (&links.train, PredictionPartition::Final),
                "test" => (&links.test, PredictionPartition::Test),
                _ => return false,
            }) else {
                return false;
            };
            row.arrays_present
                && row.fold_id == "final"
                && row.variant_id == variant
                && link.purpose == ScorePurpose::Measurement
                && link.report.partition == partition
                && link.report.fold_id.is_none()
                && link.report.producer_node.as_str() == producer
                && link
                    .report
                    .variant_id
                    .as_ref()
                    .is_some_and(|id| id.as_str() == variant)
        })
    }
}

/// Manifest profile for a complete column of linked sample-level rows.
pub const SCORE_LINKS_SCHEMA: &str = "dag-ml.score-links.v1";

/// Why a score appears alongside a prediction.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ScorePurpose {
    /// A measurement on the referenced report's own population.
    Measurement,
    /// Validation evidence used by the publisher for model selection.
    ModelSelection,
}

/// One reference into the run's authoritative ScoreSet.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreLink {
    pub report: ScoreReportKey,
    pub purpose: ScorePurpose,
}

/// A closed set of score roles matching the fields in [`NativePredictionRow`].
#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreLinks {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub train: Option<ScoreLink>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub val: Option<ScoreLink>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub test: Option<ScoreLink>,
}

pub(super) fn validate(manifest: &Value, raw: &Value, rows: &[NativePredictionRow]) -> Result<()> {
    let linked = manifest.get("score_links").is_some();
    if rows.iter().any(|row| row.score_links.is_some() != linked) || (linked && rows.is_empty()) {
        return Err(validation(
            "manifest.score_links must agree with every prediction row",
        ));
    }
    if !linked {
        return Ok(());
    }

    // Deserialize from a borrow. Keep unknown host metadata out of the
    // authoritative ScoreSet and never project values back into its wire.
    let scores = ScoreSet::deserialize(raw)
        .map_err(|error| validation(format!("invalid linked ScoreSet: {error}")))?;
    scores
        .validate()
        .map_err(|error| validation(format!("invalid linked ScoreSet: {error}")))?;
    let reports: BTreeMap<_, _> = scores
        .reports
        .iter()
        .map(|report| (report.key(), report))
        .collect();
    let mut primaries = BTreeSet::new();
    for row in rows {
        let links = row.score_links.as_ref().expect("checked profile");
        let primary = match row.partition.as_str() {
            "train" => &links.train,
            "val" => &links.val,
            "test" => &links.test,
            _ => return Err(validation("unsupported linked prediction partition")),
        }
        .as_ref()
        .ok_or_else(|| validation("missing primary score link"))?;
        if row.arrays_present
            && (primary.purpose != ScorePurpose::Measurement || !primaries.insert(&primary.report))
        {
            return Err(validation(
                "array rows require a unique primary measurement",
            ));
        }

        let roles = [
            ("train", &links.train, row.train_score),
            ("val", &links.val, row.val_score),
            ("test", &links.test, row.test_score),
        ];
        if row.scores.len() != roles.iter().filter(|(_, link, _)| link.is_some()).count() {
            return Err(validation(
                "score links must cover exactly the displayed score roles",
            ));
        }
        for (role, link, scalar) in roles {
            let Some(link) = link else {
                if scalar.is_some() || row.scores.contains_key(role) {
                    return Err(validation("displayed score has no link"));
                }
                continue;
            };
            let key = &link.report;
            let report = reports
                .get(key)
                .ok_or_else(|| validation("unresolved score link"))?;
            use PredictionPartition::*;
            if !matches!(
                (role, &key.partition),
                ("train", Train | Final) | ("val", Validation) | ("test", Test)
            ) || (link.purpose == ScorePurpose::ModelSelection && role != "val")
            {
                return Err(validation("score link has the wrong partition or purpose"));
            }
            if key.level != PredictionLevel::Sample
                || key.producer_node != primary.report.producer_node
                || key.producer_port != primary.report.producer_port
                || key
                    .variant_id
                    .as_ref()
                    .is_some_and(|id| id.as_str() != row.variant_id)
                || report.target_names != row.target_names
                || i64::try_from(report.target_width).ok() != Some(row.target_width)
            {
                return Err(validation(
                    "score link disagrees with producer, variant, level or target axis",
                ));
            }
            if row.arrays_present
                && row.partition == role
                && (row.y_pred_shape.first().copied() != i64::try_from(report.row_count).ok()
                    || row.sample_indices.len() != report.row_count
                    || row.sample_ids.as_ref().map(Vec::len) != Some(report.row_count))
            {
                return Err(validation("primary score link disagrees with sample count"));
            }
            let displayed = row
                .scores
                .get(role)
                .and_then(Value::as_object)
                .ok_or_else(|| validation("missing displayed metric dictionary for score link"))?;
            if displayed.iter().any(|(metric, value)| {
                value.as_f64().is_none_or(|v| {
                    report.metrics.get(metric).map(|x| x.to_bits()) != Some(v.to_bits())
                })
            }) || scalar.map(f64::to_bits)
                != displayed
                    .get(&row.metric)
                    .and_then(Value::as_f64)
                    .map(f64::to_bits)
            {
                return Err(validation(
                    "displayed metric does not match linked score report",
                ));
            }
        }
    }
    Ok(())
}
