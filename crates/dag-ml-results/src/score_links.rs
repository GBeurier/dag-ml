//! Optional report links for sample-level V2 projections. The original
//! ScoreSet remains the byte-authoritative input to the manifest digest.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{
    metrics::{ScoreReportKey, ScoreSet},
    oof::PredictionPartition,
    policy::PredictionLevel,
    ArtifactRef, ControllerId, LineageId, NodeId, Phase, RunId, VariantId,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{validation, NativePredictionRow, NativeResultsView, Result};

impl NativeResultsView {
    /// Controller of an artifact-only REFIT linked to genuine validation rows.
    /// The reader verifies this provenance independently of measured REFITs.
    pub fn refit_lineage_controller(&self, producer: &str, variant: &str) -> Option<(&str, &str)> {
        let record = self.manifest.get("refit_lineage")?;
        if record["node_id"] != producer || record["variant_id"] != variant {
            return None;
        }
        Some((
            record.get("controller_id")?.as_str()?,
            record.get("controller_version")?.as_str()?,
        ))
    }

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
        self.linked_refit_outputs()
            .any(|(node, _, id)| node == producer && id == variant)
    }

    /// Iterate over the producer, port and variant of each measured REFIT row.
    /// Train and test measurements may identify the same fitted output.
    pub fn linked_refit_outputs(&self) -> impl Iterator<Item = (&str, Option<&str>, &str)> {
        self.predictions.iter().filter_map(|row| {
            let links = row.score_links.as_ref()?;
            let (link, partition) = match row.partition.as_str() {
                "train" => (links.train.as_ref()?, PredictionPartition::Final),
                "test" => (links.test.as_ref()?, PredictionPartition::Test),
                _ => return None,
            };
            let report = &link.report;
            let variant = report.variant_id.as_ref()?.as_str();
            (row.arrays_present
                && row.fold_id == "final"
                && row.variant_id == variant
                && link.purpose == ScorePurpose::Measurement
                && report.partition == partition
                && report.fold_id.is_none())
            .then_some((
                report.producer_node.as_str(),
                report.producer_port.as_deref(),
                variant,
            ))
        })
    }
}

/// Manifest profile for a complete column of linked sample-level rows.
pub const SCORE_LINKS_SCHEMA: &str = "dag-ml.score-links.v1";
/// Linked profile that also stores an explicit per-target `y_true_mask` column.
/// Readers of the dense profile reject it instead of reading placeholders as truth.
pub const SCORE_LINKS_V2_SCHEMA: &str = "dag-ml.score-links.v2";
/// Linked physical samples and independent units. Includes the validity column
/// even for dense targets, where its lists are empty.
pub const SCORE_LINKS_V3_SCHEMA: &str = "dag-ml.score-links.v3";

/// Does the manifest declare the linked profile with per-target truth validity?
pub(super) fn has_target_mask(manifest: &Value) -> bool {
    manifest
        .get("score_links")
        .is_some_and(|value| value == SCORE_LINKS_V2_SCHEMA || value == SCORE_LINKS_V3_SCHEMA)
}

/// A mask describes the row's own truth array. Hidden entries are canonical
/// `+0.0` placeholders, never observations; nothing is rescored here.
fn validate_target_mask(row: &NativePredictionRow, mask: &[bool]) -> Result<()> {
    if !row.arrays_present
        || row.y_true.is_empty()
        || row.y_true_shape != row.y_pred_shape
        || mask.len() != row.y_true.len()
        || row.y_pred.len() != row.y_true.len()
    {
        return Err(validation(
            "y_true_mask requires truth and prediction arrays of its exact shape",
        ));
    }
    if row
        .y_true
        .iter()
        .zip(mask)
        .any(|(value, observed)| !value.is_finite() || (!observed && value.to_bits() != 0))
    {
        return Err(validation(
            "y_true_mask requires finite observed truth and a canonical 0.0 for every hidden value",
        ));
    }
    Ok(())
}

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

impl NativePredictionRow {
    /// Predictions of test rows that have no known target, so no score measures them.
    pub(super) fn is_unscored_test(&self) -> bool {
        let hidden = |mask: &Vec<bool>| !mask.contains(&true);
        self.partition == "test"
            && self.arrays_present
            && self.y_true_mask.as_ref().is_some_and(hidden)
            && self
                .score_links
                .as_ref()
                .is_some_and(|links| links.test.is_none())
    }

    /// The report of the row. An unscored test row has the one of its model on its
    /// training rows.
    pub(super) fn primary_score_link(&self) -> Option<&ScoreLink> {
        let links = self.score_links.as_ref()?;
        match self.partition.as_str() {
            "train" => links.train.as_ref(),
            "val" => links.val.as_ref(),
            "test" if self.is_unscored_test() => links.train.as_ref(),
            "test" => links.test.as_ref(),
            _ => None,
        }
    }
}

/// Frozen identity projection of the original execution record. It contains
/// neither a runtime handle nor a second source of metric values. The run ID
/// is controller provenance and can differ from the storage identifier.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RefitLineage {
    schema: String,
    #[serde(rename = "record_id")]
    _record_id: LineageId,
    #[serde(rename = "run_id")]
    _run_id: RunId,
    node_id: NodeId,
    phase: Phase,
    controller_id: ControllerId,
    controller_version: String,
    variant_id: VariantId,
    params_fingerprint: String,
    artifact: ArtifactRef,
}

fn validate_refit_lineage(
    manifest: &Value,
    scores: &ScoreSet,
    rows: &[NativePredictionRow],
) -> Result<()> {
    let Some(value) = manifest.get("refit_lineage") else {
        return Ok(());
    };
    let record = RefitLineage::deserialize(value)
        .map_err(|error| validation(format!("invalid REFIT lineage: {error}")))?;
    if record.schema != "dag-ml.refit-lineage.v1"
        || record.phase != Phase::Refit
        || record.controller_version.trim().is_empty()
        || record.params_fingerprint.trim().is_empty()
        || record.artifact.controller_id != record.controller_id
        || manifest["selected_variant_id"] != record.variant_id.as_str()
    {
        return Err(validation("inconsistent REFIT lineage"));
    }
    record
        .artifact
        .validate()
        .map_err(|error| validation(format!("invalid REFIT artifact: {error}")))?;
    if scores.reports.iter().any(|report| {
        report.producer_node == record.node_id
            && report.variant_id.as_ref() == Some(&record.variant_id)
            && report.fold_id.is_none()
            && matches!(
                report.partition,
                PredictionPartition::Final | PredictionPartition::Test
            )
    }) {
        return Err(validation("artifact-only REFIT has a terminal measurement"));
    }
    if !rows.iter().any(|row| {
        row.arrays_present
            && row.partition == "val"
            && row.variant_id == record.variant_id.as_str()
            && row
                .score_links
                .as_ref()
                .and_then(|links| links.val.as_ref())
                .is_some_and(|link| {
                    link.purpose == ScorePurpose::Measurement
                        && link.report.producer_node == record.node_id
                        && link.report.variant_id.as_ref() == Some(&record.variant_id)
                        && link.report.partition == PredictionPartition::Validation
                        && link
                            .report
                            .fold_id
                            .as_ref()
                            .is_some_and(|fold| !matches!(fold.as_str(), "avg" | "w_avg" | "macro"))
                })
    }) {
        return Err(validation("artifact-only REFIT lacks measured validation"));
    }
    Ok(())
}

pub(super) fn validate(
    manifest: &Value,
    raw: &Value,
    rows: &[NativePredictionRow],
) -> Result<Option<super::units::UnitEvidence>> {
    let linked = manifest.get("score_links").is_some();
    super::classification::validate(manifest, rows)?;
    if rows.iter().any(|row| row.score_links.is_some() != linked) || (linked && rows.is_empty()) {
        return Err(validation(
            "manifest.score_links must agree with every prediction row",
        ));
    }
    // V2 currently exists only to carry masks; absence would make it a
    // disguised dense projection.
    if manifest.get("independent_units").is_none()
        && rows.iter().any(|row| row.independent_units.is_some())
    {
        return Err(validation(
            "independent-unit block without manifest membership",
        ));
    }
    if manifest.get("independent_units").is_none()
        && has_target_mask(manifest) != rows.iter().any(|row| row.y_true_mask.is_some())
    {
        return Err(validation(format!(
            "y_true_mask requires manifest.score_links {SCORE_LINKS_V2_SCHEMA:?} with at least one masked row"
        )));
    }
    for row in rows {
        if let Some(mask) = &row.y_true_mask {
            validate_target_mask(row, mask)?;
        }
    }
    if !linked {
        if manifest.get("refit_lineage").is_some() {
            return Err(validation("REFIT lineage requires linked validation rows"));
        }
        return Ok(None);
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
        let primary = row
            .primary_score_link()
            .ok_or_else(|| validation("missing primary score link"))?;
        if row.arrays_present
            && !row.is_unscored_test()
            && (primary.purpose != ScorePurpose::Measurement || !primaries.insert(&primary.report))
        {
            return Err(validation(
                "array rows require a unique primary measurement",
            ));
        }
        let indicator = super::classification::is_indicator(manifest, row);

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
            // Pooled binary scores belong exactly to the scope's indicator rows.
            if (report.metric_profile.as_deref()
                == Some(super::classification::BINARY_TARGETS_PROFILE))
                != indicator
            {
                return Err(validation(
                    "binary indicator rows and binary target classification reports must link only each other",
                ));
            }
            if manifest.get("classification_axes").is_some()
                && row.task_type == "classification"
                && report.target_domain.is_some()
            {
                return Err(validation(
                    "fold-specific target domains cannot use a fixed vocabulary",
                ));
            }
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
    validate_refit_lineage(manifest, &scores, rows)?;
    super::units::UnitEvidence::from_scores(manifest, scores)
}
