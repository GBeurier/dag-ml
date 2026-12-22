//! An optional, fixed training vocabulary for a linked nominal output.
//! Integer names travel as canonical decimals to survive JSON bindings.

use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{metrics::probability_class, oof::PredictionPartition, ClassVocabulary};
use serde::Deserialize;
use serde_json::Value;

use super::{validation, NativePredictionRow, NativeResultsView, Result};

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Ensemble {
    HardVote,
    MeanProbability,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Axis {
    schema_version: u32,
    producer_node: String,
    producer_port: Option<String>,
    variant_id: String,
    label_type: String,
    class_labels: Vec<usize>,
    label_names: Vec<String>,
    /// Schema 2 extends only the Test truth dictionary, after the last fitted ID.
    #[serde(default)]
    held_out_label_names: Vec<String>,
    ensemble: Ensemble,
}

type Scope<'a> = (&'a str, Option<&'a str>, &'a str);

impl Axis {
    fn scope(&self) -> Scope<'_> {
        (
            &self.producer_node,
            self.producer_port.as_deref(),
            &self.variant_id,
        )
    }

    fn vocabulary(&self) -> Result<ClassVocabulary> {
        if !matches!(
            (self.schema_version, self.held_out_label_names.is_empty()),
            (1, true) | (2, false)
        ) {
            return Err(validation(
                "invalid class axis version for the held-out dictionary",
            ));
        }
        let decode = |name: &String| match self.label_type.as_str() {
            "str" => Ok(Value::String(name.clone())),
            "int64" => name
                .parse::<i64>()
                .ok()
                .filter(|value| value.to_string() == *name)
                .map(Value::from)
                .ok_or_else(|| validation("class names require canonical signed int64 decimals")),
            _ => Err(validation("unknown class label type")),
        };
        if !self.held_out_label_names.is_empty() {
            let mut names = self.label_names.iter().collect::<BTreeSet<_>>();
            for name in &self.held_out_label_names {
                decode(name)?;
                if !names.insert(name) {
                    return Err(validation(
                        "held-out labels must be unique and absent from training",
                    ));
                }
            }
        }
        let vocabulary = ClassVocabulary {
            schema_version: 1,
            class_labels: self.class_labels.clone(),
            label_names: self
                .label_names
                .iter()
                .map(decode)
                .collect::<Result<Vec<_>>>()?,
        };
        vocabulary
            .validate()
            .map_err(|error| validation(format!("invalid class vocabulary: {error}")))?;
        Ok(vocabulary)
    }

    fn check(&self, row: &NativePredictionRow, observed: &mut BTreeSet<usize>) -> Result<()> {
        let count = row.y_pred.len();
        let width = self.class_labels.len();
        if row.task_type != "classification"
            || row.target_width != 1
            || !row.arrays_present
            || count == 0
            || count != row.y_true.len()
            || row.y_true_mask.is_some()
            || row
                .y_pred
                .iter()
                .any(|value| value.fract() != 0.0 || *value < 0.0 || *value >= width as f64)
        {
            return Err(validation(
                "class decisions and truth must be observed IDs on the declared axis",
            ));
        }
        let primary = row.primary_score_link().expect("checked linked row");
        let held_out =
            row.partition == "test" && primary.report.partition == PredictionPartition::Test;
        for &value in &row.y_true {
            if value.fract() != 0.0 || value < 0.0 {
                return Err(validation("class truth must contain observed class IDs"));
            }
            if value >= width as f64 {
                if !held_out || value >= (width + self.held_out_label_names.len()) as f64 {
                    return Err(validation("class truth is outside its measured vocabulary"));
                }
                observed.insert(value as usize);
            }
        }
        let soft = self.ensemble == Ensemble::MeanProbability;
        if !soft {
            if !row.y_proba.is_empty() || !row.y_proba_shape.is_empty() {
                return Err(validation("a hard-vote output has no probability columns"));
            }
            return Ok(());
        }
        if row.y_proba_shape != [count as i64, width as i64] {
            return Err(validation(
                "class probabilities must cover the exact sample and vocabulary axes",
            ));
        }
        let ensemble = matches!(
            primary.report.partition,
            PredictionPartition::Train | PredictionPartition::Test
        ) && matches!(
            primary.report.fold_id.as_ref().map(|id| id.as_str()),
            Some("avg" | "w_avg")
        );
        for (probabilities, point) in row.y_proba.chunks_exact(width).zip(&row.y_pred) {
            let best = probability_class(probabilities.iter().copied())
                .map_err(|error| validation(format!("invalid probability row: {error}")))?;
            if ensemble && *point != best as f64 {
                return Err(validation(
                    "soft class decision differs from the aligned probability mean",
                ));
            }
        }
        Ok(())
    }
}

fn scope(row: &NativePredictionRow) -> Option<Scope<'_>> {
    let report = &row.primary_score_link()?.report;
    Some((
        report.producer_node.as_str(),
        report.producer_port.as_deref(),
        &row.variant_id,
    ))
}

impl NativeResultsView {
    /// Recover the typed vocabulary for the exact producer, output port and
    /// variant. Large int64 labels never pass through floating-point values.
    pub fn classification_vocabulary(
        &self,
        row: &NativePredictionRow,
    ) -> Result<Option<ClassVocabulary>> {
        self.classification_axis(row)
            .map(|axis| {
                Axis::deserialize(axis)
                    .map_err(|error| {
                        validation(format!("invalid fixed classification axis: {error}"))
                    })?
                    .vocabulary()
            })
            .transpose()
    }

    /// Resolve a linked prediction's fixed class axis without loading any estimator.
    /// A target-domain report has its own fold-specific interpretation instead.
    pub fn classification_axis(&self, row: &NativePredictionRow) -> Option<&Value> {
        let (node, port, variant) = scope(row)?;
        self.manifest
            .get("classification_axes")?
            .as_array()?
            .iter()
            .find(|axis| {
                axis["producer_node"] == node
                    && axis["producer_port"].as_str() == port
                    && axis["variant_id"] == variant
            })
    }
}

pub(super) fn validate(manifest: &Value, rows: &[NativePredictionRow]) -> Result<()> {
    let Some(raw) = manifest.get("classification_axes") else {
        return Ok(());
    };
    let axes = Vec::<Axis>::deserialize(raw)
        .map_err(|error| validation(format!("invalid fixed classification axes: {error}")))?;
    let mut by_scope = BTreeMap::new();
    if axes.is_empty() {
        return Err(validation("empty classification axes"));
    }
    for axis in &axes {
        axis.vocabulary()?;
        if by_scope.insert(axis.scope(), axis).is_some() {
            return Err(validation("ambiguous classification axis"));
        }
    }
    let mut seen = BTreeMap::new();
    for row in rows {
        let key = scope(row)
            .ok_or_else(|| validation("classification axes require linked sample rows"))?;
        if let Some(axis) = by_scope.get(&key) {
            axis.check(row, seen.entry(key).or_default())?;
        } else if row.task_type == "classification" || !row.y_proba.is_empty() {
            return Err(validation("unbound classification output"));
        }
    }
    if seen.len() != by_scope.len() {
        return Err(validation(
            "classification axis has no matching sample rows",
        ));
    }
    if seen
        .iter()
        .any(|(key, labels)| labels.len() != by_scope[key].held_out_label_names.len())
    {
        return Err(validation(
            "unobserved labels in the held-out class dictionary",
        ));
    }
    Ok(())
}
