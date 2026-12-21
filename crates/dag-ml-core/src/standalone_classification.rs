//! Host-declared standalone classification, independent of an execution plan.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::validate_labels;
use crate::class_vocabulary::{valid_probability_row, ClassVocabulary};
use crate::error::{DagMlError, Result};

pub const STANDALONE_CLASSIFICATION_PREDICTION_PROFILE: &str =
    "dag-ml.standalone-classification-prediction.v1";
pub const STANDALONE_CLASSIFICATION_PREDICTION_SCHEMA_VERSION: u32 = 1;

/// Optional complete probability rows over an explicitly ordered class axis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneClassificationProbabilitiesV1 {
    /// Each vocabulary ID appears once. This order labels the matrix columns.
    pub class_ids: Vec<usize>,
    /// One normalized distribution per prediction row, in the same row order.
    pub values: Vec<Vec<f64>>,
}

/// One target's standalone classification output in the host's row order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandaloneClassificationPredictionBlockV1 {
    pub schema_version: u32,
    pub target_name: Option<String>,
    /// Optional unique user labels, distinct from coordinator sample IDs.
    pub sample_labels: Option<Vec<String>>,
    /// Authoritative class IDs and their original string or int64 labels.
    pub vocabulary: ClassVocabulary,
    pub predicted_class_ids: Vec<usize>,
    /// Optional observed truth, with one class ID for every prediction row.
    pub observed_class_ids: Option<Vec<usize>>,
    pub probabilities: Option<StandaloneClassificationProbabilitiesV1>,
}

impl StandaloneClassificationPredictionBlockV1 {
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != STANDALONE_CLASSIFICATION_PREDICTION_SCHEMA_VERSION {
            return refuse(format!(
                "unsupported schema version {}",
                self.schema_version
            ));
        }
        let row_count = self.predicted_class_ids.len();
        if row_count == 0 {
            return refuse("predicted_class_ids must be nonempty");
        }
        validate_labels(
            "target name",
            self.target_name.as_ref().map(std::slice::from_ref),
            1,
        )
        .or_else(refuse)?;
        validate_labels("sample labels", self.sample_labels.as_deref(), row_count)
            .or_else(refuse)?;
        self.vocabulary.validate()?;
        let class_count = self.vocabulary.class_labels.len();
        if self.predicted_class_ids.iter().any(|id| *id >= class_count) {
            return refuse("predicted_class_ids contains a class outside the vocabulary");
        }
        if let Some(truth) = &self.observed_class_ids {
            if truth.len() != row_count || truth.iter().any(|id| *id >= class_count) {
                return refuse("observed_class_ids must contain an admitted class for every row");
            }
        }
        if let Some(probabilities) = &self.probabilities {
            let ids: BTreeSet<_> = probabilities.class_ids.iter().copied().collect();
            if probabilities.class_ids.len() != class_count
                || !ids.iter().copied().eq(0..class_count)
            {
                return refuse("probability class_ids must be a complete vocabulary permutation");
            }
            if probabilities.values.len() != row_count
                || probabilities
                    .values
                    .iter()
                    .any(|row| !valid_probability_row(row, class_count))
            {
                return refuse(
                    "probabilities require one complete normalized distribution per row",
                );
            }
        }
        Ok(())
    }
}

/// A verified immutable standalone classification observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "ResultWire")]
pub struct StandaloneClassificationPredictionV1 {
    prediction: StandaloneClassificationPredictionBlockV1,
    result_fingerprint: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResultWire {
    prediction: StandaloneClassificationPredictionBlockV1,
    result_fingerprint: String,
}

impl TryFrom<ResultWire> for StandaloneClassificationPredictionV1 {
    type Error = DagMlError;

    fn try_from(wire: ResultWire) -> Result<Self> {
        let result = Self::admit(wire.prediction)?;
        if wire.result_fingerprint != result.result_fingerprint {
            return refuse("result fingerprint does not match its content");
        }
        Ok(result)
    }
}

impl StandaloneClassificationPredictionV1 {
    /// Admit supplied values without computing decisions, probabilities or scores.
    pub fn admit(prediction: StandaloneClassificationPredictionBlockV1) -> Result<Self> {
        prediction.validate()?;
        // Hash the profile and typed block together. This JSON preserves i64
        // class names exactly, including values outside binary64's range.
        let bytes =
            serde_json::to_vec(&(STANDALONE_CLASSIFICATION_PREDICTION_PROFILE, &prediction))?;
        let result_fingerprint = format!("{:x}", Sha256::digest(bytes));
        Ok(Self {
            prediction,
            result_fingerprint,
        })
    }

    pub fn prediction(&self) -> &StandaloneClassificationPredictionBlockV1 {
        &self.prediction
    }

    /// SHA-256 of the compact JSON pair [profile, typed prediction block].
    pub fn result_fingerprint(&self) -> &str {
        &self.result_fingerprint
    }
}

fn refuse<T>(reason: impl std::fmt::Display) -> Result<T> {
    Err(DagMlError::RuntimeValidation(format!(
        "standalone classification prediction: {reason}"
    )))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn block() -> StandaloneClassificationPredictionBlockV1 {
        serde_json::from_value(json!({
            "schema_version": 1,
            "target_name": "grade",
            "sample_labels": ["lot.Z", "Thé vert n° 12"],
            "vocabulary": {
                "schema_version": 1,
                "class_labels": [0, 1, 2],
                "label_names": ["Acide", "Doux", "Équilibré"]
            },
            "predicted_class_ids": [1, 0],
            "observed_class_ids": [2, 0],
            "probabilities": {"class_ids": [2, 0, 1], "values": [[0.6, 0.1, 0.3], [0.0, 0.9, 0.1]]}
        }))
        .unwrap()
    }

    #[test]
    fn standalone_classification_preserves_labels_truth_and_probability_order() {
        let block = block();
        let admitted = StandaloneClassificationPredictionV1::admit(block.clone()).unwrap();
        let wire = serde_json::to_vec(&admitted).unwrap();
        let reloaded: StandaloneClassificationPredictionV1 = serde_json::from_slice(&wire).unwrap();
        assert_eq!(reloaded.prediction(), &block);
        assert_eq!(reloaded.result_fingerprint(), admitted.result_fingerprint());

        let mut tampered = serde_json::to_value(&admitted).unwrap();
        tampered["prediction"]["probabilities"]["class_ids"] = json!([0, 1, 2]);
        assert!(serde_json::from_value::<StandaloneClassificationPredictionV1>(tampered).is_err());
    }

    #[test]
    fn standalone_classification_keeps_exact_int64_names_and_optional_values() {
        let mut block = block();
        block.vocabulary.label_names = vec![
            json!(i64::MIN),
            json!(9_007_199_254_740_993_i64),
            json!(i64::MAX),
        ];
        block.observed_class_ids = None;
        block.probabilities = None;
        let admitted = StandaloneClassificationPredictionV1::admit(block.clone()).unwrap();
        let wire = serde_json::to_string(&admitted).unwrap();
        let reloaded: StandaloneClassificationPredictionV1 = serde_json::from_str(&wire).unwrap();
        assert_eq!(reloaded.prediction(), &block);

        block.vocabulary.label_names[1] = json!(9_007_199_254_740_992_i64);
        let adjacent = StandaloneClassificationPredictionV1::admit(block).unwrap();
        assert_ne!(adjacent.result_fingerprint(), admitted.result_fingerprint());
    }

    #[test]
    fn standalone_classification_refuses_inconsistent_axes_and_probabilities() {
        let original = serde_json::to_value(block()).unwrap();
        for (field, invalid) in [
            ("schema_version", json!(2)),
            ("sample_labels", json!(["lot.Z", "lot.Z"])),
            ("target_name", json!(" grade")),
            ("predicted_class_ids", json!([3, 0])),
            ("observed_class_ids", json!([2])),
            ("observed_class_ids", json!([3, 0])),
            (
                "probabilities",
                json!({"class_ids": [2, 2, 1], "values": [[0.6, 0.1, 0.3], [0.0, 0.9, 0.1]]}),
            ),
            (
                "probabilities",
                json!({"class_ids": [2, 0, 1], "values": [[0.6, 0.1, 0.3]]}),
            ),
            (
                "probabilities",
                json!({"class_ids": [2, 0, 1], "values": [[0.6, 0.1, 0.3], [0.0, 0.9, 0.2]]}),
            ),
            (
                "probabilities",
                json!({"class_ids": [2, 0, 1], "values": [[0.6, 0.1, 0.3], [-0.1, 0.9, 0.2]]}),
            ),
        ] {
            let mut candidate = original.clone();
            candidate[field] = invalid;
            let block: StandaloneClassificationPredictionBlockV1 =
                serde_json::from_value(candidate).unwrap();
            assert!(
                StandaloneClassificationPredictionV1::admit(block).is_err(),
                "{field}"
            );
        }
        let mut incompatible = original;
        incompatible["calibration"] = json!({});
        assert!(
            serde_json::from_value::<StandaloneClassificationPredictionBlockV1>(incompatible)
                .is_err()
        );
    }
}
