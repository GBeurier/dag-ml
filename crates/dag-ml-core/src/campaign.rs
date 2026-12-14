use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::Result;
use crate::fold::FoldSet;

// Group the seven keys from the former metadata namespace. The eighth
// was a standalone discriminator. These spellings are for refusal only.
macro_rules! retired_key {
    ($suffix:literal) => {
        concat!("methods_", $suffix)
    };
}

const RETIRED_VARIANT_KEY: (&str, &str) = ("native_methods_hpo", "native_hpo");

// These names used to carry execution or provenance instructions. Treating
// them as arbitrary metadata could silently turn a search into an ordinary fit.
pub(crate) const RETIRED_WIRE_KEYS: &[(&str, &str)] = &[
    (retired_key!("hpo_resume_state"), "native_hpo_resume_state"),
    (retired_key!("hpo_fold_state"), "native_fold_hpo_state"),
    (retired_key!("abi"), "backend_abi"),
    (
        retired_key!("hpo_resumed_from_package_fingerprint"),
        "native_hpo_resumed_from_package_fingerprint",
    ),
    (retired_key!("hpo_operation"), "native_hpo_operation"),
    RETIRED_VARIANT_KEY,
    (retired_key!("build"), "build"),
    (
        retired_key!("optimizer_feature_disabled"),
        "optimizer_unavailable",
    ),
];

pub(crate) fn refuse_retired_wire_keys<T>(
    map: &std::collections::BTreeMap<String, T>,
    context: &str,
) -> Result<()> {
    refuse_keys(map, context, RETIRED_WIRE_KEYS)
}

/// A variant map contains user dimension names. Only the scheduler's
/// former synthetic choice can carry retired execution semantics here.
pub(crate) fn refuse_retired_variant_key(
    map: &std::collections::BTreeMap<String, crate::GenerationChoice>,
    context: &str,
) -> Result<()> {
    refuse_keys(map, context, &[RETIRED_VARIANT_KEY])
}

fn refuse_keys<T>(
    map: &std::collections::BTreeMap<String, T>,
    context: &str,
    keys: &[(&str, &str)],
) -> Result<()> {
    for &(old, new) in keys {
        if map.contains_key(old) {
            return Err(crate::DagMlError::CampaignValidation(format!(
                "{context}: retired key '{old}' (renamed '{new}' in DAG-ML 0.10); old requests and archives are refused"
            )));
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CampaignFingerprintSpec {
    pub graph_id: String,
    pub root_seed: u64,
    pub splitter: serde_json::Value,
    pub fold_set: FoldSet,
}

pub fn campaign_fingerprint(spec: &CampaignFingerprintSpec) -> Result<String> {
    spec.fold_set.validate()?;
    stable_json_fingerprint(spec)
}

/// Hash the same stable JSON bytes used for campaign and plan provenance.
pub fn stable_json_fingerprint<T: Serialize + ?Sized>(value: &T) -> Result<String> {
    let json = crate::stable_json::to_vec(value)?;
    let digest = Sha256::digest(json);
    Ok(to_hex(&digest))
}

fn to_hex(bytes: &[u8]) -> String {
    crate::canonical::bytes_to_hex(bytes)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::fold::KFoldSpec;
    use crate::ids::SampleId;

    use super::*;

    fn sid(value: &str) -> SampleId {
        SampleId::new(value).unwrap()
    }

    #[test]
    fn campaign_fingerprint_is_stable_and_sensitive() {
        let samples = ["s1", "s2", "s3", "s4"]
            .into_iter()
            .map(sid)
            .collect::<Vec<_>>();
        let fold_set = KFoldSpec {
            n_splits: 2,
            shuffle: true,
            seed: Some(9),
        }
        .split("outer", &samples)
        .unwrap();
        let mut spec = CampaignFingerprintSpec {
            graph_id: "g".to_string(),
            root_seed: 9,
            splitter: json!({"kind": "kfold", "n_splits": 2}),
            fold_set,
        };

        let left = campaign_fingerprint(&spec).unwrap();
        let right = campaign_fingerprint(&spec).unwrap();
        assert_eq!(left, right);

        spec.root_seed = 10;
        assert_ne!(left, campaign_fingerprint(&spec).unwrap());
    }
}
