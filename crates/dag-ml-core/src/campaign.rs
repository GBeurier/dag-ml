use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::Result;
use crate::fold::FoldSet;

// These names used to carry execution or provenance instructions. Treating
// them as arbitrary metadata could silently turn a search into an ordinary fit.
pub(crate) const RETIRED_WIRE_KEYS: &[(&str, &str)] = &[
    ("methods_hpo_resume_state", "native_hpo_resume_state"),
    ("methods_hpo_fold_state", "native_fold_hpo_state"),
    ("methods_abi", "backend_abi"),
    (
        "methods_hpo_resumed_from_package_fingerprint",
        "native_hpo_resumed_from_package_fingerprint",
    ),
    ("methods_hpo_operation", "native_hpo_operation"),
    ("native_methods_hpo", "native_hpo"),
    ("methods_build", "build"),
    (
        "methods_optimizer_feature_disabled",
        "optimizer_unavailable",
    ),
];

pub(crate) fn refuse_retired_wire_keys<T>(
    map: &std::collections::BTreeMap<String, T>,
    context: &str,
) -> Result<()> {
    for &(old, new) in RETIRED_WIRE_KEYS {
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
