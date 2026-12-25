//! Native search configuration, provenance and opaque checkpoint envelopes.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::campaign::stable_json_fingerprint;
use crate::canonical::parse_typed_json;
use crate::plan::CampaignSpec;

pub const HPO_MANIFEST_SCHEMA_VERSION: u32 = 1;
pub const HPO_CHECKPOINT_SCHEMA_VERSION: u32 = 1;

// Historical v1 envelopes omitted both fields. Keep their wire defaults fixed.
const fn checkpoint_v1_major_default() -> u32 {
    2
}
const fn checkpoint_v1_minor_default() -> u32 {
    2
}

/// This mirrors the bound enforced by the official Rust binding and native
/// decoder. Check it before any checkpoint is passed to a native loader.
pub const MAX_HPO_CHECKPOINT_BYTES: usize = 64 * 1024 * 1024;

/// Resume package bytes are transport input for a scheduler campaign, not a
/// semantic predictor/campaign coordinate.  Exclude only that opaque field
/// from HPO provenance so a package can resume the exact same campaign while
/// every graph, fold, controller, study and search-space binding remains
/// attested independently.
pub fn campaign_provenance_fingerprint(campaign: &CampaignSpec) -> crate::Result<String> {
    let mut canonical = campaign.clone();
    if let Some(serde_json::Value::Object(operation)) =
        canonical.metadata.get_mut("native_hpo_operation")
    {
        operation.remove("resume_package_json");
        // The requested total is a scheduler budget. It may legitimately grow
        // on resume and is not part of the immutable campaign provenance.
        operation.remove("trials");
    }
    // A consuming crate can enable serde_json/preserve_order through Cargo
    // feature unification. In that mode remove() swaps object entries, unlike
    // the default sorted map. Normalize nested JSON objects *after* removing
    // transport/budget fields, then deserialize to retain CampaignSpec's
    // historical struct-field order. This preserves published default-build
    // fingerprints while making readers with preserve_order agree with them.
    let mut value = serde_json::to_value(&canonical)?;
    value.sort_all_objects();
    let canonical: CampaignSpec = serde_json::from_value(value)?;
    stable_json_fingerprint(&canonical)
}

pub type HpoResult<T> = std::result::Result<T, HpoError>;

/// Native error data is retained verbatim enough for policy/retry decisions;
/// never flatten it into an opaque display string.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoNativeError {
    pub status: i32,
    pub kind: String,
    pub message: String,
    pub retryable: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "code", rename_all = "snake_case")]
pub enum HpoError {
    RuntimeConfiguration {
        reason: String,
    },
    InvalidManifest {
        reason: String,
    },
    InvalidSearchSpace {
        reason: String,
    },
    InvalidTrial {
        reason: String,
    },
    InvalidCheckpoint {
        reason: String,
    },
    CheckpointBindingMismatch {
        reason: String,
    },
    Native {
        operation: String,
        error: HpoNativeError,
    },
    PartialBatch {
        committed: Vec<HpoTrial>,
        error: HpoNativeError,
    },
    Evaluation {
        reason: String,
    },
}

impl std::fmt::Display for HpoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RuntimeConfiguration { reason } => {
                write!(f, "invalid native runtime configuration: {reason}")
            }
            Self::InvalidManifest { reason } => write!(f, "invalid HPO manifest: {reason}"),
            Self::InvalidSearchSpace { reason } => write!(f, "invalid HPO search space: {reason}"),
            Self::InvalidTrial { reason } => write!(f, "invalid native HPO trial: {reason}"),
            Self::InvalidCheckpoint { reason } => {
                write!(f, "invalid optimizer checkpoint: {reason}")
            }
            Self::CheckpointBindingMismatch { reason } => {
                write!(f, "checkpoint binding mismatch: {reason}")
            }
            Self::Native { operation, error } => write!(
                f,
                "example {operation} failed ({}/{}): {}",
                error.kind, error.status, error.message
            ),
            Self::PartialBatch { committed, error } => write!(
                f,
                "example ask_batch committed {} trial(s), then failed ({}/{}): {}",
                committed.len(),
                error.kind,
                error.status,
                error.message
            ),
            Self::Evaluation { reason } => write!(f, "HPO evaluation failed: {reason}"),
        }
    }
}
impl std::error::Error for HpoError {}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoStudyBinding {
    pub controller_id: String,
    pub study_id: String,
    pub search_space_fingerprint: String,
    pub optimizer_fingerprint: String,
}

impl HpoStudyBinding {
    pub fn validate(&self) -> HpoResult<()> {
        for (field, value) in [
            ("controller_id", &self.controller_id),
            ("study_id", &self.study_id),
            ("search_space_fingerprint", &self.search_space_fingerprint),
            ("optimizer_fingerprint", &self.optimizer_fingerprint),
        ] {
            if value.trim().is_empty() {
                return Err(HpoError::InvalidManifest {
                    reason: format!("{field} must not be empty"),
                });
            }
        }
        Ok(())
    }
}

/// Ordered declaration is intentional: it is part of replay identity and is
/// retained in every trial, unlike a map's lexical order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum HpoParameter {
    Int {
        name: String,
        low: i64,
        high: i64,
        step: i64,
        log: bool,
    },
    Float {
        name: String,
        low: f64,
        high: f64,
        step: f64,
        log: bool,
    },
    Categorical {
        name: String,
        values: Vec<HpoCategory>,
    },
    Ordinal {
        name: String,
        values: Vec<f64>,
    },
    SortedTuple {
        name: String,
        length: i32,
        low: f64,
        high: f64,
        integer: bool,
    },
}

impl HpoParameter {
    pub fn name(&self) -> &str {
        match self {
            Self::Int { name, .. }
            | Self::Float { name, .. }
            | Self::Categorical { name, .. }
            | Self::Ordinal { name, .. }
            | Self::SortedTuple { name, .. } => name,
        }
    }
    pub(crate) fn output_names(&self) -> Vec<String> {
        match self {
            Self::SortedTuple { name, length, .. } => (0..*length)
                .map(|index| format!("{name}#{index}"))
                .collect(),
            _ => vec![self.name().to_string()],
        }
    }
    fn validate(&self) -> HpoResult<()> {
        if self.name().trim().is_empty() {
            return Err(HpoError::InvalidSearchSpace {
                reason: "parameter name must not be empty".to_string(),
            });
        }
        match self {
            Self::Int {
                low,
                high,
                step,
                log,
                ..
            } if low > high || *step <= 0 || (*log && *low <= 0) => {
                Err(HpoError::InvalidSearchSpace {
                    reason: format!(
                        "integer parameter `{}` has invalid bounds or step",
                        self.name()
                    ),
                })
            }
            Self::Float {
                low,
                high,
                step,
                log,
                ..
            } if (*log && *low <= 0.0)
                || !low.is_finite()
                || !high.is_finite()
                || !step.is_finite()
                || low > high
                || *step < 0.0 =>
            {
                Err(HpoError::InvalidSearchSpace {
                    reason: format!(
                        "float parameter `{}` has invalid bounds or step",
                        self.name()
                    ),
                })
            }
            Self::Categorical { values, .. }
                if values.is_empty()
                    || values
                        .iter()
                        .any(|v| matches!(v, HpoCategory::Float(f) if !f.is_finite()))
                    || values
                        .iter()
                        .enumerate()
                        .any(|(i, v)| values[..i].contains(v)) =>
            {
                Err(HpoError::InvalidSearchSpace {
                    reason: format!(
                        "categorical parameter `{}` has no values, or one twice",
                        self.name()
                    ),
                })
            }
            Self::Ordinal { values, .. }
                if values.is_empty()
                    || values.iter().any(|value| !value.is_finite())
                    || values
                        .iter()
                        .enumerate()
                        .any(|(i, v)| values[..i].contains(v)) =>
            {
                Err(HpoError::InvalidSearchSpace {
                    reason: format!("ordinal parameter `{}` is invalid", self.name()),
                })
            }
            Self::SortedTuple {
                length, low, high, ..
            } if *length <= 0
                || *length > 4096
                || !low.is_finite()
                || !high.is_finite()
                || low > high =>
            {
                Err(HpoError::InvalidSearchSpace {
                    reason: format!("sorted tuple parameter `{}` is invalid", self.name()),
                })
            }
            _ => Ok(()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", untagged)]
pub enum HpoCategory {
    String(String),
    Integer(i64),
    Float(f64),
    Boolean(bool),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoSearchSpace {
    pub parameters: Vec<HpoParameter>,
}

impl HpoSearchSpace {
    pub fn validate(&self) -> HpoResult<()> {
        if self.parameters.is_empty() {
            return Err(HpoError::InvalidSearchSpace {
                reason: "search space has no parameters".to_string(),
            });
        }
        let mut names = BTreeSet::new();
        for parameter in &self.parameters {
            parameter.validate()?;
            for name in parameter.output_names() {
                if !names.insert(name.clone()) {
                    return Err(HpoError::InvalidSearchSpace {
                        reason: format!("duplicate emitted parameter `{name}`"),
                    });
                }
            }
        }
        Ok(())
    }
    /// TCV1 makes this digest independent of JSON object ordering while
    /// preserving the declared parameter array order.
    pub fn fingerprint(&self) -> HpoResult<String> {
        self.validate()?;
        let json = serde_json::to_string(self).map_err(|error| HpoError::InvalidSearchSpace {
            reason: error.to_string(),
        })?;
        parse_typed_json(&json)
            .and_then(|value| value.fingerprint())
            .map_err(|error| HpoError::InvalidSearchSpace {
                reason: format!("cannot canonically fingerprint search space: {error}"),
            })
    }
}

/// Configuration that creates one official native optimizer. The production
/// binding is dynamically loaded from an explicit caller-supplied library
/// path; it never links to a sibling checkout at build time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoStudyConfig {
    pub controller_id: String,
    pub study_id: String,
    /// Runtime identity obtained from the ABI-matched native deployment.
    /// The current example binding validates compatibility during Context creation
    /// but does not expose the negotiated identity as a public accessor.
    pub backend_abi: String,
    pub search_space: HpoSearchSpace,
    pub optimizer: HpoOptimizerConfig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoOptimizerConfig {
    pub sampler: HpoSampler,
    pub pruner: HpoPruner,
    pub direction: HpoDirection,
    pub metric: HpoMetric,
    pub seed: u64,
    pub n_startup_trials: i32,
    pub max_resource: i32,
    pub reduction_factor: i32,
}

impl HpoOptimizerConfig {
    /// Stable TCV1 identity used by checkpoint bindings.
    pub fn fingerprint(&self) -> HpoResult<String> {
        let json = serde_json::to_string(self).map_err(|error| HpoError::InvalidManifest {
            reason: error.to_string(),
        })?;
        parse_typed_json(&json)
            .and_then(|value| value.fingerprint())
            .map_err(|error| HpoError::InvalidManifest {
                reason: format!("cannot canonically fingerprint optimizer configuration: {error}"),
            })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HpoSampler {
    Random,
    Sobol,
    Lhs,
    Ternary,
    Ga,
    Pso,
    Cmaes,
    Tpe,
    GpEi,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HpoPruner {
    None,
    Median,
    Asha,
    Hyperband,
    Racing,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HpoDirection {
    Auto,
    Minimize,
    Maximize,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HpoMetric {
    Rmse,
    Mse,
    Mae,
    R2,
    Accuracy,
    BalancedAccuracy,
    F1,
    Logloss,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoTrialParameter {
    pub name: String,
    pub value: f64,
    /// Retains the native type so parameter projection cannot turn an
    /// integer/category into a floating-point patch.
    #[serde(default)]
    pub native_kind: Option<HpoNativeParameterKind>,
    #[serde(default)]
    pub category_type: Option<HpoCategoryType>,
    #[serde(default)]
    pub integer: bool,
    pub active: bool,
    pub category_index: Option<i32>,
    pub category_label: Option<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HpoNativeParameterKind {
    Int,
    Float,
    LogInt,
    LogFloat,
    Categorical,
    Ordinal,
    SortedTuple,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HpoCategoryType {
    String,
    Integer,
    Float,
    Boolean,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HpoTrialStatus {
    Running,
    Completed,
    Pruned,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoFailure {
    pub code: String,
    pub message: String,
    pub retryable: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoIntermediate {
    pub sequence: i64,
    pub step: i32,
    pub score: f64,
    pub should_prune: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoTrial {
    pub id: i64,
    pub ask_sequence: i64,
    pub terminal_sequence: Option<i64>,
    pub parameters: BTreeMap<String, HpoTrialParameter>,
    pub parameter_order: Vec<String>,
    pub status: HpoTrialStatus,
    pub score: Option<f64>,
    pub rung: i32,
    pub duration: f64,
    pub intermediates: Vec<HpoIntermediate>,
    pub failure: Option<HpoFailure>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoCheckpointArtifact {
    pub schema_version: u32,
    pub artifact_kind: String,
    pub format: String,
    #[serde(default = "checkpoint_v1_major_default")]
    pub abi_major: u32,
    #[serde(default = "checkpoint_v1_minor_default")]
    pub abi_min_minor: u32,
    pub binding: HpoStudyBinding,
    pub backend_abi: String,
    pub opaque_payload: Vec<u8>,
    pub payload_sha256: String,
}

impl HpoCheckpointArtifact {
    pub fn validate(&self) -> HpoResult<()> {
        if self.schema_version != HPO_CHECKPOINT_SCHEMA_VERSION {
            return Err(HpoError::InvalidCheckpoint {
                reason: "checkpoint schema, kind, or format is invalid".to_string(),
            });
        }
        self.binding.validate()?;
        if self.backend_abi.trim().is_empty()
            || self.opaque_payload.is_empty()
            || self.opaque_payload.len() > MAX_HPO_CHECKPOINT_BYTES
        {
            return Err(HpoError::InvalidCheckpoint {
                reason: "checkpoint ABI/payload is invalid or exceeds the maximum size".to_string(),
            });
        }
        if self.payload_sha256 != payload_sha256(&self.opaque_payload) {
            return Err(HpoError::InvalidCheckpoint {
                reason: "checkpoint payload SHA-256 differs from envelope".to_string(),
            });
        }
        Ok(())
    }
}

/// Durable archive-member reference for an opaque optimizer payload.
///
/// The inline envelope is for a live study only. Training bundles persist this
/// reference so native checkpoint bytes are a raw archive member rather than
/// JSON-inline-only data owned by DAG-ML.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HpoCheckpointReference {
    pub artifact: crate::runtime::ArtifactRef,
    pub binding: HpoStudyBinding,
    pub backend_abi: String,
    #[serde(default = "checkpoint_v1_major_default")]
    pub abi_major: u32,
    #[serde(default = "checkpoint_v1_minor_default")]
    pub abi_min_minor: u32,
}

impl HpoCheckpointReference {
    pub fn validate(&self) -> HpoResult<()> {
        self.binding.validate()?;
        if self.backend_abi.trim().is_empty() {
            return Err(HpoError::InvalidCheckpoint {
                reason: "checkpoint reference has no backend ABI identity".to_string(),
            });
        }
        if self.artifact.abi_major != Some(self.abi_major)
            || self.artifact.abi_min_minor != Some(self.abi_min_minor)
        {
            return Err(HpoError::InvalidCheckpoint {
                reason: "checkpoint reference ABI differs from its artifact".into(),
            });
        }
        self.artifact
            .validate_portable()
            .map_err(|error| HpoError::InvalidCheckpoint {
                reason: format!("checkpoint archive reference is invalid: {error}"),
            })?;
        if self.artifact.controller_id.as_str() != self.binding.controller_id
            || self.artifact.backend != Some(crate::runtime::ArtifactBackend::Raw)
        {
            return Err(HpoError::InvalidCheckpoint {
                reason: "checkpoint reference must be a raw artifact of its study controller"
                    .into(),
            });
        }
        Ok(())
    }
}

fn payload_sha256(payload: &[u8]) -> String {
    format!("{:x}", Sha256::digest(payload))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn campaign_provenance_is_recursive_order_and_resume_budget_independent() {
        let first: CampaignSpec = serde_json::from_str(
            r#"{
            "id":"hpo:ordering", "root_seed":42,
            "metadata":{"native_hpo_operation":{
                "trials":2,"study":{"z":1,"a":{"last":2,"first":1}},
                "operation_id":"hpo:run"},"extra":{"z":2,"a":1}}
        }"#,
        )
        .unwrap();
        let resumed: CampaignSpec = serde_json::from_str(
            r#"{
            "id":"hpo:ordering", "root_seed":42,
            "metadata":{"extra":{"a":1,"z":2},"native_hpo_operation":{
                "operation_id":"hpo:run","resume_package_json":"opaque transport",
                "study":{"a":{"first":1,"last":2},"z":1},"trials":4}}
        }"#,
        )
        .unwrap();
        assert_eq!(
            campaign_provenance_fingerprint(&first).unwrap(),
            campaign_provenance_fingerprint(&resumed).unwrap()
        );
        let mut changed = resumed.clone();
        changed.metadata.get_mut("native_hpo_operation").unwrap()["study"]["z"] =
            serde_json::json!(2);
        assert_ne!(
            campaign_provenance_fingerprint(&first).unwrap(),
            campaign_provenance_fingerprint(&changed).unwrap()
        );
        changed = resumed;
        changed.root_seed = Some(43);
        assert_ne!(
            campaign_provenance_fingerprint(&first).unwrap(),
            campaign_provenance_fingerprint(&changed).unwrap()
        );
    }
    #[test]
    fn search_space_digest_is_canonical_and_order_sensitive() {
        let space = HpoSearchSpace {
            parameters: vec![HpoParameter::Int {
                name: "depth".into(),
                low: 1,
                high: 5,
                step: 1,
                log: false,
            }],
        };
        assert_eq!(space.fingerprint().unwrap(), space.fingerprint().unwrap());
        let swapped = HpoSearchSpace {
            parameters: vec![
                HpoParameter::Float {
                    name: "rate".into(),
                    low: 0.1,
                    high: 1.0,
                    step: 0.1,
                    log: false,
                },
                space.parameters[0].clone(),
            ],
        };
        assert_ne!(space.fingerprint().unwrap(), swapped.fingerprint().unwrap());
    }
    #[test]
    fn checkpoint_rejects_oversize_before_native_decoder() {
        let binding = HpoStudyBinding {
            controller_id: "controller:hpo".into(),
            study_id: "study:one".into(),
            search_space_fingerprint: "a".into(),
            optimizer_fingerprint: "b".into(),
        };
        let checkpoint = HpoCheckpointArtifact {
            schema_version: 1,
            artifact_kind: "optimizer_state".into(),
            format: "test-checkpoint".into(),
            abi_major: 2,
            abi_min_minor: 2,
            binding,
            backend_abi: "example-abi-2.2".into(),
            opaque_payload: vec![0; MAX_HPO_CHECKPOINT_BYTES + 1],
            payload_sha256: "x".into(),
        };
        assert!(matches!(
            checkpoint.validate(),
            Err(HpoError::InvalidCheckpoint { .. })
        ));
    }
}
