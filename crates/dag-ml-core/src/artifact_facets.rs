//! Owner facets independent of any container or host model loader.
//!
//! Descriptors are declarations. Only [`ValidatedOwnerArtifact`] values made
//! from current owner bytes supply DAG facts. No function in this module
//! reads an archive or fetches a reference. Inspection and validation never
//! hydrate or execute. Explicit admitted native actions are separate below.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::state_bytes::{without_states, FittedStates, StateBytes, StatesBeside};
use crate::{
    canonical::{parse_typed_json_bytes, TypedCanonicalValue},
    ArtifactLoadMode, BundlePredictionCachePayloadSet, DagMlError, ExecutionBundle, ExecutionPlan,
    GraphSpec, InitialFullRefitPackage, PortablePredictorPackage, PortableRefitPackageV3, ScoreSet,
    TrainingOutcome,
};

pub const FACET_GRAPH_SPEC_PROFILE: &str = "dagml.facet.graph-spec.tcv1.v1";
pub const FACET_EXECUTION_BUNDLE_PROFILE: &str = "dagml.facet.execution-bundle.tcv1.v1";
pub const FACET_SCORE_SET_PROFILE: &str = "dagml.facet.score-set.tcv1.v1";
pub const FACET_PREDICTION_CACHES_PROFILE: &str =
    "dagml.facet.prediction-cache-payload-set.tcv1.v1";
pub const FACET_EXECUTION_PLAN_PROFILE: &str = "dagml.facet.execution-plan.tcv1.v1";
/// Accepted profiles for the DAG payloads supported by this API. This does not
/// change the meaning of any existing internal or archive fingerprint.
pub const DAG_FACET_FINGERPRINT_PROFILES: &[&str] = &[
    FACET_GRAPH_SPEC_PROFILE,
    FACET_EXECUTION_BUNDLE_PROFILE,
    FACET_SCORE_SET_PROFILE,
    FACET_PREDICTION_CACHES_PROFILE,
    FACET_EXECUTION_PLAN_PROFILE,
    "dagml_tcv1",
];

pub const FACET_GRAPH_SPEC: &str = "dagml.graph_spec";
pub const FACET_EXECUTION_BUNDLE: &str = "dagml.execution_bundle";
pub const FACET_SCORE_SET: &str = "dagml.score_set";
pub const FACET_TRAINING_OUTCOME: &str = "dagml.training_outcome";
pub const FACET_PREDICTOR_PACKAGE: &str = "dagml.portable_predictor_package";
pub const FACET_INITIAL_REFIT: &str = "dagml.initial_full_refit_package";
pub const FACET_REFIT_V3: &str = "dagml.portable_refit_package";
pub const FACET_PREDICTION_CACHES: &str = "dagml.prediction_cache_payload_set";
pub const FACET_EXECUTION_PLAN: &str = "dagml.execution_plan";

pub const PROCEDURE_RECORD_CONTENT_TYPE: &str = "dagml.initial_refit_procedure_record";
pub const PIPELINE_DSL_CONTENT_TYPE: &str = "dagml.pipeline_dsl";
pub const CONTROLLER_MANIFESTS_CONTENT_TYPE: &str = "dagml.controller_manifests";
pub const EXTERNAL_DATA_PLAN_ENVELOPE_CONTENT_TYPE: &str = "dagml.external_data_plan_envelope";
pub const TRAINING_SAMPLE_IDS_CONTENT_TYPE: &str = "dagml.training_sample_ids";

/// One embedded member of a results-only procedure archive: its content type,
/// facet kind and owner identity profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProcedureResultsContentType {
    pub member: &'static str,
    pub id: &'static str,
    pub version: u32,
    pub kind: ArtifactFacetKind,
    pub fingerprint_profile: &'static str,
}

/// Declared content of a results-only procedure archive (docs/contracts/
/// initial-full-refit-v1.md, "Results-only archive content types"): the
/// record is the `result`; the DSL, controller manifests, V1 training
/// envelope and training sample IDs are the four `recipe` parts, each linked
/// `recipe_of` the record. These content types have no facet byte proof:
/// [`validate_owner_facet_bytes`] returns `None` for them, so they are
/// readable and opaque here and admit no operation. Only the record validator
/// and a cold re-fit validated as a reproduction give them meaning.
pub const PROCEDURE_RESULTS_CONTENT_TYPES: [ProcedureResultsContentType; 5] = [
    ProcedureResultsContentType {
        member: "record",
        id: PROCEDURE_RECORD_CONTENT_TYPE,
        version: crate::INITIAL_REFIT_PROCEDURE_RECORD_SCHEMA_VERSION,
        kind: ArtifactFacetKind::Result,
        fingerprint_profile: "dagml_tcv1",
    },
    ProcedureResultsContentType {
        member: "dsl",
        id: PIPELINE_DSL_CONTENT_TYPE,
        version: 1,
        kind: ArtifactFacetKind::Recipe,
        fingerprint_profile: "sha256.raw.v1",
    },
    ProcedureResultsContentType {
        member: "controller_manifests",
        id: CONTROLLER_MANIFESTS_CONTENT_TYPE,
        version: 1,
        kind: ArtifactFacetKind::Recipe,
        fingerprint_profile: "sha256.raw.v1",
    },
    ProcedureResultsContentType {
        member: "training_envelope",
        id: EXTERNAL_DATA_PLAN_ENVELOPE_CONTENT_TYPE,
        version: crate::data::EXTERNAL_DATA_PLAN_ENVELOPE_SCHEMA_VERSION_V1,
        kind: ArtifactFacetKind::Recipe,
        fingerprint_profile: "sha256.raw.v1",
    },
    ProcedureResultsContentType {
        member: "training_sample_ids",
        id: TRAINING_SAMPLE_IDS_CONTENT_TYPE,
        version: 1,
        kind: ArtifactFacetKind::Recipe,
        fingerprint_profile: "sha256.raw.v1",
    },
];

/// Typed owner refusals. None of these values is executable admission.
#[derive(Debug, thiserror::Error)]
pub enum FacetRefusal {
    #[error("unsupported facet operation `{operation}`")]
    UnsupportedOperation { operation: String },
    #[error("owner content for `{artifact_id}` is unresolved: absent, or of a type that this version does not know")]
    UnresolvedOwnerContent { artifact_id: String },
    #[error("facet mismatch: {detail}")]
    Mismatch { detail: String },
    #[error("explicit caller trust is required before host serializer hydration")]
    MissingTrust,
    #[error("owner evidence remains unverified: {detail}")]
    UnverifiedEvidence { detail: String },
    #[error("missing declared prerequisite capability `{capability}`")]
    MissingCapability { capability: String },
    #[error("Owner runtime is unavailable: {source}")]
    RuntimeUnavailable {
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    #[error("unsupported facet payload `{content_type}`")]
    UnsupportedPayload { content_type: String },
    #[error("invalid facet payload: {detail}")]
    InvalidPayload { detail: String },
    #[error("invalid facet structure: {detail}")]
    InvalidStructure { detail: String },
    #[error("invalid owner JSON: {}", name_later_version(source))]
    Json {
        #[from]
        source: serde_json::Error,
    },
    #[error("{context}: {}", name_later_version(source))]
    OwnerValidation {
        context: &'static str,
        #[source]
        source: DagMlError,
    },
}

impl From<DagMlError> for FacetRefusal {
    fn from(source: DagMlError) -> Self {
        Self::OwnerValidation {
            context: "current owner contract validation",
            source,
        }
    }
}

/// The text of an error; a name that a closed contract does not know is that of a later version.
pub fn name_later_version(error: impl std::fmt::Display) -> String {
    let mut text = error.to_string();
    if text.contains("unknown field") || text.contains("unknown variant") {
        text.push_str("; a later version may have written it");
    }
    text
}

pub type FacetResult<T> = std::result::Result<T, FacetRefusal>;

/// Construct the same structural, identity and payload refusals in external facet owners.
pub mod facet_refusal {
    use super::FacetRefusal;
    pub fn error(message: impl Into<String>) -> FacetRefusal {
        FacetRefusal::InvalidStructure {
            detail: message.into(),
        }
    }
    pub fn mismatch(message: impl Into<String>) -> FacetRefusal {
        FacetRefusal::Mismatch {
            detail: message.into(),
        }
    }
    pub fn invalid_payload(message: impl Into<String>) -> FacetRefusal {
        FacetRefusal::InvalidPayload {
            detail: message.into(),
        }
    }
    pub fn unsupported_payload(content_type: impl Into<String>) -> FacetRefusal {
        FacetRefusal::UnsupportedPayload {
            content_type: content_type.into(),
        }
    }
}
use facet_refusal::*;

/// Require a nonempty identifier at the facet boundary.
pub fn validate_facet_identifier(value: &str) -> FacetResult<()> {
    if value.trim().is_empty() {
        return Err(error("identifiers must not be empty"));
    }
    Ok(())
}

/// Return the lowercase SHA-256 digest used for physical facet members.
pub fn facet_sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn check_sha256(value: &str) -> FacetResult<()> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(error(
            "raw SHA-256 must be 64 lowercase hexadecimal characters",
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FacetContentType {
    pub id: String,
    pub version: u32,
}

impl FacetContentType {
    pub fn new(id: impl Into<String>, version: u32) -> Self {
        Self {
            id: id.into(),
            version,
        }
    }

    pub fn validate(&self) -> FacetResult<()> {
        validate_facet_identifier(&self.id)?;
        if self.version == 0 {
            return Err(error("content type version must be positive"));
        }
        Ok(())
    }
}

/// The same complete identity is mandatory for embedded and external facets.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OwnerIdentity {
    pub owner: String,
    pub schema: String,
    pub schema_version: u32,
    pub fingerprint_profile: String,
    pub fingerprint: String,
}

impl OwnerIdentity {
    pub fn validate(&self) -> FacetResult<()> {
        for value in [
            &self.owner,
            &self.schema,
            &self.fingerprint_profile,
            &self.fingerprint,
        ] {
            validate_facet_identifier(value)?;
        }
        if self.schema_version == 0 {
            return Err(error("owner schema_version must be positive"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactFacetKind {
    Recipe,
    Dataset,
    Model,
    Run,
    Result,
    Score,
    Prediction,
    Residual,
    TrainingEvidence,
    FullRefit,
    Provenance,
    Attachment,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ArtifactFacetStorage {
    Embedded {
        root_member: String,
        member_paths: Vec<String>,
    },
    Reference {
        #[serde(
            default,
            deserialize_with = "optional_raw_sha256",
            skip_serializing_if = "Option::is_none"
        )]
        root_sha256: Option<String>,
    },
}

/// Minimal reference to a declared owner requirement artifact. Its meaning is
/// owner-defined; generic validation checks only shape and ID existence.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct FacetRequirementReference {
    pub artifact_id: String,
}

impl<'de> Deserialize<'de> for FacetRequirementReference {
    fn deserialize<D: serde::Deserializer<'de>>(decoder: D) -> std::result::Result<Self, D::Error> {
        struct ReferenceVisitor;
        impl<'de> serde::de::Visitor<'de> for ReferenceVisitor {
            type Value = FacetRequirementReference;
            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an object containing only artifact_id")
            }
            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> std::result::Result<Self::Value, M::Error> {
                let mut artifact_id = None;
                while let Some(key) = map.next_key::<String>()? {
                    if key != "artifact_id" {
                        return Err(serde::de::Error::unknown_field(&key, &["artifact_id"]));
                    }
                    if artifact_id.is_some() {
                        return Err(serde::de::Error::duplicate_field("artifact_id"));
                    }
                    artifact_id = Some(map.next_value::<String>()?);
                }
                Ok(FacetRequirementReference {
                    artifact_id: artifact_id
                        .ok_or_else(|| serde::de::Error::missing_field("artifact_id"))?,
                })
            }
        }
        decoder.deserialize_map(ReferenceVisitor)
    }
}

fn optional_raw_sha256<'de, D: serde::Deserializer<'de>>(
    decoder: D,
) -> std::result::Result<Option<String>, D::Error> {
    let value = String::deserialize(decoder)?;
    check_sha256(&value).map_err(serde::de::Error::custom)?;
    Ok(Some(value))
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactFacet {
    pub id: String,
    pub kind: ArtifactFacetKind,
    pub owner: String,
    pub content_type: FacetContentType,
    pub identity: OwnerIdentity,
    pub storage: ArtifactFacetStorage,
    // A custom decoder makes missing distinct from explicitly null.
    #[serde(deserialize_with = "required_requirement")]
    pub requirements: Option<FacetRequirementReference>,
}

fn required_requirement<'de, D: serde::Deserializer<'de>>(
    decoder: D,
) -> std::result::Result<Option<FacetRequirementReference>, D::Error> {
    Option::deserialize(decoder)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactFacetRelation {
    RecipeOf,
    DatasetOf,
    ProducedBy,
    Evaluates,
    ResidualOf,
    EvidenceFor,
    RefitOf,
}

impl ArtifactFacetRelation {
    pub fn permits(self, source: ArtifactFacetKind, target: ArtifactFacetKind) -> bool {
        use ArtifactFacetKind::*;
        match self {
            Self::RecipeOf => {
                source == Recipe
                    && matches!(target, Run | Result | TrainingEvidence | Model | FullRefit)
            }
            Self::DatasetOf => {
                source == Dataset
                    && matches!(
                        target,
                        Run | Result
                            | TrainingEvidence
                            | Model
                            | Prediction
                            | Residual
                            | Score
                            | FullRefit
                    )
            }
            Self::ProducedBy => {
                matches!(
                    source,
                    Model | Result | TrainingEvidence | Prediction | Residual | Score | FullRefit
                ) && target == Run
            }
            Self::Evaluates => {
                source == Score && matches!(target, Prediction | Result | TrainingEvidence)
            }
            Self::ResidualOf => source == Residual && target == Prediction,
            Self::EvidenceFor => source == TrainingEvidence && target == Model,
            Self::RefitOf => source == FullRefit && target == TrainingEvidence,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactFacetLink {
    pub id: String,
    pub owner: String,
    pub relation: ArtifactFacetRelation,
    pub source_artifact: String,
    pub target_artifact: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactFacetGraph {
    pub artifacts: Vec<ArtifactFacet>,
    pub links: Vec<ArtifactFacetLink>,
}

impl ArtifactFacetGraph {
    pub fn from_json(json: &str) -> FacetResult<Self> {
        let graph: Self = strict_decode(json)?;
        graph.validate_structure()?;
        Ok(graph)
    }

    /// The members that hold the fitted states of the models, with their facet.
    pub fn state_member_paths(&self) -> impl Iterator<Item = (&ArtifactFacet, &String)> {
        let kinds = [ArtifactFacetKind::Model, ArtifactFacetKind::FullRefit];
        let models = self.artifacts.iter();
        let models = models
            .filter(move |artifact| artifact.owner == "dag-ml" && kinds.contains(&artifact.kind));
        models.flat_map(|artifact| match &artifact.storage {
            ArtifactFacetStorage::Embedded {
                root_member,
                member_paths,
            } => member_paths
                .iter()
                .filter(|path| *path != root_member)
                .map(|path| (artifact, path))
                .collect(),
            ArtifactFacetStorage::Reference { .. } => Vec::new(),
        })
    }

    /// Structural closure only. There is no kind-to-operation inference and no
    /// one-dataset-per-run constraint. Core owns transport path validation.
    pub fn validate_structure(&self) -> FacetResult<()> {
        let mut artifacts = BTreeMap::new();
        let mut members = BTreeSet::new();
        for artifact in &self.artifacts {
            validate_facet_identifier(&artifact.id)?;
            validate_facet_identifier(&artifact.owner)?;
            artifact.content_type.validate()?;
            artifact.identity.validate()?;
            if artifact.owner != artifact.identity.owner {
                return Err(error("artifact owner differs from identity owner"));
            }
            if artifacts.insert(artifact.id.as_str(), artifact).is_some() {
                return Err(error("duplicate artifact ID"));
            }
            match &artifact.storage {
                ArtifactFacetStorage::Embedded {
                    root_member,
                    member_paths,
                } => {
                    if !member_paths.contains(root_member) || member_paths.is_empty() {
                        return Err(error("embedded root must occur in member_paths"));
                    }
                    for path in member_paths {
                        validate_facet_identifier(path)?;
                        if !members.insert(path) {
                            return Err(error("a member must belong to exactly one facet"));
                        }
                    }
                }
                ArtifactFacetStorage::Reference {
                    root_sha256: Some(raw),
                } => check_sha256(raw)?,
                ArtifactFacetStorage::Reference { root_sha256: None } => {}
            }
        }
        for artifact in &self.artifacts {
            if let Some(reference) = &artifact.requirements {
                validate_facet_identifier(&reference.artifact_id)?;
                if !artifacts.contains_key(reference.artifact_id.as_str()) {
                    return Err(error("undeclared requirements artifact"));
                }
            }
        }
        let mut ids = BTreeSet::new();
        let mut edges = BTreeSet::new();
        for link in &self.links {
            validate_facet_identifier(&link.id)?;
            validate_facet_identifier(&link.owner)?;
            if !ids.insert(&link.id) {
                return Err(error("duplicate link ID"));
            }
            let source = artifacts
                .get(link.source_artifact.as_str())
                .ok_or_else(|| error("undeclared source endpoint"))?;
            let target = artifacts
                .get(link.target_artifact.as_str())
                .ok_or_else(|| error("undeclared target endpoint"))?;
            if source.id == target.id || !link.relation.permits(source.kind, target.kind) {
                return Err(error("self-link or invalid relation direction"));
            }
            if !edges.insert((link.relation, &source.id, &target.id)) {
                return Err(error("duplicate semantic edge"));
            }
        }
        Ok(())
    }
}

// Strict parsing applies even to owner types whose historical parser accepts
// unknown fields. Shape validation rejects serde's positional struct syntax.
fn strict_decode<T: DeserializeOwned + Serialize>(json: &str) -> FacetResult<T> {
    Ok(signed_root(json)?.0)
}

fn signed_root<T: DeserializeOwned + Serialize>(
    json: &str,
) -> FacetResult<(T, TypedCanonicalValue)> {
    let raw = crate::canonical::parse_typed_json(json).map_err(|error| {
        DagMlError::RuntimeValidation(format!(
            "owner facet is not a strict TCV1 JSON document: {error}"
        ))
    })?;
    let mut ignored = Vec::new();
    let mut decoder = serde_json::Deserializer::from_str(json);
    let value: T = serde_ignored::deserialize(&mut decoder, |path| ignored.push(path.to_string()))
        .map_err(DagMlError::from)?;
    decoder.end()?;
    let projection = serde_json::to_string(&value)?;
    if projection != json {
        let projected = crate::canonical::parse_typed_json(&projection)
            .map_err(|e| DagMlError::RuntimeValidation(format!("owner facet: {e}")))?;
        crate::canonical::validate_external_container_shapes(&raw, &projected)
            .map_err(|e| DagMlError::RuntimeValidation(format!("owner facet{e}")))?;
    }
    if !ignored.is_empty() {
        return Err(error(format!(
            "unknown owner fields, written by a later version: {}",
            ignored.join(", ")
        )));
    }
    Ok((value, raw))
}

#[derive(Clone, Debug)]
enum OwnerPayload {
    Graph(GraphSpec),
    Bundle(Box<ExecutionBundle>),
    Scores(ScoreSet),
    // Several facets of one container have the same proof.
    Outcome(Arc<TrainingOutcome>),
    Predictor(Arc<PortablePredictorPackage>),
    InitialRefit(Box<InitialFullRefitPackage>),
    ChildRefit(Box<PortableRefitPackageV3>),
    Caches(BundlePredictionCachePayloadSet),
    Plan(Box<ExecutionPlan>),
}

/// Non-deserializable proof of current owner validation, retaining original
/// bytes. Private fields prevent callers from creating a claimed JSON proof.
///
/// ```compile_fail
/// use dag_ml_core::ValidatedOwnerArtifact;
/// let forged: ValidatedOwnerArtifact = serde_json::from_str("{}").unwrap();
/// ```
#[derive(Clone, Debug)]
pub struct ValidatedOwnerArtifact {
    bytes: StateBytes,
    content_type: FacetContentType,
    identity: OwnerIdentity,
    payload: OwnerPayload,
}

impl ValidatedOwnerArtifact {
    pub fn original_bytes(&self) -> &[u8] {
        &self.bytes
    }
    /// The JSON that a reader outside the container needs: the original bytes, and the
    /// fitted states as text when they stand beside these bytes.
    pub fn complete_json(&self) -> FacetResult<Cow<'_, [u8]>> {
        use OwnerPayload::*;
        let json = match &self.payload {
            _ if self.states().is_empty() => return Ok(Cow::Borrowed(&self.bytes)),
            Bundle(value) => crate::stable_json::to_vec(value),
            Outcome(value) => crate::stable_json::to_vec(&**value),
            Predictor(value) => crate::stable_json::to_vec(&**value),
            InitialRefit(value) => crate::stable_json::to_vec(value),
            ChildRefit(value) => crate::stable_json::to_vec(value),
            Graph(_) | Scores(_) | Caches(_) | Plan(_) => return Ok(Cow::Borrowed(&self.bytes)),
        };
        Ok(Cow::Owned(json?))
    }
    fn states(&self) -> &FittedStates {
        static NONE: FittedStates = FittedStates::new();
        match &self.payload {
            OwnerPayload::Bundle(value) => &value.raw_artifact_payloads,
            _ => raw_model_payloads(self).unwrap_or(&NONE),
        }
    }
    pub fn content_type(&self) -> &FacetContentType {
        &self.content_type
    }
    pub fn identity(&self) -> &OwnerIdentity {
        &self.identity
    }
    pub fn raw_sha256(&self) -> &str {
        self.bytes.sha256()
    }
    pub fn training_outcome(&self) -> Option<&TrainingOutcome> {
        match &self.payload {
            OwnerPayload::Outcome(value) => Some(value),
            _ => None,
        }
    }
    pub fn predictor_package(&self) -> Option<&PortablePredictorPackage> {
        match &self.payload {
            OwnerPayload::Predictor(value) => Some(value),
            _ => None,
        }
    }
    pub fn initial_refit_package(&self) -> Option<&InitialFullRefitPackage> {
        match &self.payload {
            OwnerPayload::InitialRefit(value) => Some(value),
            _ => None,
        }
    }
    pub fn refit_package(&self) -> Option<&PortableRefitPackageV3> {
        match &self.payload {
            OwnerPayload::ChildRefit(value) => Some(value),
            _ => None,
        }
    }
    pub fn prediction_caches(&self) -> Option<&BundlePredictionCachePayloadSet> {
        match &self.payload {
            OwnerPayload::Caches(value) => Some(value),
            _ => None,
        }
    }
}

fn typed(bytes: &[u8]) -> FacetResult<TypedCanonicalValue> {
    parse_typed_json_bytes(bytes).map_err(|cause| invalid_payload(cause.to_string()))
}

/// New profile preimage: TCV1 of the object
/// `{profile: PROFILE, content_type: {id, version}, payload: TYPED_JSON}`.
/// The payload is the validated typed owner projection, safely serialized and
/// parsed directly by TCV1. Original bytes are independently retained and pass
/// strict token preflight before decoding; no lossy Value pass is used here.
fn facet_domain(
    profile: &str,
    content: &FacetContentType,
    payload: TypedCanonicalValue,
) -> FacetResult<String> {
    TypedCanonicalValue::Object(vec![
        (
            "profile".into(),
            TypedCanonicalValue::String(profile.into()),
        ),
        ("content_type".into(), typed(&serde_json::to_vec(content)?)?),
        ("payload".into(), payload),
    ])
    .fingerprint()
    .map_err(|cause| error(cause.to_string()))
}

/// Validate known DAG content without replacing supplied bytes. Unknown owner
/// content returns `None` and remains opaque/unverified. A known malformed or
/// unsupported-version payload is a refusal, never an opaque fallback.
pub fn validate_owner_facet_bytes(
    content: &FacetContentType,
    bytes: &[u8],
) -> FacetResult<Option<ValidatedOwnerArtifact>> {
    validate_owner_facet_beside(content, bytes, &StatesBeside::new())
}

/// [`validate_owner_facet_bytes`] of a content whose fitted states are other members of the
/// container, by their SHA-256.
pub fn validate_owner_facet_beside(
    content: &FacetContentType,
    bytes: &[u8],
    states: &StatesBeside,
) -> FacetResult<Option<ValidatedOwnerArtifact>> {
    content.validate()?;
    if !matches!(
        content.id.as_str(),
        FACET_GRAPH_SPEC
            | FACET_EXECUTION_BUNDLE
            | FACET_SCORE_SET
            | FACET_TRAINING_OUTCOME
            | FACET_PREDICTOR_PACKAGE
            | FACET_INITIAL_REFIT
            | FACET_REFIT_V3
            | FACET_PREDICTION_CACHES
            | FACET_EXECUTION_PLAN
    ) {
        return Ok(None);
    }
    if matches!(
        content.id.as_str(),
        FACET_TRAINING_OUTCOME | FACET_PREDICTOR_PACKAGE
    ) {
        let proof = training_root(&content.id, bytes, states, false, None)
            .map_err(|e| typed(bytes).err().unwrap_or(e))?;
        if proof.content_type != *content {
            return Err(error(
                "content type version is not the payload version that this version reads",
            ));
        }
        return Ok(Some(proof));
    }
    let raw = typed(bytes)?;
    let signed = match content.id.as_str() {
        FACET_INITIAL_REFIT | FACET_REFIT_V3 => {
            Some(raw.fingerprint_without("package_fingerprint"))
        }
        _ => None,
    };
    drop(raw);
    let json = std::str::from_utf8(bytes).map_err(|cause| invalid_payload(cause.to_string()))?;
    let (payload, version, profile) = match content.id.as_str() {
        FACET_GRAPH_SPEC => {
            let _: GraphSpec = strict_decode(json)?;
            (
                OwnerPayload::Graph(GraphSpec::from_json(json)?),
                1,
                FACET_GRAPH_SPEC_PROFILE,
            )
        }
        FACET_EXECUTION_BUNDLE => {
            stand_beside(&strict_decode::<ExecutionBundle>(json)?.raw_artifact_payloads)?;
            let value = ExecutionBundle::from_json_beside(json, states)?;
            let version = value.schema_version;
            (
                OwnerPayload::Bundle(Box::new(value)),
                version,
                FACET_EXECUTION_BUNDLE_PROFILE,
            )
        }
        FACET_SCORE_SET => {
            let value: ScoreSet = strict_decode(json)?;
            value.validate()?;
            let version = value.schema_version;
            (
                OwnerPayload::Scores(value),
                version,
                FACET_SCORE_SET_PROFILE,
            )
        }
        FACET_INITIAL_REFIT => {
            stand_beside(&strict_decode::<InitialFullRefitPackage>(json)?.raw_artifact_payloads)?;
            let value = InitialFullRefitPackage::from_json_beside(json, states)?;
            let version = value.schema_version;
            (
                OwnerPayload::InitialRefit(Box::new(value)),
                version,
                "dagml_tcv1",
            )
        }
        FACET_REFIT_V3 => {
            stand_beside(
                &strict_decode::<PortableRefitPackageV3>(json)?
                    .outcome
                    .execution_bundle
                    .raw_artifact_payloads,
            )?;
            let value = PortableRefitPackageV3::from_json_beside(json, states)?;
            let version = value.schema_version;
            (
                OwnerPayload::ChildRefit(Box::new(value)),
                version,
                "dagml_tcv1",
            )
        }
        FACET_PREDICTION_CACHES => {
            let value: BundlePredictionCachePayloadSet = strict_decode(json)?;
            value.validate()?;
            let version = value.schema_version;
            (
                OwnerPayload::Caches(value),
                version,
                FACET_PREDICTION_CACHES_PROFILE,
            )
        }
        FACET_EXECUTION_PLAN => {
            let _: ExecutionPlan = strict_decode(json)?;
            (
                OwnerPayload::Plan(Box::new(ExecutionPlan::from_json(json)?)),
                1,
                FACET_EXECUTION_PLAN_PROFILE,
            )
        }
        _ => unreachable!("known content type matched above"),
    };
    if content.version != version {
        return Err(error(
            "content type version is not the payload version that this version reads",
        ));
    }
    let fingerprint = match signed {
        Some(fingerprint) => fingerprint.map_err(|cause| error(cause.to_string()))?,
        None => {
            let projection = match &payload {
                OwnerPayload::Graph(value) => serde_json::to_vec(value)?,
                OwnerPayload::Bundle(value) => without_states(|| serde_json::to_vec(value))?,
                OwnerPayload::Scores(value) => serde_json::to_vec(value)?,
                OwnerPayload::Caches(value) => serde_json::to_vec(value)?,
                OwnerPayload::Plan(value) => serde_json::to_vec(value)?,
                _ => return Err(error("new facet profile lacks a typed owner projection")),
            };
            facet_domain(profile, content, typed(&projection)?)?
        }
    };
    Ok(Some(proof(
        content,
        bytes.to_vec().into(),
        profile,
        fingerprint,
        payload,
    )))
}

fn proof(
    content: &FacetContentType,
    bytes: StateBytes,
    profile: &str,
    fingerprint: String,
    payload: OwnerPayload,
) -> ValidatedOwnerArtifact {
    ValidatedOwnerArtifact {
        bytes,
        content_type: content.clone(),
        identity: OwnerIdentity {
            owner: "dag-ml".into(),
            schema: content.id.clone(),
            schema_version: content.version,
            fingerprint_profile: profile.into(),
            fingerprint,
        },
        payload,
    }
}

/// A container has the states as members, so the JSON of a facet does not repeat them.
fn stand_beside(states: &FittedStates) -> FacetResult<()> {
    if !states.is_empty() {
        return Err(invalid_payload(
            "the root of a facet holds fitted states as text: write it without them, and give each state its own member",
        ));
    }
    Ok(())
}

fn owner_object<T: Serialize>(
    id: &str,
    version: u32,
    value: &T,
    states: &FittedStates,
) -> FacetResult<ValidatedOwnerArtifact> {
    let states = states.values();
    let states = states.map(|state| (state.sha256().to_string(), state.clone()));
    validate_owner_facet_beside(
        &FacetContentType::new(id, version),
        &without_states(|| crate::stable_json::to_vec(value))?,
        &states.collect(),
    )?
    .ok_or_else(|| error("unsupported builder content"))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FacetSemanticStatus {
    Validated,
    Unverified,
    Mismatch,
}

/// Process-local verdict, serialized only as non-authoritative diagnostics.
/// ```compile_fail
/// use dag_ml_core::FacetLinkVerdict;
/// let forged: FacetLinkVerdict = serde_json::from_str("{}").unwrap();
/// forged.require_validated().unwrap();
/// ```
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct FacetLinkVerdict {
    pub status: FacetSemanticStatus,
    pub reason: String,
}

impl FacetLinkVerdict {
    pub fn unverified(reason: impl Into<String>) -> Self {
        Self {
            status: FacetSemanticStatus::Unverified,
            reason: reason.into(),
        }
    }
    pub fn comparison(equal: bool, reason: &str) -> Self {
        Self {
            status: if equal {
                FacetSemanticStatus::Validated
            } else {
                FacetSemanticStatus::Mismatch
            },
            reason: reason.into(),
        }
    }
    pub fn require_validated(&self) -> FacetResult<()> {
        if self.status != FacetSemanticStatus::Validated {
            return Err(match self.status {
                FacetSemanticStatus::Mismatch => mismatch(&self.reason),
                _ => FacetRefusal::UnverifiedEvidence {
                    detail: self.reason.clone(),
                },
            });
        }
        Ok(())
    }
}

/// Diagnostic report entry; JSON cannot mint a live validated result.
/// ```compile_fail
/// use dag_ml_core::FacetLinkValidation;
/// let forged: FacetLinkValidation = serde_json::from_str("{}").unwrap();
/// ```
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct FacetLinkValidation {
    pub link_id: String,
    pub verdict: FacetLinkVerdict,
}

/// Separate, explicitly trusted composition port. Implementors must validate
/// actual IO bytes/identity AND the IO-to-DMD/DAG envelope/binding projection
/// for this target/cohort. Equality to TrainingDataIdentity is NOT that proof.
/// This port must not hydrate models or obtain feature buffers in DAG.
pub trait FacetDatasetBindingValidator {
    fn validate_dataset_binding(
        &self,
        dataset: &ArtifactFacet,
        original_dataset_bytes: Option<&[u8]>,
        target: &ValidatedOwnerArtifact,
    ) -> FacetResult<FacetLinkVerdict>;
}

#[derive(Default)]
pub struct FacetValidationContext<'a> {
    pub owner_proofs: BTreeMap<String, ValidatedOwnerArtifact>,
    /// Supplied candidate bytes, not owner validation. The known raw identity
    /// and optional root SHA are checked before a separate semantic port runs.
    pub external_bytes: BTreeMap<String, Vec<u8>>,
    pub dataset_binding_validator: Option<&'a dyn FacetDatasetBindingValidator>,
}

impl FacetValidationContext<'_> {
    /// Attach a live composition authority without cloning retained owner bytes
    /// or requiring the IO proof/provider to have a static lifetime.
    pub fn with_dataset_binding_validator(
        self,
        validator: &dyn FacetDatasetBindingValidator,
    ) -> FacetValidationContext<'_> {
        FacetValidationContext {
            owner_proofs: self.owner_proofs,
            external_bytes: self.external_bytes,
            dataset_binding_validator: Some(validator),
        }
    }
}

fn payload_accepts_kind(payload: &OwnerPayload, kind: ArtifactFacetKind) -> bool {
    use ArtifactFacetKind::*;
    if matches!(kind, Attachment | Provenance) {
        // Storage/inspection only: neither kind is a scientific endpoint.
        return true;
    }
    match payload {
        OwnerPayload::Graph(_) => kind == Recipe,
        OwnerPayload::Bundle(_) => kind == Run,
        OwnerPayload::Scores(_) => kind == Score,
        OwnerPayload::Outcome(_) => matches!(kind, Result | TrainingEvidence | Run),
        OwnerPayload::Predictor(_) => kind == Model,
        OwnerPayload::InitialRefit(_) => matches!(kind, FullRefit | Model | Run),
        OwnerPayload::ChildRefit(_) => matches!(kind, FullRefit | Run),
        OwnerPayload::Caches(_) => kind == Prediction,
        OwnerPayload::Plan(_) => false,
    }
}

fn check_candidate_bytes(artifact: &ArtifactFacet, bytes: &[u8]) -> FacetResult<()> {
    let raw = facet_sha256(bytes);
    if artifact.identity.fingerprint_profile == "sha256.raw.v1" {
        check_sha256(&artifact.identity.fingerprint)?;
        if artifact.identity.fingerprint != raw {
            return Err(mismatch("supplied bytes mismatch sha256.raw.v1 identity"));
        }
    }
    if let ArtifactFacetStorage::Reference {
        root_sha256: Some(expected),
    } = &artifact.storage
    {
        if expected != &raw {
            return Err(mismatch(
                "supplied candidate bytes mismatch reference root SHA",
            ));
        }
    }
    Ok(())
}

fn matches_proof(artifact: &ArtifactFacet, proof: &ValidatedOwnerArtifact) -> FacetResult<()> {
    if !payload_accepts_kind(&proof.payload, artifact.kind) {
        return Err(mismatch(format!(
            "known owner payload is incompatible with scientific kind for `{}`",
            artifact.id
        )));
    }
    if artifact.content_type != proof.content_type
        || artifact.identity != proof.identity
        || artifact.owner != proof.identity.owner
    {
        return Err(mismatch(format!(
            "supplied proof identity mismatch for `{}`",
            artifact.id
        )));
    }
    if let ArtifactFacetStorage::Reference {
        root_sha256: Some(raw),
    } = &artifact.storage
    {
        if raw != proof.raw_sha256() {
            return Err(mismatch("reference raw SHA mismatch"));
        }
    }
    Ok(())
}

/// Inspect links using only live owner proofs. Mismatches are returned for
/// diagnostic use; use [`validate_artifact_facet_links`] before any action.
pub fn inspect_artifact_facet_links(
    graph: &ArtifactFacetGraph,
    context: &FacetValidationContext<'_>,
) -> FacetResult<Vec<FacetLinkValidation>> {
    graph.validate_structure()?;
    for (id, proof) in &context.owner_proofs {
        let artifact = graph
            .artifacts
            .iter()
            .find(|artifact| &artifact.id == id)
            .ok_or_else(|| error("proof supplied for undeclared artifact"))?;
        matches_proof(artifact, proof)?;
    }
    let artifacts = graph
        .artifacts
        .iter()
        .map(|artifact| (artifact.id.as_str(), artifact))
        .collect::<BTreeMap<_, _>>();
    for (id, bytes) in &context.external_bytes {
        let artifact = artifacts
            .get(id.as_str())
            .ok_or_else(|| error("candidate bytes supplied for undeclared artifact"))?;
        check_candidate_bytes(artifact, bytes)?;
    }
    graph.links.iter().map(|link| {
        let source = artifacts[link.source_artifact.as_str()];
        let target = artifacts[link.target_artifact.as_str()];
        let verdict = if link.owner != "dag-ml" {
            FacetLinkVerdict::unverified("relation owner is unsupported")
        } else if link.relation == ArtifactFacetRelation::DatasetOf {
            match (context.dataset_binding_validator, context.owner_proofs.get(&target.id)) {
                (Some(port), Some(target_proof)) => {
                    let bytes = context.external_bytes.get(&source.id).map(|bytes| &**bytes);
                    port.validate_dataset_binding(source, bytes, target_proof)?
                }
                _ => FacetLinkVerdict::unverified("actual IO identity and IO-to-DMD/DAG envelope/binding proof are absent"),
            }
        } else {
            match (context.owner_proofs.get(&source.id), context.owner_proofs.get(&target.id)) {
                (Some(source), Some(target)) => compare_link(link, source, target, graph, context)?,
                _ => FacetLinkVerdict::unverified("owner bytes/proof are unresolved; a reference is not a missing container body"),
            }
        };
        Ok(FacetLinkValidation { link_id: link.id.clone(), verdict })
    }).collect()
}

/// Refuse every known mismatch, including mismatched supplied proofs. Missing
/// evidence stays explicitly unverified; callers must require the particular
/// validated links needed by their operation.
pub fn validate_artifact_facet_links(
    graph: &ArtifactFacetGraph,
    context: &FacetValidationContext<'_>,
) -> FacetResult<Vec<FacetLinkValidation>> {
    let report = inspect_artifact_facet_links(graph, context)?;
    if let Some(link) = report
        .iter()
        .find(|link| link.verdict.status == FacetSemanticStatus::Mismatch)
    {
        return Err(mismatch(format!(
            "link `{}` mismatch: {}",
            link.link_id, link.verdict.reason
        )));
    }
    Ok(report)
}

fn proof_identity_of_object<T: Serialize>(
    proof: &ValidatedOwnerArtifact,
    id: &str,
    version: u32,
    object: &T,
    states: &FittedStates,
) -> FacetResult<bool> {
    Ok(proof.identity == owner_object(id, version, object, states)?.identity)
}

fn optional_caches_match(
    proof: &ValidatedOwnerArtifact,
    caches: Option<&BundlePredictionCachePayloadSet>,
) -> FacetResult<bool> {
    match caches {
        Some(caches) => proof_identity_of_object(
            proof,
            FACET_PREDICTION_CACHES,
            caches.schema_version,
            caches,
            &FittedStates::new(),
        ),
        None => Ok(false),
    }
}

fn graph_of(payload: &OwnerPayload) -> Option<&GraphSpec> {
    match payload {
        OwnerPayload::Graph(graph) => Some(graph),
        OwnerPayload::Outcome(outcome) => Some(&outcome.effective_plan.graph_plan.graph),
        OwnerPayload::Predictor(package) => Some(&package.template.graph),
        OwnerPayload::InitialRefit(package) => Some(&package.effective_plan.graph_plan.graph),
        OwnerPayload::ChildRefit(package) => Some(&package.outcome.effective_plan.graph_plan.graph),
        OwnerPayload::Plan(plan) => Some(&plan.graph_plan.graph),
        _ => None,
    }
}

fn compare_link(
    link: &ArtifactFacetLink,
    source: &ValidatedOwnerArtifact,
    target: &ValidatedOwnerArtifact,
    graph: &ArtifactFacetGraph,
    context: &FacetValidationContext<'_>,
) -> FacetResult<FacetLinkVerdict> {
    use ArtifactFacetRelation::*;
    use OwnerPayload::*;
    match link.relation {
        RecipeOf => {
            if let Graph(recipe) = &source.payload {
                if let Some(graph) = graph_of(&target.payload) {
                    return Ok(FacetLinkVerdict::comparison(
                        recipe == graph
                            || proof_identity_of_object(
                                source,
                                FACET_GRAPH_SPEC,
                                1,
                                graph,
                                &FittedStates::new(),
                            )?,
                        "compiled GraphSpec identity compared with owner target graph",
                    ));
                }
                if let Bundle(bundle) = &target.payload {
                    return Ok(FacetLinkVerdict::comparison(
                        crate::campaign::stable_json_fingerprint(
                            graph_of(&source.payload).expect("graph payload checked"),
                        )? == bundle.graph_fingerprint,
                        "current owner graph fingerprint compared with exact bundle graph binding",
                    ));
                }
            }
        }
        EvidenceFor => {
            if let (Outcome(outcome), Predictor(package)) = (&source.payload, &target.payload) {
                return Ok(FacetLinkVerdict::comparison(
                    predictor_matches_outcome(outcome, package)?,
                    "current outcome/package selection, output, data and fitted-state closure",
                ));
            }
        }
        RefitOf => {
            if let (ChildRefit(child), Outcome(parent)) = (&source.payload, &target.payload) {
                if child.outcome.recipe.parent_outcome != parent.to_reference()? {
                    return Ok(FacetLinkVerdict::comparison(
                        false,
                        "child refit parent outcome reference mismatch",
                    ));
                }
                // Only a declared evidence_for edge may supply the source
                // package witness. Unlinked context proofs have no authority.
                let mut witness: Option<&ValidatedOwnerArtifact> = None;
                for edge in graph.links.iter().filter(|edge| {
                    edge.owner == "dag-ml"
                        && edge.relation == EvidenceFor
                        && edge.source_artifact == link.target_artifact
                }) {
                    if let Some(proof) = context.owner_proofs.get(&edge.target_artifact) {
                        if let Predictor(package) = &proof.payload {
                            if package.package_fingerprint
                                == child.outcome.recipe.parent_package_fingerprint
                            {
                                // The validated PPC self-fingerprint includes its
                                // package ID/version. Exact parent FP uniquely
                                // selects this owner identity (absent collision).
                                witness = Some(proof);
                            }
                        }
                    }
                }
                if let Some(ValidatedOwnerArtifact {
                    payload: Predictor(package),
                    ..
                }) = witness
                {
                    child
                        .outcome
                        .recipe
                        .validate_against_source_package(package)?;
                    return Ok(FacetLinkVerdict::comparison(predictor_matches_outcome(parent, package)?,
                        "declared source package and parent outcome match refit recipe; target evidence remains distinct"));
                }
                return Ok(FacetLinkVerdict::unverified(
                    "parent outcome agrees, but declared source-package evidence_for witness is unresolved",
                ));
            }
            if matches!(source.payload, InitialRefit(_)) {
                return Ok(FacetLinkVerdict::comparison(
                    false,
                    "initial full refit has no CV parent",
                ));
            }
        }
        Evaluates => {
            if let (Scores(scores), Outcome(outcome)) = (&source.payload, &target.payload) {
                if scores != &outcome.score_set
                    && !proof_identity_of_object(
                        source,
                        FACET_SCORE_SET,
                        outcome.score_set.schema_version,
                        &outcome.score_set,
                        &FittedStates::new(),
                    )?
                    || scores.plan_id != outcome.effective_plan.id
                {
                    return Ok(FacetLinkVerdict::comparison(
                        false,
                        "score does not match validated outcome score/plan",
                    ));
                }
            }
            return Ok(FacetLinkVerdict::unverified("complete evaluation population, target/class and scope evidence is not established by ScoreSet alone"));
        }
        ResidualOf => {
            return Ok(FacetLinkVerdict::unverified(
                "complete owner residual source/observed-target/population evidence is absent",
            ))
        }
        ProducedBy => {
            if matches!(target.payload, ChildRefit(_) | InitialRefit(_)) {
                let equal = source.identity == target.identity;
                return Ok(FacetLinkVerdict::comparison(
                    equal,
                    if equal {
                        "same validated refit package carries run identity"
                    } else {
                        "known owner source does not identify this refit run package"
                    },
                ));
            }
            if let Outcome(outcome) = &target.payload {
                if matches!(source.payload, ChildRefit(_) | InitialRefit(_)) {
                    return Ok(FacetLinkVerdict::comparison(
                        false,
                        "refit package does not identify this outcome run",
                    ));
                }
                let equal = match &source.payload {
                    Outcome(_) => Some(source.identity == target.identity),
                    Predictor(package) => Some(predictor_matches_outcome(outcome, package)?),
                    Scores(scores) => Some(
                        scores == &outcome.score_set
                            || proof_identity_of_object(
                                source,
                                FACET_SCORE_SET,
                                outcome.score_set.schema_version,
                                &outcome.score_set,
                                &FittedStates::new(),
                            )?,
                    ),
                    Caches(caches) => Some(
                        Some(caches) == outcome.portable_prediction_caches.as_ref()
                            || optional_caches_match(
                                source,
                                outcome.portable_prediction_caches.as_ref(),
                            )?,
                    ),
                    _ => None,
                };
                if let Some(equal) = equal {
                    return Ok(FacetLinkVerdict::comparison(equal, "owner-fingerprinted outcome binds producer run, outputs and exact owner content (no independent evaluation claim)"));
                }
            }
            if let Bundle(bundle) = &target.payload {
                let mut equal = None;
                match &source.payload {
                    Outcome(outcome) => {
                        equal = Some(proof_identity_of_object(
                            target,
                            FACET_EXECUTION_BUNDLE,
                            outcome.execution_bundle.schema_version,
                            &outcome.execution_bundle,
                            &outcome.execution_bundle.raw_artifact_payloads,
                        )?)
                    }
                    Predictor(package) => {
                        equal = Some(proof_identity_of_object(
                            target,
                            FACET_EXECUTION_BUNDLE,
                            package.execution_bundle.schema_version,
                            &package.execution_bundle,
                            &package.execution_bundle.raw_artifact_payloads,
                        )?)
                    }
                    Caches(caches) => equal = Some(caches.validate_against_bundle(bundle).is_ok()),
                    ChildRefit(_) | InitialRefit(_) => equal = Some(false),
                    Scores(_) => {
                        if let Some(scores) = &bundle.scores {
                            equal = Some(proof_identity_of_object(
                                source,
                                FACET_SCORE_SET,
                                scores.schema_version,
                                scores,
                                &FittedStates::new(),
                            )?);
                        }
                    }
                    _ => {}
                }
                if let Some(equal) = equal {
                    return Ok(if equal {
                        FacetLinkVerdict::unverified(
                            "bundle has no run label; an owner-fingerprinted outcome run identity is required",
                        )
                    } else {
                        FacetLinkVerdict::comparison(
                            false,
                            "execution bundle producer closure mismatch",
                        )
                    });
                }
            }
        }
        DatasetOf => unreachable!("dataset binding uses its separate port"),
    }
    Ok(FacetLinkVerdict::unverified(
        "current owner payloads do not prove this relation",
    ))
}

fn predictor_matches_outcome(
    outcome: &TrainingOutcome,
    package: &PortablePredictorPackage,
) -> FacetResult<bool> {
    // Both come from owner proofs: already validated, and immutable.
    Ok(package.training_outcome == outcome.validated_reference()?
        && package.execution_bundle == outcome.execution_bundle
        && package.effective_plan == outcome.effective_plan
        && package.template.graph == outcome.effective_plan.graph_plan.graph)
}

/// Neutral descriptor graph plus exact members. Proof/context is intentionally
/// process-local and is not serialized as an archive authorization assertion.
#[derive(Debug)]
pub struct ArtifactFacetExport {
    pub graph: ArtifactFacetGraph,
    pub members: BTreeMap<String, StateBytes>,
    pub context: FacetValidationContext<'static>,
}

impl std::fmt::Debug for FacetValidationContext<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FacetValidationContext")
            .field("owner_proofs", &self.owner_proofs)
            .field("external_byte_ids", &self.external_bytes.keys())
            .field(
                "has_dataset_binding_validator",
                &self.dataset_binding_validator.is_some(),
            )
            .finish()
    }
}

impl ArtifactFacetExport {
    fn new() -> Self {
        Self {
            graph: ArtifactFacetGraph::default(),
            members: BTreeMap::new(),
            context: FacetValidationContext::default(),
        }
    }

    fn add(
        &mut self,
        id: &str,
        kind: ArtifactFacetKind,
        proof: ValidatedOwnerArtifact,
        path: Option<&str>,
    ) -> FacetResult<()> {
        let storage = if let Some(path) = path {
            if self
                .members
                .insert(path.into(), proof.bytes.clone())
                .is_some()
            {
                return Err(error("duplicate builder member"));
            }
            ArtifactFacetStorage::Embedded {
                root_member: path.into(),
                member_paths: vec![path.into()],
            }
        } else {
            ArtifactFacetStorage::Reference {
                root_sha256: Some(proof.raw_sha256().to_owned()),
            }
        };
        self.graph.artifacts.push(ArtifactFacet {
            id: id.into(),
            kind,
            owner: proof.identity.owner.clone(),
            content_type: proof.content_type.clone(),
            identity: proof.identity.clone(),
            storage,
            requirements: None,
        });
        if self.context.owner_proofs.insert(id.into(), proof).is_some() {
            return Err(error("duplicate builder artifact"));
        }
        Ok(())
    }

    fn link(&mut self, relation: ArtifactFacetRelation, source: &str, target: &str) {
        self.graph.links.push(ArtifactFacetLink {
            id: format!("link:{}", self.graph.links.len()),
            owner: "dag-ml".into(),
            relation,
            source_artifact: source.into(),
            target_artifact: target.into(),
        });
    }

    fn add_raw_members(&mut self, facet_id: &str, payloads: &FittedStates) -> FacetResult<()> {
        let artifact = self
            .graph
            .artifacts
            .iter_mut()
            .find(|artifact| artifact.id == facet_id)
            .ok_or_else(|| error("raw member owner is absent"))?;
        let ArtifactFacetStorage::Embedded { member_paths, .. } = &mut artifact.storage else {
            return Err(error("raw member owner must be embedded"));
        };
        let mut paths = BTreeSet::new();
        for bytes in payloads.values() {
            let path = raw_state_path(facet_id, bytes);
            if let Some(existing) = self.members.get(&path) {
                if bytes != existing {
                    return Err(mismatch("raw content-address collision"));
                }
            } else {
                self.members.insert(path.clone(), bytes.clone());
            }
            paths.insert(path);
        }
        member_paths.extend(paths);
        Ok(())
    }

    /// Validate exact physical ownership without creating or opening a ZIP.
    pub fn validate(&self) -> FacetResult<Vec<FacetLinkValidation>> {
        validate_facet_export_members(&self.graph, &self.context, &self.members)
    }
}

fn validate_facet_export_members(
    graph: &ArtifactFacetGraph,
    context: &FacetValidationContext<'_>,
    members: &BTreeMap<String, StateBytes>,
) -> FacetResult<Vec<FacetLinkValidation>> {
    let report = validate_artifact_facet_links(graph, context)?;
    let mut claimed = BTreeSet::new();
    for artifact in &graph.artifacts {
        if let ArtifactFacetStorage::Embedded {
            root_member,
            member_paths,
        } = &artifact.storage
        {
            if let Some(proof) = context.owner_proofs.get(&artifact.id) {
                validate_facet_members(artifact, proof, members)?;
            } else if matches!(
                artifact.kind,
                ArtifactFacetKind::Model | ArtifactFacetKind::FullRefit
            ) {
                return Err(FacetRefusal::UnresolvedOwnerContent {
                    artifact_id: artifact.id.clone(),
                });
            } else if !members.contains_key(root_member) {
                return Err(error("missing embedded root bytes"));
            }
            for path in member_paths {
                claimed.insert(path);
            }
        }
    }
    if claimed != members.keys().collect::<BTreeSet<_>>() {
        return Err(error("exact member ownership mismatch"));
    }
    Ok(report)
}

/// Expected raw state mapping derived from a currently validated root package.
/// It is an inventory, not independent state or execution validation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct FacetStateMember {
    pub artifact_id: crate::ArtifactId,
    pub member_path: String,
    pub sha256: String,
    pub byte_length: u64,
    /// The fold of a model that a stack reads for new rows. None for a final model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fold_id: Option<crate::FoldId>,
}

fn raw_state_path(facet_id: &str, state: &StateBytes) -> String {
    format!(
        "dagml/facets/{}/states/{}.bin",
        facet_sha256(facet_id.as_bytes()),
        state.sha256()
    )
}

/// Borrow the original fitted-state payloads of a validated outcome or package.
pub fn raw_model_payloads(proof: &ValidatedOwnerArtifact) -> FacetResult<&FittedStates> {
    if let Some((_, _, raw)) = model_closure(&proof.payload) {
        return Ok(raw);
    }
    if let OwnerPayload::InitialRefit(package) = &proof.payload {
        return Ok(&package.raw_artifact_payloads);
    }
    Err(unsupported_payload(proof.content_type.id.clone()))
}

/// Resolve each owner ArtifactId to a deterministic content-addressed path in
/// this facet's namespace. Equal raw bytes share a member only within a facet.
/// This inventory describes external physical closure for Model/FullRefit only.
/// An ID and proof cannot establish the actual facet kind: readers must call
/// [`validate_facet_members`] for descriptor/proof agreement and the actual kind's
/// closure policy. Inventory alone never authorizes admission.
pub fn expected_facet_state_members(
    facet_id: &str,
    proof: &ValidatedOwnerArtifact,
) -> FacetResult<Vec<FacetStateMember>> {
    validate_facet_identifier(facet_id)?;
    let records = model_closure(&proof.payload).map_or(&[][..], |(_, records, _)| records);
    raw_model_payloads(proof)?
        .iter()
        .map(|(id, bytes)| {
            let record = records.iter().find(|record| record.artifact.id == *id);
            Ok(FacetStateMember {
                artifact_id: id.clone(),
                member_path: raw_state_path(facet_id, bytes),
                sha256: bytes.sha256().to_string(),
                byte_length: bytes.len() as u64,
                fold_id: record.and_then(|record| record.fold_id.clone()),
            })
        })
        .collect()
}

/// Verify external raw members against the actual validated root package,
/// including exact root bytes, declared membership, raw bytes and digests.
/// Only Model/FullRefit facets own external raw-state closure. Other proven
/// embedded kinds accept their root member only and return an empty inventory.
/// Stored inventory/diagnostic assertions are never used as proof.
pub fn validate_facet_state_members(
    artifact: &ArtifactFacet,
    proof: &ValidatedOwnerArtifact,
    members: &BTreeMap<String, StateBytes>,
) -> FacetResult<Vec<FacetStateMember>> {
    matches_proof(artifact, proof)?;
    let ArtifactFacetStorage::Embedded {
        root_member,
        member_paths,
    } = &artifact.storage
    else {
        return Err(unsupported_payload(
            "external state closure requires an embedded root",
        ));
    };
    if members.get(root_member).map(|bytes| &**bytes) != Some(proof.original_bytes()) {
        return Err(mismatch(
            "raw state closure root bytes differ from owner proof",
        ));
    }
    if !matches!(
        artifact.kind,
        ArtifactFacetKind::Model | ArtifactFacetKind::FullRefit
    ) {
        if member_paths.len() != 1 || member_paths.first() != Some(root_member) {
            return Err(mismatch(
                "proven non-state facet must contain exactly its root member",
            ));
        }
        return Ok(Vec::new());
    }
    let expected = expected_facet_state_members(&artifact.id, proof)?;
    let mut paths = BTreeSet::from([root_member.as_str()]);
    let raw = raw_model_payloads(proof)?;
    for state in &expected {
        paths.insert(state.member_path.as_str());
        let member = members.get(&state.member_path).map(|bytes| &**bytes);
        if member != raw.get(&state.artifact_id).map(|bytes| &**bytes) {
            return Err(mismatch(format!(
                "external raw member for `{}` differs from owner root",
                state.artifact_id
            )));
        }
    }
    if paths
        != member_paths
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>()
        || paths.len() != member_paths.len()
    {
        return Err(mismatch(
            "raw state member_paths do not exactly cover the root package closure",
        ));
    }
    Ok(expected)
}

/// Verify the identical physical-closure rule used by the direct exporter.
/// Every proven embedded facet retains exact original root bytes. Model and
/// FullRefit additionally require their exact content-addressed state closure;
/// every other kind requires member_paths to contain only root_member.
pub fn validate_facet_members(
    artifact: &ArtifactFacet,
    proof: &ValidatedOwnerArtifact,
    members: &BTreeMap<String, StateBytes>,
) -> FacetResult<Vec<FacetStateMember>> {
    validate_facet_state_members(artifact, proof, members)
}

/// Keep the signed bytes and the checked object together for archive assembly.
fn signed_proof(
    id: &str,
    version: u32,
    bytes: StateBytes,
    fingerprint: String,
    payload: OwnerPayload,
) -> ValidatedOwnerArtifact {
    proof(
        &FacetContentType::new(id, version),
        bytes,
        "dagml_tcv1",
        fingerprint,
        payload,
    )
}

fn training_proofs(
    outcome: TrainingOutcome,
    package: PortablePredictorPackage,
) -> crate::Result<(ValidatedOwnerArtifact, ValidatedOwnerArtifact)> {
    without_states(|| {
        Ok((
            signed_proof(
                FACET_TRAINING_OUTCOME,
                outcome.schema_version,
                crate::stable_json::to_vec(&outcome)?.into(),
                outcome.outcome_fingerprint.clone(),
                OwnerPayload::Outcome(Arc::new(outcome)),
            ),
            signed_proof(
                FACET_PREDICTOR_PACKAGE,
                package.schema_version,
                crate::stable_json::to_vec(&package)?.into(),
                package.package_fingerprint.clone(),
                OwnerPayload::Predictor(Arc::new(package)),
            ),
        ))
    })
}

impl TrainingOutcome {
    /// Export the package and retain both validation proofs for a writer in this process.
    pub fn into_predictor_proofs(
        self,
        package_id: String,
        mode: crate::FittedArtifactMode,
        load: ArtifactLoadMode,
    ) -> crate::Result<(ValidatedOwnerArtifact, ValidatedOwnerArtifact)> {
        let package = self.to_portable_predictor_package(package_id, mode, load)?;
        training_proofs(self, package)
    }
}

/// Read the signed parts of a structured run record once and retain their owner proofs.
pub fn training_proofs_from_record(
    outcome: &serde_json::Value,
    package: &serde_json::Value,
    states: &StatesBeside,
) -> crate::Result<(ValidatedOwnerArtifact, ValidatedOwnerArtifact)> {
    let (outcome, package) =
        PortablePredictorPackage::from_record_beside(outcome, package, states)?;
    training_proofs(outcome, package)
}

/// Capture current owner objects directly after training/package export and
/// before archive assembly. Original supplied bytes use the byte variant.
pub fn build_training_artifact_facets(
    outcome: &TrainingOutcome,
    package: &PortablePredictorPackage,
) -> FacetResult<ArtifactFacetExport> {
    let outcome_proof = owner_object(
        FACET_TRAINING_OUTCOME,
        outcome.schema_version,
        outcome,
        &outcome.execution_bundle.raw_artifact_payloads,
    )?;
    let package_proof = owner_object(
        FACET_PREDICTOR_PACKAGE,
        package.schema_version,
        package,
        &package.execution_bundle.raw_artifact_payloads,
    )?;
    build_training_proofs(outcome_proof, package_proof)
}

/// Original outcome/package bytes are kept byte-for-byte, not reconstructed
/// from their parsed objects, unless they hold fitted states as text, which
/// become members. Companions are serialized by their owner here.
pub fn build_training_artifact_facets_from_bytes(
    outcome_bytes: &[u8],
    package_bytes: &[u8],
) -> FacetResult<ArtifactFacetExport> {
    let (outcome, package) =
        trained_owner_proofs(outcome_bytes, package_bytes, &StatesBeside::new())?;
    build_training_proofs(outcome, package)
}

/// Check a pair of signed roots with their common fitted states and training influence.
pub fn trained_owner_proofs(
    outcome: &[u8],
    package: &[u8],
    states: &StatesBeside,
) -> FacetResult<(ValidatedOwnerArtifact, ValidatedOwnerArtifact)> {
    let outcome = trained_owner_proof(FACET_TRAINING_OUTCOME, outcome, states)?;
    let package = training_root(
        FACET_PREDICTOR_PACKAGE,
        package,
        states,
        true,
        outcome.training_outcome(),
    )?;
    Ok((outcome, package))
}

/// The proof of the JSON of an outcome, of a predictor package or of a refit package.
/// `states` has the fitted states that the JSON does not hold.
pub fn trained_owner_proof(
    id: &str,
    bytes: &[u8],
    states: &StatesBeside,
) -> FacetResult<ValidatedOwnerArtifact> {
    if id != FACET_REFIT_V3 {
        return training_root(id, bytes, states, true, None);
    }
    let json = std::str::from_utf8(bytes).map_err(|cause| invalid_payload(cause.to_string()))?;
    let value: PortableRefitPackageV3 = strict_decode(json)?;
    let held = &value.outcome.execution_bundle.raw_artifact_payloads;
    if !held.is_empty() {
        return owner_object(id, value.schema_version, &value, held);
    }
    validate_owner_facet_beside(
        &FacetContentType::new(id, value.schema_version),
        bytes,
        states,
    )?
    .ok_or_else(|| unsupported_payload(id))
}

fn training_root(
    id: &str,
    bytes: &[u8],
    states: &StatesBeside,
    extract: bool,
    outcome: Option<&TrainingOutcome>,
) -> FacetResult<ValidatedOwnerArtifact> {
    let json = std::str::from_utf8(bytes).map_err(|cause| invalid_payload(cause.to_string()))?;
    // A strict decode checks the shape and unknown fields. When the typed projection
    // is identical, the signature on the file also covers the decoded object.
    match id {
        FACET_TRAINING_OUTCOME => {
            let (value, raw) = signed_root::<TrainingOutcome>(json)?;
            let held = &value.execution_bundle.raw_artifact_payloads;
            if let Err(error) = stand_beside(held) {
                if !extract {
                    return Err(error);
                }
                return owner_object(id, value.schema_version, &value, held);
            }
            let value = TrainingOutcome::read_signed(raw, || Ok(value), states)?;
            Ok(signed_proof(
                id,
                value.schema_version,
                bytes.to_vec().into(),
                value.outcome_fingerprint.clone(),
                OwnerPayload::Outcome(Arc::new(value)),
            ))
        }
        FACET_PREDICTOR_PACKAGE => {
            let (value, raw) = signed_root::<PortablePredictorPackage>(json)?;
            let held = &value.execution_bundle.raw_artifact_payloads;
            if let Err(error) = stand_beside(held) {
                if !extract {
                    return Err(error);
                }
                return owner_object(id, value.schema_version, &value, held);
            }
            let value = PortablePredictorPackage::read_signed(
                raw,
                || Ok(value),
                states,
                outcome.map(|o| &o.training_influence),
            )?;
            Ok(signed_proof(
                id,
                value.schema_version,
                bytes.to_vec().into(),
                value.package_fingerprint.clone(),
                OwnerPayload::Predictor(Arc::new(value)),
            ))
        }
        _ => Err(unsupported_payload(id)),
    }
}

/// Export a standalone child from its validated refit proof without a parent link.
pub fn build_standalone_refit_proofs(
    proof: ValidatedOwnerArtifact,
) -> FacetResult<ArtifactFacetExport> {
    let package = proof
        .refit_package()
        .ok_or_else(|| error("expected refit package"))?;
    let mut export = ArtifactFacetExport::new();
    export.add(
        "recipe",
        ArtifactFacetKind::Recipe,
        owner_object(
            FACET_GRAPH_SPEC,
            1,
            &package.outcome.effective_plan.graph_plan.graph,
            &FittedStates::new(),
        )?,
        Some("dagml/recipe.json"),
    )?;
    export.add(
        "full_refit",
        ArtifactFacetKind::FullRefit,
        proof.clone(),
        Some("dagml/full_refit.json"),
    )?;
    export.add("refit_run", ArtifactFacetKind::Run, proof.clone(), None)?;
    export.add_raw_members(
        "full_refit",
        &package.outcome.execution_bundle.raw_artifact_payloads,
    )?;
    export.link(ArtifactFacetRelation::RecipeOf, "recipe", "full_refit");
    export.link(ArtifactFacetRelation::RecipeOf, "recipe", "refit_run");
    export.link(ArtifactFacetRelation::ProducedBy, "full_refit", "refit_run");
    export.validate()?;
    Ok(export)
}

/// A companion comes directly from a validated outcome or package.
fn companion<T: Serialize + Clone>(
    id: &str,
    version: u32,
    profile: &str,
    value: &T,
    wrap: impl FnOnce(T) -> OwnerPayload,
) -> FacetResult<ValidatedOwnerArtifact> {
    let content = FacetContentType::new(id, version);
    let bytes = without_states(|| crate::stable_json::to_vec(value))?;
    let fingerprint = facet_domain(profile, &content, typed(&bytes)?)?;
    Ok(proof(
        &content,
        bytes.into(),
        profile,
        fingerprint,
        wrap(value.clone()),
    ))
}

/// Export a training outcome and its matched package from validated proofs.
pub fn build_training_proofs(
    outcome_proof: ValidatedOwnerArtifact,
    package_proof: ValidatedOwnerArtifact,
) -> FacetResult<ArtifactFacetExport> {
    let OwnerPayload::Outcome(outcome) = &outcome_proof.payload else {
        return Err(error("expected outcome"));
    };
    let OwnerPayload::Predictor(package) = &package_proof.payload else {
        return Err(error("expected package"));
    };
    if !predictor_matches_outcome(outcome, package)? {
        return Err(mismatch("package/outcome mismatch"));
    }
    let mut export = ArtifactFacetExport::new();
    use ArtifactFacetKind::*;
    use ArtifactFacetRelation::*;
    let graph = companion(
        FACET_GRAPH_SPEC,
        1,
        FACET_GRAPH_SPEC_PROFILE,
        &package.template.graph,
        OwnerPayload::Graph,
    )?;
    export.add("recipe", Recipe, graph, Some("dagml/recipe.json"))?;
    let bundle = &outcome.execution_bundle;
    let bundle = companion(
        FACET_EXECUTION_BUNDLE,
        bundle.schema_version,
        FACET_EXECUTION_BUNDLE_PROFILE,
        bundle,
        |b| OwnerPayload::Bundle(Box::new(b)),
    )?;
    export.add("bundle", Attachment, bundle, Some("dagml/run.json"))?;
    let score = &outcome.score_set;
    let score = companion(
        FACET_SCORE_SET,
        score.schema_version,
        FACET_SCORE_SET_PROFILE,
        score,
        OwnerPayload::Scores,
    )?;
    export.add("score", Score, score, Some("dagml/score.json"))?;
    if let Some(caches) = &outcome.portable_prediction_caches {
        let prediction = companion(
            FACET_PREDICTION_CACHES,
            caches.schema_version,
            FACET_PREDICTION_CACHES_PROFILE,
            caches,
            OwnerPayload::Caches,
        )?;
        export.add(
            "prediction",
            Prediction,
            prediction,
            Some("dagml/prediction.json"),
        )?;
        export.link(ProducedBy, "prediction", "run");
    }
    let plan = companion(
        FACET_EXECUTION_PLAN,
        1,
        FACET_EXECUTION_PLAN_PROFILE,
        &outcome.effective_plan,
        |p| OwnerPayload::Plan(Box::new(p)),
    )?;
    export.add("plan", Attachment, plan, Some("dagml/plan.json"))?;
    let raw = package.execution_bundle.raw_artifact_payloads.clone();
    // TrainingOutcome's owner fingerprint binds the run label. Use the
    // full outcome identity for the run reference; bundle stays supporting
    // closure and cannot independently authorize a producer relation.
    export.add("run", Run, outcome_proof.clone(), None)?;
    export.add(
        "result",
        Result,
        outcome_proof.clone(),
        Some("dagml/result.json"),
    )?;
    // Same owner identity, resolved through this live context. Never assign
    // the outcome member to both facets or duplicate/rewrite owner-fingerprinted JSON.
    export.add("evidence", TrainingEvidence, outcome_proof, None)?;
    export.add("model", Model, package_proof, Some("dagml/model.json"))?;
    export.add_raw_members("model", &raw)?;
    for target in ["run", "result", "evidence", "model"] {
        export.link(RecipeOf, "recipe", target);
    }
    for source in ["model", "result", "evidence", "score"] {
        export.link(ProducedBy, source, "run");
    }
    export.link(EvidenceFor, "evidence", "model");
    export.link(Evaluates, "score", "result");
    export.validate()?;
    Ok(export)
}

/// A predictor package alone, as a file holds it: its recipe, its fitted states and no run.
pub fn build_model_artifact_facets(
    package: &PortablePredictorPackage,
) -> FacetResult<ArtifactFacetExport> {
    package.validate()?;
    let mut export = ArtifactFacetExport::new();
    let raw = &package.execution_bundle.raw_artifact_payloads;
    let model = owner_object(
        FACET_PREDICTOR_PACKAGE,
        package.schema_version,
        package,
        raw,
    )?;
    let graph = companion(
        FACET_GRAPH_SPEC,
        1,
        FACET_GRAPH_SPEC_PROFILE,
        &package.template.graph,
        OwnerPayload::Graph,
    )?;
    export.add(
        "recipe",
        ArtifactFacetKind::Recipe,
        graph,
        Some("dagml/recipe.json"),
    )?;
    export.add(
        "model",
        ArtifactFacetKind::Model,
        model,
        Some("dagml/model.json"),
    )?;
    export.add_raw_members("model", raw)?;
    export.link(ArtifactFacetRelation::RecipeOf, "recipe", "model");
    export.validate()?;
    Ok(export)
}

/// No CV parent or independent score is invented for an initial full refit.
pub fn build_initial_refit_artifact_facets(
    package: &InitialFullRefitPackage,
) -> FacetResult<ArtifactFacetExport> {
    package.validate()?;
    let mut export = ArtifactFacetExport::new();
    let proof = owner_object(
        FACET_INITIAL_REFIT,
        package.schema_version,
        package,
        &package.raw_artifact_payloads,
    )?;
    export.add(
        "recipe",
        ArtifactFacetKind::Recipe,
        owner_object(
            FACET_GRAPH_SPEC,
            1,
            &package.effective_plan.graph_plan.graph,
            &FittedStates::new(),
        )?,
        Some("dagml/recipe.json"),
    )?;
    export.add(
        "full_refit",
        ArtifactFacetKind::FullRefit,
        proof.clone(),
        Some("dagml/full_refit.json"),
    )?;
    export.add("model", ArtifactFacetKind::Model, proof.clone(), None)?;
    export.add("run", ArtifactFacetKind::Run, proof, None)?;
    export.add_raw_members("full_refit", &package.raw_artifact_payloads)?;
    for target in ["full_refit", "model", "run"] {
        export.link(ArtifactFacetRelation::RecipeOf, "recipe", target);
    }
    for source in ["full_refit", "model"] {
        export.link(ArtifactFacetRelation::ProducedBy, source, "run");
    }
    export.validate()?;
    Ok(export)
}

/// Target-bound child closure. The actual source package and outcome must be
/// supplied; source scores remain source evidence and are never child scores.
pub fn build_refit_artifact_facets(
    child: &PortableRefitPackageV3,
    parent: &TrainingOutcome,
    source_package: &PortablePredictorPackage,
) -> FacetResult<ArtifactFacetExport> {
    child.validate()?;
    child
        .outcome
        .recipe
        .validate_against_source_package(source_package)?;
    if child.outcome.recipe.parent_outcome != parent.to_reference()? {
        return Err(mismatch("refit parent outcome mismatch"));
    }
    let mut export = build_training_artifact_facets(parent, source_package)?;
    let proof = owner_object(
        FACET_REFIT_V3,
        child.schema_version,
        child,
        &child.outcome.execution_bundle.raw_artifact_payloads,
    )?;
    export.add(
        "full_refit",
        ArtifactFacetKind::FullRefit,
        proof.clone(),
        Some("dagml/full_refit.json"),
    )?;
    export.add("refit_run", ArtifactFacetKind::Run, proof, None)?;
    export.add_raw_members(
        "full_refit",
        &child.outcome.execution_bundle.raw_artifact_payloads,
    )?;
    export.link(ArtifactFacetRelation::RecipeOf, "recipe", "full_refit");
    export.link(ArtifactFacetRelation::ProducedBy, "full_refit", "refit_run");
    export.link(ArtifactFacetRelation::RefitOf, "full_refit", "evidence");
    export.validate()?;
    Ok(export)
}

/// Check declared host/runtime capabilities before a caller considers any
/// hydration. Success is a prerequisite check, NOT executable admission.
/// There is no resolver/loader callback here and `load_with` is never called.
pub fn check_facet_hydration_requirements(
    proof: &ValidatedOwnerArtifact,
    available_capabilities: &BTreeSet<String>,
    trust_host_serializers: bool,
) -> FacetResult<()> {
    let OwnerPayload::Predictor(package) = &proof.payload else {
        return Err(unsupported_payload(proof.content_type.id.clone()));
    };
    for binding in &package.artifact_bindings {
        let record = package
            .execution_bundle
            .refit_artifacts
            .iter()
            .find(|record| record.artifact.id == binding.artifact_id)
            .ok_or_else(|| error("artifact binding has no record"))?;
        let executable_serializer = matches!(
            record.artifact.backend,
            Some(
                crate::ArtifactBackend::Joblib
                    | crate::ArtifactBackend::Rds
                    | crate::ArtifactBackend::Mat
                    | crate::ArtifactBackend::Torch
                    | crate::ArtifactBackend::Tensorflow
            )
        );
        if binding.load_mode != ArtifactLoadMode::NativePortable || executable_serializer {
            if !trust_host_serializers {
                return Err(FacetRefusal::MissingTrust);
            }
            let backend = record
                .artifact
                .backend
                .ok_or_else(|| error("host serializer backend is undeclared"))?;
            for capability in [
                format!("controller:{}", record.controller_id),
                format!("serializer:{backend:?}").to_lowercase(),
            ] {
                if !available_capabilities.contains(&capability) {
                    return Err(FacetRefusal::MissingCapability { capability });
                }
            }
            if let Some(plugin) = &record.artifact.plugin {
                let version = record
                    .artifact
                    .plugin_version
                    .as_deref()
                    .ok_or_else(|| error("host runtime plugin version is undeclared"))?;
                let capability = format!("plugin:{plugin}:{version}");
                if !available_capabilities.contains(&capability) {
                    return Err(FacetRefusal::MissingCapability { capability });
                }
            }
        } else if !available_capabilities.contains("dagml.native-artifact-runtime.v1") {
            return Err(FacetRefusal::MissingCapability {
                capability: "dagml.native-artifact-runtime.v1".into(),
            });
        }
    }
    Ok(())
}

/// Caller-supplied IO descriptor vocabulary; it grants no owner admission.
#[derive(Clone, Copy, Debug)]
pub struct FacetDatasetContract<'a> {
    pub owner: &'a str,
    pub content_types: &'a [(&'a str, u32)],
}

/// Structural entrypoint roles, not proof of executable admission.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FacetEntrypointRole {
    StoredPredict {
        root_id: String,
        input_ids: Vec<String>,
    },
    ExternalPredict {
        root_id: String,
        schema_anchor: Option<String>,
    },
    ExternalCalibrate {
        model_id: String,
        outcome_id: String,
    },
}

/// Resolve only declared descriptor roles. IO validates dataset bytes separately.
pub fn resolve_facet_entrypoint(
    entrypoint_owner: &str,
    operation: &str,
    root_artifact: &str,
    input_artifacts: &[String],
    requirements: Option<&str>,
    graph: &ArtifactFacetGraph,
    dataset: &FacetDatasetContract<'_>,
) -> FacetResult<FacetEntrypointRole> {
    graph.validate_structure()?;
    if dataset.owner.trim().is_empty()
        || dataset.owner == "dag-ml"
        || dataset.content_types.is_empty()
        || dataset
            .content_types
            .iter()
            .any(|(id, version)| id.trim().is_empty() || *version == 0)
    {
        return Err(error("invalid dataset contract"));
    }
    if entrypoint_owner != "dag-ml" {
        return Err(mismatch("entrypoint must be DAG-owned"));
    }
    if !matches!(
        operation,
        "predict" | "predict-external" | "calibrate-external"
    ) {
        return Err(FacetRefusal::UnsupportedOperation {
            operation: operation.into(),
        });
    }
    let find = |id: &str| {
        graph
            .artifacts
            .iter()
            .find(|artifact| artifact.id == id)
            .ok_or_else(|| error("undeclared operation artifact"))
    };
    let root = find(root_artifact)?;
    let mut seen = BTreeSet::new();
    for id in input_artifacts {
        if !seen.insert(id) {
            return Err(error("duplicate operation artifact"));
        }
        find(id)?;
    }
    if let Some(id) = requirements {
        find(id)?;
    }
    let root_kind = if operation == "calibrate-external" {
        root.kind == ArtifactFacetKind::Model
    } else {
        matches!(
            root.kind,
            ArtifactFacetKind::Model | ArtifactFacetKind::FullRefit
        )
    };
    if root.owner != "dag-ml" || !root_kind {
        return Err(mismatch("invalid operation root"));
    }
    let embedded = |artifact: &ArtifactFacet| -> FacetResult<()> {
        if matches!(artifact.storage, ArtifactFacetStorage::Reference { .. }) {
            return Err(FacetRefusal::UnresolvedOwnerContent {
                artifact_id: artifact.id.clone(),
            });
        }
        Ok(())
    };
    embedded(root)?;
    let check_dataset = |artifact: &ArtifactFacet| -> FacetResult<()> {
        if artifact.kind != ArtifactFacetKind::Dataset
            || artifact.owner != dataset.owner
            || !dataset.content_types.contains(&(
                artifact.content_type.id.as_str(),
                artifact.content_type.version,
            ))
        {
            return Err(mismatch("dataset descriptor does not match contract"));
        }
        embedded(artifact)
    };
    match operation {
        "predict" => {
            if input_artifacts.len() != 1 {
                return Err(FacetRefusal::UnsupportedOperation {
                    operation: operation.into(),
                });
            }
            if requirements.is_some() {
                return Err(mismatch("stored predict requirements must be null"));
            }
            check_dataset(find(&input_artifacts[0])?)?;
            Ok(FacetEntrypointRole::StoredPredict {
                root_id: root.id.clone(),
                input_ids: input_artifacts.to_vec(),
            })
        }
        "predict-external" => {
            if !input_artifacts.is_empty() {
                return Err(mismatch("external operation inputs must be empty"));
            }
            if let Some(id) = requirements {
                check_dataset(find(id)?)?;
            }
            Ok(FacetEntrypointRole::ExternalPredict {
                root_id: root.id.clone(),
                schema_anchor: requirements.map(str::to_owned),
            })
        }
        "calibrate-external" => {
            if !input_artifacts.is_empty() {
                return Err(mismatch("external operation inputs must be empty"));
            }
            let id = requirements.ok_or_else(|| mismatch("calibration outcome is required"))?;
            let outcome = find(id)?;
            if outcome.owner != "dag-ml"
                || !matches!(
                    outcome.kind,
                    ArtifactFacetKind::Result | ArtifactFacetKind::TrainingEvidence
                )
            {
                return Err(mismatch("invalid calibration outcome"));
            }
            Ok(FacetEntrypointRole::ExternalCalibrate {
                model_id: root.id.clone(),
                outcome_id: outcome.id.clone(),
            })
        }
        _ => unreachable!(),
    }
}

/// Inspect-only admission from actual validated content. Execution operations
/// need their own live owner execution validator and are explicitly refused.
/// Container SHA/entrypoint binding belongs to Core, outside this API.
pub fn require_facet_operation(
    operation: &str,
    root_artifact: &str,
    input_artifacts: &[String],
    graph: &ArtifactFacetGraph,
    context: &FacetValidationContext<'_>,
) -> FacetResult<()> {
    validate_artifact_facet_links(graph, context)?;
    for id in std::iter::once(root_artifact).chain(input_artifacts.iter().map(String::as_str)) {
        if !graph.artifacts.iter().any(|artifact| artifact.id == id) {
            return Err(error("undeclared operation artifact"));
        }
        if !context.owner_proofs.contains_key(id) {
            return Err(FacetRefusal::UnresolvedOwnerContent {
                artifact_id: id.into(),
            });
        }
    }
    let proof = context.owner_proofs.get(root_artifact).ok_or_else(|| {
        FacetRefusal::UnresolvedOwnerContent {
            artifact_id: root_artifact.into(),
        }
    })?;
    match operation {
        "inspect" => Ok(()),
        "score-inspect"
            if matches!(proof.payload, OwnerPayload::Scores(_))
                && graph.artifacts.iter().any(|artifact| {
                    artifact.id == root_artifact && artifact.kind == ArtifactFacetKind::Score
                }) =>
        {
            Ok(())
        }
        _ => Err(FacetRefusal::UnsupportedOperation {
            operation: operation.into(),
        }),
    }
}

type OwnerModelClosure<'a> = (
    &'a ExecutionPlan,
    &'a [crate::RefitArtifactRecord],
    &'a FittedStates,
);

fn model_closure(payload: &OwnerPayload) -> Option<OwnerModelClosure<'_>> {
    match payload {
        OwnerPayload::Outcome(value) => Some((
            &value.effective_plan,
            &value.execution_bundle.refit_artifacts,
            &value.execution_bundle.raw_artifact_payloads,
        )),
        OwnerPayload::Predictor(value) => Some((
            &value.effective_plan,
            &value.execution_bundle.refit_artifacts,
            &value.execution_bundle.raw_artifact_payloads,
        )),
        OwnerPayload::ChildRefit(value) => Some((
            &value.outcome.effective_plan,
            &value.outcome.execution_bundle.refit_artifacts,
            &value.outcome.execution_bundle.raw_artifact_payloads,
        )),
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FacetModelStateInspection {
    pub artifact_id: String,
    pub verdict: FacetLinkVerdict,
    pub native_descriptor: Option<crate::NativePredictorDescriptorV1>,
}

/// Payload validation proves owner-fingerprinted control closure, not opaque fitted-state
/// semantics. Without a live owner runtime those state claims are unverified.
pub fn inspect_facet_model_states(
    proof: &ValidatedOwnerArtifact,
) -> FacetResult<Vec<FacetModelStateInspection>> {
    let records = facet_model_records(proof)?;
    Ok(records
        .into_iter()
        .map(|record| FacetModelStateInspection {
            artifact_id: record.artifact.id.to_string(),
            verdict: FacetLinkVerdict::unverified(
                "actual owner runtime inspection absent; model state remains opaque",
            ),
            native_descriptor: None,
        })
        .collect())
}

/// Borrow the fitted-state records in their validated model order.
pub fn facet_model_records(
    proof: &ValidatedOwnerArtifact,
) -> FacetResult<Vec<&crate::RefitArtifactRecord>> {
    let payload = &proof.payload;
    if let Some((_, records, _)) = model_closure(payload) {
        return Ok(records.iter().collect());
    }
    if let OwnerPayload::InitialRefit(package) = payload {
        return Ok(package
            .artifacts
            .iter()
            .map(|artifact| &artifact.record)
            .collect());
    }
    Err(unsupported_payload("model state closure"))
}

/// Borrowed projection of existing schema2 owner state, never persisted admission
/// or an additional calibration artifact. Owner validation checks the retained
/// replay and the pre-conformal anchor, rather than the changed outcome hash.
#[derive(Debug, Serialize)]
pub struct FacetCalibrationView<'a> {
    pub binding_id: &'a str,
    pub target_names: &'a [String],
    pub calibration_fingerprint: &'a str,
    pub pre_conformal_outcome_fingerprint: &'a str,
    pub bundle_reference: &'a crate::ConformalCalibrationRef,
    /// The replay that calibrated. A package without samples names it and does not hold it.
    pub calibration_replay_outcome_fingerprint: &'a str,
}

pub fn facet_calibration_view(
    proof: &ValidatedOwnerArtifact,
) -> FacetResult<Option<FacetCalibrationView<'_>>> {
    let (calibration, reference) = match &proof.payload {
        OwnerPayload::Outcome(outcome) => {
            outcome.validate()?;
            (
                &outcome.conformal_calibration,
                &outcome.execution_bundle.conformal_calibration,
            )
        }
        OwnerPayload::Predictor(package) => {
            package.validate()?;
            (
                &package.conformal_calibration,
                &package.execution_bundle.conformal_calibration,
            )
        }
        _ => return Err(unsupported_payload(proof.content_type.id.clone())),
    };
    match (calibration, reference) {
        (None, None) => Ok(None),
        (Some(calibration), Some(reference)) => Ok(Some(FacetCalibrationView {
            binding_id: &calibration.binding_id,
            target_names: &calibration.target_names,
            calibration_fingerprint: &calibration.calibration_fingerprint,
            pre_conformal_outcome_fingerprint: &calibration
                .context
                .source_training_outcome_fingerprint,
            bundle_reference: reference,
            calibration_replay_outcome_fingerprint: &calibration
                .context
                .calibration_replay_outcome_fingerprint,
        })),
        _ => Err(mismatch("incomplete owner calibration closure")),
    }
}

/// Actual replay/truth inputs to an explicit calibration action. The caller
/// supplies no calibration context or provenance hashes; the owner derives them.
pub struct FacetCalibrationRequest<'a> {
    pub replay: &'a crate::TrainingReplayOutcome,
    pub binding_id: &'a str,
    pub relations: &'a crate::Relations,
    pub truth: crate::ConformalCalibrationTruth,
    pub coverages: Vec<f64>,
    pub multi_target_policy: crate::ConformalMultiTargetPolicy,
    pub small_sample_policy: crate::ConformalSmallSamplePolicy,
}

struct CalibrationPrefix<'a> {
    source: &'a TrainingOutcome,
    package: &'a PortablePredictorPackage,
}

fn calibration_prefix<'a>(
    graph: &ArtifactFacetGraph,
    context: &'a FacetValidationContext<'_>,
    members: &BTreeMap<String, StateBytes>,
    outcome_id: &str,
    package_id: &str,
    binding_id: &str,
) -> FacetResult<CalibrationPrefix<'a>> {
    validate_facet_export_members(graph, context, members)?;
    let outcome_artifact = graph
        .artifacts
        .iter()
        .find(|artifact| artifact.id == outcome_id)
        .ok_or_else(|| error("calibration outcome is undeclared"))?;
    let package_artifact = graph
        .artifacts
        .iter()
        .find(|artifact| artifact.id == package_id)
        .ok_or_else(|| error("calibration model is undeclared"))?;
    if !matches!(
        outcome_artifact.kind,
        ArtifactFacetKind::Result | ArtifactFacetKind::TrainingEvidence
    ) || package_artifact.kind != ArtifactFacetKind::Model
    {
        return Err(mismatch(
            "calibration requires declared result/evidence and model facets",
        ));
    }
    let outcome = context.owner_proofs.get(outcome_id).ok_or_else(|| {
        FacetRefusal::UnresolvedOwnerContent {
            artifact_id: outcome_id.into(),
        }
    })?;
    let package = context.owner_proofs.get(package_id).ok_or_else(|| {
        FacetRefusal::UnresolvedOwnerContent {
            artifact_id: package_id.into(),
        }
    })?;
    matches_proof(outcome_artifact, outcome)?;
    validate_facet_members(package_artifact, package, members)?;
    let (OwnerPayload::Outcome(source), OwnerPayload::Predictor(package)) =
        (&outcome.payload, &package.payload)
    else {
        return Err(unsupported_payload(
            "calibration requires outcome and predictor package",
        ));
    };
    if !predictor_matches_outcome(source, package)? {
        return Err(mismatch("calibration source package/outcome mismatch"));
    }
    if source.conformal_calibration.is_some() {
        return Err(FacetRefusal::UnsupportedOperation {
            operation: "recalibrate an already calibrated outcome".into(),
        });
    }
    let binding = package
        .output_bindings
        .iter()
        .find(|binding| binding.binding_id == binding_id)
        .ok_or_else(|| {
            mismatch("requested calibration binding is not a validated package output binding")
        })?;
    if binding.prediction_kind != crate::PredictionKind::RegressionPoint {
        return Err(FacetRefusal::UnsupportedOperation {
            operation: "calibrate a non-regression-point output binding".into(),
        });
    }
    Ok(CalibrationPrefix { source, package })
}

/// Validate the static calibration closure without invoking replay or runtime.
pub fn preflight_facet_calibration(
    graph: &ArtifactFacetGraph,
    context: &FacetValidationContext<'_>,
    members: &BTreeMap<String, StateBytes>,
    outcome_id: &str,
    package_id: &str,
    binding_id: &str,
) -> FacetResult<()> {
    calibration_prefix(graph, context, members, outcome_id, package_id, binding_id).map(|_| ())
}

/// Return a complete newly calibrated owner set. Does not patch a container,
/// claim preservation of unrelated attachments, train a model, or confer an
/// independent evaluation claim. Raw state and source scores remain unchanged.
pub fn calibrate_training_artifact_facets(
    graph: &ArtifactFacetGraph,
    context: &FacetValidationContext<'_>,
    members: &BTreeMap<String, StateBytes>,
    outcome_id: &str,
    package_id: &str,
    request: FacetCalibrationRequest<'_>,
) -> FacetResult<ArtifactFacetExport> {
    let CalibrationPrefix { source, package } = calibration_prefix(
        graph,
        context,
        members,
        outcome_id,
        package_id,
        request.binding_id,
    )?;
    let mut calibrated = source.clone();
    crate::calibrate_attached_training_replay_with_derived_context(
        &mut calibrated,
        request.replay,
        request.binding_id,
        request.relations,
        request.truth,
        request.coverages,
        request.multi_target_policy,
        request.small_sample_policy,
    )?;
    let mut derived = calibrated.to_portable_predictor_package(
        &package.package_id,
        package.fitted_artifact_mode,
        if package
            .artifact_bindings
            .iter()
            .any(|binding| binding.load_mode == ArtifactLoadMode::HostSidecar)
        {
            ArtifactLoadMode::HostSidecar
        } else {
            ArtifactLoadMode::NativePortable
        },
    )?;
    // Preserve each actual owner binding's mode, including mixed host/native
    // sets. Calibration itself performs no hydration of any serializer family.
    for binding in &mut derived.artifact_bindings {
        let original = package
            .artifact_bindings
            .iter()
            .find(|candidate| candidate.artifact_id == binding.artifact_id)
            .ok_or_else(|| mismatch("calibration changed artifact binding closure"))?;
        binding.load_mode = original.load_mode;
    }
    derived.package_fingerprint = derived.compute_fingerprint()?;
    derived.validate()?;
    build_training_artifact_facets(&calibrated, &derived)
}

/// Trusted in-process owner adapter contract for a frozen concrete cohort.
/// Implementations retain an immutable snapshot and its exact owner-derived
/// envelopes. This trait is not authentication, a numeric hash verifier, or a
/// defense against malicious Rust code/interior mutability. Host JSON cannot
/// construct an admitted request. Platform executors accept only their concrete
/// frozen cohort type, not an arbitrary implementation or later provider.
pub trait FacetReplayCohort {
    fn envelopes(&self) -> &BTreeMap<String, crate::ExternalDataPlanEnvelope>;
}

/// Explicit owner requests; kinds and capability strings never infer an action.
#[derive(Debug)]
pub enum FacetPredictRequest {
    Replay(crate::TrainingReplayRequest),
    InitialRefit { output_ids: Vec<String> },
}

/// Invocation-local owner preconditions plus the moved concrete cohort.
/// No Deserialize, Clone, public fields, token constructor, or buffer setters.
///
/// ```compile_fail
/// # use dag_ml_core::*;
/// let forged: AdmittedFacetReplay<()> = serde_json::from_str("{}").unwrap();
/// ```
pub struct AdmittedFacetReplay<C> {
    root: ValidatedOwnerArtifact,
    request: FacetPredictRequest,
    cohort: C,
    envelopes: BTreeMap<String, crate::ExternalDataPlanEnvelope>,
}

impl<C> AdmittedFacetReplay<C> {
    /// Transfer the admitted proof, request, frozen inputs and envelope snapshot
    /// together to an owner executor. There is no inverse public constructor.
    pub fn into_parts(
        self,
    ) -> (
        ValidatedOwnerArtifact,
        FacetPredictRequest,
        C,
        BTreeMap<String, crate::ExternalDataPlanEnvelope>,
    ) {
        (self.root, self.request, self.cohort, self.envelopes)
    }

    pub fn root_identity(&self) -> &OwnerIdentity {
        self.root.identity()
    }
    pub fn request(&self) -> &FacetPredictRequest {
        &self.request
    }
    /// Borrow only. No replacement input can be passed to the native executor.
    pub fn cohort(&self) -> &C {
        &self.cohort
    }
    pub fn envelopes(&self) -> &BTreeMap<String, crate::ExternalDataPlanEnvelope> {
        &self.envelopes
    }
}

/// Validate all supplied proven physical members and live semantic links before
/// owner request preflight. No native library, controller, hydration or numerical
/// callbacks occur. Unknown opaque content remains unverified; it cannot be the
/// selected executable root. C's separate dataset/evaluates/residual status stays.
pub fn admit_facet_predict<C: FacetReplayCohort>(
    graph: &ArtifactFacetGraph,
    context: &FacetValidationContext<'_>,
    members: &BTreeMap<String, StateBytes>,
    root_id: &str,
    request: FacetPredictRequest,
    cohort: C,
) -> FacetResult<AdmittedFacetReplay<C>> {
    // Use the identical C exporter/reader closure, including all proven roots.
    validate_facet_export_members(graph, context, members)?;
    let artifact = graph
        .artifacts
        .iter()
        .find(|artifact| artifact.id == root_id)
        .ok_or_else(|| error("selected replay root is undeclared"))?;
    if !matches!(
        artifact.kind,
        ArtifactFacetKind::Model | ArtifactFacetKind::FullRefit
    ) {
        return Err(mismatch("replay root must be a model or full_refit facet"));
    }
    let root =
        context
            .owner_proofs
            .get(root_id)
            .ok_or_else(|| FacetRefusal::UnresolvedOwnerContent {
                artifact_id: root_id.into(),
            })?;
    matches_proof(artifact, root)?;
    // Operation roots require exact supplied physical closure, not a reference
    // declaration, so no external resolution or later raw-state substitution.
    validate_facet_members(artifact, root, members)?;
    let envelopes = cohort.envelopes().clone();
    if envelopes.is_empty() {
        return Err(error("replay requires a concrete owner cohort"));
    }
    for envelope in envelopes.values() {
        envelope.validate()?;
    }
    match (&root.payload, &request) {
        (OwnerPayload::Predictor(package), FacetPredictRequest::Replay(request)) => {
            if request.phase != crate::Phase::Predict {
                return Err(FacetRefusal::UnsupportedOperation {
                    operation: format!("facet {:?}", request.phase),
                });
            }
            check_replay_envelope_keys(request, &envelopes)?;
            check_replay_cohort_targets(
                &package.effective_plan,
                &package.output_bindings,
                request,
                &envelopes,
            )?;
            crate::preflight_loaded_predictor_replay(package, request, &envelopes)?;
        }
        (OwnerPayload::ChildRefit(package), FacetPredictRequest::Replay(request)) => {
            if request.phase != crate::Phase::Predict {
                return Err(FacetRefusal::UnsupportedOperation {
                    operation: format!("facet {:?}", request.phase),
                });
            }
            check_replay_envelope_keys(request, &envelopes)?;
            check_replay_cohort_targets(
                &package.outcome.effective_plan,
                &package.outcome.output_bindings,
                request,
                &envelopes,
            )?;
            crate::preflight_loaded_portable_refit_replay_v3(package, request, &envelopes)?;
        }
        (OwnerPayload::InitialRefit(package), FacetPredictRequest::InitialRefit { output_ids }) => {
            // Facet replay returns only the prediction outcome; a typed terminal
            // data output is a host handle it cannot carry, so refuse it here
            // instead of computing and silently dropping it.
            if let Some(binding) = package
                .data_outputs
                .iter()
                .find(|binding| output_ids.contains(&binding.output_id))
            {
                return Err(FacetRefusal::UnsupportedOperation {
                    operation: format!(
                        "typed terminal data output `{}` through facet replay; use the initial full refit replay call",
                        binding.output_id
                    ),
                });
            }
            // Terminal procedures are likewise served only by that call.
            if let Some(binding) = package
                .procedure_outputs
                .iter()
                .find(|binding| output_ids.contains(&binding.output_id))
            {
                return Err(FacetRefusal::UnsupportedOperation {
                    operation: format!(
                        "terminal procedure `{}` through facet replay; use the initial full refit replay call",
                        binding.output_id
                    ),
                });
            }
            let keys = package
                .effective_plan
                .node_plans
                .values()
                .flat_map(|node| &node.data_bindings)
                .map(|binding| {
                    crate::data_binding_requirement_key(&binding.node_id, &binding.input_name)
                })
                .collect::<BTreeSet<_>>();
            if keys.iter().collect::<BTreeSet<_>>() != envelopes.keys().collect() {
                return Err(mismatch(
                    "initial refit and frozen cohort binding keys differ",
                ));
            }
            let mut values = envelopes.values();
            let envelope = values.next().expect("nonempty checked");
            if values.any(|other| other != envelope) {
                return Err(mismatch(
                    "initial refit requires one actual shared cohort envelope",
                ));
            }
            crate::preflight_initial_full_refit_prediction(package, envelope, output_ids)?;
        }
        _ => return Err(unsupported_payload("owner root/request combination")),
    }
    Ok(AdmittedFacetReplay {
        root: root.clone(),
        request,
        cohort,
        envelopes,
    })
}

fn check_replay_envelope_keys(
    request: &crate::TrainingReplayRequest,
    envelopes: &BTreeMap<String, crate::ExternalDataPlanEnvelope>,
) -> FacetResult<()> {
    if request.data_envelope_keys.iter().collect::<BTreeSet<_>>() != envelopes.keys().collect() {
        return Err(mismatch(
            "replay request and frozen cohort binding keys differ",
        ));
    }
    Ok(())
}

fn check_replay_cohort_targets(
    plan: &ExecutionPlan,
    bindings: &[crate::OutputBinding],
    request: &crate::TrainingReplayRequest,
    envelopes: &BTreeMap<String, crate::ExternalDataPlanEnvelope>,
) -> FacetResult<()> {
    crate::replay::validate_replay_cohort_target_claims(
        plan,
        bindings.iter(),
        request,
        envelopes,
        true,
    )
    .map_err(crate::replay::ReplayCohortTargetError::into_facet_refusal)
}
