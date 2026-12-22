//! Pipeline DSL spec types: the root spec, data/prediction ports, the step
//! enum and its variants, param generators, branches, sequences, generators,
//! selection, concat/merge steps, the shape plan, and `CompiledPipelineDsl`.
//!
//! Every input type refuses unknown fields, so no part of a recipe is dropped silently. The
//! `metadata` maps carry free annotations.

use super::*;

pub const PIPELINE_DSL_SCHEMA_VERSION: u32 = 1;
pub const PIPELINE_DSL_SCHEMA_ID: &str =
    "https://github.com/GBeurier/dag-ml/schemas/pipeline_dsl.v1.schema.json";
/// Typed, externally bound model inputs preserved in compiled graph metadata.
pub const DSL_MODEL_INPUT_METADATA_KEY: &str = "dsl_model_input";
/// Detect opaque named inputs in validated compiled node metadata.
pub(crate) fn has_opaque_named_inputs(metadata: &BTreeMap<String, serde_json::Value>) -> bool {
    metadata
        .get(DSL_MODEL_INPUT_METADATA_KEY)
        .and_then(|declaration| declaration.pointer("/ports/0/metadata/opaque"))
        .is_some()
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslSpec {
    pub id: String,
    #[serde(default)]
    pub input: PipelineDslDataPort,
    #[serde(default)]
    pub output: PipelineDslPredictionPort,
    #[serde(default)]
    pub generation_strategy: Option<GenerationStrategy>,
    #[serde(default)]
    pub max_variants: Option<usize>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub generation_dimensions: Vec<PipelineDslGenerationDimension>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_constraints: Option<PipelineDslGenerationConstraints>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub campaign_id: Option<String>,
    #[serde(default)]
    pub root_seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leakage_policy: Option<LeakageUnitPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggregation_policy: Option<AggregationPolicy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_invocation: Option<SplitInvocation>,
    /// Campaign-wide default nested (inner) CV policy; a per-step `inner_cv`
    /// overrides it (compiled to `CampaignSpec.inner_cv`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inner_cv: Option<NestedCvSpec>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub campaign_metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data_bindings: Vec<DataBinding>,
    #[serde(default)]
    pub steps: Vec<PipelineDslStep>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslDataPort {
    #[serde(default = "default_input_name")]
    pub name: String,
    #[serde(default = "default_data_representation")]
    pub representation: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_level: Option<EntityUnitLevel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_level: Option<EntityUnitLevel>,
    #[serde(default)]
    pub description: String,
}
impl Default for PipelineDslDataPort {
    fn default() -> Self {
        Self {
            name: default_input_name(),
            representation: default_data_representation(),
            unit_level: None,
            alignment_key: None,
            target_level: None,
            description: String::new(),
        }
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslPredictionPort {
    #[serde(default = "default_output_name")]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub representation: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit_level: Option<EntityUnitLevel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alignment_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_level: Option<EntityUnitLevel>,
    #[serde(default)]
    pub description: String,
}
impl Default for PipelineDslPredictionPort {
    fn default() -> Self {
        Self {
            name: default_output_name(),
            representation: None,
            unit_level: None,
            alignment_key: None,
            target_level: None,
            description: String::new(),
        }
    }
}
/// Explicitly requested terminal Data observation of a fitted model node, such
/// as the output of its transformer chain. The controller emits an opaque,
/// controller-owned handle; the core records identity and row alignment only.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslDataOutputPort {
    pub name: String,
    pub representation: String,
}
/// Terminal generic procedure of a `model` step, run once on the rows of one
/// of its `data_output_ports` in REFIT and PREDICT. `operator` names a generic
/// procedure as `<namespace>:<procedure_id>`; the controller owning the input
/// buffer runs it and returns its typed outputs. It has no fitted state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslTerminalProcedure {
    pub name: String,
    pub operator: String,
    pub input_port: String,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    /// Chart only: native input role -> name of an extra raw Data input of
    /// the chart that holds it, bound by its own data binding (for example
    /// `{"target_domain": "x_reference"}`), or `input_port` itself for the
    /// target of the procedure rows (`{"y": "x"}`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub role_inputs: BTreeMap<String, String>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PipelineDslStep {
    Transform(PipelineDslOperatorStep),
    YTransform(PipelineDslOperatorStep),
    Tag(PipelineDslOperatorStep),
    Exclude(PipelineDslOperatorStep),
    Filter(PipelineDslOperatorStep),
    SampleFilter(PipelineDslOperatorStep),
    Augmentation(PipelineDslOperatorStep),
    FeatureAugmentation(PipelineDslOperatorStep),
    SampleAugmentation(PipelineDslOperatorStep),
    #[serde(alias = "generation")]
    DataGeneration(PipelineDslOperatorStep),
    ConcatTransform(PipelineDslConcatTransformStep),
    Model(PipelineDslOperatorStep),
    #[serde(alias = "finetune")]
    Tuner(PipelineDslOperatorStep),
    Branch(PipelineDslBranchStep),
    Generator(PipelineDslGeneratorStep),
    Sequential(PipelineDslSequenceStep),
    Merge(PipelineDslMergeStep),
    MergeModel(PipelineDslMergeModelStep),
    Chart(PipelineDslOperatorStep),
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslOperatorStep {
    pub id: NodeId,
    pub operator: serde_json::Value,
    /// Optional named-input contract. Absence preserves the single-X DSL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_input: Option<ModelInputSpec>,
    /// Additional prediction outputs of the same fitted operator. `oof` remains
    /// the primary scored output; these ports are available to downstream edges.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prediction_output_ports: Vec<String>,
    /// Terminal Data outputs of a `model` step, emitted in REFIT and PREDICT
    /// only. Refused on every other step kind.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub data_output_ports: Vec<PipelineDslDataOutputPort>,
    /// Terminal procedures of a `model` step, keyed by a name that becomes
    /// a `metric` output port. Refused on every other step kind.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub terminal_procedures: Vec<PipelineDslTerminalProcedure>,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub seed_label: Option<String>,
    #[serde(default)]
    pub representation: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub train_params: BTreeMap<String, serde_json::Value>,
    #[serde(
        default,
        alias = "finetune_params",
        skip_serializing_if = "Option::is_none"
    )]
    pub tuning: Option<PipelineDslTuningSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<PipelineDslVariantChoice>,
    #[serde(default, alias = "generators", skip_serializing_if = "Vec::is_empty")]
    pub param_generators: Vec<PipelineDslParamGenerator>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<PipelineDslShapePlan>,
    /// Node-local nested (inner) CV policy (e.g. for a finetune/tuner step);
    /// overrides the campaign-wide default. Compiled to `NodePlan.inner_cv` via
    /// the node's `dsl_inner_cv` metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inner_cv: Option<NestedCvSpec>,
}

/// Validate an opaque descriptor declaration or the established fixed dense
/// profile. The provider and controller own validation of the feature buffers.
pub(crate) fn validate_named_model_input_spec(spec: &ModelInputSpec) -> Result<()> {
    spec.validate()
        .map_err(|error| DagMlError::GraphValidation(error.to_string()))?;
    let opaque = spec
        .ports
        .iter()
        .any(|port| port.metadata.contains_key("opaque"));
    if spec.default_fusion.is_some() || spec.fit_influence_policy.is_some() {
        return Err(DagMlError::GraphValidation(
            "named model_input does not accept aggregate fusion or influence policy".to_string(),
        ));
    }
    if !opaque && !(2..=4).contains(&spec.ports.len()) {
        return Err(DagMlError::GraphValidation(
            "fixed dense named model_input requires 2–4 distinct ports".to_string(),
        ));
    }
    let mut sources = BTreeSet::new();
    for port in &spec.ports {
        let mut name = port.name.bytes();
        let identifier = name
            .next()
            .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
            && name.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
        let valid_source = port
            .metadata
            .get("source_id")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|source| {
                !source.is_empty() && source.trim() == source && sources.insert(source)
            });
        if port.name == "y" || !identifier || port.multi_source || port.optional || !valid_source {
            return Err(DagMlError::GraphValidation(format!(
                "named model_input port `{}` requires a valid name distinct from target y and a required, distinct source_id",
                port.name
            )));
        }
        if opaque {
            if port.accepted_representations.len() != 1
                || port.accepted_types.len() != 1
                || port.metadata.len() != 2
                || port
                    .metadata
                    .get("opaque")
                    .and_then(serde_json::Value::as_bool)
                    != Some(true)
            {
                return Err(DagMlError::GraphValidation(format!(
                    "opaque named model_input port `{}` requires one representation, one type, and exactly source_id and opaque=true",
                    port.name
                )));
            }
            continue;
        }
        let representation = (port.accepted_representations.len() == 1)
            .then(|| port.accepted_representations[0].as_str());
        let expected = match representation {
            Some("tabular_numeric") => Some(("table", 2)),
            Some("signal_1d") => Some(("dense_signal", 2)),
            Some("gray_image") => Some(("gray_image", 3)),
            Some("rgb_image") => Some(("image_rgb", 4)),
            Some("mc_image" | "multispectral_image") => Some(("multichannel_image", 4)),
            Some("series_mv") => Some(("time_series", 3)),
            _ => None,
        };
        let valid_port_type = expected.is_some_and(|(type_id, rank)| {
            port.accepted_types == [type_id] && port.rank == Some(rank)
        });
        if !valid_port_type {
            return Err(DagMlError::GraphValidation(format!(
                "fixed dense named model_input port `{}` requires a numeric table/signal/image/series representation with its matching type and rank",
                port.name
            )));
        }
        let dtype = port
            .metadata
            .get("dtype")
            .and_then(serde_json::Value::as_str);
        let shape = port
            .metadata
            .get("feature_shape")
            .and_then(serde_json::Value::as_array);
        let valid_shape = shape.is_some_and(|shape| {
            port.rank
                .is_some_and(|rank| shape.len() + 1 == rank as usize)
                && shape
                    .iter()
                    .try_fold(1_u64, |size, extent| {
                        let extent = extent.as_u64()?;
                        if extent == 0 {
                            return None;
                        }
                        size.checked_mul(extent).filter(|size| *size <= 16_777_216)
                    })
                    .is_some()
                && (representation != Some("rgb_image")
                    || shape.last().and_then(serde_json::Value::as_u64) == Some(3))
        });
        if port.metadata.len() != 3 || !matches!(dtype, Some("float32" | "float64")) || !valid_shape
        {
            return Err(DagMlError::GraphValidation(format!(
                "named model_input port `{}` requires exactly a distinct source_id, float32/float64 dtype and positive bounded fixed feature_shape matching its rank",
                port.name
            )));
        }
    }
    Ok(())
}
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslTuningSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_trials: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approach: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    /// Seed of the search. The controller reads it with the other options.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Progress output of the search. It does not change the result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verbose: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_params: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub train_params: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslVariantChoice {
    pub label: String,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub value: Option<serde_json::Value>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum PipelineDslParamGenerator {
    Or {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        param: String,
        values: Vec<PipelineDslGeneratorValue>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
    },
    Range {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        param: String,
        /// Integers and floats stay distinct, as in the ordered template: only a range whose
        /// three numbers are integers yields integers.
        start: serde_json::Number,
        stop: serde_json::Number,
        step: serde_json::Number,
        #[serde(default = "default_true")]
        inclusive: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
    },
    LogRange {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        param: String,
        start: f64,
        stop: f64,
        count: usize,
        #[serde(default = "default_log_base")]
        base: f64,
    },
    Grid {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        params: BTreeMap<String, Vec<PipelineDslGeneratorValue>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
    },
    Pick {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        param: String,
        values: Vec<PipelineDslGeneratorValue>,
        sizes: Vec<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
    },
    Arrange {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        param: String,
        values: Vec<PipelineDslGeneratorValue>,
        sizes: Vec<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        count: Option<usize>,
    },
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum PipelineDslGeneratorValue {
    Labeled {
        label: String,
        value: serde_json::Value,
    },
    Value(serde_json::Value),
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslGenerationDimension {
    pub name: String,
    #[serde(default)]
    pub choices: Vec<PipelineDslGenerationChoice>,
}
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslGenerationConstraints {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mutex: Vec<Vec<PipelineDslChoiceRef>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<[PipelineDslChoiceRef; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclude: Vec<[PipelineDslChoiceRef; 2]>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslChoiceRef {
    pub dimension: String,
    pub label: String,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslGenerationChoice {
    pub label: String,
    #[serde(default)]
    pub value: Option<serde_json::Value>,
    #[serde(default)]
    pub param_overrides: Vec<PipelineDslGenerationParamOverride>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_subsequence: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslGenerationParamOverride {
    pub node_id: NodeId,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslBranchStep {
    #[serde(default)]
    pub mode: PipelineDslBranchMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
    pub branches: Vec<PipelineDslBranch>,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineDslBranchMode {
    #[default]
    Duplication,
    Separation,
    BySource,
    ByMetadata,
    ByTag,
    ByFilter,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslBranch {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub steps: Vec<PipelineDslStep>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslSequenceStep {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<NodeId>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub steps: Vec<PipelineDslStep>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslGeneratorStep {
    pub id: NodeId,
    #[serde(default)]
    pub mode: PipelineDslGeneratorMode,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branches: Vec<PipelineDslBranch>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<PipelineDslGeneratorStage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pick: Option<PipelineDslSelectionSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arrange: Option<PipelineDslSelectionSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub then_pick: Option<PipelineDslSelectionSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub then_arrange: Option<PipelineDslSelectionSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub count: Option<usize>,
    /// CONSTRAINED operator generators (ADR-17 1a + 1b): `_mutex_`/`_requires_`/`_exclude_` over the
    /// generator's OPERATOR-CONTENT (its branch/option ids, the operator classes nirs4all references).
    /// Applied during sequence-build so the operator dimension carries only the pruned survivor set
    /// (see `expand_or_generator_sequences`). ADDITIVE:
    /// skipped when `None`, so a constraint-free generator serializes byte-identically.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub constraints: Option<PipelineDslGeneratorConstraints>,
    /// A FIXED tail sub-sequence appended to EVERY expanded survivor (after pick/arrange + the
    /// `_mutex_`/`_requires_`/`_exclude_` prune + the `count` truncate). The CATCH-22 fix for a
    /// MODEL-TERMINATED constrained/pick operator generator (ADR-17 item 5 slice B): a constrained
    /// `_or_`-pick / `_cartesian_` survivor is a multi-operator SEQUENCE, and the downstream model must
    /// terminate it EXACTLY ONCE (not once per picked branch). The host carries that downstream model
    /// (+ any `y_processing`) here, so `expand_*_generator_sequences` appends it to each pruned survivor
    /// — making `compile_operator_variant_models` (and the graph compile, which shares
    /// `expand_generator_sequences`) see model-terminated survivors that reuse the already-correct
    /// constraint prune. The tail is NOT part of the operator-content member set (it is appended AFTER
    /// the prune), so constraints + `variant_label` stay operator-only. ADDITIVE: empty by default, so a
    /// tail-free generator (every pre-existing generator, including the constraint-free fusion path)
    /// serializes + expands byte-identically.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tail: Vec<PipelineDslStep>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineDslGeneratorMode {
    #[default]
    Or,
    Cartesian,
}
/// Operator-content pruning constraints on a [`PipelineDslGeneratorStep`] (ADR-17 1a/1b). Each ref is
/// an operator-content label — a generator branch/option id (`_or_`) or branch id (`_cartesian_`),
/// the operator class nirs4all carries in its `_mutex_`/`_requires_`/`_exclude_`. The keywords mirror
/// the ordered template: the options of a `mutex` group may not all be selected together, the first
/// option of a `requires` group needs all the others, and an `exclude` group removes the selection
/// made of exactly these options. Constraints apply to the selections of pick, arrange and cartesian
/// generators during sequence-build, NOT carried onto `OperatorVariantModel.generation_spec`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslGeneratorConstraints {
    #[serde(default, alias = "_mutex_", skip_serializing_if = "Vec::is_empty")]
    pub mutex: Vec<Vec<String>>,
    #[serde(default, alias = "_requires_", skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<Vec<String>>,
    #[serde(default, alias = "_exclude_", skip_serializing_if = "Vec::is_empty")]
    pub exclude: Vec<Vec<String>>,
}
impl PipelineDslGeneratorConstraints {
    pub fn is_empty(&self) -> bool {
        self.mutex.is_empty() && self.requires.is_empty() && self.exclude.is_empty()
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslGeneratorStage {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub branches: Vec<PipelineDslBranch>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PipelineDslSelectionSpec {
    Single(usize),
    Range([usize; 2]),
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslConcatTransformStep {
    pub id: NodeId,
    #[serde(default)]
    pub branches: Vec<PipelineDslConcatBranch>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub seed_label: Option<String>,
    #[serde(default)]
    pub representation: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<PipelineDslVariantChoice>,
    #[serde(default, alias = "generators", skip_serializing_if = "Vec::is_empty")]
    pub param_generators: Vec<PipelineDslParamGenerator>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<PipelineDslShapePlan>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslConcatBranch {
    pub id: String,
    #[serde(default, deserialize_with = "concat_branch_steps")]
    pub steps: Vec<PipelineDslOperatorStep>,
}
/// The steps of a concat branch are transforms. They may say so with `"kind": "transform"`.
fn concat_branch_steps<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<PipelineDslOperatorStep>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let mut steps = Vec::<serde_json::Value>::deserialize(deserializer)?;
    for step in &mut steps {
        let kind = step.as_object_mut().and_then(|step| step.remove("kind"));
        if let Some(kind) = kind.filter(|kind| kind != "transform") {
            return Err(serde::de::Error::custom(format!(
                "a concat branch contains transforms only, not {kind}"
            )));
        }
    }
    steps
        .into_iter()
        .map(|step| serde_json::from_value(step).map_err(serde::de::Error::custom))
        .collect()
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslMergeStep {
    pub id: NodeId,
    #[serde(default = "default_merge_mode")]
    pub merge_mode: String,
    #[serde(default)]
    pub output_as: PipelineDslMergeOutput,
    #[serde(default = "default_true")]
    pub include_original_data: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_missing: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selectors: Vec<PipelineDslMergeSelector>,
    /// Optional prediction-port override per pending prediction source, as for
    /// `merge_model`. Missing entries keep each source's primary `oof` output.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub source_ports: BTreeMap<NodeId, String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub seed_label: Option<String>,
    #[serde(default)]
    pub representation: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<PipelineDslVariantChoice>,
    #[serde(default, alias = "generators", skip_serializing_if = "Vec::is_empty")]
    pub param_generators: Vec<PipelineDslParamGenerator>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<PipelineDslShapePlan>,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PipelineDslMergeOutput {
    #[default]
    Features,
    Predictions,
    Sources,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslMergeSelector {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<NodeId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub select: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metric: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggregate: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslMergeModelStep {
    pub id: NodeId,
    pub operator: serde_json::Value,
    /// Explicit ordered prediction producers. Empty uses the pending predictions.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<NodeId>,
    /// Optional port override for an explicit source. Missing entries use its
    /// primary prediction output, preserving legacy `sources` semantics.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub source_ports: BTreeMap<NodeId, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub prediction_output_ports: Vec<String>,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selectors: Vec<PipelineDslMergeSelector>,
    #[serde(default)]
    pub seed_label: Option<String>,
    #[serde(default = "default_true")]
    pub include_original_data: bool,
    #[serde(default = "default_merge_mode")]
    pub merge_mode: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub train_params: BTreeMap<String, serde_json::Value>,
    #[serde(
        default,
        alias = "finetune_params",
        skip_serializing_if = "Option::is_none"
    )]
    pub tuning: Option<PipelineDslTuningSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub variants: Vec<PipelineDslVariantChoice>,
    #[serde(default, alias = "generators", skip_serializing_if = "Vec::is_empty")]
    pub param_generators: Vec<PipelineDslParamGenerator>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shape: Option<PipelineDslShapePlan>,
    /// Node-local nested (inner) CV policy for this meta-model (the meta-stacker's
    /// inner CV is nested inside the outer CV); overrides the campaign default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inner_cv: Option<NestedCvSpec>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineDslShapePlan {
    #[serde(default)]
    pub input_granularity: Option<Granularity>,
    #[serde(default)]
    pub target_granularity: Option<Granularity>,
    #[serde(default)]
    pub fit_rows: Option<FitBoundary>,
    #[serde(default)]
    pub predict_rows: Option<FitBoundary>,
    #[serde(default)]
    pub feature_namespace: Option<String>,
    #[serde(default)]
    pub feature_schema_fingerprint: Option<String>,
    #[serde(default)]
    pub target_space: Option<String>,
    #[serde(default)]
    pub aggregation_policy: Option<AggregationPolicy>,
    #[serde(default)]
    pub augmentation_policy: Option<AugmentationPolicy>,
    #[serde(default)]
    pub selection_policy: Option<FeatureSelectionPolicy>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompiledPipelineDsl {
    pub graph: GraphSpec,
    pub generation: GenerationSpec,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shape_plans: BTreeMap<NodeId, DataModelShapePlan>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub data_bindings: BTreeMap<NodeId, Vec<DataBinding>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub branch_view_plans: Vec<BranchViewPlan>,
    pub campaign_template: CampaignSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_fingerprint: Option<String>,
}
pub(crate) fn default_input_name() -> String {
    "x".to_string()
}
pub(crate) fn default_output_name() -> String {
    "prediction".to_string()
}
pub(crate) fn default_data_representation() -> String {
    "tabular_numeric".to_string()
}
pub(crate) fn default_true() -> bool {
    true
}
pub(crate) fn default_log_base() -> f64 {
    10.0
}
pub(crate) fn default_merge_mode() -> String {
    "predictions_plus_original".to_string()
}
