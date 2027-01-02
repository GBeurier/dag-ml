//! One route from a DSL recipe to a signed [`TrainingRequest`].
//!
//! [`compile_training_request`] expands the recipe with the ordered template,
//! lowers every survivor with the DSL parser, binds the graph inputs to
//! the attested data, applies the default policies of the task and signs the
//! request. A construct that the route cannot carry into the request is refused.

use super::declared_validation::folds_under_a_splitter;
use super::finetune::{admit_searches, attach, refuse_unsearchable_folds, search_of};
use super::group_choices::{groups_that_choose, many_variants, GeneratedBranches, GroupNames};
use super::host_changes::HostSteps;
use super::shared_steps::SHARED_STEP;
use super::source_chains::{own_source, SourceChains};
use super::source_presence::{mark_models_of_sources, sign_presence};
use super::split_groups::{
    GroupValues, GROUP_KEYS, GROUP_VALUES_PARAM, GROUP_VALUE_KEYS, IGNORE_REPETITION,
};
use super::split_steps::{steps_before, write_split_steps};
use super::training_finals::split_finals;
use super::training_params::{apply_train_params, take_verbose, VERBOSE};
use super::training_stack::{StackLowering, SAMPLE_CLASSES};
use super::tuning::MODEL_PATH_PREFIX;
use super::tuning_names::with_score_rows;
use super::written_steps::{mark_pipeline, remove_marks, text_without_names};
use super::*;
use crate::cv_refit::RefitCriterion;
use crate::fold_rules::{bind_fold_rule, seed_fold_rule, FOLD_RULES};

use crate::campaign::stable_json_fingerprint;
use crate::controller::{ControllerCapability, ControllerManifest};
use crate::data::ExternalDataPlanEnvelope;
use crate::error::TrainingRecipeRefusal;
use crate::estimator_role::ESTIMATOR_METHOD_PARAM;
use crate::fold::{FoldAssignment, FoldPartitionMode, FoldSet};
use crate::generation::template::{
    unmatched_constraint_members, OrderedTemplate, TemplatePage, TemplateSpec, TemplateValue,
    ORDERED_PYTHON_V1,
};
use crate::ids::{FoldId, GroupId, SampleId};
use crate::metrics::RegressionMetricKind;
use crate::observability::collect_compat_dsl_warnings;
use crate::phase::Phase;
use crate::plan::RefitScope;
use crate::policy::{AugmentationPolicy, SplitUnit};
use crate::relation::{Relations, SampleRelationSet};
use crate::runtime::IntervalMetric;
use crate::selection::{
    MetricObjective, SelectionMetric, TRAINING_TIE_BREAK_KEY, TRAINING_TIE_BREAK_ORDINAL,
};
use crate::split::{alternating_folds, SplitFoldIndices, ALTERNATING_SPLIT_ID};
use crate::training::{
    TrainingDataIdentity, TrainingRequest, GROUP_MODELS_METADATA_KEY,
    TRAINING_REQUEST_SCHEMA_VERSION,
};

/// Schema tag of a [`DslTrainingRecipe`].
pub const DSL_TRAINING_RECIPE_SCHEMA: &str = "dag-ml.pipeline-dsl.v1";
/// Campaign metadata key holding the expansion record and the choices of every
/// survivor. Survivor `i` is variant `i` of the training plan.
pub const DSL_SURVIVORS_METADATA_KEY: &str = "dsl_survivors";
/// In this record, the names of the groups whose choices are combined: the recipe gives the same
/// pipelines with them alone.
pub(super) const GROUP_NAMES: &str = "groups";
/// In this record, the [`HostSteps`] of the recipe.
pub(super) const HOST_STEPS: &str = "host_steps";
/// Campaign metadata key holding the recipe itself, as
/// [`DslTrainingRecipe::signed_value`] writes it.
pub const DSL_TRAINING_RECIPE_METADATA_KEY: &str = "dsl_training_recipe";

/// Seed of a recipe whose DSL declares no `root_seed`.
pub const DEFAULT_ROOT_SEED: u64 = 91;
/// The variant enumeration refuses larger search spaces.
const MAX_SURVIVORS: usize = 10_000;
/// Short: controllers build other identifiers from the generated node ids.
pub(super) const SURVIVOR_GENERATOR_ID: &str = "sweep";
const CONTROLLER_SPLIT_ID: &str = "split:campaign";
/// Choice metadata with the index of the pipeline in the expansion of the recipe.
const PIPELINE_MARK: &str = "survivor";
/// The metadata key of a final model with its place among the final models that the recipe
/// writes: one after the other, in the branches of a branch without a merge, or in each source.
/// Every variant has the same places. A recipe with one final model does not have the key.
pub(crate) const WRITTEN_MODEL_METADATA_KEY: &str = "written_model";

/// A pipeline DSL with the choices that turn it into a training request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DslTrainingRecipe {
    pub schema: String,
    /// Canonical or nirs4all-compatible DSL, with ordered generator keywords.
    #[serde(deserialize_with = "listed_folds::read_steps")]
    pub dsl: TemplateValue,
    #[serde(default)]
    pub generation: DslGenerationOptions,
    /// Absent: the default metric of the task.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<DslSelectionOptions>,
    /// Absent: every generated pipeline is one variant with fixed parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tuning: Option<DslTuningOptions>,
    #[serde(default)]
    pub refit: DslRefit,
    /// The charts of [`Self::charts`] that the host draws. The changes that a host makes to the
    /// steps keep their places. They are no part of the recipe, and change no request.
    #[serde(skip)]
    pub charts: Vec<DslChartStep>,
    /// What [`Self::with_transfer_steps`] replaced. The request records it.
    #[serde(skip)]
    pub(super) transfer: Option<HostSteps>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DslGenerationOptions {
    pub profile: String,
    #[serde(default)]
    pub seed: Option<u64>,
    /// Required exactly when a random generator has no seed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entropy: Option<u64>,
}

impl Default for DslGenerationOptions {
    fn default() -> Self {
        Self {
            profile: ORDERED_PYTHON_V1.to_string(),
            seed: None,
            entropy: None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DslSelectionOptions {
    /// A metric of this crate, or one that the host gives.
    pub metric: DslMetric,
    /// Which values are the best, also written `direction`. A metric of the host needs it.
    #[serde(default, alias = "direction", skip_serializing_if = "Option::is_none")]
    pub objective: Option<MetricObjective>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainingTask {
    Regression,
    Classification,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingTargetFacts {
    pub name: String,
    #[serde(default)]
    pub unit: Option<String>,
    #[serde(default)]
    pub class_labels: Vec<String>,
}

/// Attested facts of one feature set and the targets the model predicts. It
/// carries identities and declared folds, never feature or target values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingDataFacts {
    pub envelope: ExternalDataPlanEnvelope,
    /// One train-partition relation per sample. Default folds and split
    /// controllers deal the samples in this order.
    pub relations: Relations,
    pub feature_set_id: String,
    pub source_ids: Vec<String>,
    /// The sources whose columns stand side by side in the feature set, in their order.
    /// Empty when the feature set is one source.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub joined_sources: Vec<String>,
    /// Each joined source ends with one column, which is 1 for the samples that it has and 0
    /// for the others, whose cells are 0. See [`DslHostNeeds::fills_missing_sources`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub presence_columns: bool,
    /// With `presence_columns`, the training samples that each joined source lacks. A source
    /// that has them all can be left out.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub absent_samples: BTreeMap<String, BTreeSet<SampleId>>,
    /// The dataset has copies of some training rows. They are not in `relations`: the data
    /// provider adds them to a fit with the row that they copy, and to nothing else.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub copied_rows: bool,
    /// The step of the recipe that the host applied to the repetitions, as `{keyword: options}`.
    /// Every row is then one sample. See [`crate::repetition_step`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_step: Option<serde_json::Value>,
    /// The other steps that the host applied, as the recipe writes them: the file of
    /// `declared_folds`, or a change of the target. They have no node. See
    /// [`DslTrainingRecipe::host_needs`].
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub applied_steps: Vec<serde_json::Value>,
    /// Predicted targets, in output order.
    pub targets: Vec<TrainingTargetFacts>,
    pub task: TrainingTask,
    /// Every row of the caller's dataset, in its order. It numbers the result
    /// rows and may include rows held out of training. `declared_folds` index
    /// its training rows; no other fold depends on it. Absent: relation order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_sample_ids: Option<Vec<SampleId>>,
    /// The folds of a recipe without a splitter. A splitter wins over them, with a warning.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declared_folds: Vec<SplitFoldIndices>,
    /// The name of each declared fold. Absent: `fold:declared:<index>`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub declared_fold_ids: Vec<FoldId>,
    /// What the final model learns from, beside `declared_folds`. `holdout_train`: not from
    /// the rows that the only fold validates.
    #[serde(default, skip_serializing_if = "is_full_train")]
    pub refit_scope: RefitScope,
    /// The class of each training sample. A stack of classifiers needs it: each inner
    /// fold has training rows of every class.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sample_classes: BTreeMap<SampleId, String>,
}

impl TrainingDataFacts {
    /// The relations, which the envelope repeats, are named by their fingerprint.
    fn fingerprint(&self) -> Result<String> {
        let relations = [
            Some(&self.relations),
            self.envelope.coordinator_relations.as_ref(),
        ];
        let relations = relations.map(|set| set.map(Relations::fingerprint).transpose());
        let [own, of_envelope] = relations;
        let mut rest = self.clone();
        rest.relations = Relations::default();
        rest.envelope.coordinator_relations = None;
        stable_json_fingerprint(&(own?, of_envelope?, rest))
    }
}

fn is_full_train(scope: &RefitScope) -> bool {
    *scope == RefitScope::FullTrain
}

/// One operator of an expanded pipeline, with its reference and kind resolved.
/// The owner of the operator may type, complete or refuse its parameters; the
/// request is assembled and signed from what it leaves.
pub struct DslOperatorBinding<'a> {
    pub path: &'a str,
    pub kind: NodeKind,
    pub operator: &'a serde_json::Value,
    pub params: &'a mut BTreeMap<String, serde_json::Value>,
    pub augmentation_policy: Option<&'a AugmentationPolicy>,
    /// The parameters that a search or `refit_params` changes, by their names in this
    /// operator. The owner of the operator writes each value in the type of its
    /// parameter: some hosts write `8` for `8.0`, and the two are signed apart.
    pub searched: Vec<(&'a str, DslSearchedParameter<'a>)>,
    /// The steps before this split are no single chain, so [`SPLIT_STEPS_PARAM`] does not hold
    /// them. The owner refuses an operator that reads the features.
    pub split_after_steps: bool,
    /// The final model starts from the weights of a fold (`warm_start` in `refit_params`):
    /// refuse an operator that cannot.
    pub warm_start: bool,
    /// The source that the step reads alone, with the number of sources, for a parameter that
    /// has one value for each source. None: the step reads all the sources joined.
    pub source: Option<(usize, usize)>,
}

/// What a search gives to one parameter.
pub enum DslSearchedParameter<'a> {
    /// The trials and the winner take one of these values.
    Values(&'a mut DslTuningValues),
    /// Some of the models take this value: those of the trials, or the final one. The
    /// others keep the value of their step.
    Value(&'a mut serde_json::Value),
}

pub(super) type AdmitOperator<'a> = dyn FnMut(DslOperatorBinding<'_>) -> Result<()> + 'a;

impl DslTrainingRecipe {
    /// Strict JSON, decoded directly into ordered maps: the key order of a
    /// generator is part of its meaning.
    pub fn from_json(json: &str) -> Result<Self> {
        crate::canonical::parse_typed_json(json)
            .map_err(|error| DagMlError::GraphValidation(error.to_string()))?;
        Ok(serde_json::from_str(json)?)
    }

    /// Whether a random generator of the recipe has no seed. The request then needs
    /// `generation.entropy`; a host sets it, or a seed, and tells the user.
    pub fn draws_unseeded(&self) -> Result<bool> {
        Ok(self.template()?.1)
    }

    /// The recipe of pipeline `index` of the expansion alone. Its search of parameters
    /// stays: a caller that knows the chosen ones writes them.
    pub fn pipeline(&self, index: usize) -> Result<Self> {
        let recipe = self.clone().with_searched_steps()?;
        let (template, _) = recipe.template()?;
        let page = template.page(index, Some(index.saturating_add(1)));
        let page = page.map_err(|error| refuse("dsl", "generation", error))?;
        let variant =
            page.variants.into_iter().next().ok_or_else(|| {
                refuse("dsl", "generation", format!("there is no pipeline {index}"))
            })?;
        Ok(Self {
            dsl: variant.value,
            ..recipe
        })
    }

    /// The index of the trained pipeline in the expansion of its recipe, as
    /// [`Self::pipeline`] takes it. `graph` is the one of the effective plan.
    pub fn trained_pipeline(graph: &GraphSpec) -> Result<usize> {
        // A recipe with one pipeline has no mark.
        let marks = graph.nodes.iter().filter_map(|node| {
            let choice = node.metadata.get("dsl_generator_choice_metadata")?;
            choice.get(PIPELINE_MARK)?.as_u64()
        });
        let marks = marks.collect::<BTreeSet<_>>();
        if marks.len() > 1 {
            return Err(invalid("the graph holds several pipelines of its recipe"));
        }
        Ok(marks.first().map_or(0, |index| *index as usize))
    }

    /// The pipelines of the recipe, and whether one of its generators draws without a seed.
    pub(super) fn template(&self) -> Result<(OrderedTemplate, bool)> {
        let mut template = self.dsl.clone();
        let mut branches = GeneratedBranches::new(&self.generation);
        branches.write(&mut template)?;
        let template = self.generation.expand(template, 0)?;
        let unseeded = branches.draws_unseeded || template.draws_unseeded();
        Ok((template, unseeded))
    }

    /// The recipe as the request signs it: a stored recipe belongs to a request
    /// when both values are equal.
    pub fn signed_value(&self) -> Result<serde_json::Value> {
        Ok(whole_numbers(serde_json::to_value(self)?))
    }
}

impl DslGenerationOptions {
    /// The values of the generators in `template`. `draw` keeps the draws of two templates of
    /// one recipe apart.
    pub(super) fn expand(&self, template: TemplateValue, draw: u64) -> Result<OrderedTemplate> {
        OrderedTemplate::compile_recipe(TemplateSpec {
            profile: self.profile.clone(),
            template,
            constraint_key: None,
            seed: self.seed,
            entropy: self.entropy.unwrap_or(1).wrapping_add(draw),
        })
        .map_err(|error| refuse("dsl", "generation", error))
    }
}

impl TrainingDataFacts {
    pub fn from_json(json: &str) -> Result<Self> {
        crate::canonical::parse_typed_json(json)
            .map_err(|error| DagMlError::CampaignValidation(error.to_string()))?;
        Ok(serde_json::from_str(json)?)
    }

    /// The facts of these sources without a dataset.
    pub(super) fn without_rows(sources: &[String], task: TrainingTask) -> Self {
        let joined_sources = if sources.len() > 1 { sources } else { &[] };
        Self {
            envelope: ExternalDataPlanEnvelope {
                schema_version: 1,
                schema_fingerprint: String::new(),
                plan_fingerprint: String::new(),
                relation_fingerprint: None,
                data_content_fingerprint: None,
                target_content_fingerprint: None,
                coordinator_relations: Some(Relations::default()),
                predict_cohort: None,
            },
            relations: SampleRelationSet::default().into(),
            feature_set_id: "columns".into(),
            source_ids: sources.to_vec(),
            joined_sources: joined_sources.to_vec(),
            presence_columns: false,
            absent_samples: BTreeMap::new(),
            copied_rows: false,
            repetition_step: None,
            applied_steps: Vec::new(),
            targets: Vec::new(),
            task,
            input_sample_ids: None,
            declared_folds: Vec::new(),
            declared_fold_ids: Vec::new(),
            refit_scope: RefitScope::FullTrain,
            sample_classes: BTreeMap::new(),
        }
    }
}

pub(crate) fn refuse(path: &str, key: &str, detail: impl Into<String>) -> DagMlError {
    DagMlError::TrainingRecipeRefused(Box::new(TrainingRecipeRefusal {
        path: path.to_string(),
        key: key.to_string(),
        detail: detail.into(),
        unsupported: false,
    }))
}

/// Refuse a well formed recipe that this version does not run yet.
pub(super) fn unsupported(path: &str, key: &str, detail: impl Into<String>) -> DagMlError {
    let mut error = refuse(path, key, detail);
    if let DagMlError::TrainingRecipeRefused(refusal) = &mut error {
        refusal.unsupported = true;
    }
    error
}

/// Fields of an object with an operator that the canonical types do not write when
/// they hold their default.
const UNWRITTEN_OPERATOR_FIELDS: [&str; 16] = [
    "data_output_ports",
    "finetune_params",
    "generators",
    "inner_cv",
    "model_input",
    "param_generators",
    "prediction_output_ports",
    "role_inputs",
    "selectors",
    "shape",
    "source_ports",
    "sources",
    "terminal_procedures",
    "train_params",
    "tuning",
    "variants",
];

/// The other `skip_serializing_if` fields of the canonical types.
#[rustfmt::skip]
const UNWRITTEN_FIELDS: &[&str] = &[
    "_exclude_", "_mutex_", "_requires_", "active_subsequence", "aggregate",
    "aggregation_policy", "alignment_key", "approach", "arrange",
    "augmented_cv_train_prediction_ids_by_fold", "branch", "branches", "budget", "campaign_id",
    "campaign_metadata", "cap", "component_source_ids", "component_unit_ids", "constraints",
    "count", "custom_controller", "data_bindings", "eval_mode", "exclude",
    "fit_influence_policy", "generation_constraints", "generation_dimensions", "grouping_key",
    "id", "include_augmented_cv_train_predictions", "include_augmented_refit_predictions",
    "include_refit_test_view", "input_name", "leakage_policy", "match_key", "metadata",
    "method", "method_id", "metric", "missing_source_policy", "model", "model_params", "mutex",
    "n_trials", "name", "on_missing", "params", "pick", "reducer_id", "reference_source_id",
    "representation", "representation_plan", "requires", "sampler", "seed", "select",
    "selector", "split_invocation", "split_record", "stages", "tail", "target_level",
    "target_missing_sample_ids", "then_arrange", "then_pick", "unit_level", "unsafe_flags",
];

/// Keys that the canonical types read in one object only, and do not write there
/// when they hold their default: the key, that object and the default.
const UNWRITTEN_SPLIT_DEFAULTS: [(&str, &str, &str); 3] = [
    ("refit_scope", "split_invocation", "full_train"),
    ("partition_mode", "fold_set", "partition"),
    ("train_exclusion", "fold_set", "relations"),
];

/// The canonical types ignore an unknown field without a warning. `read` is
/// `raw` parsed and written again: a field that it lacks was not read.
fn refuse_unread_fields(
    raw: &serde_json::Value,
    read: &serde_json::Value,
    path: &str,
) -> Result<()> {
    use serde_json::Value;
    match (raw, read) {
        (Value::Object(raw), Value::Object(read)) => {
            for (key, value) in raw {
                let name = match key.as_str() {
                    "generators" => "param_generators",
                    "_mutex_" => "mutex",
                    "_requires_" => "requires",
                    "_exclude_" => "exclude",
                    key => key,
                };
                if let Some(read) = read.get(key).or_else(|| read.get(name)) {
                    refuse_unread_fields(value, read, &format!("{path}.{key}"))?;
                } else if !matches!(key.as_str(), "_comment" | "comment" | "description")
                    && !is_unwritten_default(path, raw, key, value)
                {
                    return Err(refuse_unread_field(path, key, value));
                }
            }
        }
        (Value::Array(raw), Value::Array(read)) => {
            for (index, (raw, read)) in raw.iter().zip(read).enumerate() {
                refuse_unread_fields(raw, read, &format!("{path}[{index}]"))?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn refuse_unread_field(path: &str, key: &str, value: &serde_json::Value) -> DagMlError {
    let detail = match UNWRITTEN_SPLIT_DEFAULTS
        .iter()
        .find(|(name, _, _)| *name == key)
    {
        Some((_, object, _)) => {
            format!("nothing reads the value {value} here; the key belongs in `{object}`")
        }
        None => "unknown field".to_string(),
    };
    refuse(path, key, detail)
}

/// A default value that the canonical types do not write in the `object` at `path`.
/// An operator parameter such as `fit_intercept: false` belongs in `params`.
fn is_unwritten_default(
    path: &str,
    object: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    value: &serde_json::Value,
) -> bool {
    use serde_json::Value;
    let known = UNWRITTEN_OPERATOR_FIELDS.contains(&key)
        || !object.contains_key("operator") && UNWRITTEN_FIELDS.contains(&key);
    match value {
        Value::Null | Value::Bool(false) => known,
        Value::Array(items) => known && items.is_empty(),
        Value::Object(fields) => known && fields.is_empty(),
        // A step of a concat branch is a transform.
        Value::String(kind) if key == "kind" => kind == "transform",
        Value::String(value) => UNWRITTEN_SPLIT_DEFAULTS
            .iter()
            .any(|(name, object, default)| {
                *name == key && path.rsplit('.').next() == Some(*object) && value == default
            }),
        _ => false,
    }
}

/// Refuse the split settings at any depth of parameters that no split controller
/// reads. Both splits of a chain are such parameters: the `fold_set` of an entry was
/// compared at its place in the recipe, and metadata is free text.
fn refuse_split_settings(params: &serde_json::Value, path: &str) -> Result<()> {
    match params {
        serde_json::Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                refuse_split_settings(item, &format!("{path}[{index}]"))?;
            }
        }
        serde_json::Value::Object(fields) => {
            for (key, value) in fields {
                let setting = UNWRITTEN_SPLIT_DEFAULTS
                    .iter()
                    .any(|(name, _, _)| *name == key);
                if setting && !is_unwritten_default(path, fields, key, value) {
                    return Err(refuse_unread_field(path, key, value));
                }
                if !matches!(key.as_str(), "fold_set" | "metadata") {
                    refuse_split_settings(value, &format!("{path}.{key}"))?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// [`refuse_unread_fields`] for the canonical steps, the split invocation, the fold
/// sets, the leakage policies and the inner folds inside a compatible recipe.
fn refuse_unread_step_fields(raw: &serde_json::Value, path: &str) -> Result<()> {
    match raw {
        serde_json::Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                refuse_unread_step_fields(item, &format!("{path}[{index}]"))?;
            }
        }
        serde_json::Value::Object(fields) => {
            if fields.contains_key("kind") {
                if let Ok(step) = serde_json::from_value::<PipelineDslStep>(raw.clone()) {
                    return refuse_unread_fields(raw, &serde_json::to_value(step)?, path);
                }
            }
            for (key, value) in fields {
                let path = format!("{path}.{key}");
                let read = match key.as_str() {
                    // The owners of the operators read `params`. The others are free text. A
                    // list is the steps of a branch with this name.
                    "params" | "metadata" | "campaign_metadata" | "_comment" | "comment"
                    | "description"
                        if !value.is_array() =>
                    {
                        continue
                    }
                    "split_invocation" => serde_json::from_value::<SplitInvocation>(value.clone())
                        .ok()
                        .map(serde_json::to_value),
                    "fold_set" => serde_json::from_value::<FoldSet>(value.clone())
                        .ok()
                        .map(serde_json::to_value),
                    "leakage_policy" => serde_json::from_value::<LeakageUnitPolicy>(value.clone())
                        .ok()
                        .map(serde_json::to_value),
                    "inner_cv" => serde_json::from_value::<NestedCvSpec>(value.clone())
                        .ok()
                        .map(serde_json::to_value),
                    _ => None,
                };
                match read.transpose()? {
                    Some(read) => refuse_unread_fields(value, &read, &path)?,
                    None => refuse_unread_step_fields(value, &path)?,
                }
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn invalid(detail: impl Into<String>) -> DagMlError {
    DagMlError::CampaignValidation(detail.into())
}

/// Compile a DSL recipe into a signed training request.
///
/// One survivor gives its plain graph. Several survivors give one operator
/// branch each: variant `i` is survivor `i`, equal survivors stay separate and
/// a tied score goes to the lowest ordinal. The request asks for portable
/// fitted artifacts; a host that keeps sidecars changes `options.artifacts` and
/// signs the request again.
pub fn compile_training_request(
    recipe: &DslTrainingRecipe,
    manifests: &[ControllerManifest],
    data: &TrainingDataFacts,
) -> Result<TrainingRequest> {
    if recipe.tuning.is_some() {
        return Err(refuse(
            "$",
            "tuning",
            "the recipe has a `tuning` search, which needs a host with an optimiser",
        ));
    }
    let admit = &mut |operator: DslOperatorBinding<'_>| {
        if operator.split_after_steps || operator.params.contains_key(SPLIT_STEPS_PARAM) {
            let detail = "the split receives the raw input; write it before every other step";
            return Err(refuse("dsl", "split", detail));
        }
        Ok(())
    };
    let request = compile_training_request_with(recipe, manifests, data, admit)?;
    if let Some((node, _)) = DslFinetuneOptions::of_graph(&request.graph)?.first() {
        return Err(refuse_finetune(
            node.as_str(),
            "the search needs a host with an optimiser",
        ));
    }
    Ok(request)
}

/// [`compile_training_request`] with the operators of every survivor, and its
/// split controller, submitted to `admit` in pipeline order.
///
/// The request of a recipe with `tuning` holds every structure with its written
/// parameters. The host gives it to `StructureSearch` before the training. A
/// request with `finetune_params` needs `execute_training_with_search`.
pub fn compile_training_request_with(
    recipe: &DslTrainingRecipe,
    manifests: &[ControllerManifest],
    data: &TrainingDataFacts,
    admit: &mut AdmitOperator<'_>,
) -> Result<TrainingRequest> {
    Ok(compile_training_request_with_places(recipe, manifests, data, admit)?.0)
}

/// Where the steps and the charts of a recipe stand in the graph of its pipelines.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DslPlaces {
    /// The place of each of the `charts` of the recipe in each pipeline, in the order of its
    /// choices.
    pub charts: Vec<Vec<DslChartPlace>>,
    pub steps: DslNodeSteps,
}

/// The pipelines of a recipe in one graph, before anything is known of its rows.
struct LoweredRecipe {
    spec: PipelineDslSpec,
    compiled: CompiledPipelineDsl,
    places: DslPlaces,
    page: TemplatePage,
    /// The choices of each pipeline.
    choices: Vec<serde_json::Value>,
    /// The groups that choose for themselves.
    groups: Option<GroupNames>,
    notices: Vec<String>,
    /// The pipelines are the choices of one generator.
    sweep: bool,
}

/// The graph of a recipe that no dataset completes, as [`compile_recipe_graph`] gives it.
pub struct DslRecipeGraph {
    pub graph: GraphSpec,
    pub steps: DslNodeSteps,
    /// The choices of each pipeline.
    pub choices: Vec<serde_json::Value>,
}

/// The graph of a recipe for these sources, without a dataset. The steps that act on the rows
/// or on the target alone are left out, and so are the checks of the rows. A step whose columns
/// depend on the rows is refused.
pub fn compile_recipe_graph(
    recipe: &DslTrainingRecipe,
    manifests: &[ControllerManifest],
    sources: &[String],
    task: TrainingTask,
    admit: &mut AdmitOperator<'_>,
) -> Result<DslRecipeGraph> {
    let mut recipe = recipe.clone().without_row_steps()?.with_searched_steps()?;
    let mut data = TrainingDataFacts::without_rows(sources, task);
    data.presence_columns = sources.len() > 1 && recipe.host_needs()?.fills_missing_sources;
    let lowered = lower_recipe(&mut recipe, &registry_of(manifests)?, &data, admit)?;
    Ok(DslRecipeGraph {
        graph: lowered.compiled.graph,
        steps: lowered.places.steps,
        choices: lowered.choices,
    })
}

fn registry_of(manifests: &[ControllerManifest]) -> Result<ControllerRegistry> {
    let mut registry = ControllerRegistry::new();
    for manifest in manifests {
        registry.register(manifest.clone())?;
    }
    Ok(registry)
}

/// [`compile_training_request_with`], and the places of the steps and the charts of the recipe.
pub fn compile_training_request_with_places(
    recipe: &DslTrainingRecipe,
    manifests: &[ControllerManifest],
    data: &TrainingDataFacts,
    admit: &mut AdmitOperator<'_>,
) -> Result<(TrainingRequest, DslPlaces)> {
    if recipe.schema != DSL_TRAINING_RECIPE_SCHEMA {
        return Err(refuse(
            "$",
            "schema",
            format!("expected `{DSL_TRAINING_RECIPE_SCHEMA}`"),
        ));
    }
    let written = recipe;
    let (left, host_steps) = written.clone().without_steps(&data.applied_steps)?;
    let mut recipe = left.with_searched_steps()?;
    if let Some(tuning) = &recipe.tuning {
        tuning.admit()?;
    }
    let sample_ids = admit_data(data)?;
    let scored = with_score_rows(&recipe, data, &sample_ids)?;
    let data = scored.as_ref().unwrap_or(data);
    let mut manifests = manifests.to_vec();
    manifests.sort_by(|left, right| left.controller_id.cmp(&right.controller_id));
    let registry = registry_of(&manifests)?;
    let LoweredRecipe {
        mut spec,
        mut compiled,
        places,
        page,
        choices,
        groups,
        mut notices,
        sweep,
    } = lower_recipe(&mut recipe, &registry, data, admit)?;
    let (recipe, count) = (&recipe, choices.len());
    // The outputs of the request say what they predict. The models that others read are no
    // outputs, and no class metric scores their quantities.
    let mut edges = compiled.graph.edges.iter();
    if data.task == TrainingTask::Regression && edges.any(|edge| edge.contract.requires_oof) {
        let task = ("prediction_task".to_string(), "regression".into());
        spec.metadata.extend([task]);
        compiled = compile_pipeline_dsl_with_generation_and_controller_registry(&spec, &registry)?;
    }
    refuse_unroutable_filters(&compiled.graph, &registry)?;
    let alone = !sweep && count <= 1 && !has_model(&compiled.graph);
    if !alone && data.targets.is_empty() {
        return Err(invalid(
            "a model needs targets, and the dataset has none: give `y` with the data, or the name of its column. \
             Without a model, the steps of one recipe run on the spectra alone",
        ));
    }
    if alone && recipe.tuning.is_some() {
        return Err(refuse(
            "dsl",
            "tuning",
            "a search needs the scores of a model, and this recipe has none",
        ));
    }
    let output = if sweep {
        let source = PipelineDslSpec {
            campaign_id: None,
            root_seed: None,
            leakage_policy: None,
            aggregation_policy: None,
            split_invocation: None,
            inner_cv: None,
            campaign_metadata: BTreeMap::new(),
            ..spec.clone()
        };
        compiled.graph.metadata.insert(
            "training_operator_source_dsl".into(),
            serde_json::to_value(source)?,
        );
        compiled
            .graph
            .nodes
            .iter()
            .find(|node| node.metadata.get("source_index") == Some(&serde_json::json!(0)))
            .ok_or_else(|| invalid("the survivor graph lost its terminal models"))?
    } else {
        match alone {
            true => last_step(&compiled.graph)?,
            false => terminal_model(&compiled.graph, "dsl")?,
        }
    };
    let output_port = &output.ports.outputs[0].name;
    let output = (output.id.clone(), output_port.clone());

    // The admitted pipelines, not their spelling, identify the recipe.
    let mut identity = serde_json::json!({
        "pipelines": spec, "selection": recipe.selection, "refit": recipe.refit,
    });
    if let Some(tuning) = &recipe.tuning {
        identity["tuning"] = whole_numbers(serde_json::to_value(tuning)?);
    }
    let recipe_hash = stable_json_fingerprint(&identity)?;
    let suffix = format!("{}.{}", &recipe_hash[..32], &data.fingerprint()?[..32]);
    let seed = spec.root_seed.unwrap_or(DEFAULT_ROOT_SEED);
    let mut campaign = compiled.campaign_template;
    campaign.id = spec
        .campaign_id
        .clone()
        .unwrap_or_else(|| format!("campaign:dsl:{suffix}"));
    campaign.root_seed = Some(seed);
    if spec.leakage_policy.is_none() {
        campaign.leakage_policy.split_unit = SplitUnit::Sample;
    }
    // Samples joined by a group, a unit or an origin must stay together.
    let blocks = data.relations.blocks()?;
    let dependent = blocks.values().collect::<BTreeSet<_>>().len() < blocks.len();
    if dependent {
        keep_blocks_together(&mut campaign.leakage_policy, &data.relations);
    }
    if scored.is_some() && spec.split_invocation.is_some() {
        let detail = "the rows of `tuning` score the trials; remove the splitter of the recipe";
        return Err(refuse("dsl", "split", detail));
    }
    if spec.split_invocation.is_some() {
        notices.extend(folds_under_a_splitter(data.declared_folds.len()));
    }
    campaign.split_invocation = Some(split_invocation(
        &compiled.graph,
        spec.split_invocation.as_ref(),
        &campaign.leakage_policy,
        dependent,
        &sample_ids,
        data,
    )?);
    if let Some(split) = &mut campaign.split_invocation {
        seed_fold_rule(split, seed)?;
    }
    if scored.is_some() {
        let split = campaign.split_invocation.as_mut().expect("written above");
        split.refit_scope = crate::plan::RefitScope::HoldoutTrain;
    }
    refuse_unsearchable_folds(&compiled.graph, campaign.split_invocation.as_ref())?;
    if alone && campaign.split_invocation.take().is_some() && spec.split_invocation.is_some() {
        notices.push("the recipe has no model, so its steps learn once from the training rows and the folds are not used".into());
    }
    let mut identities = Vec::new();
    for node in &compiled.graph.nodes {
        for port in raw_inputs(&compiled.graph, node) {
            let binding = raw_binding(node, port, &spec.input.representation, data)?;
            // The identity of a training names its targets. Steps on the spectra alone have none.
            if !data.targets.is_empty() {
                identities.push(TrainingDataIdentity::from_binding_envelope(
                    &binding,
                    &data.envelope,
                )?);
            }
            campaign
                .data_bindings
                .entry(node.id.clone())
                .or_default()
                .push(binding);
        }
        let shape = campaign
            .shape_plans
            .entry(node.id.clone())
            .or_insert(default_shape_plan(&node.id, &campaign.aggregation_policy)?);
        shape
            .feature_namespace
            .get_or_insert_with(|| feature_namespace(data).to_string());
    }
    identities.sort_by(|left, right| left.requirement_key.cmp(&right.requirement_key));
    if let Some(rows) = &data.input_sample_ids {
        let rows = serde_json::json!(rows);
        campaign.metadata.insert("input_sample_ids".into(), rows);
    }
    if !data.sample_classes.is_empty() {
        let classes = serde_json::to_value(&data.sample_classes)?;
        campaign.metadata.insert(SAMPLE_CLASSES.into(), classes);
    }
    if let Some(cohort) = &data.envelope.predict_cohort {
        campaign.metadata.insert(
            "external_test_cohort_fingerprint".into(),
            serde_json::json!(cohort.cohort_fingerprint),
        );
    }
    campaign.metadata.insert(
        DSL_TRAINING_RECIPE_METADATA_KEY.into(),
        written.signed_value()?,
    );
    let mut survivors = serde_json::json!({
        "profile": page.profile, "seed": page.seed, "entropy": page.entropy,
        "total_count": count,
        "choices": choices,
    });
    if !host_steps.is_empty() {
        survivors[HOST_STEPS] = serde_json::to_value(host_steps)?;
    }
    if let Some(groups) = groups {
        survivors[GROUP_NAMES] = serde_json::to_value(groups)?;
    }
    let mut warnings = unmatched_constraint_members(&recipe.dsl);
    warnings.extend(recipe.tuning.iter().flat_map(|one| one.interval_warnings()));
    warnings.extend(notices);
    if !warnings.is_empty() {
        survivors["warnings"] = serde_json::json!(warnings);
    }
    campaign
        .metadata
        .insert(DSL_SURVIVORS_METADATA_KEY.into(), survivors);

    let output_id = if sweep {
        "output:source_0"
    } else {
        "output:prediction"
    };
    let metric = ranking_metric(recipe, default_metric(data))?;
    let options = training_options(
        (recipe, &metric),
        data,
        &output,
        output_id,
        seed,
        &campaign.aggregation_policy,
    )?;
    let mut request = TrainingRequest {
        schema_version: TRAINING_REQUEST_SCHEMA_VERSION,
        request_id: format!("training:dsl:{suffix}"),
        plan_id: format!("plan:dsl:{suffix}"),
        graph: compiled.graph,
        campaign: campaign.into(),
        controller_manifests: manifests,
        data_identities: identities,
        parameter_patches: Vec::new(),
        patch_policies: Vec::new(),
        influence_requirements: Vec::new(),
        training_losses: Vec::new(),
        options,
        request_fingerprint: "0".repeat(64),
    };
    request.request_fingerprint = request.compute_fingerprint()?;
    if recipe.refit.refits() {
        // A split controller has not run yet, so only the plan can be checked.
        // `materialize_training_split` validates the request with its folds.
        let plan = crate::plan::build_execution_plan(
            request.plan_id.clone(),
            request.graph.clone(),
            request.campaign.clone(),
            &registry,
        )?;
        if let Some(node) = plan
            .node_plans
            .values()
            .find(|node| !node.supported_phases.contains(&Phase::Refit))
        {
            return Err(unsupported(
                node.node_id.as_str(),
                "refit",
                format!("controller `{}` does not support REFIT", node.controller_id),
            ));
        }
    }
    if request
        .campaign
        .split_invocation
        .as_ref()
        .is_some_and(|split| split.fold_set.is_some())
    {
        request.validate()?;
    }
    Ok((request, places))
}

/// Expand the recipe, lower each pipeline and compile them in one graph.
fn lower_recipe(
    recipe: &mut DslTrainingRecipe,
    registry: &ControllerRegistry,
    data: &TrainingDataFacts,
    admit: &mut AdmitOperator<'_>,
) -> Result<LoweredRecipe> {
    let groups = groups_that_choose(&mut recipe.dsl, data)?;
    let recipe = &*recipe;
    let metric = ranking_metric(recipe, default_metric(data))?;
    let page = expand(recipe)?;
    let mut survivors = Vec::with_capacity(page.variants.len());
    let mut choices = Vec::with_capacity(page.variants.len());
    let mut written_models = Vec::with_capacity(page.variants.len());
    let mut notices = Vec::new();
    // The place of each final model among those of the recipe.
    let mut known = BTreeMap::new();
    for variant in &page.variants {
        let path = if page.total_count == 1 {
            "dsl".to_string()
        } else {
            format!("survivor[{}]", variant.index)
        };
        let mut found = Vec::new();
        let finals = lower_survivor(
            &variant.value,
            registry,
            data,
            &path,
            (&metric, recipe.tuning.as_ref()),
            admit,
            &mut found,
        )?;
        for notice in found {
            // The variants of one recipe repeat its notices.
            let notice = notice.replacen(&path, "dsl", 1);
            if !notices.contains(&notice) {
                notices.push(notice);
            }
        }
        // The final models of one variant share its choices.
        let choice = whole_numbers(serde_json::to_value(&variant.choices)?);
        // A model that the recipe writes twice stays two.
        let mut texts = Vec::with_capacity(finals.len());
        for spec in &finals {
            let text = text_without_names(spec)?;
            let copy = texts.iter().filter(|(other, _)| *other == text).count();
            texts.push((text, copy));
        }
        let several = finals.len() > 1;
        let taken = texts.iter().filter_map(|text| known.get(text));
        let mut taken = taken.copied().collect::<BTreeSet<usize>>();
        for (spec, text) in finals.into_iter().zip(texts) {
            let written_model = match known.get(&text) {
                // The choices of a branch or of a source leave the models of the others as they are.
                Some(_) if several => continue,
                Some(model) => *model,
                // It takes the place of a model that this variant does not have, or a new one.
                None => {
                    let model = (0..).find(|model| taken.insert(*model)).expect("no end");
                    known.insert(text, model);
                    model
                }
            };
            choices.push(choice.clone());
            written_models.push(written_model);
            survivors.push((variant.index, spec));
        }
    }
    if let Some(tuning) = &recipe.tuning {
        tuning.admit_structures(survivors.iter_mut().map(|(_, spec)| spec))?;
    }
    if survivors.len() > MAX_SURVIVORS {
        let count = survivors.len();
        let detail = format!("{count} final models exceed the limit of {MAX_SURVIVORS}");
        return Err(refuse("dsl", "generation", detail));
    }
    let count = survivors.len();
    notices.extend(many_variants(count).filter(|_| groups.is_some()));
    let mut read_alone = BTreeSet::new();
    for (index, (_, spec)) in survivors.iter_mut().enumerate() {
        let path = format!("survivor[{index}]");
        read_alone.extend(mark_models_of_sources(spec, registry, data, &path)?);
    }
    // A search reads its structures from the source of a sweep, even one alone.
    let sweep = survivors.len() > 1 || recipe.tuning.is_some();
    let mut spec = join_survivors(survivors, &written_models, sweep, registry, data)?;
    sign_presence(&mut spec, &read_alone, data)?;
    let mut compiled =
        compile_pipeline_dsl_with_generation_and_controller_registry(&spec, registry)?;
    let steps = DslNodeSteps::take(&mut compiled.graph, count)?;
    remove_marks(&mut spec.steps);
    let charts = recipe.chart_places(&page, &compiled.graph, &steps)?;
    Ok(LoweredRecipe {
        spec,
        compiled,
        places: DslPlaces { charts, steps },
        page,
        choices,
        groups,
        notices,
        sweep,
    })
}

/// Check the cohort and return the training samples in the caller's order.
fn admit_data(data: &TrainingDataFacts) -> Result<Vec<SampleId>> {
    if data
        .envelope
        .coordinator_relations
        .as_ref()
        .is_some_and(|relations| relations != &data.relations)
    {
        return Err(invalid(
            "training relations differ from the relations of the data envelope",
        ));
    }
    if data.source_ids.is_empty() {
        return Err(invalid("training needs at least one feature source"));
    }
    let joined = &data.joined_sources;
    let names = joined.iter().filter(|name| !name.trim().is_empty());
    let count = names.collect::<BTreeSet<_>>().len();
    if joined.len() == 1 || count != joined.len() {
        return Err(invalid(
            "joined_sources must give two or more different names, or none",
        ));
    }
    if data.declared_folds.is_empty() && !is_full_train(&data.refit_scope) {
        return Err(invalid("`refit_scope` belongs beside declared folds"));
    }
    if ![0, data.declared_folds.len()].contains(&data.declared_fold_ids.len()) {
        return Err(invalid(format!(
            "{} declared folds have {} names",
            data.declared_folds.len(),
            data.declared_fold_ids.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for record in &data.relations.records {
        let sample = &record.sample_id;
        if record
            .tags
            .iter()
            .filter(|tag| tag.starts_with("partition:"))
            .ne(["partition:train"])
        {
            return Err(invalid(format!(
                "training sample `{sample}` is not a train-partition row"
            )));
        }
        if record.is_augmented || record.excluded {
            return Err(invalid(format!(
                "training sample `{sample}` is augmented or excluded"
            )));
        }
        if !seen.insert(sample.clone()) {
            return Err(invalid(format!(
                "training needs one relation per sample; `{sample}` is repeated"
            )));
        }
    }
    let absent = data.absent_samples.iter();
    let known = |source: &String| data.presence_columns && joined.contains(source);
    if !absent
        .into_iter()
        .all(|(source, rows)| known(source) && rows.is_subset(&seen))
    {
        return Err(invalid(
            "absent_samples must give training samples that a joined source lacks, with `presence_columns`",
        ));
    }
    if !data.sample_classes.is_empty() && !data.sample_classes.keys().eq(&seen) {
        return Err(invalid(
            "sample_classes must give the class of every training sample, and of no other",
        ));
    }
    if seen.len() < 2 {
        return Err(invalid(format!(
            "training needs two samples, one to learn from and one to validate, got {}",
            seen.len()
        )));
    }
    let relation_order = data
        .relations
        .records
        .iter()
        .map(|record| record.sample_id.clone())
        .collect::<Vec<_>>();
    let Some(rows) = &data.input_sample_ids else {
        return Ok(relation_order);
    };
    let training = rows
        .iter()
        .filter(|sample| seen.contains(*sample))
        .cloned()
        .collect::<Vec<_>>();
    if training.len() != seen.len() || rows.iter().collect::<BTreeSet<_>>().len() != rows.len() {
        return Err(invalid(
            "input_sample_ids must list every training sample, and no row twice",
        ));
    }
    Ok(training)
}

/// Hosts write a whole number as `4` or `4.0`. The recorded recipe and choices
/// are not executed, so both spellings must give one request.
pub(crate) fn whole_numbers(value: serde_json::Value) -> serde_json::Value {
    use serde_json::Value;
    match value {
        Value::Array(items) => Value::Array(items.into_iter().map(whole_numbers).collect()),
        Value::Object(fields) => Value::Object(
            fields
                .into_iter()
                .map(|(key, value)| (key, whole_numbers(value)))
                .collect(),
        ),
        Value::Number(number) => match number.as_f64() {
            Some(x) if number.is_f64() && x.fract() == 0.0 && x.abs() <= 2f64.powi(53) => {
                Value::from(x as i64)
            }
            _ => Value::Number(number),
        },
        other => other,
    }
}

pub(super) fn expand(recipe: &DslTrainingRecipe) -> Result<TemplatePage> {
    let (template, unseeded) = recipe.template()?;
    if recipe.generation.entropy.is_none() && unseeded {
        return Err(refuse(
            "dsl",
            "generation",
            "a random generator without a seed needs an explicit entropy",
        ));
    }
    all_variants(&template)
}

/// Every value of a generator, when there are some and not too many.
pub(super) fn all_variants(template: &OrderedTemplate) -> Result<TemplatePage> {
    if template.is_empty() {
        return Err(refuse(
            "dsl",
            "generation",
            "the generators keep no survivor",
        ));
    }
    if template.len() > MAX_SURVIVORS {
        return Err(unsupported(
            "dsl",
            "generation",
            format!(
                "{} survivors exceed the limit of {MAX_SURVIVORS}",
                template.len()
            ),
        ));
    }
    template
        .page(0, None)
        .map_err(|error| refuse("dsl", "generation", error))
}

/// Lower one concrete survivor to the pipeline of each of its final models, with controller
/// references bound. `notices` receives what the user must know about valid but unusual choices.
fn lower_survivor(
    value: &TemplateValue,
    registry: &ControllerRegistry,
    data: &TrainingDataFacts,
    path: &str,
    (metric, tuning): (&SelectionMetric, Option<&DslTuningOptions>),
    admit: &mut AdmitOperator<'_>,
    notices: &mut Vec<String>,
) -> Result<Vec<PipelineDslSpec>> {
    let mut raw = serde_json::to_value(value)?;
    let mut finetune = DslFinetuneOptions::take(&mut raw, path, data)?;
    if let Some((path, _)) = finetune.first().filter(|_| tuning.is_some()) {
        let detail = "write one search: `tuning` or `finetune_params`";
        return Err(refuse_finetune(path, detail));
    }
    let bytes = serde_json::to_vec(&raw)?;
    let (parsed, warnings) =
        collect_compat_dsl_warnings(|| parse_pipeline_dsl_json_with_places(&bytes));
    let mut spec = parsed?;
    for [at, key, effect] in &warnings {
        // These settings are odd and clear: more models than the branch has, or folds that
        // separate the rows of one sample. The user is told.
        if key != "select" && key != IGNORE_REPETITION {
            return Err(unsupported(&format!("{path}.{at}"), key, effect.as_str()));
        }
        notices.push(format!("{path}.{at}: `{key}`: {effect}"));
    }
    let canonical = serde_json::from_value::<PipelineDslSpec>(raw.clone())
        .is_ok_and(|parsed| validate_pipeline_dsl(&parsed).is_ok());
    if canonical {
        refuse_unread_fields(&raw, &serde_json::to_value(&spec)?, path)?;
    } else {
        // Only the root has these objects. Below it, the names can be parameters.
        for (key, read) in [
            (
                "aggregation_policy",
                serde_json::to_value(&spec.aggregation_policy)?,
            ),
            ("input", serde_json::to_value(&spec.input)?),
            ("output", serde_json::to_value(&spec.output)?),
        ] {
            if let Some(value) = raw.get(key) {
                refuse_unread_fields(value, &read, &format!("{path}.{key}"))?;
            }
        }
        refuse_unread_step_fields(&raw, path)?;
    }
    // Given folds leave no split controller to read these keys as its parameters.
    if let Some(split) = &spec.split_invocation {
        if split.fold_set.is_some() {
            refuse_split_settings(
                &serde_json::to_value(&split.params)?,
                &format!("{path}.split"),
            )?;
        }
    }
    for (key, present) in [
        ("generation_strategy", spec.generation_strategy.is_some()),
        ("max_variants", spec.max_variants.is_some()),
        (
            "generation_dimensions",
            !spec.generation_dimensions.is_empty(),
        ),
        (
            "generation_constraints",
            spec.generation_constraints.is_some(),
        ),
    ] {
        if present {
            return Err(refuse(
                path,
                key,
                "declare the sweep with ordered generator keywords",
            ));
        }
    }
    if !spec.data_bindings.is_empty() {
        return Err(refuse(
            path,
            "data_bindings",
            "the training data facts bind the graph inputs",
        ));
    }
    let sources = match data.joined_sources.is_empty() {
        true => &data.source_ids[..1],
        false => &data.joined_sources[..],
    };
    if spec.metadata.get(REPETITION_METADATA_KEY) != data.repetition_step.as_ref() {
        return Err(refuse(
            path,
            "repetition_step",
            "`rep_to_sources` or `rep_to_pp` prepares the rows of every pipeline: the data facts must name it, and a generator cannot hold it",
        ));
    }
    if let Some(policy) = spec.metadata.get(MISSING_SOURCES) {
        let fills = policy == ZERO_WITH_INDICATOR;
        if !data.joined_sources.is_empty() && fills != data.presence_columns {
            return Err(refuse(
                path,
                MISSING_SOURCES,
                "it holds for every pipeline of the recipe: the data facts must have `presence_columns` with `zero_with_indicator` only, and a generator cannot hold it",
            ));
        }
    }
    if let Some(declared) = spec.metadata.get("compat_sources") {
        if declared != &serde_json::json!(sources) {
            return Err(refuse(
                path,
                "sources",
                "the declared sources differ from the training data facts",
            ));
        }
    }
    let mut searched = BTreeMap::new();
    for_each_operator(&mut spec.steps, path, &mut |path, kind, mut step| {
        // A step that runs on each source or view is still written once here.
        for named in tuning.iter().flat_map(|tuning| tuning.space.keys()) {
            let own = !named.starts_with(MODEL_PATH_PREFIX)
                && searched_parameter(named, &kind, step.metadata.as_deref()).is_some();
            if !own {
                continue;
            }
            // The copies of one step in several branches take the same values.
            let copied = step
                .metadata
                .as_deref()
                .and_then(|one| one.get(SHARED_STEP));
            let first = searched.insert(named.clone(), copied.cloned());
            if first.is_some_and(|first| first.is_none() || first.as_ref() != copied) {
                let detail =
                    format!("two steps have the name in `{named}`; give each step its own `name`");
                return Err(refuse("tuning.space", named, detail));
            }
        }
        if let Some(train) = step.train {
            let metadata = step.metadata.as_deref_mut();
            apply_train_params(train, step.operator, step.params, metadata);
        }
        bind_operator(step.operator, step.params, step.inferred, registry, path)
    })?;
    let mut spec = resolve_pipeline_dsl_minimal_aliases(&spec, registry)?;
    drop_small_groups(&mut spec.steps, &data.relations, path)?;
    // The groups of a branch by metadata are those of the training rows.
    let (envelope, mut nodes) = (&data.envelope, BTreeMap::new());
    spec.steps = fan_out_steps(&spec.steps, envelope, &mut Vec::new(), &mut nodes)?;
    spec.steps = SourceChains::new(sources)?.lower(spec.steps, path)?;
    let has_inner_cv = spec.inner_cv.is_some();
    for_each_residual(&mut spec.steps, true, &mut |learner, prefix_is_plain| {
        let refused = match data.task {
            TrainingTask::Classification => {
                "requires a regression target; if the class labels are measurements, declare a regression"
            }
            _ if !prefix_is_plain => "reads X or target preprocessing steps only; the steps before it can also be other final models",
            _ => "",
        };
        if !refused.is_empty() {
            let refusal = match data.task {
                TrainingTask::Classification => refuse,
                TrainingTask::Regression => unsupported,
            };
            let detail = format!("a residual model {refused}");
            return Err(refusal(path, "residual", detail));
        }
        let partition = serde_json::json!("final_and_test");
        if let Some((path, _)) = finetune.first() {
            let detail = "a recipe with a residual model has no search; write the parameters of \
                          the model";
            return Err(unsupported(path, "finetune_params", detail));
        }
        let metadata = &mut learner.metadata;
        metadata.insert("refit_prediction_partition".into(), partition);
        if !has_inner_cv && learner.inner_cv.is_none() {
            learner.inner_cv = Some(two_inner_folds(data)?);
        }
        Ok(())
    })?;
    if let Some(column) = mark_group_models(&mut spec.steps).filter(|_| tuning.is_some()) {
        let detail =
            "the models of the groups have no common search; write `finetune_params` in the model";
        return Err(unsupported(path, &column, detail));
    }
    let mut stack = StackLowering::new(data, metric_of_stacks(metric), spec.inner_cv.is_some());
    stack.lower(&mut spec.steps, path, false)?;
    notices.extend(stack.notices());
    let finals = stack.finals();
    refuse_unsupported_steps(&spec.steps, path)?;
    refuse_other_groups(&spec.steps, data, path)?;
    attach(&finetune, &mut spec, path)?;
    if let Some(split) = &mut spec.split_invocation {
        let grouped = GROUP_KEYS.map(|key| split.params.remove(key));
        let grouped = grouped.iter().flatten().any(|column| !column.is_null());
        let records = &data.relations.records;
        if grouped && !records.is_empty() && records.iter().all(|record| record.group_id.is_none())
        {
            let detail = "the training data has no groups from this column";
            return Err(refuse(path, GROUP_KEYS[0], detail));
        }
        let values = GroupValues::take(&mut split.params, path)?;
        if values.is_some() && !grouped {
            let detail = "the option says what one row for each group is: write `group_by` too";
            return Err(refuse(path, GROUP_VALUE_KEYS[0], detail));
        }
        let own = split.fold_set.is_none()
            && bind_fold_rule(split).map_err(|error| refuse(path, "split", error.to_string()))?;
        if own {
            let word = split.params["kind"].as_str().map(str::to_string);
            name_campaign_split(split, &word.unwrap_or_default());
            if values.is_some() {
                let detail =
                    "the folds of this word read no features and no target: remove the option";
                return Err(refuse(path, GROUP_VALUE_KEYS[0], detail));
            }
        } else if split.fold_set.is_none() {
            let operator = bind_split_controller(split, registry)?;
            let before = match canonical {
                true => Some(Vec::new()),
                false => steps_before(&raw),
            };
            let before = before.map(|chain| {
                write_split_steps(chain, &mut split.params, path, sources, registry, admit)
            });
            let split_after_steps = match before {
                None => true,
                // Such a step can need its source alone. Its own binding says what is wrong.
                Some(Err(_)) if sources.len() > 1 => true,
                Some(written) => {
                    written?;
                    false
                }
            };
            admit(DslOperatorBinding {
                path: &format!("{path}.split"),
                kind: NodeKind::Split,
                operator: &operator,
                params: &mut split.params,
                augmentation_policy: None,
                searched: Vec::new(),
                split_after_steps,
                warm_start: false,
                source: own_source(sources, None),
            })?;
            let values =
                values.map(|values| (GROUP_VALUES_PARAM.into(), serde_json::json!(values)));
            split.params.extend(values);
        }
    }
    let mut specs = match finals {
        Some((trained, finals)) => split_finals(spec, &trained, &finals, path, notices)?,
        None => vec![spec],
    };
    for spec in &mut specs {
        let mut tuning = tuning.cloned();
        for_each_operator(&mut spec.steps, path, &mut |path, kind, mut step| {
            let mut searched = Vec::new();
            let own = search_of(&kind, step.metadata.as_deref());
            // A trial parameter with the value of the step changes no trial: the search without it
            // is the same one, and continues its trials.
            let mut unwritten = BTreeSet::new();
            if let Some(place) = own {
                let refit = step.metadata.as_deref().and_then(refit_params);
                let in_refit = |name: &String| refit.is_some_and(|refit| refit.contains_key(name));
                let trial = &mut finetune[place].1.trial_params;
                trial.retain(|name, value| step.params.get(name) != Some(value));
                let names = trial.keys().filter(|name| !step.params.contains_key(*name));
                unwritten.extend(names.filter(|name| !in_refit(name)).cloned());
            }
            let (mut search, mut trial_params) = match own.map(|place| &mut finetune[place].1) {
                Some(own) => (Some(&mut own.search), Some(&mut own.trial_params)),
                None => (tuning.as_mut(), None),
            };
            let space = search.iter_mut().flat_map(|search| &mut search.space);
            for (path, values) in space {
                let metadata = step.metadata.as_deref();
                if let Some(name) = searched_parameter(path, &kind, metadata) {
                    searched.push((name, DslSearchedParameter::Values(values)));
                }
            }
            let warm_start = step.metadata.as_deref().is_some_and(has_warm_start);
            let source = own_source(sources, step.metadata.as_deref());
            let mut verbose = take_verbose(step.metadata.as_deref_mut());
            searched.extend(
                verbose
                    .iter_mut()
                    .map(|value| (VERBOSE, DslSearchedParameter::Value(value))),
            );
            if kind == NodeKind::Model {
                let trial = trial_params.iter_mut().flat_map(|params| params.iter_mut());
                let refit = step.metadata.as_deref_mut().and_then(refit_params_mut);
                let refit = refit.into_iter().flat_map(|params| params.iter_mut());
                searched.extend(
                    trial
                        .chain(refit)
                        .map(|(name, value)| (name.as_str(), DslSearchedParameter::Value(value))),
                );
            }
            admit(DslOperatorBinding {
                path,
                kind,
                operator: step.operator,
                params: step.params,
                augmentation_policy: step
                    .shape
                    .and_then(|shape| shape.augmentation_policy.as_ref()),
                searched,
                split_after_steps: false,
                warm_start,
                source,
            })?;
            // The owner has written the parameter of an operator whose fits can say more.
            if step.params.contains_key(VERBOSE) {
                step.params
                    .extend(verbose.map(|value| (VERBOSE.to_string(), value)));
            } else {
                if let Some(place) = own {
                    finetune[place].1.trial_params.remove(VERBOSE);
                }
                step.metadata.map(drop_refit_verbose);
            }
            // The owner wrote the default of a trial parameter for the trials alone.
            if let Some(place) = own {
                finetune[place].1.trial_params.retain(|name, value| {
                    let is_same = step.params.get(name) == Some(value);
                    if is_same && unwritten.contains(name) {
                        step.params.remove(name);
                    }
                    !is_same
                });
            }
            Ok(())
        })?;
        admit_searches(&finetune, spec, path)?;
        for_each_operator(&mut spec.steps, path, &mut |path, _, step| {
            if !finetune.is_empty() && step.metadata.as_deref().is_some_and(has_warm_start) {
                let detail = "`finetune_params` chooses other parameters in each fold, so the \
                    weights of a fold are not those of the final model: write `tuning`, which \
                    chooses once, or remove `warm_start`";
                return Err(refuse(path, "refit_params", detail));
            }
            let params = step.metadata.as_deref().and_then(refit_params);
            let mut names = params.into_iter().flatten();
            match names.find(|(name, _)| !has_parameter(step.params, name)) {
                None => Ok(()),
                Some((name, _)) => {
                    let detail = format!("the model has no parameter `{name}`");
                    Err(refuse(path, "refit_params", detail))
                }
            }
        })?;
    }
    Ok(specs)
}

/// The parts of an operator step that a controller owner reads or changes.
pub(super) struct OperatorParts<'a> {
    pub(super) operator: &'a mut serde_json::Value,
    pub(super) params: &'a mut BTreeMap<String, serde_json::Value>,
    /// None for an operator inside another step, which no search can name.
    pub(super) metadata: Option<&'a mut BTreeMap<String, serde_json::Value>>,
    shape: Option<&'a PipelineDslShapePlan>,
    train: Option<&'a mut BTreeMap<String, serde_json::Value>>,
    pub(super) inferred: bool,
}

/// Visit every operator in pipeline order, with its path and node kind.
pub(super) fn for_each_operator(
    steps: &mut [PipelineDslStep],
    path: &str,
    visit: &mut dyn FnMut(&str, NodeKind, OperatorParts<'_>) -> Result<()>,
) -> Result<()> {
    fn parts(step: &mut PipelineDslOperatorStep) -> OperatorParts<'_> {
        OperatorParts {
            inferred: is_minimal_operator_alias(step),
            operator: &mut step.operator,
            params: &mut step.params,
            metadata: Some(&mut step.metadata),
            shape: step.shape.as_ref(),
            train: Some(&mut step.train_params),
        }
    }
    for (index, step) in steps.iter_mut().enumerate() {
        let path = format!("{path}.steps[{index}]");
        let kind = operator_step_node_kind(step).map(|(kind, _)| kind);
        match step {
            PipelineDslStep::Transform(step)
            | PipelineDslStep::YTransform(step)
            | PipelineDslStep::Tag(step)
            | PipelineDslStep::Filter(step)
            | PipelineDslStep::SampleFilter(step)
            | PipelineDslStep::Augmentation(step)
            | PipelineDslStep::FeatureAugmentation(step)
            | PipelineDslStep::DataGeneration(step)
            | PipelineDslStep::Tuner(step)
            | PipelineDslStep::Chart(step) => {
                let kind = kind.ok_or_else(|| invalid("an operator step has no node kind"))?;
                visit(&path, kind, parts(step))?;
            }
            PipelineDslStep::Exclude(step) => {
                let combined = CombinedFilters::of(&step.params)?;
                step.params.remove(COMBINED_FILTERS_PARAM);
                visit(&path, NodeKind::Exclude, parts(step))?;
                if let Some(mut combined) = combined {
                    for (index, filter) in combined.filters.iter_mut().enumerate() {
                        visit(
                            &format!("{path}.exclude[{}]", index + 1),
                            NodeKind::Exclude,
                            OperatorParts {
                                operator: &mut filter.operator,
                                params: &mut filter.params,
                                metadata: None,
                                shape: None,
                                train: None,
                                inferred: false,
                            },
                        )?;
                    }
                    step.params
                        .insert(COMBINED_FILTERS_PARAM.into(), serde_json::json!(combined));
                }
            }
            PipelineDslStep::Model(step) => {
                visit(&path, NodeKind::Model, parts(step))?;
            }
            PipelineDslStep::SampleAugmentation(step) => {
                let options = SampleAugmentation::of(&step.params)?;
                step.params.remove(SAMPLE_AUGMENTATION_PARAM);
                visit(&path, NodeKind::Augmentation, parts(step))?;
                if let Some(mut options) = options {
                    for (index, augmenter) in options.augmenters.iter_mut().enumerate() {
                        let parts = OperatorParts {
                            operator: &mut augmenter.operator,
                            params: &mut augmenter.params,
                            metadata: None,
                            shape: step.shape.as_ref(),
                            train: None,
                            inferred: false,
                        };
                        let path = format!("{path}.transformers[{}]", index + 1);
                        visit(&path, NodeKind::Augmentation, parts)?;
                    }
                    options.seeds(&step.params, &path)?;
                    step.params
                        .insert(SAMPLE_AUGMENTATION_PARAM.into(), serde_json::json!(options));
                }
            }
            PipelineDslStep::MergeModel(step) => visit(
                &path,
                NodeKind::Model,
                OperatorParts {
                    operator: &mut step.operator,
                    params: &mut step.params,
                    metadata: Some(&mut step.metadata),
                    shape: step.shape.as_ref(),
                    train: Some(&mut step.train_params),
                    inferred: false,
                },
            )?,
            PipelineDslStep::ConcatTransform(step) => {
                for step in step
                    .branches
                    .iter_mut()
                    .flat_map(|branch| &mut branch.steps)
                {
                    visit(&path, NodeKind::Transform, parts(step))?;
                }
            }
            PipelineDslStep::Branch(step) => {
                for branch in &mut step.branches {
                    for_each_operator(&mut branch.steps, &path, visit)?;
                }
            }
            PipelineDslStep::Sequential(step) => for_each_operator(&mut step.steps, &path, visit)?,
            PipelineDslStep::Merge(_) | PipelineDslStep::Generator(_) => {}
        }
    }
    Ok(())
}

/// Split `<namespace>:<id>` when a manifest declares a reference in that namespace.
fn registered_reference<'a>(registry: &ControllerRegistry, reference: &'a str) -> Option<&'a str> {
    let (namespace, id) = reference.split_once(':')?;
    registry
        .manifests()
        .flat_map(|manifest| &manifest.operator_selectors)
        .flat_map(|selector| &selector.refs)
        .any(|declared| {
            declared
                .split_once(':')
                .is_some_and(|(other, _)| other == namespace)
        })
        .then_some(id)
}

/// Bind an operator to its controller reference. A registered namespaced
/// reference `<namespace>:<id>` becomes a plain string, the only form that the
/// registry resolves exactly, with its parameters and `<id>` on the node.
pub(super) fn bind_operator(
    operator: &mut serde_json::Value,
    params: &mut BTreeMap<String, serde_json::Value>,
    kind_is_inferred: bool,
    registry: &ControllerRegistry,
    path: &str,
) -> Result<()> {
    if let Some(object) = operator.as_object() {
        let Some((reference_key, reference)) =
            ["class", "function", "ref"].into_iter().find_map(|key| {
                let reference = object.get(key)?.as_str()?;
                registered_reference(registry, reference)?;
                Some((key, reference.to_string()))
            })
        else {
            return Ok(());
        };
        for (key, value) in object {
            match (key.as_str(), value) {
                (key, _) if key == reference_key => {}
                ("params", serde_json::Value::Object(embedded)) => {
                    for (name, value) in embedded {
                        if params.get(name).is_some_and(|existing| existing != value) {
                            return Err(refuse(
                                path,
                                name,
                                "the operator and its step declare different values",
                            ));
                        }
                        params.insert(name.clone(), value.clone());
                    }
                }
                _ => {
                    return Err(refuse(
                        path,
                        key,
                        format!("not a parameter of the registered operator `{reference}`"),
                    ))
                }
            }
        }
        *operator = serde_json::Value::String(reference);
    }
    let Some(reference) = operator.as_str() else {
        return Ok(());
    };
    let registered = registered_reference(registry, reference);
    if kind_is_inferred
        && reference.contains(':')
        && registry.infer_operator_kind(operator)?.is_none()
    {
        return Err(refuse(
            path,
            reference,
            "no registered controller declares this reference",
        ));
    }
    if let Some(id) = registered {
        bind_method_id(params, id, path)?;
    }
    Ok(())
}

fn bind_method_id(
    params: &mut BTreeMap<String, serde_json::Value>,
    id: &str,
    path: &str,
) -> Result<()> {
    let id = serde_json::json!(id);
    match params.insert(ESTIMATOR_METHOD_PARAM.to_string(), id.clone()) {
        Some(declared) if declared != id => Err(refuse(
            path,
            ESTIMATOR_METHOD_PARAM,
            "the parameter and the operator reference name different methods",
        )),
        _ => Ok(()),
    }
}

/// Refuse the DSL constructs that need more than one feature binding or that
/// the training runtime does not execute.
fn refuse_unsupported_steps(steps: &[PipelineDslStep], path: &str) -> Result<()> {
    let sweep = "declare the sweep with ordered generator keywords";
    let tuning = "write `finetune_params` in the model step for a search inside each training fold, or `tuning` beside `dsl` for one search over the pipelines and the parameters of their models";
    for (index, step) in steps.iter().enumerate() {
        let path = format!("{path}.steps[{index}]");
        let refused = match step {
            PipelineDslStep::Generator(_) => Some(("generator", sweep)),
            PipelineDslStep::Tuner(_) => Some(("tuner", tuning)),
            PipelineDslStep::Branch(step) => {
                for branch in &step.branches {
                    refuse_unsupported_steps(&branch.steps, &path)?;
                }
                let admitted = step.mode == PipelineDslBranchMode::Duplication
                    || routes_marked_rows(steps, index)
                    || routes_metadata_rows(steps, index)
                    || group_models_column(steps, index).is_some();
                (!admitted).then_some((
                    "mode",
                    "only duplication branches read the single bound feature set, or a by_tag branch between its tag step and a concat merge, with one chain of transforms for the tag `kept` then one for `flagged`, or a by_metadata branch before a concat merge, with one chain of transforms for each group of one column, or with one model at the end of each chain",
                ))
            }
            PipelineDslStep::Sequential(step) => {
                refuse_unsupported_steps(&step.steps, &path)?;
                None
            }
            PipelineDslStep::ConcatTransform(step) => {
                for step in step.branches.iter().flat_map(|branch| &branch.steps) {
                    refuse_unsupported_steps(&[PipelineDslStep::Transform(step.clone())], &path)?;
                }
                (!step.variants.is_empty() || !step.param_generators.is_empty())
                    .then_some(("variants", sweep))
            }
            PipelineDslStep::Merge(step) if step.output_as == PipelineDslMergeOutput::Sources => {
                let detail = "after a merge, the next step reads the columns of the branches side by side; leave `output_as: \"sources\"` out, or write the steps of each branch in its list";
                Some(("output_as", detail))
            }
            PipelineDslStep::Merge(step) => (!step.variants.is_empty()
                || !step.param_generators.is_empty())
            .then_some(("variants", sweep)),
            PipelineDslStep::MergeModel(step) => {
                if step.tuning.is_some() {
                    Some(("tuning", tuning))
                } else {
                    (!step.variants.is_empty() || !step.param_generators.is_empty())
                        .then_some(("variants", sweep))
                }
            }
            _ => operator_step_node_kind(step).and_then(|(_, step)| {
                if step.tuning.is_some() {
                    Some(("tuning", tuning))
                } else if step.model_input.is_some() {
                    Some((
                        "model_input",
                        "named inputs need one data binding per source",
                    ))
                } else {
                    (!step.variants.is_empty() || !step.param_generators.is_empty())
                        .then_some(("variants", sweep))
                }
            }),
        };
        if let Some((key, detail)) = refused {
            return Err(unsupported(&path, key, detail));
        }
        // Another branch by metadata holds the next models of the groups.
        let after = steps.get(index + 1);
        let goes_on = matches!(step, PipelineDslStep::Merge(_))
            && group_models_column(steps, index + 1).is_some();
        if after.is_some() && !goes_on && ends_with_group_models(&steps[..=index]) {
            let detail = "the models of the groups end the recipe: no step can follow them";
            return Err(unsupported(&path, "by_metadata", detail));
        }
    }
    Ok(())
}

/// The groups that a branch by metadata names are exactly those of the training rows.
fn refuse_other_groups(
    steps: &[PipelineDslStep],
    data: &TrainingDataFacts,
    path: &str,
) -> Result<()> {
    for (index, step) in steps.iter().enumerate() {
        let path = format!("{path}.steps[{index}]");
        let step = match step {
            PipelineDslStep::Sequential(step) => {
                refuse_other_groups(&step.steps, data, &path)?;
                continue;
            }
            PipelineDslStep::Branch(step) => step,
            _ => continue,
        };
        for branch in &step.branches {
            refuse_other_groups(&branch.steps, data, &path)?;
        }
        if step.mode != PipelineDslBranchMode::ByMetadata || data.relations.records.is_empty() {
            continue;
        }
        let groups = step
            .branches
            .iter()
            .filter_map(|branch| metadata_group(step, branch));
        let (columns, groups): (Vec<_>, Vec<_>) = groups.unzip();
        let named = groups.iter().flatten().cloned().collect::<BTreeSet<_>>();
        let present = metadata_groups(&columns[0], &data.relations)?;
        // The values that share a branch with a value of the training rows have a model too.
        let mut covered = present.clone();
        let present = present.iter().filter_map(CellText::cell_text);
        let present = present.collect::<BTreeSet<_>>();
        let trained = |group: &&Vec<String>| group.iter().any(|value| present.contains(value));
        let named_cells = groups.iter().filter(trained).flatten();
        covered.extend(named_cells.map(|value| value.as_str().into()));
        refuse_unplaced_rows(&columns[0], &covered, &data.envelope)?;
        if !present.is_subset(&named) || !groups.iter().all(|group| trained(&group)) {
            let list = |a: &BTreeSet<String>, b| a.difference(b).cloned().collect::<Vec<_>>();
            return Err(refuse(
                &path,
                &columns[0],
                format!(
                    "the names of the branch must be the groups of the training rows; without steps: {:?}; without training rows: {:?}",
                    list(&present, &named),
                    list(&named, &present),
                ),
            ));
        }
    }
    Ok(())
}

/// A filter that chooses the branch of a row must do it again for new rows: from
/// X alone, with a stored state.
fn refuse_unroutable_filters(graph: &GraphSpec, registry: &ControllerRegistry) -> Result<()> {
    let by_tag = serde_json::json!(PipelineDslBranchMode::ByTag);
    let is_branch = |id: &NodeId| {
        let mut nodes = graph.nodes.iter();
        nodes.any(|node| &node.id == id && node.metadata.get("dsl_branch_mode") == Some(&by_tag))
    };
    let routes = |tag: &NodeId| {
        let mut edges = graph.edges.iter();
        edges.any(|edge| &edge.source.node_id == tag && is_branch(&edge.target.node_id))
    };
    for tag in &graph.nodes {
        if tag.kind != NodeKind::Tag || !routes(&tag.id) {
            continue;
        }
        let needs_y = |port: &PortSpec| {
            port.kind == PortKind::Target && port.cardinality != PortCardinality::Optional
        };
        let stores = ControllerCapability::EmitsArtifacts;
        let detail = match registry.resolve_for_node(tag) {
            Err(error) => error.to_string(),
            Ok(owner) if owner.input_ports.iter().any(needs_y) => "it needs y".into(),
            Ok(owner) if owner.capabilities.contains(&stores) => continue,
            Ok(_) => "its fitted state cannot be stored".into(),
        };
        let filter = tag.operator.clone().unwrap_or_default();
        return Err(refuse(
            tag.id.as_str(),
            filter.as_str().unwrap_or(&filter.to_string()),
            format!("the filter cannot choose the branch of new rows: {detail}"),
        ));
    }
    Ok(())
}

/// Call `visit` with the learner of each residual model, and whether the steps before the model
/// only prepare X or the target, or are other final models.
fn for_each_residual(
    steps: &mut [PipelineDslStep],
    plain: bool,
    visit: &mut dyn FnMut(&mut PipelineDslMergeModelStep, bool) -> Result<()>,
) -> Result<()> {
    for index in 0..steps.len() {
        let (before, step) = steps.split_at_mut(index);
        match &mut step[0] {
            PipelineDslStep::MergeModel(step)
                if step.metadata.contains_key("residual_target_execution") =>
            {
                // The step before the learner holds its base.
                let before = before.split_last().map_or(&[][..], |(_, before)| before);
                visit(step, plain && prepares_only(before))?;
            }
            PipelineDslStep::Sequential(step) => {
                for_each_residual(&mut step.steps, plain && prepares_only(before), visit)?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Mark the joins of the models of groups. Returns the metadata column of one of them.
fn mark_group_models(steps: &mut [PipelineDslStep]) -> Option<String> {
    let mut found = None;
    for index in 0..steps.len() {
        let column = group_models_column(steps, index);
        if let (Some(column), Some(PipelineDslStep::Merge(merge))) =
            (&column, steps.get_mut(index + 1))
        {
            let partition = serde_json::json!("final_and_test");
            let partition = ("refit_prediction_partition".into(), partition);
            let marks = [
                partition,
                (GROUP_MODELS_METADATA_KEY.into(), column.as_str().into()),
            ];
            merge.metadata.extend(marks);
        }
        let inner = match &mut steps[index] {
            PipelineDslStep::Sequential(step) => mark_group_models(&mut step.steps),
            PipelineDslStep::Branch(step) => {
                let branches = step.branches.iter_mut();
                let marked = branches.map(|branch| mark_group_models(&mut branch.steps));
                marked.fold(None, Option::or)
            }
            _ => None,
        };
        found = found.or(column).or(inner);
    }
    found
}

fn prepares_only(steps: &[PipelineDslStep]) -> bool {
    steps.iter().all(|step| match step {
        PipelineDslStep::Transform(_)
        | PipelineDslStep::Model(_)
        | PipelineDslStep::MergeModel(_)
        | PipelineDslStep::YTransform(_)
        | PipelineDslStep::ConcatTransform(_)
        | PipelineDslStep::FeatureAugmentation(_) => true,
        PipelineDslStep::Merge(step) => step.output_as == PipelineDslMergeOutput::Features,
        PipelineDslStep::Branch(step) => {
            matches!(
                step.mode,
                PipelineDslBranchMode::Duplication | PipelineDslBranchMode::ByMetadata
            ) && step
                .branches
                .iter()
                .all(|branch| prepares_only(&branch.steps))
        }
        PipelineDslStep::Sequential(step) => prepares_only(&step.steps),
        _ => false,
    })
}

/// Two inner folds give the out-of-fold predictions of the base of a residual model or
/// of the branch models of a stack; rows that must stay together share one. Else the rows
/// of each class are dealt in turn, the classes in the order of their first rows: other
/// names of the classes give the same folds.
pub(super) fn two_inner_folds(data: &TrainingDataFacts) -> Result<NestedCvSpec> {
    let blocks = data.relations.blocks()?;
    let dependent = blocks.values().collect::<BTreeSet<_>>().len() < blocks.len();
    Ok(serde_json::from_value(if dependent {
        serde_json::json!({"kind": "group_kfold", "n_splits": 2})
    } else if !data.sample_classes.is_empty() {
        let mut ranks = BTreeMap::new();
        let strata = data.sample_classes.iter().map(|(sample, class)| {
            let next = ranks.len();
            (sample, format!("{:05}", ranks.entry(class).or_insert(next)))
        });
        let strata = strata.collect::<BTreeMap<_, _>>();
        serde_json::json!({"kind": "stratified_kfold", "n_splits": 2, "strata": strata})
    } else {
        serde_json::json!({"kind": "kfold", "n_splits": 2, "shuffle": false, "seed": null})
    })?)
}

/// Whether a graph has a model. Without one, its steps only prepare the rows.
pub fn has_model(graph: &GraphSpec) -> bool {
    graph.nodes.iter().any(|node| node.kind == NodeKind::Model)
}

/// The step that ends a recipe without a model. It gives the prepared rows.
fn last_step(graph: &GraphSpec) -> Result<&NodeSpec> {
    let read = graph.edges.iter().map(|edge| &edge.source.node_id);
    let read = read.collect::<BTreeSet<_>>();
    let mut ends = graph.nodes.iter().filter(|node| !read.contains(&node.id));
    match (ends.next(), ends.next()) {
        (Some(node), None) if node.kind != NodeKind::YTransform => Ok(node),
        (Some(_), None) => Err(refuse("dsl", "y_processing", "no model follows this step, and it prepares no spectra; write a model after it")),
        (Some(_), Some(_)) => Err(unsupported("dsl", "steps", "a recipe without a model gives one table: join its branches with `{\"merge\": \"features\"}`")),
        (None, _) => Err(unsupported("dsl", "steps", "the recipe has no step: write a transformation or a model")),
    }
}

/// The one model, fusion of a residual model or join of the models of the groups
/// that ends the graph. Every node feeds a sink, so a single sink also proves that
/// no step is left out of the predictor.
fn terminal_model<'a>(graph: &'a GraphSpec, path: &str) -> Result<&'a NodeSpec> {
    let sources = graph
        .edges
        .iter()
        .map(|edge| &edge.source.node_id)
        .collect::<BTreeSet<_>>();
    let sinks = graph
        .nodes
        .iter()
        .filter(|node| !sources.contains(&node.id))
        .collect::<Vec<_>>();
    if let Some(node) = sinks.iter().find(|node| node.kind == NodeKind::YTransform) {
        return Err(refuse(
            path,
            "y_processing",
            format!(
                "no model follows `{}`; write a step on the target before the model that learns it",
                node.id
            ),
        ));
    }
    let unread = (sinks.iter()).find(|node| !crate::training::is_terminal_kind(node));
    if let Some(node) = unread.filter(|_| sinks.len() > 1) {
        return Err(refuse(
            path,
            "steps",
            format!(
                "no later step reads `{}`; put it before the step that must read it, or leave it out",
                node.id
            ),
        ));
    }
    // A residual model feeds no other model.
    let inner_residual = graph.nodes.iter().any(|node| {
        crate::training::residual_fusion_learner(node).is_some() && sources.contains(&node.id)
    });
    match sinks.as_slice() {
        [node] if crate::training::is_terminal_kind(node) && !inner_residual => Ok(node),
        _ if !has_model(graph) => Err(unsupported(
            path,
            "steps",
            "several pipelines without a model have no score to choose one: run each of them, as \
             `expand_recipe` gives them, or end the recipe with a model"
                .to_string(),
        )),
        _ => Err(unsupported(
            path,
            "steps",
            format!(
                "training needs exactly one terminal model; the pipeline ends in {}",
                sinks
                    .iter()
                    .map(|node| format!("`{}`", node.id))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )),
    }
}

/// Join the survivors as the branches of one flat operator generator. Their
/// terminal models are alternatives of the single logical output source.
fn join_survivors(
    survivors: Vec<(usize, PipelineDslSpec)>,
    written_models: &[usize],
    sweep: bool,
    registry: &ControllerRegistry,
    data: &TrainingDataFacts,
) -> Result<PipelineDslSpec> {
    let mut joined: Option<PipelineDslSpec> = None;
    let mut branches = Vec::with_capacity(survivors.len());
    for (index, (pipeline, mut survivor)) in survivors.into_iter().enumerate() {
        if !sweep {
            return Ok(survivor);
        }
        let path = format!("survivor[{index}]");
        let graph = compile_pipeline_dsl_with_controller_registry(&survivor, registry)?;
        let terminal = terminal_model(&graph, &path)?;
        // The fusion of a residual model comes from the step of its learner.
        let step = crate::training::residual_fusion_learner(terminal);
        let step = NodeId::new(step.unwrap_or(terminal.id.as_str()))?;
        let metadata = step_metadata_mut(&mut survivor.steps, &step)
            .ok_or_else(|| refuse(&path, "steps", "the terminal model is not a declared step"))?;
        metadata.insert("source_index".into(), serde_json::json!(0));
        if written_models.iter().any(|model| *model > 0) {
            let model = serde_json::json!(written_models[index]);
            metadata.insert(WRITTEN_MODEL_METADATA_KEY.into(), model);
        }
        mark_pipeline(&mut survivor.steps, index);
        branches.push(PipelineDslBranch {
            id: format!("survivor{index}"),
            selector: None,
            metadata: BTreeMap::from([(PIPELINE_MARK.to_string(), serde_json::json!(pipeline))]),
            steps: std::mem::take(&mut survivor.steps),
        });
        match &joined {
            Some(first) if first.split_invocation != survivor.split_invocation => {
                return Err(refuse(
                    &path,
                    "split",
                    "the choices give different folds, and scores on different validation rows do not compare: write the choice after the split, or one recipe for each choice",
                ))
            }
            Some(first) if first != &survivor => {
                return Err(refuse(
                    &path,
                    "generation",
                    "survivors differ outside their steps; the seed and policies cannot be generated",
                ))
            }
            Some(_) => {}
            None => joined = Some(survivor),
        }
    }
    let mut spec = joined.ok_or_else(|| invalid("the recipe has no survivor"))?;
    spec.metadata.insert(
        "by_source_source_order".into(),
        serde_json::json!([data.feature_set_id]),
    );
    spec.metadata.insert(
        TRAINING_TIE_BREAK_KEY.into(),
        serde_json::json!(TRAINING_TIE_BREAK_ORDINAL),
    );
    spec.steps = vec![PipelineDslStep::Generator(PipelineDslGeneratorStep {
        id: NodeId::new(SURVIVOR_GENERATOR_ID)?,
        mode: PipelineDslGeneratorMode::Or,
        branches,
        stages: Vec::new(),
        pick: None,
        arrange: None,
        then_pick: None,
        then_arrange: None,
        count: None,
        constraints: None,
        tail: Vec::new(),
        metadata: BTreeMap::new(),
    })];
    Ok(spec)
}

pub(super) fn step_metadata_mut<'a>(
    steps: &'a mut [PipelineDslStep],
    id: &NodeId,
) -> Option<&'a mut BTreeMap<String, serde_json::Value>> {
    steps.iter_mut().find_map(|step| match step {
        PipelineDslStep::Model(step) if &step.id == id => Some(&mut step.metadata),
        PipelineDslStep::MergeModel(step) if &step.id == id => Some(&mut step.metadata),
        PipelineDslStep::Merge(step) if &step.id == id => Some(&mut step.metadata),
        PipelineDslStep::Sequential(step) => step_metadata_mut(&mut step.steps, id),
        PipelineDslStep::Branch(step) => step
            .branches
            .iter_mut()
            .find_map(|branch| step_metadata_mut(&mut branch.steps, id)),
        _ => None,
    })
}

/// Keep related samples in one partition of every fold. Declared groups become
/// the split unit, so every sample needs one. Without groups, the origin rule
/// keeps units and origins together.
fn keep_blocks_together(policy: &mut LeakageUnitPolicy, relations: &Relations) {
    policy.forbid_origin_cross_fold = true;
    if relations
        .records
        .iter()
        .all(|record| record.group_id.is_none())
    {
        return;
    }
    if matches!(
        policy.split_unit,
        SplitUnit::Sample | SplitUnit::PhysicalSample
    ) {
        policy.split_unit = SplitUnit::Group;
    }
    policy.require_group_ids = true;
}

/// The campaign split: the DSL split, else the declared folds, else two folds that
/// alternate over the relations, the order that a split controller receives. The samples of one
/// group, unit or origin stay in one fold. With one model for each group of a branch, the two
/// folds alternate inside each of these groups, which so has training rows in both.
fn split_invocation(
    graph: &GraphSpec,
    declared: Option<&SplitInvocation>,
    policy: &LeakageUnitPolicy,
    dependent: bool,
    sample_ids: &[SampleId],
    data: &TrainingDataFacts,
) -> Result<SplitInvocation> {
    if let Some(split) = declared {
        let mut split = split.clone();
        if split.leakage_policy == LeakageUnitPolicy::default() {
            split.leakage_policy = policy.clone();
        } else if dependent {
            keep_blocks_together(&mut split.leakage_policy, &data.relations);
        }
        return Ok(split);
    }
    let (id, fold_set) = if !data.declared_folds.is_empty() {
        (
            "split:declared",
            declared_fold_set(sample_ids, dependent, data)?,
        )
    } else {
        let mut records = data.relations.records.iter().collect::<Vec<_>>();
        let columns = graph.nodes.iter().filter_map(|node| {
            let column = node.metadata.get(GROUP_MODELS_METADATA_KEY)?;
            column.as_str()
        });
        let columns = columns.collect::<BTreeSet<_>>();
        if !columns.is_empty() {
            records.sort_by_cached_key(|record| {
                let cell = |column: &&str| record.metadata.get(*column)?.cell_text();
                columns.iter().map(cell).collect::<Vec<_>>()
            });
        }
        let relation_order = records
            .iter()
            .map(|record| record.sample_id.clone())
            .collect::<Vec<_>>();
        let blocks = match dependent {
            true => data.relations.blocks()?,
            false => Default::default(),
        };
        let folds = alternating_folds(&relation_order, &blocks);
        (ALTERNATING_SPLIT_ID, folds?)
    };
    Ok(SplitInvocation {
        id: id.to_string(),
        controller_id: None,
        leakage_policy: policy.clone(),
        params: BTreeMap::from([("kind".to_string(), serde_json::json!("precomputed"))]),
        fold_set: Some(fold_set.into()),
        split_record: None,
        refit_scope: data.refit_scope,
    })
}

/// The declared folds must keep the rows of one sample or group together.
fn refuse_separated_blocks(
    folds: &[FoldAssignment],
    blocks: &BTreeMap<SampleId, GroupId>,
) -> Result<()> {
    let of = |rows: &[SampleId]| {
        let blocks = rows.iter().filter_map(|row| blocks.get(row));
        blocks.collect::<BTreeSet<_>>()
    };
    let mut separated = BTreeSet::new();
    for fold in folds {
        let (train, validation) = (of(&fold.train_sample_ids), of(&fold.validation_sample_ids));
        separated.extend(train.intersection(&validation).copied());
    }
    if separated.is_empty() {
        return Ok(());
    }
    let names = separated.iter().take(5).map(|name| format!("`{name}`"));
    let mut names = names.collect::<Vec<_>>().join(", ");
    if separated.len() > 5 {
        names += &format!(" and {} more", separated.len() - 5);
    }
    let all = blocks.values().collect::<BTreeSet<_>>().len();
    Err(refuse(
        "dsl",
        "split",
        format!(
            "the declared folds leak {} of {all} samples or groups across train/validation: {names}. Declare folds that keep the rows of each one together, or use a splitter such as KFold, which does",
            separated.len(),
        ),
    ))
}

fn declared_fold_set(
    sample_ids: &[SampleId],
    dependent: bool,
    data: &TrainingDataFacts,
) -> Result<FoldSet> {
    let select = |indices: &[usize]| {
        indices
            .iter()
            .map(|&index| {
                sample_ids.get(index).cloned().ok_or_else(|| {
                    invalid(format!(
                        "declared fold index {index} is outside the {} training samples",
                        sample_ids.len()
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()
    };
    let folds = data
        .declared_folds
        .iter()
        .enumerate()
        .map(|(index, fold)| {
            if fold.train.is_empty() {
                return Err(invalid(format!(
                    "declared fold {index} has no training samples"
                )));
            }
            let name = data.declared_fold_ids.get(index).cloned();
            let assignment = FoldAssignment {
                fold_id: name.map_or_else(|| FoldId::new(format!("fold:declared:{index}")), Ok)?,
                train_sample_ids: select(&fold.train)?,
                validation_sample_ids: select(&fold.validation)?,
                metadata: BTreeMap::new(),
            };
            Ok(assignment.of_repetition(fold.repetition))
        })
        .collect::<Result<Vec<_>>>()?;
    let sample_groups = if dependent {
        data.relations.split_blocks()?
    } else {
        BTreeMap::new()
    };
    refuse_separated_blocks(&folds, &sample_groups)?;
    let mut visits = data
        .declared_folds
        .iter()
        .flat_map(|fold| fold.validation.iter().copied())
        .collect::<Vec<_>>();
    visits.sort_unstable();
    // Folds that validate every sample once are a partition. Other lists, one
    // fold included, are resampled.
    let partition_mode = if visits.into_iter().eq(0..sample_ids.len()) {
        FoldPartitionMode::Partition
    } else {
        FoldPartitionMode::Resampled
    };
    Ok(FoldSet {
        id: "split:declared".to_string(),
        sample_ids: sample_ids.to_vec(),
        folds,
        sample_groups,
        partition_mode,
        train_exclusion: Default::default(),
        target_missing_sample_ids: Vec::new(),
    })
}

/// The lowering derives the id from the reference; fold ids repeat it.
fn name_campaign_split(split: &mut SplitInvocation, reference: &str) {
    if split.id == format!("split:{}", sanitize_generation_label(reference))
        || split.id == "split:compat"
    {
        split.id = CONTROLLER_SPLIT_ID.to_string();
    }
}

/// Resolve a split step to its registered controller and return its reference.
/// DAG-ML computes the fold set later, from the row indices that this
/// controller returns.
fn bind_split_controller(
    split: &mut SplitInvocation,
    registry: &ControllerRegistry,
) -> Result<serde_json::Value> {
    if let Some(controller) = &split.controller_id {
        return Ok(serde_json::json!(controller));
    }
    let reference = ["class", "ref", "type", "kind"]
        .into_iter()
        .find_map(|key| Some((key, split.params.get(key)?.as_str()?.to_string())));
    let Some((key, reference)) = reference else {
        return Err(refuse(
            "dsl",
            "split",
            "the split names no controller reference",
        ));
    };
    if reference == "compat_split_chain" {
        return Err(unsupported(
            "dsl",
            "split",
            "one splitter makes the folds of all the models. A recipe can have another one before it, which chooses the test rows: write both before the models, and no third one. To compare models on other folds, give one recipe for each splitter",
        ));
    }
    let node = NodeSpec {
        id: NodeId::new("split:campaign")?,
        kind: NodeKind::Split,
        operator: Some(serde_json::json!(reference)),
        params: BTreeMap::new(),
        ports: PortSchema {
            inputs: Vec::new(),
            outputs: Vec::new(),
        },
        metadata: BTreeMap::new(),
        seed_label: None,
    };
    let manifest = registry.resolve_for_node(&node).map_err(|_| {
        refuse(
            "dsl",
            "split",
            format!(
                "no registered splitter has the name `{reference}`. Without a library, write {}",
                FOLD_RULES.map(|rule| format!("`{rule}`")).join(", ")
            ),
        )
    })?;
    if let Some(id) = registered_reference(registry, &reference) {
        split.params.remove(key);
        bind_method_id(&mut split.params, id, "dsl.split")?;
    }
    split.controller_id = Some(manifest.controller_id);
    name_campaign_split(split, &reference);
    Ok(serde_json::json!(reference))
}

/// Data inputs that no edge feeds: they read the bound feature set.
fn raw_inputs<'a>(graph: &'a GraphSpec, node: &'a NodeSpec) -> impl Iterator<Item = &'a PortSpec> {
    node.ports.inputs.iter().filter(move |port| {
        port.kind == PortKind::Data
            && !graph
                .edges
                .iter()
                .any(|edge| edge.target.node_id == node.id && edge.target.port_name == port.name)
    })
}

fn raw_binding(
    node: &NodeSpec,
    port: &PortSpec,
    representation: &str,
    data: &TrainingDataFacts,
) -> Result<DataBinding> {
    Ok(serde_json::from_value(serde_json::json!({
        "node_id": node.id,
        "input_name": port.name,
        "request_id": format!("data:{}", data.feature_set_id),
        "schema_fingerprint": data.envelope.schema_fingerprint,
        "plan_fingerprint": data.envelope.plan_fingerprint,
        "relation_fingerprint": data.envelope.relation_fingerprint,
        "output_representation": port.representation.as_deref().unwrap_or(representation),
        "feature_set_id": data.feature_set_id,
        "source_ids": data.source_ids,
        "require_relations": true,
        "view_policy": {
            "fit_partition": "fold_train",
            "predict_partition": "fold_validation",
            "include_augmented_train": data.copied_rows,
            "include_augmented_validation": false,
            "include_excluded": false,
            "require_sample_ids": true,
            // An attested test cohort is predicted by the refitted model only.
            "include_refit_test_view": data.envelope.predict_cohort.is_some()
        },
        "metadata": {}
    }))?)
}

fn feature_namespace(data: &TrainingDataFacts) -> &str {
    match data.source_ids.as_slice() {
        [source] => source,
        _ => &data.feature_set_id,
    }
}

/// Fit on fold-train samples and predict fold-validation samples.
fn default_shape_plan(
    node_id: &NodeId,
    aggregation: &AggregationPolicy,
) -> Result<DataModelShapePlan> {
    Ok(serde_json::from_value(serde_json::json!({
        "node_id": node_id,
        "input_granularity": "sample",
        "target_granularity": "sample",
        "fit_rows": "fold_train",
        "predict_rows": "fold_validation",
        "target_space": "raw",
        "aggregation_policy": aggregation,
        "augmentation_policy": {
            "sample_scope": "train_only", "feature_scope": "train_only",
            "require_origin_id": true, "inherit_group": true, "inherit_target": true
        },
        "selection_policy": {
            "scope": "none", "store_masks": true, "allow_schema_mismatch_on_join": false
        }
    }))?)
}

/// The metric of a recipe that names none. The errors of several targets have several units: each
/// one is divided by the standard deviation of its target.
pub(super) fn default_metric(data: &TrainingDataFacts) -> SelectionMetric {
    let metric = match data.task {
        TrainingTask::Classification => RegressionMetricKind::BalancedAccuracy,
        TrainingTask::Regression if data.targets.len() > 1 => RegressionMetricKind::RmseScaled,
        TrainingTask::Regression => RegressionMetricKind::Rmse,
    };
    named_metric(metric).expect("a default metric has a direction")
}

fn named_metric(metric: RegressionMetricKind) -> Option<SelectionMetric> {
    Some(SelectionMetric {
        name: metric.name().into(),
        objective: metric.objective()?,
    })
}

/// The metric of the merges that name none, when the run ranks by `metric`. No merge reads a
/// metric of the host. A merge chooses inside each fold, where the scales of the run would say
/// something of the rows that the fold leaves out: the errors stay as they are.
fn metric_of_stacks(metric: &SelectionMetric) -> Option<RegressionMetricKind> {
    match RegressionMetricKind::from_name(&metric.name)? {
        RegressionMetricKind::RmseScaled => Some(RegressionMetricKind::Rmse),
        metric => Some(metric),
    }
}

/// The metric of this crate with this name, or nothing when the crate does not know it.
pub(super) fn known_metric(path: &str, name: &str) -> Result<Option<RegressionMetricKind>> {
    let refused = |detail: String| Err(refuse(path, "metric", detail));
    match crate::metrics::describe_score_metric(name) {
        Some(known) if known.objective.is_none() => refused(format!(
            "`{name}` has no best direction, so it cannot select a model"
        )),
        Some(known) => match known.native_selection {
            None => refused(format!("`{name}` is a score of a report; write `rmse`")),
            metric => Ok(metric),
        },
        None if IntervalMetric::named(name).is_some() => refused(format!(
            "`{name}` measures intervals, which only the trials of `tuning` have, with rows that calibrate them"
        )),
        None => Ok(None),
    }
}

/// The refusal of a name that no metric of this crate has.
pub(super) fn unknown_metric(path: &str, name: &str, advice: &str) -> DagMlError {
    let names = RegressionMetricKind::ALL.into_iter();
    let names = names.filter(|metric| metric.objective().is_some());
    let names = names.map(RegressionMetricKind::name).collect::<Vec<_>>();
    let detail = format!(
        "unknown metric `{name}`; the metrics are {}{advice}",
        names.join(", ")
    );
    refuse(path, "metric", detail)
}

/// The metric `name`, or the default one, with its objective under `key`. A metric of the host
/// says its direction.
pub(super) fn read_metric(
    path: &str,
    key: &str,
    written: Option<&DslMetric>,
    objective: Option<MetricObjective>,
    default: &SelectionMetric,
) -> Result<SelectionMetric> {
    let metric = match written.map(|metric| (metric, metric.name())) {
        None => default.clone(),
        Some((written, name)) => match (known_metric(path, name)?, objective) {
            (Some(_), _) if matches!(written, DslMetric::Host(_)) => {
                let detail =
                    format!("the metric `{name}` already exists: give yours another `name`");
                return Err(refuse(path, "metric", detail));
            }
            (Some(known), _) => named_metric(known).expect("checked above"),
            (None, Some(objective)) => SelectionMetric {
                name: name.into(),
                objective,
            },
            (None, None) => {
                let advice =
                    ". For a metric of yours, write `direction` too: `minimize` or `maximize`";
                return Err(unknown_metric(path, name, advice));
            }
        },
    };
    if objective.is_some_and(|objective| objective != metric.objective) {
        let detail = format!("`{}` has the opposite objective", metric.name);
        return Err(refuse(path, key, detail));
    }
    Ok(metric)
}

/// The metric that `selection` and `tuning` name, or the default one.
fn ranking_metric(recipe: &DslTrainingRecipe, default: SelectionMetric) -> Result<SelectionMetric> {
    let selection = recipe.selection.as_ref().map(|selection| {
        let name = Some(&selection.metric);
        read_metric(
            "selection",
            "objective",
            name,
            selection.objective,
            &default,
        )
    });
    let selection = selection.transpose()?;
    let default = selection.clone().unwrap_or(default);
    let criteria = recipe.refit.criteria()?;
    let Some(tuning) = &recipe.tuning else {
        return Ok(default);
    };
    if criteria.len() > 1 || criteria.iter().any(|one| *one != RefitCriterion::best(1)) {
        let detail = "`tuning` gives one pipeline, its winner; write `refit: true`";
        return Err(refuse("refit", "top_k", detail));
    }
    if tuning.intervals().is_some() {
        // The intervals choose the trial. The rows of the results have the metric of the task.
        return Ok(default);
    }
    let name = tuning.metric.as_ref();
    let metric = read_metric("tuning", "direction", name, tuning.direction, &default)?;
    if selection.is_some_and(|other| other != metric) {
        let detail = "`selection` and `tuning` name two ranking metrics";
        return Err(refuse("tuning", "metric", detail));
    }
    Ok(metric)
}

fn training_options(
    (recipe, metric): (&DslTrainingRecipe, &SelectionMetric),
    data: &TrainingDataFacts,
    (output_node, output_port): &(NodeId, String),
    output_id: &str,
    seed: u64,
    aggregation: &AggregationPolicy,
) -> Result<crate::training::TrainingOptions> {
    let prediction_kind = match data.task {
        TrainingTask::Regression => "regression_point",
        TrainingTask::Classification => "class_label",
    };
    let targets = &data.targets;
    let refit = recipe.refit.refits();
    Ok(serde_json::from_value(serde_json::json!({
        "refit": refit,
        "refit_strategy": refit.then_some("refit_one"),
        "seed": seed,
        "selection": {
            "id": format!("selection:{}", metric.name),
            "metric": metric,
            "required_metric_level": aggregation.selection_metric_level,
            "require_finite": true,
            "evaluation_scope": "oof"
        },
        "selection_output_id": output_id,
        "outputs": [{
            "output_id": output_id,
            "node_id": output_node,
            "port_name": output_port,
            "prediction_level": "sample",
            "unit_level": "physical_sample",
            "prediction_kind": prediction_kind,
            "target_names": targets.iter().map(|target| &target.name).collect::<Vec<_>>(),
            "target_units": targets.iter().map(|target| &target.unit).collect::<Vec<_>>(),
            "class_labels": targets.iter().map(|target| &target.class_labels).collect::<Vec<_>>(),
            "output_order": "target_order",
            "target_space": "raw"
        }],
        "scheduler": {"kind": "sequential", "backend": null, "workers": 1},
        "resources": {
            "cpu_threads": 1, "memory_bytes": null, "gpu_devices": [], "wall_time_ms": null
        },
        "artifacts": {
            "cv_artifacts": "discard",
            "prediction_caches": "retain",
            "fitted_artifacts": "portable_required"
        }
    }))?)
}

/// The id of a campaign or of a plan of a recipe, without the digest of the data at its end.
pub(crate) fn id_without_data(id: &str) -> &str {
    let suffix = id.split_once(":dsl:").map(|(_, suffix)| suffix);
    let digests = suffix.and_then(|suffix| suffix.split_once('.'));
    match digests {
        Some((recipe, data)) if recipe.len() == 32 && data.len() == 32 => &id[..id.len() - 33],
        _ => id,
    }
}
