//! Pipeline DSL: parse, validate, and compile the declarative pipeline spec
//! into a [`GraphSpec`] / [`CompiledPipelineDsl`].
//!
//! Split from the former monolithic `dsl.rs` into cohesive submodules (pure
//! refactor — code moved verbatim). `mod.rs` owns the shared imports and
//! re-exports the full DSL surface so `pub use dsl::*` in `lib.rs` resolves
//! identically. Submodules pull every shared name in through `use super::*`.

pub(crate) use std::collections::{BTreeMap, BTreeSet};

pub(crate) use serde::{de::DeserializeOwned, Deserialize, Serialize};

pub(crate) use crate::controller::ControllerRegistry;
pub(crate) use crate::data::{
    BranchViewMode, BranchViewPlan, DataBinding, DataViewSelector, ModelInputPortSpec,
    ModelInputSpec,
};
pub(crate) use crate::error::{CompatDslRefusal, CompatDslRefusalReason, DagMlError, Result};
pub(crate) use crate::fold::NestedCvSpec;
pub(crate) use crate::generation::{
    generation_spec_fingerprint, ChoiceRef, GenerationChoice, GenerationConstraints,
    GenerationDimension, GenerationParamOverride, GenerationSpec, GenerationStrategy,
    OperatorVariantModel,
};
pub(crate) use crate::graph::{
    EdgeContract, EdgeSpec, GraphInterface, GraphSpec, NodeKind, NodeSpec, PortCardinality,
    PortKind, PortRef, PortSchema, PortSpec,
};
pub(crate) use crate::ids::NodeId;
pub(crate) use crate::plan::{CampaignSpec, SplitInvocation};
pub(crate) use crate::policy::{
    AggregationPolicy, AugmentationPolicy, DataModelShapePlan, FeatureSelectionPolicy, FitBoundary,
    Granularity, LeakageUnitPolicy,
};
pub(crate) use crate::relation::EntityUnitLevel;

mod alias;
mod chart_steps;
mod compat;
mod compat_augmentation;
mod compat_branch;
mod compat_exclude;
mod compat_helpers;
mod compat_residual;
mod compiler;
mod dataset_rows;
mod dataset_rules;
mod declared_validation;
mod fanout;
pub(crate) mod finetune;
mod first_steps;
mod generation;
mod group_choices;
pub(crate) mod host_changes;
mod host_metric;
mod host_steps;
mod keywords;
mod listed_folds;
mod missing_values;
mod named_operators;
mod refit_params;
mod shared_steps;
mod source_chains;
mod source_presence;
mod split_groups;
mod split_steps;
mod step_text;
mod trained_recipe;
mod training_finals;
mod training_params;
mod training_refit;
mod training_request;
mod training_stack;
mod training_task;
mod tuning;
mod tuning_names;
mod tuning_steps;
mod tuning_values;
mod types;
mod unplaced_rows;
mod unpredicted_rows;
mod variant_changes;
mod written_steps;

// `types`, `compiler`, and `fanout` carry the public DSL surface (the
// `PipelineDsl*` types, the `compile_*`/`parse_*`/`lower_*`/`resolve_*` entry
// points, `fan_out_data_aware_branches`, and the schema/metadata constants) and
// are re-exported publicly so `pub use dsl::*` in `lib.rs` resolves identically.
pub use chart_steps::{
    DslChartColor, DslChartOptions, DslChartPlace, DslChartRenderer, DslChartRows, DslChartStep,
};
pub use compat_augmentation::*;
pub use compat_branch::{ROW_MARK_FLAGGED, ROW_MARK_KEPT};
pub use compat_exclude::*;
pub use compat_helpers::repetition_step;
pub use compiler::*;
pub use dataset_rows::{inner_folds_warning, DslDatasetRows, HeldOutRows, TEST_SPLIT_UNUSED};
pub use dataset_rules::DslDatasetRule;
pub use declared_validation::{DeclaredValidation, ValidationChoice, ValidationRows};
pub use fanout::*;
pub use finetune::DslFinetuneOptions;
pub use first_steps::take_first_steps;
pub use host_metric::{DslHostMetric, DslMetric};
pub use host_steps::{
    reads_predictions, stack_merge, DslExcludeStep, DslHostNeeds, DslTransferStep,
};
pub use keywords::{recipe_keywords, RecipeKeyword};
pub use listed_folds::DslListedFolds;
pub use missing_values::{missing_value_fill, FILL_MISSING_PARAM};
pub use named_operators::for_each_named_operator;
pub use source_chains::{
    sources_read, DSL_SOURCES_METADATA_KEY, DSL_STACK_METADATA_KEY, DSL_VIEWS_METADATA_KEY,
    OPERATOR_SOURCES_PARAM,
};
pub use split_groups::{GroupValue, GroupValues, GROUP_VALUES_PARAM};
pub use split_steps::SPLIT_STEPS_PARAM;
pub use step_text::step_text;
pub use training_refit::{DslRankedRefit, DslRefit};
pub use training_request::*;
pub(crate) use training_stack::refuse_unstackable_folds;
pub use training_task::{RecipeTask, TargetReading, TARGET_UNITS_LEFT_OUT};
pub use tuning::*;
pub use tuning_names::DslStepNames;
pub use types::*;
pub use unplaced_rows::{MetadataBranch, UnplacedRows};
pub use variant_changes::{step_words, variant_changes};
pub use written_steps::DslNodeSteps;

// The operator-variant content-fingerprint contract (Phase 5) is part of the PUBLIC surface so the
// dag-ml-py binding can expose the SAME canonicalization to the nirs4all host (one codepath, two
// callers — host label byte-identical to the report label by construction).
pub use generation::{
    operator_variant_canonical_value, operator_variant_label,
    operator_variant_label_from_steps_json,
};

// `alias`, `compat`, `compat_helpers`, and `generation` hold only crate-internal
// helpers; re-export them crate-wide so sibling submodules resolve them through
// `use super::*` without widening the public surface.
pub(crate) use alias::*;
pub(crate) use compat::*;
pub(crate) use compat_branch::*;
pub(crate) use compat_helpers::*;
#[cfg(test)]
pub(crate) use compat_residual::RESIDUAL_KEYS;
pub(crate) use finetune::{refusal_detail, refuse_finetune};
pub(crate) use generation::*;
pub(crate) use missing_values::*;
pub use refit_params::refit_params;
pub(crate) use refit_params::*;
pub(crate) use training_request::{id_without_data, refuse};
pub(crate) use unpredicted_rows::UnpredictedRows;
pub use unpredicted_rows::UNPREDICTED_ROWS;

#[cfg(test)]
mod compat_strict_tests;
#[cfg(test)]
mod named_nd_tests;

#[cfg(test)]
mod tests;
