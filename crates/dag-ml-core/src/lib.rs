//! Core contracts for the DAG-ML control engine.
//!
//! This crate intentionally contains no host-runtime dependency and no heavy
//! data buffers. It validates control structures and leakage-sensitive
//! prediction flows that every binding must preserve.

pub mod aggregation;
pub mod artifact_facets;
pub mod bundle;
pub mod campaign;
pub mod canonical;
pub mod chain_effect;
pub mod class_vocabulary;
pub mod columns;
pub mod common_rows;
pub use class_vocabulary::{
    classification_training_scopes, operator_classification, validate_class_vocabulary_plan,
    validate_classification_block, ClassVocabulary,
};
pub mod conformal;
pub mod conformal_runtime;
pub mod controller;
pub mod controller_adapter;
pub mod controller_registry;
pub mod criteria;
pub mod cv_refit;
pub mod data;
pub mod dsl;
pub mod error;
pub mod estimator_role;
pub use estimator_role::{EstimatorRole, ESTIMATOR_METHOD_PARAM};
pub mod fold;
pub mod fold_hpo;
mod fold_rules;
pub use fold_rules::{set_sample_classes, split_reads_classes, FOLD_RULES_CONTROLLER};
pub mod generation;
pub mod graph;
pub mod hpo;
pub mod ids;
pub mod implementation_registry;
pub mod initial_refit;
pub mod metric_provider;
pub mod metrics;
pub mod nested_selection;
pub mod observability;
#[cfg(feature = "onnx-linear")]
pub mod onnx_linear;
#[cfg(feature = "onnx-linear")]
pub mod onnx_neural;
pub mod oof;
pub mod phase;
pub mod plan;
pub mod policy;
pub mod provenance;
mod python_torch_profile;
pub mod relation;
pub mod replay;
pub mod residual;
pub mod rng;
pub mod runtime;
pub mod selection;
pub mod source_alignment;
pub mod split;
pub mod staged_selection;
pub mod standalone_prediction;
pub mod target_domain;
pub mod terminal_prediction;
pub mod terminal_procedure;
pub mod training;
pub mod training_runtime;
mod training_units;
pub mod watching;
pub mod without_samples;

pub use aggregation::*;
pub use artifact_facets::*;
pub use bundle::*;
pub use campaign::*;
pub use canonical::*;
pub use chain_effect::*;
pub use columns::*;
pub use common_rows::*;
pub use conformal::*;
pub use conformal_runtime::*;
pub use controller::*;
pub use controller_adapter::*;
pub use controller_registry::*;
pub use criteria::*;
pub use data::*;
pub use dsl::*;
pub use error::{
    CompatDslRefusal, CompatDslRefusalReason, DagMlError, DagMlErrorDescriptor, Result,
    TargetMissingRefusal, TargetMissingReport, TrainingRecipeRefusal,
};
pub use fold::*;
pub use generation::*;
pub use graph::*;
pub use hpo::*;
pub use ids::*;
pub use implementation_registry::*;
pub use initial_refit::*;
pub use metric_provider::*;
pub use metrics::*;
pub use nested_selection::*;
pub use observability::*;
pub use oof::*;
pub use phase::*;
pub use plan::*;
pub use policy::*;
pub use provenance::*;
pub use relation::*;
pub use replay::*;
pub use residual::*;
pub use rng::*;
pub use runtime::*;
pub use selection::*;
pub use source_alignment::*;
pub use split::*;
pub use staged_selection::*;
pub use target_domain::*;
pub use terminal_prediction::*;
pub use terminal_procedure::*;
pub use training::*;
pub use training_runtime::*;
pub use watching::*;
pub use without_samples::HostRecord;

pub use fold_hpo::*;

mod state_bytes;
pub(crate) use dag_ml_data_core::stable_json;
pub use dag_ml_data_core::{
    stable_json::to_vec as stable_json_bytes, Matrix, NameList, Numbers, Shared,
};
pub use state_bytes::{without_states, FittedStates, StateBytes, StatesBeside};

pub mod public_robustness;
