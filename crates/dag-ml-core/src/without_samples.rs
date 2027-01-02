//! A fitted model without the samples that trained it: the form of a model in a file.
//!
//! A fit holds its folds, the rows that each step learned from, and the identities and the
//! targets of its training rows. None of them predicts, explains or trains again. This form has
//! the recipe, the fitted states, the outputs and the scores, and says itself that it has no
//! samples: a fit never starts from its plan, and nothing can take it for a model that learned
//! from no sample.
use serde::Deserialize;
use serde_json::Value;

use crate::bundle::ExecutionBundle;
use crate::dsl::{DslTrainingRecipe, DSL_SURVIVORS_METADATA_KEY, DSL_TRAINING_RECIPE_METADATA_KEY};
use crate::error::{DagMlError, Result};
use crate::fold::FoldSet;
use crate::plan::{CampaignSpec, ExecutionPlan};
use crate::runtime::{nodes_kept_by_fold, nodes_with_fold_models, HOST_HPO_SELECTION_METADATA_KEY};
use crate::training::TrainingDataIdentity;
use crate::Shared;

/// The campaign metadata of a plan without samples: what its recipe lost with them, in words.
const WITHOUT_SAMPLES_METADATA_KEY: &str = "without_samples";

/// What a host says of a model that loses its samples.
#[derive(Clone, Copy, Default)]
pub struct HostRecord<'a> {
    /// The entries that the host wrote in the campaign metadata and that name no sample. The
    /// others go.
    pub metadata_keys: &'a [&'a str],
    /// The recipe for a new training, and what it lost. Without one, DAG-ML takes the recipe of
    /// the plan through [`DslTrainingRecipe::without_samples`].
    pub recipe: Option<(&'a DslTrainingRecipe, &'a [String])>,
}

impl CampaignSpec {
    /// Whether the plan lost its samples. Only a prediction or an explanation reads it.
    pub fn is_without_samples(&self) -> bool {
        self.metadata.contains_key(WITHOUT_SAMPLES_METADATA_KEY)
    }

    /// What the recipe lost with the samples. A new training tells it.
    pub fn left_out_with_samples(&self) -> Vec<String> {
        let notes = self.metadata.get(WITHOUT_SAMPLES_METADATA_KEY);
        let notes = notes.and_then(Value::as_array).into_iter().flatten();
        notes
            .filter_map(|note| Some(note.as_str()?.to_owned()))
            .collect()
    }
}

impl DslTrainingRecipe {
    /// The recipe without the samples that it names, and what left it, in words. Folds that are
    /// numbers of rows, or a file, name no sample here and stay.
    pub fn without_samples(self) -> Result<(Self, Vec<String>)> {
        let mut notes = Vec::new();
        let calibrated = self
            .tuning
            .as_ref()
            .map_or(0, |one| one.calibration_sample_ids.len());
        let (mut recipe, scored) = self.for_other_rows();
        if scored > 0 {
            notes.push(format!(
                "the {scored} samples that scored the trials of the search are not in the file of the model: a new training scores the trials on folds of its own data"
            ));
        }
        if calibrated > 0 {
            notes.push(format!(
                "the {calibrated} samples that calibrated the trials of the search are not in the file of the model: run the recipe with the `calibration_data` of the new data"
            ));
        }
        let mut dsl = serde_json::to_value(&recipe.dsl)?;
        if leave_out_folds(&mut dsl) {
            recipe.dsl = serde_json::from_value(dsl)?;
            notes.push("the recipe names the samples of its folds, and the file of the model does not have them: a new training makes folds of its own data".into());
        }
        Ok((recipe, notes))
    }
}

/// Take the folds by sample names out of a recipe. A splitter that computes its folds stays.
fn leave_out_folds(dsl: &mut Value) -> bool {
    const SPLITS: [&str; 2] = ["split", "split_invocation"];
    let fields = match dsl {
        Value::Array(steps) => {
            // Every step is read, also after the first one with folds.
            let with_folds = steps
                .iter_mut()
                .filter_map(|step| leave_out_folds(step).then_some(()));
            return with_folds.count() > 0;
        }
        Value::Object(fields) => fields,
        _ => return false,
    };
    let mut found = false;
    for key in SPLITS {
        let Some(split) = fields.get_mut(key) else {
            continue;
        };
        let inside = split.as_object_mut().and_then(|split| {
            split.shift_remove("split_record");
            split.shift_remove("fold_set")
        });
        let mut names = ["controller_id", "class"].iter();
        let computed = split.is_string() || names.any(|name| split.get(name).is_some());
        let beside = fields.shift_remove("fold_set");
        if inside.or(beside).is_none() {
            continue;
        }
        found = true;
        if !computed && !fields.contains_key("controller_id") {
            fields.shift_remove(key);
            // An empty step keeps the place of the others.
            if fields
                .keys()
                .all(|name| ["id", "name", "params", "leakage_policy"].contains(&name.as_str()))
            {
                *dsl = Value::Null;
                return true;
            }
            break;
        }
    }
    let Value::Object(fields) = dsl else {
        return found;
    };
    fields
        .values_mut()
        .fold(found, |found, value| leave_out_folds(value) || found)
}

/// The plan and the bundle of a fit without its samples, with the fingerprints of what they hold.
pub(crate) fn without_samples(
    plan: &ExecutionPlan,
    bundle: Option<&ExecutionBundle>,
    host: HostRecord<'_>,
) -> Result<(ExecutionPlan, Option<ExecutionBundle>)> {
    let mut plan = plan.clone();
    let mut bundle = bundle.cloned();
    if let Some(bundle) = &mut bundle {
        leave_out_evidence(bundle);
    }
    plan.campaign.metadata = campaign_metadata(&plan.campaign, host)?;
    plan.campaign.split_invocation = None;
    // The models of the folds still need their names.
    let by_fold = !match &bundle {
        Some(bundle) => nodes_with_fold_models(&plan, bundle)?,
        None => nodes_kept_by_fold(&plan)?,
    }
    .is_empty();
    plan.fold_set = plan.fold_set.take().filter(|_| by_fold).map(names_of_folds);
    leave_out_training_rows(&mut plan);
    plan.id = crate::dsl::id_without_data(&plan.id).into();
    plan.campaign.id = crate::dsl::id_without_data(&plan.campaign.id).into();
    let none = digest_of_no_rows()?;
    let of_nodes = plan.node_plans.values_mut();
    let of_nodes = of_nodes.flat_map(|node| &mut node.data_bindings);
    let bindings = plan.campaign.data_bindings.values_mut().flatten();
    let requirements = bundle.iter_mut().flat_map(|one| &mut one.data_requirements);
    let bound = bindings.chain(of_nodes);
    let bound = bound.map(|one| &mut one.relation_fingerprint);
    let bound = bound.chain(requirements.map(|one| &mut one.relation_fingerprint));
    bound.flatten().for_each(|digest| digest.clone_from(&none));
    crate::replay::sign_plan(&mut plan)?;
    if let Some(bundle) = &mut bundle {
        bundle.plan_id.clone_from(&plan.id);
        if let Some(scores) = &mut bundle.scores {
            scores.plan_id.clone_from(&plan.id);
        }
        crate::replay::bind_bundle(bundle, &plan)?;
    }
    Ok((plan, bundle))
}

/// The digest of the rows that a model without samples has. Those of the training rows and of their
/// values would confirm a guess of them.
pub(crate) fn digest_of_no_rows() -> Result<String> {
    crate::stable_json_fingerprint(&[(); 0])
}

/// The data of a model without samples: their schema and their plan.
pub(crate) fn leave_out_content(identities: &mut [TrainingDataIdentity]) -> Result<()> {
    let none = digest_of_no_rows()?;
    for one in identities {
        one.relation_fingerprint.clone_from(&none);
        one.data_content_fingerprint.clone_from(&none);
        one.target_content_fingerprint.clone_from(&none);
        one.identity_fingerprint = one.compute_fingerprint()?;
    }
    Ok(())
}

/// A plan without samples has the names of its folds only when the bundle has their models.
pub(crate) fn leave_out_unread_folds(
    plan: &mut ExecutionPlan,
    bundle: &mut ExecutionBundle,
) -> Result<()> {
    if !plan.campaign.is_without_samples() || !nodes_with_fold_models(plan, bundle)?.is_empty() {
        return Ok(());
    }
    plan.fold_set = None;
    crate::replay::sign_plan(plan)?;
    crate::replay::bind_bundle(bundle, plan)
}

fn names_of_folds(folds: Shared<FoldSet>) -> Shared<FoldSet> {
    let mut folds = folds.into_value();
    folds.sample_ids.clear();
    folds.sample_groups.clear();
    folds.target_missing_sample_ids.clear();
    for fold in &mut folds.folds {
        fold.train_sample_ids.clear();
        fold.validation_sample_ids.clear();
        fold.metadata.clear();
    }
    folds.into()
}

/// The out-of-fold predictions, the trials and the errors of the run: an error can name a sample.
fn leave_out_evidence(bundle: &mut ExecutionBundle) {
    bundle.native_hpo_resume_state = None;
    bundle.native_fold_hpo_state = None;
    bundle.prediction_requirements.clear();
    bundle.prediction_caches.clear();
    for artifact in &mut bundle.refit_artifacts {
        artifact.prediction_requirement_keys.clear();
    }
    for key in [
        "native_hpo_resumed_from_package_fingerprint",
        "oof_cache_namespace_seed",
    ] {
        bundle.metadata.remove(key);
    }
    let selected = bundle.selected_variant_id.clone();
    if let Some(scores) = &mut bundle.scores {
        scores.failed_variants.clear();
        scores
            .reports
            .retain(|report| report.variant_id.is_none() || report.variant_id == selected);
    }
}

fn campaign_metadata(
    campaign: &CampaignSpec,
    host: HostRecord<'_>,
) -> Result<std::collections::BTreeMap<String, Value>> {
    let old = &campaign.metadata;
    let own = [DSL_SURVIVORS_METADATA_KEY, HOST_HPO_SELECTION_METADATA_KEY];
    let keys = own.iter().chain(host.metadata_keys);
    let kept = keys.filter_map(|key| Some(((*key).to_owned(), old.get(*key)?.clone())));
    let mut metadata = kept.collect::<std::collections::BTreeMap<_, _>>();
    if let Some(Value::Object(survivors)) = metadata.get_mut(DSL_SURVIVORS_METADATA_KEY) {
        // They are sentences about the data of the run.
        survivors.shift_remove("warnings");
    }
    let mut notes = Vec::new();
    let recipe = match host.recipe {
        Some((recipe, told)) => {
            notes.extend_from_slice(told);
            Some(recipe.signed_value()?)
        }
        None => match old.get(DSL_TRAINING_RECIPE_METADATA_KEY) {
            Some(recipe) => {
                let (recipe, told) = DslTrainingRecipe::deserialize(recipe)?.without_samples()?;
                notes = told;
                Some(recipe.signed_value()?)
            }
            None => None,
        },
    };
    metadata.extend(recipe.map(|recipe| (DSL_TRAINING_RECIPE_METADATA_KEY.to_owned(), recipe)));
    metadata.insert(WITHOUT_SAMPLES_METADATA_KEY.into(), notes.into());
    Ok(metadata)
}

/// The signed entries of the graph that describe the training row by row keep their names of
/// sources, targets and classes, which a prediction reads, and lose their rows.
fn leave_out_training_rows(plan: &mut ExecutionPlan) {
    const ROWS: [(&str, &[&str]); 3] = [
        (
            "experimental_unit",
            &["sample_ids", "independent_unit_ids", "target_values"],
        ),
        (
            "prediction_availability",
            &["sample_ids", "target_validity_masks", "sample_labels"],
        ),
        ("classification_targets", &["sample_labels"]),
    ];
    let empty = |value: &mut Value| match value {
        Value::Array(rows) => rows.clear(),
        Value::Object(rows) => rows.clear(),
        _ => {}
    };
    let metadata = &mut plan.graph_plan.graph.metadata;
    // The choices of a run over operators, with a copy of the training targets.
    metadata.remove("training_operator_source_dsl");
    for (entry, keys) in ROWS {
        let Some(entry) = metadata.get_mut(entry) else {
            continue;
        };
        for key in keys {
            entry.get_mut(key).into_iter().for_each(empty);
        }
        let sources = entry
            .get_mut("source_presence")
            .and_then(Value::as_object_mut);
        sources
            .into_iter()
            .flat_map(|sources| sources.values_mut())
            .for_each(empty);
    }
}

/// The refusal of a question about the samples of a model that has none.
pub(crate) fn no_samples(question: &str) -> DagMlError {
    DagMlError::RuntimeValidation(format!(
        "{question}: the file of a model does not name the samples that trained it. Use the results of the run, which have them, or give their names"
    ))
}
