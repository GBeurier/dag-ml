//! nirs4all-compat lowering: the `CompatDslLowerer` that turns nirs4all JSON
//! pipelines into a canonical [`PipelineDslSpec`].

use super::training_params::read_fit_options;
use super::written_steps::mark_written;
use super::*;
use crate::observability::emit_compat_dsl_warning;
use crate::runtime::TEST_AGGREGATION;

/// The action of a `feature_augmentation`, in the metadata of its step.
pub(super) const FEATURE_AUGMENTATION_ACTION: &str = "dsl_feature_augmentation";

#[derive(Clone, Debug, Default)]
pub(crate) struct CompatGenerationAttachment {
    variants: Vec<PipelineDslVariantChoice>,
    param_generators: Vec<PipelineDslParamGenerator>,
    /// Keys of the declaring object read by this attachment; empty once the attachment moves to
    /// the following step.
    consumed_keys: Vec<&'static str>,
}
/// Root keys read by [`CompatDslLowerer::lower_root`] besides the step list.
/// `name` is a label.
pub(crate) const COMPAT_ROOT_KEYS: [&str; 19] = [
    "pipeline",
    "steps",
    "name",
    "id",
    "metadata",
    "input",
    "output",
    "generation_strategy",
    "max_variants",
    "generation_dimensions",
    "generation_constraints",
    "campaign_id",
    "root_seed",
    "leakage_policy",
    "aggregation_policy",
    "split_invocation",
    "campaign_metadata",
    "data_bindings",
    "inner_cv",
];
#[derive(Clone, Default)]
pub(crate) struct CompatDslLowerer {
    node_counter: usize,
    generator_counter: usize,
    /// Steps of `sample_augmentation` read so far.
    pub(super) augmentation_counter: usize,
    pub(super) root_seed: u64,
    split_invocation: Option<SplitInvocation>,
    metadata: BTreeMap<String, serde_json::Value>,
    /// Named branches keep their written order instead of the order of their names.
    written_branch_order: bool,
    /// Each operator and join is marked with the place of its step.
    places: bool,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CompatPlainOperatorKind {
    Transform,
    Model,
    Tuner,
    Split,
    Chart,
}
impl CompatDslLowerer {
    pub(crate) fn in_written_branch_order() -> Self {
        Self {
            written_branch_order: true,
            ..Self::default()
        }
    }

    pub(crate) fn with_places() -> Self {
        Self {
            places: true,
            ..Self::in_written_branch_order()
        }
    }

    /// Mark steps of the recipe itself with their place, when they have no mark.
    pub(super) fn mark(&self, steps: &mut [PipelineDslStep], path: &str, at: usize) {
        if self.places && path == "pipeline" {
            mark_written(steps, at);
        }
    }

    pub(crate) fn lower_root(mut self, value: &serde_json::Value) -> Result<PipelineDslSpec> {
        let root = value.as_object();
        let pipeline = match value {
            serde_json::Value::Array(_) => value,
            serde_json::Value::Object(object) => {
                let consumed: &[&str] = if object.contains_key("pipeline") {
                    &COMPAT_ROOT_KEYS[..1]
                } else {
                    &COMPAT_ROOT_KEYS[1..2]
                };
                let root_keys = [consumed, &COMPAT_ROOT_KEYS[2..]].concat();
                warn_unread_keys(object, &root_keys, "$", "pipeline root")?;
                object
                    .get("pipeline")
                    .or_else(|| object.get("steps"))
                    .ok_or_else(|| {
                        DagMlError::GraphValidation(
                            "nirs4all-compatible pipeline DSL must be a JSON array or an object with `pipeline`/`steps`".to_string(),
                        )
                    })?
            }
            _ => {
                return Err(DagMlError::GraphValidation(
                    "nirs4all-compatible pipeline DSL must be a JSON array or object".to_string(),
                ));
            }
        };
        let pipeline = pipeline.as_array().ok_or_else(|| {
            DagMlError::GraphValidation(
                "nirs4all-compatible pipeline field must be an array".to_string(),
            )
        })?;
        let root_seed = optional_root_field(root, "root_seed")?;
        self.root_seed = root_seed.unwrap_or(training_request::DEFAULT_ROOT_SEED);
        let steps = self.lower_steps(pipeline, "pipeline")?;
        let id = root
            .and_then(|object| object.get("id"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("dsl-nirs4all-compat")
            .to_string();
        let mut metadata: BTreeMap<String, serde_json::Value> =
            optional_root_field(root, "metadata")?.unwrap_or_default();
        metadata.extend(std::mem::take(&mut self.metadata));
        metadata.insert(
            "dsl_compat_profile".to_string(),
            serde_json::Value::String("nirs4all_json_v1".to_string()),
        );
        let root_split = optional_root_field(root, "split_invocation")?;
        let split_invocation = match (root_split, self.split_invocation) {
            (Some(_), Some(_)) => {
                return Err(DagMlError::GraphValidation(
                    "nirs4all-compatible pipeline declares split_invocation and a pipeline split step".to_string(),
                ));
            }
            (Some(split), None) | (None, Some(split)) => Some(split),
            (None, None) => None,
        };
        Ok(PipelineDslSpec {
            inner_cv: optional_root_field(root, "inner_cv")?,
            id,
            input: optional_root_field(root, "input")?.unwrap_or_default(),
            output: optional_root_field(root, "output")?.unwrap_or_default(),
            generation_strategy: optional_root_field(root, "generation_strategy")?,
            max_variants: optional_root_field(root, "max_variants")?,
            generation_dimensions: optional_root_field(root, "generation_dimensions")?
                .unwrap_or_default(),
            generation_constraints: optional_root_field(root, "generation_constraints")?,
            campaign_id: optional_root_field(root, "campaign_id")?,
            root_seed,
            leakage_policy: optional_root_field(root, "leakage_policy")?,
            aggregation_policy: optional_root_field(root, "aggregation_policy")?,
            split_invocation,
            campaign_metadata: optional_root_field(root, "campaign_metadata")?.unwrap_or_default(),
            data_bindings: optional_root_field(root, "data_bindings")?.unwrap_or_default(),
            steps,
            metadata,
        })
    }

    fn lower_steps(
        &mut self,
        values: &[serde_json::Value],
        path: &str,
    ) -> Result<Vec<PipelineDslStep>> {
        let mut canonical_values = values.to_vec();
        for (index, value) in canonical_values.iter_mut().enumerate() {
            if let Some(branch) = value.get_mut("branch") {
                if let Some(branches) =
                    generated_branches(branch, &format!("{path}[{index}].branch"))?
                {
                    *branch = branches;
                }
            }
        }
        let nested = nest_consecutive_branches(&mut canonical_values);
        name_merged_branch_positions(&mut canonical_values);
        for value in &mut canonical_values {
            sort_objects(value, self.written_branch_order);
        }
        let values = canonical_values.as_slice();
        let mut lowered = Vec::new();
        // Index of the value that gave each lowered step.
        let mut origins = Vec::new();
        let mut index = 0usize;
        while index < values.len() {
            let current_path = format!("{path}[{index}]");
            if self.consume_side_effect_step(
                &values[index],
                &current_path,
                lowered.is_empty() && path == "pipeline",
            )? {
                index += 1;
                continue;
            }
            if values[index].get("merge").is_some() {
                // The models between a branch and its merge run in every branch.
                Self::share_branch_continuation(&mut lowered, &origins, values, path)?;
                origins.truncate(lowered.len());
            }
            let (mut steps, consumed) = self.lower_value_at(values, index, path, &lowered)?;
            if let (Some(lists), [PipelineDslStep::Branch(branch)]) =
                (nested.get(&index), steps.as_mut_slice())
            {
                for (branch, places) in branch.branches.iter_mut().zip(lists) {
                    for (step, at) in branch.steps.iter_mut().zip(places) {
                        self.mark(std::slice::from_mut(step), path, *at);
                    }
                }
            }
            self.mark(&mut steps, path, index + consumed - 1);
            if let [PipelineDslStep::Generator(generator)] = steps.as_slice() {
                if !generator_step_has_prediction(generator) {
                    let mut scratch = self.clone();
                    if let Some((combined, next)) = scratch.combine_data_generator_with_following(
                        generator.clone(),
                        values,
                        path,
                        index + consumed,
                    )? {
                        *self = scratch;
                        lowered.push(PipelineDslStep::Generator(combined));
                        origins.push(index);
                        index = next;
                        continue;
                    }
                }
            }
            origins.extend(steps.iter().map(|_| index + consumed - 1));
            lowered.extend(steps);
            index += consumed;
        }
        // Only shorthand has an implicit continuation. Resolve attachments and
        // explicit joins first so a generator cannot lose its search semantics.
        Self::share_branch_continuation(&mut lowered, &origins, values, path)?;
        Ok(lowered)
    }

    /// Lower the value at `index` with the values that it attaches to. Returns the steps and the
    /// number of values read. `before` are the steps that the value continues.
    fn lower_value_at(
        &mut self,
        values: &[serde_json::Value],
        index: usize,
        path: &str,
        before: &[PipelineDslStep],
    ) -> Result<(Vec<PipelineDslStep>, usize)> {
        if let Some(lowered) = self.lower_row_branch_at(values, index, path)? {
            return Ok(lowered);
        }
        let value = &values[index];
        let current_path = format!("{path}[{index}]");
        if let Some(attachment) = self.parse_attached_generation(value, &current_path)? {
            if value_can_receive_generation_attachment(value) {
                let steps = self.lower_value_with_attachment(value, &current_path, attachment)?;
                return Ok((steps, 1));
            }
            let next = next_step_index(values, index).ok_or_else(|| {
                DagMlError::GraphValidation(format!(
                    "{current_path} declares a parameter generator but has no following operator/model step"
                ))
            })?;
            let attachment = detach_generation_attachment(value, attachment, &current_path)?;
            let steps = self.lower_value_with_attachment(
                &values[next],
                &format!("{path}[{next}]"),
                attachment,
            )?;
            return Ok((steps, next - index + 1));
        }
        if let Some(object) = value.as_object() {
            // `merge_sources` is `merge` with the one entry `sources`.
            if let (Some(sources), 1) = (object.get("merge_sources"), object.len()) {
                let merge = serde_json::json!({ "merge": { "sources": sources } });
                let merge = merge.as_object().expect("a mapping");
                return self.lower_merge_at(merge, values, index, path, before);
            }
            if object.contains_key("merge") && !object.contains_key("kind") {
                return self.lower_merge_at(object, values, index, path, before);
            }
        }
        Ok((self.lower_value_as_steps(value, &current_path)?, 1))
    }

    /// The models and charts at the end of `lowered` that follow an open branch run inside every branch.
    fn share_branch_continuation(
        lowered: &mut Vec<PipelineDslStep>,
        origins: &[usize],
        values: &[serde_json::Value],
        path: &str,
    ) -> Result<()> {
        let Some(position) = lowered
            .iter()
            .rposition(|step| matches!(step, PipelineDslStep::Branch(_)))
        else {
            return Ok(());
        };
        let shorthand = values[origins[position]].get("branch").is_some()
            && origins[position + 1..]
                .iter()
                .all(|index| values[*index].get("kind").is_none());
        let tail = &lowered[position + 1..];
        if !shorthand
            || !tail
                .iter()
                .any(|step| matches!(step, PipelineDslStep::Model(_)))
            || !tail
                .iter()
                .all(|step| matches!(step, PipelineDslStep::Model(_) | PipelineDslStep::Chart(_)))
        {
            return Ok(());
        }
        let tail = lowered.split_off(position + 1);
        let Some(PipelineDslStep::Branch(branch)) = lowered.last_mut() else {
            unreachable!("the branch position was found above");
        };
        for (step, index) in tail.iter().zip(&origins[position + 1..]) {
            Self::share_branch_step(branch, step, &values[*index], &format!("{path}[{index}]"))?;
        }
        Ok(())
    }

    /// Emit ordinary branch-local models so fit, lineage and replay use the
    /// same topology as an explicitly written pipeline.
    fn share_branch_step(
        branch: &mut PipelineDslBranchStep,
        step: &PipelineDslStep,
        tail: &serde_json::Value,
        path: &str,
    ) -> Result<()> {
        let (PipelineDslStep::Model(model) | PipelineDslStep::Chart(model)) = step else {
            unreachable!("only models and charts continue a branch");
        };
        let explicit_id = tail.get("id").is_some();
        let by_source = branch.mode == PipelineDslBranchMode::BySource;
        if !(by_source || branch.mode == PipelineDslBranchMode::Duplication)
            || branch.selector.is_some()
            || branch.branches.iter().any(|body| {
                // A plain branch without steps gives the features as they enter the branches.
                (body.selector.is_some() && !by_source)
                    || (by_source && body.steps.is_empty())
                    || !gives_features(&body.steps)
            })
        {
            return Err(DagMlError::GraphValidation(format!(
                "{path} requires a merge or a terminal model inside each branch unless every branch contains only feature transforms"
            )));
        }
        if branch.branches.len() > 1 && explicit_id {
            return Err(DagMlError::GraphValidation(format!(
                "{path} cannot reuse one explicit model id across multiple branches"
            )));
        }
        if model.model_input.is_some()
            || model.tuning.is_some()
            || model.inner_cv.is_some()
            || !model.param_generators.is_empty()
            || !model.variants.is_empty()
        {
            return Err(DagMlError::GraphValidation(format!(
                "{path} requires named inputs, tuning or generation to be declared inside each branch"
            )));
        }
        // A shorthand continuation must be a plain, fully represented operator.
        // Parameter dictionaries can carry estimator settings, but an embedded
        // sweep cannot become an unexpanded value passed to each estimator.
        if let Some(fields) = tail.as_object() {
            if let Some(key) = fields.keys().find(|key| {
                !matches!(
                    key.as_str(),
                    "model"
                        | "chart"
                        | "class"
                        | "function"
                        | "ref"
                        | "type"
                        | "id"
                        | "name"
                        | "params"
                        | "model_params"
                        | "train_params"
                        | "seed_label"
                        | "shape"
                        | "representation"
                        | "metadata"
                        | "policy"
                )
            }) {
                return Err(DagMlError::GraphValidation(format!(
                    "{path} cannot share a model with field `{key}` across branches"
                )));
            }
        }
        for (parameter, value) in &model.params {
            if value.as_object().is_some_and(|object| {
                object.keys().any(|key| {
                    matches!(
                        key.as_str(),
                        "_or_"
                            | "_range_"
                            | "_log_range_"
                            | "_grid_"
                            | "_zip_"
                            | "_sample_"
                            | "_chain_"
                            | "_cartesian_"
                    )
                })
            }) {
                return Err(DagMlError::GraphValidation(format!(
                    "{path} parameter `{parameter}` requires explicit generation inside each branch"
                )));
            }
        }
        for body in &mut branch.branches {
            let mut local = model.clone();
            if !explicit_id {
                local.id = NodeId::new(format!("{}.{}", model.id, body.id))?;
            }
            local
                .metadata
                .insert("dsl_shared_model_path".into(), path.into());
            body.steps.push(match step {
                PipelineDslStep::Chart(_) => PipelineDslStep::Chart(local),
                _ => PipelineDslStep::Model(local),
            });
        }
        Ok(())
    }

    pub(super) fn consume_side_effect_step(
        &mut self,
        value: &serde_json::Value,
        path: &str,
        raw_input: bool,
    ) -> Result<bool> {
        if compat_plain_operator_kind(value) == CompatPlainOperatorKind::Split {
            self.set_split_invocation(
                self.lower_plain_split_invocation(value, path)?,
                path,
                raw_input,
            )?;
            return Ok(true);
        }
        let Some(object) = value.as_object() else {
            return Ok(false);
        };
        if let Some(split) = object.get("split") {
            // Other siblings are splitter parameters; a step keyword is an operator of its own.
            if let Some(key) = object
                .keys()
                .find(|key| *key != "split" && COMPAT_STEP_KEYWORDS.contains(&key.as_str()))
            {
                return Err(second_operator_refusal(path, key));
            }
            self.set_split_invocation(
                self.lower_split_invocation(split, object, path)?,
                path,
                raw_input,
            )?;
            return Ok(true);
        }
        if let Some((key, options)) = repetition_options(value) {
            warn_unread_keys(object, &[key], path, key)?;
            let detail = match self.metadata.get(REPETITION_METADATA_KEY) {
                Some(_) => "a recipe puts the repetitions side by side once",
                None if !raw_input => {
                    "it must be the first step, or stand just after the split; the steps after it still read each repetition alone"
                }
                None => {
                    let step = serde_json::json!({ key: options });
                    self.metadata.insert(REPETITION_METADATA_KEY.into(), step);
                    return Ok(true);
                }
            };
            return Err(DagMlError::GraphValidation(format!(
                "`{key}` at {path}: {detail}"
            )));
        }
        if let Some(sources) = object.get("sources") {
            warn_unread_keys(object, &["sources"], path, "sources")?;
            self.metadata
                .insert("compat_sources".to_string(), sources.clone());
            return Ok(true);
        }
        Ok(false)
    }

    fn lower_value_as_steps(
        &mut self,
        value: &serde_json::Value,
        path: &str,
    ) -> Result<Vec<PipelineDslStep>> {
        match value {
            serde_json::Value::Null => Ok(Vec::new()),
            serde_json::Value::Array(children) => {
                let steps = self.lower_steps(children, path)?;
                // Null choices of `_cartesian_` can leave no step.
                if steps.is_empty() && !children.is_empty() {
                    return Ok(steps);
                }
                Ok(vec![PipelineDslStep::Sequential(PipelineDslSequenceStep {
                    id: None,
                    metadata: BTreeMap::new(),
                    steps,
                })])
            }
            serde_json::Value::String(_) => {
                let step = match compat_plain_operator_kind(value) {
                    CompatPlainOperatorKind::Transform => PipelineDslStep::Transform(
                        self.compat_operator_step(None, "preprocessing", value, None, None, path)?,
                    ),
                    CompatPlainOperatorKind::Model => PipelineDslStep::Model(
                        self.compat_operator_step(None, "model", value, None, None, path)?,
                    ),
                    CompatPlainOperatorKind::Tuner => PipelineDslStep::Tuner(
                        self.compat_operator_step(None, "tuner", value, None, None, path)?,
                    ),
                    CompatPlainOperatorKind::Chart => PipelineDslStep::Chart(
                        self.compat_operator_step(None, "chart", value, None, None, path)?,
                    ),
                    CompatPlainOperatorKind::Split => {
                        return Err(DagMlError::GraphValidation(format!(
                            "{path} splitter alias was not consumed as a campaign split"
                        )));
                    }
                };
                Ok(vec![step])
            }
            serde_json::Value::Object(object) => {
                if object.contains_key("kind") {
                    refuse_lost_searches(value, path)?;
                    let step = serde_json::from_value::<PipelineDslStep>(value.clone()).map_err(
                        |error| {
                            DagMlError::GraphValidation(format!(
                                "failed to parse canonical DSL step at {path}: {error}"
                            ))
                        },
                    )?;
                    return Ok(vec![step]);
                }
                if self.consume_side_effect_step(value, path, false)? {
                    return Ok(Vec::new());
                }
                if let Some(operator) =
                    first_object_value(object, &["preprocessing", "processing", "transform"])
                {
                    if operator.is_array() && object.len() == 1 {
                        return self.lower_value_as_steps(operator, path);
                    }
                    return Ok(vec![PipelineDslStep::Transform(
                        self.compat_operator_step(
                            Some(object),
                            "preprocessing",
                            operator,
                            None,
                            None,
                            path,
                        )?,
                    )]);
                }
                if let Some(operator) = first_object_value(object, &["y_processing", "y_transform"])
                {
                    return self.lower_target_steps(object, operator, path);
                }
                if object.contains_key("tag") {
                    return self.lower_tag_steps(object, path);
                }
                if object.contains_key("exclude") {
                    return Ok(vec![PipelineDslStep::Exclude(
                        self.lower_exclude_step(object, path)?,
                    )]);
                }
                if let Some(operator) = object.get("filter") {
                    return Ok(vec![PipelineDslStep::Filter(self.compat_operator_step(
                        Some(object),
                        "filter",
                        operator,
                        None,
                        None,
                        path,
                    )?)]);
                }
                if let Some(operator) = object.get("sample_filter") {
                    if let Some(object) = listed_filters(object) {
                        let step = self.lower_exclude_step(&object, path)?;
                        return Ok(vec![PipelineDslStep::Exclude(step)]);
                    }
                    return Ok(vec![PipelineDslStep::SampleFilter(
                        self.compat_operator_step(
                            Some(object),
                            "sample_filter",
                            operator,
                            None,
                            None,
                            path,
                        )?,
                    )]);
                }
                if object.contains_key("sample_augmentation") {
                    return Ok(vec![PipelineDslStep::SampleAugmentation(
                        self.lower_sample_augmentation_step(object, path)?,
                    )]);
                }
                if object.contains_key("feature_augmentation") {
                    warn_unread_keys(
                        object,
                        &[
                            "feature_augmentation",
                            "action",
                            "name",
                            "id",
                            "metadata",
                            "seed_label",
                            "representation",
                            "shape",
                        ],
                        path,
                        "feature_augmentation",
                    )?;
                    return Ok(vec![PipelineDslStep::ConcatTransform(
                        self.lower_feature_augmentation_step(object, path)?,
                    )]);
                }
                if let Some(operator) = object.get("augmentation") {
                    return Ok(vec![PipelineDslStep::Augmentation(
                        self.compat_operator_step(
                            Some(object),
                            "augmentation",
                            operator,
                            None,
                            Some(compat_augmentation_shape("both", object)?),
                            path,
                        )?,
                    )]);
                }
                if let Some(operator) =
                    first_object_value(object, &["data_generation", "generation"])
                {
                    return Ok(vec![PipelineDslStep::DataGeneration(
                        self.compat_operator_step(
                            Some(object),
                            "data_generation",
                            operator,
                            None,
                            None,
                            path,
                        )?,
                    )]);
                }
                if let Some(operator) = object.get("model") {
                    return Ok(vec![PipelineDslStep::Model(self.compat_operator_step(
                        Some(object),
                        "model",
                        operator,
                        None,
                        None,
                        path,
                    )?)]);
                }
                if let Some(operator) = first_object_value(object, &["tuner", "finetune"]) {
                    return Ok(vec![PipelineDslStep::Tuner(self.compat_operator_step(
                        Some(object),
                        "tuner",
                        operator,
                        None,
                        None,
                        path,
                    )?)]);
                }
                if let Some(operator) = object.get("chart") {
                    return Ok(vec![PipelineDslStep::Chart(self.compat_operator_step(
                        Some(object),
                        "chart",
                        operator,
                        None,
                        None,
                        path,
                    )?)]);
                }
                if object.contains_key("residual") {
                    return self.lower_residual_step(object, path);
                }
                if object.contains_key("branch") {
                    warn_unread_keys(
                        object,
                        &["branch", "mode", "selector", "metadata", "name"],
                        path,
                        "branch",
                    )?;
                    let mut step = PipelineDslStep::Branch(self.lower_branch_step(object, path)?);
                    if let Some(name) = optional_object_field::<String>(object, "name")? {
                        annotate_named_step(&mut step, &name);
                    }
                    return Ok(vec![step]);
                }
                if object.contains_key("concat_transform") {
                    warn_unread_keys(
                        object,
                        &[
                            "concat_transform",
                            "id",
                            "metadata",
                            "seed_label",
                            "representation",
                            "shape",
                        ],
                        path,
                        "concat_transform",
                    )?;
                    return Ok(vec![PipelineDslStep::ConcatTransform(
                        self.lower_concat_transform_step(object, path)?,
                    )]);
                }
                if object.contains_key("merge") {
                    let merge = compat_merge(object, &[], false, path)?;
                    return Ok(vec![PipelineDslStep::Merge(
                        self.lower_merge_step(object, merge, path)?,
                    )]);
                }
                if let Some(step_value) = object.get("step") {
                    warn_unread_keys(object, &["step", "name"], path, "step")?;
                    let mut steps =
                        self.lower_pipeline_fragment(step_value, &format!("{path}.step"))?;
                    if let Some(name) = object.get("name").and_then(serde_json::Value::as_str) {
                        annotate_named_steps(&mut steps, name);
                    }
                    return Ok(steps);
                }
                if object.contains_key("_or_") {
                    return Ok(vec![PipelineDslStep::Generator(
                        self.lower_or_generator(object, "_or_", path)?,
                    )]);
                }
                if object.contains_key("_chain_") {
                    return Ok(vec![PipelineDslStep::Generator(
                        self.lower_or_generator(object, "_chain_", path)?,
                    )]);
                }
                if object.contains_key("_cartesian_") {
                    return Ok(vec![PipelineDslStep::Generator(
                        self.lower_cartesian_generator(object, path)?,
                    )]);
                }
                if object.contains_key("_grid_") {
                    return Ok(vec![PipelineDslStep::Generator(
                        self.lower_grid_generator(object, path)?,
                    )]);
                }
                if object.contains_key("_sample_") {
                    return Ok(vec![PipelineDslStep::Generator(
                        self.lower_sample_generator(object, path)?,
                    )]);
                }
                if compat_plain_operator_ref(value).is_some() {
                    let operator = compat_plain_operator_value(value)?;
                    return match compat_plain_operator_kind(value) {
                        CompatPlainOperatorKind::Transform => Ok(vec![PipelineDslStep::Transform(
                            self.compat_operator_step(
                                Some(object),
                                "preprocessing",
                                &operator,
                                None,
                                None,
                                path,
                            )?,
                        )]),
                        CompatPlainOperatorKind::Model => {
                            Ok(vec![PipelineDslStep::Model(self.compat_operator_step(
                                Some(object),
                                "model",
                                &operator,
                                None,
                                None,
                                path,
                            )?)])
                        }
                        CompatPlainOperatorKind::Tuner => {
                            Ok(vec![PipelineDslStep::Tuner(self.compat_operator_step(
                                Some(object),
                                "tuner",
                                &operator,
                                None,
                                None,
                                path,
                            )?)])
                        }
                        CompatPlainOperatorKind::Chart => {
                            Ok(vec![PipelineDslStep::Chart(self.compat_operator_step(
                                Some(object),
                                "chart",
                                &operator,
                                None,
                                None,
                                path,
                            )?)])
                        }
                        CompatPlainOperatorKind::Split => Err(DagMlError::GraphValidation(
                            format!("{path} splitter object was not consumed as a campaign split"),
                        )),
                    };
                }
                if object.contains_key("type") || object.contains_key("ref") {
                    // The whole object is the operator, so nothing beside it is dropped.
                    return Ok(vec![PipelineDslStep::Transform(
                        self.compat_operator_step(None, "preprocessing", value, None, None, path)?,
                    )]);
                }
                Err(unknown_step(object, path))
            }
            _ => Err(DagMlError::GraphValidation(format!(
                "{path} is {value}, which is no step: write an operator, or `{{\"<keyword>\": ...}}`"
            ))),
        }
    }

    fn lower_value_with_attachment(
        &mut self,
        value: &serde_json::Value,
        path: &str,
        attachment: CompatGenerationAttachment,
    ) -> Result<Vec<PipelineDslStep>> {
        match value {
            serde_json::Value::String(_) => match compat_plain_operator_kind(value) {
                CompatPlainOperatorKind::Transform => Ok(vec![PipelineDslStep::Transform(
                    self.compat_operator_step(
                        None,
                        "preprocessing",
                        value,
                        Some(attachment),
                        None, path)?,
                )]),
                CompatPlainOperatorKind::Model => Ok(vec![PipelineDslStep::Model(
                    self.compat_operator_step(None, "model", value, Some(attachment), None, path)?,
                )]),
                CompatPlainOperatorKind::Tuner => Ok(vec![PipelineDslStep::Tuner(
                    self.compat_operator_step(None, "tuner", value, Some(attachment), None, path)?,
                )]),
                CompatPlainOperatorKind::Chart => Ok(vec![PipelineDslStep::Chart(
                    self.compat_operator_step(None, "chart", value, Some(attachment), None, path)?,
                )]),
                CompatPlainOperatorKind::Split => Err(DagMlError::GraphValidation(format!(
                    "{path} splitter alias cannot receive a parameter generator"
                ))),
            },
            serde_json::Value::Object(object) => {
                if let Some(operator) = object.get("model") {
                    return Ok(vec![PipelineDslStep::Model(self.compat_operator_step(
                        Some(object),
                        "model",
                        operator,
                        Some(attachment),
                        None, path)?)]);
                }
                if let Some(operator) = first_object_value(object, &["tuner", "finetune"]) {
                    return Ok(vec![PipelineDslStep::Tuner(self.compat_operator_step(
                        Some(object),
                        "tuner",
                        operator,
                        Some(attachment),
                        None, path)?)]);
                }
                if let Some(operator) =
                    first_object_value(object, &["preprocessing", "processing", "transform"])
                {
                    return Ok(vec![PipelineDslStep::Transform(self.compat_operator_step(
                        Some(object),
                        "preprocessing",
                        operator,
                        Some(attachment),
                        None, path)?)]);
                }
                if compat_plain_operator_ref(value).is_some() {
                    let operator = compat_plain_operator_value(value)?;
                    return match compat_plain_operator_kind(value) {
                        CompatPlainOperatorKind::Transform => Ok(vec![PipelineDslStep::Transform(
                            self.compat_operator_step(
                                Some(object),
                                "preprocessing",
                                &operator,
                                Some(attachment),
                                None, path)?,
                        )]),
                        CompatPlainOperatorKind::Model => Ok(vec![PipelineDslStep::Model(
                            self.compat_operator_step(
                                Some(object),
                                "model",
                                &operator,
                                Some(attachment),
                                None, path)?,
                        )]),
                        CompatPlainOperatorKind::Tuner => Ok(vec![PipelineDslStep::Tuner(
                            self.compat_operator_step(
                                Some(object),
                                "tuner",
                                &operator,
                                Some(attachment),
                                None, path)?,
                        )]),
                        CompatPlainOperatorKind::Chart => Ok(vec![PipelineDslStep::Chart(
                            self.compat_operator_step(
                                Some(object),
                                "chart",
                                &operator,
                                Some(attachment),
                                None, path)?,
                        )]),
                        CompatPlainOperatorKind::Split => Err(DagMlError::GraphValidation(
                            format!("{path} splitter object cannot receive a parameter generator"),
                        )),
                    };
                }
                Err(DagMlError::GraphValidation(format!(
                    "{path} cannot receive a preceding nirs4all parameter generator; expected model, tuner or preprocessing"
                )))
            }
            _ => Err(DagMlError::GraphValidation(format!(
                "{path} cannot receive a preceding nirs4all parameter generator; expected model, tuner or preprocessing"
            ))),
        }
    }

    /// Lower a merge. A model that directly follows a prediction merge is fused with it.
    fn lower_merge_at(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        values: &[serde_json::Value],
        index: usize,
        path: &str,
        before: &[PipelineDslStep],
    ) -> Result<(Vec<PipelineDslStep>, usize)> {
        let current_path = format!("{path}[{index}]");
        let next = next_step_index(values, index);
        let mut merge = compat_merge(object, before, next.is_some(), &current_path)?;
        let mean = match merge.mode.as_str() {
            "fusion" => Some("mean"),
            "fusion_proba_mean" => Some("proba_mean"),
            _ => None,
        };
        if let Some(mean) =
            mean.filter(|_| next.is_some_and(|at| is_compat_model_value(&values[at])))
        {
            // The model reads the mean of the branches as its feature.
            let every = serde_json::json!([{ "aggregate": mean }]);
            let at = format!("{current_path}.merge");
            merge.selectors = compat_prediction_selectors(&every, before, None, &at)?;
            merge.mode = "predictions".into();
            merge.output_as = PipelineDslMergeOutput::Features;
        }
        let next_model = next.filter(|next| {
            (matches!(
                merge.mode.as_str(),
                "predictions" | "predictions_plus_original"
            ) || merge.reads_undivided_data)
                && is_compat_model_value(&values[*next])
        });
        if let Some(next) = next_model {
            let (steps, consumed) = self.lower_value_at(values, next, path, &[])?;
            if let [PipelineDslStep::Model(model)] = steps.as_slice() {
                let step = fuse_merge_with_model(object, merge, model.clone(), &current_path)?;
                return Ok((
                    vec![PipelineDslStep::MergeModel(step)],
                    next - index + consumed,
                ));
            }
            return Err(DagMlError::GraphValidation(format!(
                "{path}[{next}] is not a single model after a prediction merge"
            )));
        }
        let step = self.lower_merge_step(object, merge, &current_path)?;
        Ok((vec![PipelineDslStep::Merge(step)], 1))
    }

    /// Give every choice of a data-only generator the steps that follow it, up to the end of the
    /// list. A merge of the generated predictions themselves stays outside. Returns the generator
    /// and the index of the first value that it does not contain.
    fn combine_data_generator_with_following(
        &mut self,
        generator: PipelineDslGeneratorStep,
        values: &[serde_json::Value],
        path: &str,
        start: usize,
    ) -> Result<Option<(PipelineDslGeneratorStep, usize)>> {
        let fused_id = generator.id.clone();
        let mut stages =
            generator_to_cartesian_stages(generator, &format!("{path}[{}]", start - 1))?;
        let mut steps = Vec::new();
        let mut origins = Vec::new();
        let mut has_prediction = false;
        let mut index = start;
        while index < values.len() {
            let current_path = format!("{path}[{index}]");
            if self.consume_side_effect_step(&values[index], &current_path, false)? {
                index += 1;
                continue;
            }
            let merges_choices = values[index].get("merge").is_some()
                && !matches!(steps.last(), Some(PipelineDslStep::Branch(_)));
            if has_prediction && merges_choices {
                break;
            }
            let (next_steps, consumed) = self.lower_value_at(values, index, path, &steps)?;
            if let [PipelineDslStep::Generator(next_generator)] = next_steps.as_slice() {
                // A following generator that carries a model TAIL (ADR-17 item 5 slice B) is a prediction
                // boundary: `generator_to_cartesian_stages` would DROP its tail (the tail is neither a stage
                // branch nor a fusable selector), silently losing the terminal model. So it must NOT be fused —
                // abandon the fusion entirely (`None`). The caller then emits the LEADING data-generator alone
                // and re-lowers the remaining steps (any intervening transforms + the tail-bearing generator)
                // independently, exactly as the top-level `!generator_step_has_prediction` guard keeps a
                // tail-bearing generator off the fusion path. (MUST-FIX 4.)
                if !next_generator.tail.is_empty() {
                    return Ok(None);
                }
                if !steps.is_empty() {
                    Self::share_branch_continuation(&mut steps, &origins, values, path)?;
                    stages.push(single_stage(
                        format!("stage{}", stages.len()),
                        "prefix",
                        std::mem::take(&mut steps),
                    ));
                    origins.clear();
                }
                has_prediction |= generator_step_has_prediction(next_generator);
                stages.extend(generator_to_cartesian_stages(
                    next_generator.clone(),
                    &current_path,
                )?);
            } else {
                has_prediction |= next_steps.iter().any(step_has_prediction);
                origins.extend(next_steps.iter().map(|_| index + consumed - 1));
                steps.extend(next_steps);
            }
            index += consumed;
        }
        if !has_prediction {
            return Ok(None);
        }
        if !steps.is_empty() {
            Self::share_branch_continuation(&mut steps, &origins, values, path)?;
            stages.push(single_stage(
                format!("stage{}", stages.len()),
                "then",
                steps,
            ));
        }
        Ok(Some((
            combined_cartesian_generator(fused_id, stages),
            index,
        )))
    }

    fn lower_branch_step(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        path: &str,
    ) -> Result<PipelineDslBranchStep> {
        let branch_value = object.get("branch").expect("checked by caller");
        let generated = generated_branches(branch_value, &format!("{path}.branch"))?;
        let branch_value = generated.as_ref().unwrap_or(branch_value);
        let mode = optional_object_field(object, "mode")?.unwrap_or_default();
        let selector = object.get("selector").cloned();
        let metadata = optional_object_field(object, "metadata")?.unwrap_or_default();
        let branches = match branch_value {
            serde_json::Value::Array(values) => {
                self.lower_listed_branches(values, &format!("{path}.branch"))?
            }
            serde_json::Value::Object(branch_object) => {
                // Step options are read beside `branch`, never inside it, so
                // an option-shaped value here would otherwise be lost.
                for name in ["mode", "selector", "metadata"] {
                    if branch_object
                        .get(name)
                        .is_some_and(|value| !value.is_array())
                    {
                        return Err(DagMlError::GraphValidation(format!(
                            "{path}.branch.{name} is not a step list: declare the `{name}` option beside `branch`, or give a branch named `{name}` a step list"
                        )));
                    }
                }
                if let Some(name) = branch_object.keys().find(|name| {
                    is_reserved_branch_name(name) && !keeps_or_as_branch(branch_object)
                }) {
                    return Err(compat_refusal(
                        &format!("{path}.branch"),
                        name,
                        CompatDslRefusalReason::UnconsumedKey,
                        format!("`{name}` is an nirs4all branch option, not a branch name; the structural lowering does not expand it"),
                    ));
                }
                if let Some(value) = branch_object.get("branches") {
                    let values = value.as_array().ok_or_else(|| {
                        DagMlError::GraphValidation(format!(
                            "{path}.branch.branches must be an array of branches"
                        ))
                    })?;
                    if let Some(name) = branch_object.keys().find(|key| *key != "branches") {
                        return Err(DagMlError::GraphValidation(format!(
                            "{path}.branch mixes the `branches` list with named branch `{name}`: use one form, with an explicit `id` for each listed branch"
                        )));
                    }
                    self.lower_listed_branches(values, &format!("{path}.branch.branches"))?
                } else {
                    let mut branches = Vec::new();
                    for (key, value) in branch_object {
                        let (id, metadata) = named_branch(key, &branches);
                        let at = format!("{path}.branch.{key}");
                        branches.push(PipelineDslBranch {
                            id,
                            selector: None,
                            metadata,
                            steps: self.lower_pipeline_fragment(value, &at)?,
                        });
                    }
                    branches
                }
            }
            _ => {
                return Err(DagMlError::GraphValidation(format!(
                    "{path}.branch must be an array or object"
                )));
            }
        };
        Ok(PipelineDslBranchStep {
            mode,
            selector,
            metadata,
            branches,
        })
    }

    fn lower_listed_branches(
        &mut self,
        values: &[serde_json::Value],
        path: &str,
    ) -> Result<Vec<PipelineDslBranch>> {
        let mut branches = Vec::new();
        for (index, value) in values.iter().enumerate() {
            branches.push(self.lower_named_branch(
                value,
                &branches,
                &format!("{path}[{index}]"),
            )?);
        }
        Ok(branches)
    }

    fn lower_named_branch(
        &mut self,
        value: &serde_json::Value,
        before: &[PipelineDslBranch],
        path: &str,
    ) -> Result<PipelineDslBranch> {
        let index = before.len();
        if let Some(object) = value.as_object() {
            if object.contains_key("steps") || object.contains_key("pipeline") {
                let body = if object.contains_key("steps") {
                    "steps"
                } else {
                    "pipeline"
                };
                warn_unread_keys(
                    object,
                    &[body, "id", "name", "selector", "metadata"],
                    path,
                    "named branch",
                )?;
                let name = object.get("id").or_else(|| object.get("name"));
                let name = name.and_then(serde_json::Value::as_str);
                let place = format!("branch_{index}");
                let (id, written) = named_branch(name.unwrap_or(&place), before);
                let selector = object.get("selector").cloned();
                let mut metadata: BTreeMap<_, _> =
                    optional_object_field(object, "metadata")?.unwrap_or_default();
                metadata.extend(written);
                let steps_value = object
                    .get("steps")
                    .or_else(|| object.get("pipeline"))
                    .ok_or_else(|| {
                        DagMlError::GraphValidation(format!(
                            "{path} branch object must contain steps or pipeline"
                        ))
                    })?;
                return Ok(PipelineDslBranch {
                    id,
                    selector,
                    metadata,
                    steps: self.lower_pipeline_fragment(steps_value, path)?,
                });
            }
        }
        Ok(PipelineDslBranch {
            id: compat_branch_id(value, "branch_", index),
            selector: None,
            metadata: BTreeMap::new(),
            steps: self.lower_pipeline_fragment(value, path)?,
        })
    }

    fn lower_concat_transform_step(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        path: &str,
    ) -> Result<PipelineDslConcatTransformStep> {
        let value = object.get("concat_transform").expect("checked by caller");
        // `{"operations": [...]}` is the long form of a list, and an operator is one view.
        let value = match value.as_object().zip(value.get("operations")) {
            Some((long, operations)) => {
                let path = format!("{path}.concat_transform");
                warn_unread_keys(long, &["operations"], &path, "concat_transform")?;
                operations
            }
            None => value,
        };
        let single = value.get("class").map(|_| vec![value.clone()].into());
        let branches = match single.as_ref().unwrap_or(value) {
            serde_json::Value::Array(values) => values
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    Ok(PipelineDslConcatBranch {
                        id: compat_branch_id(value, "choice", index),
                        steps: self.lower_concat_operator_steps(
                            value,
                            &format!("{path}.concat_transform[{index}]"),
                        )?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            serde_json::Value::Object(map) => map
                .iter()
                .enumerate()
                .map(|(index, (key, value))| {
                    Ok(PipelineDslConcatBranch {
                        id: sanitize_branch_id(key, index),
                        steps: self.lower_concat_operator_steps(
                            value,
                            &format!("{path}.concat_transform.{key}"),
                        )?,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            _ => {
                return Err(DagMlError::GraphValidation(format!(
                    "{path}.concat_transform must be an array or object"
                )));
            }
        };
        self.concat_step(object, branches)
    }

    /// Lower the nirs4all `feature_augmentation` step: the columns that enter it, then those
    /// of each view. `SourceChains` reads the action and lets the next steps change each view
    /// alone.
    fn lower_feature_augmentation_step(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        path: &str,
    ) -> Result<PipelineDslConcatTransformStep> {
        let action = object.get("action").filter(|action| !action.is_null());
        let mut action = action.cloned().unwrap_or_else(|| "add".into());
        if !["extend", "add", "replace"].iter().any(|a| action == *a) {
            return Err(DagMlError::GraphValidation(format!(
                "{path}.action must be \"extend\", \"add\" or \"replace\""
            )));
        }
        let value = &object["feature_augmentation"];
        let views = value
            .as_array()
            .map_or(std::slice::from_ref(value), Vec::as_slice);
        let mut branches = vec![PipelineDslConcatBranch {
            id: "raw".into(),
            steps: Vec::new(),
        }];
        for (index, view) in views.iter().enumerate() {
            if !view.is_null() {
                let path = format!("{path}.feature_augmentation[{index}]");
                branches.push(PipelineDslConcatBranch {
                    id: format!("view{index}"),
                    steps: self.lower_concat_operator_steps(view, &path)?,
                });
            }
        }
        if branches.len() == 1 {
            return Err(DagMlError::GraphValidation(format!(
                "{path}.feature_augmentation has no operator"
            )));
        }
        // A view without an operator is the earlier views themselves.
        let mut written = branches.iter().skip(1);
        let keeps = views.iter().any(serde_json::Value::is_null)
            || written.any(|view| view.steps.is_empty());
        if action == "replace" && keeps {
            action = "add".into();
        }
        let mut step = self.concat_step(object, branches)?;
        step.metadata
            .insert(FEATURE_AUGMENTATION_ACTION.into(), action);
        Ok(step)
    }

    fn concat_step(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        branches: Vec<PipelineDslConcatBranch>,
    ) -> Result<PipelineDslConcatTransformStep> {
        Ok(PipelineDslConcatTransformStep {
            id: explicit_or_generated_node_id(object, "id", || self.next_node_id("join"))?,
            branches,
            metadata: optional_object_field(object, "metadata")?.unwrap_or_default(),
            seed_label: optional_object_field(object, "seed_label")?,
            representation: optional_object_field(object, "representation")?,
            variants: Vec::new(),
            param_generators: Vec::new(),
            shape: optional_object_field(object, "shape")?,
        })
    }

    fn lower_concat_operator_steps(
        &mut self,
        value: &serde_json::Value,
        path: &str,
    ) -> Result<Vec<PipelineDslOperatorStep>> {
        let steps = self.lower_pipeline_fragment(value, path)?;
        steps
            .into_iter()
            .map(|step| match step {
                PipelineDslStep::Transform(step) => Ok(step),
                _ => Err(DagMlError::GraphValidation(format!(
                    "{path} concat_transform branches currently accept only preprocessing/transform steps"
                ))),
            })
            .collect()
    }

    /// Keep the setting for the samples that a source lacks. The host applies it when it
    /// joins the sources, and says so in `presence_columns` of the data facts.
    pub(crate) fn set_missing_sources(
        &mut self,
        options: &serde_json::Map<String, serde_json::Value>,
        path: &str,
    ) -> Result<()> {
        let Some(policy) = options.get(MISSING_SOURCES) else {
            return Ok(());
        };
        let refused = |detail: String| Err(refuse(path, MISSING_SOURCES, &detail));
        if policy != "error" && policy != ZERO_WITH_INDICATOR {
            return refused(format!(
                "{policy} is not `error` or `{ZERO_WITH_INDICATOR}`"
            ));
        }
        let before = self.metadata.insert(MISSING_SOURCES.into(), policy.clone());
        match before.filter(|before| before != policy) {
            Some(before) => refused(format!(
                "this recipe also writes {before}; keep one of them"
            )),
            None => Ok(()),
        }
    }

    pub(crate) fn lower_merge_step(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        merge: CompatMerge,
        path: &str,
    ) -> Result<PipelineDslMergeStep> {
        warn_unread_keys(
            object,
            &[
                "merge",
                "include_original_data",
                "include_original",
                "output_as",
                "on_missing",
                "selectors",
                "metadata",
                "id",
                "seed_label",
                "representation",
                "shape",
            ],
            path,
            "merge",
        )?;
        let mut metadata: BTreeMap<String, serde_json::Value> =
            optional_object_field(object, "metadata")?.unwrap_or_default();
        if let Some(declared) = object.get("merge").filter(|merge| merge.is_object()) {
            if let Some(sources) = declared["sources"].as_object() {
                self.set_missing_sources(sources, &format!("{path}.merge.sources"))?;
            }
            metadata.insert("dsl_compat_merge".to_string(), declared.clone());
        }
        if !merge.feature_branches.is_empty() {
            metadata.insert(
                "feature_branches".to_string(),
                merge.feature_branches.into(),
            );
        }
        if let Some(rule) = merge.test_aggregation {
            metadata.insert(TEST_AGGREGATION.into(), rule);
        }
        Ok(PipelineDslMergeStep {
            id: explicit_or_generated_node_id(object, "id", || self.next_node_id("merge"))?,
            merge_mode: merge.mode,
            output_as: merge.output_as,
            include_original_data: merge.include_original_data,
            on_missing: merge.on_missing,
            selectors: merge.selectors,
            sources: Vec::new(),
            source_ports: BTreeMap::new(),
            metadata,
            seed_label: optional_object_field(object, "seed_label")?,
            representation: optional_object_field(object, "representation")?,
            variants: Vec::new(),
            param_generators: Vec::new(),
            shape: optional_object_field(object, "shape")?,
        })
    }

    fn lower_or_generator(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        key: &str,
        path: &str,
    ) -> Result<PipelineDslGeneratorStep> {
        // `count` keeps the first choices; the ordered template samples an `_or_` instead.
        warn_unread_keys(
            object,
            &[
                key,
                "id",
                "pick",
                "arrange",
                "then_pick",
                "then_arrange",
                "count",
                "_mutex_",
                "_requires_",
                "_exclude_",
                "metadata",
            ],
            path,
            key,
        )?;
        let values = object
            .get(key)
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| DagMlError::GraphValidation(format!("{path}.{key} must be an array")))?;
        let options = compat_generator_options(object, values, path)?;
        let branches = values
            .iter()
            .enumerate()
            .map(|(index, value)| {
                Ok(PipelineDslBranch {
                    id: options[index].0.clone(),
                    selector: None,
                    metadata: BTreeMap::new(),
                    steps: self
                        .lower_pipeline_fragment(value, &format!("{path}.{key}[{index}]"))?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(PipelineDslGeneratorStep {
            id: explicit_or_generated_node_id(object, "id", || self.next_generator_id())?,
            mode: PipelineDslGeneratorMode::Or,
            branches,
            stages: Vec::new(),
            pick: optional_object_field(object, "pick")?,
            arrange: optional_object_field(object, "arrange")?,
            then_pick: optional_object_field(object, "then_pick")?,
            then_arrange: optional_object_field(object, "then_arrange")?,
            count: optional_object_field(object, "count")?,
            constraints: compat_option_constraints(object, &options, path)?,
            tail: Vec::new(),
            metadata: compat_generator_metadata(object, key)?,
        })
    }

    fn lower_cartesian_generator(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        path: &str,
    ) -> Result<PipelineDslGeneratorStep> {
        warn_unread_keys(
            object,
            &[
                "_cartesian_",
                "id",
                "count",
                "_mutex_",
                "_requires_",
                "_exclude_",
                "metadata",
            ],
            path,
            "_cartesian_",
        )?;
        let values = object
            .get("_cartesian_")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                DagMlError::GraphValidation(format!("{path}._cartesian_ must be an array"))
            })?;
        let mut contents = Vec::new();
        let mut stages = Vec::with_capacity(values.len());
        for (index, value) in values.iter().enumerate() {
            let (stage, stage_contents) =
                self.lower_cartesian_stage(value, index, &format!("{path}._cartesian_[{index}]"))?;
            stages.push(stage);
            contents.extend(stage_contents);
        }
        let options = compat_generator_options(object, &contents, path)?;
        if has_compat_constraints(object) {
            // Constraints compare the options of every stage, so the ids are shared too.
            let branches = stages
                .iter_mut()
                .flat_map(|stage: &mut PipelineDslGeneratorStage| &mut stage.branches);
            for (branch, (id, _)) in branches.zip(&options) {
                branch.id.clone_from(id);
            }
        }
        Ok(PipelineDslGeneratorStep {
            id: explicit_or_generated_node_id(object, "id", || self.next_generator_id())?,
            mode: PipelineDslGeneratorMode::Cartesian,
            branches: Vec::new(),
            stages,
            pick: None,
            arrange: None,
            then_pick: None,
            then_arrange: None,
            count: optional_object_field(object, "count")?,
            constraints: compat_option_constraints(object, &options, path)?,
            tail: Vec::new(),
            metadata: compat_generator_metadata(object, "_cartesian_")?,
        })
    }

    /// Returns the stage and the content of each of its options.
    fn lower_cartesian_stage(
        &mut self,
        value: &serde_json::Value,
        index: usize,
        path: &str,
    ) -> Result<(PipelineDslGeneratorStage, Vec<serde_json::Value>)> {
        if let Some(object) = value.as_object() {
            // A stage keeps only the branches of its generator.
            if let Some(keyword) = ["_or_", "_chain_", "_grid_", "_sample_"]
                .into_iter()
                .find(|keyword| object.contains_key(*keyword))
            {
                warn_unread_keys(object, &[keyword], path, "_cartesian_ stage")?;
            }
            for keyword in ["_or_", "_chain_"] {
                if let Some(values) = object.get(keyword).and_then(serde_json::Value::as_array) {
                    let generator = self.lower_or_generator(object, keyword, path)?;
                    return Ok((
                        PipelineDslGeneratorStage {
                            id: format!("stage{index}"),
                            selector: None,
                            metadata: BTreeMap::new(),
                            branches: generator.branches,
                        },
                        values.clone(),
                    ));
                }
            }
            if let Some(grid) = object.get("_grid_") {
                let branches = self.lower_grid_branches(grid, path)?;
                let contents = branches
                    .iter()
                    .map(|branch| branch.metadata["compat_grid_row"].clone())
                    .collect();
                return Ok((
                    PipelineDslGeneratorStage {
                        id: format!("stage{index}"),
                        selector: None,
                        metadata: BTreeMap::new(),
                        branches,
                    },
                    contents,
                ));
            }
            if let Some(sample) = object.get("_sample_") {
                let branches = self.lower_sample_branches(sample, path)?;
                let contents = branches
                    .iter()
                    .map(|branch| serde_json::Value::from(branch.id.clone()))
                    .collect();
                return Ok((
                    PipelineDslGeneratorStage {
                        id: format!("stage{index}"),
                        selector: None,
                        metadata: BTreeMap::new(),
                        branches,
                    },
                    contents,
                ));
            }
        }
        Ok((
            PipelineDslGeneratorStage {
                id: format!("stage{index}"),
                selector: None,
                metadata: BTreeMap::new(),
                branches: vec![PipelineDslBranch {
                    id: "option0".to_string(),
                    selector: None,
                    metadata: BTreeMap::new(),
                    steps: self.lower_pipeline_fragment(value, path)?,
                }],
            },
            vec![value.clone()],
        ))
    }

    fn lower_grid_generator(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        path: &str,
    ) -> Result<PipelineDslGeneratorStep> {
        warn_unread_keys(
            object,
            &["_grid_", "id", "metadata", "count"],
            path,
            "_grid_",
        )?;
        Ok(PipelineDslGeneratorStep {
            id: explicit_or_generated_node_id(object, "id", || self.next_generator_id())?,
            mode: PipelineDslGeneratorMode::Or,
            branches: self.lower_grid_branches(object.get("_grid_").unwrap(), path)?,
            stages: Vec::new(),
            pick: None,
            arrange: None,
            then_pick: None,
            then_arrange: None,
            count: optional_object_field(object, "count")?,
            constraints: None,
            tail: Vec::new(),
            metadata: compat_generator_metadata(object, "_grid_")?,
        })
    }

    fn lower_sample_generator(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        path: &str,
    ) -> Result<PipelineDslGeneratorStep> {
        warn_unread_keys(
            object,
            &["_sample_", "id", "metadata", "count"],
            path,
            "_sample_",
        )?;
        Ok(PipelineDslGeneratorStep {
            id: explicit_or_generated_node_id(object, "id", || self.next_generator_id())?,
            mode: PipelineDslGeneratorMode::Or,
            branches: self.lower_sample_branches(object.get("_sample_").unwrap(), path)?,
            stages: Vec::new(),
            pick: None,
            arrange: None,
            then_pick: None,
            then_arrange: None,
            count: optional_object_field(object, "count")?,
            constraints: None,
            tail: Vec::new(),
            metadata: compat_generator_metadata(object, "_sample_")?,
        })
    }

    fn lower_sample_branches(
        &mut self,
        value: &serde_json::Value,
        path: &str,
    ) -> Result<Vec<PipelineDslBranch>> {
        let sample = value.as_object().ok_or_else(|| {
            DagMlError::GraphValidation(format!("{path}._sample_ must be an object"))
        })?;
        let rows = compat_sample_rows(sample, path)?;
        let operator = sample
            .get("model")
            .or_else(|| sample.get("tuner"))
            .or_else(|| sample.get("finetune"))
            .or_else(|| sample.get("preprocessing"))
            .or_else(|| sample.get("transform"))
            .ok_or_else(|| {
                DagMlError::GraphValidation(format!(
                    "{path}._sample_ structural lowering requires `model`, `tuner`, `preprocessing` or `transform`"
                ))
            })?
            .clone();
        let keyword = if sample.contains_key("model") {
            "model"
        } else if sample.contains_key("tuner") || sample.contains_key("finetune") {
            "tuner"
        } else {
            "preprocessing"
        };
        let fixed_params = sample
            .iter()
            .filter(|(key, _)| {
                !matches!(
                    key.as_str(),
                    "model"
                        | "tuner"
                        | "finetune"
                        | "preprocessing"
                        | "transform"
                        | "distribution"
                        | "from"
                        | "to"
                        | "num"
                        | "count"
                        | "param"
                        | "tune"
                )
            })
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect::<BTreeMap<_, _>>();
        rows.into_iter()
            .enumerate()
            .map(|(index, mut row)| {
                row.extend(fixed_params.clone());
                let step =
                    self.compat_operator_step_from_parts(keyword, operator.clone(), row, path)?;
                Ok(PipelineDslBranch {
                    id: format!("sample{index}"),
                    selector: None,
                    metadata: BTreeMap::new(),
                    steps: vec![if keyword == "model" {
                        PipelineDslStep::Model(step)
                    } else if keyword == "tuner" {
                        PipelineDslStep::Tuner(step)
                    } else {
                        PipelineDslStep::Transform(step)
                    }],
                })
            })
            .collect()
    }

    fn lower_grid_branches(
        &mut self,
        value: &serde_json::Value,
        path: &str,
    ) -> Result<Vec<PipelineDslBranch>> {
        let rows = compat_grid_rows(value, path)?;
        rows.into_iter()
            .enumerate()
            .map(|(index, row)| {
                let metadata = BTreeMap::from([(
                    "compat_grid_row".to_string(),
                    serde_json::to_value(&row).map_err(|error| {
                        DagMlError::GraphValidation(format!(
                            "failed to serialize grid row at {path}: {error}"
                        ))
                    })?,
                )]);
                Ok(PipelineDslBranch {
                    id: format!("grid{index}"),
                    selector: None,
                    metadata,
                    steps: self.lower_grid_row(row, path)?,
                })
            })
            .collect()
    }

    fn lower_grid_row(
        &mut self,
        mut row: BTreeMap<String, serde_json::Value>,
        path: &str,
    ) -> Result<Vec<PipelineDslStep>> {
        if let Some(operator) = row.remove("model") {
            return Ok(vec![PipelineDslStep::Model(
                self.compat_operator_step_from_parts("model", operator, row, path)?,
            )]);
        }
        if let Some(operator) = row.remove("tuner").or_else(|| row.remove("finetune")) {
            return Ok(vec![PipelineDslStep::Tuner(
                self.compat_operator_step_from_parts("tuner", operator, row, path)?,
            )]);
        }
        if let Some(operator) = row
            .remove("preprocessing")
            .or_else(|| row.remove("processing"))
            .or_else(|| row.remove("transform"))
        {
            return Ok(vec![PipelineDslStep::Transform(
                self.compat_operator_step_from_parts("preprocessing", operator, row, path)?,
            )]);
        }
        Err(DagMlError::GraphValidation(format!(
            "{path}._grid_ rows must contain `model`, `tuner`, `preprocessing` or `transform` for structural lowering"
        )))
    }

    pub(crate) fn lower_pipeline_fragment(
        &mut self,
        value: &serde_json::Value,
        path: &str,
    ) -> Result<Vec<PipelineDslStep>> {
        match value {
            serde_json::Value::Null => Ok(Vec::new()),
            serde_json::Value::Array(values) => self.lower_steps(values, path),
            // A step runs its own sweep, like the same step inside a list.
            _ => match self.parse_attached_generation(value, path)? {
                Some(attachment) if value_can_receive_generation_attachment(value) => {
                    self.lower_value_with_attachment(value, path, attachment)
                }
                _ => self.lower_value_as_steps(value, path),
            },
        }
    }

    fn parse_attached_generation(
        &mut self,
        value: &serde_json::Value,
        path: &str,
    ) -> Result<Option<CompatGenerationAttachment>> {
        let Some(object) = value.as_object() else {
            return Ok(None);
        };
        // `count` keeps the first values; the ordered template samples them instead.
        if let Some(range) = object.get("_range_") {
            return Ok(Some(CompatGenerationAttachment {
                variants: Vec::new(),
                param_generators: vec![compat_range_generator(range, object, path)?],
                consumed_keys: vec!["_range_", "param", "name", "inclusive", "count"],
            }));
        }
        if let Some(range) = object.get("_log_range_") {
            return Ok(Some(CompatGenerationAttachment {
                variants: Vec::new(),
                param_generators: vec![compat_log_range_generator(range, object, path)?],
                consumed_keys: vec!["_log_range_", "param", "name"],
            }));
        }
        if let Some(grid) = object.get("_grid_") {
            if grid.as_object().is_some_and(|grid| {
                !grid.contains_key("model")
                    && !grid.contains_key("preprocessing")
                    && !grid.contains_key("transform")
            }) {
                return Ok(Some(CompatGenerationAttachment {
                    variants: Vec::new(),
                    param_generators: vec![compat_grid_param_generator(grid, object, path)?],
                    consumed_keys: vec!["_grid_", "name", "count"],
                }));
            }
        }
        if let Some(zip) = object.get("_zip_") {
            return Ok(Some(CompatGenerationAttachment {
                variants: compat_zip_variants(zip, path)?,
                param_generators: Vec::new(),
                consumed_keys: vec!["_zip_"],
            }));
        }
        if let Some(sample) = object.get("_sample_") {
            let holds_operator = ["model", "tuner", "finetune", "preprocessing", "transform"]
                .iter()
                .any(|key| sample.get(*key).is_some());
            if !holds_operator {
                return Ok(Some(CompatGenerationAttachment {
                    variants: compat_sample_variants(sample, path)?,
                    param_generators: Vec::new(),
                    consumed_keys: vec!["_sample_"],
                }));
            }
        }
        Ok(None)
    }

    /// A list holds several operations on the target, one node each, in sequence.
    fn lower_target_steps(
        &mut self,
        object: &serde_json::Map<String, serde_json::Value>,
        operator: &serde_json::Value,
        path: &str,
    ) -> Result<Vec<PipelineDslStep>> {
        const KEYWORD: &str = "y_processing";
        let mut lower = |object: &_, operator: &_, path: &str| {
            self.compat_operator_step(Some(object), KEYWORD, operator, None, None, path)
                .map(PipelineDslStep::YTransform)
        };
        let Some(operators) = operator.as_array() else {
            return Ok(vec![lower(object, operator, path)?]);
        };
        if operators.is_empty() || object.len() > 1 {
            return Err(DagMlError::GraphValidation(format!(
                "{path}: a list under `{KEYWORD}` needs at least one operation, with the options of each one beside its class"
            )));
        }
        let steps = operators.iter().enumerate().map(|(index, operator)| {
            let object = serde_json::Map::from_iter([(KEYWORD.to_string(), operator.clone())]);
            lower(&object, operator, &format!("{path}.{KEYWORD}[{index}]"))
        });
        steps.collect()
    }

    pub(crate) fn compat_operator_step(
        &mut self,
        object: Option<&serde_json::Map<String, serde_json::Value>>,
        keyword: &str,
        operator: &serde_json::Value,
        attachment: Option<CompatGenerationAttachment>,
        fallback_shape: Option<PipelineDslShapePlan>,
        path: &str,
    ) -> Result<PipelineDslOperatorStep> {
        let id_prefix = compat_node_prefix(keyword);
        if let Some(object) = object {
            warn_unread_operator_keys(object, keyword, attachment.as_ref(), path)?;
        }
        let mut params = object
            .and_then(|object| object_value_as_map(object.get("params")))
            .unwrap_or_default();
        let mut operator = operator.clone();
        if let Some(object) = object {
            read_fit_options(keyword, object, &mut params, path)?;
            for alias in compat_param_aliases(keyword) {
                if let Some(alias_params) = object_value_as_map(object.get(*alias)) {
                    params.extend(alias_params);
                }
            }
            for wrapper_key in compat_wrapper_param_keys(keyword) {
                if let Some(value) = object.get(*wrapper_key) {
                    params.insert((*wrapper_key).to_string(), value.clone());
                }
            }
            if keyword == "model" {
                for (key, value) in model_sibling_params(object, attachment.is_some()) {
                    // The model must not keep another value of the same parameter.
                    if let Some(own) = operator
                        .get_mut("params")
                        .and_then(serde_json::Value::as_object_mut)
                    {
                        own.shift_remove(key);
                    }
                    params.insert(key.clone(), value.clone());
                }
            }
            if let Some(train_params) = object.get("train_params") {
                warn_nested_generators(train_params, &format!("{path}.train_params"));
            }
        }
        check_nested_operator_generators(keyword, &operator, &params, path)?;
        let shape = match object.and_then(|object| object.get("shape")) {
            Some(shape) => Some(deserialize_value(
                shape.clone(),
                "pipeline DSL compat shape",
            )?),
            None => fallback_shape,
        };
        let minimal_alias = is_minimal_compat_operator_alias(object, &operator);
        let mut step = PipelineDslOperatorStep {
            model_input: optional_object_field_from_option(object, "model_input")?,
            inner_cv: optional_object_field_from_option(object, "inner_cv")?,
            id: match object {
                Some(object) => {
                    explicit_or_generated_node_id(object, "id", || self.next_node_id(id_prefix))?
                }
                None => self.next_node_id(id_prefix)?,
            },
            operator,
            prediction_output_ports: Vec::new(),
            data_output_ports: Vec::new(),
            terminal_procedures: Vec::new(),
            params,
            metadata: optional_object_field_from_option(object, "metadata")?.unwrap_or_default(),
            seed_label: optional_object_field_from_option(object, "seed_label")?,
            representation: optional_object_field_from_option(object, "representation")?,
            train_params: optional_object_field_from_option(object, "train_params")?
                .unwrap_or_default(),
            tuning: match object {
                Some(object) => compat_tuning(object, path)?,
                None => None,
            },
            variants: optional_object_field_from_option(object, "variants")?.unwrap_or_default(),
            param_generators: optional_object_field_from_option(object, "generators")?
                .unwrap_or_default(),
            shape,
        };
        step.metadata.insert(
            "dsl_compat_keyword".to_string(),
            serde_json::Value::String(keyword.to_string()),
        );
        if minimal_alias {
            step.metadata.insert(
                DSL_MINIMAL_OPERATOR_ALIAS.to_string(),
                serde_json::Value::Bool(true),
            );
        }
        if let Some(object) = object.filter(|_| keyword == "model") {
            read_refit_params(object, &mut step.metadata, path)?;
        }
        if let Some(policy) = object.and_then(|object| object.get("policy")) {
            step.metadata
                .insert("dsl_compat_policy".to_string(), policy.clone());
        }
        if let Some(name) = object
            .and_then(|object| object.get("name"))
            .and_then(serde_json::Value::as_str)
        {
            step.metadata.insert(
                "dsl_name".to_string(),
                serde_json::Value::String(name.to_string()),
            );
        }
        if let Some(attachment) = attachment {
            step.variants.extend(attachment.variants);
            step.param_generators.extend(attachment.param_generators);
        }
        Ok(step)
    }

    fn compat_operator_step_from_parts(
        &mut self,
        keyword: &str,
        operator: serde_json::Value,
        params: BTreeMap<String, serde_json::Value>,
        path: &str,
    ) -> Result<PipelineDslOperatorStep> {
        check_nested_operator_generators(keyword, &operator, &params, path)?;
        let step = PipelineDslOperatorStep {
            model_input: None,
            inner_cv: None,
            id: self.next_node_id(compat_node_prefix(keyword))?,
            operator,
            prediction_output_ports: Vec::new(),
            data_output_ports: Vec::new(),
            terminal_procedures: Vec::new(),
            params,
            metadata: BTreeMap::from([(
                "dsl_compat_keyword".to_string(),
                serde_json::Value::String(keyword.to_string()),
            )]),
            seed_label: None,
            representation: None,
            train_params: BTreeMap::new(),
            tuning: None,
            variants: Vec::new(),
            param_generators: Vec::new(),
            shape: None,
        };
        Ok(step)
    }

    fn lower_split_invocation(
        &self,
        split: &serde_json::Value,
        object: &serde_json::Map<String, serde_json::Value>,
        path: &str,
    ) -> Result<SplitInvocation> {
        let mut params = BTreeMap::new();
        let mut id = object
            .get("id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("split:compat")
            .to_string();
        let mut controller_id = optional_object_field(object, "controller_id")?;
        let mut leakage_policy =
            optional_object_field(object, "leakage_policy")?.unwrap_or_default();
        let mut fold_set: Option<crate::fold::FoldSet> = optional_object_field(object, "fold_set")?;
        match split {
            serde_json::Value::String(kind) => {
                params.insert("kind".to_string(), serde_json::Value::String(kind.clone()));
                id = format!("split:{}", sanitize_generation_label(kind));
            }
            serde_json::Value::Object(split_object) => {
                if let Some(split_id) = split_object.get("id").and_then(serde_json::Value::as_str) {
                    id = split_id.to_string();
                }
                if controller_id.is_none() {
                    controller_id = optional_object_field(split_object, "controller_id")?;
                }
                if let Some(policy) = optional_object_field(split_object, "leakage_policy")? {
                    leakage_policy = policy;
                }
                if let Some(nested) = optional_object_field(split_object, "fold_set")? {
                    if fold_set.is_none() {
                        fold_set = Some(nested);
                    } else if fold_set.as_ref() != Some(&nested) {
                        emit_compat_dsl_warning(path, "fold_set", "the step's own folds are used");
                    }
                }
                if let Some(explicit_params) = object_value_as_map(split_object.get("params")) {
                    params.extend(explicit_params);
                }
                for (key, value) in split_object {
                    if !matches!(
                        key.as_str(),
                        "id" | "controller_id" | "leakage_policy" | "fold_set" | "params"
                    ) {
                        params.insert(key.clone(), value.clone());
                    }
                }
            }
            _ => {
                return Err(DagMlError::GraphValidation(format!(
                    "{path}.split must be a string or object"
                )));
            }
        }
        let step_params = object_value_as_map(object.get("params"));
        if step_params.is_none() && object.get("params").is_some_and(|value| !value.is_null()) {
            emit_compat_dsl_warning(path, "params", "a value that is not an object is ignored");
        }
        let siblings = object.iter().filter(|(key, _)| {
            !matches!(
                key.as_str(),
                "split"
                    | "id"
                    | "name"
                    | "controller_id"
                    | "leakage_policy"
                    | "fold_set"
                    | "params"
            )
        });
        for (key, value) in siblings
            .map(|(key, value)| (key.clone(), value.clone()))
            .chain(step_params.unwrap_or_default())
        {
            if params.get(&key).is_some_and(|existing| existing != &value) {
                emit_compat_dsl_warning(path, &key, "the first declared value is used");
            }
            params.entry(key).or_insert(value);
        }
        super::split_groups::take_split_options(&mut params, path)?;
        Ok(SplitInvocation {
            split_record: None,
            refit_scope: Default::default(),
            id,
            controller_id,
            leakage_policy,
            params,
            fold_set,
        })
    }

    fn lower_plain_split_invocation(
        &self,
        value: &serde_json::Value,
        path: &str,
    ) -> Result<SplitInvocation> {
        let mut params = BTreeMap::new();
        let id;
        let mut controller_id = None;
        let mut leakage_policy = LeakageUnitPolicy::default();
        let mut fold_set = None;
        if let Some(object) = value.as_object() {
            id = object
                .get("id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| {
                    compat_plain_operator_ref(value)
                        .map(|reference| format!("split:{}", sanitize_generation_label(reference)))
                        .unwrap_or_else(|| "split:compat".to_string())
                });
            controller_id = optional_object_field(object, "controller_id")?;
            leakage_policy = optional_object_field(object, "leakage_policy")?.unwrap_or_default();
            fold_set = optional_object_field(object, "fold_set")?;
            if let Some(explicit_params) = object_value_as_map(object.get("params")) {
                params.extend(explicit_params);
            }
            for (key, item) in object {
                if !matches!(
                    key.as_str(),
                    "id" | "controller_id" | "leakage_policy" | "fold_set" | "params" | "name"
                ) {
                    params.insert(key.clone(), item.clone());
                }
            }
        } else if let Some(reference) = compat_plain_operator_ref(value) {
            id = format!("split:{}", sanitize_generation_label(reference));
            params.insert(
                "class".to_string(),
                serde_json::Value::String(reference.to_string()),
            );
        } else {
            return Err(DagMlError::GraphValidation(format!(
                "{path} is not a nirs4all-compatible splitter alias"
            )));
        }
        if let Some(reference) = compat_plain_operator_ref(value) {
            params
                .entry("class".to_string())
                .or_insert_with(|| serde_json::Value::String(reference.to_string()));
        }
        Ok(SplitInvocation {
            split_record: None,
            refit_scope: Default::default(),
            id,
            controller_id,
            leakage_policy,
            params,
            fold_set,
        })
    }

    fn set_split_invocation(
        &mut self,
        split: SplitInvocation,
        path: &str,
        raw_input: bool,
    ) -> Result<()> {
        for (name, value) in &split.params {
            if COMPAT_GENERATOR_KEYWORDS.contains(&name.as_str()) {
                emit_compat_dsl_warning(path, name, "the splitter receives it as a parameter");
            } else {
                warn_nested_generators(value, &format!("{path}.{name}"));
            }
        }
        if !raw_input && split.controller_id.is_some() && split.fold_set.is_none() {
            return Err(DagMlError::GraphValidation(format!(
                "{path} invokes a split controller after preprocessing or within a branch; controller splits consume the raw input"
            )));
        }
        let Some(existing) = self.split_invocation.as_mut() else {
            self.split_invocation = Some(split);
            return Ok(());
        };
        if existing.fold_set.is_some() && split.fold_set.is_some() {
            return Err(DagMlError::GraphValidation(format!(
                "{path} declares a second split with a fold_set; only one explicit fold_set can drive campaign OOF validation"
            )));
        }
        if existing.fold_set.is_none() {
            existing.fold_set = split.fold_set.clone();
        }
        let default_policy = LeakageUnitPolicy::default();
        if existing.leakage_policy == default_policy {
            existing.leakage_policy = split.leakage_policy.clone();
        } else if split.leakage_policy != default_policy
            && existing.leakage_policy != split.leakage_policy
        {
            return Err(DagMlError::GraphValidation(format!(
                "{path} declares split leakage_policy incompatible with the existing campaign split policy"
            )));
        }
        let first = split_invocation_chain_entry(existing)?;
        let second = split_invocation_chain_entry(&split)?;
        let mut chain = existing
            .params
            .remove("compat_split_chain")
            .and_then(|value| value.as_array().cloned())
            .unwrap_or_else(|| vec![first]);
        chain.push(second);
        existing.id = "split:compat.chain".to_string();
        existing.controller_id = None;
        existing.params.clear();
        existing.params.insert(
            "kind".to_string(),
            serde_json::Value::String("compat_split_chain".to_string()),
        );
        existing.params.insert(
            "compat_split_chain".to_string(),
            serde_json::Value::Array(chain),
        );
        Ok(())
    }

    fn next_node_id(&mut self, prefix: &str) -> Result<NodeId> {
        let id = NodeId::new(format!("{prefix}:compat.{}", self.node_counter))?;
        self.node_counter += 1;
        Ok(id)
    }

    fn next_generator_id(&mut self) -> Result<NodeId> {
        let id = NodeId::new(format!("generator:compat.{}", self.generator_counter))?;
        self.generator_counter += 1;
        Ok(id)
    }
}

/// Index of the next value after `index` that is a step.
pub(crate) fn next_step_index(values: &[serde_json::Value], index: usize) -> Option<usize> {
    (index + 1..values.len()).find(|next| !values[*next].is_null())
}

/// Fuse a prediction merge with the model that reads it.
fn fuse_merge_with_model(
    object: &serde_json::Map<String, serde_json::Value>,
    merge: CompatMerge,
    model: PipelineDslOperatorStep,
    path: &str,
) -> Result<PipelineDslMergeModelStep> {
    warn_unread_keys(
        object,
        &[
            "merge",
            "include_original_data",
            "include_original",
            "output_as",
            "on_missing",
            "selectors",
        ],
        path,
        "prediction merge followed by a model",
    )?;
    // The scheduler always refuses a missing prediction of a stacked model.
    if merge.on_missing.is_some_and(|policy| policy != "error") {
        emit_compat_dsl_warning(path, "on_missing", "a missing prediction is still an error");
    }
    if merge.output_as == PipelineDslMergeOutput::Sources {
        emit_compat_dsl_warning(path, "output_as", "the model reads the predictions");
    }
    if model.model_input.is_some() {
        return Err(DagMlError::GraphValidation(
            "named model_input cannot consume a prediction merge".to_string(),
        ));
    }
    let mut model = merge_model_of(model);
    if let Some(rule) = merge.test_aggregation {
        model.metadata.insert(TEST_AGGREGATION.into(), rule);
    }
    Ok(PipelineDslMergeModelStep {
        selectors: merge.selectors,
        include_original_data: merge.include_original_data,
        merge_mode: merge.mode,
        ..model
    })
}

/// A model that reads every prediction before it.
pub(crate) fn merge_model_of(model: PipelineDslOperatorStep) -> PipelineDslMergeModelStep {
    PipelineDslMergeModelStep {
        inner_cv: model.inner_cv,
        id: model.id,
        operator: model.operator,
        sources: Vec::new(),
        source_ports: BTreeMap::new(),
        prediction_output_ports: Vec::new(),
        params: model.params,
        metadata: model.metadata,
        selectors: Vec::new(),
        seed_label: model.seed_label,
        include_original_data: false,
        merge_mode: "predictions".into(),
        train_params: model.train_params,
        tuning: model.tuning,
        variants: model.variants,
        param_generators: model.param_generators,
        shape: model.shape,
    }
}

/// Move an attachment declared by its own object onto the following step: the declaring object
/// may hold only the generator keys.
fn detach_generation_attachment(
    declaring: &serde_json::Value,
    mut attachment: CompatGenerationAttachment,
    path: &str,
) -> Result<CompatGenerationAttachment> {
    if let Some(object) = declaring.as_object() {
        warn_unread_keys(
            object,
            &attachment.consumed_keys,
            path,
            "parameter generator",
        )?;
    }
    attachment.consumed_keys.clear();
    Ok(attachment)
}

/// Log the keys of an operator step that have no effect, a second operator keyword included.
fn warn_unread_operator_keys(
    object: &serde_json::Map<String, serde_json::Value>,
    keyword: &str,
    attachment: Option<&CompatGenerationAttachment>,
    path: &str,
) -> Result<()> {
    let mut operator_keys = compat_operator_keyword_aliases(keyword)
        .iter()
        .copied()
        .filter(|key| object.contains_key(*key));
    let mut consumed: Vec<&str> = match operator_keys.next() {
        Some(key) => vec![key],
        None => COMPAT_PLAIN_OPERATOR_KEYS.to_vec(),
    };
    consumed.extend(COMPAT_OPERATOR_STEP_KEYS);
    consumed.extend(compat_param_aliases(keyword));
    consumed.extend(compat_wrapper_param_keys(keyword));
    if let Some(attachment) = attachment {
        consumed.extend(&attachment.consumed_keys);
    }
    if keyword == "model" {
        consumed.push("refit_params");
    }
    if keyword == "model" && object.contains_key("model") {
        if object.contains_key("class") {
            return Err(second_operator_refusal(path, "class"));
        }
        consumed.extend(
            model_sibling_params(object, attachment.is_some()).map(|(key, _)| key.as_str()),
        );
    }
    warn_unread_keys(object, &consumed, path, keyword)?;
    for key in std::iter::once("params").chain(compat_param_aliases(keyword).iter().copied()) {
        if object
            .get(key)
            .is_some_and(|value| !value.is_object() && !value.is_null())
        {
            emit_compat_dsl_warning(path, key, "a value that is not an object is ignored");
        }
    }
    Ok(())
}

/// A search inside a model would not run. Other operators receive the generator as it is.
fn check_nested_operator_generators(
    keyword: &str,
    operator: &serde_json::Value,
    params: &BTreeMap<String, serde_json::Value>,
    path: &str,
) -> Result<()> {
    if keyword == "model" {
        refuse_nested_generators(operator, path)?;
        return params.iter().try_for_each(|(name, value)| {
            refuse_nested_generators(value, &format!("{path}.params.{name}"))
        });
    }
    warn_nested_generators(operator, path);
    for (name, value) in params {
        warn_nested_generators(
            &serde_json::json!({ name: value }),
            &format!("{path}.params"),
        );
    }
    Ok(())
}

/// A step whose keys have no keyword. An option alone, as `name` or `_comment`, says nothing to do.
fn unknown_step(object: &serde_json::Map<String, serde_json::Value>, path: &str) -> DagMlError {
    let names = |names: Vec<&str>| {
        let names = names.iter().map(|name| format!("`{name}`"));
        names.collect::<Vec<_>>().join(", ")
    };
    let options = |key: &&str| COMPAT_OPERATOR_STEP_KEYS.contains(key);
    let unknown = object.keys().map(String::as_str);
    let mut found = unknown
        .clone()
        .filter(|key| !options(key))
        .collect::<Vec<_>>();
    if found.is_empty() {
        found = unknown.collect();
    }
    let keywords = keywords::recipe_keywords().into_iter();
    let keywords = keywords.filter(|one| one.place == "step" && one.status == "supported");
    DagMlError::GraphValidation(format!(
        "unknown step keyword {} at {path}. The keywords of a step: {}",
        names(found),
        names(keywords.map(|one| one.name).collect())
    ))
}

/// Whether a model shared by the branches can follow these steps of one branch: they hold no
/// model of their own, and a merge joins each branch in them.
pub(super) fn gives_features(steps: &[PipelineDslStep]) -> bool {
    use PipelineDslStep::*;
    let merged = |at: usize| matches!(steps.get(at + 1), Some(Merge(_)));
    steps.iter().enumerate().all(|(at, step)| match step {
        Model(shared) => shared.metadata.contains_key("dsl_shared_model_path"),
        MergeModel(_) | Tuner(_) | Generator(_) => false,
        Merge(merge) => !merge_consumes_predictions(merge),
        Sequential(sequence) => gives_features(&sequence.steps),
        Branch(branch) => {
            let mut branches = branch.branches.iter();
            merged(at) && branches.all(|branch| gives_features(&branch.steps))
        }
        _ => true,
    })
}
