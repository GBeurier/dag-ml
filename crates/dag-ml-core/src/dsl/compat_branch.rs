//! nirs4all branches that send every row to one of two chains by the mark of a
//! filter (`by_filter`, `by_tag`), or to the chain of its group in a metadata
//! column (`by_metadata`), and join the rows of the chains again.

use super::*;

/// Tag that a branch view selects for the rows that the filter keeps. It does
/// not depend on the names of the branches.
pub const ROW_MARK_KEPT: &str = "kept";
/// Tag that a branch view selects for the rows that the filter flags.
pub const ROW_MARK_FLAGGED: &str = "flagged";

type Object = serde_json::Map<String, serde_json::Value>;

const GROUP_MODEL_HINT: &str = "; for one model in each group, write one model at the end of each list, and the branch or {\"merge\": \"concat\"} as the last step of the recipe";

impl CompatDslLowerer {
    /// Lower a row branch to the tag node of its filter, one branch for each mark
    /// and the join of the rows. The `tag` step of a `by_tag` belongs to it, so
    /// both spellings give the same steps. Returns the steps and the number of
    /// values read, or `None` when no row branch starts at `index`.
    pub(crate) fn lower_row_branch_at(
        &mut self,
        values: &[serde_json::Value],
        index: usize,
        path: &str,
    ) -> Result<Option<(Vec<PipelineDslStep>, usize)>> {
        if let Some((branch, column)) = metadata_branch(&values[index]) {
            return self
                .lower_metadata_branch(values, index, path, branch, column)
                .map(Some);
        }
        if let Some(branch) = source_branch(&values[index]) {
            let branch = self.lower_source_branch(&values[index], branch, index, path)?;
            return Ok(Some((vec![PipelineDslStep::Branch(branch)], 1)));
        }
        let tag = values[index]
            .as_object()
            .filter(|step| step.contains_key("tag") && !step.contains_key("kind"));
        // A split changes no row, so it can stand between a tag and its branch.
        let mut splits = Vec::new();
        let position = match tag {
            Some(_) => {
                let mut next = next_step_index(values, index);
                while let Some(at) = next.filter(|at| is_split(&values[*at])) {
                    splits.push(at);
                    next = next_step_index(values, at);
                }
                next
            }
            None => Some(index),
        };
        let Some((position, branch)) =
            position.and_then(|at| Some((at, row_branch(&values[at], tag.is_some())?)))
        else {
            return Ok(None);
        };
        let at = format!("{path}[{position}]");
        let invalid = |detail: &str| DagMlError::GraphValidation(format!("{at}.branch: {detail}"));
        if let Some(step) = values[position].as_object() {
            refuse_unread_keys(step, &["branch"], &at, "branch")?;
        }
        let (by, option) = match branch.contains_key("by_filter") {
            true => ("by_filter", "names"),
            false => ("by_tag", "values"),
        };
        refuse_unread_keys(branch, &[by, option, "steps"], &format!("{at}.branch"), by)?;
        let names = branch_names(branch).ok_or_else(|| {
            invalid("names must list two different names, the kept rows first; values must give one name to false (row not flagged) and one to true")
        })?;
        let tag = match (tag, branch.get("by_filter")) {
            (Some(step), _) => named_tag(step, &branch["by_tag"]),
            (None, Some(filter)) => Some(Object::from_iter([("tag".to_string(), filter.clone())])),
            (None, None) => None,
        };
        let tag = tag.ok_or_else(|| {
            invalid("by_tag needs the step of its tag before the branch, with one named filter: {\"tag\": {\"<name>\": <filter>}}. Only the split can stand between them")
        })?;
        for at in splits {
            self.consume_side_effect_step(&values[at], &format!("{path}[{at}]"), false)?;
        }
        let merge = next_step_index(values, position)
            .filter(|next| joins_rows(&values[*next]))
            .ok_or_else(|| invalid("a branch by filter or by tag needs {\"merge\": \"features\"} or {\"merge\": \"concat\"} just after it"))?;
        let tag_path = format!("{path}[{index}]");
        let filter = &tag["tag"];
        let tag = self.compat_operator_step(Some(&tag), "tag", filter, None, None, &tag_path)?;
        let mut steps = vec![PipelineDslStep::Tag(tag)];
        let consumed = merge - index + 1;
        let Some(chains) = branch["steps"].as_object() else {
            // One chain for every row: the tag only annotates them.
            let at = format!("{at}.branch.steps");
            steps.extend(self.lower_row_chain(&branch["steps"], &at, None)?);
            return Ok(Some((steps, consumed)));
        };
        let mut branches = Vec::with_capacity(2);
        for (name, mark) in names.iter().zip([ROW_MARK_KEPT, ROW_MARK_FLAGGED]) {
            let (key, chain) = chains
                .iter()
                .find(|(key, _)| names_branch(key, name))
                .filter(|_| chains.len() == 2)
                .ok_or_else(|| {
                    let [kept, flagged] = &names;
                    invalid(&format!(
                        "steps must hold the branches `{kept}` and `{flagged}`"
                    ))
                })?;
            branches.push(PipelineDslBranch {
                id: sanitize_branch_id(name, branches.len()),
                selector: Some(serde_json::json!({ "tag": mark })),
                metadata: BTreeMap::new(),
                steps: self.lower_row_chain(chain, &format!("{at}.branch.steps.{key}"), None)?,
            });
        }
        let branch = PipelineDslBranchStep {
            mode: PipelineDslBranchMode::ByTag,
            selector: None,
            metadata: BTreeMap::new(),
            branches,
        };
        steps.extend(self.join_chains(branch, &format!("{path}[{merge}]"))?);
        Ok(Some((steps, consumed)))
    }

    /// One list of steps is a template: the training request makes one branch of it
    /// for each group of the training rows. An object names the groups. A model at the
    /// end of each list is one model for each group, and the join of their predictions
    /// ends the recipe, written or not.
    fn lower_metadata_branch(
        &mut self,
        values: &[serde_json::Value],
        index: usize,
        path: &str,
        branch: &Object,
        column: &str,
    ) -> Result<(Vec<PipelineDslStep>, usize)> {
        let at = format!("{path}[{index}]");
        if let Some(step) = values[index].as_object() {
            refuse_unread_keys(step, &["branch"], &at, "branch")?;
        }
        let at = format!("{at}.branch");
        refuse_unread_keys(branch, &["by_metadata", "steps"], &at, "by_metadata")?;
        let next = next_step_index(values, index);
        let merge = next.unwrap_or(index);
        if next.is_some_and(|next| !joins_rows(&values[next])) {
            return Err(DagMlError::GraphValidation(format!("{at}: a branch by metadata needs {{\"merge\": \"features\"}} or {{\"merge\": \"concat\"}} just after it, then one model. With one model for each group, the branch or {{\"merge\": \"concat\"}} is the last step")));
        }
        let ends = next.is_none_or(|merge| {
            values[merge]["merge"] == "concat" && next_step_index(values, merge).is_none()
        });
        let id = sanitize_branch_id(column, 0);
        let chain = |id, selector, steps| PipelineDslBranch {
            id,
            selector,
            metadata: BTreeMap::new(),
            steps,
        };
        let mut step = PipelineDslBranchStep {
            mode: PipelineDslBranchMode::ByMetadata,
            selector: None,
            metadata: BTreeMap::new(),
            branches: Vec::new(),
        };
        if let Some(chains) = branch["steps"].as_object() {
            let mut names = chains
                .keys()
                .cloned()
                .map(serde_json::Value::from)
                .collect();
            sort_dedup_json_values(&mut names);
            for (name, suffix) in names.iter().zip(fanout_value_suffixes(&names)?) {
                let key = name.as_str().unwrap_or_default();
                let at = format!("{at}.steps.{key}");
                let steps = self.lower_row_chain(&chains[key], &at, Some(ends))?;
                let selector =
                    branch_selector_for_value(BranchViewMode::ByMetadata, Some(column), name);
                let id = format!("{id}__{suffix}");
                step.branches.push(chain(id, Some(selector), steps));
            }
        } else {
            let at = format!("{at}.steps");
            let steps = self.lower_row_chain(&branch["steps"], &at, Some(ends))?;
            step.selector = Some(serde_json::json!({ "metadata_key": column }));
            let template = DSL_AUTO_SEPARATE_METADATA_KEY.to_string();
            step.metadata.insert(template, true.into());
            step.branches.push(chain(id, None, steps));
        }
        let steps = self.join_chains(step, &format!("{path}[{merge}]"))?;
        Ok((steps.into(), merge - index + 1))
    }

    /// One list of steps is a template for every source. An object gives one list to each
    /// source by its name. The training request makes the chains: it knows the sources.
    fn lower_source_branch(
        &mut self,
        step: &serde_json::Value,
        branch: &Object,
        index: usize,
        path: &str,
    ) -> Result<PipelineDslBranchStep> {
        let at = format!("{path}[{index}]");
        if let Some(step) = step.as_object() {
            refuse_unread_keys(step, &["branch"], &at, "branch")?;
        }
        let at = format!("{at}.branch");
        let read = ["by_source", "steps", MISSING_SOURCES];
        refuse_unread_keys(branch, &read, &at, "by_source")?;
        self.set_missing_sources(branch, &at)?;
        if branch["by_source"] != true && branch["by_source"] != "auto" {
            return Err(DagMlError::GraphValidation(format!(
                "{at}.by_source must be true; `steps` names the sources"
            )));
        }
        let mut branches = Vec::new();
        if let Some(chains) = branch["steps"].as_object() {
            for (index, (name, chain)) in chains.iter().enumerate() {
                branches.push(PipelineDslBranch {
                    id: sanitize_branch_id(name, index),
                    selector: Some(serde_json::json!({ "source": name })),
                    metadata: BTreeMap::new(),
                    steps: self.lower_pipeline_fragment(chain, &format!("{at}.steps.{name}"))?,
                });
            }
        } else {
            branches.push(PipelineDslBranch {
                id: "source".to_string(),
                selector: None,
                metadata: BTreeMap::new(),
                steps: self.lower_pipeline_fragment(&branch["steps"], &format!("{at}.steps"))?,
            });
        }
        Ok(PipelineDslBranchStep {
            mode: PipelineDslBranchMode::BySource,
            selector: None,
            metadata: BTreeMap::new(),
            branches,
        })
    }

    /// The branch, then the join that puts the features or the predictions of the rows
    /// of its chains together.
    fn join_chains(
        &mut self,
        branch: PipelineDslBranchStep,
        path: &str,
    ) -> Result<[PipelineDslStep; 2]> {
        let models = matches!(&branch.branches[..], [chain, ..] if is_model_chain(&chain.steps));
        let joined = if models { "predictions" } else { "features" };
        let concat = [("merge", "concat"), ("output_as", joined)];
        let concat = Object::from_iter(concat.map(|(key, value)| (key.to_string(), value.into())));
        let branch = PipelineDslStep::Branch(branch);
        let join = compat_merge(&concat, std::slice::from_ref(&branch), true, path)?;
        let join = self.lower_merge_step(&concat, join, path)?;
        Ok([branch, PipelineDslStep::Merge(join)])
    }

    /// `group` is for a branch by metadata: whether the join of its chains ends the
    /// recipe, so that they can hold a model.
    fn lower_row_chain(
        &mut self,
        chain: &serde_json::Value,
        path: &str,
        group: Option<bool>,
    ) -> Result<Vec<PipelineDslStep>> {
        let steps = self.lower_pipeline_fragment(chain, path)?;
        let models = group == Some(true) && is_model_chain(&steps);
        if chain.is_array() && (models || is_transform_chain(&steps)) {
            return Ok(steps);
        }
        let hint = group.map_or("", |_| GROUP_MODEL_HINT);
        Err(DagMlError::GraphValidation(format!(
            "{path}: a chain of rows is a list of one or more X transforms{hint}"
        )))
    }
}

/// Whether the branch at `index` has the shape that a row branch lowers to.
pub(crate) fn routes_marked_rows(steps: &[PipelineDslStep], index: usize) -> bool {
    let (Some(PipelineDslStep::Tag(_)), PipelineDslStep::Branch(step)) = (
        index.checked_sub(1).map(|before| &steps[before]),
        &steps[index],
    ) else {
        return false;
    };
    let marks = step
        .branches
        .iter()
        .filter(|branch| is_transform_chain(&branch.steps))
        .map(|branch| branch_view_selector_by_tag(branch).map(|selector| selector.tags.concat()));
    step.mode == PipelineDslBranchMode::ByTag
        && step.selector.is_none()
        && step.branches.len() == 2
        && marks.flatten().eq([ROW_MARK_KEPT, ROW_MARK_FLAGGED])
        && joins_all_chains(steps.get(index + 1), PipelineDslMergeOutput::Features)
}

/// Whether the branch at `index` has one chain for each group of one metadata
/// column, and the join of all of them.
pub(crate) fn routes_metadata_rows(steps: &[PipelineDslStep], index: usize) -> bool {
    grouping_column(&steps[index], is_transform_chain).is_some()
        && joins_all_chains(steps.get(index + 1), PipelineDslMergeOutput::Features)
}

/// The column of the branch at `index`, when it fits one model for each group and
/// the join of all their predictions follows it.
pub(crate) fn group_models_column(steps: &[PipelineDslStep], index: usize) -> Option<String> {
    let column = grouping_column(steps.get(index)?, is_model_chain)?;
    joins_all_chains(steps.get(index + 1), PipelineDslMergeOutput::Predictions).then_some(column)
}

/// The one metadata column whose groups the branches take, one chain for each.
fn grouping_column(
    step: &PipelineDslStep,
    is_chain: fn(&[PipelineDslStep]) -> bool,
) -> Option<String> {
    let PipelineDslStep::Branch(step) = step else {
        return None;
    };
    let chains = step.branches.iter();
    let chains =
        chains.map(|branch| metadata_group(step, branch).filter(|_| is_chain(&branch.steps)));
    let groups = chains.collect::<Option<Vec<_>>>()?;
    let column = groups.first()?.0.clone();
    (step.mode == PipelineDslBranchMode::ByMetadata
        && groups.iter().all(|group| group.0 == column)
        && groups.iter().collect::<BTreeSet<_>>().len() == groups.len())
    .then_some(column)
}

/// The metadata column and the value, as text, that one explicit branch selects.
pub(crate) fn metadata_group(
    step: &PipelineDslBranchStep,
    branch: &PipelineDslBranch,
) -> Option<(String, String)> {
    let selector = branch_view_selector_by_metadata(step.selector.as_ref(), branch).ok()?;
    let mut metadata = selector.metadata.into_iter();
    match (metadata.next()?, metadata.next()) {
        ((column, value), None) if !value.is_array() && !value.is_object() => {
            value.cell_text().map(|text| (column, text))
        }
        _ => None,
    }
}

fn joins_all_chains(step: Option<&PipelineDslStep>, joined: PipelineDslMergeOutput) -> bool {
    matches!(step, Some(PipelineDslStep::Merge(merge))
        if merge.merge_mode == "concat"
            && merge.output_as == joined
            && !merge.include_original_data
            && merge.selectors.is_empty()
            && !merge.metadata.contains_key("feature_branches"))
}

fn is_transform_chain(steps: &[PipelineDslStep]) -> bool {
    use PipelineDslStep::{ConcatTransform, Transform};
    let is_transform = |step: &PipelineDslStep| matches!(step, Transform(_) | ConcatTransform(_));
    !steps.is_empty() && steps.iter().all(is_transform)
}

/// Transforms of the features or of the target, or none, then one model.
fn is_model_chain(steps: &[PipelineDslStep]) -> bool {
    use PipelineDslStep::{ConcatTransform, Model, Transform, YTransform};
    let prepares = |step: &_| matches!(step, Transform(_) | ConcatTransform(_) | YTransform(_));
    matches!(steps.split_last(), Some((Model(_), before)) if before.iter().all(prepares))
}

/// The options of a branch by filter or by tag. Only `by_tag` reads the tag step
/// before it. Without `steps`, the keyword is refused as the other options are.
fn row_branch(value: &serde_json::Value, tagged: bool) -> Option<&Object> {
    let branch = value.get("branch")?.as_object()?;
    let steps = branch.get("steps")?;
    let routes = branch.contains_key("by_tag") || (!tagged && branch.contains_key("by_filter"));
    (routes && value.get("kind").is_none() && (steps.is_array() || steps.is_object()))
        .then_some(branch)
}

/// The options of a branch by metadata, and its column. Without `steps`, the
/// keyword is refused as the other options are.
fn metadata_branch(value: &serde_json::Value) -> Option<(&Object, &str)> {
    let branch = value.get("branch")?.as_object()?;
    let steps = branch.get("steps")?;
    let column = branch.get("by_metadata")?.as_str()?;
    (value.get("kind").is_none() && (steps.is_array() || steps.is_object()))
        .then_some((branch, column))
}

/// The options of a branch by source. Without `steps`, the keyword is refused as the other
/// options are.
fn source_branch(value: &serde_json::Value) -> Option<&Object> {
    let branch = value.get("branch")?.as_object()?;
    (value.get("kind").is_none() && branch.contains_key("by_source"))
        .then_some(branch)
        .filter(|branch| branch.contains_key("steps"))
}

/// `features` and `concat` both put the rows of the chains back together.
fn joins_rows(step: &serde_json::Value) -> bool {
    step.as_object()
        .is_some_and(|step| refuse_unread_keys(step, &["merge"], "", "merge").is_ok())
        && (is_auto_merge(&step["merge"])
            || matches!(step["merge"].as_str(), Some("features" | "concat")))
}

fn is_split(value: &serde_json::Value) -> bool {
    value.get("split").is_some()
        || compat_plain_operator_kind(value) == CompatPlainOperatorKind::Split
}

/// The tag step with its filter alone, when it holds the one filter of tag `name`.
fn named_tag(step: &Object, name: &serde_json::Value) -> Option<Object> {
    let mut step = step.clone();
    if let Some(declared) = step.shift_remove("tag_name") {
        return (declared == *name).then_some(step);
    }
    // A filter can hold the name of its tag.
    if let Some(declared) = step["tag"].pointer("/params/tag_name") {
        return (declared == name).then_some(step);
    }
    let filters = step["tag"]
        .as_object()
        .filter(|filters| filters.len() == 1)?;
    let filter = filters.get(name.as_str()?)?.clone();
    step.insert("tag".to_string(), filter);
    Some(step)
}

/// Names of the rows that the filter keeps and of the rows that it flags.
fn branch_names(branch: &Object) -> Option<[String; 2]> {
    if let Some(names) = branch.get("names") {
        let [kept, flagged] = names.as_array()?.as_slice() else {
            return None;
        };
        let names = [kept.as_str()?.to_string(), flagged.as_str()?.to_string()];
        return (kept != flagged).then_some(names);
    }
    if let Some(values) = branch.get("values") {
        let values = values.as_object().filter(|values| values.len() == 2)?;
        let name = |flag: bool| Some(values.iter().find(|(_, value)| **value == flag)?.0.clone());
        return Some([name(false)?, name(true)?]);
    }
    let names = match branch.contains_key("by_filter") {
        true => ["passing", "failing"],
        false => ["False", "True"],
    };
    Some(names.map(str::to_string))
}

/// Hosts write the key of a boolean value as `True` or `true`.
fn names_branch(key: &str, name: &str) -> bool {
    key == name || (["True", "False"].contains(&name) && key.eq_ignore_ascii_case(name))
}
