//! nirs4all branches that send every row to one of two chains by the mark of a
//! filter (`by_filter`, `by_tag`), and join the rows of both chains again.

use super::*;

/// Tag that a branch view selects for the rows that the filter keeps. It does
/// not depend on the names of the branches.
pub const ROW_MARK_KEPT: &str = "kept";
/// Tag that a branch view selects for the rows that the filter flags.
pub const ROW_MARK_FLAGGED: &str = "flagged";

type Object = serde_json::Map<String, serde_json::Value>;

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
        let tag = values[index]
            .as_object()
            .filter(|step| step.contains_key("tag") && !step.contains_key("kind"));
        let position = match tag {
            Some(_) => next_step_index(values, index),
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
            invalid("by_tag needs the step of its tag just before the branch, with one named filter: {\"tag\": {\"<name>\": <filter>}}")
        })?;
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
            steps.extend(self.lower_row_chain(&branch["steps"], &format!("{at}.branch.steps"))?);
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
                steps: self.lower_row_chain(chain, &format!("{at}.branch.steps.{key}"))?,
            });
        }
        let branch = PipelineDslBranchStep {
            mode: PipelineDslBranchMode::ByTag,
            selector: None,
            metadata: BTreeMap::new(),
            branches,
        };
        let path = format!("{path}[{merge}]");
        let concat = Object::from_iter([("merge".to_string(), "concat".into())]);
        let join = compat_merge(&concat, Some(&branch), true, &path)?;
        steps.push(PipelineDslStep::Branch(branch));
        let join = self.lower_merge_step(&concat, join, &path)?;
        steps.push(PipelineDslStep::Merge(join));
        Ok(Some((steps, consumed)))
    }

    fn lower_row_chain(
        &mut self,
        chain: &serde_json::Value,
        path: &str,
    ) -> Result<Vec<PipelineDslStep>> {
        let steps = self.lower_pipeline_fragment(chain, path)?;
        if chain.is_array() && is_transform_chain(&steps) {
            return Ok(steps);
        }
        Err(DagMlError::GraphValidation(format!(
            "{path}: a chain of rows is a list of one or more X transforms"
        )))
    }
}

/// Whether the branch at `index` has the shape that a row branch lowers to.
pub(crate) fn routes_marked_rows(steps: &[PipelineDslStep], index: usize) -> bool {
    let (
        Some(PipelineDslStep::Tag(_)),
        PipelineDslStep::Branch(step),
        Some(PipelineDslStep::Merge(merge)),
    ) = (
        index.checked_sub(1).map(|before| &steps[before]),
        &steps[index],
        steps.get(index + 1),
    )
    else {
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
        && merge.merge_mode == "concat"
        && merge.output_as == PipelineDslMergeOutput::Features
        && !merge.include_original_data
        && merge.selectors.is_empty()
        && !merge.metadata.contains_key("feature_branches")
}

fn is_transform_chain(steps: &[PipelineDslStep]) -> bool {
    let is_transform = |step: &PipelineDslStep| matches!(step, PipelineDslStep::Transform(_));
    !steps.is_empty() && steps.iter().all(is_transform)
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

/// `features` and `concat` both put the rows of the two chains back together.
fn joins_rows(step: &serde_json::Value) -> bool {
    step.as_object()
        .is_some_and(|step| refuse_unread_keys(step, &["merge"], "", "merge").is_ok())
        && (step["merge"] == true
            || matches!(step["merge"].as_str(), Some("features" | "concat" | "auto")))
}

/// The tag step with its filter alone, when it holds the one filter of tag `name`.
fn named_tag(step: &Object, name: &serde_json::Value) -> Option<Object> {
    let mut step = step.clone();
    if let Some(declared) = step.shift_remove("tag_name") {
        return (declared == *name).then_some(step);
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
