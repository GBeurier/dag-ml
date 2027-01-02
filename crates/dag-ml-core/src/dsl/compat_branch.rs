//! nirs4all branches that send every row to one of two chains by the mark of a
//! filter (`by_filter`, `by_tag`), or to the chain of its group in a metadata
//! column (`by_metadata`), and join the rows of the chains again.

use super::*;

/// The option of a branch by metadata: the training rows that a group needs to have a branch.
pub(super) const MIN_SAMPLES: &str = "min_samples";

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
        let label = branch_label(&values[position], &at)?;
        let (by, option) = match branch.contains_key("by_filter") {
            true => ("by_filter", "names"),
            false => ("by_tag", "values"),
        };
        refuse_unread_keys(branch, &[by, option, "steps"], &format!("{at}.branch"), by)?;
        let written = &branch["steps"];
        let ends = |chain: &serde_json::Value| {
            let last = chain.as_array().and_then(|steps| steps.last());
            is_compat_model_value(last.unwrap_or(chain))
        };
        if ends(written)
            || written
                .as_object()
                .is_some_and(|all| all.values().any(ends))
        {
            return Err(invalid("a branch by filter or by tag holds X transforms and no model. For a model that does not learn from the flagged rows, write {\"exclude\": <filter>} before the model"));
        }
        let names = branch_names(branch).ok_or_else(|| {
            invalid("names must list two different names, the kept rows first; values must give one name to false (row not flagged) and one to true")
        })?;
        let tag = match (tag, branch.get("by_filter")) {
            (Some(step), _) => named_tag(step, &branch["by_tag"]),
            (None, Some(filter)) => Some(Object::from_iter([("tag".to_string(), filter.clone())])),
            (None, None) => None,
        };
        let tag = tag.ok_or_else(|| {
            invalid("by_tag needs the step of its tag before the branch, with its name: {\"tag\": {\"<name>\": <filter>}}. A filter without a name has the name of its class. Only the split can stand between them")
        })?;
        for at in splits {
            self.consume_side_effect_step(&values[at], &format!("{path}[{at}]"), false)?;
        }
        let merge = next_step_index(values, position)
            .filter(|next| joins_rows(&values[*next]))
            .ok_or_else(|| invalid("a branch by filter or by tag needs {\"merge\": \"features\"} or {\"merge\": \"concat\"} just after it"))?;
        let tag_path = format!("{path}[{index}]");
        // The other tags of the step only annotate the rows.
        let mut steps = match branch
            .get("by_tag")
            .and_then(|name| other_tags(&values[index], name))
        {
            Some(others) => self.lower_tag_steps(&others, &tag_path)?,
            None => Vec::new(),
        };
        let filter = &tag["tag"];
        let tag = self.compat_operator_step(Some(&tag), "tag", filter, None, None, &tag_path)?;
        steps.push(PipelineDslStep::Tag(tag));
        self.mark(&mut steps, path, index);
        let consumed = merge - index + 1;
        let Some(chains) = branch["steps"].as_object() else {
            // One chain for every row: the tag only annotates them.
            let at = format!("{at}.branch.steps");
            steps.extend(self.lower_row_chain(&branch["steps"], &at, None)?);
            self.mark(&mut steps, path, position);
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
            let (id, metadata) = named_branch(name, &branches);
            branches.push(PipelineDslBranch {
                id,
                selector: Some(serde_json::json!({ "tag": mark })),
                metadata,
                steps: self.lower_row_chain(chain, &format!("{at}.branch.steps.{key}"), None)?,
            });
        }
        let branch = PipelineDslBranchStep {
            mode: PipelineDslBranchMode::ByTag,
            selector: None,
            metadata: label,
            branches,
        };
        steps.extend(self.join_chains(branch, path, [position, merge])?);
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
        let label = branch_label(&values[index], &at)?;
        let at = format!("{at}.branch");
        let read = ["by_metadata", "steps", "values", MIN_SAMPLES];
        refuse_unread_keys(branch, &read, &at, "by_metadata")?;
        let refuse = |detail: String| DagMlError::GraphValidation(format!("{at}: {detail}"));
        let given = |key: &str| branch.get(key).filter(|value| !value.is_null());
        let least = match given(MIN_SAMPLES).map(serde_json::Value::as_u64) {
            None => None,
            Some(Some(count)) => Some(count),
            Some(None) => return Err(refuse(format!("`{MIN_SAMPLES}` is a number of rows"))),
        };
        let grouped = given("values").map(|values| {
            let groups = values.as_object().filter(|groups| !groups.is_empty());
            groups.ok_or_else(|| {
                refuse(
                    "`values` gives the values of each group: {\"north\": [\"A\", \"B\"]}".into(),
                )
            })
        });
        let grouped = grouped.transpose()?;
        let next = next_step_index(values, index);
        let merge = next.unwrap_or(index);
        if next.is_some_and(|next| !joins_rows(&values[next])) {
            return Err(DagMlError::GraphValidation(format!("{at}: a branch by metadata needs {{\"merge\": \"features\"}} or {{\"merge\": \"concat\"}} just after it, then one model. With one model for each group, the branch or {{\"merge\": \"concat\"}} is the last step")));
        }
        let ends = next.is_none_or(|merge| {
            is_concat(&values[merge]["merge"]) && next_step_index(values, merge).is_none()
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
            metadata: label,
            branches: Vec::new(),
        };
        if let Some(count) = least {
            step.metadata.insert(MIN_SAMPLES.into(), count.into());
        }
        if let Some(grouped) = grouped {
            let chains = branch["steps"].as_object();
            let other = |names: &Object, others: &Object| {
                names
                    .keys()
                    .find(|name| !others.contains_key(*name))
                    .cloned()
            };
            if let Some(chains) = chains {
                if let Some(name) = other(grouped, chains).or_else(|| other(chains, grouped)) {
                    let detail = "is in one of `values` and `steps` only: both name each group";
                    return Err(refuse(format!("`{name}` {detail}")));
                }
            }
            let names = grouped.keys().cloned().map(serde_json::Value::from);
            let names = names.collect::<Vec<_>>();
            let mut placed = BTreeMap::new();
            for (name, suffix) in names.iter().zip(fanout_value_suffixes(&names)?) {
                let name = name.as_str().unwrap_or_default();
                let taken = match &grouped[name] {
                    serde_json::Value::Array(values) => values.clone(),
                    value => vec![value.clone()],
                };
                for value in &taken {
                    let text = value
                        .cell_text()
                        .filter(|_| !value.is_object() && !value.is_array());
                    let text = text.ok_or_else(|| {
                        refuse(format!(
                            "the group `{name}` has {value}, which is no value of a cell"
                        ))
                    })?;
                    if let Some(other) = placed.insert(text.clone(), name) {
                        return Err(refuse(format!(
                            "the value `{text}` is in `{other}` and `{name}`"
                        )));
                    }
                }
                let (steps, at) = match chains {
                    Some(chains) => (&chains[name], format!("{at}.steps.{name}")),
                    None => (&branch["steps"], format!("{at}.steps")),
                };
                let steps = self.lower_row_chain(steps, &at, Some(ends))?;
                let selector = branch_selector_for_value(
                    BranchViewMode::ByMetadata,
                    Some(column),
                    &taken.into(),
                );
                let id = format!("{id}__{suffix}");
                step.branches.push(chain(id, Some(selector), steps));
            }
        } else if let Some(chains) = branch["steps"].as_object() {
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
        let steps = self.join_chains(step, path, [index, merge])?;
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
        let label = branch_label(step, &at)?;
        let at = format!("{at}.branch");
        let read = ["by_source", "steps", MISSING_SOURCES, TARGET_POLICY];
        refuse_unread_keys(branch, &read, &at, "by_source")?;
        self.set_missing_sources(branch, &at)?;
        match branch.get(TARGET_POLICY) {
            None => {}
            Some(policy) if policy == "complete" => {}
            Some(policy) => {
                let detail = format!("{at}.{TARGET_POLICY}: {policy} is not `complete`, the rule of every model. For targets that lack values, run the recipe once for each target");
                return Err(DagMlError::GraphValidation(detail));
            }
        }
        if branch["by_source"] != true && branch["by_source"] != "auto" {
            return Err(DagMlError::GraphValidation(format!(
                "{at}.by_source must be true; `steps` names the sources"
            )));
        }
        let mut branches = Vec::new();
        if let Some(chains) = branch["steps"].as_object() {
            for (name, chain) in chains {
                let (id, metadata) = named_branch(name, &branches);
                branches.push(PipelineDslBranch {
                    id,
                    selector: Some(serde_json::json!({ "source": name })),
                    metadata,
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
            metadata: label,
            branches,
        })
    }

    /// The branch, then the join that puts the features or the predictions of the rows
    /// of its chains together, which are the values at these places.
    fn join_chains(
        &mut self,
        branch: PipelineDslBranchStep,
        path: &str,
        [position, merge]: [usize; 2],
    ) -> Result<[PipelineDslStep; 2]> {
        let at = &format!("{path}[{merge}]");
        let models = matches!(&branch.branches[..], [chain, ..] if is_model_chain(&chain.steps));
        let joined = if models { "predictions" } else { "features" };
        let concat = [("merge", "concat"), ("output_as", joined)];
        let concat = Object::from_iter(concat.map(|(key, value)| (key.to_string(), value.into())));
        let branch = PipelineDslStep::Branch(branch);
        let join = compat_merge(&concat, std::slice::from_ref(&branch), true, at)?;
        let join = self.lower_merge_step(&concat, join, at)?;
        let mut steps = [branch, PipelineDslStep::Merge(join)];
        self.mark(&mut steps[..1], path, position);
        self.mark(&mut steps[1..], path, merge);
        Ok(steps)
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

/// The label of a step that holds a branch and nothing else.
fn branch_label(
    step: &serde_json::Value,
    path: &str,
) -> Result<BTreeMap<String, serde_json::Value>> {
    let Some(step) = step.as_object() else {
        return Ok(BTreeMap::new());
    };
    refuse_unread_keys(step, &["branch", "name"], path, "branch")?;
    let name = optional_object_field::<String>(step, "name")?;
    let name = name.map(|name| ("dsl_name".to_string(), name.into()));
    Ok(name.into_iter().collect())
}

/// Remove the branches of the groups with fewer training rows than their `min_samples`.
pub(super) fn drop_small_groups(
    steps: &mut [PipelineDslStep],
    relations: &crate::relation::Relations,
    path: &str,
) -> Result<()> {
    for step in steps {
        let step = match step {
            PipelineDslStep::Sequential(step) => {
                drop_small_groups(&mut step.steps, relations, path)?;
                continue;
            }
            PipelineDslStep::Branch(step) => step,
            _ => continue,
        };
        for branch in &mut step.branches {
            drop_small_groups(&mut branch.steps, relations, path)?;
        }
        let Some(least) = step.metadata.remove(MIN_SAMPLES) else {
            continue;
        };
        let least = least.as_u64().unwrap_or_default();
        if is_auto_separation_branch(step) {
            // The host left the rows of the small groups out of the run.
            let column = step.selector.as_ref().and_then(selector_metadata_key);
            let cells = |row: &crate::relation::SampleRelation| {
                row.metadata.get(column.as_deref()?)?.cell_text()
            };
            let mut counts = BTreeMap::new();
            for cell in relations.records.iter().filter_map(cells) {
                *counts.entry(cell).or_insert(0_u64) += 1;
            }
            if let Some((group, rows)) = counts.iter().find(|(_, rows)| **rows < least) {
                let detail = format!("the group `{group}` has {rows} training rows, and `{MIN_SAMPLES}` asks for {least}");
                return Err(DagMlError::GraphValidation(format!("{path}: {detail}")));
            }
            continue;
        }
        let kept = step.branches.iter().map(|branch| {
            let Some((column, values)) = metadata_group(step, branch) else {
                return true;
            };
            if relations.records.is_empty() {
                return true;
            }
            let cells = relations.records.iter();
            let cells = cells.filter_map(|row| row.metadata.get(&column)?.cell_text());
            cells.filter(|cell| values.contains(cell)).count() as u64 >= least
        });
        let mut kept = kept.collect::<Vec<_>>().into_iter();
        step.branches.retain(|_| kept.next() == Some(true));
        if step.branches.is_empty() {
            let detail = format!("no group of the branch has {least} training rows");
            return Err(DagMlError::GraphValidation(format!("{path}: {detail}")));
        }
    }
    Ok(())
}

/// The metadata column and the values, as text, that one explicit branch selects.
pub(crate) fn metadata_group(
    step: &PipelineDslBranchStep,
    branch: &PipelineDslBranch,
) -> Option<(String, Vec<String>)> {
    let selector = branch_view_selector_by_metadata(step.selector.as_ref(), branch).ok()?;
    let mut metadata = selector.metadata.into_iter();
    match (metadata.next()?, metadata.next()) {
        ((column, serde_json::Value::Array(values)), None) => {
            let texts = values.iter().map(CellText::cell_text);
            Some((column, texts.collect::<Option<_>>()?))
        }
        ((column, value), None) if !value.is_object() => {
            value.cell_text().map(|text| (column, vec![text]))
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

/// `concat`, also written `{"concat": true}`.
fn is_concat(merge: &serde_json::Value) -> bool {
    merge == "concat" || *merge == serde_json::json!({"concat": true})
}

/// `features` and `concat` both put the rows of the chains back together.
fn joins_rows(step: &serde_json::Value) -> bool {
    step.as_object()
        .is_some_and(|step| refuse_unread_keys(step, &["merge"], "", "merge").is_ok())
        && (is_auto_merge(&step["merge"])
            || is_concat(&step["merge"])
            || step["merge"] == "features")
}

fn is_split(value: &serde_json::Value) -> bool {
    value.get("split").is_some()
        || compat_plain_operator_kind(value) == CompatPlainOperatorKind::Split
}

/// The tag step without the filter `name`, when it names others.
fn other_tags(step: &serde_json::Value, name: &serde_json::Value) -> Option<Object> {
    let mut step = step.as_object()?.clone();
    if let Some(filters) = step.get_mut("tag")?.as_array_mut() {
        filters.retain(|filter| !is_class_of(filter, name));
        return (!filters.is_empty()).then_some(step);
    }
    let filters = step.get_mut("tag")?.as_object_mut()?;
    filters.shift_remove(name.as_str()?)?;
    (!filters.is_empty()).then_some(step)
}

/// Whether `name` is the class of a filter without a name. `SpectralQualityFilter` is the class
/// of the method `spectral_quality`.
fn is_class_of(filter: &serde_json::Value, name: &serde_json::Value) -> bool {
    let plain = |class: &str| {
        let class = class.rsplit(['.', ':']).next().unwrap_or(class);
        let class = class.replace('_', "").to_lowercase();
        class.trim_end_matches("filter").to_string()
    };
    let class = compat_plain_operator_ref(filter).map(plain);
    class.is_some() && class == name.as_str().map(plain)
}

/// The tag step with the filter `name` alone.
fn named_tag(step: &Object, name: &serde_json::Value) -> Option<Object> {
    let mut step = step.clone();
    if let Some(declared) = step.shift_remove("tag_name") {
        return (declared == *name).then_some(step);
    }
    // A filter can hold the name of its tag.
    if let Some(declared) = step["tag"].pointer("/params/tag_name") {
        return (declared == name).then_some(step);
    }
    if is_class_of(&step["tag"], name) {
        return Some(step);
    }
    let filter = match &step["tag"] {
        serde_json::Value::Array(filters) => {
            let mut filters = filters.iter().filter(|filter| is_class_of(filter, name));
            filters.next().filter(|_| filters.next().is_none())?.clone()
        }
        tag => tag.as_object()?.get(name.as_str()?)?.clone(),
    };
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
