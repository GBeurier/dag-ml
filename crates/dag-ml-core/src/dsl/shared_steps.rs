//! The steps after a branch. Until a merge, each branch has its own copy of them: they run as if
//! the recipe wrote them at the end of every branch.

use super::written_steps::for_each_node;
use super::*;

/// The step that a node is a copy of. The copies of one step have the same text.
pub(super) const SHARED_STEP: &str = "dsl_shared_model_path";

/// Copy the steps after each open branch of `lowered` in its branches. `origins` gives the place
/// in `values` of each step. `merge` is the next step, when it is one: it joins the last branch,
/// and the ones before it that it continues. Without it, `lowered` is the whole list.
pub(super) fn share_steps(
    lowered: &mut Vec<PipelineDslStep>,
    origins: &mut Vec<usize>,
    values: &[serde_json::Value],
    path: &str,
    merge: Option<&serde_json::Value>,
) -> Result<()> {
    let (merges, joins_sources) = (merge.is_some(), merge.is_some_and(joins_sources));
    let mut end = lowered.len();
    while let Some(position) = (0..end).rev().find(|at| is_open(lowered, *at)) {
        end = position;
        let written = |at: usize| &values[origins[at]];
        let after = position + 1..lowered.len();
        let PipelineDslStep::Branch(branch) = &lowered[position] else {
            unreachable!("only a branch is open");
        };
        let is_copy = branch.mode == PipelineDslBranchMode::Duplication;
        // Each branch joins its sources: this merge is one of the steps to copy.
        if is_copy && joins_sources {
            return Ok(());
        }
        if after.is_empty() {
            match merges && !is_copy {
                true => return Ok(()),
                false => continue,
            }
        }
        // The steps of the canonical form say themselves what they read.
        if written(position).get("branch").is_none()
            || after.clone().any(|at| written(at).get("kind").is_some())
        {
            continue;
        }
        let has_model = |branch: &PipelineDslBranch| branch.steps.iter().any(step_has_prediction);
        let has_models = branch.branches.iter().any(has_model);
        // A branch just after models is another set of branches beside them.
        if has_models && matches!(lowered[position + 1], PipelineDslStep::Branch(_)) {
            continue;
        }
        let at = format!("{path}[{}]", origins[position + 1]);
        let invalid = |detail: &str| DagMlError::GraphValidation(format!("{at} {detail}"));
        let by_source = branch.mode == PipelineDslBranchMode::BySource;
        let admitted = (is_copy || by_source)
            && branch.selector.is_none()
            && branch.branches.iter().all(|one| match by_source {
                true => !one.steps.is_empty(),
                false => one.selector.is_none(),
            });
        if !admitted {
            return Err(invalid("needs a merge before it: the branch gives other rows to each of its lists, so write the step in each list or after the merge"));
        }
        let several = branch.branches.len() > 1;
        let explicit = after.clone().any(|at| written(at).get("id").is_some());
        if several && explicit {
            return Err(invalid("cannot reuse one explicit id in several branches: remove the `id`, or write the step in each branch"));
        }
        let chooses = |one: &PipelineDslBranch| one.steps.iter().any(chooses);
        if branch.branches.iter().any(chooses)
            || (several && lowered[after.clone()].iter().any(self::chooses))
        {
            return Err(invalid("has a choice, or follows one inside a branch, and each copy would choose for itself: write the choice and the steps after it inside each branch"));
        }
        if lowered[after.clone()].iter().any(names_its_input) {
            return Err(invalid(
                "names its own input, so it cannot read the branches: write it inside each branch",
            ));
        }
        let mut tail = lowered.split_off(position + 1);
        for (step, origin) in tail.iter_mut().zip(origins.drain(position + 1..)) {
            let path = format!("{path}[{origin}]");
            let own = operator_step_node_kind(step).map(|(_, step)| step.id.clone());
            mark_copied(
                std::slice::from_mut(step),
                &|id| match own.as_ref() == Some(id) {
                    true => path.clone(),
                    false => id.to_string(),
                },
            );
        }
        let last = tail.pop_if(|step| matches!(step, PipelineDslStep::Branch(one) if one.mode == PipelineDslBranchMode::Duplication));
        let after_models = has_models || tail.iter().any(step_has_prediction);
        let Some(PipelineDslStep::Branch(branch)) = lowered.last_mut() else {
            unreachable!("the branch position was found above");
        };
        match last {
            Some(PipelineDslStep::Branch(last)) if is_copy && !after_models => {
                continue_with(branch, &tail, &last)?;
            }
            Some(_) if merges => {
                let detail = "is a second branch, and the merge after it would join both: write a merge, or no model, between the two branches";
                return Err(invalid(detail));
            }
            last => {
                tail.extend(last);
                for one in &mut branch.branches {
                    add_copy(one, &tail, several || !explicit)?;
                }
                if merges && !is_copy {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

/// Whether the step at this place is a branch that no merge ends. Plain branches go on after a
/// merge of sources.
fn is_open(steps: &[PipelineDslStep], at: usize) -> bool {
    let PipelineDslStep::Branch(branch) = &steps[at] else {
        return false;
    };
    let mut next = steps.get(at + 1);
    while let Some(PipelineDslStep::Sequential(list)) = next {
        next = list.steps.first();
    }
    match next {
        Some(PipelineDslStep::MergeModel(_)) => false,
        Some(PipelineDslStep::Merge(merge)) => {
            branch.mode == PipelineDslBranchMode::Duplication && merge.merge_mode == "sources"
        }
        _ => true,
    }
}

/// A list inside the list of steps, as a choice gives one, can hold the merge of a branch before
/// it. The steps of this list before that merge belong to the branch: give them to the outer list.
pub(super) fn with_outer_merges(values: &[serde_json::Value]) -> Vec<serde_json::Value> {
    let outer = |list: &[serde_json::Value]| {
        let of = |key: &str| list.iter().position(|step| step.get(key).is_some());
        of("merge").is_some_and(|merge| merge > 0 && of("branch").is_none_or(|at| at > merge))
    };
    let mut branches = false;
    let mut steps = Vec::with_capacity(values.len());
    for value in values {
        match value.as_array() {
            Some(list) if branches && outer(list) => steps.extend(with_outer_merges(list)),
            _ => steps.push(value.clone()),
        }
        branches |= value.get("branch").is_some();
    }
    steps
}

/// Whether this step joins the sources of the dataset, and no branches.
fn joins_sources(step: &serde_json::Value) -> bool {
    let Some(merge) = step.get("merge") else {
        return step.get("merge_sources").is_some();
    };
    let mode = merge.get("mode").unwrap_or(merge).as_str();
    matches!(mode, Some("sources" | "source"))
        || ["sources", "source"]
            .iter()
            .any(|key| merge.get(key).is_some())
}

/// Keep what the copies of these nodes are copies of. A copy of a copy keeps its first mark.
fn mark_copied(steps: &mut [PipelineDslStep], of: &dyn Fn(&NodeId) -> String) {
    for_each_node(steps, &mut |id, metadata| {
        let mark = metadata.entry(SHARED_STEP.into());
        mark.or_insert_with(|| of(id).into());
    });
}

/// Write a copy of these steps at the end of a branch, or of each branch that it ends with.
pub(super) fn add_copy(
    branch: &mut PipelineDslBranch,
    steps: &[PipelineDslStep],
    renames: bool,
) -> Result<()> {
    let mut copy = steps.to_vec();
    if renames {
        let ending = format!(".{}", branch.id);
        rewrite_branch_step_ids(&mut copy, &ending, &mut BTreeMap::new())?;
    }
    if let Some(PipelineDslStep::Branch(last)) = branch.steps.last_mut() {
        let mut inner = last.branches.iter_mut();
        return inner.try_for_each(|one| add_copy(one, &copy, true));
    }
    branch.steps.extend(copy);
    Ok(())
}

/// Continue each branch with `steps`, then with each branch of `last`. The first one varies
/// slowest.
fn continue_with(
    branch: &mut PipelineDslBranchStep,
    steps: &[PipelineDslStep],
    last: &PipelineDslBranchStep,
) -> Result<()> {
    let has_place = |(at, one): (usize, &PipelineDslBranch)| one.id == format!("branch_{at}");
    let listed = [&*branch, last]
        .iter()
        .all(|step| step.branches.iter().enumerate().all(has_place));
    for mut one in std::mem::take(&mut branch.branches) {
        mark_copied(&mut one.steps, &NodeId::to_string);
        for two in &last.branches {
            let name = match listed {
                true => format!("branch_{}", branch.branches.len()),
                false => format!("{}_{}", written_branch_name(&one), written_branch_name(two)),
            };
            let (id, written) = named_branch(&name, &branch.branches);
            let mut steps = [&one.steps[..], steps, &two.steps].concat();
            rewrite_branch_step_ids(&mut steps, &format!(".{id}"), &mut BTreeMap::new())?;
            let metadata = one.metadata.iter().chain(&two.metadata);
            let metadata = metadata.filter(|(key, _)| *key != BRANCH_NAME);
            let metadata = metadata.map(|(key, value)| (key.clone(), value.clone()));
            branch.branches.push(PipelineDslBranch {
                id,
                selector: None,
                metadata: metadata.chain(written).collect(),
                steps,
            });
        }
    }
    Ok(())
}

/// Whether a step chooses one of several pipelines.
fn chooses(step: &PipelineDslStep) -> bool {
    match step {
        PipelineDslStep::Generator(_) => true,
        PipelineDslStep::ConcatTransform(step) => {
            !step.variants.is_empty() || !step.param_generators.is_empty()
        }
        PipelineDslStep::Merge(step) => {
            !step.variants.is_empty() || !step.param_generators.is_empty()
        }
        PipelineDslStep::MergeModel(step) => {
            !step.variants.is_empty() || !step.param_generators.is_empty()
        }
        PipelineDslStep::Sequential(step) => step.steps.iter().any(chooses),
        PipelineDslStep::Branch(step) => {
            let mut branches = step.branches.iter();
            branches.any(|branch| branch.steps.iter().any(chooses))
        }
        step => operator_step_node_kind(step).is_some_and(|(_, step)| {
            !step.variants.is_empty() || !step.param_generators.is_empty()
        }),
    }
}

fn names_its_input(step: &PipelineDslStep) -> bool {
    operator_step_node_kind(step).is_some_and(|(_, step)| step.model_input.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn graph(recipe: &Value) -> Result<GraphSpec> {
        let spec = parse_pipeline_dsl_json(&serde_json::to_vec(recipe).unwrap())?;
        compile_pipeline_dsl(&spec)
    }

    /// Each model and each merge with the operators that lead to it.
    fn paths(recipe: Value) -> Vec<String> {
        fn of(graph: &GraphSpec, id: &NodeId) -> String {
            let node = graph.nodes.iter().find(|node| node.id == *id).unwrap();
            let name = node
                .operator
                .as_ref()
                .and_then(|one| one["class"].as_str().or(one.as_str()));
            let name = name.map_or_else(|| format!("{:?}", node.kind), str::to_string);
            let read = graph.edges.iter().filter(|edge| edge.target.node_id == *id);
            let read = read
                .map(|edge| of(graph, &edge.source.node_id))
                .collect::<Vec<_>>();
            match &read[..] {
                [] => name,
                [one] => format!("{one} > {name}"),
                many => format!("({}) > {name}", many.join(" + ")),
            }
        }
        let graph = graph(&recipe).unwrap_or_else(|error| panic!("{recipe}: {error}"));
        graph.validate().unwrap();
        let models = graph
            .nodes
            .iter()
            .filter(|node| node.kind == NodeKind::Model);
        let mut paths = models.map(|node| of(&graph, &node.id)).collect::<Vec<_>>();
        paths.sort();
        paths
    }

    #[test]
    fn each_branch_has_the_steps_up_to_the_merge() {
        let branch = json!({"branch": {"s": ["SNV"], "m": ["MSC"]}});
        let (ridge, features) = (json!({"model": "Ridge"}), json!({"merge": "features"}));
        let both = |path: &str| {
            ["MSC", "SNV"]
                .map(|first| format!("{first} > {path}"))
                .to_vec()
        };
        assert_eq!(paths(json!([branch, "PCA", ridge])), both("PCA > Ridge"));
        let mut two = [both("Ridge"), both("PCA > Lasso")].concat();
        two.sort();
        assert_eq!(
            paths(json!([branch, ridge, "PCA", {"model": "Lasso"}])),
            two
        );
        let excluded = paths(json!([branch, {"exclude": "Tall"}, ridge]));
        assert_eq!(excluded, both("Tall > Ridge"));
        // The merge joins the branches after the step.
        let joined = paths(json!([branch, "PCA", features, ridge]));
        assert_eq!(joined, ["(MSC > PCA + SNV > PCA) > FeatureJoin > Ridge"]);
    }

    /// A choice of complete ends gives a list in the list of steps.
    #[test]
    fn a_merge_in_an_inner_list_ends_the_branch() {
        let branch = json!({"branch": {"s": ["SNV"], "m": ["MSC"]}});
        let (ridge, features) = (json!({"model": "Ridge"}), json!({"merge": "features"}));
        assert_eq!(
            paths(json!([branch, [features, ridge]])),
            paths(json!([branch, features, ridge]))
        );
        assert_eq!(
            paths(json!([branch, ["PCA", features, ridge]])),
            paths(json!([branch, "PCA", features, ridge]))
        );
        assert_eq!(
            paths(json!([branch, ["PCA", ridge]])),
            paths(json!([branch, "PCA", ridge]))
        );
    }

    /// A branch after other steps continues each branch before it, as one just after it does.
    #[test]
    fn a_second_branch_continues_the_first_one() {
        let branch = json!({"branch": {"s": ["SNV"], "m": ["MSC"]}});
        let second = json!({"branch": {"p": ["PCA"], "g": ["SG"]}});
        let ridge = json!({"model": "Ridge"});
        assert_eq!(
            paths(json!([branch, "D1", second, ridge])),
            [
                "MSC > D1 > PCA > Ridge",
                "MSC > D1 > SG > Ridge",
                "SNV > D1 > PCA > Ridge",
                "SNV > D1 > SG > Ridge"
            ]
        );
        let joined = json!([branch, "D1", second, {"merge": {"features": ["s_g"]}}, ridge]);
        assert_eq!(paths(joined), ["SNV > D1 > SG > FeatureJoin > Ridge"]);
        let models = json!([branch, ridge, second, {"merge": "features"}, ridge]);
        let error = graph(&models).unwrap_err().to_string();
        assert!(error.contains("would join both"), "{error}");
    }

    /// A merge joins every branch before it, and the steps of each copy have their own names.
    #[test]
    fn a_stack_reads_the_models_of_both_branches() {
        let pair = |name: &str| json!([name, {"model": "Ridge"}]);
        let recipe = json!([
            {"branch": [["SNV"], ["MSC"]]},
            {"concat_transform": ["PCA", "SG"]},
            {"branch": [pair("D1"), pair("D2")]},
            {"merge": "predictions"},
            {"model": "Meta"}
        ]);
        let read = |first: &str, last: &str| {
            format!("({first} > PCA + {first} > SG) > FeatureJoin > {last} > Ridge")
        };
        let bases = [("SNV", "D1"), ("SNV", "D2"), ("MSC", "D1"), ("MSC", "D2")];
        let bases = bases.map(|(first, last)| read(first, last));
        let meta = format!("({}) > Meta", bases.join(" + "));
        assert!(paths(recipe).contains(&meta));
    }
}
