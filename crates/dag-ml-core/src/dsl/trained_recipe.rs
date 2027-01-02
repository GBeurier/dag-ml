//! The recipe of one trained model: its variant, with the values that the searches chose. It has
//! no generator and no search, and a training from it gives this model alone.
//!
//! The steps are those of the user. Each model, each step with a chosen value, each merge and each
//! branch gets a mark. The parser gives a place in the graph to the marks, and the steps without a
//! place belong to other models.

use std::collections::VecDeque;

use serde_json::{json, Map, Value};

use super::fanout::CellText;
use super::finetune::{chosen_params, refuse_finetune};
use super::group_choices::{ends_in_candidates, GroupNames};
use super::host_changes::{Hidden, HostSteps};
use super::training_finals::keep_models;
use super::training_request::{invalid, refuse, whole_numbers, GROUP_NAMES};
use super::tuning_steps::CHOICE_METADATA_KEY;
use super::written_steps::for_each_node;
use super::*;

use crate::collect_compat_dsl_warnings;
use crate::generation::template::TemplateValue;
use crate::graph::NodeSpec;
use crate::plan::ExecutionPlan;

/// The mark of a step, in its metadata. It leaves before the recipe does.
const MARK: &str = "dsl_trained_step";
/// The first step of a marked branch.
const BRANCH_MARK: &str = "branch_mark";
/// The head of the id of this step.
const BRANCH_MARK_ID: &str = "branch_mark:";
/// The places of the operators of a step that is no model.
const OPERATORS: [&str; 10] = [
    "preprocessing",
    "processing",
    "transform",
    "y_processing",
    "y_transform",
    "sample_augmentation",
    "feature_augmentation",
    "augmentation",
    "filter",
    "step",
];

impl DslTrainingRecipe {
    /// The recipe of the model that `plan` holds, which is the effective plan of a training or of
    /// a file. `self` is the recipe of this training. `model` is one of the models that the last
    /// one reads, when this one is meant; a model of one group means those of all the groups.
    ///
    /// It has the steps of the model alone, with the chosen values in their parameters. What a
    /// step chooses inside its fit stays a choice of this step. A recipe with one pipeline and no
    /// search comes out as it is.
    pub fn of_trained_model(&self, plan: &ExecutionPlan, model: Option<&NodeId>) -> Result<Self> {
        let graph = &plan.graph_plan.graph;
        let survivors = plan.campaign.metadata.get(DSL_SURVIVORS_METADATA_KEY);
        let groups = survivors.and_then(|record| record.get(GROUP_NAMES));
        let groups = groups.map(GroupNames::deserialize).transpose()?;
        let mut recipe = self.clone();
        let mut dsl = serde_json::to_value(&self.dsl)?;
        let hidden = HostSteps::hide(HostSteps::of(&plan.campaign.metadata, self)?, &mut dsl);
        if !hidden.is_empty() {
            recipe.dsl = serde_json::from_value(dsl)?;
        }
        let mut recipe = recipe.with_searched_steps()?;
        if let Some(names) = &groups {
            names.write(&mut recipe.dsl)?;
        }
        let (index, choices) = (Self::trained_pipeline(graph)?, recorded_choices(plan));
        let (template, _) = recipe.template()?;
        let page = template.page(index, Some(index.saturating_add(1)));
        let page = page.map_err(|error| refuse("dsl", "generation", error))?;
        let variant = page.variants.into_iter().next();
        let variant = variant.filter(|variant| {
            let own = serde_json::to_value(&variant.choices).map(whole_numbers);
            choices.is_none_or(|choices| own.is_ok_and(|own| own == *choices))
        });
        let variant = variant.ok_or_else(unknown_pipeline)?;
        let mut dsl = serde_json::to_value(&variant.value)?;
        let searches = !self.refit.refits() && holds_search(&dsl);
        if searches {
            let detail = "each fold chose its own parameters, and without a final model (`refit: false`) no parameters are those of the model";
            return Err(refuse_finetune("dsl", detail));
        }
        if let Some(steps) = pipeline_mut(&mut dsl) {
            let taken = std::mem::take(steps);
            *steps = TrainedSteps::of(
                taken,
                (plan, &nodes_of(graph, model)?),
                recipe.tuning.as_ref(),
                groups.is_some(),
                &hidden,
            )?;
        }
        hidden.show(&mut dsl, false);
        let selection = recipe.selection.clone();
        let searched = recipe
            .tuning
            .as_ref()
            .filter(|own| own.intervals().is_none());
        let selection = selection.or_else(|| {
            Some(DslSelectionOptions {
                metric: searched?.metric.clone()?,
                objective: searched?.direction,
            })
        });
        let same = dsl == serde_json::to_value(&self.dsl)?;
        Ok(Self {
            dsl: if same {
                self.dsl.clone()
            } else {
                serde_json::from_value(dsl)?
            },
            selection,
            tuning: None,
            refit: DslRefit::Best(self.refit.refits()),
            // The places of the charts are those of the steps before.
            charts: if same { recipe.charts } else { Vec::new() },
            transfer: None,
            ..recipe
        })
    }
}

fn unknown_pipeline() -> DagMlError {
    invalid("the recipe does not give the pipeline of the trained model")
}

/// The nodes of the trained model: all of them, or those that lead to `model`.
fn nodes_of<'a>(graph: &'a GraphSpec, model: Option<&NodeId>) -> Result<Vec<&'a NodeSpec>> {
    let Some(model) = model else {
        return Ok(graph.nodes.iter().collect());
    };
    let node = graph.nodes.iter().find(|node| node.id == *model);
    let node = node.ok_or_else(|| invalid(format!("the trained model has no step `{model}`")))?;
    let view = node.metadata.get("dsl_branch_view_plan");
    if view.is_some_and(|view| view["selector"].get("metadata").is_some()) {
        return nodes_of(graph, None);
    }
    let (mut read, mut open) = (BTreeSet::new(), vec![model]);
    while let Some(id) = open.pop() {
        if read.insert(id) {
            let edges = graph.edges.iter();
            let edges = edges.filter(|edge| edge.target.node_id == *id);
            open.extend(edges.map(|edge| &edge.source.node_id));
        }
    }
    let nodes = graph.nodes.iter();
    Ok(nodes.filter(|node| read.contains(&node.id)).collect())
}

/// The choices of the trained pipeline, as the training recorded them.
fn recorded_choices(plan: &ExecutionPlan) -> Option<&Value> {
    let nodes = &plan.graph_plan.graph.nodes;
    let labels = nodes
        .iter()
        .find_map(|node| node.metadata.get("dsl_generator_labels"));
    let label = labels.and_then(|labels| labels.get(0)?.as_str()?.strip_prefix("survivor"));
    let place = label.map_or(Some(0), |place| place.parse::<usize>().ok())?;
    plan.campaign.metadata.get(DSL_SURVIVORS_METADATA_KEY)?["choices"].get(place)
}

/// The steps of a recipe, in its list or in its object.
pub(super) fn pipeline_mut(dsl: &mut Value) -> Option<&mut Vec<Value>> {
    match dsl {
        Value::Array(steps) => Some(steps),
        Value::Object(fields) => {
            let mut keys = ["pipeline", "steps"].into_iter();
            let key = keys.find(|key| fields.contains_key(*key))?;
            fields.get_mut(key)?.as_array_mut()
        }
        _ => None,
    }
}

fn holds_search(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.iter().any(holds_search),
        Value::Object(fields) => {
            let own = fields.get("finetune_params");
            own.is_some_and(|own| !own.is_null())
                || fields.iter().any(|(key, value)| {
                    !["params", "metadata"].contains(&key.as_str()) && holds_search(value)
                })
        }
        _ => false,
    }
}

/// Whether a step is a model that the recipe names as one.
fn is_model(step: &Value) -> bool {
    let kind = step.get("kind").and_then(Value::as_str);
    matches!(kind, Some("model" | "merge_model")) || is_compat_model_value(step)
}

/// The branch of a step, and whether its groups are marked rows, groups or sources.
fn branch_of(step: &mut Value) -> Option<(&mut Value, bool)> {
    let key = if step.get("kind").is_some() {
        "branches"
    } else {
        "branch"
    };
    let branch = step.get_mut(key)?;
    let grouped = branch
        .as_object()
        .is_some_and(|branch| branch.keys().any(|key| key.starts_with("by_")));
    Some((branch, grouped))
}

/// Give to `visit` each list of steps of a branch.
fn for_each_list(
    branch: &mut Value,
    visit: &mut dyn FnMut(&mut Value) -> Result<()>,
) -> Result<()> {
    let steps = |item: &mut Value, visit: &mut dyn FnMut(&mut Value) -> Result<()>| {
        let key = ["steps", "pipeline"]
            .into_iter()
            .find(|key| item.get(*key).is_some());
        match key {
            Some(key) => visit(&mut item[key]),
            None => visit(item),
        }
    };
    match branch {
        Value::Array(items) => items.iter_mut().try_for_each(|item| steps(item, visit)),
        Value::Object(fields) if fields.keys().any(|key| key.starts_with("by_")) => {
            match fields.get_mut("steps") {
                Some(Value::Object(lists)) => lists.values_mut().try_for_each(visit),
                Some(list) => visit(list),
                None => Ok(()),
            }
        }
        Value::Object(fields) => match fields.get_mut("branches") {
            Some(Value::Array(items)) => items.iter_mut().try_for_each(|item| steps(item, visit)),
            _ => fields.values_mut().try_for_each(visit),
        },
        _ => Ok(()),
    }
}

/// Write a mark in each step that the trained model can have or not, or that can have a chosen
/// value. `named` are the names of the searched steps.
struct Marks<'a> {
    named: &'a BTreeSet<&'a str>,
    count: usize,
}

impl Marks<'_> {
    fn mark(&mut self, bare: bool) -> Value {
        self.count += 1;
        json!({"at": self.count - 1, "bare": bare})
    }

    fn list(&mut self, steps: &mut Value) -> Result<()> {
        match steps {
            Value::Array(items) => {
                let mut by_rows = false;
                for step in items.iter_mut() {
                    // The join of the groups has no options.
                    if !(by_rows && step.get("merge").is_some()) {
                        self.step(step)?;
                    }
                    by_rows = branch_of(step).is_some_and(|(branch, grouped)| {
                        grouped && branch.get("by_source").is_none()
                    });
                }
                Ok(())
            }
            step => self.step(step),
        }
    }

    fn step(&mut self, step: &mut Value) -> Result<()> {
        if step.is_array() {
            return self.list(step);
        }
        let canonical = step.get("kind").is_some();
        if let Some((branch, grouped)) = branch_of(step) {
            return for_each_list(branch, &mut |steps| {
                self.list(steps)?;
                if grouped {
                    return Ok(());
                }
                // A first step says whether the trained model has this branch.
                let id = format!("{BRANCH_MARK_ID}{}", self.count);
                let bare = !steps.is_array();
                let mark = self.mark(bare);
                let key = if canonical { "operator" } else { "transform" };
                let mut first = json!({"id": id, key: BRANCH_MARK, "metadata": {MARK: mark}});
                if canonical {
                    first["kind"] = "transform".into();
                }
                let steps = steps_of(steps);
                steps.insert(0, first);
                Ok(())
            });
        }
        if let Some(inner) = step.get_mut("step").filter(|inner| inner.is_array()) {
            return self.list(inner);
        }
        let name = step.get("name").and_then(Value::as_str);
        let named = name.is_some_and(|name| self.named.contains(name));
        let model = is_model(step);
        if !(model || named || step.get("merge").is_some()) {
            return Ok(());
        }
        let bare = model && !canonical && step.get("model").is_none();
        if bare {
            *step = json!({"model": step.take()});
        }
        let mark = self.mark(bare);
        let fields = step.as_object_mut().expect("an object has a key");
        let metadata = fields.entry("metadata").or_insert(Value::Null);
        if metadata.is_null() {
            *metadata = json!({});
        }
        if let Value::Object(metadata) = metadata {
            metadata.insert(MARK.into(), mark);
        }
        Ok(())
    }
}

/// The steps of a branch as a list.
fn steps_of(steps: &mut Value) -> &mut Vec<Value> {
    if !steps.is_array() {
        *steps = Value::Array(vec![steps.take()]);
    }
    steps.as_array_mut().expect("a list")
}

/// The place of a mark, and whether the step was an operator alone.
fn take_mark(step: &mut Value) -> Option<(usize, bool)> {
    let metadata = step.get_mut("metadata")?.as_object_mut()?;
    let mark = metadata.shift_remove(MARK)?;
    if metadata.is_empty() {
        step.as_object_mut()?.shift_remove("metadata");
    }
    Some((mark["at"].as_u64()? as usize, mark["bare"] == true))
}

/// The place of the mark of a step.
fn mark_of(step: &Value) -> Option<usize> {
    let mark = step.get("metadata")?.get(MARK)?;
    Some(mark["at"].as_u64()? as usize)
}

/// The values that a trained step has, and the group or the source whose rows it reads.
struct TrainedStep<'a> {
    node: &'a NodeSpec,
    params: &'a BTreeMap<String, Value>,
    group: Option<String>,
}

struct TrainedSteps<'a> {
    /// The trained steps of each mark. A branch or a source can have a copy.
    steps: BTreeMap<usize, Vec<TrainedStep<'a>>>,
    /// The marks that the trained model has.
    kept: BTreeSet<usize>,
    /// The marks that the parser gives to the step after them: the merge of a stack is a part of
    /// its model.
    joined: BTreeSet<usize>,
    /// Some steps belong to other models.
    prunes: bool,
    tuning: Option<&'a DslTuningOptions>,
    /// The groups chose for themselves, so their lists are apart.
    apart: bool,
    /// The branch whose copy of the steps after the branches is written now.
    copy: Option<usize>,
    /// The only source of the model, when each source gives a model.
    source: Option<String>,
}

impl<'a> TrainedSteps<'a> {
    /// The steps of the model of `plan` among those of its pipeline.
    fn of(
        steps: Vec<Value>,
        (plan, nodes): (&'a ExecutionPlan, &[&'a NodeSpec]),
        tuning: Option<&'a DslTuningOptions>,
        apart: bool,
        hidden: &Hidden,
    ) -> Result<Vec<Value>> {
        let paths = tuning.iter().flat_map(|tuning| tuning.space.keys());
        let named = paths.filter_map(|path| Some(path.split_once('.')?.0));
        let named = named.collect::<BTreeSet<_>>();
        let mut marks = Marks {
            named: &named,
            count: 0,
        };
        let mut steps = Value::Array(steps);
        marks.list(&mut steps)?;
        let mut parsed = parse(&steps, hidden)?;
        let mut places = BTreeMap::new();
        for_each_node(&mut parsed.steps, &mut |id, metadata| {
            let mark = metadata.get(MARK).and_then(|mark| mark["at"].as_u64());
            places.insert(id.clone(), mark.map(|mark| mark as usize));
        });
        let (mut trained, mut found) = (BTreeMap::<_, Vec<_>>::new(), BTreeSet::new());
        for node in nodes {
            let Some(id) = written_id(&node.id, places.keys())? else {
                if node.kind == NodeKind::Model {
                    return Err(unknown_pipeline());
                }
                continue;
            };
            found.insert(id.clone());
            if let Some(mark) = places[id] {
                let params = plan.node_plans.get(&node.id);
                trained.entry(mark).or_default().push(TrainedStep {
                    node,
                    params: params.map_or(&node.params, |plan| &plan.params),
                    group: group_of(node),
                });
            }
        }
        let mut joined = BTreeSet::new();
        for_each_mark(&steps, &mut |mark| {
            joined.insert(mark);
        });
        places.values().flatten().for_each(|mark| {
            joined.remove(mark);
        });
        keep_models(&mut parsed.steps, &found, false, "dsl", &mut Vec::new());
        let mut kept = BTreeSet::new();
        for_each_node(&mut parsed.steps, &mut |_, metadata| {
            let mark = metadata.get(MARK).and_then(|mark| mark["at"].as_u64());
            kept.extend(mark.map(|mark| mark as usize));
        });
        // A join of features stays with its branches, and a name alone says nothing of a model.
        let mut models = BTreeSet::new();
        for_each_deciding(&steps, &mut |mark| {
            models.insert(mark);
        });
        let sources = nodes.iter().filter_map(|node| {
            let selector = node.metadata.get("dsl_branch_selector")?;
            Some(selector.get("source")?.as_str()?.to_owned())
        });
        let mut sources = sources.collect::<BTreeSet<_>>();
        let mut own = Self {
            steps: trained,
            prunes: !models.is_subset(&kept),
            kept,
            joined,
            copy: None,
            tuning,
            apart,
            source: sources.pop_first().filter(|_| sources.is_empty()),
        };
        let steps = own.list(std::mem::take(steps_of(&mut steps)), None, false)?;
        Ok(steps)
    }

    fn keeps(&self, mark: Option<usize>) -> bool {
        !self.prunes || mark.is_some_and(|mark| self.kept.contains(&mark))
    }

    /// The steps that the model has. `read`: a join reads the features after the last one.
    fn list(&mut self, steps: Vec<Value>, group: Option<&str>, read: bool) -> Result<Vec<Value>> {
        let mut kept = Vec::with_capacity(steps.len());
        // The end of the steps that lead to the model.
        let mut end = 0;
        let marks = steps.iter().map(mark_of).collect::<Vec<_>>();
        let mut steps = steps.into_iter().enumerate().collect::<VecDeque<_>>();
        let merges = |next: Option<&(usize, Value)>| {
            next.is_some_and(|(_, next)| next.get("merge").is_some())
        };
        while let Some((at, mut step)) = steps.pop_front() {
            if let Value::Array(inner) = step {
                kept.push(Value::Array(self.list(inner, group, true)?));
                continue;
            }
            if let Some((branch, grouped)) = branch_of(&mut step) {
                let by_source = branch.get("by_source").is_some();
                if let Some(source) = self.source.clone().filter(|_| by_source) {
                    kept.extend(self.of_source(branch, &source)?);
                    let joins = steps.front().is_some_and(|(_, next)| {
                        serde_json::from_value(next.clone())
                            .is_ok_and(|next: TemplateValue| ends_in_candidates(&next))
                    });
                    if joins {
                        steps.pop_front();
                    }
                    end = kept.len();
                    continue;
                }
                let joined = merges(steps.front());
                if grouped {
                    self.groups(branch, joined)?;
                    kept.push(step);
                    end = kept.len();
                    continue;
                }
                let left = self.branches(branch, group, joined)?;
                if left.iter().all(Option::is_none) && !left.is_empty() {
                    if joined {
                        steps.pop_front();
                    }
                    continue;
                }
                if let Some((_, next)) = steps.front_mut().filter(|_| left.contains(&None)) {
                    rename_branches(next, &left);
                }
                let shared = steps.iter().take_while(|(_, next)| {
                    next.get("merge").is_none() && next.get("branch").is_none()
                });
                let shared = shared.map(|(_, next)| next.clone()).collect::<Vec<_>>();
                // One step cannot say what each branch chose for its copy.
                if shared.iter().any(|step| self.chose_apart(step, left.len())) {
                    let mut place = 0;
                    for_each_list(branch_of(&mut step).expect("a branch").0, &mut |steps| {
                        self.copy = Some(place);
                        place += 1;
                        steps_of(steps).extend(self.list(shared.clone(), group, true)?);
                        Ok(())
                    })?;
                    self.copy = None;
                    steps.drain(..shared.len());
                }
                kept.push(step);
                end = kept.len();
                continue;
            }
            let inner = step.get_mut("step").filter(|inner| inner.is_array());
            if let Some(Value::Array(inner)) = inner {
                *inner = self.list(std::mem::take(inner), group, true)?;
            }
            let Some((mark, bare)) = take_mark(&mut step) else {
                // The join of the groups, just after them.
                let joins = step.get("merge").is_some() && end == kept.len();
                kept.push(step);
                end += usize::from(joins);
                continue;
            };
            let merge = step.get("merge").is_some();
            let joined = self.joined.contains(&mark);
            // Each model after the merge of a stack reads its predictions.
            let own = match joined {
                true => marks[at + 1..].iter().any(|mark| self.keeps(*mark)),
                false => self.keeps(Some(mark)),
            };
            if !own {
                continue;
            }
            self.write(&mut step, mark, group)?;
            if bare && step.as_object().is_some_and(|fields| fields.len() == 1) {
                step = step["model"].take();
            }
            kept.push(step);
            if merge && !joined || is_model(kept.last().expect("pushed")) {
                end = kept.len();
            }
        }
        if self.prunes && !read && end > 0 {
            let after = kept.split_off(end);
            kept.extend(after.into_iter().filter(|step| step.get("split").is_some()));
        }
        Ok(kept)
    }

    /// Whether the copies of a searched step, one for each branch, have different parameters.
    fn chose_apart(&self, step: &Value, branches: usize) -> bool {
        let search = step
            .get("finetune_params")
            .filter(|search| !search.is_null());
        let copies = search.and_then(|_| self.steps.get(&mark_of(step)?));
        copies.is_some_and(|copies| {
            copies.len() == branches && copies.iter().any(|one| one.params != copies[0].params)
        })
    }

    /// The steps of the only source, after the choice of this source.
    fn of_source(&mut self, branch: &mut Value, source: &str) -> Result<Vec<Value>> {
        let policy = branch.get(MISSING_SOURCES).cloned();
        let steps = &mut branch["steps"];
        let mut steps = match steps.get_mut(source) {
            Some(own) => own.take(),
            None => steps.take(),
        };
        let mut steps = self.list(std::mem::take(steps_of(&mut steps)), Some(source), false)?;
        let merge = match policy {
            None => json!([source]),
            Some(policy) => {
                json!({"strategy": "concat", "sources": [source], MISSING_SOURCES: policy})
            }
        };
        steps.insert(0, json!({"merge": {"sources": merge}}));
        Ok(steps)
    }

    /// A branch by groups: one list for all of them when they have the same steps.
    fn groups(&mut self, branch: &mut Value, joined: bool) -> Result<()> {
        let Some(steps) = branch.get_mut("steps") else {
            return Ok(());
        };
        let of_group = |own: &mut Self, mut list: Value, group: &str| {
            let bare = !list.is_array();
            let mut list = own.list(std::mem::take(steps_of(&mut list)), Some(group), joined)?;
            Ok::<_, DagMlError>(match (bare, list.len()) {
                (true, 1) => list.remove(0),
                _ => Value::Array(list),
            })
        };
        let (mut lists, shared) = match steps.take() {
            Value::Object(lists) if !is_step(&lists) => (lists, false),
            shared => {
                let mut names = Vec::new();
                for_each_mark(&shared, &mut |mark| {
                    for step in self.steps.get(&mark).into_iter().flatten() {
                        names.extend(step.group.clone().filter(|name| !names.contains(name)));
                    }
                });
                if names.is_empty() {
                    names.push(String::new());
                }
                let lists = names.into_iter().map(|name| (name, shared.clone()));
                (lists.collect::<Map<_, _>>(), true)
            }
        };
        for (group, list) in &mut lists {
            *list = of_group(self, list.take(), group)?;
        }
        let first = lists.values().next().cloned().unwrap_or_default();
        let same = lists.values().all(|list| *list == first);
        *steps = match same && (shared || self.apart) {
            true => first,
            false => Value::Object(lists),
        };
        Ok(())
    }

    /// The branches that the model reads. Returns the new place of each written one.
    fn branches(
        &mut self,
        branch: &mut Value,
        group: Option<&str>,
        joined: bool,
    ) -> Result<Vec<Option<usize>>> {
        let (mut left, mut count) = (Vec::new(), 0);
        let mut first_gone = false;
        for_each_list(branch, &mut |steps| {
            let list = steps_of(steps);
            let (mark, bare) = take_mark(&mut list[0]).expect("the mark of the branch");
            list.remove(0);
            let keeps = self.keeps(Some(mark));
            left.push(keeps.then_some(count));
            count += usize::from(keeps);
            first_gone |= !keeps;
            if !keeps {
                *steps = json!({BRANCH_MARK: true});
                return Ok(());
            }
            let mut list = self.list(std::mem::take(list), group, joined)?;
            *steps = match (bare, list.len()) {
                (true, 1) => list.remove(0),
                _ => Value::Array(list),
            };
            Ok(())
        })?;
        if !first_gone {
            return Ok(left);
        }
        let gone = |steps: &Value| {
            let own = steps.get("steps").or_else(|| steps.get("pipeline"));
            own.unwrap_or(steps).get(BRANCH_MARK).is_some()
        };
        let items = match branch {
            Value::Array(items) => Some(items),
            Value::Object(fields) => match fields.get_mut("branches") {
                Some(Value::Array(items)) => Some(items),
                _ => {
                    fields.retain(|_, steps| !gone(steps));
                    None
                }
            },
            _ => None,
        };
        if let Some(items) = items {
            // A branch without a name has its place for name.
            for (at, item) in items.iter_mut().enumerate() {
                let named = ["id", "name"].iter().any(|key| item.get(*key).is_some());
                let long = ["steps", "pipeline"]
                    .iter()
                    .any(|key| item.get(*key).is_some());
                if long && !named {
                    item["id"] = format!("branch_{at}").into();
                } else if !long {
                    *item = json!({"id": format!("branch_{at}"), "steps": item.take()});
                }
            }
            items.retain(|item| !gone(item));
        }
        Ok(left)
    }

    /// Write the chosen values of a step in its parameters.
    fn write(&self, step: &mut Value, mark: usize, group: Option<&str>) -> Result<()> {
        if let Some(Value::Object(metadata)) = step.get_mut("metadata") {
            metadata.shift_remove(CHOICE_METADATA_KEY);
            if metadata.is_empty() {
                step.as_object_mut()
                    .expect("it has metadata")
                    .shift_remove("metadata");
            }
        }
        let search = step
            .as_object_mut()
            .and_then(|fields| fields.shift_remove("finetune_params"))
            .filter(|search| !search.is_null());
        let searched = match &search {
            Some(search) => chosen_params(search, step.get("train_params"))?,
            None => Vec::new(),
        };
        let copies = self.steps.get(&mark).into_iter().flatten();
        let mut chosen = None;
        for (place, copy) in copies.enumerate() {
            let own = group.is_none() || copy.group.is_none() || copy.group.as_deref() == group;
            if !own || self.copy.is_some_and(|branch| branch != place) {
                continue;
            }
            let paths = self.tuning.iter().flat_map(|tuning| tuning.space.keys());
            let of_step =
                |path| searched_parameter(path, &copy.node.kind, Some(&copy.node.metadata));
            let names = paths.filter_map(|path| of_step(path));
            let names = names.chain(searched.iter().map(String::as_str));
            // A parameter that the other chosen values leave out has no value.
            let values = names.filter_map(|name| Some((name.to_owned(), copy.params.get(name)?)));
            let values = values.collect::<BTreeMap<_, _>>();
            if chosen.as_ref().is_some_and(|other| *other != values) {
                let detail = "the copies of this step in the branches have different chosen values: write the step in each branch";
                return Err(refuse_finetune("dsl", detail));
            }
            chosen = Some(values);
        }
        for (name, value) in chosen.into_iter().flatten() {
            write_param(step, &name, value)?;
        }
        Ok(())
    }
}

/// Whether the steps of a group are one step, and not lists with the names of groups.
fn is_step(fields: &Map<String, Value>) -> bool {
    let keys = COMPAT_PLAIN_OPERATOR_KEYS
        .iter()
        .chain(&COMPAT_STEP_KEYWORDS);
    keys.into_iter().any(|key| fields.contains_key(*key))
}

/// The steps as the run had them, with their ids.
fn parse(steps: &Value, hidden: &Hidden) -> Result<PipelineDslSpec> {
    let mut steps = steps.clone();
    hidden.show(&mut steps, true);
    remove_searches(&mut steps);
    let bytes = serde_json::to_vec(&steps)?;
    let (parsed, _) = collect_compat_dsl_warnings(|| parse_pipeline_dsl_json_with_places(&bytes));
    parsed
}

fn remove_searches(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(remove_searches),
        Value::Object(fields) => {
            if fields.contains_key("model") || fields.contains_key("kind") {
                fields.shift_remove("finetune_params");
            }
            fields.values_mut().for_each(remove_searches);
        }
        _ => {}
    }
}

/// Give to `visit` each mark inside these steps.
fn for_each_mark(value: &Value, visit: &mut dyn FnMut(usize)) {
    for_each_marked(value, &mut |_, mark| visit(mark));
}

/// Give to `visit` the marks of the models and of the branches: without one of them, the trained
/// model is not the only one of its pipeline.
fn for_each_deciding(value: &Value, visit: &mut dyn FnMut(usize)) {
    for_each_marked(value, &mut |step, mark| {
        let branch = ["transform", "operator"]
            .iter()
            .any(|key| step.get(*key).is_some_and(|name| name == BRANCH_MARK));
        if branch || is_model(step) {
            visit(mark);
        }
    });
}

fn for_each_marked(value: &Value, visit: &mut dyn FnMut(&Value, usize)) {
    match value {
        Value::Array(items) => items.iter().for_each(|item| for_each_marked(item, visit)),
        Value::Object(fields) => {
            let mark = fields.get("metadata").and_then(|own| own.get(MARK));
            if let Some(mark) = mark.and_then(|mark| mark["at"].as_u64()) {
                visit(value, mark as usize);
                return;
            }
            fields
                .values()
                .for_each(|item| for_each_marked(item, visit));
        }
        _ => {}
    }
}

/// The group of a branch by metadata, or the source, that a node reads.
fn group_of(node: &NodeSpec) -> Option<String> {
    let view = node.metadata.get("dsl_branch_view_plan");
    let selector = view.and_then(|view| view.get("selector"));
    let selector = selector.or_else(|| node.metadata.get("dsl_branch_selector"))?;
    let column = selector.get("metadata").and_then(Value::as_object);
    let value = column.and_then(|column| column.values().next());
    value.or_else(|| selector.get("source"))?.cell_text()
}

/// The id, among those of the written steps, that a node of the graph has. A copy for a source, a
/// group or a branch has more text after it, and a variant has a new head.
fn written_id<'a>(
    node: &NodeId,
    written: impl Iterator<Item = &'a NodeId>,
) -> Result<Option<&'a NodeId>> {
    let text = node.as_str();
    let generated = text
        .strip_prefix("gen:")
        .and_then(|text| text.split_once('.'));
    let (mut found, mut best, mut twice) = (None, 0, false);
    for id in written {
        let (text, own) = match generated {
            Some((_, text)) => (text, sanitized_id_fragment(id.as_str(), 28)),
            None => (text, id.to_string()),
        };
        let exact = text == own;
        // The digest at the end of a generated id is the one of the longer text.
        let own = match generated {
            Some(_) => sanitize_generation_label(id.as_str()),
            None => own,
        };
        let own = own
            .get(..19)
            .filter(|_| generated.is_some())
            .unwrap_or(&own);
        let rest = text.strip_prefix(own);
        let copy = rest.is_some_and(|rest| own.len() == 19 || rest.starts_with(['.', '_']));
        let length = match (exact, copy) {
            (true, _) => usize::MAX,
            (false, true) => own.len(),
            _ => continue,
        };
        twice = length == best || twice && length < best;
        if length > best {
            (found, best) = (Some(id), length);
        }
    }
    match twice {
        true => Err(invalid(format!(
            "`{node}` can be one of several steps of the recipe; give them ids that differ in their first letters"
        ))),
        false => Ok(found),
    }
}

/// Write the new places of the branches in a merge that reads them by number.
fn rename_branches(merge: &mut Value, places: &[Option<usize>]) {
    match merge {
        Value::Array(items) => items
            .iter_mut()
            .for_each(|item| rename_branches(item, places)),
        Value::Object(fields) => {
            for (key, value) in fields {
                let place = value.as_u64().filter(|_| key == "branch");
                match place.and_then(|place| *places.get(place as usize)?) {
                    Some(place) => *value = place.into(),
                    None => rename_branches(value, places),
                }
            }
        }
        _ => {}
    }
}

/// Write a parameter of a step, where the recipe has it, or else with those of its operator.
fn write_param(step: &mut Value, name: &str, value: &Value) -> Result<()> {
    let fields = step.as_object_mut().expect("a marked step is an object");
    let mut keys = ["model", "operator"].iter().chain(&OPERATORS);
    let key = keys.find(|key| fields.contains_key(**key)).copied();
    let mut written = false;
    for place in ["train_params", "params", "model_params"] {
        let own = fields.get_mut(place).and_then(Value::as_object_mut);
        if let Some(own) = own.and_then(|own| own.get_mut(name)) {
            *own = value.clone();
            written = true;
        }
    }
    // A parameter beside the operator, as in `{"model": "Ridge", "alpha": 1}`.
    let beside = fields.get_mut(name).filter(|_| {
        !COMPAT_STEP_KEYWORDS.contains(&name)
            && !COMPAT_PLAIN_OPERATOR_KEYS.contains(&name)
            && !["name", "metadata", "params"].contains(&name)
    });
    if let Some(own) = beside {
        *own = value.clone();
        written = true;
    }
    // The step has its operator alone in a list, in an object or as a name.
    let alone = |operator: &Value| operator.as_array().is_some_and(|all| all.len() == 1);
    let key = key.filter(|key| fields[*key].is_object() || fields[*key].is_array());
    let place = match key {
        None => fields,
        Some(key) => {
            let operator = &mut fields[key];
            let operator = match alone(operator) {
                true => &mut operator[0],
                false => operator,
            };
            operator.as_object_mut().ok_or_else(|| {
                let detail = format!("the chosen value of `{name}` belongs to one operator of a list: write each one as a step");
                refuse("dsl", "name", detail)
            })?
        }
    };
    let own = place.get_mut("params").and_then(Value::as_object_mut);
    if let Some(own) = own.and_then(|own| own.get_mut(name)) {
        *own = value.clone();
        written = true;
    }
    if !written {
        let own = place.entry("params").or_insert(Value::Null);
        if own.is_null() {
            *own = json!({});
        }
        own[name] = value.clone();
    }
    Ok(())
}
