//! The training rows that a recipe with one model for each group cannot predict in
//! cross-validation: their fold has no training row of the group. The other rows give the
//! scores, and the final fit gives the group its model.

use super::finetune::FINETUNE_METADATA_KEY;
use super::training_request::refuse;
use super::*;
use crate::ids::{FoldId, SampleId};
use crate::relation::{Relations, SampleRelation};
use crate::training::{terminal_learners, TrainingRequest, GROUP_MODELS_METADATA_KEY};

/// Key of the diagnostics of a training outcome with the number of training rows that no fold
/// predicts. An outcome whose folds predict every row does not have it.
pub const UNPREDICTED_ROWS: &str = "unpredicted_rows";

/// The groups of one merge of group models that some folds cannot fit.
#[derive(Debug, Default)]
struct UnfittedGroups {
    column: String,
    /// The validation rows of each fold whose model has no training row.
    by_fold: BTreeMap<FoldId, BTreeSet<SampleId>>,
    /// The rows of each group that no fold predicts.
    rows: BTreeMap<String, BTreeSet<SampleId>>,
}

#[derive(Debug, Default)]
pub(crate) struct UnpredictedRows {
    /// The nodes of these groups, which a fold does not fit.
    unfitted: BTreeSet<(FoldId, NodeId)>,
    merges: BTreeMap<NodeId, UnfittedGroups>,
    /// The rows that the folds validate, when there is such a merge.
    validated: BTreeSet<SampleId>,
}

impl UnpredictedRows {
    /// The groups of the training rows, as the folds of the request separate them. A request
    /// whose group models predict no validation row at all is refused before the fits.
    pub(crate) fn of(request: &TrainingRequest, relations: &Relations) -> Result<Self> {
        let split = request.campaign.split_invocation.as_ref();
        let folds = split.and_then(|split| split.fold_set.as_ref());
        let folds = folds.map_or(&[][..], |set| &set.folds);
        let graph = &request.graph;
        let mut found = Self::default();
        for merge in &graph.nodes {
            let column = merge.metadata.get(GROUP_MODELS_METADATA_KEY);
            let Some(column) = column.and_then(|column| column.as_str()) else {
                continue;
            };
            let mut groups = UnfittedGroups {
                column: column.to_string(),
                ..Default::default()
            };
            let mut absences = Vec::new();
            let mut predicted = BTreeSet::new();
            for model in terminal_learners(graph, merge) {
                let (name, rows) = group_of(graph, model, column, relations);
                let (fitted, absent): (Vec<_>, Vec<_>) = folds
                    .iter()
                    .partition(|fold| fold.train_sample_ids.iter().any(|id| rows.contains(id)));
                let held = |fold: &crate::fold::FoldAssignment| {
                    let held = fold.validation_sample_ids.iter();
                    held.filter(|id| rows.contains(id))
                        .cloned()
                        .collect::<BTreeSet<_>>()
                };
                let own = fitted.into_iter().flat_map(&held).collect::<BTreeSet<_>>();
                let mut never = BTreeSet::new();
                let nodes = nodes_of_group(graph, model);
                for fold in &absent {
                    let rows = held(fold);
                    never.extend(rows.difference(&own).cloned());
                    let unfitted = nodes
                        .iter()
                        .map(|node| (fold.fold_id.clone(), node.clone()));
                    found.unfitted.extend(unfitted);
                    let known = groups.by_fold.entry(fold.fold_id.clone()).or_default();
                    known.extend(rows);
                }
                if !absent.is_empty() {
                    absences.push(absence(&name, &absent, &held));
                    if searches(graph, model) {
                        let detail = format!(
                            "the search of the model needs training rows of its group in each fold, and {}. Use folds that keep each group in training, or write the parameters of the model.",
                            absences.join(", ")
                        );
                        return Err(refuse(merge.id.as_str(), column, detail));
                    }
                }
                if !never.is_empty() {
                    groups.rows.insert(name, never);
                }
                predicted.extend(own);
            }
            if absences.is_empty() {
                continue;
            }
            if predicted.is_empty() {
                let detail = format!(
                    "the branch by '{column}' fits one model for each group, and {}: no row can be predicted in cross-validation. Use folds that keep each group in training, or put one model after the merge.",
                    absences.join(", ")
                );
                return Err(refuse(merge.id.as_str(), column, detail));
            }
            found.merges.insert(merge.id.clone(), groups);
            let validated = folds.iter().flat_map(|fold| &fold.validation_sample_ids);
            found.validated.extend(validated.cloned());
        }
        Ok(found)
    }

    /// A fold and a node that it does not fit, when there is one.
    pub(crate) fn an_unfitted(&self) -> Option<&(FoldId, NodeId)> {
        self.unfitted.first()
    }

    /// Whether `node` has no training row in `fold`.
    pub(crate) fn is_unfitted(&self, fold: &FoldId, node: &NodeId) -> bool {
        !self.unfitted.is_empty() && self.unfitted.contains(&(fold.clone(), node.clone()))
    }

    /// Whether a fold can leave rows of `node` without a prediction.
    pub(crate) fn is_partial(&self, node: &NodeId) -> bool {
        self.merges.contains_key(node) || self.unfitted.iter().any(|(_, unfitted)| unfitted == node)
    }

    /// Whether the merge of group models `node` can miss the row `id` in `fold`.
    pub(crate) fn admits(&self, node: &NodeId, fold: &FoldId, id: &SampleId) -> bool {
        let rows = self.merges.get(node).map(|groups| &groups.by_fold);
        rows.and_then(|folds| folds.get(fold))
            .is_some_and(|rows| rows.contains(id))
    }

    /// The training rows without a score in the pipeline that ends with `node`.
    pub(crate) fn rows(&self, node: &NodeId) -> BTreeSet<SampleId> {
        let groups = self.merges.get(node).into_iter();
        let rows = groups.flat_map(|groups| groups.rows.values().flatten());
        rows.cloned().collect()
    }

    /// The rows that the folds validate, when a pipeline of the request cannot predict them all.
    pub(crate) fn validated(&self) -> &BTreeSet<SampleId> {
        &self.validated
    }

    /// The rows with a score in the pipeline that ends with `node`, or nothing when every
    /// pipeline of the request predicts all rows.
    pub(crate) fn scored(&self, node: &NodeId) -> Option<BTreeSet<SampleId>> {
        let missing = self.rows(node);
        let scored = self.validated.iter().filter(|row| !missing.contains(*row));
        (!self.merges.is_empty()).then(|| scored.cloned().collect())
    }

    /// What the user must know about the scores of the pipeline that ends with `node`.
    pub(crate) fn warning(&self, node: &NodeId) -> Option<String> {
        let groups = self.merges.get(node)?;
        let count = self.rows(node).len();
        let (rows, names) = (
            &groups.rows,
            groups.rows.keys().cloned().collect::<Vec<_>>(),
        );
        (!rows.is_empty()).then(|| {
            let s = if count == 1 { "" } else { "s" };
            format!(
                "{count} training row{s} cannot be predicted in cross-validation, of the `{}` `{}`: the training part of their fold has no row of the group. The validation scores count the other rows, and the final model of the group learns from its rows",
                groups.column,
                names.join("`, `")
            )
        })
    }
}

/// The name of the group of `model`, and its training rows.
fn group_of(
    graph: &GraphSpec,
    model: &str,
    column: &str,
    relations: &Relations,
) -> (String, BTreeSet<SampleId>) {
    let selector = selector(graph, model).map(|selector| &selector["metadata"][column]);
    let values = match selector {
        Some(serde_json::Value::Array(values)) => values.as_slice(),
        Some(value) => std::slice::from_ref(value),
        None => &[],
    };
    let group = values.iter().filter_map(CellText::cell_text);
    let group = group.collect::<Vec<_>>();
    let value = |record: &SampleRelation| record.metadata.get(column)?.cell_text();
    let of_group = |record: &&SampleRelation| value(record).is_some_and(|own| group.contains(&own));
    let rows = relations.records.iter().filter(of_group);
    let rows = rows.map(|record| record.sample_id.clone()).collect();
    (group.join(", "), rows)
}

fn selector<'a>(graph: &'a GraphSpec, node: &str) -> Option<&'a serde_json::Value> {
    let node = graph.nodes.iter().find(|one| one.id.as_str() == node)?;
    Some(&node.metadata.get("dsl_branch_view_plan")?["selector"])
}

/// `model` and the steps before it that read the rows of its group alone.
fn nodes_of_group(graph: &GraphSpec, model: &str) -> Vec<NodeId> {
    let own = selector(graph, model);
    let mut found: Vec<NodeId> = Vec::new();
    let mut open = vec![model];
    while let Some(id) = open.pop() {
        if found.iter().any(|node| node.as_str() == id) || selector(graph, id) != own {
            continue;
        }
        let node = graph.nodes.iter().find(|node| node.id.as_str() == id);
        found.extend(node.map(|node| node.id.clone()));
        let edges = graph.edges.iter();
        let edges = edges.filter(|edge| edge.target.node_id.as_str() == id);
        open.extend(edges.map(|edge| edge.source.node_id.as_str()));
    }
    found
}

fn searches(graph: &GraphSpec, model: &str) -> bool {
    let mut nodes = graph.nodes.iter();
    let node = nodes.find(|node| node.id.as_str() == model);
    node.is_some_and(|node| node.metadata.contains_key(FINETUNE_METADATA_KEY))
}

fn absence(
    name: &str,
    folds: &[&crate::fold::FoldAssignment],
    held: &dyn Fn(&crate::fold::FoldAssignment) -> BTreeSet<SampleId>,
) -> String {
    let rows = folds.iter().map(|fold| {
        let rows = held(fold).len();
        let s = if rows == 1 { "" } else { "s" };
        format!("{}: {rows} validation row{s}", fold.fold_id)
    });
    let verb = if folds.len() == 1 {
        "fold has"
    } else {
        "folds have"
    };
    format!(
        "{} {verb} no training row for '{name}' ({})",
        folds.len(),
        rows.collect::<Vec<_>>().join(", ")
    )
}
