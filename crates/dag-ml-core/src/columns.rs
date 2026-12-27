//! The number of columns that each step of a graph reads and gives, before any fit.
//!
//! Nothing here knows a method. The owner of each operator answers for it, with a
//! [`ColumnCount`]: a number, the largest possible number, or nothing. This module follows these
//! answers through the joins, the branches and the predictions of a graph. A number is never a
//! guess: what nobody declares is unknown, and so is all that depends on it.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::data::{BranchViewMode, BranchViewPlan};
use crate::dsl::{
    DslChartPlace, PipelineDslMergeSelector, DSL_SOURCES_METADATA_KEY, DSL_STACK_METADATA_KEY,
    DSL_VIEWS_METADATA_KEY,
};
use crate::error::Result;
use crate::graph::{GraphSpec, NodeKind, NodeSpec, PortKind};
use crate::ids::NodeId;
use crate::runtime::{
    RESIDUAL_TARGET_EXECUTION_METADATA_KEY, STACKING_ORIGINAL_FEATURES_METADATA_KEY,
};

/// How many columns a table has, as the owner of an operator declares it before a fit.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(tag = "form", content = "columns", rename_all = "snake_case")]
pub enum ColumnCount {
    Exact(usize),
    /// The rows of the fit decide, and never give more.
    AtMost(usize),
    #[default]
    Unknown,
}

impl ColumnCount {
    /// The columns of two tables side by side.
    fn beside(self, other: Self) -> Self {
        use ColumnCount::{AtMost, Exact, Unknown};
        let (Some(left), Some(right)) = (self.largest(), other.largest()) else {
            return Unknown;
        };
        match (self, other) {
            (Exact(_), Exact(_)) => Exact(left + right),
            _ => AtMost(left + right),
        }
    }

    /// The columns of tables whose rows are put together, which all have the same columns.
    fn of_rows(tables: impl IntoIterator<Item = Self>) -> Self {
        let mut tables = tables.into_iter();
        let first = tables.next().unwrap_or_default();
        tables.fold(first, |known, other| match known == other {
            true => known,
            false => Self::Unknown,
        })
    }

    fn largest(self) -> Option<usize> {
        match self {
            Self::Exact(columns) | Self::AtMost(columns) => Some(columns),
            Self::Unknown => None,
        }
    }
}

/// The answer of the owner of an operator, or the text that says why no fit can work.
pub type ColumnAnswer = std::result::Result<ColumnCount, String>;

/// Asks the owner of the operator of a node, for this number of input columns.
pub type ColumnRule<'a> = dyn FnMut(&NodeSpec, usize) -> ColumnAnswer + 'a;

/// The columns of the dataset, and those of the predictions of one model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ColumnFacts {
    /// Each source of the feature set with its columns, in their order.
    pub sources: Vec<(String, ColumnCount)>,
    pub predictions: ColumnCount,
}

/// The columns of one node. A model gives the columns of its predictions.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeColumns {
    pub reads: ColumnCount,
    pub gives: ColumnCount,
    /// Why no fit of this node can work on the columns that it reads.
    pub refusal: Option<String>,
    /// The sources that the next nodes can read alone. Empty: they are not known apart.
    sources: Vec<(String, ColumnCount)>,
}

/// The columns of each node that reads features or predictions of other models.
pub fn node_columns(
    graph: &GraphSpec,
    facts: &ColumnFacts,
    rule: &mut ColumnRule<'_>,
) -> Result<BTreeMap<NodeId, NodeColumns>> {
    let nodes = graph.nodes.iter().map(|node| (&node.id, node));
    let nodes = nodes.collect::<BTreeMap<_, _>>();
    let mut flow = Flow {
        facts,
        inputs: BTreeMap::new(),
        nodes: &nodes,
        done: BTreeMap::new(),
    };
    for edge in &graph.edges {
        let ports = flow.inputs.entry(&edge.target.node_id).or_default();
        ports.push((edge.target.port_name.as_str(), &edge.source.node_id));
    }
    for id in graph.topological_order()? {
        let node = nodes[&id];
        if let Some(columns) = flow.columns(node, rule) {
            flow.done.insert(id, columns);
        }
    }
    Ok(flow.done)
}

struct Flow<'a> {
    facts: &'a ColumnFacts,
    /// For each node, its input ports and the node before each.
    inputs: BTreeMap<&'a NodeId, Vec<(&'a str, &'a NodeId)>>,
    nodes: &'a BTreeMap<&'a NodeId, &'a NodeSpec>,
    done: BTreeMap<NodeId, NodeColumns>,
}

/// One table with the sources that it still knows apart.
type Table = (ColumnCount, Vec<(String, ColumnCount)>);

impl Flow<'_> {
    fn columns(&self, node: &NodeSpec, rule: &mut ColumnRule<'_>) -> Option<NodeColumns> {
        let tables = self.tables(node);
        let own = [NodeKind::Model, NodeKind::PredictionJoin].contains(&node.kind);
        if tables.is_empty() && !own {
            return None;
        }
        let total = side_by_side(tables.iter().map(|(columns, _)| *columns));
        let kept = |columns, sources| NodeColumns {
            reads: columns,
            gives: columns,
            sources,
            refusal: None,
        };
        Some(match node.kind {
            NodeKind::Tag
            | NodeKind::Exclude
            | NodeKind::Split
            | NodeKind::Fork
            | NodeKind::Chart => {
                let sources = tables.into_iter().next().unwrap_or_default().1;
                kept(total, sources)
            }
            NodeKind::FeatureJoin | NodeKind::SourceJoin if self.joins_rows(node) => {
                let columns = ColumnCount::of_rows(tables.iter().map(|(columns, _)| *columns));
                kept(columns, Vec::new())
            }
            NodeKind::FeatureJoin | NodeKind::SourceJoin => {
                kept(total, joined_sources(node, &tables, total))
            }
            NodeKind::MixedJoin => kept(total.beside(self.predictions(node)), Vec::new()),
            NodeKind::PredictionJoin | NodeKind::Model => {
                let reads = self.learned(node, total);
                // A merge without a model gives the predictions as features.
                let mut outputs = node.ports.outputs.iter();
                let table = outputs.all(|port| port.kind == PortKind::Data);
                let refusal = match node.kind {
                    NodeKind::Model => ask(node, reads, rule).err(),
                    _ => None,
                };
                NodeColumns {
                    reads,
                    gives: if table { reads } else { self.facts.predictions },
                    refusal,
                    sources: Vec::new(),
                }
            }
            NodeKind::Transform | NodeKind::Augmentation => {
                let answer = ask(node, total, rule);
                let (gives, refusal) = match answer {
                    Ok(gives) => (gives, None),
                    Err(refusal) => (ColumnCount::Unknown, Some(refusal)),
                };
                // An augmentation changes rows. A step on one source gives this source.
                let mut sources = tables.into_iter().next().unwrap_or_default().1;
                if node.kind == NodeKind::Transform || gives != total {
                    match sources.as_mut_slice() {
                        [(_, columns)] => *columns = gives,
                        _ => sources.clear(),
                    }
                }
                NodeColumns {
                    reads: total,
                    gives,
                    refusal,
                    sources,
                }
            }
            _ => NodeColumns {
                reads: total,
                ..NodeColumns::default()
            },
        })
    }

    /// The table of each data input of a node, in the order of its ports.
    fn tables(&self, node: &NodeSpec) -> Vec<Table> {
        let ports = node.ports.inputs.iter();
        let ports = ports.filter(|port| port.kind == PortKind::Data);
        let ports = ports.map(|port| port.name.as_str()).collect::<Vec<_>>();
        let names = names(node, DSL_SOURCES_METADATA_KEY);
        let names = Some(names).filter(|names| names.len() == ports.len());
        let before = self.inputs.get(&node.id);
        let mut tables = Vec::with_capacity(ports.len());
        for (at, port) in ports.into_iter().enumerate() {
            let before = before.into_iter().flatten();
            let before = before.filter(|(name, _)| *name == port);
            let mut read = before
                .map(|(_, id)| {
                    // The columns of a model are its predictions, not the data that it gives.
                    let before = self.done.get(*id);
                    let before = before.filter(|_| self.nodes[id].kind != NodeKind::Model);
                    let before = before.cloned().unwrap_or_default();
                    (before.gives, before.sources)
                })
                .collect::<Vec<_>>();
            if read.is_empty() {
                read.push(self.dataset(node));
            }
            let name = names.as_ref().map(|names| names[at].as_str());
            tables.extend(read.into_iter().map(|table| match name {
                Some(name) => one_source(table, name),
                None => table,
            }));
        }
        tables
    }

    /// The columns of the dataset that this node reads.
    fn dataset(&self, node: &NodeSpec) -> Table {
        let mut sources = self.facts.sources.clone();
        if let Some(view) = branch_view(node).filter(|view| view.mode == BranchViewMode::BySource) {
            let read = &view.selector.source_ids;
            sources.retain(|(name, _)| read.contains(name));
        }
        let total = match sources.is_empty() {
            true => ColumnCount::Unknown,
            false => side_by_side(sources.iter().map(|(_, columns)| *columns)),
        };
        (total, sources)
    }

    /// The columns that a model learns from: its features, or the predictions of other models.
    fn learned(&self, node: &NodeSpec, features: ColumnCount) -> ColumnCount {
        let of_models = self.models_before(node).next().is_some();
        if !of_models
            || node
                .metadata
                .contains_key(RESIDUAL_TARGET_EXECUTION_METADATA_KEY)
        {
            return features;
        }
        let predictions = self.predictions(node);
        let both = STACKING_ORIGINAL_FEATURES_METADATA_KEY;
        match node.metadata.contains_key(both) {
            true => features.beside(predictions),
            false => predictions,
        }
    }

    fn models_before<'a>(&'a self, node: &NodeSpec) -> impl Iterator<Item = &'a NodeSpec> {
        let ports = node.ports.inputs.iter();
        let ports = ports.filter(|port| port.kind == PortKind::Prediction);
        let ports = ports.map(|port| port.name.clone()).collect::<BTreeSet<_>>();
        let before = self.inputs.get(&node.id).into_iter().flatten();
        let before = before.filter(move |(port, _)| ports.contains(*port));
        before.map(|(_, id)| self.nodes[id])
    }

    /// The predictions that a node reads side by side, after the choices of its merge.
    fn predictions(&self, node: &NodeSpec) -> ColumnCount {
        let models = self.models_before(node).collect::<Vec<_>>();
        // A model of a source that lacks samples can have one column more, for its presence.
        let presence = "prediction_availability_source";
        if models.iter().any(|one| one.metadata.contains_key(presence)) {
            return ColumnCount::Unknown;
        }
        let selectors = node.metadata.get("selectors").cloned().unwrap_or_default();
        let selectors = match selectors.is_null() {
            true => Vec::new(),
            false => match serde_json::from_value::<Vec<PipelineDslMergeSelector>>(selectors) {
                Ok(selectors) => selectors,
                Err(_) => return ColumnCount::Unknown,
            },
        };
        let mut tables = models.len();
        if !selectors.is_empty() {
            tables = 0;
            for selector in &selectors {
                let read = models.iter().filter(|model| {
                    let branch = model.metadata.get("dsl_branch");
                    let branch = branch.and_then(serde_json::Value::as_str);
                    let own = |name: &String| branch == Some(name);
                    selector.branch.as_ref().is_none_or(own)
                        && selector.model.as_ref().is_none_or(|id| *id == model.id)
                });
                tables += match (&selector.aggregate, &selector.select) {
                    (Some(_), _) => 1,
                    (None, None) => read.count(),
                    // The scores choose the models.
                    (None, Some(_)) => return ColumnCount::Unknown,
                };
            }
        }
        side_by_side(std::iter::repeat_n(self.facts.predictions, tables))
    }

    /// Whether the inputs of this join are parts of the rows, with the same columns.
    fn joins_rows(&self, node: &NodeSpec) -> bool {
        let before = self.inputs.get(&node.id).into_iter().flatten();
        !takes_rows(node) && before.into_iter().any(|(_, id)| takes_rows(self.nodes[id]))
    }
}

/// Ask the owner of a node. What is true of the largest number of columns that a node can
/// receive refuses nothing: with fewer columns the fit may work, or may not.
fn ask(node: &NodeSpec, reads: ColumnCount, rule: &mut ColumnRule<'_>) -> ColumnAnswer {
    Ok(match reads {
        ColumnCount::Unknown => ColumnCount::Unknown,
        ColumnCount::Exact(columns) => rule(node, columns)?,
        ColumnCount::AtMost(columns) => rule(node, columns)
            .ok()
            .and_then(ColumnCount::largest)
            .map_or(ColumnCount::Unknown, ColumnCount::AtMost),
    })
}

fn side_by_side(tables: impl IntoIterator<Item = ColumnCount>) -> ColumnCount {
    let tables = tables.into_iter();
    tables.fold(ColumnCount::Exact(0), ColumnCount::beside)
}

fn one_source((total, sources): Table, name: &str) -> Table {
    let mut own = sources.iter().filter(|(source, _)| source == name);
    let columns = match (own.next(), sources.len()) {
        (Some(_), 1) => total,
        (Some((_, columns)), _) => *columns,
        (None, _) => ColumnCount::Unknown,
    };
    (columns, vec![(name.to_owned(), columns)])
}

/// The names under which the next nodes find the inputs of this join.
fn joined_sources(
    node: &NodeSpec,
    tables: &[Table],
    total: ColumnCount,
) -> Vec<(String, ColumnCount)> {
    if let Some(name) = names(node, DSL_STACK_METADATA_KEY).pop() {
        return vec![(name, total)];
    }
    let mut views = names(node, DSL_VIEWS_METADATA_KEY);
    if views.is_empty() {
        for (_, sources) in tables {
            let [(name, _)] = sources.as_slice() else {
                return Vec::new();
            };
            views.push(name.clone());
        }
    }
    let mut joined = Vec::<(String, ColumnCount)>::new();
    for (name, (columns, _)) in views.into_iter().zip(tables) {
        match joined.last_mut().filter(|(last, _)| *last == name) {
            Some((_, before)) => *before = before.beside(*columns),
            None => joined.push((name, *columns)),
        }
    }
    joined
}

/// The names of a metadata key: a list, or one name.
fn names(node: &NodeSpec, key: &str) -> Vec<String> {
    let value = node.metadata.get(key);
    let listed = value.and_then(serde_json::Value::as_array);
    let names = listed.into_iter().flatten().chain(value);
    let names = names.filter_map(serde_json::Value::as_str);
    names.map(str::to_owned).collect()
}

fn branch_view(node: &NodeSpec) -> Option<BranchViewPlan> {
    let view = node.metadata.get("dsl_branch_view_plan")?;
    serde_json::from_value(view.clone()).ok()
}

/// Whether the node is in a branch that takes some of the rows.
fn takes_rows(node: &NodeSpec) -> bool {
    branch_view(node).is_some_and(|view| view.mode != BranchViewMode::BySource)
}

/// The node that makes every pipeline of the graph impossible to fit. None when one pipeline
/// may work: a comparison goes on without the others.
pub fn refused_everywhere<'a>(
    graph: &GraphSpec,
    columns: &'a BTreeMap<NodeId, NodeColumns>,
) -> Result<Option<(NodeId, &'a NodeColumns)>> {
    if columns.values().all(|node| node.refusal.is_none()) {
        return Ok(None);
    }
    let mut inputs = BTreeMap::<&NodeId, Vec<&NodeId>>::new();
    for edge in &graph.edges {
        let before = inputs.entry(&edge.target.node_id).or_default();
        before.push(&edge.source.node_id);
    }
    let mut stopped = BTreeMap::<NodeId, NodeId>::new();
    for id in graph.topological_order()? {
        let own = columns.get(&id).filter(|node| node.refusal.is_some());
        let mut before = inputs.get(&id).into_iter().flatten();
        let cause = match own {
            Some(_) => Some(id.clone()),
            None => before.find_map(|id| stopped.get(*id).cloned()),
        };
        stopped.extend(cause.map(|cause| (id, cause)));
    }
    let feeds = graph.edges.iter().map(|edge| &edge.source.node_id);
    let feeds = feeds.collect::<BTreeSet<_>>();
    let models = [NodeKind::Model, NodeKind::PredictionJoin];
    let last = graph.nodes.iter();
    let last = last.filter(|node| models.contains(&node.kind) && !feeds.contains(&node.id));
    let causes = last.map(|node| stopped.get(&node.id));
    let causes = causes.collect::<Option<Vec<_>>>().unwrap_or_default();
    let first = causes.first();
    Ok(first.map(|id| ((*id).clone(), &columns[*id])))
}

/// The columns of one step of a recipe. A step of several branches or sources has one row for
/// each, in the written order.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StepColumns {
    /// The place of the step in the recipe, from 1.
    pub step: usize,
    pub kind: NodeKind,
    /// The operators of the step in the pipelines of this row.
    pub operators: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    /// The sources that the step reads, when it does not read every column.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sources: Vec<String>,
    /// The pipelines of this row. Absent: all of them, whose numbers agree.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub variants: Option<Vec<usize>>,
    pub reads: ColumnCount,
    pub gives: ColumnCount,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub refusal: Option<String>,
}

/// The columns of each step of a recipe. `places` has, for each pipeline, the nodes before the
/// end of each step, and `steps` the place of these steps in the recipe: see
/// [`DslTrainingRecipe::after_each_step`](crate::dsl::DslTrainingRecipe::after_each_step).
pub fn step_columns(
    graph: &GraphSpec,
    columns: &BTreeMap<NodeId, NodeColumns>,
    steps: &[usize],
    places: &[Vec<DslChartPlace>],
) -> Vec<StepColumns> {
    let nodes = graph.nodes.iter().enumerate();
    let nodes = nodes.map(|(at, node)| (&node.id, (at, node)));
    let nodes = nodes.collect::<BTreeMap<_, _>>();
    let mut rows = Vec::new();
    for (at, step) in steps.iter().enumerate() {
        // The pipelines with the same numbers share their rows.
        let mut groups = Vec::<(Vec<StepColumns>, Vec<usize>)>::new();
        for (variant, places) in places.iter().enumerate() {
            let before = &places[..at];
            let own = places[at].before.iter();
            let own = own.filter(|id| !before.iter().any(|place| place.before.contains(*id)));
            let mut own = own.map(|id| nodes[id]).collect::<Vec<_>>();
            own.sort_by_key(|(at, _)| *at);
            let own = own.into_iter();
            let own = own.filter_map(|(_, node)| Some(row(*step, node, columns.get(&node.id)?)));
            let mut own = own.collect::<Vec<_>>();
            let numbers = |rows: &[StepColumns]| {
                let rows = rows.iter().cloned();
                let rows = rows.map(|row| StepColumns {
                    operators: Vec::new(),
                    ..row
                });
                rows.collect::<Vec<_>>()
            };
            let same = numbers(&own);
            match groups.iter_mut().find(|(rows, _)| numbers(rows) == same) {
                Some((rows, variants)) => {
                    variants.push(variant);
                    for (row, own) in rows.iter_mut().zip(&mut own) {
                        own.operators.retain(|one| !row.operators.contains(one));
                        row.operators.append(&mut own.operators);
                    }
                }
                None => groups.push((own, vec![variant])),
            }
        }
        let agree = groups.len() == 1;
        for (group, variants) in groups {
            rows.extend(group.into_iter().map(|row| StepColumns {
                variants: (!agree).then(|| variants.clone()),
                ..row
            }));
        }
    }
    rows
}

fn row(step: usize, node: &NodeSpec, columns: &NodeColumns) -> StepColumns {
    let written = node.operator.as_ref();
    let named = written.and_then(|operator| operator.get("class").or(Some(operator)));
    let named = named.and_then(serde_json::Value::as_str);
    // Each pipeline of a choice is one branch too.
    let choice = node.metadata.get("dsl_generator_choice");
    let branch = node.metadata.get("dsl_branch");
    let branch = branch.filter(|branch| Some(*branch) != choice);
    let branch = branch.and_then(serde_json::Value::as_str);
    StepColumns {
        step,
        kind: node.kind.clone(),
        operators: named.into_iter().map(str::to_owned).collect(),
        branch: branch.map(str::to_owned),
        sources: names(node, DSL_SOURCES_METADATA_KEY),
        variants: None,
        reads: columns.reads,
        gives: columns.gives,
        refusal: columns.refusal.clone(),
    }
}
