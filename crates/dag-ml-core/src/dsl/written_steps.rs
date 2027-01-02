//! The step of the recipe that gives each node of the graph. The parser marks the operators and
//! the joins with the place of their step. The marks follow them through the copies that the
//! compiler makes for views, sources, branches and pipelines, and leave before the request is
//! signed.

use super::*;

/// The pipeline and the step of a node, both from 0.
const WRITTEN_STEP: &str = "dsl_written_step";

type Metadata = BTreeMap<String, serde_json::Value>;

/// Mark the nodes of these steps that have no mark yet. `at` is the place of their step, from 0.
pub(super) fn mark_written(steps: &mut [PipelineDslStep], at: usize) {
    for_each_node(steps, &mut |_, metadata| {
        let mark = metadata.entry(WRITTEN_STEP.into());
        mark.or_insert_with(|| serde_json::json!([0, at]));
    });
}

/// Write the number of their pipeline in the marks of these steps.
pub(super) fn mark_pipeline(steps: &mut [PipelineDslStep], pipeline: usize) {
    for_each_node(steps, &mut |_, metadata| {
        if let Some(mark) = metadata.get_mut(WRITTEN_STEP) {
            mark[0] = pipeline.into();
        }
    });
}

/// Give the mark of `metadata` to this step, as to the join that a merge becomes.
pub(super) fn copy_mark(metadata: &Metadata, step: Option<&mut PipelineDslStep>) {
    if let (Some(mark), Some(PipelineDslStep::ConcatTransform(join))) =
        (metadata.get(WRITTEN_STEP), step)
    {
        join.metadata.insert(WRITTEN_STEP.into(), mark.clone());
    }
}

pub(super) fn remove_marks(steps: &mut [PipelineDslStep]) {
    for_each_node(steps, &mut |_, metadata| {
        metadata.remove(WRITTEN_STEP);
    });
}

/// A pipeline without the names of its nodes and the places of its steps. Two pipelines that
/// differ in the choices of another branch or of another source have the same text: they are one
/// candidate.
pub(super) fn text_without_names(spec: &PipelineDslSpec) -> Result<String> {
    let mut spec = spec.clone();
    let mut names = BTreeMap::new();
    for_each_node(&mut spec.steps, &mut |id, metadata| {
        metadata.remove(WRITTEN_STEP);
        let place = NodeId::new(format!("node{}", names.len())).expect("a valid name");
        names.insert(std::mem::replace(id, place.clone()), place);
    });
    for step in &mut spec.steps {
        rewrite_step_node_refs(step, &names)?;
    }
    Ok(serde_json::to_string(&spec)?)
}

/// Visit the id and the metadata of each node of these steps, in written order.
pub(super) fn for_each_node(
    steps: &mut [PipelineDslStep],
    visit: &mut dyn FnMut(&mut NodeId, &mut Metadata),
) {
    for step in steps {
        match step {
            PipelineDslStep::Transform(step)
            | PipelineDslStep::YTransform(step)
            | PipelineDslStep::Tag(step)
            | PipelineDslStep::Exclude(step)
            | PipelineDslStep::Filter(step)
            | PipelineDslStep::SampleFilter(step)
            | PipelineDslStep::Augmentation(step)
            | PipelineDslStep::FeatureAugmentation(step)
            | PipelineDslStep::SampleAugmentation(step)
            | PipelineDslStep::DataGeneration(step)
            | PipelineDslStep::Model(step)
            | PipelineDslStep::Tuner(step)
            | PipelineDslStep::Chart(step) => visit(&mut step.id, &mut step.metadata),
            PipelineDslStep::ConcatTransform(step) => {
                visit(&mut step.id, &mut step.metadata);
                let steps = step.branches.iter_mut().flat_map(|one| &mut one.steps);
                steps.for_each(|step| visit(&mut step.id, &mut step.metadata));
            }
            PipelineDslStep::Merge(step) => visit(&mut step.id, &mut step.metadata),
            PipelineDslStep::MergeModel(step) => visit(&mut step.id, &mut step.metadata),
            PipelineDslStep::Sequential(step) => for_each_node(&mut step.steps, visit),
            PipelineDslStep::Branch(step) => {
                let branches = step.branches.iter_mut();
                branches.for_each(|branch| for_each_node(&mut branch.steps, visit));
            }
            PipelineDslStep::Generator(step) => {
                let branches = step.branches.iter_mut();
                branches.for_each(|branch| for_each_node(&mut branch.steps, visit));
            }
        }
    }
}

/// For each node of a request, its pipeline and the step of the recipe that gives it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DslNodeSteps {
    /// The pipeline and the step, both from 0. The chart steps are not counted.
    nodes: BTreeMap<NodeId, (usize, usize)>,
    pub(crate) pipelines: usize,
}

impl DslNodeSteps {
    /// Take the marks out of the graph of these pipelines. A node that no step writes, as the
    /// join of several views, belongs to the last step of the nodes that it reads.
    pub(super) fn take(graph: &mut GraphSpec, pipelines: usize) -> Result<Self> {
        let mut before = BTreeMap::<&NodeId, Vec<&NodeId>>::new();
        for edge in &graph.edges {
            let read = before.entry(&edge.target.node_id).or_default();
            read.push(&edge.source.node_id);
        }
        let mut own = BTreeMap::new();
        for node in &graph.nodes {
            let mark = node
                .metadata
                .get(WRITTEN_STEP)
                .map(<(usize, usize)>::deserialize);
            own.insert(&node.id, mark.transpose()?.unwrap_or_default());
        }
        let mut nodes = BTreeMap::<NodeId, (usize, usize)>::new();
        for id in graph.topological_order()? {
            let read = before.get(&id).into_iter().flatten();
            let read = read.filter_map(|id| nodes.get(*id).copied());
            let last = read.fold(own[&id], |a, b| (a.0.max(b.0), a.1.max(b.1)));
            nodes.insert(id, last);
        }
        for node in &mut graph.nodes {
            node.metadata.remove(WRITTEN_STEP);
        }
        Ok(Self { nodes, pipelines })
    }

    /// The pipeline and the step of a node, both from 0.
    pub fn place(&self, node: &NodeId) -> Option<(usize, usize)> {
        self.nodes.get(node).copied()
    }

    /// The nodes of a pipeline before the step at this place.
    pub(super) fn before(&self, pipeline: usize, step: usize) -> BTreeSet<NodeId> {
        let nodes = self.nodes.iter();
        let nodes = nodes.filter(|(_, at)| at.0 == pipeline && at.1 < step);
        nodes.map(|(id, _)| id.clone()).collect()
    }
}
