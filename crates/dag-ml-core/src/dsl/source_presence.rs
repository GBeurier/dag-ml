//! A stack whose first models read one source each, when samples lack a source.
//!
//! Each first model learns from the training samples that have its source, and predicts no other
//! one. The final model receives, for each first model, its predictions, which are 0 for a sample
//! without the source, and one column that says which samples have it. The runtime checks these
//! rows in every fold from the presence that the graph signs here.

use std::collections::BTreeSet;

use super::compat_helpers::MISSING_SOURCES;
use super::training_request::step_metadata_mut;
use super::*;
use crate::graph::NodeSpec;
use crate::ids::SampleId;
use crate::runtime::PredictionAvailability;

const SIGNED: &str = "prediction_availability";
const ONE_SOURCE: &str = "prediction_availability_source";
const FINAL: &str = "prediction_availability_meta";

/// Mark the models of such stacks in one pipeline. Returns the sources that its first models read.
pub(super) fn mark_models_of_sources(
    spec: &mut PipelineDslSpec,
    registry: &ControllerRegistry,
    data: &TrainingDataFacts,
    path: &str,
) -> Result<BTreeSet<String>> {
    if !data.presence_columns {
        return Ok(BTreeSet::new());
    }
    let graph = compile_pipeline_dsl_with_controller_registry(spec, registry)?;
    let held_out = graph.edges.iter().filter(|edge| edge.contract.requires_oof);
    let mut first = BTreeMap::new();
    let mut last = BTreeSet::new();
    for edge in held_out {
        let node = |id: &NodeId| graph.nodes.iter().find(|node| node.id == *id);
        let Some(target) = node(&edge.target.node_id) else {
            continue;
        };
        // The mean of the predictions has no place for a missing one: its models need every
        // sample.
        if target.kind == NodeKind::Model {
            last.insert(&target.id);
            let source = one_source(&graph, &edge.source.node_id, &data.joined_sources);
            first.insert(&edge.source.node_id, source);
        }
    }
    let read = first.values().flatten().cloned().collect::<BTreeSet<_>>();
    if read.is_empty() {
        return Ok(read);
    }
    let both = first.keys().find(|id| last.contains(*id));
    let several = first.iter().find(|(_, source)| source.is_none());
    if let Some(id) = both.or(several.map(|(id, _)| id)) {
        let detail = format!("with samples that lack a source, each model before the final one reads one source, and `{id}` reads other columns; write one list of steps for each source, and one model after the merge");
        return Err(refuse(path, MISSING_SOURCES, detail));
    }
    let marks = first.iter().map(|(id, source)| {
        let source = source.as_ref().expect("refused above");
        ((*id).clone(), ONE_SOURCE, serde_json::json!(source))
    });
    let ends = last.iter().map(|id| ((*id).clone(), FINAL, true.into()));
    for (id, key, value) in marks.chain(ends).collect::<Vec<_>>() {
        let metadata = step_metadata_mut(&mut spec.steps, &id);
        let metadata =
            metadata.ok_or_else(|| refuse(path, "steps", format!("`{id}` is no step")))?;
        metadata.insert(key.into(), value);
    }
    Ok(read)
}

/// Sign which training samples have each source, beside the marks of the models.
pub(super) fn sign_presence(
    spec: &mut PipelineDslSpec,
    read: &BTreeSet<String>,
    data: &TrainingDataFacts,
) -> Result<()> {
    if read.is_empty() {
        return Ok(());
    }
    let records = data.relations.records.iter();
    let sample_ids = records
        .map(|row| row.sample_id.clone())
        .collect::<Vec<SampleId>>();
    let has = |lacking: Option<&BTreeSet<SampleId>>| {
        let has = |id| lacking.is_none_or(|lacking| !lacking.contains(id));
        sample_ids.iter().map(has).collect::<Vec<_>>()
    };
    let source_presence = read.iter().map(|source| {
        let presence = has(data.absent_samples.get(source));
        (source.clone(), presence)
    });
    let targets = data.targets.iter().map(|target| target.name.clone());
    let mut availability = PredictionAvailability {
        schema_version: 1,
        source_presence: source_presence.collect(),
        target_names: targets.collect(),
        target_validity_masks: vec![vec![true; data.targets.len()]; sample_ids.len()],
        class_labels: None,
        sample_labels: None,
        sample_ids: sample_ids.clone(),
    };
    if !data.sample_classes.is_empty() {
        let names = &data.targets[0].class_labels;
        let number = |id: &SampleId| {
            let class = &data.sample_classes[id];
            let place = names.iter().position(|name| name == class);
            place.map_or_else(|| class.parse().ok(), |place| Some(place as f64))
        };
        let labels = sample_ids.iter().map(number).collect::<Vec<_>>();
        let mut classes = labels.iter().flatten().copied().collect::<Vec<_>>();
        classes.sort_by(f64::total_cmp);
        classes.dedup();
        availability.class_labels = Some(classes);
        availability.sample_labels = Some(labels);
    }
    spec.metadata
        .insert(SIGNED.into(), serde_json::to_value(availability)?);
    Ok(())
}

/// The only source that a model reads, through the steps before it.
fn one_source(graph: &GraphSpec, model: &NodeId, sources: &[String]) -> Option<String> {
    let mut read = BTreeSet::new();
    let mut open = vec![model];
    let mut seen = BTreeSet::new();
    while let Some(id) = open.pop() {
        if !seen.insert(id) {
            continue;
        }
        let node = graph.nodes.iter().find(|node| node.id == *id)?;
        let marked = marked_sources(node, sources);
        let edges = graph.edges.iter().filter(|edge| edge.target.node_id == *id);
        let before = edges.filter(|edge| edge.contract.kind == PortKind::Data);
        let before = before.map(|edge| &edge.source.node_id).collect::<Vec<_>>();
        match marked {
            Some(marked) => read.extend(marked),
            None if before.is_empty() => return None,
            None => open.extend(before),
        }
    }
    let mut read = read.into_iter();
    let only = read.next()?;
    read.next().is_none().then_some(only)
}

/// The sources of the marks of a node. A view has the name of its source before a slash.
fn marked_sources(node: &NodeSpec, sources: &[String]) -> Option<BTreeSet<String>> {
    let marks = node.metadata.get(DSL_SOURCES_METADATA_KEY)?.as_array()?;
    let source = |mark: &serde_json::Value| {
        let mark = mark.as_str()?;
        let own = |name: &&String| {
            let rest = mark.strip_prefix(name.as_str());
            rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
        };
        sources
            .iter()
            .filter(own)
            .max_by_key(|name| name.len())
            .cloned()
    };
    marks.iter().map(source).collect()
}
