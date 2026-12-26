//! With several sources, a step reads each source alone, until a merge of sources, a merge
//! of features or a model joins them. The runtime binds one matrix with the columns of all
//! sources, and each node that reads some of them names them in its metadata.

use super::training_request::refuse;
use super::*;

/// The sources that a node reads, in the order of the dataset. A join has one entry for each
/// input. A `sample_augmentation` treats each one alone. Absent: every column of its input.
pub const DSL_SOURCES_METADATA_KEY: &str = "dsl_sources";

const NO_MERGE: &str = "a branch by source needs {\"merge\": \"concat\"} just after it, then one model for all sources. For one model on each source, end each list with a model, and write {\"merge\": \"mean\"}, or {\"merge\": \"predictions\"} and one more model";
const MODELS: &str =
    "a branch by source has a model in some of its lists; end every list with a model, or none";
const PLAIN_MERGE: &str = "the merge after a branch by source joins every source and nothing else; write {\"merge\": \"concat\"}";
const JOINED: &str = "the sources are joined before this branch; put the branch before the merge";
const STEPS: &str = "a list of a branch by source holds X transforms, or X transforms and one model; put this step before the branch or after its merge";
const PARTIAL: &str =
    "a merge of sources joins every source; write {\"merge\": {\"sources\": \"concat\"}}";

/// One list of X steps for one source, by its position.
type Chain = (usize, Vec<PipelineDslStep>);
/// The operators of each view of one step or of consecutive transforms. One view without an
/// operator passes the columns on.
type Views = Vec<(String, Vec<PipelineDslOperatorStep>)>;

pub(super) struct SourceChains<'a> {
    names: &'a [String],
    suffixes: Vec<String>,
}

impl<'a> SourceChains<'a> {
    pub(super) fn new(names: &'a [String]) -> Result<Self> {
        let values = names.iter().cloned().map(serde_json::Value::from);
        let suffixes = fanout_value_suffixes(&values.collect::<Vec<_>>())?;
        Ok(Self { names, suffixes })
    }

    pub(super) fn lower(
        &self,
        steps: Vec<PipelineDslStep>,
        path: &str,
    ) -> Result<Vec<PipelineDslStep>> {
        let mut alone = match self.names.len() {
            1 => Vec::new(),
            count => (0..count).collect(),
        };
        self.steps(steps, &mut alone, path)
    }

    /// `alone` holds the sources that are not joined yet.
    fn steps(
        &self,
        steps: Vec<PipelineDslStep>,
        alone: &mut Vec<usize>,
        path: &str,
    ) -> Result<Vec<PipelineDslStep>> {
        let mut out: Vec<PipelineDslStep> = Vec::with_capacity(steps.len());
        let mut run = Vec::new();
        let mut steps = steps.into_iter().enumerate().peekable();
        while let Some((index, mut step)) = steps.next() {
            let path = format!("{path}.steps[{index}]");
            let is_x = matches!(
                step,
                PipelineDslStep::Transform(_) | PipelineDslStep::ConcatTransform(_)
            );
            if is_x && !alone.is_empty() {
                run.push(step);
                continue;
            }
            self.flush(&mut run, alone, &mut out)?;
            let after_branch = matches!(out.last(), Some(PipelineDslStep::Branch(_)));
            match &mut step {
                PipelineDslStep::Branch(branch)
                    if branch.mode == PipelineDslBranchMode::BySource =>
                {
                    let chains = self.chains(branch, alone, &path)?;
                    let next = steps.peek().map(|(_, next)| next);
                    if self.branch_by_source(branch, chains, next, &mut out, &path)? {
                        steps.next();
                    }
                    alone.clear();
                    continue;
                }
                PipelineDslStep::Branch(branch) => {
                    for branch in &mut branch.branches {
                        let steps = std::mem::take(&mut branch.steps);
                        branch.steps = self.steps(steps, &mut alone.clone(), &path)?;
                    }
                }
                PipelineDslStep::Sequential(sequence) => {
                    let steps = std::mem::take(&mut sequence.steps);
                    sequence.steps = self.steps(steps, alone, &path)?;
                    if sequence.steps.is_empty() {
                        continue;
                    }
                }
                PipelineDslStep::Merge(merge) if merge.merge_mode == "sources" && !after_branch => {
                    self.whole_merge(merge, &path)?;
                    alone.clear();
                    continue;
                }
                PipelineDslStep::Merge(_) | PipelineDslStep::MergeModel(_) => alone.clear(),
                PipelineDslStep::Augmentation(step)
                | PipelineDslStep::SampleAugmentation(step)
                | PipelineDslStep::FeatureAugmentation(step)
                    if !alone.is_empty() =>
                {
                    self.mark(&mut step.metadata, alone);
                }
                // In a list of one source, every other step reads this source.
                PipelineDslStep::Model(step)
                | PipelineDslStep::Tag(step)
                | PipelineDslStep::Exclude(step)
                | PipelineDslStep::Filter(step)
                | PipelineDslStep::SampleFilter(step)
                    if alone.len() == 1 =>
                {
                    self.mark(&mut step.metadata, alone);
                }
                _ => {}
            }
            out.push(step);
        }
        self.flush(&mut run, alone, &mut out)?;
        Ok(out)
    }

    /// Give each source its own copy of consecutive X steps.
    fn flush(
        &self,
        run: &mut Vec<PipelineDslStep>,
        alone: &[usize],
        out: &mut Vec<PipelineDslStep>,
    ) -> Result<()> {
        let run = std::mem::take(run);
        let chains = alone.iter().map(|source| (*source, run.clone()));
        out.extend(self.join(chains.collect())?);
        Ok(())
    }

    /// The steps of each source, in the order of the dataset.
    fn chains(
        &self,
        branch: &mut PipelineDslBranchStep,
        alone: &[usize],
        path: &str,
    ) -> Result<Vec<Chain>> {
        if alone.is_empty() && self.names.len() > 1 {
            return Err(refuse(path, "by_source", JOINED));
        }
        let sources = match alone {
            [] => vec![0],
            alone => alone.to_vec(),
        };
        if let [branch] = branch.branches.as_slice() {
            if branch.selector.is_none() {
                let chain = |source| (source, branch.steps.clone());
                return Ok(sources.into_iter().map(chain).collect());
            }
        }
        let mut chains = BTreeMap::new();
        for branch in std::mem::take(&mut branch.branches) {
            let selector = branch_view_selector_by_source(&branch)?;
            chains.insert(selector.source_ids.join(", "), branch.steps);
        }
        let mut found = Vec::with_capacity(sources.len());
        let mut absent = Vec::new();
        for source in sources {
            match chains.remove(&self.names[source]) {
                Some(steps) => found.push((source, steps)),
                None => absent.push(&self.names[source]),
            }
        }
        if !absent.is_empty() || !chains.is_empty() {
            let detail = format!(
                "the names of the branch must be the sources of the dataset; without steps: {absent:?}; without source: {:?}",
                chains.keys().collect::<Vec<_>>()
            );
            return Err(refuse(path, "by_source", detail));
        }
        Ok(found)
    }

    /// Write a branch by source as joins of X steps, or as a plain branch when each source
    /// has its model. True when the merge `next` is part of it.
    fn branch_by_source(
        &self,
        branch: &PipelineDslBranchStep,
        chains: Vec<Chain>,
        next: Option<&PipelineDslStep>,
        out: &mut Vec<PipelineDslStep>,
        path: &str,
    ) -> Result<bool> {
        let models = chains.iter().filter(|(_, steps)| ends_in_model(steps));
        let models = models.count();
        let refused = |detail| Err(refuse(path, "by_source", detail));
        if models > 0 {
            if models < chains.len() {
                return refused(MODELS);
            }
            match next {
                Some(PipelineDslStep::MergeModel(_)) => {}
                Some(PipelineDslStep::Merge(merge))
                    if merge.output_as == PipelineDslMergeOutput::Predictions
                        || !joins_features(merge) => {}
                _ => return refused(NO_MERGE),
            }
            if let ([_], Some(PipelineDslStep::Merge(merge))) = (chains.as_slice(), next) {
                // The mean of the only model is this model.
                if merge.merge_mode == "fusion" {
                    out.extend(chains.into_iter().flat_map(|(_, steps)| steps));
                    return Ok(true);
                }
            }
            let mut branches = Vec::with_capacity(chains.len());
            for (source, mut steps) in chains {
                if self.names.len() > 1 {
                    let mut ids = BTreeMap::new();
                    rewrite_branch_step_ids(&mut steps, &self.suffixes[source], &mut ids)?;
                    steps = self.steps(steps, &mut vec![source], path)?;
                }
                branches.push(PipelineDslBranch {
                    id: self.suffixes[source].clone(),
                    selector: None,
                    metadata: BTreeMap::new(),
                    steps,
                });
            }
            out.push(PipelineDslStep::Branch(PipelineDslBranchStep {
                mode: PipelineDslBranchMode::Duplication,
                selector: None,
                metadata: branch.metadata.clone(),
                branches,
            }));
            return Ok(false);
        }
        let Some(PipelineDslStep::Merge(merge)) = next.filter(|next| match next {
            PipelineDslStep::Merge(merge) => joins_features(merge),
            _ => false,
        }) else {
            return refused(NO_MERGE);
        };
        if merge.include_original_data || merge.metadata.contains_key("feature_branches") {
            return refused(PLAIN_MERGE);
        }
        self.whole_merge(merge, path)?;
        if !chains.iter().all(|(_, steps)| is_x_chain(steps)) {
            return refused(STEPS);
        }
        out.extend(self.join(chains)?);
        Ok(true)
    }

    /// One join of the sources after each transform list or `concat_transform` of the longest
    /// chain, so that every source has its own state and its columns stay together.
    fn join(&self, chains: Vec<Chain>) -> Result<Vec<PipelineDslStep>> {
        let mut lists = Vec::with_capacity(chains.len());
        for (source, steps) in chains {
            let steps = flat(steps);
            if self.names.len() == 1 {
                return Ok(steps);
            }
            lists.push((source, steps));
        }
        if let [(source, steps)] = lists.as_mut_slice() {
            for step in steps.iter_mut() {
                self.mark_step(step, *source);
            }
            return Ok(std::mem::take(steps));
        }
        let mut lists = lists
            .into_iter()
            .map(|(source, steps)| Ok((source, stages(steps).into_iter())))
            .collect::<Result<Vec<_>>>()?;
        let mut joins = Vec::new();
        loop {
            let stage = lists
                .iter_mut()
                .map(|(source, stages)| (*source, stages.next()));
            let stage = stage.collect::<Vec<_>>();
            let first = stage.iter().find_map(|(_, stage)| Some(&stage.as_ref()?.0));
            let Some(first) = first else {
                return Ok(joins);
            };
            let id = NodeId::new(format!("{first}__sources"))?;
            let mut branches = Vec::new();
            let mut sources = Vec::new();
            for (source, stage) in stage {
                let suffix = &self.suffixes[source];
                let views = match stage {
                    Some((_, views)) => views,
                    None => vec![(String::new(), Vec::new())],
                };
                for (view, mut steps) in views {
                    for step in &mut steps {
                        step.id = NodeId::new(format!("{}__{suffix}", step.id))?;
                        self.mark(&mut step.metadata, &[source]);
                    }
                    let view = if view.is_empty() {
                        view
                    } else {
                        format!(".{view}")
                    };
                    branches.push(PipelineDslConcatBranch {
                        id: format!("{suffix}{view}"),
                        steps,
                    });
                    sources.push(source);
                }
            }
            let mut metadata = BTreeMap::new();
            self.mark(&mut metadata, &sources);
            joins.push(PipelineDslStep::ConcatTransform(
                PipelineDslConcatTransformStep {
                    id,
                    branches,
                    metadata,
                    seed_label: None,
                    representation: None,
                    variants: Vec::new(),
                    param_generators: Vec::new(),
                    shape: None,
                },
            ));
        }
    }

    fn mark(&self, metadata: &mut BTreeMap<String, serde_json::Value>, sources: &[usize]) {
        let names = sources.iter().map(|source| &self.names[*source]);
        let names = serde_json::json!(names.collect::<Vec<_>>());
        metadata.insert(DSL_SOURCES_METADATA_KEY.into(), names);
    }

    fn mark_step(&self, step: &mut PipelineDslStep, source: usize) {
        match step {
            PipelineDslStep::Transform(step) => self.mark(&mut step.metadata, &[source]),
            PipelineDslStep::ConcatTransform(step) => {
                self.mark(&mut step.metadata, &vec![source; step.branches.len()]);
                let steps = step
                    .branches
                    .iter_mut()
                    .flat_map(|branch| &mut branch.steps);
                steps.for_each(|step| self.mark(&mut step.metadata, &[source]));
            }
            _ => {}
        }
    }

    /// The declared sources of a merge are all of them, in the order of the dataset.
    fn whole_merge(&self, merge: &PipelineDslMergeStep, path: &str) -> Result<()> {
        let declared = merge.metadata.get("dsl_compat_merge");
        let Some(sources) = declared.and_then(|declared| declared.get("sources")) else {
            return Ok(());
        };
        let whole = |sources: &serde_json::Value| {
            sources == "all" || sources == &serde_json::json!(self.names)
        };
        let accepted = match sources {
            serde_json::Value::Object(options) => {
                let read = ["strategy", "sources", MISSING_SOURCES];
                refuse_unread_keys(options, &read, path, "merge")?;
                options
                    .get("strategy")
                    .is_none_or(|strategy| strategy == "concat")
                    && options.get("sources").is_none_or(whole)
            }
            sources => sources == "concat" || sources == true || whole(sources),
        };
        if accepted {
            return Ok(());
        }
        Err(refuse(path, "sources", PARTIAL))
    }
}

/// The steps with every nested list written in place.
fn flat(steps: Vec<PipelineDslStep>) -> Vec<PipelineDslStep> {
    let mut out = Vec::with_capacity(steps.len());
    for step in steps {
        match step {
            PipelineDslStep::Sequential(step) => out.extend(flat(step.steps)),
            step => out.push(step),
        }
    }
    out
}

fn is_x_chain(steps: &[PipelineDslStep]) -> bool {
    steps.iter().all(|step| match step {
        PipelineDslStep::Transform(_) | PipelineDslStep::ConcatTransform(_) => true,
        PipelineDslStep::Sequential(step) => is_x_chain(&step.steps),
        _ => false,
    })
}

fn ends_in_model(steps: &[PipelineDslStep]) -> bool {
    steps.iter().any(step_has_prediction)
}

fn joins_features(merge: &PipelineDslMergeStep) -> bool {
    matches!(merge.merge_mode.as_str(), "features" | "concat" | "sources")
}

/// Consecutive transforms, or one `concat_transform`, with the ID of the first step.
fn stages(steps: Vec<PipelineDslStep>) -> Vec<(NodeId, Views)> {
    let mut stages: Vec<(NodeId, Views)> = Vec::new();
    let mut open = false;
    for step in steps {
        match step {
            PipelineDslStep::Transform(step) => {
                match stages.last_mut().filter(|_| open) {
                    Some((_, views)) => views[0].1.push(step),
                    None => stages.push((step.id.clone(), vec![(String::new(), vec![step])])),
                }
                open = true;
            }
            PipelineDslStep::ConcatTransform(step) => {
                let views = step.branches.into_iter();
                let views = views.map(|branch| (branch.id, branch.steps)).collect();
                stages.push((step.id, views));
                open = false;
            }
            _ => {}
        }
    }
    stages
}
