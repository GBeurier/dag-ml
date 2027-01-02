//! With several sources, a step reads each source alone, until a merge of sources, a merge
//! of features or a model joins them. `feature_augmentation` gives several views of each
//! source, and the next steps read each view alone in the same way. The runtime binds one
//! matrix with the columns of all, and each node that reads some of them names them in its
//! metadata.

use super::compat::FEATURE_AUGMENTATION_ACTION as ACTION;
use super::training_request::refuse;
use super::written_steps::copy_mark;
use super::*;
use crate::runtime::RESIDUAL_TARGET_EXECUTION_METADATA_KEY;

/// The sources that a node reads, in the order of the dataset. A join has one entry for each
/// input. A `sample_augmentation` treats each one alone. Absent: every column of its input.
pub const DSL_SOURCES_METADATA_KEY: &str = "dsl_sources";

/// The names that a join gives to its inputs, when `feature_augmentation` made new views.
/// `dsl_sources` of the next nodes reads these names.
pub const DSL_VIEWS_METADATA_KEY: &str = "dsl_views";

/// The name of the array that a join makes of its inputs. For each sample it has two axes, the
/// inputs and their columns. Absent: the join puts the columns side by side.
pub const DSL_STACK_METADATA_KEY: &str = "dsl_stack";

/// The parameter where the owner of an operator names the sources that it takes apart from the
/// others. Absent: every one of its input.
pub const OPERATOR_SOURCES_PARAM: &str = "operator_sources";

const NO_MERGE: &str = "a branch by source without a model needs {\"merge\": \"concat\"} just after it, then one model for all sources. For one model on each source, end each list with a model";
const AFTER_MODELS: &str = "each source has its model, so this merge joins their features for no step of theirs; end the recipe here, or write {\"merge\": \"mean\"}, or {\"merge\": \"predictions\"} and one more model";
const MODELS: &str =
    "a branch by source has a model in some of its lists; end every list with a model, or none";
const PLAIN_MERGE: &str = "the merge after a branch by source joins every source and nothing else; write {\"merge\": \"concat\"}";
const JOINED: &str = "the sources are joined before this branch; put the branch before the merge";
const STEPS: &str = "without a model, a list of a branch by source holds X transforms and plain branches with {\"merge\": \"features\"}: the sources are joined, so each one keeps the same rows. Put this step before the branch or after its merge, or end each list with a model";
const FORMS: &str = "write \"concat\" for the columns side by side, \"stack\" for an array of sources x columns, \"dict\" for an operator that reads each source by its name, or a list of sources";
const APART: &str =
    "the sources are joined before this merge; put it just after the steps of the sources";

/// What a merge of sources gives to the next steps.
struct SourceMerge {
    /// The positions of the chosen sources, in the written order. None: every source.
    chosen: Option<Vec<usize>>,
    /// The name of the array of a stack.
    stack: Option<String>,
}

impl SourceMerge {
    fn is_plain(&self) -> bool {
        self.chosen.is_none() && self.stack.is_none()
    }

    /// Whether the merge keeps this source.
    fn position(&self, source: usize) -> Option<usize> {
        match &self.chosen {
            Some(chosen) => chosen.iter().position(|other| *other == source),
            None => Some(source),
        }
    }
}

/// One list of steps for one source, by its position.
type SourceList = (usize, Vec<PipelineDslStep>);

/// Columns that the next steps read alone: a source, or a view of it.
#[derive(Clone)]
struct Stream {
    source: usize,
    name: String,
    /// The end of the node IDs of its steps.
    label: String,
    /// The operators that made it, to add no view twice.
    made: Vec<serde_json::Value>,
}

/// X steps that read the columns `input` (none: every column) and give those of `stream`.
struct Chain {
    input: Option<String>,
    stream: Stream,
    steps: Vec<PipelineDslStep>,
}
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
            count => (0..count).map(|source| self.stream(source)).collect(),
        };
        self.steps(steps, &mut alone, path)
    }

    fn stream(&self, source: usize) -> Stream {
        Stream {
            source,
            name: self.names[source].clone(),
            label: self.suffixes[source].clone(),
            made: Vec::new(),
        }
    }

    /// `alone` holds the sources and views that are not joined yet.
    fn steps(
        &self,
        steps: Vec<PipelineDslStep>,
        alone: &mut Vec<Stream>,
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
            let views = is_views(&step);
            if views && !run.iter().any(is_views) {
                self.flush(&mut run, alone, &mut out)?;
            }
            if views || (is_x && !(alone.is_empty() && run.is_empty())) {
                run.push(step);
                continue;
            }
            match &step {
                PipelineDslStep::Merge(merge)
                    if merge.merge_mode == "sources" && !run.is_empty() =>
                {
                    // Nothing reads the steps of the sources that the merge leaves out.
                    let read = self.source_merge(merge, &path)?;
                    alone.retain(|stream| read.position(stream.source).is_some());
                }
                _ => {}
            }
            self.flush(&mut run, alone, &mut out)?;
            let after_branch = matches!(out.last(), Some(PipelineDslStep::Branch(_)));
            match &mut step {
                PipelineDslStep::Branch(branch)
                    if branch.mode == PipelineDslBranchMode::BySource =>
                {
                    let chains = self.chains(branch, alone, &path)?;
                    let ends = steps.len() < 2;
                    let next = steps.peek().map(|(_, next)| next);
                    if self.branch_by_source(
                        branch,
                        alone,
                        chains,
                        (next, ends),
                        &mut out,
                        &path,
                    )? {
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
                    let read = self.source_merge(merge, &path)?;
                    if !read.is_plain() {
                        if alone.is_empty() {
                            return Err(refuse(&path, "sources", APART));
                        }
                        let chains = self.read(alone);
                        out.extend(self.join_merged(chains, &read, &path)?);
                        copy_mark(&merge.metadata, out.last_mut());
                    } else if !alone.is_empty() {
                        // The last steps of the sources joined them already.
                        let is_join =
                            |step: &&mut _| matches!(step, PipelineDslStep::ConcatTransform(_));
                        copy_mark(&merge.metadata, out.iter_mut().rfind(is_join));
                    }
                    alone.clear();
                    continue;
                }
                PipelineDslStep::Merge(_) | PipelineDslStep::MergeModel(_) => alone.clear(),
                PipelineDslStep::Augmentation(step)
                | PipelineDslStep::SampleAugmentation(step)
                | PipelineDslStep::FeatureAugmentation(step)
                    if !alone.is_empty() =>
                {
                    mark_streams(&mut step.metadata, alone);
                }
                // In a list of one source, every other step reads this source.
                PipelineDslStep::Model(step)
                | PipelineDslStep::Tag(step)
                | PipelineDslStep::Exclude(step)
                | PipelineDslStep::Filter(step)
                | PipelineDslStep::SampleFilter(step)
                    if alone.len() == 1 =>
                {
                    mark_streams(&mut step.metadata, alone);
                }
                _ => {}
            }
            out.push(step);
        }
        self.flush(&mut run, alone, &mut out)?;
        Ok(out)
    }

    /// Give each source and view its own copy of consecutive X steps.
    fn flush(
        &self,
        run: &mut Vec<PipelineDslStep>,
        alone: &mut Vec<Stream>,
        out: &mut Vec<PipelineDslStep>,
    ) -> Result<()> {
        if run.is_empty() {
            return Ok(());
        }
        let run = std::mem::take(run);
        let head = run.first().and_then(|step| match step {
            PipelineDslStep::ConcatTransform(step) if step.metadata.contains_key(ACTION) => {
                Some(step.clone())
            }
            _ => None,
        });
        let chains = match alone.is_empty() {
            true => self.expand(self.whole(), run)?,
            false => self.expand(self.read(alone), run)?,
        };
        *alone = match chains.as_slice() {
            // The steps of one view are plain ones: its columns keep the name that they read.
            [chain] => {
                let named = chain.input.iter().map(|input| Stream {
                    name: input.clone(),
                    ..chain.stream.clone()
                });
                named.collect()
            }
            chains => chains.iter().map(|chain| chain.stream.clone()).collect(),
        };
        out.extend(self.join(chains, head)?);
        Ok(())
    }

    /// The columns of the only source, or of all when they are joined.
    fn whole(&self) -> Vec<Chain> {
        vec![Chain {
            input: None,
            stream: Stream {
                source: 0,
                name: self.names.join("+"),
                label: "raw".into(),
                made: Vec::new(),
            },
            steps: Vec::new(),
        }]
    }

    fn read(&self, streams: &[Stream]) -> Vec<Chain> {
        let chain = |stream: &Stream| Chain {
            input: Some(stream.name.clone()),
            stream: stream.clone(),
            steps: Vec::new(),
        };
        streams.iter().map(chain).collect()
    }

    /// Follow the columns through X steps. A step changes each view. With
    /// `feature_augmentation`, `add` and `replace` apply each operator to every view and
    /// `extend` to the first one. The views of a source stay together: those that were there,
    /// which `replace` drops, then those of each operator.
    fn expand(&self, mut chains: Vec<Chain>, run: Vec<PipelineDslStep>) -> Result<Vec<Chain>> {
        for step in flat(run) {
            let views = match &step {
                PipelineDslStep::ConcatTransform(views) => {
                    let action = views.metadata.get(ACTION);
                    action.map(|action| (views, action))
                }
                _ => None,
            };
            let Some((views, action)) = views else {
                chains.iter_mut().for_each(|chain| chain.push(step.clone()));
                continue;
            };
            let mut next: Vec<Chain> = Vec::new();
            let mut chains_left = chains.into_iter().peekable();
            while let Some(first) = chains_left.next() {
                let source = first.stream.source;
                let mut own = vec![first];
                while let Some(more) = chains_left.next_if(|chain| chain.stream.source == source) {
                    own.push(more);
                }
                let mut made: Vec<Chain> = Vec::new();
                for (view, steps) in added_views(views)? {
                    let count = match action == "extend" {
                        true => 1,
                        false => usize::MAX,
                    };
                    for parent in own.iter().take(count) {
                        let mut chain = Chain {
                            input: parent.input.clone(),
                            stream: parent.stream.clone(),
                            steps: parent.steps.clone(),
                        };
                        steps.iter().for_each(|step| chain.push(step.clone()));
                        let twice = |other: &Chain| other.stream.made == chain.stream.made;
                        if action == "extend" && own.iter().chain(&made).any(twice) {
                            continue;
                        }
                        let base = &parent.stream;
                        let mut label = match base.label == "raw" && self.names.len() == 1 {
                            true => view.to_string(),
                            false => format!("{}.{view}", base.label),
                        };
                        let known = |label: &str| {
                            let labels = own.iter().chain(&made);
                            labels.into_iter().any(|chain| chain.stream.label == label)
                        };
                        if known(&label) {
                            label = format!("{label}.{}", views.id.as_str().replace(':', "."));
                        }
                        chain.stream.name = format!("{}/{label}", self.names[source]);
                        chain.stream.label = label;
                        made.push(chain);
                    }
                }
                if action != "replace" {
                    next.extend(own);
                }
                next.extend(made);
            }
            chains = next;
        }
        Ok(chains)
    }

    /// The steps of each source, in the order of the dataset.
    fn chains(
        &self,
        branch: &mut PipelineDslBranchStep,
        alone: &[Stream],
        path: &str,
    ) -> Result<Vec<SourceList>> {
        if alone.is_empty() && self.names.len() > 1 {
            return Err(refuse(path, "by_source", JOINED));
        }
        let mut sources = match alone {
            [] => vec![0],
            alone => alone.iter().map(|stream| stream.source).collect(),
        };
        sources.dedup();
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
    /// has its model. Without a merge of their predictions these models are candidates, as in a
    /// plain branch. `next` is the step after it, and whether nothing follows that one. True
    /// when the merge `next` is part of the branch.
    fn branch_by_source(
        &self,
        branch: &PipelineDslBranchStep,
        alone: &[Stream],
        chains: Vec<SourceList>,
        (next, ends): (Option<&PipelineDslStep>, bool),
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
            // A merge of the features after these models has nothing to give when it ends the
            // recipe.
            let (alternatives, merged) = match next {
                Some(PipelineDslStep::MergeModel(_)) => (false, false),
                Some(PipelineDslStep::Merge(merge))
                    if joins_features(merge)
                        && merge.output_as != PipelineDslMergeOutput::Predictions =>
                {
                    let read = self.source_merge(merge, path)?;
                    if !ends || read.chosen.is_some() || read.stack.is_some() {
                        return refused(AFTER_MODELS);
                    }
                    (true, true)
                }
                // The mean of the only model is this model.
                Some(PipelineDslStep::Merge(merge)) => {
                    (false, chains.len() == 1 && merge.merge_mode == "fusion")
                }
                _ => (true, false),
            };
            if self.names.len() == 1 && (alternatives || merged) {
                let steps = chains.into_iter().flat_map(|(_, steps)| steps);
                out.extend(self.steps(steps.collect(), &mut alone.to_vec(), path)?);
                return Ok(merged);
            }
            let mut branches = Vec::with_capacity(chains.len());
            for (source, mut steps) in chains {
                if self.names.len() > 1 {
                    let mut ids = BTreeMap::new();
                    let ending = format!("__{}", self.suffixes[source]);
                    rewrite_branch_step_ids(&mut steps, &ending, &mut ids)?;
                }
                let own = alone.iter().filter(|stream| stream.source == source);
                let mut own = own.cloned().collect::<Vec<_>>();
                let mut first = Vec::new();
                if own.len() > 1 {
                    let id = format!("join:{}.{}", place(path), self.suffixes[source]);
                    let id = NodeId::new(id)?;
                    let read = self.read(&own).into_iter().map(|chain| (chain, None));
                    first.push(self.join_stage(id, read.collect(), &BTreeMap::new())?);
                }
                first.extend(self.steps(steps, &mut own, path)?);
                let steps = first;
                branches.push(PipelineDslBranch {
                    id: self.suffixes[source].clone(),
                    selector: Some(serde_json::json!({ "source": self.names[source] })),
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
            return Ok(merged);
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
        let read = self.source_merge(merge, path)?;
        let chains = chains.into_iter();
        let chains = chains.map(|(source, steps)| (source, joined_views(steps)));
        let chains = chains.collect::<Vec<_>>();
        if !chains.iter().all(|(_, steps)| is_x_chain(steps)) {
            return refused(STEPS);
        }
        let whole = alone.is_empty();
        let mut lists = Vec::new();
        for (source, steps) in chains {
            let own = alone.iter().filter(|stream| stream.source == source);
            let own = match whole {
                true => self.whole(),
                false => self.read(&own.cloned().collect::<Vec<_>>()),
            };
            lists.extend(self.expand(own, steps)?);
        }
        if read.is_plain() {
            out.extend(self.join(lists, None)?);
        } else if whole {
            return Err(refuse(path, "sources", APART));
        } else {
            out.extend(self.join_merged(lists, &read, path)?);
        }
        copy_mark(&merge.metadata, out.last_mut());
        Ok(true)
    }

    /// The join of the sources that `merge` keeps, in its order and its form.
    fn join_merged(
        &self,
        mut chains: Vec<Chain>,
        merge: &SourceMerge,
        path: &str,
    ) -> Result<Vec<PipelineDslStep>> {
        chains.retain(|chain| merge.position(chain.stream.source).is_some());
        chains.sort_by_key(|chain| merge.position(chain.stream.source));
        let read = chains.iter().map(|chain| chain.stream.clone());
        let read = read.collect::<Vec<_>>();
        let mut joined = self.join(chains, None)?;
        if joined.is_empty() {
            let id = NodeId::new(format!("join:{}", place(path)))?;
            let read = self.read(&read).into_iter().map(|chain| (chain, None));
            joined.push(self.join_stage(id, read.collect(), &BTreeMap::new())?);
        }
        if let Some(name) = &merge.stack {
            match joined.last_mut() {
                Some(PipelineDslStep::ConcatTransform(join)) if join.branches.len() > 1 => {
                    mark(&mut join.metadata, DSL_STACK_METADATA_KEY, &[name]);
                }
                _ => return Err(refuse(path, "sources", "a stack needs two sources or more")),
            }
        }
        Ok(joined)
    }

    /// One join of the sources and views after each transform list or `concat_transform` of
    /// the longest chain, so that each has its own state and its columns stay together.
    /// `head` is the step that made the views.
    fn join(
        &self,
        mut chains: Vec<Chain>,
        head: Option<PipelineDslConcatTransformStep>,
    ) -> Result<Vec<PipelineDslStep>> {
        if let [chain] = chains.as_mut_slice() {
            let mut steps = std::mem::take(&mut chain.steps);
            if let Some(input) = &chain.input {
                steps.iter_mut().for_each(|step| mark_step(step, input));
            }
            return Ok(steps);
        }
        let mut seen = BTreeMap::new();
        let mut lists = Vec::with_capacity(chains.len());
        for mut chain in chains {
            let steps = stages(std::mem::take(&mut chain.steps));
            for (_, views) in &steps {
                for step in views.iter().flat_map(|(_, steps)| steps) {
                    *seen.entry(step.id.clone()).or_insert(0) += 1;
                }
            }
            lists.push((chain, steps.into_iter()));
        }
        let mut head = head;
        let mut joins = Vec::new();
        loop {
            let stage = lists.iter_mut().map(|(chain, stages)| {
                let read = Chain {
                    input: chain.input.clone(),
                    stream: chain.stream.clone(),
                    steps: Vec::new(),
                };
                // The next stage reads this one.
                chain.input = Some(chain.stream.name.clone());
                (read, stages.next())
            });
            let stage = stage.collect::<Vec<_>>();
            let first = stage.iter().find_map(|(_, stage)| Some(&stage.as_ref()?.0));
            let Some(first) = first else {
                return Ok(joins.into_iter().map(|(_, join)| join).collect());
            };
            let first = head.as_ref().map_or(first, |head| &head.id);
            let id = match self.names.len() {
                1 if head.is_some() => first.to_string(),
                1 => format!("{first}__views"),
                _ => format!("{first}__sources"),
            };
            // A longer chain meets a step one stage later than the others.
            let again = joins.iter().any(|(known, _)| *known == id);
            let id = match again {
                true => format!("{id}.{}", joins.len()),
                false => id,
            };
            let mut join = self.join_stage(NodeId::new(id.as_str())?, stage, &seen)?;
            if let (Some(mut head), PipelineDslStep::ConcatTransform(join)) =
                (head.take(), &mut join)
            {
                head.metadata.remove(ACTION);
                join.metadata.append(&mut head.metadata);
                join.seed_label = head.seed_label;
                join.representation = head.representation;
                join.shape = head.shape;
            }
            joins.push((id, join));
        }
    }

    /// One join: the columns of each chain after its stage, if it has one.
    fn join_stage(
        &self,
        id: NodeId,
        stage: Vec<(Chain, Option<(NodeId, Views)>)>,
        seen: &BTreeMap<NodeId, usize>,
    ) -> Result<PipelineDslStep> {
        let mut branches = Vec::new();
        let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
        for (chain, stage) in stage {
            let label = &chain.stream.label;
            let views = match stage {
                Some((_, views)) => views,
                None => vec![(String::new(), Vec::new())],
            };
            for (view, mut steps) in views {
                for step in &mut steps {
                    if self.names.len() > 1 || seen.get(&step.id).is_some_and(|count| *count > 1) {
                        step.id = NodeId::new(format!("{}__{label}", step.id))?;
                    }
                    if let Some(input) = &chain.input {
                        mark(&mut step.metadata, DSL_SOURCES_METADATA_KEY, &[input]);
                    }
                }
                let view = if view.is_empty() {
                    view
                } else {
                    format!(".{view}")
                };
                branches.push(PipelineDslConcatBranch {
                    id: format!("{label}{view}"),
                    steps,
                });
                inputs.extend(chain.input.clone());
                outputs.push(chain.stream.name.clone());
            }
        }
        let mut metadata = BTreeMap::new();
        if !inputs.is_empty() {
            mark(&mut metadata, DSL_SOURCES_METADATA_KEY, &inputs);
        }
        if inputs != outputs {
            mark(&mut metadata, DSL_VIEWS_METADATA_KEY, &outputs);
        }
        Ok(PipelineDslStep::ConcatTransform(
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
        ))
    }

    /// The sources and the form that a merge of sources declares.
    fn source_merge(&self, merge: &PipelineDslMergeStep, path: &str) -> Result<SourceMerge> {
        let mut read = SourceMerge {
            chosen: None,
            stack: None,
        };
        let declared = merge.metadata.get("dsl_compat_merge");
        let Some(sources) = declared.and_then(|declared| declared.get("sources")) else {
            return Ok(read);
        };
        let refused = |key: &str, detail: &str| Err(refuse(path, key, detail));
        let (mut form, mut chosen, mut name) = (None, None, "merged");
        match sources {
            serde_json::Value::Object(options) => {
                let labels = ["output_name", "preserve_source_info", "on_incompatible"];
                let keys = ["strategy", "sources", MISSING_SOURCES, "weights"];
                let keys = Vec::from_iter(keys.into_iter().chain(labels));
                refuse_unread_keys(options, &keys, path, "merge")?;
                if options.contains_key("weights") {
                    return refused("weights", "a merge of sources has no weights, and nirs4all 1.10 did not read them: remove `weights`, or write a step that multiplies the columns in the list of a source of the branch, or `source_weights` of a multimodal model");
                }
                if options.get(labels[1]).is_some_and(|keeps| keeps != true) {
                    return refused(labels[1], "the joined sources always keep their names");
                }
                if options.get(labels[2]).is_some_and(|way| way != "error") {
                    return refused(labels[2], "sources of several widths have no stack: write the strategy \"concat\", or give them one width in a branch by source");
                }
                form = options.get("strategy");
                chosen = options.get("sources");
                name = options
                    .get(labels[0])
                    .and_then(|name| name.as_str())
                    .unwrap_or(name);
            }
            serde_json::Value::Array(_) => chosen = Some(sources),
            sources if sources == "all" || sources == true => {}
            sources => form = Some(sources),
        }
        match form.map(|form| form.as_str()) {
            None | Some(Some("concat" | "dict")) => {}
            Some(Some("stack")) => read.stack = Some(name.to_string()),
            Some(_) => return refused("sources", FORMS),
        }
        let Some(serde_json::Value::Array(chosen)) = chosen.filter(|chosen| *chosen != "all")
        else {
            let known = chosen.is_none_or(|chosen| chosen == "all");
            return if known {
                Ok(read)
            } else {
                refused("sources", FORMS)
            };
        };
        let mut found: Vec<usize> = Vec::new();
        for source in chosen {
            let position = match source {
                serde_json::Value::String(name) => {
                    self.names.iter().position(|other| other == name)
                }
                source => source.as_u64().map(|at| at as usize),
            };
            match position.filter(|at| *at < self.names.len() && !found.contains(at)) {
                Some(position) => found.push(position),
                None => {
                    let names = self.names.join("`, `");
                    let detail = format!("{source} is no source of the dataset, or is there twice; the sources are `{names}`");
                    return refused("sources", &detail);
                }
            }
        }
        if found.is_empty() {
            return refused("sources", "the list of sources is empty");
        }
        if !found.iter().copied().eq(0..self.names.len()) {
            read.chosen = Some(found);
        }
        Ok(read)
    }
}

/// These steps with each plain branch of X steps, and its merge of features, as one
/// `concat_transform`: both give the same columns side by side.
fn joined_views(steps: Vec<PipelineDslStep>) -> Vec<PipelineDslStep> {
    let mut found: Vec<PipelineDslStep> = Vec::with_capacity(steps.len());
    for step in steps {
        let views = match (found.last(), &step) {
            (Some(PipelineDslStep::Branch(branch)), PipelineDslStep::Merge(merge)) => {
                views_of(branch, merge)
            }
            _ => None,
        };
        match views {
            Some(views) => *found.last_mut().expect("the branch is there") = views,
            None => found.push(step),
        }
    }
    found
}

fn views_of(
    branch: &PipelineDslBranchStep,
    merge: &PipelineDslMergeStep,
) -> Option<PipelineDslStep> {
    let joins_all = branch.mode == PipelineDslBranchMode::Duplication
        && merge.merge_mode == "features"
        && !merge.include_original_data
        && !merge.metadata.contains_key("feature_branches");
    let views = branch.branches.iter().filter(|_| joins_all).map(|view| {
        let steps = view.steps.iter().map(|step| match step {
            PipelineDslStep::Transform(step) => Some(step.clone()),
            _ => None,
        });
        let steps = steps.collect::<Option<Vec<_>>>()?;
        (!steps.is_empty()).then(|| PipelineDslConcatBranch {
            id: view.id.clone(),
            steps,
        })
    });
    let branches = views.collect::<Option<Vec<_>>>()?;
    let mut joined = PipelineDslStep::ConcatTransform(PipelineDslConcatTransformStep {
        id: merge.id.clone(),
        branches,
        metadata: BTreeMap::new(),
        seed_label: None,
        representation: None,
        variants: Vec::new(),
        param_generators: Vec::new(),
        shape: None,
    });
    copy_mark(&merge.metadata, Some(&mut joined));
    joins_all.then_some(joined)
}

/// The position in `sources` of the one that a node with this metadata reads, with their number.
pub(super) fn own_source(
    sources: &[String],
    metadata: Option<&BTreeMap<String, serde_json::Value>>,
) -> Option<(usize, usize)> {
    if sources.len() == 1 {
        return Some((0, 1));
    }
    let read = metadata?.get(DSL_SOURCES_METADATA_KEY)?.as_array()?;
    let [serde_json::Value::String(read)] = read.as_slice() else {
        return None;
    };
    Some((source_of(sources, read)?, sources.len()))
}

/// The position of the source of these columns: a view has the name of its source before a slash.
pub(super) fn source_of(sources: &[String], columns: &str) -> Option<usize> {
    let is_own = |name: &str| {
        let rest = columns.strip_prefix(name);
        rest.is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    };
    let found = sources.iter().enumerate();
    found
        .filter(|(_, name)| is_own(name))
        .max_by_key(|(_, name)| name.len())
        .map(|(index, _)| index)
}

/// The sources that a result of `graph` depends on, of the `sources` that made it. The answer goes
/// from the last nodes, and from those that choose rows, back to the first join that names its
/// sources, or to the operator that names those that it takes. The steps before can read more, and
/// they change each source alone, up to a node without a name: it reads all of its input.
pub fn sources_read<'a>(graph: &GraphSpec, sources: &'a [String]) -> BTreeSet<&'a str> {
    let (nodes, edges) = (&graph.nodes, &graph.edges);
    let is_first = |node: &&NodeSpec| {
        matches!(
            node.kind,
            NodeKind::Tag | NodeKind::Exclude | NodeKind::Split
        ) || edges.iter().all(|edge| edge.source.node_id != node.id)
    };
    // Each node, and whether the names after it say which of its columns count.
    let first = nodes.iter().filter(is_first).map(|node| (node, false));
    let mut next = first.collect::<Vec<_>>();
    let (mut seen, mut read) = (BTreeSet::new(), BTreeSet::new());
    while let Some((node, is_known)) = next.pop() {
        if !seen.insert((&node.id, is_known)) {
            continue;
        }
        let joined = node.metadata.get(DSL_SOURCES_METADATA_KEY);
        let named = joined.or_else(|| node.params.get(OPERATOR_SOURCES_PARAM));
        if joined.is_none() || !is_known {
            let names = named.and_then(|named| named.as_array());
            for columns in names.into_iter().flatten().filter_map(|name| name.as_str()) {
                read.extend(source_of(sources, columns).map(|at| sources[at].as_str()));
            }
        }
        let before = || edges.iter().filter(|edge| edge.target.node_id == node.id);
        // A model of predictions takes the names and the targets of the rows at `x_original`, and
        // the learner of a residual its features.
        let of_rows = |port: &PortSpec| {
            port.name == "x_original"
                && !(node.metadata).contains_key(RESIDUAL_TARGET_EXECUTION_METADATA_KEY)
        };
        let mut data = node.ports.inputs.iter().filter(|port| {
            let is_fed = before().any(|edge| edge.target.port_name == port.name);
            port.kind == PortKind::Data && !is_fed && !of_rows(port)
        });
        if named.is_none() && data.next().is_some() {
            return sources.iter().map(String::as_str).collect();
        }
        let is_before = |other: &&NodeSpec| before().any(|edge| edge.source.node_id == other.id);
        let steps = nodes.iter().filter(is_before);
        next.extend(steps.map(|other| (other, named.is_some())));
    }
    read
}

impl Chain {
    fn push(&mut self, step: PipelineDslStep) {
        let made = match &step {
            PipelineDslStep::Transform(step) => serde_json::json!([step.operator, step.params]),
            PipelineDslStep::ConcatTransform(step) => {
                let steps = step.branches.iter().flat_map(|branch| &branch.steps);
                let steps = steps.map(|step| serde_json::json!([step.operator, step.params]));
                serde_json::json!({"concat": steps.collect::<Vec<_>>()})
            }
            _ => serde_json::Value::Null,
        };
        self.stream.made.push(made);
        self.steps.push(step);
    }
}

fn mark(metadata: &mut BTreeMap<String, serde_json::Value>, key: &str, names: &[impl AsRef<str>]) {
    let names = names.iter().map(AsRef::as_ref).collect::<Vec<&str>>();
    metadata.insert(key.into(), serde_json::json!(names));
}

fn mark_streams(metadata: &mut BTreeMap<String, serde_json::Value>, streams: &[Stream]) {
    let names = streams.iter().map(|stream| &stream.name);
    mark(
        metadata,
        DSL_SOURCES_METADATA_KEY,
        &names.collect::<Vec<_>>(),
    );
}

fn mark_step(step: &mut PipelineDslStep, source: &str) {
    match step {
        PipelineDslStep::Transform(step) => {
            mark(&mut step.metadata, DSL_SOURCES_METADATA_KEY, &[source])
        }
        PipelineDslStep::ConcatTransform(step) => {
            let names = vec![source; step.branches.len()];
            mark(&mut step.metadata, DSL_SOURCES_METADATA_KEY, &names);
            let steps = step.branches.iter_mut();
            steps
                .flat_map(|branch| &mut branch.steps)
                .for_each(|step| mark(&mut step.metadata, DSL_SOURCES_METADATA_KEY, &[source]));
        }
        _ => {}
    }
}

/// The name and the steps of each view that `feature_augmentation` adds. The transforms of a
/// `concat_transform` in its list have the name of their view before a dot: together they are
/// one view.
fn added_views(
    views: &PipelineDslConcatTransformStep,
) -> Result<Vec<(&str, Vec<PipelineDslStep>)>> {
    let mut added: Vec<(&str, Vec<PipelineDslStep>)> = Vec::new();
    for branch in &views.branches {
        let Some((view, part)) = branch.id.split_once('.') else {
            // Without an operator, it is the earlier views themselves.
            if !branch.steps.is_empty() {
                let steps = branch.steps.iter().cloned();
                let steps = steps.map(PipelineDslStep::Transform).collect();
                added.push((branch.id.as_str(), steps));
            }
            continue;
        };
        if added.last().is_none_or(|(last, _)| *last != view) {
            let mut join = views.clone();
            join.id = NodeId::new(format!("{}.{view}", views.id))?;
            join.branches.clear();
            join.metadata.remove(ACTION);
            added.push((view, vec![PipelineDslStep::ConcatTransform(join)]));
        }
        if let Some((_, steps)) = added.last_mut() {
            if let [PipelineDslStep::ConcatTransform(join)] = steps.as_mut_slice() {
                join.branches.push(PipelineDslConcatBranch {
                    id: part.to_string(),
                    steps: branch.steps.clone(),
                });
            }
        }
    }
    Ok(added)
}

/// `feature_augmentation`, which the DSL writes as a `concat_transform` with its action.
fn is_views(step: &PipelineDslStep) -> bool {
    matches!(step, PipelineDslStep::ConcatTransform(step) if step.metadata.contains_key(ACTION))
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

/// The place of a step, in the characters of a node ID.
fn place(path: &str) -> String {
    path.replace('[', ".").replace(']', "")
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
