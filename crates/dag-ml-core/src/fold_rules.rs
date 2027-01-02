//! The folds that a recipe asks for by a word: `{"split": "kfold", "n_splits": 5}`.
//!
//! They read no features and need no library of a language. The words, the parameters and
//! their defaults are those of scikit-learn, and so are the folds: the same rows and the same
//! `random_state` give the same folds there. Samples of one group, unit or origin are one
//! element, which no fold separates; an element stands where its first sample does.
//!
//! One case has no order to follow: scikit-learn leaves open which of two groups of the same
//! size `group_kfold` deals first when there are more than sixteen groups. Here it is the last one in
//! the order of [`group_ranks`](crate::group_ranks).

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;

use crate::generation::python_random::PythonRandom;
use crate::plan::{CampaignSpec, SplitInvocation};
use crate::{
    group_ranks, ControllerId, DagMlError, GroupId, Relations, Result, SampleId, SplitFoldIndices,
    TrainingRequest,
};

/// The controller of a split whose folds DAG-ML makes. No host registers it.
pub const FOLD_RULES_CONTROLLER: &str = "controller:dag-ml.folds";

/// Metadata of a campaign: the class of each training sample.
pub(crate) const SAMPLE_CLASSES: &str = "sample_classes";

/// The parameter that holds the word.
const KIND: &str = "kind";
const RANDOM_STATE: &str = "random_state";

/// The words, in the order of the documentation.
pub(crate) const FOLD_RULES: [&str; 6] = [
    "kfold",
    "stratified_kfold",
    "group_kfold",
    "leave_one_out",
    "leave_one_group_out",
    "shuffle_split",
];

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum FoldRule {
    #[serde(rename = "kfold")]
    KFold {
        #[serde(default = "five")]
        n_splits: usize,
        #[serde(default)]
        shuffle: Option<bool>,
        #[serde(default = "one")]
        n_repeats: usize,
        #[serde(default)]
        random_state: Option<u32>,
    },
    #[serde(rename = "stratified_kfold")]
    StratifiedKFold {
        #[serde(default = "five")]
        n_splits: usize,
        #[serde(default)]
        shuffle: Option<bool>,
        #[serde(default = "one")]
        n_repeats: usize,
        #[serde(default)]
        random_state: Option<u32>,
    },
    #[serde(rename = "group_kfold")]
    GroupKFold {
        #[serde(default = "five")]
        n_splits: usize,
    },
    LeaveOneOut {},
    LeaveOneGroupOut {},
    ShuffleSplit {
        #[serde(default = "ten")]
        n_splits: usize,
        #[serde(default = "a_tenth")]
        test_size: f64,
        #[serde(default)]
        random_state: Option<u32>,
    },
}

fn one() -> usize {
    1
}

fn five() -> usize {
    5
}

fn ten() -> usize {
    10
}

fn a_tenth() -> f64 {
    0.1
}

fn invalid(message: impl Into<String>) -> DagMlError {
    DagMlError::CampaignValidation(message.into())
}

impl FoldRule {
    fn read(params: &BTreeMap<String, serde_json::Value>) -> Result<Self> {
        let word = params.get(KIND).and_then(serde_json::Value::as_str);
        let word = word.unwrap_or_default();
        let rule = serde_json::from_value(serde_json::to_value(params)?);
        let rule: Self = rule.map_err(|error| invalid(format!("`{word}`: {error}")))?;
        rule.check()
            .map_err(|detail| invalid(format!("`{word}`: {detail}")))?;
        Ok(rule)
    }

    fn check(&self) -> std::result::Result<(), String> {
        match self {
            Self::KFold {
                n_splits,
                shuffle,
                n_repeats,
                random_state,
            }
            | Self::StratifiedKFold {
                n_splits,
                shuffle,
                n_repeats,
                random_state,
            } => {
                if *n_repeats == 0 {
                    return Err("`n_repeats` is at least 1".into());
                }
                if *n_repeats > 1 && *shuffle == Some(false) {
                    return Err("each of the `n_repeats` draws the folds again, so `shuffle: false` would give the same folds each time: remove one of the two".into());
                }
                if random_state.is_some() && !self.draws() {
                    return Err("`random_state` changes nothing without `shuffle: true`: write both, or remove it".into());
                }
                at_least_two(*n_splits)
            }
            Self::GroupKFold { n_splits } => at_least_two(*n_splits),
            Self::LeaveOneOut {} | Self::LeaveOneGroupOut {} => Ok(()),
            Self::ShuffleSplit {
                n_splits,
                test_size,
                ..
            } => {
                if *n_splits == 0 {
                    return Err("`n_splits` is at least 1".into());
                }
                if !(*test_size > 0.0 && *test_size < 1.0) {
                    return Err(format!(
                        "`test_size` is the share of the rows that validate, between 0 and 1, and not {test_size}"
                    ));
                }
                Ok(())
            }
        }
    }

    /// Whether the folds depend on `random_state`.
    fn draws(&self) -> bool {
        match self {
            Self::KFold {
                shuffle, n_repeats, ..
            }
            | Self::StratifiedKFold {
                shuffle, n_repeats, ..
            } => *shuffle == Some(true) || *n_repeats > 1,
            Self::ShuffleSplit { .. } => true,
            _ => false,
        }
    }
}

fn at_least_two(n_splits: usize) -> std::result::Result<(), String> {
    match n_splits {
        0 | 1 => Err(
            "`n_splits` is at least 2: write `shuffle_split` with `n_splits: 1` for one split"
                .into(),
        ),
        _ => Ok(()),
    }
}

/// Bind a split that names one of the words. False when it names something else.
pub(crate) fn bind_fold_rule(split: &mut SplitInvocation) -> Result<bool> {
    if split.controller_id.is_some() {
        return Ok(false);
    }
    let named = ["class", "ref", "type", KIND].into_iter().find_map(|key| {
        let word = split.params.get(key)?.as_str()?;
        FOLD_RULES
            .iter()
            .find(|rule| **rule == word)
            .map(|rule| (key, *rule))
    });
    let Some((key, word)) = named else {
        return Ok(false);
    };
    split.params.remove(key);
    split.params.insert(KIND.into(), word.into());
    FoldRule::read(&split.params)?;
    split.controller_id = Some(ControllerId::new(FOLD_RULES_CONTROLLER)?);
    Ok(true)
}

fn is_fold_rule(split: &SplitInvocation) -> bool {
    let controller = split.controller_id.as_ref();
    controller.is_some_and(|id| id.as_str() == FOLD_RULES_CONTROLLER)
}

/// Write the seed of the run in a split that draws its folds and has none. A seed has 31
/// bits, as every operator of a language receives it.
pub(crate) fn seed_fold_rule(split: &mut SplitInvocation, seed: u64) -> Result<()> {
    if is_fold_rule(split)
        && !split.params.contains_key(RANDOM_STATE)
        && FoldRule::read(&split.params)?.draws()
    {
        let seed = seed % (1 << 31);
        split.params.insert(RANDOM_STATE.into(), seed.into());
    }
    Ok(())
}

/// Whether the folds of this request share out the classes. Its host then gives them with
/// [`set_sample_classes`].
pub fn split_reads_classes(request: &TrainingRequest) -> bool {
    let split = request.campaign.split_invocation.as_ref();
    split.is_some_and(|split| {
        let word = split.params.get(KIND).and_then(serde_json::Value::as_str);
        is_fold_rule(split) && word == Some("stratified_kfold")
    })
}

/// Give the class of each training sample to the split of the request.
pub fn set_sample_classes(
    request: &mut TrainingRequest,
    classes: &BTreeMap<SampleId, String>,
) -> Result<()> {
    let classes = serde_json::to_value(classes)?;
    let metadata = &mut request.campaign.metadata;
    metadata.insert(SAMPLE_CLASSES.into(), classes);
    Ok(())
}

/// The folds of `samples`. None when the split names another controller.
pub(crate) fn fold_rule_indices(
    request: &TrainingRequest,
    samples: &[SampleId],
    relations: &Relations,
) -> Result<Option<Vec<SplitFoldIndices>>> {
    let split = request.campaign.split_invocation.as_ref();
    let Some(split) = split.filter(|split| is_fold_rule(split)) else {
        return Ok(None);
    };
    let classes = request.campaign.metadata.get(SAMPLE_CLASSES);
    folds_of(&split.params, samples, relations, classes).map(Some)
}

fn folds_of(
    params: &BTreeMap<String, serde_json::Value>,
    samples: &[SampleId],
    relations: &Relations,
    classes: Option<&serde_json::Value>,
) -> Result<Vec<SplitFoldIndices>> {
    let rule = FoldRule::read(params)?;
    let grouped = matches!(
        rule,
        FoldRule::GroupKFold { .. } | FoldRule::LeaveOneGroupOut {}
    );
    let blocks = relations.blocks()?;
    let elements = Elements::of(samples, &blocks, grouped)?;
    let count = elements.members.len();
    // Only these two words repeat a cross-validation. The draws of `shuffle_split` are all in one.
    let per_repetition = match rule {
        FoldRule::KFold { n_splits, .. } | FoldRule::StratifiedKFold { n_splits, .. } => n_splits,
        _ => usize::MAX,
    };
    let held = match rule {
        FoldRule::KFold {
            n_splits,
            shuffle,
            n_repeats,
            random_state,
        } => {
            elements.enough_for(n_splits)?;
            let mut random = PythonRandom::numpy(random_state.unwrap_or_default());
            let mut held = Vec::new();
            for _ in 0..n_repeats {
                let mut order = (0..count).collect::<Vec<_>>();
                if shuffle == Some(true) || n_repeats > 1 {
                    random.numpy_shuffle(&mut order);
                }
                let mut order = order.into_iter();
                held.extend((0..n_splits).map(|fold| {
                    let size = count / n_splits + usize::from(fold < count % n_splits);
                    order.by_ref().take(size).collect::<Vec<_>>()
                }));
            }
            held
        }
        FoldRule::StratifiedKFold {
            n_splits,
            shuffle,
            n_repeats,
            random_state,
        } => {
            elements.enough_for(n_splits)?;
            let classes = elements.classes(samples, classes)?;
            let mut random = PythonRandom::numpy(random_state.unwrap_or_default());
            let mut held = Vec::new();
            for _ in 0..n_repeats {
                let drawn = shuffle == Some(true) || n_repeats > 1;
                let random = drawn.then_some(&mut random);
                held.extend(stratified(&classes, n_splits, random)?);
            }
            held
        }
        FoldRule::GroupKFold { n_splits } => {
            elements.enough_for(n_splits)?;
            // From the largest group, each one goes to the fold with the fewest rows.
            let mut order = (0..count).collect::<Vec<_>>();
            order.sort_by_key(|element| elements.members[*element].len());
            let mut sizes = vec![0; n_splits];
            let mut held = vec![Vec::new(); n_splits];
            for element in order.into_iter().rev() {
                let smallest = (0..n_splits).min_by_key(|fold| sizes[*fold]);
                let fold = smallest.unwrap_or_default();
                sizes[fold] += elements.members[element].len();
                held[fold].push(element);
            }
            held
        }
        FoldRule::LeaveOneOut {} | FoldRule::LeaveOneGroupOut {} => {
            elements.enough_for(2)?;
            (0..count).map(|element| vec![element]).collect()
        }
        FoldRule::ShuffleSplit {
            n_splits,
            test_size,
            random_state,
        } => {
            elements.enough_for(2)?;
            let size = (test_size * count as f64).ceil() as usize;
            if size == count {
                return Err(invalid(format!(
                    "`shuffle_split` with `test_size` {test_size} holds out all the {count} {}: write a smaller share",
                    elements.name
                )));
            }
            let mut random = PythonRandom::numpy(random_state.unwrap_or_default());
            let draws = (0..n_splits).map(|_| {
                let mut order = (0..count).collect::<Vec<_>>();
                random.numpy_shuffle(&mut order);
                order.truncate(size);
                order
            });
            draws.collect()
        }
    };
    let folds = held
        .iter()
        .enumerate()
        .map(|(index, held)| SplitFoldIndices {
            repetition: (index / per_repetition) as u32,
            ..elements.fold(held)
        });
    Ok(folds.collect())
}

/// What the user of a campaign should know of its folds: the classes that have fewer members than
/// `stratified_kfold` makes folds.
pub(crate) fn fold_warning(campaign: &CampaignSpec) -> Result<Option<String>> {
    let split = campaign.split_invocation.as_ref();
    let Some(split) = split.filter(|split| is_fold_rule(split)) else {
        return Ok(None);
    };
    let (FoldRule::StratifiedKFold { n_splits, .. }, Some(folds)) =
        (FoldRule::read(&split.params)?, &split.fold_set)
    else {
        return Ok(None);
    };
    let elements = Elements::of(&folds.sample_ids, &folds.sample_groups, false)?;
    let mut counts = BTreeMap::<String, usize>::new();
    for class in elements.classes(&folds.sample_ids, campaign.metadata.get(SAMPLE_CLASSES))? {
        *counts.entry(class).or_default() += 1;
    }
    counts.retain(|_, count| *count < n_splits);
    if counts.is_empty() {
        return Ok(None);
    }
    let rare = counts
        .iter()
        .map(|(class, count)| format!("`{class}` has {count}"));
    Ok(Some(format!(
        "`stratified_kfold` makes {n_splits} folds, and some classes have fewer {}, so some folds validate none of them: {}",
        elements.name,
        rare.collect::<Vec<_>>().join(", ")
    )))
}

/// The rows that stay together, as one element each.
struct Elements {
    members: Vec<Vec<usize>>,
    /// What an element is, for a message.
    name: &'static str,
}

impl Elements {
    /// In the order of their first rows, or `ranked` by the names of the groups.
    fn of(
        samples: &[SampleId],
        blocks: &BTreeMap<SampleId, GroupId>,
        ranked: bool,
    ) -> Result<Self> {
        // Without declared groups, a host can give each sample its own name as its group.
        let own = |(sample, block): (&SampleId, &GroupId)| sample.as_str() == block.as_str();
        if ranked && blocks.iter().all(own) {
            return Err(invalid(
                "the split leaves groups out, and the dataset declares no group: write `group_by` beside `split` with the name of a metadata column, or a split without groups, as `kfold` or `leave_one_out`",
            ));
        }
        if blocks.is_empty() {
            return Ok(Self {
                members: (0..samples.len()).map(|row| vec![row]).collect(),
                name: "samples",
            });
        }
        let ranks = group_ranks(blocks.values().map(|block| block.as_str()));
        let mut places = BTreeMap::new();
        let mut members = Vec::<Vec<usize>>::new();
        if ranked {
            members.resize(ranks.len(), Vec::new());
        }
        for (row, sample) in samples.iter().enumerate() {
            let block = blocks.get(sample);
            let block = block.ok_or_else(|| invalid(format!("`{sample}` has no relation")))?;
            let rank = ranks[block.as_str()];
            let place = match ranked {
                true => rank as usize,
                false => *places.entry(rank).or_insert(members.len()),
            };
            if place == members.len() {
                members.push(Vec::new());
            }
            members[place].push(row);
        }
        let alone = !ranked && members.len() == samples.len();
        let name = if alone { "samples" } else { "groups" };
        Ok(Self { members, name })
    }

    fn enough_for(&self, folds: usize) -> Result<()> {
        let count = self.members.len();
        if count >= folds {
            return Ok(());
        }
        let name = self.name;
        Err(invalid(format!(
            "the split makes {folds} folds, and the training data has {count} {name}: ask for fewer folds"
        )))
    }

    /// The class of each element: the most frequent one of its rows, and of two equal ones the
    /// first by name.
    fn classes(
        &self,
        samples: &[SampleId],
        classes: Option<&serde_json::Value>,
    ) -> Result<Vec<String>> {
        let classes = classes.ok_or_else(|| {
            invalid("`stratified_kfold` gives each fold the shares of the classes, and this run learns none: write `kfold`")
        })?;
        let class = |row: &usize| {
            let class = classes[samples[*row].as_str()].as_str();
            class.ok_or_else(|| invalid(format!("the sample `{}` has no class", samples[*row])))
        };
        let elements = self.members.iter().map(|rows| {
            let mut counts = BTreeMap::<&str, usize>::new();
            for row in rows {
                *counts.entry(class(row)?).or_default() += 1;
            }
            let most = counts.into_iter().rev().max_by_key(|(_, count)| *count);
            Ok(most.map_or_else(String::new, |(class, _)| class.to_string()))
        });
        elements.collect()
    }

    /// The rows of one fold, in their order.
    fn fold(&self, held: &[usize]) -> SplitFoldIndices {
        let held = held.iter().flat_map(|element| &self.members[*element]);
        let held = held.copied().collect::<BTreeSet<_>>();
        let rows = 0..self.members.iter().map(Vec::len).sum();
        SplitFoldIndices {
            train: rows.filter(|row| !held.contains(row)).collect(),
            validation: held.into_iter().collect(),
            repetition: 0,
        }
    }
}

/// `StratifiedKFold` of scikit-learn. The classes come in the order of their first elements,
/// so that their names change no fold.
fn stratified(
    classes: &[String],
    n_splits: usize,
    mut random: Option<&mut PythonRandom>,
) -> Result<Vec<Vec<usize>>> {
    let mut order = Vec::<&str>::new();
    let mut members = BTreeMap::<&str, Vec<usize>>::new();
    for (element, class) in classes.iter().enumerate() {
        let of_class = members.entry(class).or_insert_with(|| {
            order.push(class);
            Vec::new()
        });
        of_class.push(element);
    }
    let largest = members.values().map(Vec::len).max().unwrap_or_default();
    if largest < n_splits {
        return Err(invalid(format!(
            "`stratified_kfold` makes {n_splits} folds, and the largest class has {largest} members: ask for fewer folds"
        )));
    }
    let mut held = vec![Vec::new(); n_splits];
    let mut start = 0;
    for class in order {
        let members = &members[class];
        // The class holds these places when the elements are sorted by class, and the
        // places are dealt to the folds in turn.
        let places = start..start + members.len();
        start = places.end;
        let mut folds = places.map(|place| place % n_splits).collect::<Vec<_>>();
        folds.sort_unstable();
        if let Some(random) = random.as_deref_mut() {
            random.numpy_shuffle(&mut folds);
        }
        for (element, fold) in members.iter().zip(folds) {
            held[fold].push(*element);
        }
    }
    Ok(held)
}

#[cfg(test)]
#[path = "fold_rules_tests.rs"]
mod tests;
