use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::campaign::stable_json_fingerprint;
use crate::error::{DagMlError, Result};
use crate::fold::FoldSet;
use crate::ids::{GroupId, ObservationId, SampleId, TargetId};
use crate::policy::{LeakageUnitPolicy, SplitUnit};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoldPartition {
    Train,
    Validation,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntityUnitLevel {
    PhysicalSample,
    SourceSample,
    #[default]
    Observation,
    Combo,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SampleRelation {
    #[serde(default)]
    pub unit_level: EntityUnitLevel,
    #[serde(default)]
    pub unit_id: Option<String>,
    pub observation_id: ObservationId,
    pub sample_id: SampleId,
    #[serde(default)]
    pub source_id: Option<String>,
    #[serde(default)]
    pub rep_id: Option<String>,
    #[serde(default)]
    pub target_id: Option<TargetId>,
    #[serde(default)]
    pub group_id: Option<GroupId>,
    #[serde(default)]
    pub origin_sample_id: Option<SampleId>,
    #[serde(default)]
    pub derived_unit_id: Option<String>,
    #[serde(default)]
    pub component_observation_ids: Vec<ObservationId>,
    #[serde(default)]
    pub sample_influence_weight: Option<f64>,
    #[serde(default)]
    pub quality_flag: Option<String>,
    #[serde(default)]
    pub is_augmented: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub excluded: bool,
    // Metadata + tags carried so a `by_metadata` / `by_tag` branch view selector
    // can match natively in the data provider. Skipped when empty so relation
    // sets without them keep byte-identical fingerprints (existing fixtures and
    // contracts stay unaffected). A non-empty value changes the replay
    // fingerprint because it changes which samples a branch view selects.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

impl SampleRelation {
    pub fn new(observation_id: ObservationId, sample_id: SampleId) -> Self {
        Self {
            unit_level: EntityUnitLevel::Observation,
            unit_id: None,
            observation_id,
            sample_id,
            source_id: None,
            rep_id: None,
            target_id: None,
            group_id: None,
            origin_sample_id: None,
            derived_unit_id: None,
            component_observation_ids: Vec::new(),
            sample_influence_weight: None,
            quality_flag: None,
            is_augmented: false,
            excluded: false,
            metadata: BTreeMap::new(),
            tags: Vec::new(),
        }
    }

    pub fn effective_unit_id(&self) -> Result<String> {
        if let Some(unit_id) = non_empty_optional("unit_id", &self.observation_id, &self.unit_id)? {
            return Ok(unit_id.to_string());
        }

        match self.unit_level {
            EntityUnitLevel::PhysicalSample => Ok(self.sample_id.to_string()),
            EntityUnitLevel::SourceSample => {
                let source_id =
                    non_empty_optional("source_id", &self.observation_id, &self.source_id)?
                        .ok_or_else(|| {
                            DagMlError::CampaignValidation(format!(
                                "source-sample relation `{}` requires source_id",
                                self.observation_id
                            ))
                        })?;
                Ok(format!("{}::{source_id}", self.sample_id))
            }
            EntityUnitLevel::Observation => Ok(self.observation_id.to_string()),
            EntityUnitLevel::Combo => {
                let derived_unit_id = non_empty_optional(
                    "derived_unit_id",
                    &self.observation_id,
                    &self.derived_unit_id,
                )?
                .ok_or_else(|| {
                    DagMlError::CampaignValidation(format!(
                        "combo relation `{}` requires derived_unit_id",
                        self.observation_id
                    ))
                })?;
                Ok(derived_unit_id.to_string())
            }
        }
    }

    fn validate(&self) -> Result<()> {
        non_empty_optional("unit_id", &self.observation_id, &self.unit_id)?;
        non_empty_optional("source_id", &self.observation_id, &self.source_id)?;
        non_empty_optional(
            "derived_unit_id",
            &self.observation_id,
            &self.derived_unit_id,
        )?;
        non_empty_optional("quality_flag", &self.observation_id, &self.quality_flag)?;
        if let Some(rep_id) = &self.rep_id {
            crate::ids::validate_data_name(rep_id)?;
        }

        if let Some(weight) = self.sample_influence_weight {
            if !weight.is_finite() || weight <= 0.0 {
                return Err(DagMlError::CampaignValidation(format!(
                    "relation `{}` has invalid sample_influence_weight",
                    self.observation_id
                )));
            }
        }

        if self.unit_level != EntityUnitLevel::Combo && !self.component_observation_ids.is_empty() {
            return Err(DagMlError::CampaignValidation(format!(
                "relation `{}` has component_observation_ids but is not a combo",
                self.observation_id
            )));
        }

        self.effective_unit_id()?;
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SampleRelationSet {
    #[serde(default)]
    pub records: Vec<SampleRelation>,
}

pub fn relation_set_fingerprint(relations: &SampleRelationSet) -> Result<String> {
    relations.fingerprint()
}

#[derive(Clone, Debug, Serialize)]
struct CanonicalRelationRecord {
    effective_unit_id: String,
    unit_level: EntityUnitLevel,
    unit_id: Option<String>,
    observation_id: ObservationId,
    sample_id: SampleId,
    source_id: Option<String>,
    rep_id: Option<String>,
    target_id: Option<TargetId>,
    group_id: Option<GroupId>,
    origin_sample_id: Option<SampleId>,
    derived_unit_id: Option<String>,
    component_observation_ids: Vec<ObservationId>,
    sample_influence_weight: Option<f64>,
    quality_flag: Option<String>,
    is_augmented: bool,
    // Skipped when false so `excluded=false` relation sets keep byte-identical
    // fingerprints (and existing fixtures/contracts stay unaffected); an
    // `excluded=true` row correctly changes the replay fingerprint because it
    // changes the training set.
    #[serde(default, skip_serializing_if = "is_false")]
    excluded: bool,
    // Skipped when empty so relations without metadata/tags keep byte-identical
    // fingerprints; a non-empty value correctly changes the replay fingerprint
    // because it changes which samples a `by_metadata` / `by_tag` branch view
    // selects.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    metadata: BTreeMap<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tags: Vec<String>,
}

/// Finds the rows of a [`SampleRelationSet`]. Each map is made at its first use.
pub struct RelationIndex<'a> {
    records: &'a [SampleRelation],
    by_observation: OnceCell<HashMap<&'a ObservationId, &'a SampleRelation>>,
    /// The first row of each sample, and the number of its rows.
    by_sample: OnceCell<HashMap<&'a SampleId, (&'a SampleRelation, usize)>>,
}

impl<'a> RelationIndex<'a> {
    pub fn observation(&self, observation_id: &ObservationId) -> Option<&'a SampleRelation> {
        let rows = self.by_observation.get_or_init(|| {
            let mut rows = HashMap::with_capacity(self.records.len());
            for record in self.records {
                rows.entry(&record.observation_id).or_insert(record);
            }
            rows
        });
        rows.get(observation_id).copied()
    }

    pub fn sample_for_observation(&self, observation_id: &ObservationId) -> Option<&'a SampleId> {
        Some(&self.observation(observation_id)?.sample_id)
    }

    fn sample(&self, sample_id: &SampleId) -> Option<(&'a SampleRelation, usize)> {
        let rows = self.by_sample.get_or_init(|| {
            let mut rows = HashMap::with_capacity(self.records.len());
            for record in self.records {
                rows.entry(&record.sample_id).or_insert((record, 0)).1 += 1;
            }
            rows
        });
        rows.get(sample_id).copied()
    }

    pub fn target_for_sample(&self, sample_id: &SampleId) -> Option<&'a TargetId> {
        self.sample(sample_id)?.0.target_id.as_ref()
    }

    pub fn group_for_sample(&self, sample_id: &SampleId) -> Option<&'a GroupId> {
        self.sample(sample_id)?.0.group_id.as_ref()
    }

    pub fn observation_count_for_sample(&self, sample_id: &SampleId) -> usize {
        self.sample(sample_id).map_or(0, |(_, count)| count)
    }
}

impl SampleRelationSet {
    /// The records of `samples`, in the order of this set.
    pub(crate) fn of_samples<'a>(&self, samples: impl IntoIterator<Item = &'a SampleId>) -> Self {
        let samples = samples.into_iter().collect::<BTreeSet<_>>();
        let mut kept = self.clone();
        kept.records
            .retain(|record| samples.contains(&record.sample_id));
        kept
    }

    pub fn validate(&self) -> Result<()> {
        let mut observations = BTreeSet::new();
        let mut observation_samples = BTreeMap::<ObservationId, SampleId>::new();
        let mut unit_ids = BTreeMap::<String, ObservationId>::new();
        let mut sample_targets = BTreeMap::<SampleId, TargetId>::new();
        let mut sample_groups = BTreeMap::<SampleId, GroupId>::new();
        for record in &self.records {
            record.validate()?;
            if !observations.insert(&record.observation_id) {
                return Err(DagMlError::CampaignValidation(format!(
                    "duplicate observation relation `{}`",
                    record.observation_id
                )));
            }
            observation_samples.insert(record.observation_id.clone(), record.sample_id.clone());
            let effective_unit_id = record.effective_unit_id()?;
            if let Some(previous) =
                unit_ids.insert(effective_unit_id.clone(), record.observation_id.clone())
            {
                return Err(DagMlError::CampaignValidation(format!(
                    "relations `{previous}` and `{}` share effective unit id `{effective_unit_id}`",
                    record.observation_id
                )));
            }
            if let Some(target_id) = &record.target_id {
                if let Some(previous) = sample_targets.get(&record.sample_id) {
                    if previous != target_id {
                        return Err(DagMlError::CampaignValidation(format!(
                            "sample `{}` maps to multiple targets",
                            record.sample_id
                        )));
                    }
                } else {
                    sample_targets.insert(record.sample_id.clone(), target_id.clone());
                }
            }
            if let Some(group_id) = &record.group_id {
                if let Some(previous) = sample_groups.get(&record.sample_id) {
                    if previous != group_id {
                        return Err(DagMlError::CampaignValidation(format!(
                            "sample `{}` maps to multiple groups",
                            record.sample_id
                        )));
                    }
                } else {
                    sample_groups.insert(record.sample_id.clone(), group_id.clone());
                }
            }
        }
        for record in &self.records {
            validate_combo_record(record, &observation_samples)?;
        }
        Ok(())
    }

    pub fn fingerprint(&self) -> Result<String> {
        self.validate()?;
        let mut canonical = self
            .records
            .iter()
            .map(|record| {
                let effective_unit_id = record.effective_unit_id()?;
                Ok(CanonicalRelationRecord {
                    effective_unit_id,
                    unit_level: record.unit_level,
                    unit_id: record.unit_id.clone(),
                    observation_id: record.observation_id.clone(),
                    sample_id: record.sample_id.clone(),
                    source_id: record.source_id.clone(),
                    rep_id: record.rep_id.clone(),
                    target_id: record.target_id.clone(),
                    group_id: record.group_id.clone(),
                    origin_sample_id: record.origin_sample_id.clone(),
                    derived_unit_id: record.derived_unit_id.clone(),
                    component_observation_ids: record.component_observation_ids.clone(),
                    sample_influence_weight: record.sample_influence_weight,
                    quality_flag: record.quality_flag.clone(),
                    is_augmented: record.is_augmented,
                    excluded: record.excluded,
                    metadata: record.metadata.clone(),
                    tags: record.tags.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        canonical.sort_by(|left, right| {
            (
                left.effective_unit_id.as_str(),
                left.observation_id.as_str(),
                left.sample_id.as_str(),
            )
                .cmp(&(
                    right.effective_unit_id.as_str(),
                    right.observation_id.as_str(),
                    right.sample_id.as_str(),
                ))
        });
        stable_json_fingerprint(&canonical)
    }

    /// Admit `fold_set` under one policy. See [`admit_fold_set`].
    pub fn validate_against_fold_set(
        &self,
        fold_set: &FoldSet,
        policy: &LeakageUnitPolicy,
    ) -> Result<()> {
        admit_fold_set(fold_set, Some(self), &[policy])
    }

    /// The rows by name, for functions that look up many of them.
    pub fn index(&self) -> RelationIndex<'_> {
        RelationIndex {
            records: &self.records,
            by_observation: OnceCell::new(),
            by_sample: OnceCell::new(),
        }
    }

    /// Samples excluded from training. Exclusion is sample-local: a sample is
    /// excluded if ANY of its relation rows carries `excluded == true`, so a
    /// multi-source / repetition sample can never train through a sibling
    /// non-excluded row. These samples are still validated and predicted.
    pub fn excluded_sample_ids(&self) -> BTreeSet<SampleId> {
        self.records
            .iter()
            .filter(|record| record.excluded)
            .map(|record| record.sample_id.clone())
            .collect()
    }

    pub fn sample_targets(&self) -> BTreeMap<SampleId, TargetId> {
        self.records
            .iter()
            .filter_map(|record| {
                record
                    .target_id
                    .as_ref()
                    .map(|target_id| (record.sample_id.clone(), target_id.clone()))
            })
            .collect()
    }

    pub fn sample_groups(&self) -> BTreeMap<SampleId, GroupId> {
        self.records
            .iter()
            .filter_map(|record| {
                record
                    .group_id
                    .as_ref()
                    .map(|group_id| (record.sample_id.clone(), group_id.clone()))
            })
            .collect()
    }

    /// A unit or origin present in both sets, if any. Groups are left out: they
    /// constrain folds, and the owner of a declared test set decides about them.
    pub(crate) fn shared_specimen<'a>(
        &'a self,
        other: &'a Self,
    ) -> Option<(&'static str, &'a str)> {
        let labels = self
            .records
            .iter()
            .flat_map(hard_relations)
            .collect::<BTreeSet<_>>();
        other
            .records
            .iter()
            .flat_map(hard_relations)
            .find(|label| labels.contains(label))
    }

    /// Block of every sample that no fold may separate: samples joined by a
    /// group, an independent unit or an origin, transitively. Declared groups
    /// keep their own labels in `group_id`; a block that joins several groups
    /// takes the smallest of them. Empty when there are no groups and every
    /// sample stands alone.
    pub fn split_blocks(&self) -> Result<BTreeMap<SampleId, GroupId>> {
        let samples = self
            .records
            .iter()
            .map(|record| &record.sample_id)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let positions = samples.iter().copied().zip(0..).collect::<BTreeMap<_, _>>();
        let mut labels = vec![Vec::new(); samples.len()];
        for record in &self.records {
            labels[positions[&record.sample_id]].extend(block_relations(record));
        }
        let blocks = joined_blocks(labels.into_iter());
        let groups = self.sample_groups();
        if groups.is_empty()
            && blocks
                .iter()
                .enumerate()
                .all(|(index, block)| index == *block)
        {
            return Ok(BTreeMap::new());
        }
        // One kind of label throughout: groups when every sample has one.
        let grouped = groups.len() == samples.len();
        let mut labels = BTreeMap::<usize, &str>::new();
        for (sample, block) in samples.iter().zip(&blocks) {
            let label = if grouped {
                groups[*sample].as_str()
            } else {
                sample.as_str()
            };
            labels
                .entry(*block)
                .and_modify(|current| *current = label.min(current))
                .or_insert(label);
        }
        samples
            .iter()
            .zip(&blocks)
            .map(|(sample, block)| Ok(((*sample).clone(), GroupId::new(labels[block])?)))
            .collect()
    }
}

/// The block of each item: the first of the items that share a label with it, directly or
/// through others.
pub(crate) fn joined_blocks<'a>(
    items: impl ExactSizeIterator<Item = impl IntoIterator<Item = (&'a str, &'a str)>>,
) -> Vec<usize> {
    fn root(parents: &mut [usize], mut index: usize) -> usize {
        while parents[index] != index {
            parents[index] = parents[parents[index]];
            index = parents[index];
        }
        index
    }
    let mut parents = (0..items.len()).collect::<Vec<usize>>();
    let mut first = BTreeMap::<(&str, &str), usize>::new();
    for (item, labels) in items.enumerate() {
        for label in labels {
            let previous = *first.entry(label).or_insert(item);
            let (previous, own) = (root(&mut parents, previous), root(&mut parents, item));
            parents[own.max(previous)] = own.min(previous);
        }
    }
    (0..parents.len())
        .map(|index| root(&mut parents, index))
        .collect()
}

/// The number of independent samples among rows. `labels` holds, for each row, its sample, its
/// origin, its group and its unit: rows that share one, directly or through others, count once.
pub fn independent_samples(labels: &[Vec<(&str, &str)>]) -> usize {
    let blocks = joined_blocks(labels.iter().map(|row| row.iter().copied()));
    blocks.into_iter().collect::<BTreeSet<_>>().len()
}

/// Relation metadata naming the experimental unit a sample was measured on.
pub const INDEPENDENT_UNIT_KEY: &str = "independent_unit_id";
/// Relation metadata naming a declared origin that `group_id` does not carry.
/// Unlike `origin_sample_id`, the origin need not be a sample of the cohort.
pub const DECLARED_ORIGIN_KEY: &str = "io.origin_id";

/// The strictest combination of the declared leakage policies. Target and
/// group units are not nested, so each declared unit is enforced.
struct MergedLeakagePolicy {
    target_unit: bool,
    group_unit: bool,
    forbid_origin_cross_fold: bool,
    require_group_ids: bool,
    allow_augmentation_without_origin: bool,
}

impl MergedLeakagePolicy {
    fn merge(policies: &[&LeakageUnitPolicy]) -> Result<Self> {
        let default = LeakageUnitPolicy::default();
        let policies = if policies.is_empty() {
            &[&default][..]
        } else {
            policies
        };
        for policy in policies {
            policy.validate()?;
        }
        Ok(Self {
            target_unit: policies.iter().any(|p| p.split_unit == SplitUnit::Target),
            group_unit: policies.iter().any(|p| p.split_unit == SplitUnit::Group),
            forbid_origin_cross_fold: policies.iter().any(|p| p.forbid_origin_cross_fold),
            require_group_ids: policies.iter().any(|p| p.require_group_ids),
            allow_augmentation_without_origin: policies.iter().all(|p| {
                p.unsafe_flags.contains(
                    crate::policy::AugmentationPolicy::ALLOW_SAMPLE_AUGMENTATION_WITHOUT_ORIGIN,
                )
            }),
        })
    }
}

/// Admit one materialized, supplied or derived FoldSet before any fit.
///
/// `policies` are the campaign policy and, when present, the split policy;
/// their strictest combination applies. With relations, every fold sample
/// needs a relation record, relation groups are the authority for the
/// FoldSet groups, target/group units may not cross train and validation,
/// and every origin stays in one partition of each fold: its descendants
/// and the origin itself, whether or not the origin is a member of the fold.
pub fn admit_fold_set(
    fold_set: &FoldSet,
    relations: Option<&SampleRelationSet>,
    policies: &[&LeakageUnitPolicy],
) -> Result<()> {
    fold_set.validate()?;
    let policy = MergedLeakagePolicy::merge(policies)?;
    let Some(relations) = relations else {
        return Ok(());
    };
    relations.validate()?;

    let universe = fold_set.sample_ids.iter().collect::<BTreeSet<_>>();
    // Declared target-missing samples sit outside the CV universe by construction.
    let target_missing = fold_set
        .target_missing_sample_ids
        .iter()
        .collect::<BTreeSet<_>>();
    let mut covered = BTreeSet::new();
    for record in &relations.records {
        covered.insert(&record.sample_id);
        if !universe.contains(&record.sample_id) && !target_missing.contains(&record.sample_id) {
            return Err(DagMlError::CampaignValidation(format!(
                "relation `{}` references sample `{}` outside fold set",
                record.observation_id, record.sample_id
            )));
        }
        if let Some(origin_sample_id) = &record.origin_sample_id {
            if !universe.contains(origin_sample_id) && !target_missing.contains(origin_sample_id) {
                return Err(DagMlError::CampaignValidation(format!(
                    "relation `{}` references origin sample `{}` outside fold set",
                    record.observation_id, origin_sample_id
                )));
            }
        }
        if policy.forbid_origin_cross_fold
            && record.is_augmented
            && record.origin_sample_id.is_none()
            && !policy.allow_augmentation_without_origin
        {
            return Err(DagMlError::CampaignValidation(format!(
                "augmented relation `{}` requires origin_sample_id",
                record.observation_id
            )));
        }
        if policy.require_group_ids && record.group_id.is_none() {
            return Err(DagMlError::CampaignValidation(format!(
                "relation `{}` is missing required group id",
                record.observation_id
            )));
        }
    }

    let sample_to_target = relations.sample_targets();
    let sample_to_group = relations.sample_groups();
    let blocks = relations.split_blocks()?;
    validate_fold_set_groups(fold_set, relations, &sample_to_group, &blocks)?;

    for fold in &fold_set.folds {
        let partitions = fold
            .train_sample_ids
            .iter()
            .map(|sample_id| (sample_id, FoldPartition::Train))
            .chain(
                fold.validation_sample_ids
                    .iter()
                    .map(|sample_id| (sample_id, FoldPartition::Validation)),
            )
            .collect::<BTreeMap<_, _>>();
        if let Some(sample_id) = partitions.keys().find(|id| !covered.contains(*id)) {
            return Err(DagMlError::CampaignValidation(format!(
                "fold `{}` sample `{sample_id}` has no relation record",
                fold.fold_id
            )));
        }

        if policy.forbid_origin_cross_fold {
            let mut seen = BTreeMap::<(&str, &str), (&SampleId, FoldPartition)>::new();
            for record in &relations.records {
                let Some(partition) = partitions.get(&record.sample_id) else {
                    continue;
                };
                for (kind, label) in hard_relations(record) {
                    let (other, previous) = *seen
                        .entry((kind, label))
                        .or_insert((&record.sample_id, *partition));
                    if previous != *partition {
                        return Err(DagMlError::CampaignValidation(format!(
                            "fold `{}` leaks {kind} `{label}` across train/validation: it joins samples `{other}` and `{}`",
                            fold.fold_id, record.sample_id
                        )));
                    }
                }
            }
        }

        if policy.target_unit {
            validate_unit_partitions(
                &fold.fold_id.to_string(),
                "target",
                &partitions,
                &sample_to_target,
            )?;
        }
        if policy.group_unit {
            let fold_id = fold.fold_id.to_string();
            // A sample without a group is separated by its block alone.
            let grouped = partitions
                .iter()
                .filter(|(id, _)| blocks.is_empty() || sample_to_group.contains_key(**id))
                .map(|(id, partition)| (*id, *partition))
                .collect();
            validate_unit_partitions(&fold_id, "group", &grouped, &sample_to_group)?;
            // Two samples may be related only through one this fold leaves out.
            validate_unit_partitions(&fold_id, "block of related samples", &partitions, &blocks)?;
        }
    }
    Ok(())
}

/// Every label that puts two samples in the same block.
fn block_relations(record: &SampleRelation) -> impl Iterator<Item = (&'static str, &str)> {
    let group = record.group_id.as_ref().map(|id| ("group", id.as_str()));
    group.into_iter().chain(hard_relations(record))
}

/// The labels a sample shares with the samples it may not be separated from,
/// besides its group. Every sample carries its own identity as an origin.
fn hard_relations(record: &SampleRelation) -> impl Iterator<Item = (&'static str, &str)> {
    let metadata = |key| record.metadata.get(key).and_then(serde_json::Value::as_str);
    [
        ("origin sample", Some(record.sample_id.as_str())),
        (
            "origin sample",
            record.origin_sample_id.as_ref().map(|id| id.as_str()),
        ),
        ("origin sample", metadata(DECLARED_ORIGIN_KEY)),
        ("independent unit", metadata(INDEPENDENT_UNIT_KEY)),
    ]
    .into_iter()
    .filter_map(|(kind, label)| Some((kind, label.filter(|label| !label.trim().is_empty())?)))
}

fn non_empty_optional<'a>(
    field: &str,
    observation_id: &ObservationId,
    value: &'a Option<String>,
) -> Result<Option<&'a str>> {
    if let Some(value) = value.as_deref() {
        if value.trim().is_empty() {
            return Err(DagMlError::CampaignValidation(format!(
                "relation `{observation_id}` has empty {field}"
            )));
        }
        Ok(Some(value))
    } else {
        Ok(None)
    }
}

fn validate_combo_record(
    record: &SampleRelation,
    observation_samples: &BTreeMap<ObservationId, SampleId>,
) -> Result<()> {
    if record.unit_level != EntityUnitLevel::Combo {
        return Ok(());
    }
    if record.component_observation_ids.is_empty() {
        return Err(DagMlError::CampaignValidation(format!(
            "combo relation `{}` has no component observations",
            record.observation_id
        )));
    }
    if record.derived_unit_id.is_none() {
        return Err(DagMlError::CampaignValidation(format!(
            "combo relation `{}` requires derived_unit_id",
            record.observation_id
        )));
    }
    if let Some(origin_sample_id) = &record.origin_sample_id {
        if origin_sample_id != &record.sample_id {
            return Err(DagMlError::CampaignValidation(format!(
                "combo relation `{}` origin sample `{}` differs from sample `{}`",
                record.observation_id, origin_sample_id, record.sample_id
            )));
        }
    }

    let mut components = BTreeSet::new();
    for component_observation_id in &record.component_observation_ids {
        if component_observation_id == &record.observation_id {
            return Err(DagMlError::CampaignValidation(format!(
                "combo relation `{}` cannot list itself as a component",
                record.observation_id
            )));
        }
        if !components.insert(component_observation_id) {
            return Err(DagMlError::CampaignValidation(format!(
                "combo relation `{}` repeats component observation `{}`",
                record.observation_id, component_observation_id
            )));
        }
        let component_sample = observation_samples
            .get(component_observation_id)
            .ok_or_else(|| {
                DagMlError::CampaignValidation(format!(
                    "combo relation `{}` references missing component observation `{}`",
                    record.observation_id, component_observation_id
                ))
            })?;
        if component_sample != &record.sample_id {
            return Err(DagMlError::CampaignValidation(format!(
                "combo relation `{}` component observation `{}` belongs to sample `{}` not `{}`",
                record.observation_id, component_observation_id, component_sample, record.sample_id
            )));
        }
    }
    Ok(())
}

/// `sample_groups` holds declared groups or the blocks they belong to. A label
/// that is not the declared group must be shared by the whole block, and be the
/// label of that block or belong to a block joined by a unit or an origin.
fn validate_fold_set_groups(
    fold_set: &FoldSet,
    relations: &SampleRelationSet,
    sample_to_group: &BTreeMap<SampleId, GroupId>,
    blocks: &BTreeMap<SampleId, GroupId>,
) -> Result<()> {
    let contradicts = |(sample_id, fold_group): &(&SampleId, &GroupId)| {
        sample_to_group
            .get(*sample_id)
            .is_some_and(|group| group != *fold_group)
    };
    if !fold_set
        .sample_groups
        .iter()
        .any(|entry| contradicts(&entry))
    {
        return Ok(());
    }
    let related = relations
        .records
        .iter()
        .filter(|record| {
            hard_relations(record).any(|(_, label)| label != record.sample_id.as_str())
        })
        .map(|record| &blocks[&record.sample_id])
        .collect::<BTreeSet<_>>();
    let mut block_labels = BTreeMap::<&GroupId, BTreeSet<&GroupId>>::new();
    for (sample_id, fold_group) in &fold_set.sample_groups {
        if let Some(block) = blocks.get(sample_id) {
            block_labels.entry(block).or_default().insert(fold_group);
        }
    }
    for (sample_id, fold_group) in fold_set.sample_groups.iter().filter(contradicts) {
        let block = &blocks[sample_id];
        if block_labels[block].len() != 1 || !(block == fold_group || related.contains(block)) {
            return Err(DagMlError::CampaignValidation(format!(
                "sample `{sample_id}` has group `{}` in relations but `{fold_group}` in fold set",
                sample_to_group[sample_id]
            )));
        }
    }
    Ok(())
}

fn validate_unit_partitions<Unit: Ord + std::fmt::Display>(
    fold_id: &str,
    label: &str,
    partitions: &BTreeMap<&SampleId, FoldPartition>,
    sample_units: &BTreeMap<SampleId, Unit>,
) -> Result<()> {
    let mut unit_partitions = BTreeMap::<&Unit, FoldPartition>::new();
    for (sample_id, partition) in partitions {
        let Some(unit) = sample_units.get(*sample_id) else {
            return Err(DagMlError::CampaignValidation(format!(
                "fold `{fold_id}` sample `{sample_id}` is missing {label} id"
            )));
        };
        if let Some(previous) = unit_partitions.insert(unit, *partition) {
            if previous != *partition {
                return Err(DagMlError::CampaignValidation(format!(
                    "fold `{fold_id}` leaks {label} `{unit}` across train/validation"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ExternalDataPlanEnvelope;
    use crate::fold::{FoldAssignment, FoldPartitionMode, FoldTrainExclusion};

    fn sid(value: &str) -> SampleId {
        SampleId::new(value).unwrap()
    }

    fn oid(value: &str) -> ObservationId {
        ObservationId::new(value).unwrap()
    }

    fn tid(value: &str) -> TargetId {
        TargetId::new(value).unwrap()
    }

    fn gid(value: &str) -> GroupId {
        GroupId::new(value).unwrap()
    }

    fn fold_set() -> FoldSet {
        FoldSet {
            id: "outer".to_string(),
            sample_ids: vec![sid("s1"), sid("s2"), sid("s3"), sid("s4")],
            folds: vec![
                FoldAssignment {
                    fold_id: crate::ids::FoldId::new("fold:0").unwrap(),
                    train_sample_ids: vec![sid("s3"), sid("s4")],
                    validation_sample_ids: vec![sid("s1"), sid("s2")],
                    metadata: BTreeMap::new(),
                },
                FoldAssignment {
                    fold_id: crate::ids::FoldId::new("fold:1").unwrap(),
                    train_sample_ids: vec![sid("s1"), sid("s2")],
                    validation_sample_ids: vec![sid("s3"), sid("s4")],
                    metadata: BTreeMap::new(),
                },
            ],
            sample_groups: BTreeMap::new(),
            partition_mode: FoldPartitionMode::Partition,
            train_exclusion: FoldTrainExclusion::Relations,
            target_missing_sample_ids: Vec::new(),
        }
    }

    fn relation(observation: &str, sample: &str, target: &str, group: &str) -> SampleRelation {
        let mut relation = SampleRelation::new(oid(observation), sid(sample));
        relation.target_id = Some(tid(target));
        relation.group_id = Some(gid(group));
        relation
    }

    fn source_relation(observation: &str, sample: &str, source: &str, rep: &str) -> SampleRelation {
        let mut relation = relation(observation, sample, "target:sample", "group:sample");
        relation.source_id = Some(source.to_string());
        relation.rep_id = Some(rep.to_string());
        relation
    }

    /// s1..s4 with their own groups; each entry adds a unit or a declared origin.
    fn joined(relations: &[(usize, &str, &str)]) -> SampleRelationSet {
        let mut records = (1..=4)
            .map(|i| {
                relation(
                    &format!("obs:{i}"),
                    &format!("s{i}"),
                    &format!("t{i}"),
                    &format!("g{i}"),
                )
            })
            .collect::<Vec<_>>();
        for (sample, key, label) in relations {
            records[sample - 1]
                .metadata
                .insert((*key).to_string(), serde_json::json!(label));
        }
        SampleRelationSet { records }
    }

    #[test]
    fn blocks_join_groups_units_and_origins_transitively() {
        let labels = |set: &SampleRelationSet| {
            set.split_blocks()
                .unwrap()
                .values()
                .map(|label| label.to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(labels(&joined(&[])), ["g1", "g2", "g3", "g4"]);
        let mut set = joined(&[
            (2, INDEPENDENT_UNIT_KEY, "leaf"),
            (3, INDEPENDENT_UNIT_KEY, "leaf"),
            (3, DECLARED_ORIGIN_KEY, "tube"),
            (4, DECLARED_ORIGIN_KEY, "tube"),
        ]);
        // s2-s3 share a unit and s3-s4 an origin. Declared groups are untouched.
        assert_eq!(labels(&set), ["g1", "g2", "g2", "g2"]);
        assert_eq!(set.sample_groups()[&sid("s4")], gid("g4"));
        // Equal labels of different kinds do not join samples.
        assert_eq!(
            labels(&joined(&[
                (1, INDEPENDENT_UNIT_KEY, "x"),
                (2, DECLARED_ORIGIN_KEY, "x")
            ])),
            ["g1", "g2", "g3", "g4"]
        );
        for record in &mut set.records {
            record.group_id = None;
        }
        assert_eq!(labels(&set), ["s1", "s2", "s2", "s2"]);
        for record in &mut set.records {
            record.metadata.clear();
        }
        assert!(set.split_blocks().unwrap().is_empty());
        // A descendant belongs with its origin sample.
        set.records[2].origin_sample_id = Some(sid("s1"));
        assert_eq!(labels(&set), ["s1", "s2", "s1", "s4"]);
    }

    #[test]
    fn rows_that_share_a_label_are_one_independent_sample() {
        let row = |group, sample| vec![("group", group), ("sample", sample)];
        assert_eq!(independent_samples(&[]), 0);
        assert_eq!(independent_samples(&[row("a", "1"), row("b", "2")]), 2);
        assert_eq!(independent_samples(&[row("a", "1"), row("a", "2")]), 1);
        // The third row joins the first two, and the group `1` is not the sample `1`.
        let linked = [row("a", "1"), row("b", "2"), row("a", "2"), row("1", "3")];
        assert_eq!(independent_samples(&linked), 2);
    }

    #[test]
    fn declared_groups_do_not_hide_units_or_origins_that_cross_a_fold() {
        for (key, kind) in [
            (INDEPENDENT_UNIT_KEY, "independent unit"),
            (DECLARED_ORIGIN_KEY, "origin sample"),
        ] {
            // fold_set() separates {s1, s2} from {s3, s4}.
            for split_unit in [SplitUnit::PhysicalSample, SplitUnit::Group] {
                let policy = LeakageUnitPolicy {
                    split_unit,
                    ..LeakageUnitPolicy::default()
                };
                joined(&[(1, key, "leaf"), (2, key, "leaf")])
                    .validate_against_fold_set(&fold_set(), &policy)
                    .unwrap();
                let error = joined(&[(2, key, "leaf"), (3, key, "leaf")])
                    .validate_against_fold_set(&fold_set(), &policy)
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains(&format!("leaks {kind} `leaf`"))
                        && error.contains("`s2`")
                        && error.contains("`s3`"),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn a_chain_through_a_sample_outside_the_fold_is_not_separated() {
        // s1-s2 share a unit and s2-s3 an origin; the fold leaves s2 out.
        let relations = joined(&[
            (1, INDEPENDENT_UNIT_KEY, "u"),
            (2, INDEPENDENT_UNIT_KEY, "u"),
            (2, DECLARED_ORIGIN_KEY, "o"),
            (3, DECLARED_ORIGIN_KEY, "o"),
        ]);
        let policy = LeakageUnitPolicy {
            split_unit: SplitUnit::Group,
            ..LeakageUnitPolicy::default()
        };
        let admit = |train: &[&str], validation: &[&str]| {
            let mut folds = fold_set();
            folds.partition_mode = crate::fold::FoldPartitionMode::Resampled;
            folds.folds.truncate(1);
            folds.folds[0].train_sample_ids = train.iter().map(|id| sid(id)).collect();
            folds.folds[0].validation_sample_ids = validation.iter().map(|id| sid(id)).collect();
            relations.validate_against_fold_set(&folds, &policy)
        };
        admit(&["s1", "s3"], &["s4"]).unwrap();
        let error = admit(&["s1", "s4"], &["s3"]).unwrap_err().to_string();
        assert!(error.contains("block of related samples `g1`"), "{error}");
    }

    #[test]
    fn fold_groups_are_declared_groups_or_whole_blocks() {
        let relations = joined(&[
            (1, INDEPENDENT_UNIT_KEY, "u"),
            (2, INDEPENDENT_UNIT_KEY, "u"),
        ]);
        let policy = LeakageUnitPolicy {
            split_unit: SplitUnit::Group,
            ..LeakageUnitPolicy::default()
        };
        let admit = |relations: &SampleRelationSet, labels: [&str; 4]| {
            let mut folds = fold_set();
            folds.sample_groups = (1..=4)
                .map(|i| sid(&format!("s{i}")))
                .zip(labels.map(gid))
                .collect();
            relations
                .validate_against_fold_set(&folds, &policy)
                .map_err(|error| error.to_string())
        };
        admit(&relations, ["g1", "g2", "g3", "g4"]).unwrap();
        admit(&relations, ["g1", "g1", "g3", "g4"]).unwrap();
        for labels in [["g1", "x", "g3", "g4"], ["g1", "g1", "x", "g4"]] {
            let error = admit(&relations, labels).unwrap_err();
            assert!(error.contains("in relations but"), "{error}");
        }
        // Without a unit, a label that contradicts the group is still refused.
        assert!(admit(&joined(&[]), ["g1", "g1", "g3", "g4"]).is_err());
    }

    #[test]
    fn a_fold_set_labelled_with_its_blocks_is_admitted_again() {
        let policy = LeakageUnitPolicy {
            split_unit: SplitUnit::Group,
            ..LeakageUnitPolicy::default()
        };
        // s1 and s2 share a unit; s3 joins them only through the group of s2.
        let mut through_group = joined(&[
            (1, INDEPENDENT_UNIT_KEY, "u"),
            (2, INDEPENDENT_UNIT_KEY, "u"),
        ]);
        through_group.records[2].group_id = Some(gid("g2"));
        // s1 is the origin of s2, which has the smaller group label.
        let mut origin = joined(&[]);
        origin.records[0].group_id = Some(gid("g9"));
        origin.records[1].origin_sample_id = Some(sid("s1"));
        // Only s1 and s2 have a group: blocks are labelled with sample ids.
        let mut partly_grouped = joined(&[]);
        partly_grouped.records[1].group_id = Some(gid("g1"));
        partly_grouped.records[2].group_id = None;
        partly_grouped.records[3].group_id = None;
        for (relations, labels) in [
            (through_group, ["g1", "g1", "g1", "g4"]),
            (origin, ["g2", "g2", "g3", "g4"]),
            (partly_grouped, ["s1", "s1", "s3", "s4"]),
        ] {
            let mut folds = fold_set();
            for (fold, moved) in folds.folds.iter_mut().zip([true, false]) {
                let (from, to) = if moved {
                    (&mut fold.train_sample_ids, &mut fold.validation_sample_ids)
                } else {
                    (&mut fold.validation_sample_ids, &mut fold.train_sample_ids)
                };
                from.retain(|id| *id != sid("s3"));
                to.push(sid("s3"));
            }
            relations
                .validate_against_fold_set(&folds, &policy)
                .unwrap();
            folds.sample_groups = relations.split_blocks().unwrap();
            assert_eq!(
                folds.sample_groups.values().cloned().collect::<Vec<_>>(),
                labels.map(gid)
            );
            folds.validate().unwrap();
            relations
                .validate_against_fold_set(&folds, &policy)
                .unwrap_or_else(|error| panic!("{labels:?}: {error}"));
            // One label for a part of the block is still refused.
            folds.sample_groups.insert(sid("s2"), gid("x"));
            assert!(relations
                .validate_against_fold_set(&folds, &policy)
                .is_err());
        }
    }

    #[test]
    fn a_specimen_is_shared_between_training_and_test_but_a_group_is_allowed() {
        let shared = |set: &SampleRelationSet| {
            let (train, test) = set.records.split_at(2);
            let part = |records: &[SampleRelation]| SampleRelationSet {
                records: records.to_vec(),
            };
            part(train)
                .shared_specimen(&part(test))
                .map(|(kind, label)| format!("{kind} {label}"))
        };
        let mut groups = joined(&[]);
        groups.records[3].group_id = Some(gid("g1"));
        assert_eq!(shared(&groups), None);
        for (key, expected) in [
            (INDEPENDENT_UNIT_KEY, "independent unit leaf"),
            (DECLARED_ORIGIN_KEY, "origin sample leaf"),
        ] {
            let set = joined(&[(1, key, "leaf"), (4, key, "leaf")]);
            assert_eq!(shared(&set).as_deref(), Some(expected));
        }
    }

    #[test]
    fn repeated_observations_validate_at_sample_split_unit() {
        let relations = SampleRelationSet {
            records: vec![
                relation("obs:1a", "s1", "t1", "g1"),
                relation("obs:1b", "s1", "t1", "g1"),
                relation("obs:2a", "s2", "t2", "g2"),
                relation("obs:3a", "s3", "t3", "g3"),
                relation("obs:4a", "s4", "t4", "g4"),
            ],
        };

        relations
            .validate_against_fold_set(&fold_set(), &LeakageUnitPolicy::default())
            .unwrap();
    }

    #[test]
    fn repeated_observations_validate_at_physical_sample_split_unit() {
        let relations = SampleRelationSet {
            records: vec![
                relation("obs:1a", "s1", "t1", "g1"),
                relation("obs:1b", "s1", "t1", "g1"),
                relation("obs:2a", "s2", "t2", "g2"),
                relation("obs:3a", "s3", "t3", "g3"),
                relation("obs:4a", "s4", "t4", "g4"),
            ],
        };
        let policy = LeakageUnitPolicy {
            split_unit: SplitUnit::PhysicalSample,
            ..LeakageUnitPolicy::default()
        };

        relations
            .validate_against_fold_set(&fold_set(), &policy)
            .unwrap();
    }

    #[test]
    fn asymmetric_multisource_repetitions_and_combo_validate_as_relations() {
        let mut combo = relation(
            "obs:s1.combo.a0.b0.c0",
            "s1",
            "target:sample",
            "group:sample",
        );
        combo.unit_level = EntityUnitLevel::Combo;
        combo.source_id = Some("combo".to_string());
        combo.derived_unit_id = Some("combo:s1:a0:b0:c0".to_string());
        combo.origin_sample_id = Some(sid("s1"));
        combo.component_observation_ids =
            vec![oid("obs:s1.A.0"), oid("obs:s1.B.0"), oid("obs:s1.C.0")];
        combo.sample_influence_weight = Some(1.0);
        combo.quality_flag = Some("ok".to_string());

        let relations = SampleRelationSet {
            records: vec![
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
                source_relation("obs:s1.A.1", "s1", "A", "rep:1"),
                source_relation("obs:s1.B.0", "s1", "B", "rep:0"),
                source_relation("obs:s1.B.1", "s1", "B", "rep:1"),
                source_relation("obs:s1.B.2", "s1", "B", "rep:2"),
                source_relation("obs:s1.C.0", "s1", "C", "rep:0"),
                source_relation("obs:s1.C.1", "s1", "C", "rep:1"),
                combo,
            ],
        };

        relations.validate().unwrap();
        assert_eq!(
            relations
                .index()
                .sample_for_observation(&oid("obs:s1.combo.a0.b0.c0")),
            Some(&sid("s1"))
        );
    }

    #[test]
    fn combo_components_cannot_cross_sample_boundary() {
        let mut combo = relation("obs:s1.combo", "s1", "target:sample", "group:sample");
        combo.unit_level = EntityUnitLevel::Combo;
        combo.derived_unit_id = Some("combo:s1".to_string());
        combo.component_observation_ids = vec![oid("obs:s1.A.0"), oid("obs:s2.B.0")];

        let relations = SampleRelationSet {
            records: vec![
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
                source_relation("obs:s2.B.0", "s2", "B", "rep:0"),
                combo,
            ],
        };

        assert!(relations.validate().is_err());
    }

    #[test]
    fn relation_fingerprint_is_order_stable_and_provenance_sensitive() {
        let left = SampleRelationSet {
            records: vec![
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
                source_relation("obs:s1.B.0", "s1", "B", "rep:0"),
            ],
        };
        let right = SampleRelationSet {
            records: vec![
                source_relation("obs:s1.B.0", "s1", "B", "rep:0"),
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
            ],
        };
        assert_eq!(left.fingerprint().unwrap(), right.fingerprint().unwrap());

        let mut changed = left.clone();
        changed.records[0].rep_id = Some("rep:1".to_string());
        assert_ne!(left.fingerprint().unwrap(), changed.fingerprint().unwrap());
    }

    #[test]
    fn excluded_bit_changes_fingerprint_but_only_when_true() {
        let base = SampleRelationSet {
            records: vec![
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
                source_relation("obs:s2.A.0", "s2", "A", "rep:0"),
            ],
        };

        // excluded=false is byte-identical to the default (skip_serializing_if):
        // existing fixtures and contracts stay unaffected.
        let mut explicit_false = base.clone();
        explicit_false.records[0].excluded = false;
        assert_eq!(
            base.fingerprint().unwrap(),
            explicit_false.fingerprint().unwrap()
        );

        // excluded=true changes the training set, so it MUST change the
        // replay fingerprint (else a different exclusion mask could false-hit a
        // cached bundle).
        let mut excluded = base.clone();
        excluded.records[0].excluded = true;
        assert_ne!(base.fingerprint().unwrap(), excluded.fingerprint().unwrap());
    }

    #[test]
    fn metadata_and_tags_change_fingerprint_but_only_when_non_empty() {
        let base = SampleRelationSet {
            records: vec![
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
                source_relation("obs:s2.A.0", "s2", "A", "rep:0"),
            ],
        };

        // Empty metadata/tags are skip-serialized, so an explicit empty value is
        // byte-identical to the default: existing fixtures/contracts unaffected.
        let mut explicit_empty = base.clone();
        explicit_empty.records[0].metadata = BTreeMap::new();
        explicit_empty.records[0].tags = Vec::new();
        assert_eq!(
            base.fingerprint().unwrap(),
            explicit_empty.fingerprint().unwrap()
        );

        // Metadata changes which samples a `by_metadata` view selects, so it
        // MUST change the replay fingerprint.
        let mut with_metadata = base.clone();
        with_metadata.records[0]
            .metadata
            .insert("group".to_string(), serde_json::json!("A"));
        assert_ne!(
            base.fingerprint().unwrap(),
            with_metadata.fingerprint().unwrap()
        );

        // Same for tags (used by `by_tag` views).
        let mut with_tags = base.clone();
        with_tags.records[0].tags = vec!["clean".to_string()];
        assert_ne!(
            base.fingerprint().unwrap(),
            with_tags.fingerprint().unwrap()
        );
    }

    #[test]
    fn old_relation_json_defaults_to_observation_unit() {
        let relation: SampleRelation = serde_json::from_value(serde_json::json!({
            "observation_id": "obs:legacy",
            "sample_id": "s1",
            "target_id": "t1",
            "group_id": "g1",
            "source_id": "legacy",
            "is_augmented": false
        }))
        .unwrap();

        assert_eq!(relation.unit_level, EntityUnitLevel::Observation);
        assert!(relation.rep_id.is_none());
        assert!(relation.component_observation_ids.is_empty());
        SampleRelationSet {
            records: vec![relation],
        }
        .validate()
        .unwrap();
    }

    #[test]
    fn relation_contracts_reject_unknown_fields_at_every_nesting_level() {
        let relation = serde_json::json!({
            "observation_id": "obs:strict",
            "sample_id": "sample:strict"
        });

        let mut unknown_set_field = serde_json::json!({"records": [relation.clone()]});
        unknown_set_field.as_object_mut().unwrap().insert(
            "unexpected_contract_field".to_string(),
            serde_json::json!(true),
        );
        assert!(serde_json::from_value::<SampleRelationSet>(unknown_set_field).is_err());

        let mut unknown_record_field = relation.clone();
        unknown_record_field.as_object_mut().unwrap().insert(
            "unexpected_contract_field".to_string(),
            serde_json::json!(true),
        );
        assert!(serde_json::from_value::<SampleRelation>(unknown_record_field.clone()).is_err());

        let envelope = serde_json::json!({
            "schema_version": 1,
            "schema_fingerprint": "0".repeat(64),
            "plan_fingerprint": "1".repeat(64),
            "coordinator_relations": {"records": [unknown_record_field]}
        });
        assert!(serde_json::from_value::<ExternalDataPlanEnvelope>(envelope).is_err());

        let envelope = serde_json::json!({
            "schema_version": 1,
            "schema_fingerprint": "0".repeat(64),
            "plan_fingerprint": "1".repeat(64),
            "coordinator_relations": {
                "records": [relation.clone()],
                "unexpected_contract_field": true
            }
        });
        assert!(serde_json::from_value::<ExternalDataPlanEnvelope>(envelope).is_err());

        let accepted: SampleRelationSet = serde_json::from_value(serde_json::json!({
            "records": [{
                "observation_id": "obs:strict",
                "sample_id": "sample:strict",
                "metadata": {"unexpected_contract_field": "opaque metadata remains open"},
                "tags": ["strict"]
            }]
        }))
        .unwrap();
        assert_eq!(
            accepted.records[0].metadata["unexpected_contract_field"],
            "opaque metadata remains open"
        );
    }

    #[test]
    fn relation_validation_rejects_invalid_new_fields() {
        let mut invalid_rep = source_relation("obs:s1.A.0", "s1", "A", "rep\n0");
        assert!(invalid_rep.validate().is_err());

        invalid_rep.rep_id = Some("rep:0".to_string());
        invalid_rep.sample_influence_weight = Some(0.0);
        assert!(invalid_rep.validate().is_err());

        invalid_rep.sample_influence_weight = Some(1.0);
        invalid_rep.quality_flag = Some(" ".to_string());
        assert!(invalid_rep.validate().is_err());
    }

    #[test]
    fn target_split_refuses_shared_target_across_fold_boundary() {
        let relations = SampleRelationSet {
            records: vec![
                relation("obs:1", "s1", "same_target", "g1"),
                relation("obs:2", "s2", "t2", "g2"),
                relation("obs:3", "s3", "same_target", "g3"),
                relation("obs:4", "s4", "t4", "g4"),
            ],
        };
        let policy = LeakageUnitPolicy {
            split_unit: SplitUnit::Target,
            ..LeakageUnitPolicy::default()
        };

        assert!(relations
            .validate_against_fold_set(&fold_set(), &policy)
            .is_err());
    }

    #[test]
    fn augmentation_origin_cannot_cross_train_validation_boundary() {
        let mut generated = relation("obs:aug", "s3", "t3", "g3");
        generated.origin_sample_id = Some(sid("s1"));
        generated.is_augmented = true;
        let relations = SampleRelationSet {
            records: vec![
                relation("obs:1", "s1", "t1", "g1"),
                relation("obs:2", "s2", "t2", "g2"),
                generated,
                relation("obs:4", "s4", "t4", "g4"),
            ],
        };

        assert!(relations
            .validate_against_fold_set(&fold_set(), &LeakageUnitPolicy::default())
            .is_err());
    }

    #[test]
    fn every_fold_sample_requires_a_relation_record() {
        let relations = SampleRelationSet {
            records: vec![
                relation("obs:1", "s1", "t1", "g1"),
                relation("obs:2", "s2", "t2", "g2"),
                relation("obs:3", "s3", "t3", "g3"),
            ],
        };
        let error = relations
            .validate_against_fold_set(&fold_set(), &LeakageUnitPolicy::default())
            .unwrap_err();
        assert!(
            error.to_string().contains("`s4` has no relation record"),
            "{error}"
        );
    }

    #[test]
    fn descendants_of_an_origin_absent_from_the_fold_stay_on_one_side() {
        let mut folds = fold_set();
        folds.sample_ids.push(sid("s5"));
        folds.folds.truncate(1);
        folds.partition_mode = FoldPartitionMode::Resampled;
        let child = |observation: &str, sample: &str| {
            let mut record = relation(observation, sample, sample, sample);
            record.origin_sample_id = Some(sid("s5"));
            record.is_augmented = true;
            record
        };
        let relations = SampleRelationSet {
            records: vec![
                child("obs:1", "s1"),
                relation("obs:2", "s2", "t2", "g2"),
                child("obs:3", "s3"),
                relation("obs:4", "s4", "t4", "g4"),
                relation("obs:5", "s5", "t5", "g5"),
            ],
        };
        let error = relations
            .validate_against_fold_set(&folds, &LeakageUnitPolicy::default())
            .unwrap_err();
        assert!(
            error.to_string().contains("leaks origin sample `s5`"),
            "{error}"
        );
    }

    #[test]
    fn admission_applies_the_strictest_of_all_declared_policies() {
        let relations = SampleRelationSet {
            records: vec![
                relation("obs:1", "s1", "same_target", "g1"),
                relation("obs:2", "s2", "t2", "g2"),
                relation("obs:3", "s3", "same_target", "g3"),
                relation("obs:4", "s4", "t4", "g4"),
            ],
        };
        let lenient = LeakageUnitPolicy::default();
        let target = LeakageUnitPolicy {
            split_unit: SplitUnit::Target,
            ..LeakageUnitPolicy::default()
        };
        admit_fold_set(&fold_set(), Some(&relations), &[&lenient, &lenient]).unwrap();
        for policies in [[&lenient, &target], [&target, &lenient]] {
            let error = admit_fold_set(&fold_set(), Some(&relations), &policies).unwrap_err();
            assert!(error.to_string().contains("leaks target"), "{error}");
        }
        // An unsafe allowance holds only when every policy grants it.
        let mut generated = relation("obs:aug", "s1", "t1", "g1");
        generated.is_augmented = true;
        let augmented = SampleRelationSet {
            records: vec![
                generated,
                relation("obs:2", "s2", "t2", "g2"),
                relation("obs:3", "s3", "t3", "g3"),
                relation("obs:4", "s4", "t4", "g4"),
            ],
        };
        let mut unsafe_policy = LeakageUnitPolicy::default();
        unsafe_policy.unsafe_flags.insert(
            crate::policy::AugmentationPolicy::ALLOW_SAMPLE_AUGMENTATION_WITHOUT_ORIGIN.to_string(),
        );
        admit_fold_set(&fold_set(), Some(&augmented), &[&unsafe_policy]).unwrap();
        assert!(
            admit_fold_set(&fold_set(), Some(&augmented), &[&unsafe_policy, &lenient]).is_err()
        );
    }
}
