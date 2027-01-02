use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Mutex, PoisonError};

use dag_ml_data_core::{NameCells, NameFlags, Named};
use serde::{Deserialize, Serialize};

use crate::error::{DagMlError, Result};
use crate::fold::FoldSet;
use crate::ids::{GroupId, SampleId};
use crate::policy::{LeakageUnitPolicy, SplitUnit};

pub(crate) use dag_ml_data_core::joined_blocks;
pub use dag_ml_data_core::{
    independent_samples, CoordinatorEntityUnitLevel as EntityUnitLevel,
    CoordinatorRelation as SampleRelation, CoordinatorRelationSet as SampleRelationSet,
    RelationIndex, Shared, DECLARED_ORIGIN_KEY, INDEPENDENT_UNIT_KEY,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FoldPartition {
    Train,
    Validation,
}

/// The rows that the steps of a run share: checked once and signed once.
pub type Relations = Shared<SampleRelationSet>;

/// The identity of the rows of `relations`, whatever their order.
pub fn relation_set_fingerprint(relations: &Relations) -> Result<String> {
    Ok(relations.fingerprint()?)
}

/// The strictest combination of the declared leakage policies. Target and
/// group units are not nested, so each declared unit is enforced.
#[derive(Clone, Copy, Eq, PartialEq)]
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

/// The rows and the policies that admitted a fold set.
type Admitted = Mutex<Vec<(Option<Relations>, MergedLeakagePolicy)>>;

/// As [`admit_fold_set`], once for these rows and these policies.
pub fn admit_folds(
    fold_set: &Shared<FoldSet>,
    relations: Option<&Relations>,
    policies: &[&LeakageUnitPolicy],
) -> Result<()> {
    let policy = MergedLeakagePolicy::merge(policies)?;
    let admitted = fold_set.derived(|_| Ok::<_, DagMlError>(Admitted::default()))?;
    let known = |(rows, own): &(Option<Relations>, MergedLeakagePolicy)| {
        let same = match (rows, relations) {
            (Some(rows), Some(relations)) => rows.same(relations),
            (None, None) => true,
            _ => false,
        };
        same && *own == policy
    };
    let lock = || admitted.lock().unwrap_or_else(PoisonError::into_inner);
    if lock().iter().any(known) {
        return Ok(());
    }
    fold_set.validate()?;
    admit(fold_set, relations, policy)?;
    lock().push((relations.cloned(), policy));
    Ok(())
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
    relations: Option<&Relations>,
    policies: &[&LeakageUnitPolicy],
) -> Result<()> {
    fold_set.validate()?;
    admit(fold_set, relations, MergedLeakagePolicy::merge(policies)?)
}

fn admit(
    fold_set: &FoldSet,
    relations: Option<&Relations>,
    policy: MergedLeakagePolicy,
) -> Result<()> {
    let Some(relations) = relations else {
        return Ok(());
    };
    relations.validate()?;

    let universe = fold_set.sample_ids.iter().collect::<NameFlags<_>>();
    // Declared target-missing samples sit outside the CV universe by construction.
    let target_missing = fold_set
        .target_missing_sample_ids
        .iter()
        .collect::<NameFlags<_>>();
    let mut covered = NameFlags::default();
    for record in &relations.records {
        covered.insert(&record.sample_id, ());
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

    let sample_to_group = relations.sample_groups();
    let blocks = relations.blocks()?;
    validate_fold_set_groups(fold_set, relations, &sample_to_group, &blocks)?;
    let related = match policy.forbid_origin_cross_fold {
        true => related_rows(relations),
        false => Vec::new(),
    };
    let sample_to_target = match policy.target_unit {
        true => relations.sample_targets(),
        false => BTreeMap::new(),
    };
    let targets = sample_to_target.iter().collect::<NameCells<_, _>>();
    let (groups, blocks) = match policy.group_unit {
        true => (sample_to_group.iter().collect(), blocks.iter().collect()),
        false => <(NameCells<_, _>, NameCells<_, _>)>::default(),
    };

    for fold in &fold_set.folds {
        let learned = fold.train_sample_ids.iter();
        let learned = learned.map(|sample_id| (sample_id, FoldPartition::Train));
        let held = fold.validation_sample_ids.iter();
        let held = held.map(|sample_id| (sample_id, FoldPartition::Validation));
        let rows = || learned.clone().chain(held.clone());
        let bare = rows().filter(|(sample_id, _)| !covered.contains(sample_id));
        if let Some((sample_id, _)) = bare.min() {
            return Err(DagMlError::CampaignValidation(format!(
                "fold `{}` sample `{sample_id}` has no relation record",
                fold.fold_id
            )));
        }

        if !related.is_empty() {
            let partitions = rows().collect::<NameCells<_, _>>();
            let mut seen = HashMap::<(&str, &str), (&SampleId, FoldPartition)>::new();
            for record in &related {
                let Some(partition) = partitions.get(&record.sample_id) else {
                    continue;
                };
                for (kind, label) in record.hard_relations() {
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

        let fold_id = fold.fold_id.as_str();
        if policy.target_unit {
            validate_unit_partitions(fold_id, "target", rows(), &targets)?;
        }
        if policy.group_unit {
            // A sample without a group is separated by its block alone.
            let grouped = rows().filter(|(id, _)| blocks.is_empty() || groups.contains(id));
            validate_unit_partitions(fold_id, "group", grouped, &groups)?;
            // Two samples may be related only through one this fold leaves out.
            validate_unit_partitions(fold_id, "block of related samples", rows(), &blocks)?;
        }
    }
    Ok(())
}

/// The rows that can share a label with a row of another sample: those that have a label beside
/// their own name, and those whose name is such a label.
fn related_rows(relations: &Relations) -> Vec<&SampleRelation> {
    let foreign = |record: &'_ SampleRelation| {
        let own = record.sample_id.clone();
        record
            .hard_relations()
            .filter(move |(_, label)| *label != own.as_str())
            .map(|(_, label)| label.to_owned())
            .collect::<Vec<_>>()
    };
    let named = relations.records.iter().flat_map(foreign);
    let named = named.collect::<HashSet<_>>();
    if named.is_empty() {
        return Vec::new();
    }
    let joins = |record: &&SampleRelation| {
        let mut labels = record.hard_relations();
        labels.any(|(_, label)| named.contains(label))
    };
    relations.records.iter().filter(joins).collect()
}

/// `sample_groups` holds declared groups or the blocks they belong to. A label
/// that is not the declared group must be shared by the whole block, and be the
/// label of that block or belong to a block joined by a unit or an origin.
fn validate_fold_set_groups(
    fold_set: &FoldSet,
    relations: &Relations,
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
            record
                .hard_relations()
                .any(|(_, label)| label != record.sample_id.as_str())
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

fn validate_unit_partitions<'a, Unit: Named + Ord + std::fmt::Display + 'a>(
    fold_id: &str,
    label: &str,
    rows: impl Iterator<Item = (&'a SampleId, FoldPartition)> + Clone,
    sample_units: &NameCells<SampleId, &'a Unit>,
) -> Result<()> {
    let missing = rows.clone().filter(|(id, _)| !sample_units.contains(id));
    if let Some((sample_id, _)) = missing.min() {
        return Err(DagMlError::CampaignValidation(format!(
            "fold `{fold_id}` sample `{sample_id}` is missing {label} id"
        )));
    }
    let mut unit_partitions = NameCells::<Unit, FoldPartition>::default();
    let leaks = rows.filter_map(|(sample_id, partition)| {
        let unit = *sample_units.get(sample_id)?;
        let previous = unit_partitions.insert(unit, partition)?;
        (previous != partition).then_some(unit)
    });
    if let Some(unit) = leaks.min() {
        return Err(DagMlError::CampaignValidation(format!(
            "fold `{fold_id}` leaks {label} `{unit}` across train/validation"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::ExternalDataPlanEnvelope;
    use crate::fold::{FoldAssignment, FoldPartitionMode, FoldTrainExclusion};
    use crate::ids::{ObservationId, SourceId, TargetId};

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
        relation.source_id = Some(SourceId::new(source).unwrap());
        relation.rep_id = Some(rep.to_string());
        relation
    }

    /// s1..s4 with their own groups; each entry adds a unit or a declared origin.
    fn joined(relations: &[(usize, &str, &str)]) -> Relations {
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
        Relations::from(SampleRelationSet { records })
    }

    #[test]
    fn blocks_join_groups_units_and_origins_transitively() {
        let labels = |set: &Relations| {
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
                admit_fold_set(
                    &fold_set(),
                    Some(&joined(&[(1, key, "leaf"), (2, key, "leaf")])),
                    &[&policy],
                )
                .unwrap();
                let error = admit_fold_set(
                    &fold_set(),
                    Some(&joined(&[(2, key, "leaf"), (3, key, "leaf")])),
                    &[&policy],
                )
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
            admit_fold_set(&folds, Some(&relations), &[&policy])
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
        let admit = |relations: &Relations, labels: [&str; 4]| {
            let mut folds = fold_set();
            folds.sample_groups = (1..=4)
                .map(|i| sid(&format!("s{i}")))
                .zip(labels.map(gid))
                .collect();
            admit_fold_set(&folds, Some(relations), &[&policy]).map_err(|error| error.to_string())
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
            admit_fold_set(&folds, Some(&relations), &[&policy]).unwrap();
            folds.sample_groups = relations.split_blocks().unwrap();
            assert_eq!(
                folds.sample_groups.values().cloned().collect::<Vec<_>>(),
                labels.map(gid)
            );
            folds.validate().unwrap();
            admit_fold_set(&folds, Some(&relations), &[&policy])
                .unwrap_or_else(|error| panic!("{labels:?}: {error}"));
            // One label for a part of the block is still refused.
            folds.sample_groups.insert(sid("s2"), gid("x"));
            assert!(admit_fold_set(&folds, Some(&relations), &[&policy]).is_err());
        }
    }

    #[test]
    fn a_specimen_is_shared_between_training_and_test_but_a_group_is_allowed() {
        let shared = |set: &Relations| {
            let (train, test) = set.records.split_at(2);
            let part = |records: &[SampleRelation]| {
                Relations::from(SampleRelationSet {
                    records: records.to_vec(),
                })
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
        let relations = Relations::from(SampleRelationSet {
            records: vec![
                relation("obs:1a", "s1", "t1", "g1"),
                relation("obs:1b", "s1", "t1", "g1"),
                relation("obs:2a", "s2", "t2", "g2"),
                relation("obs:3a", "s3", "t3", "g3"),
                relation("obs:4a", "s4", "t4", "g4"),
            ],
        });

        admit_fold_set(
            &fold_set(),
            Some(&relations),
            &[&LeakageUnitPolicy::default()],
        )
        .unwrap();
    }

    #[test]
    fn repeated_observations_validate_at_physical_sample_split_unit() {
        let relations = Relations::from(SampleRelationSet {
            records: vec![
                relation("obs:1a", "s1", "t1", "g1"),
                relation("obs:1b", "s1", "t1", "g1"),
                relation("obs:2a", "s2", "t2", "g2"),
                relation("obs:3a", "s3", "t3", "g3"),
                relation("obs:4a", "s4", "t4", "g4"),
            ],
        });
        let policy = LeakageUnitPolicy {
            split_unit: SplitUnit::PhysicalSample,
            ..LeakageUnitPolicy::default()
        };

        admit_fold_set(&fold_set(), Some(&relations), &[&policy]).unwrap();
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
        combo.source_id = Some(SourceId::new("combo").unwrap());
        combo.derived_unit_id = Some("combo:s1:a0:b0:c0".to_string());
        combo.origin_sample_id = Some(sid("s1"));
        combo.component_observation_ids =
            vec![oid("obs:s1.A.0"), oid("obs:s1.B.0"), oid("obs:s1.C.0")];
        combo.sample_influence_weight = Some(1.0);
        combo.quality_flag = Some("ok".to_string());

        let relations = Relations::from(SampleRelationSet {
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
        });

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

        let relations = Relations::from(SampleRelationSet {
            records: vec![
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
                source_relation("obs:s2.B.0", "s2", "B", "rep:0"),
                combo,
            ],
        });

        assert!(relations.validate().is_err());
    }

    #[test]
    fn relation_fingerprint_is_order_stable_and_provenance_sensitive() {
        let left = Relations::from(SampleRelationSet {
            records: vec![
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
                source_relation("obs:s1.B.0", "s1", "B", "rep:0"),
            ],
        });
        let right = Relations::from(SampleRelationSet {
            records: vec![
                source_relation("obs:s1.B.0", "s1", "B", "rep:0"),
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
            ],
        });
        assert_eq!(left.fingerprint().unwrap(), right.fingerprint().unwrap());

        let mut changed = left.clone();
        changed.records[0].rep_id = Some("rep:1".to_string());
        assert_ne!(left.fingerprint().unwrap(), changed.fingerprint().unwrap());
    }

    #[test]
    fn excluded_bit_changes_fingerprint_but_only_when_true() {
        let base = Relations::from(SampleRelationSet {
            records: vec![
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
                source_relation("obs:s2.A.0", "s2", "A", "rep:0"),
            ],
        });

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
        let base = Relations::from(SampleRelationSet {
            records: vec![
                source_relation("obs:s1.A.0", "s1", "A", "rep:0"),
                source_relation("obs:s2.A.0", "s2", "A", "rep:0"),
            ],
        });

        // Empty metadata/tags are skip-serialized, so an explicit empty value is
        // byte-identical to the default: existing fixtures/contracts unaffected.
        let mut explicit_empty = base.clone();
        explicit_empty.records[0].metadata = BTreeMap::new();
        explicit_empty.records[0].tags = Default::default();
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
        with_tags.records[0].tags = vec!["clean".to_string()].into();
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
        Relations::from(SampleRelationSet {
            records: vec![relation],
        })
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
        assert!(serde_json::from_value::<Relations>(unknown_set_field).is_err());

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

        let accepted: Relations = serde_json::from_value(serde_json::json!({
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
        let refused = |row: &SampleRelation| {
            let records = vec![row.clone()];
            SampleRelationSet { records }.validate().is_err()
        };
        let mut invalid_rep = source_relation("obs:s1.A.0", "s1", "A", "rep\n0");
        assert!(refused(&invalid_rep));

        invalid_rep.rep_id = Some("rep:0".to_string());
        invalid_rep.sample_influence_weight = Some(0.0);
        assert!(refused(&invalid_rep));

        invalid_rep.sample_influence_weight = Some(1.0);
        invalid_rep.quality_flag = Some(" ".to_string());
        assert!(refused(&invalid_rep));
    }

    #[test]
    fn target_split_refuses_shared_target_across_fold_boundary() {
        let relations = Relations::from(SampleRelationSet {
            records: vec![
                relation("obs:1", "s1", "same_target", "g1"),
                relation("obs:2", "s2", "t2", "g2"),
                relation("obs:3", "s3", "same_target", "g3"),
                relation("obs:4", "s4", "t4", "g4"),
            ],
        });
        let policy = LeakageUnitPolicy {
            split_unit: SplitUnit::Target,
            ..LeakageUnitPolicy::default()
        };

        assert!(admit_fold_set(&fold_set(), Some(&relations), &[&policy]).is_err());
    }

    #[test]
    fn augmentation_origin_cannot_cross_train_validation_boundary() {
        let mut generated = relation("obs:aug", "s3", "t3", "g3");
        generated.origin_sample_id = Some(sid("s1"));
        generated.is_augmented = true;
        let relations = Relations::from(SampleRelationSet {
            records: vec![
                relation("obs:1", "s1", "t1", "g1"),
                relation("obs:2", "s2", "t2", "g2"),
                generated,
                relation("obs:4", "s4", "t4", "g4"),
            ],
        });

        assert!(admit_fold_set(
            &fold_set(),
            Some(&relations),
            &[&LeakageUnitPolicy::default()]
        )
        .is_err());
    }

    #[test]
    fn every_fold_sample_requires_a_relation_record() {
        let relations = Relations::from(SampleRelationSet {
            records: vec![
                relation("obs:1", "s1", "t1", "g1"),
                relation("obs:2", "s2", "t2", "g2"),
                relation("obs:3", "s3", "t3", "g3"),
            ],
        });
        let error = admit_fold_set(
            &fold_set(),
            Some(&relations),
            &[&LeakageUnitPolicy::default()],
        )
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
        let relations = Relations::from(SampleRelationSet {
            records: vec![
                child("obs:1", "s1"),
                relation("obs:2", "s2", "t2", "g2"),
                child("obs:3", "s3"),
                relation("obs:4", "s4", "t4", "g4"),
                relation("obs:5", "s5", "t5", "g5"),
            ],
        });
        let error =
            admit_fold_set(&folds, Some(&relations), &[&LeakageUnitPolicy::default()]).unwrap_err();
        assert!(
            error.to_string().contains("leaks origin sample `s5`"),
            "{error}"
        );
    }

    #[test]
    fn admission_applies_the_strictest_of_all_declared_policies() {
        let relations = Relations::from(SampleRelationSet {
            records: vec![
                relation("obs:1", "s1", "same_target", "g1"),
                relation("obs:2", "s2", "t2", "g2"),
                relation("obs:3", "s3", "same_target", "g3"),
                relation("obs:4", "s4", "t4", "g4"),
            ],
        });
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
        let augmented = Relations::from(SampleRelationSet {
            records: vec![
                generated,
                relation("obs:2", "s2", "t2", "g2"),
                relation("obs:3", "s3", "t3", "g3"),
                relation("obs:4", "s4", "t4", "g4"),
            ],
        });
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
