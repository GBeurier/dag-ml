//! Campaign splits produced by a split controller.
//!
//! DAG-ML makes folds for named recipe splits such as `kfold` through its
//! built-in [`FOLD_RULES_CONTROLLER`](crate::FOLD_RULES_CONTROLLER).
//! A native splitter or host controller receives one [`SplitControllerTask`]
//! over the attested training samples and returns
//! row indices into that task's ordered `sample_ids`. DAG-ML alone maps those
//! indices to sample identities, derives the partition mode and validates the
//! resulting [`FoldSet`] with the same fold, group, origin and repetition
//! leakage checks as a declared fold set. The materialized invocation carries
//! a [`SplitRecord`] receipt.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::canonical::signature;
use crate::fold_rules::fold_rule_indices;
use crate::generation::python_random::PythonRandom;
use crate::plan::RefitScope;
use crate::{
    data_binding_requirement_key, fold_set_fingerprint, validate_inner_fold_set_within_outer,
    ControllerId, DagMlError, DataBinding, FoldAssignment, FoldId, FoldPartitionMode, FoldSet,
    GroupId, KFoldSpec, LeakageUnitPolicy, Relations, Result, RuntimeControllerRegistry,
    RuntimeDataProvider, SampleId, Shared, SplitInvocation, TrainingDataIdentity, TrainingRequest,
};

/// Schema tag of a split controller task.
pub const SPLIT_CONTROLLER_TASK_SCHEMA: &str = "dagml.split_task.v1";
/// Schema tag of a split controller result.
pub const SPLIT_CONTROLLER_RESULT_SCHEMA: &str = "dagml.split_result.v1";

/// The split of a recipe and of data without folds.
pub const ALTERNATING_SPLIT_ID: &str = "split:alternating-two-fold";

/// One split request. `sample_ids` is the split universe in attested relation
/// order; every returned index refers to it. `group_codes`, present exactly
/// when the relations carry groups, is row-aligned to `sample_ids`: each code
/// is the rank of the sample's group in the sorted set of distinct groups, as
/// [`group_ranks`] sorts them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitControllerTask {
    pub schema: String,
    pub split_id: String,
    pub controller_id: ControllerId,
    pub params: BTreeMap<String, serde_json::Value>,
    pub sample_ids: Vec<SampleId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_codes: Option<Vec<i64>>,
    pub data_binding: DataBinding,
    pub data_identity: TrainingDataIdentity,
    pub task_fingerprint: String,
}

/// The rank of each distinct group. Names that are all numbers sort as numbers, so that `2`
/// comes before `10`, and `2.5` before `10.0`; other names sort as text. A splitter such as `GroupKFold`
/// reads this order when two groups have the same size.
pub fn group_ranks<'a>(names: impl IntoIterator<Item = &'a str>) -> BTreeMap<&'a str, i64> {
    let names = names.into_iter().collect::<BTreeSet<_>>();
    let mut sorted = names.into_iter().collect::<Vec<_>>();
    let numbers = sorted.iter().map(|name| name.parse::<i64>());
    if numbers.collect::<std::result::Result<Vec<_>, _>>().is_ok() {
        sorted.sort_by_key(|name| name.parse::<i64>().ok());
    } else {
        let numbers = sorted.iter().map(|name| name.parse::<f64>().ok());
        let numbers = numbers.map(|number| number.filter(|number| number.is_finite()));
        if let Some(numbers) = numbers.collect::<Option<Vec<_>>>() {
            let mut numbered = numbers.into_iter().zip(sorted).collect::<Vec<_>>();
            numbered.sort_by(|(a, _), (b, _)| a.total_cmp(b));
            sorted = numbered.into_iter().map(|(_, name)| name).collect();
        }
    }
    sorted.into_iter().zip(0..).collect()
}

/// Train and validation row indices of one fold.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitFoldIndices {
    pub train: Vec<usize>,
    pub validation: Vec<usize>,
    /// The number of the cross-validation that this fold is a part of, when the splitter repeats
    /// it. Random draws are no repetitions, and are all in the first one.
    #[serde(default, skip_serializing_if = "is_first")]
    pub repetition: u32,
}

fn is_first(repetition: &u32) -> bool {
    *repetition == 0
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitControllerResult {
    pub schema: String,
    pub folds: Vec<SplitFoldIndices>,
}

/// Receipt of a controller-materialized split, recorded in its invocation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitRecord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method_id: Option<String>,
    pub task_fingerprint: String,
    pub fold_set_fingerprint: String,
}

fn invalid(message: impl Into<String>) -> DagMlError {
    DagMlError::CampaignValidation(message.into())
}

/// Map a split result to a validated [`FoldSet`]. Folds are named
/// `fold:<split_id>:<index>`; the partition mode is `partition` exactly when
/// every sample is validated once, otherwise `resampled` (a holdout is
/// `resampled`).
pub fn fold_set_from_split_result(
    task: &SplitControllerTask,
    result: &SplitControllerResult,
    relations: &Relations,
    campaign_policy: &LeakageUnitPolicy,
    invocation: &SplitInvocation,
) -> Result<Shared<FoldSet>> {
    if result.schema != SPLIT_CONTROLLER_RESULT_SCHEMA || result.folds.is_empty() {
        return Err(invalid(format!(
            "split controller `{}` returned no `{SPLIT_CONTROLLER_RESULT_SCHEMA}` folds",
            task.controller_id
        )));
    }
    let ids = |indices: &[usize]| -> Result<Vec<SampleId>> {
        indices
            .iter()
            .map(|&index| {
                task.sample_ids.get(index).cloned().ok_or_else(|| {
                    invalid(format!(
                        "split result index {index} is outside the {} task samples",
                        task.sample_ids.len()
                    ))
                })
            })
            .collect()
    };
    let mut validation_counts = vec![0usize; task.sample_ids.len()];
    let mut folds = Vec::with_capacity(result.folds.len());
    for (index, fold) in result.folds.iter().enumerate() {
        if fold.train.is_empty() {
            return Err(invalid(format!(
                "split result fold {index} has no training rows"
            )));
        }
        let train_sample_ids = ids(&fold.train)?;
        let validation_sample_ids = ids(&fold.validation)?;
        for &row in &fold.validation {
            validation_counts[row] += 1;
        }
        let assignment = FoldAssignment {
            fold_id: FoldId::new(format!("fold:{}:{index}", task.split_id))?,
            train_sample_ids,
            validation_sample_ids,
            metadata: BTreeMap::new(),
        };
        folds.push(assignment.of_repetition(fold.repetition));
    }
    let blocks = relations.blocks()?;
    let ids = task.sample_ids.iter();
    let blocks = ids.filter_map(|id| blocks.get(id).map(|block| (id.clone(), block.clone())));
    let fold_set = Shared::from(FoldSet {
        id: task.split_id.clone(),
        sample_ids: task.sample_ids.clone(),
        folds,
        sample_groups: blocks.collect(),
        partition_mode: if validation_counts.iter().all(|count| *count == 1) {
            FoldPartitionMode::Partition
        } else {
            FoldPartitionMode::Resampled
        },
        train_exclusion: Default::default(),
        target_missing_sample_ids: Vec::new(),
    });
    // The declared-fold-set checks under the campaign and split policies:
    // duplicates, overlap, groups, origins, repetitions and relation coverage,
    // whatever the controller returned.
    let policies = [campaign_policy, &invocation.leakage_policy];
    if let Err(refusal) = crate::relation::admit_folds(&fold_set, Some(relations), &policies) {
        // Without the blocks, the refusal names the declared relation and not the label of its
        // block.
        let mut folds = fold_set.into_value();
        folds.sample_groups.clear();
        crate::admit_fold_set(&folds, Some(relations), &policies)?;
        return Err(refusal);
    }
    Ok(fold_set)
}

/// The raw `x` binding a campaign split reads. Alternative graph heads may each
/// bind it; they must then read the same view of the same data. A join of the raw sources
/// binds it once for each branch, as `<branch>_x`.
fn split_binding(request: &TrainingRequest) -> Result<&DataBinding> {
    let named = |read: &dyn Fn(&str) -> bool| {
        let bindings = request.campaign.data_bindings.values().flatten();
        let bindings = bindings.filter(|binding| read(&binding.input_name));
        bindings.collect::<Vec<_>>()
    };
    let mut bindings = named(&|name| name == "x");
    if bindings.is_empty() {
        bindings = named(&|name| name.ends_with("_x"));
    }
    match bindings.as_slice() {
        [first, others @ ..]
            if others.iter().all(|other| {
                DataBinding {
                    node_id: first.node_id.clone(),
                    input_name: first.input_name.clone(),
                    ..(*other).clone()
                } == **first
            }) =>
        {
            Ok(first)
        }
        _ => Err(invalid(
            "a split controller reads exactly one raw `x` data view of the campaign",
        )),
    }
}

/// Run the campaign's split controller once and return the request with the
/// materialized fold set and its receipt, re-fingerprinted. A request whose
/// invocation names no controller, or already carries a fold set (declared or
/// materialized), is returned unchanged. When the folds leave samples out, the final model
/// does not learn from them either.
///
/// The split universe is every attested training sample, in relation order. Many
/// splitters depend on it: another order draws other folds from the same seed.
/// Excluded or augmented relations are refused in this version. A
/// materialized fold set declares no target-missing samples: a split
/// controller that reads targets must refuse rows whose targets are missing
/// (the native native splitter does, through its validity masks), and
/// campaigns with target-missing samples declare their fold set.
pub fn materialize_training_split(
    request: &TrainingRequest,
    relations: &Relations,
    data_provider: &dyn RuntimeDataProvider,
    controllers: &RuntimeControllerRegistry,
) -> Result<TrainingRequest> {
    let Some(invocation) = request.campaign.split_invocation.as_ref() else {
        return Ok(request.clone());
    };
    if invocation.controller_id.is_none() || invocation.fold_set.is_some() {
        return Ok(request.clone());
    }
    let (task, fold_set) = controller_folds(request, relations, None, data_provider, controllers)?;
    let mut materialized = request.clone();
    let split = materialized
        .campaign
        .split_invocation
        .as_mut()
        .expect("checked above");
    split.split_record = Some(SplitRecord {
        method_id: invocation
            .params
            .get("method_id")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned),
        task_fingerprint: task.task_fingerprint,
        fold_set_fingerprint: fold_set_fingerprint(&fold_set)?,
    });
    if split.refit_scope == RefitScope::FullTrain
        && fold_set.used_sample_ids().len() < fold_set.sample_ids.len()
    {
        split.refit_scope = RefitScope::FoldRows;
    }
    split.fold_set = Some(fold_set);
    materialized.request_fingerprint = materialized.compute_fingerprint()?;
    Ok(materialized)
}

/// The folds that the split controller makes: of `rows` in their order, or of every
/// attested sample in relation order.
fn controller_folds(
    request: &TrainingRequest,
    relations: &Relations,
    rows: Option<&[SampleId]>,
    data_provider: &dyn RuntimeDataProvider,
    controllers: &RuntimeControllerRegistry,
) -> Result<(SplitControllerTask, Shared<FoldSet>)> {
    let split = request.campaign.split_invocation.as_ref();
    let (invocation, controller_id) = split
        .and_then(|split| Some((split, split.controller_id.as_ref()?)))
        .ok_or_else(|| invalid("the campaign has no split controller"))?;
    invocation.validate()?;
    FoldId::new(format!("fold:{}:0", invocation.id))?;
    let binding = split_binding(request)?;
    let key = data_binding_requirement_key(&binding.node_id, &binding.input_name);
    let identity = request
        .data_identities
        .iter()
        .find(|identity| identity.requirement_key == key)
        .ok_or_else(|| invalid(format!("split binding `{key}` has no training identity")))?;
    if data_provider.training_data_identity(binding)?.as_ref() != Some(identity)
        || relations.fingerprint()? != identity.relation_fingerprint
    {
        return Err(invalid(format!(
            "split binding `{key}` is not attested by the provider and relations"
        )));
    }
    if relations
        .records
        .iter()
        .any(|record| record.is_augmented || record.excluded)
    {
        return Err(invalid(
            "a split controller requires raw, non-excluded training relations",
        ));
    }
    let scoped = rows.map(|rows| relations.of_samples(rows));
    let relations = scoped.as_ref().unwrap_or(relations);
    let mut seen = BTreeSet::new();
    let relation_order = relations
        .records
        .iter()
        .filter(|record| seen.insert(&record.sample_id))
        .map(|record| record.sample_id.clone());
    let sample_ids = rows.map_or_else(|| relation_order.collect::<Vec<_>>(), <[_]>::to_vec);
    if sample_ids.len() < 2 {
        return Err(invalid("a split controller needs at least two samples"));
    }
    let groups = relations.sample_groups();
    let group_codes = if groups.is_empty() {
        None
    } else {
        let codes = group_ranks(groups.values().map(|group| group.as_str()));
        Some(
            sample_ids
                .iter()
                .map(|id| {
                    groups
                        .get(id)
                        .map(|group| codes[group.as_str()])
                        .ok_or_else(|| invalid(format!("split sample `{id}` has no group")))
                })
                .collect::<Result<Vec<_>>>()?,
        )
    };
    let mut task = SplitControllerTask {
        schema: SPLIT_CONTROLLER_TASK_SCHEMA.to_string(),
        split_id: invocation.id.clone(),
        controller_id: controller_id.clone(),
        params: invocation.params.clone(),
        sample_ids,
        group_codes,
        data_binding: binding.clone(),
        data_identity: identity.clone(),
        task_fingerprint: String::new(),
    };
    task.task_fingerprint = signature(&task, &["task_fingerprint"], "split controller task")?;
    let result = match fold_rule_indices(request, &task.sample_ids, relations)? {
        Some(folds) => SplitControllerResult {
            schema: SPLIT_CONTROLLER_RESULT_SCHEMA.to_string(),
            folds,
        },
        None => controllers
            .get(controller_id)
            .ok_or_else(|| {
                invalid(format!(
                    "split controller `{controller_id}` is not registered"
                ))
            })?
            .invoke_split(&task, data_provider)?,
    };
    let fold_set = fold_set_from_split_result(
        &task,
        &result,
        relations,
        &request.campaign.leakage_policy,
        invocation,
    )?;
    Ok((task, fold_set))
}

/// Two folds that alternate over `samples`. The samples of one block stay together, and then
/// the blocks alternate.
pub(crate) fn alternating_folds(
    samples: &[SampleId],
    blocks: &BTreeMap<SampleId, GroupId>,
) -> Result<FoldSet> {
    let spec = KFoldSpec {
        n_splits: 2,
        shuffle: false,
        seed: None,
    };
    spec.split_blocks_in_input_order(ALTERNATING_SPLIT_ID, samples, blocks)
}

/// The inner folds of `outer` when no controller makes the folds: two alternating
/// folds, or the other given folds without the rows outside its training rows.
pub(crate) fn given_scope_folds(folds: &FoldSet, outer: &FoldAssignment) -> Result<FoldSet> {
    let rows = &outer.train_sample_ids;
    if folds.id == ALTERNATING_SPLIT_ID {
        return alternating_folds(rows, &folds.sample_groups);
    }
    let scope = rows.iter().collect::<BTreeSet<_>>();
    let mut inner = folds.clone();
    inner.sample_ids = rows.clone();
    inner.sample_groups.retain(|id, _| scope.contains(id));
    inner.target_missing_sample_ids.clear();
    for fold in &mut inner.folds {
        fold.train_sample_ids.retain(|id| scope.contains(id));
        fold.validation_sample_ids.retain(|id| scope.contains(id));
    }
    inner.folds.retain(|fold| {
        fold.fold_id != outer.fold_id
            && !fold.train_sample_ids.is_empty()
            && !fold.validation_sample_ids.is_empty()
    });
    let left = match inner.folds.len() {
        0 if folds.folds.len() != 2 => "no declared fold",
        0 | 1 => "one declared fold",
        _ => return Ok(inner),
    };
    Err(invalid(format!(
        "fold `{}` leaves {left} to search on; declare at least three folds, or write `approach: single` to hold out some of its training rows",
        outer.fold_id
    )))
}

/// One fold that holds out 20 % of `rows`: those of `ShuffleSplit(1, test_size=0.2,
/// random_state=seed)` in scikit-learn. Rows of one group, unit or origin are drawn
/// together, so the share is then one of the groups.
fn holdout_folds(relations: &Relations, rows: &[SampleId], seed: u32) -> Result<FoldSet> {
    let blocks = relations.of_samples(rows).blocks()?;
    // A row without a block is alone.
    let block = |row| (blocks.get(row), (!blocks.contains_key(row)).then_some(row));
    let of_rows = rows.iter().map(block).collect::<Vec<_>>();
    let mut seen = BTreeSet::new();
    let order = of_rows.iter().filter(|block| seen.insert(**block));
    let order = order.collect::<Vec<_>>();
    if order.len() < 2 {
        return Err(invalid(
            "the training rows are one group, so no row can be held out",
        ));
    }
    let drawn = PythonRandom::numpy_permutation(seed, order.len());
    let held = drawn.iter().take(order.len().div_ceil(5));
    let held = held.map(|index| order[*index]).collect::<BTreeSet<_>>();
    let side = |validates: bool| {
        let rows = rows.iter().zip(&of_rows);
        let rows = rows.filter(|(_, block)| held.contains(block) == validates);
        rows.map(|(row, _)| row.clone()).collect()
    };
    Ok(FoldSet {
        id: "split:holdout".into(),
        sample_ids: rows.to_vec(),
        folds: vec![FoldAssignment {
            fold_id: FoldId::new("holdout")?,
            train_sample_ids: side(false),
            validation_sample_ids: side(true),
            metadata: BTreeMap::new(),
        }],
        sample_groups: relations.of_samples(rows).sample_groups(),
        partition_mode: FoldPartitionMode::Resampled,
        train_exclusion: Default::default(),
        target_missing_sample_ids: Vec::new(),
    })
}

/// The inner folds of the training rows of `outer`, a fold of `folds`. No other row is in
/// them, and groups, units and origins stay together. With `holdout`, one fold drawn with
/// this seed.
pub(crate) fn scope_folds(
    request: &TrainingRequest,
    relations: &Relations,
    (folds, outer): (&FoldSet, &FoldAssignment),
    holdout: Option<u32>,
    data_provider: &dyn RuntimeDataProvider,
    controllers: &RuntimeControllerRegistry,
) -> Result<FoldSet> {
    let split = request.campaign.split_invocation.as_ref();
    let split = split.ok_or_else(|| invalid("the campaign has no split"))?;
    let mut inner = if let Some(seed) = holdout {
        holdout_folds(relations, &outer.train_sample_ids, seed)?
    } else if split.split_record.is_some() {
        let rows = Some(outer.train_sample_ids.as_slice());
        let made = controller_folds(request, relations, rows, data_provider, controllers);
        made.map_err(|error| {
            invalid(format!(
                "the splitter cannot make its folds on the {} training rows of fold `{}`: {}",
                outer.train_sample_ids.len(),
                outer.fold_id,
                crate::dsl::refusal_detail(error)
            ))
        })?
        .1
        .into_value()
    } else if split
        .fold_set
        .as_ref()
        .is_some_and(|set| set.id == ALTERNATING_SPLIT_ID)
    {
        alternating_folds(&outer.train_sample_ids, &folds.sample_groups)?
    } else {
        given_scope_folds(folds, outer)?
    };
    inner.name_inner_folds(outer.fold_id.as_str())?;
    validate_inner_fold_set_within_outer(&inner, outer)?;
    let scoped = relations.of_samples(&inner.sample_ids);
    crate::admit_fold_set(&inner, Some(&scoped), &request.campaign.leakage_policies())?;
    Ok(inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::SampleRelationSet;
    use crate::{ObservationId, SampleRelation};

    fn relations(groups: &[&str]) -> Relations {
        Relations::from(SampleRelationSet {
            records: groups
                .iter()
                .enumerate()
                .map(|(index, group)| {
                    let mut record = SampleRelation::new(
                        ObservationId::new(format!("obs:{index}")).unwrap(),
                        SampleId::new(format!("sample:{index}")).unwrap(),
                    );
                    if !group.is_empty() {
                        record.group_id = Some(GroupId::new(*group).unwrap());
                    }
                    record
                })
                .collect(),
        })
    }

    fn task(relations: &Relations) -> SplitControllerTask {
        let binding: DataBinding = serde_json::from_value(serde_json::json!({
            "node_id": "transform:x", "input_name": "x", "request_id": "request:x",
            "schema_fingerprint": "a".repeat(64), "plan_fingerprint": "b".repeat(64),
            "output_representation": "tabular_numeric", "feature_set_id": "x",
            "source_ids": ["nir"], "require_relations": false
        }))
        .unwrap();
        let mut identity = TrainingDataIdentity {
            requirement_key: data_binding_requirement_key(&binding.node_id, &binding.input_name),
            schema_fingerprint: "a".repeat(64),
            plan_fingerprint: "b".repeat(64),
            relation_fingerprint: relations.fingerprint().unwrap(),
            data_content_fingerprint: "d".repeat(64),
            target_content_fingerprint: "e".repeat(64),
            identity_fingerprint: String::new(),
        };
        identity.identity_fingerprint = identity.compute_fingerprint().unwrap();
        SplitControllerTask {
            schema: SPLIT_CONTROLLER_TASK_SCHEMA.into(),
            split_id: "split:host".into(),
            controller_id: ControllerId::new("controller:host.splitter").unwrap(),
            params: BTreeMap::new(),
            sample_ids: relations
                .records
                .iter()
                .map(|r| r.sample_id.clone())
                .collect(),
            group_codes: None,
            data_binding: binding,
            data_identity: identity,
            task_fingerprint: "f".repeat(64),
        }
    }

    fn invocation() -> SplitInvocation {
        serde_json::from_value(serde_json::json!({
            "id": "split:host", "controller_id": "controller:host.splitter"
        }))
        .unwrap()
    }

    fn result(folds: &[(&[usize], &[usize])]) -> SplitControllerResult {
        SplitControllerResult {
            schema: SPLIT_CONTROLLER_RESULT_SCHEMA.into(),
            folds: folds
                .iter()
                .map(|(train, validation)| SplitFoldIndices {
                    train: train.to_vec(),
                    validation: validation.to_vec(),
                    repetition: 0,
                })
                .collect(),
        }
    }

    #[test]
    fn groups_named_by_numbers_sort_as_numbers() {
        // NumPy: np.unique([10, 2, 1, 2]) gives [1, 2, 10], and as text ["1", "10", "2"].
        let ranks = |names: [&'static str; 4]| names.map(|name| group_ranks(names)[name]);
        assert_eq!(ranks(["10", "2", "1", "2"]), [2, 1, 0, 1]);
        assert_eq!(ranks(["-3", "2", "-10", "0"]), [1, 3, 0, 2]);
        assert_eq!(ranks(["10", "2", "1", "b"]), [1, 2, 0, 3]);
        assert_eq!(ranks(["10.0", "2.5", "-1.5", "2.5"]), [2, 1, 0, 1]);
        assert_eq!(ranks(["10.0", "2.5", "nan", "b"]), [0, 1, 3, 2]);
    }

    /// The six blocks in the order of their first rows: a, the row 2 with its copy 3, b, 6, 7, c.
    /// NumPy: RandomState(0).permutation(6) starts with 5, 2, and RandomState(2) with 4, 1.
    #[test]
    fn held_out_rows_take_their_group_and_their_copies() {
        let mut relations = relations(&["a", "a", "", "", "b", "b", "", "", "c", "c"]);
        relations.records[3].origin_sample_id = Some(relations.records[2].sample_id.clone());
        let rows = relations
            .records
            .iter()
            .map(|record| record.sample_id.clone());
        let rows = rows.collect::<Vec<_>>();
        for (seed, held) in [(0, vec![4, 5, 8, 9]), (2, vec![2, 3, 7])] {
            let fold = holdout_folds(&relations, &rows, seed)
                .unwrap()
                .folds
                .remove(0);
            let (held, train): (Vec<_>, Vec<_>) = (0..10).partition(|row| held.contains(row));
            let named = |side: Vec<usize>| side.iter().map(|row| rows[*row].clone()).collect();
            let expected: [Vec<_>; 2] = [named(train), named(held)];
            assert_eq!(
                [fold.train_sample_ids, fold.validation_sample_ids],
                expected
            );
        }
    }

    /// The published split task/result fixture is this Rust contract: a
    /// grouped holdout whose training rows come back out of sample order.
    #[test]
    fn split_contract_fixture_matches_the_rust_types() {
        let relations = relations(&[
            "group:a", "group:a", "group:b", "group:b", "group:c", "group:c",
        ]);
        let mut task = task(&relations);
        task.split_id = "split:holdout".into();
        task.params = BTreeMap::from([(
            "method_id".into(),
            serde_json::json!("splitters.group_holdout"),
        )]);
        task.group_codes = Some(vec![0, 0, 1, 1, 2, 2]);
        task.task_fingerprint.clear();
        task.task_fingerprint =
            signature(&task, &["task_fingerprint"], "split controller task").unwrap();
        let result = result(&[(&[3, 2, 0, 1], &[4, 5])]);
        let fixture = serde_json::json!({"task": task, "result": result});
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/fixtures/split/split_controller_contract.v1.json");
        if std::env::var_os("DAGML_REGENERATE_SPLIT_FIXTURE").is_some() {
            std::fs::write(
                &path,
                serde_json::to_string_pretty(&fixture).unwrap() + "\n",
            )
            .unwrap();
        }
        let stored: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(stored, fixture);
        let stored_task: SplitControllerTask =
            serde_json::from_value(stored["task"].clone()).unwrap();
        let stored_result: SplitControllerResult =
            serde_json::from_value(stored["result"].clone()).unwrap();
        let mut holdout = invocation();
        holdout.refit_scope = RefitScope::HoldoutTrain;
        let fold_set = fold_set_from_split_result(
            &stored_task,
            &stored_result,
            &relations,
            &Default::default(),
            &holdout,
        )
        .unwrap();
        assert_eq!(fold_set.partition_mode, FoldPartitionMode::Resampled);
        assert_eq!(
            fold_set.folds[0].train_sample_ids,
            [3, 2, 0, 1].map(|index| stored_task.sample_ids[index].clone())
        );
    }

    #[test]
    fn split_results_map_indices_to_identities_and_derive_the_partition_mode() {
        let relations = relations(&["a", "a", "b", "b"]);
        let task = task(&relations);
        let kfold = fold_set_from_split_result(
            &task,
            &result(&[(&[2, 3], &[0, 1]), (&[0, 1], &[2, 3])]),
            &relations,
            &Default::default(),
            &invocation(),
        )
        .unwrap();
        assert_eq!(kfold.partition_mode, FoldPartitionMode::Partition);
        assert_eq!(kfold.folds[0].fold_id.as_str(), "fold:split:host:0");
        assert_eq!(
            kfold.folds[0].validation_sample_ids,
            [task.sample_ids[0].clone(), task.sample_ids[1].clone()]
        );
        assert_eq!(kfold.sample_groups.len(), 4);
        let holdout = fold_set_from_split_result(
            &task,
            &result(&[(&[0, 1], &[2, 3])]),
            &relations,
            &Default::default(),
            &invocation(),
        )
        .unwrap();
        assert_eq!(holdout.partition_mode, FoldPartitionMode::Resampled);
        // Same task and result, same fold set: the mapping is pure.
        assert_eq!(
            holdout,
            fold_set_from_split_result(
                &task,
                &result(&[(&[0, 1], &[2, 3])]),
                &relations,
                &Default::default(),
                &invocation(),
            )
            .unwrap()
        );
    }

    #[test]
    fn a_host_split_that_leaks_groups_origins_or_rows_is_refused() {
        let grouped = relations(&["a", "a", "b", "b"]);
        let task_grouped = task(&grouped);
        // Group `a` on both sides of one fold.
        assert!(fold_set_from_split_result(
            &task_grouped,
            &result(&[(&[0, 2], &[1, 3])]),
            &grouped,
            &Default::default(),
            &invocation(),
        )
        .is_err());
        // An origin and its derived child on both sides.
        let mut derived = relations(&["", "", "", ""]);
        derived.records[1].origin_sample_id = Some(derived.records[0].sample_id.clone());
        let task_derived = task(&derived);
        assert!(fold_set_from_split_result(
            &task_derived,
            &result(&[(&[0, 2], &[1, 3])]),
            &derived,
            &Default::default(),
            &invocation(),
        )
        .is_err());
        // A unit that joins two declared groups: the message names the unit.
        let mut united = relations(&["a", "b", "c", "d"]);
        for row in [0, 1] {
            united.records[row]
                .metadata
                .insert("independent_unit_id".into(), serde_json::json!("leaf"));
        }
        let split = |folds| {
            fold_set_from_split_result(
                &task(&united),
                &folds,
                &united,
                &Default::default(),
                &invocation(),
            )
        };
        let error = split(result(&[(&[0, 2], &[1, 3])]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("leaks independent unit `leaf`"), "{error}");
        let folds = split(result(&[(&[0, 1], &[2, 3])])).unwrap();
        let labels = folds
            .sample_groups
            .values()
            .map(|l| l.as_str())
            .collect::<Vec<_>>();
        assert_eq!(labels, ["a", "a", "c", "d"]);
        let plain = relations(&["", "", "", ""]);
        let task_plain = task(&plain);
        for bad in [
            result(&[(&[0, 9], &[1])]),    // out of range
            result(&[(&[], &[0, 1])]),     // empty train
            result(&[(&[0, 1], &[1, 2])]), // train/validation overlap
            result(&[(&[0, 0], &[1])]),    // duplicate row
            result(&[]),                   // no fold
        ] {
            assert!(
                fold_set_from_split_result(
                    &task_plain,
                    &bad,
                    &plain,
                    &Default::default(),
                    &invocation()
                )
                .is_err(),
                "{bad:?}"
            );
        }
    }
}
