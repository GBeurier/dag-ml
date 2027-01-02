use super::*;
use crate::Relations;
use crate::SampleRelationSet;
use crate::{GroupId, ObservationId, SampleRelation};
use serde_json::{json, Value};

type Params = BTreeMap<String, Value>;

/// The rows `s0`, `s1` and so on, in a group each when there are groups.
fn rows(count: usize, groups: &Value) -> (Vec<SampleId>, Relations) {
    let samples = (0..count).map(|row| SampleId::new(format!("s{row}")).unwrap());
    let samples = samples.collect::<Vec<_>>();
    let records = samples.iter().enumerate().map(|(row, sample)| {
        let observation = ObservationId::new(format!("o{row}")).unwrap();
        let mut record = SampleRelation::new(observation, sample.clone());
        let group = groups.get(row).map(|group| match group.as_str() {
            Some(name) => GroupId::new(name),
            None => GroupId::new(group.to_string()),
        });
        record.group_id = group.transpose().unwrap();
        record
    });
    let records = records.collect();
    (samples, Relations::from(SampleRelationSet { records }))
}

fn params(value: Value) -> Params {
    serde_json::from_value(value).unwrap()
}

fn refusal(value: Value, count: usize, groups: &Value) -> String {
    let (samples, relations) = rows(count, groups);
    let folds = folds_of(&params(value), &samples, &relations, None);
    folds.unwrap_err().to_string()
}

/// `scripts/generate_fold_rules_fixture.py` writes the folds of scikit-learn.
#[test]
fn the_folds_are_those_of_scikit_learn() {
    let fixture = "../../examples/fixtures/split/fold_rules_sklearn.v1.json";
    let fixture = std::fs::read_to_string(fixture).unwrap();
    let fixture: Value = serde_json::from_str(&fixture).unwrap();
    let mut seen = BTreeSet::new();
    for case in fixture["cases"].as_array().unwrap() {
        let count = case["rows"].as_u64().unwrap() as usize;
        let (samples, relations) = rows(count, &case["groups"]);
        let classes = case["classes"].as_array().map(|classes| {
            let ids = samples.iter().map(ToString::to_string);
            json!(ids.zip(classes).collect::<BTreeMap<_, _>>())
        });
        let rule = params(case["params"].clone());
        seen.insert(rule[KIND].as_str().unwrap().to_string());
        let folds = folds_of(&rule, &samples, &relations, classes.as_ref()).unwrap();
        let held = folds.iter().map(|fold| &fold.validation);
        assert_eq!(
            json!(held.collect::<Vec<_>>()),
            case["validation"],
            "{rule:?}"
        );
        for fold in &folds {
            let all = fold.train.iter().chain(&fold.validation).copied();
            assert_eq!(all.collect::<BTreeSet<_>>(), (0..count).collect());
            assert_eq!(fold.train.len() + fold.validation.len(), count);
        }
    }
    assert_eq!(seen, FOLD_RULES.map(str::to_string).into());
}

#[test]
fn only_a_repeated_cross_validation_numbers_its_repetitions() {
    let (samples, relations) = rows(4, &Value::Null);
    let numbers = |rule: Value| {
        let classes = json!({"s0": "a", "s1": "a", "s2": "b", "s3": "b"});
        let folds = folds_of(&params(rule), &samples, &relations, Some(&classes)).unwrap();
        Vec::from_iter(folds.iter().map(|fold| fold.repetition))
    };
    for kind in ["kfold", "stratified_kfold"] {
        let rule = json!({"kind": kind, "n_splits": 2, "n_repeats": 3});
        assert_eq!(numbers(rule), [0, 0, 1, 1, 2, 2]);
        assert_eq!(numbers(json!({"kind": kind, "n_splits": 2})), [0, 0]);
    }
    let draws = json!({"kind": "shuffle_split", "n_splits": 4, "test_size": 0.5});
    assert_eq!(numbers(draws), [0; 4]);
}

#[test]
fn a_refusal_names_what_to_change() {
    let none = Value::Null;
    for (rule, count, groups, expected) in [
        (
            json!({"kind": "kfold", "n_split": 3}),
            9,
            &none,
            "unknown field `n_split`",
        ),
        (
            json!({"kind": "kfold", "n_splits": 1}),
            9,
            &none,
            "write `shuffle_split`",
        ),
        (
            json!({"kind": "kfold", "random_state": 1}),
            9,
            &none,
            "`shuffle: true`",
        ),
        (
            json!({"kind": "kfold", "n_repeats": 2, "shuffle": false}),
            9,
            &none,
            "remove one",
        ),
        (
            json!({"kind": "kfold"}),
            4,
            &none,
            "5 folds, and the training data has 4 samples",
        ),
        (
            json!({"kind": "kfold"}),
            6,
            &json!([1, 1, 2, 2, 3, 3]),
            "has 3 groups",
        ),
        (json!({"kind": "group_kfold"}), 9, &none, "write `group_by`"),
        (
            json!({"kind": "leave_one_group_out"}),
            9,
            &none,
            "write `group_by`",
        ),
        (
            json!({"kind": "group_kfold", "n_splits": 3}),
            4,
            &json!(["s0", "s1", "s2", "s3"]),
            "the dataset declares no group",
        ),
        (
            json!({"kind": "stratified_kfold"}),
            9,
            &none,
            "write `kfold`",
        ),
        (
            json!({"kind": "shuffle_split", "test_size": 1.0}),
            9,
            &none,
            "between 0 and 1",
        ),
        (
            json!({"kind": "shuffle_split", "test_size": 0.9}),
            5,
            &none,
            "all the 5 samples",
        ),
    ] {
        let found = refusal(rule, count, groups);
        assert!(found.contains(expected), "{found}");
    }
    let (samples, relations) = rows(6, &none);
    let classes = json!({"s0": "a", "s1": "b", "s2": "a", "s3": "b", "s4": "a", "s5": "c"});
    let alone = json!([1, 2, 3, 4]);
    for (rule, expected) in [
        (
            json!({"kind": "kfold"}),
            "5 folds, and the training data has 4 samples",
        ),
        (
            json!({"kind": "group_kfold"}),
            "5 folds, and the training data has 4 groups",
        ),
    ] {
        let found = refusal(rule, 4, &alone);
        assert!(found.contains(expected), "{found}");
    }
    let rule = params(json!({"kind": "stratified_kfold", "n_splits": 4}));
    let error = folds_of(&rule, &samples, &relations, Some(&classes)).unwrap_err();
    assert!(error
        .to_string()
        .contains("the largest class has 3 members"));
}

/// `GroupKFold(3)` and `LeaveOneGroupOut()` of scikit-learn 1.9.1 on four rows of the groups 4, 3, 2
/// and 1.
#[test]
fn groups_of_one_sample_give_the_folds_of_scikit_learn() {
    let (samples, relations) = rows(4, &json!([4, 3, 2, 1]));
    for (rule, expected) in [
        (
            json!({"kind": "group_kfold", "n_splits": 3}),
            json!([[0, 3], [1], [2]]),
        ),
        (
            json!({"kind": "leave_one_group_out"}),
            json!([[3], [2], [1], [0]]),
        ),
    ] {
        let folds = folds_of(&params(rule), &samples, &relations, None).unwrap();
        let held = folds.iter().map(|fold| &fold.validation);
        assert_eq!(json!(held.collect::<Vec<_>>()), expected);
    }
}

#[test]
fn a_class_with_fewer_members_than_folds_is_told() {
    let campaign = |n_splits: usize, groups: Value| {
        let (samples, relations) = rows(7, &groups);
        let classes = ["a", "a", "a", "b", "b", "b", "c"];
        let classes = samples.iter().map(ToString::to_string).zip(classes);
        let classes = json!(classes.collect::<BTreeMap<_, _>>());
        let rule = json!({"kind": "stratified_kfold", "n_splits": n_splits});
        let folds = folds_of(&params(rule.clone()), &samples, &relations, Some(&classes));
        let folds = folds.unwrap().into_iter().enumerate().map(|(index, fold)| {
            let ids = |rows: Vec<usize>| rows.into_iter().map(|row| samples[row].clone());
            json!({"fold_id": format!("f{index}"), "metadata": {},
                "train_sample_ids": ids(fold.train).collect::<Vec<_>>(),
                "validation_sample_ids": ids(fold.validation).collect::<Vec<_>>()})
        });
        let split = json!({"id": "split:rows", "controller_id": FOLD_RULES_CONTROLLER, "params": rule,
            "leakage_policy": {}, "fold_set": {"id": "split:rows", "sample_ids": samples,
                "folds": folds.collect::<Vec<_>>(), "sample_groups": relations.split_blocks().unwrap()}});
        let campaign = json!({"id": "campaign:rows", "leakage_policy": {}, "aggregation_policy": {},
            "split_invocation": split, "metadata": {SAMPLE_CLASSES: classes}});
        serde_json::from_value::<CampaignSpec>(campaign).unwrap()
    };
    let told = |n_splits, groups| fold_warning(&campaign(n_splits, groups)).unwrap();
    let text = told(3, Value::Null).unwrap();
    assert!(
        text.contains("makes 3 folds, and some classes have fewer samples"),
        "{text}"
    );
    assert!(text.ends_with(": `c` has 1"), "{text}");
    let text = told(2, json!([1, 1, 2, 3, 3, 4, 5])).unwrap();
    assert!(
        text.ends_with(": `c` has 1") && text.contains("fewer groups"),
        "{text}"
    );
    let own = |mut campaign: CampaignSpec| {
        campaign.split_invocation.as_mut().unwrap().params = params(json!({"kind": "kfold"}));
        fold_warning(&campaign).unwrap()
    };
    assert_eq!(own(campaign(3, Value::Null)), None);
}
