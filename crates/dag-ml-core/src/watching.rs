//! The rows of one fit that watch its training, for a model that stops when it learns no
//! more. They are training rows: a run never gives the rows that it scores.

use std::collections::BTreeMap;

use serde_json::Value;

use crate::error::{DagMlError, Result};
use crate::generation::python_random::PythonRandom;
use crate::relation::joined_blocks;

/// The parameters of a model that ask for these rows.
pub const VALIDATION_SPLIT_PARAM: &str = "validation_split";
pub const PATIENCE_PARAM: &str = "patience";
/// The part of the rows when `patience` comes alone.
const WATCHED: f64 = 0.2;

/// The part of the rows of a fit that watches its training, or None when all of them train
/// the model. `default` is the part of a model that is watched when nobody asks.
pub fn watching_share(
    params: &BTreeMap<String, Value>,
    default: Option<f64>,
) -> Result<Option<f64>> {
    let refuse = |detail: &str| Err(DagMlError::RuntimeValidation(detail.into()));
    let asked = |name: &str| params.get(name).filter(|value| !value.is_null());
    let patient = asked(PATIENCE_PARAM).is_some();
    let share = match asked(VALIDATION_SPLIT_PARAM) {
        Some(share) => share.as_f64().filter(|share| (0.0..1.0).contains(share)),
        None => default.or(Some(if patient { WATCHED } else { 0.0 })),
    };
    match share {
        None => refuse("`validation_split` is a part of the training rows, from 0 to less than 1"),
        Some(share) if share > 0.0 => Ok(Some(share)),
        Some(_) if patient => refuse(
            "`patience` needs rows that watch the training: write a `validation_split` above 0, or remove `patience`",
        ),
        Some(_) => Ok(None),
    }
}

/// The positions of the rows that watch a training, drawn with `seed`. `labels` holds, for
/// each row, its sample, its origin and its group: rows that share one are on the same side.
/// With `classes`, each class has this share of its rows, and both sides when it can.
pub fn watching_rows(
    share: f64,
    labels: &[Vec<(&str, &str)>],
    classes: Option<&[i64]>,
    seed: u32,
) -> Result<Vec<usize>> {
    let of_rows = labels.iter().map(|row| row.iter().copied());
    let blocks = joined_blocks(of_rows);
    // The class of a block is the one of its first row.
    let mut strata = BTreeMap::<usize, i64>::new();
    for (row, block) in blocks.iter().enumerate() {
        let class = classes.map_or(0, |classes| classes[row]);
        strata.entry(*block).or_insert(class);
    }
    if strata.len() < 2 {
        return Err(DagMlError::RuntimeValidation(
            "the training rows are one sample or one group, so none of them can watch the training: remove `validation_split` and `patience`".into(),
        ));
    }
    let order = strata.keys().copied().collect::<Vec<_>>();
    let drawn = PythonRandom::numpy_permutation(seed, order.len());
    let drawn = drawn.into_iter().map(|at| order[at]).collect::<Vec<_>>();
    let mut held = Vec::new();
    let mut of_classes = BTreeMap::<i64, Vec<usize>>::new();
    for block in &drawn {
        of_classes.entry(strata[block]).or_default().push(*block);
    }
    for members in of_classes.values().filter(|members| members.len() > 1) {
        let count = (share * members.len() as f64).round() as usize;
        held.extend(&members[..count.clamp(1, members.len() - 1)]);
    }
    // Every class has one block: any of them can watch.
    if held.is_empty() {
        held.push(drawn[0]);
    }
    let rows = blocks.iter().enumerate();
    Ok(rows
        .filter(|(_, block)| held.contains(block))
        .map(|(row, _)| row)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn share(params: Value, default: Option<f64>) -> std::result::Result<Option<f64>, String> {
        let params = serde_json::from_value(params).unwrap();
        watching_share(&params, default).map_err(|error| error.to_string())
    }

    #[test]
    fn the_parameters_of_the_model_give_the_share() {
        assert_eq!(share(json!({}), None), Ok(None));
        assert_eq!(share(json!({}), Some(0.2)), Ok(Some(0.2)));
        assert_eq!(share(json!({"validation_split": 0}), Some(0.2)), Ok(None));
        assert_eq!(share(json!({"validation_split": 0.3}), None), Ok(Some(0.3)));
        assert_eq!(share(json!({"patience": 5}), None), Ok(Some(0.2)));
        assert_eq!(share(json!({"patience": null}), None), Ok(None));
        let both = json!({"patience": 5, "validation_split": 0});
        assert!(share(both, None)
            .unwrap_err()
            .contains("`patience` needs rows"));
        for wrong in [json!(1.0), json!(-0.1), json!("half")] {
            let error = share(json!({"validation_split": wrong}), None).unwrap_err();
            assert!(error.contains("from 0 to less than 1"), "{error}");
        }
    }

    #[test]
    fn rows_of_one_sample_or_group_are_on_the_same_side() {
        let samples = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"];
        let groups = ["x", "x", "x", "x", "y", "y", "y", "y", "z", "z"];
        let labels = samples.iter().zip(groups);
        let labels = labels.map(|(sample, group)| vec![("sample", *sample), ("group", group)]);
        let labels = labels.collect::<Vec<_>>();
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..20 {
            let watch = watching_rows(0.3, &labels, None, seed).unwrap();
            assert_eq!(watch, watching_rows(0.3, &labels, None, seed).unwrap());
            let held = watch.iter().map(|row| groups[*row]);
            let held = held.collect::<std::collections::BTreeSet<_>>();
            assert_eq!(held.len(), 1);
            let whole = (0..10).filter(|row| held.contains(groups[*row]));
            assert_eq!(watch, whole.collect::<Vec<_>>());
            seen.extend(held);
        }
        assert_eq!(seen.len(), 3, "the seed chooses the group");
        let one = vec![vec![("group", "x")]; 4];
        let error = watching_rows(0.3, &one, None, 0).unwrap_err().to_string();
        assert!(error.contains("one sample or one group"), "{error}");
    }

    #[test]
    fn each_class_is_on_both_sides() {
        let names = (0..24).map(|row| row.to_string()).collect::<Vec<_>>();
        let labels = names.iter().map(|name| vec![("sample", name.as_str())]);
        let labels = labels.collect::<Vec<_>>();
        // 16 rows of class 0, 6 of class 1, 2 of class 2.
        let classes = (0..24).map(|row| i64::from(row > 15) + i64::from(row > 21));
        let classes = classes.collect::<Vec<_>>();
        for seed in 0..20 {
            let watch = watching_rows(0.25, &labels, Some(&classes), seed).unwrap();
            let count = |class| watch.iter().filter(|row| classes[**row] == class).count();
            assert_eq!([count(0), count(1), count(2)], [4, 2, 1]);
            assert_eq!(watching_rows(0.2, &labels, None, seed).unwrap().len(), 5);
        }
        let alone = (0..24).collect::<Vec<_>>();
        assert_eq!(
            watching_rows(0.2, &labels, Some(&alone), 1).unwrap().len(),
            1
        );
    }
}
