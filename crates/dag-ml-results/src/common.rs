//! Comparing models: what makes their scores comparable, and the lines that they have in common.
use std::collections::{BTreeMap, BTreeSet};

use crate::read::{Reader, Scans, Wanted};
use crate::store::RunStore;

/// The lines on which models are compared.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Common {
    /// Scans, or samples when the scans are joined.
    pub names: BTreeSet<String>,
    /// The places of the models that leave the comparison, with the reason.
    pub left_out: Vec<(usize, String)>,
}

/// Whether two runs have the same dataset. `None` when a file left out its identity.
pub fn same_dataset(a: &RunStore, b: &RunStore) -> Option<bool> {
    if a.run.id == b.run.id {
        return Some(true);
    }
    let known = [a, b].iter().all(|one| !one.run.dataset_id.is_empty());
    known.then(|| a.run.dataset_id == b.run.dataset_id)
}

/// Whether two models answer the same question: the same dataset, targets, unit and partition.
pub fn comparable(a: (&RunStore, &Wanted), b: (&RunStore, &Wanted)) -> Result<(), String> {
    let datasets = [a, b].map(|(store, _)| &store.run);
    let same = same_dataset(a.0, b.0);
    if same != Some(true) {
        return Err(match datasets.map(|run| &run.dataset) {
            [one, other] if one == other && same.is_none() => format!(
                "one of the files does not say which content its dataset `{one}` has: export it \
                 again with the part `identity`"
            ),
            [one, other] if one == other => {
                format!("the dataset `{one}` does not have the same content in the two runs")
            }
            [one, other] => format!("the models are of two datasets, `{one}` and `{other}`"),
        });
    }
    let [one, other] = [a, b].map(|(_, wanted)| wanted.partition);
    if one != other {
        return Err(format!("the scores are of `{one}` and of `{other}`"));
    }
    let [one, other] = [a, b].map(|(_, wanted)| match &wanted.scans {
        Scans::Apart => None,
        Scans::Joined(joining) => Some(&joining.by),
    });
    if one != other {
        return Err(
            "the models are not scored for the same unit: `score_on` gives them one".into(),
        );
    }
    let targets = |(store, wanted): (&RunStore, &Wanted)| {
        let shape = store.shape(wanted.model, wanted.output);
        let shape = shape.map_err(|missing| missing.to_string())?;
        let targets = shape.targets.iter();
        let targets = targets.map(|target| store.samples.targets[*target as usize].clone());
        Ok::<_, String>(targets.collect::<Vec<_>>())
    };
    let (one, other) = (targets(a)?, targets(b)?);
    if one != other {
        let names = [one, other].map(|targets| {
            let names = targets.into_iter().map(|target| target.name);
            names.collect::<Vec<_>>().join("`, `")
        });
        return Err(match &names {
            [one, other] if one == other => {
                format!("`{one}` does not have the same unit or the same classes in the two models")
            }
            [one, other] => format!("one model predicts `{one}` and the other one `{other}`"),
        });
    }
    Ok(())
}

/// The lines that the models have in common, for one target of their output or for any of them,
/// among those with a measured value. The caller compares [`comparable`] models. No prediction is
/// read.
///
/// The rule is the one of the choice of a run, [`dag_ml_core::common_rows`]: a model that leaves
/// too few lines in common leaves the comparison. One whose cross-validation is not complete
/// leaves it too.
pub fn common_rows(models: &[(&RunStore, &Wanted)], target: Option<u32>) -> Common {
    // A name gets one number over all the stores, so that no text is compared for each model.
    let mut numbers = BTreeMap::<String, u32>::new();
    let mut readers = Vec::<(&RunStore, &Scans, Result<(Reader<'_>, Vec<u32>), String>)>::new();
    let mut sets = Vec::<Vec<u32>>::new();
    let mut set_of = Vec::with_capacity(models.len());
    let mut common = Common::default();
    for (place, (store, wanted)) in models.iter().enumerate() {
        let known = readers
            .iter()
            .position(|(other, scans, _)| std::ptr::eq(*other, *store) && **scans == wanted.scans);
        let at = known.unwrap_or_else(|| {
            let reader = store.reader(&wanted.scans).map(|reader| {
                let numbered = (0..reader.len() as u32).map(|line| {
                    let next = numbers.len() as u32;
                    *numbers.entry(reader.name(line).into()).or_insert(next)
                });
                let numbered = numbered.collect();
                (reader, numbered)
            });
            let reader = reader.map_err(|missing| missing.to_string());
            readers.push((*store, &wanted.scans, reader));
            readers.len() - 1
        });
        let covered = match &readers[at].2 {
            Ok((reader, numbered)) => reader.covered(wanted, target).map(|mut lines| {
                lines
                    .iter_mut()
                    .for_each(|line| *line = numbered[*line as usize]);
                lines.sort_unstable();
                lines
            }),
            Err(why) => Err(why.clone()),
        };
        match covered {
            Ok(lines) => {
                // Most models predict the same lines.
                let same = sets.iter().position(|set| *set == lines);
                set_of.push((place, same.unwrap_or(sets.len())));
                if same.is_none() {
                    sets.push(lines);
                }
            }
            Err(why) => common.left_out.push((place, why)),
        }
    }
    let sets = sets.into_iter().map(BTreeSet::from_iter);
    let sets = sets.collect::<Vec<BTreeSet<u32>>>();
    let rows = match dag_ml_core::common_rows(&sets) {
        None => sets.first().cloned().unwrap_or_default(),
        Some(found) => {
            let compared = sets.iter().enumerate();
            let compared = compared.filter(|(set, _)| !found.left_out.contains(set));
            let all = compared
                .flat_map(|(_, lines)| lines)
                .collect::<BTreeSet<_>>();
            for (place, set) in set_of {
                if found.left_out.contains(&set) {
                    let missing = all.iter().filter(|line| !sets[set].contains(line)).count();
                    let why = dag_ml_core::not_compared(missing, "models");
                    common.left_out.push((place, why));
                }
            }
            common.left_out.sort_by_key(|(place, _)| *place);
            found.rows
        }
    };
    let names = numbers
        .into_iter()
        .filter(|(_, number)| rows.contains(number));
    common.names = names.map(|(name, _)| name).collect();
    common
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read::synthetic::{regression, Maker};
    use crate::store::{FitState, Partition, Predictor};

    fn cv(model: u32) -> Wanted {
        Wanted {
            model,
            ..Wanted::default()
        }
    }

    fn names(common: &Common) -> Vec<&str> {
        common.names.iter().map(String::as_str).collect()
    }

    #[test]
    fn models_are_compared_on_the_rows_that_all_of_them_predict() {
        let mut store = regression(&[1.0, 2.0, 3.0, 4.0]);
        let fold = store.add_fold(0, &[0, 1, 2, 3]);
        for rows in [&[0, 1, 2, 3][..], &[1, 2, 3], &[3]] {
            let model = store.add_model();
            let values = vec![0.0; rows.len()];
            store.predict(model, Partition::Cv, Predictor::Fold(fold), rows, &values);
        }
        let wanted = [cv(0), cv(1), cv(2)];
        let models = wanted.iter().map(|wanted| (&store, wanted));
        let models = models.collect::<Vec<_>>();
        let common = common_rows(&models, None);
        // The third model has one of the four rows: it leaves.
        assert_eq!(names(&common), ["r1", "r2", "r3"]);
        assert_eq!(common.left_out.len(), 1);
        assert_eq!(common.left_out[0].0, 2);
        assert!(common.left_out[0].1.contains("3 rows"));
        // The same rows: all of them count.
        assert_eq!(names(&common_rows(&models[1..2], None)).len(), 3);
        assert_eq!(common_rows(&[], None), Common::default());
    }

    #[test]
    fn each_target_has_its_own_rows_in_common() {
        // The second target of the first row is hidden.
        let mut store = regression(&[1.0, 10.0, 2.0, 20.0]);
        store.several_targets(2);
        store.samples.mask = Some(vec![true, false, true, true].into());
        let fold = store.add_fold(0, &[0, 1]);
        for _ in 0..2 {
            let model = store.add_model();
            store.predict(
                model,
                Partition::Cv,
                Predictor::Fold(fold),
                &[0, 1],
                &[0.0; 4],
            );
        }
        let wanted = [cv(0), cv(1)];
        let models = [(&store, &wanted[0]), (&store, &wanted[1])];
        assert_eq!(names(&common_rows(&models, Some(0))), ["r0", "r1"]);
        assert_eq!(names(&common_rows(&models, Some(1))), ["r1"]);
        assert_eq!(names(&common_rows(&models, None)), ["r0", "r1"]);
    }

    #[test]
    fn a_model_that_misses_a_fold_leaves_with_its_reason() {
        let mut store = regression(&[1.0, 2.0]);
        let folds = [store.add_fold(0, &[0]), store.add_fold(0, &[1])];
        for _ in 0..2 {
            let model = store.add_model();
            store.predict(
                model,
                Partition::Cv,
                Predictor::Fold(folds[0]),
                &[0],
                &[0.0],
            );
        }
        store.predict(0, Partition::Cv, Predictor::Fold(folds[1]), &[1], &[0.0]);
        store.fitted(1, Some(folds[1])).state = FitState::Failed("no convergence".into());
        let wanted = [cv(0), cv(1)];
        let common = common_rows(&[(&store, &wanted[0]), (&store, &wanted[1])], None);
        assert_eq!(names(&common), ["r0", "r1"]);
        let why = "the fold `fold1` failed: no convergence";
        assert_eq!(common.left_out, [(1, why.to_string())]);
    }

    #[test]
    fn two_runs_share_the_names_of_their_rows() {
        let mut store = regression(&[1.0, 2.0, 3.0]);
        let fold = store.add_fold(0, &[0, 1, 2]);
        let model = store.add_model();
        store.predict(
            model,
            Partition::Cv,
            Predictor::Fold(fold),
            &[0, 1, 2],
            &[0.0; 3],
        );
        // The other run has the rows in another order, and does not predict `r0`.
        let mut other = regression(&[3.0, 2.0, 1.0]);
        other.samples.names = ["r2", "r1", "r0"].map(String::from).into();
        let fold = other.add_fold(0, &[0, 1]);
        let model = other.add_model();
        other.predict(
            model,
            Partition::Cv,
            Predictor::Fold(fold),
            &[0, 1],
            &[0.0; 2],
        );
        let common = common_rows(&[(&store, &cv(0)), (&other, &cv(0))], None);
        assert_eq!(names(&common), ["r1", "r2"]);
    }

    #[test]
    fn models_of_other_data_targets_units_or_partitions_do_not_compare() {
        let mut store = regression(&[1.0, 2.0]);
        store.run.dataset_id = "one".into();
        store.add_model();
        let mut other = store.clone();
        let wanted = cv(0);
        let check = |other: &RunStore, asked: &Wanted| {
            comparable((&store, &wanted), (other, asked)).unwrap_err()
        };
        assert_eq!(comparable((&store, &wanted), (&other, &wanted)), Ok(()));
        let test = Wanted {
            partition: Partition::Test,
            ..cv(0)
        };
        assert_eq!(check(&other, &test), "the scores are of `cv` and of `test`");
        let joined = Wanted {
            scans: store.scans(crate::store::Unit::Sample),
            ..cv(0)
        };
        assert!(check(&other, &joined).contains("unit"));
        other.samples.targets[0].name = "fat".into();
        assert!(check(&other, &wanted).contains("`fat`"));
        other.run.id = "other run".into();
        other.run.dataset_id = "another".into();
        assert!(check(&other, &wanted).contains("does not have the same content"));
        // Two files without the identity of their dataset can be about two datasets of one name.
        for id in ["", "another"] {
            other.run.dataset_id = id.into();
            let mut file = store.clone();
            file.run.dataset_id.clear();
            let found = comparable((&file, &wanted), (&other, &wanted)).unwrap_err();
            assert!(found.contains("`identity`"), "{found}");
        }
    }
}
