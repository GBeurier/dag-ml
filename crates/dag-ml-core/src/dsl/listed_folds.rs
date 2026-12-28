//! A `split` that lists its folds, or that names a file with them, which the host reads. The
//! folds are numbers of rows of the dataset, counted from 0, and name its training rows.
use super::*;
use crate::fold::FoldAssignment;
use crate::ids::{FoldId, SampleId};
use crate::template::TemplateValue;

/// A list of folds is a splitter when it stands alone as a step. Leave operator parameters alone.
pub(super) fn read_steps<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> std::result::Result<TemplateValue, D::Error> {
    let mut dsl = TemplateValue::deserialize(input)?;
    for step in super::tuning_steps::steps_mut(&mut dsl)
        .into_iter()
        .flatten()
    {
        if matches!(step, TemplateValue::Object(fields) if fields.len() == 1 && fields.contains_key("folds"))
        {
            let folds = std::mem::replace(step, TemplateValue::Null);
            *step = TemplateValue::Object([("split".into(), folds)].into());
        }
    }
    Ok(dsl)
}

/// The training and validation rows of each fold.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DslListedFolds(pub Vec<(Vec<i64>, Vec<i64>)>);

/// One fold of `{"split": {"folds": [...]}}`, as the JSON fold file writes it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ListedFold {
    train: Vec<i64>,
    val: Vec<i64>,
}

impl DslListedFolds {
    /// The folds that the splitter step of a recipe lists itself.
    pub fn of_step(step: &serde_json::Value) -> std::result::Result<Option<Self>, String> {
        let Some(folds) = step["split"].get("folds") else {
            return Ok(None);
        };
        let folds = Vec::<ListedFold>::deserialize(folds);
        let folds = folds.map_err(|e| format!("the `folds` of `split`: {e}"))?;
        let folds = folds.into_iter().map(|one| (one.train, one.val));
        Ok(Some(Self(folds.collect())))
    }

    /// Leave out a few numbers that are no training row, as those of samples that were removed
    /// since the folds were written: at most one in ten of the numbers. More are refused, because
    /// these folds are then those of other data. The answer is a warning.
    pub fn keep_known_rows(
        &mut self,
        rows: &DslDatasetRows<'_>,
    ) -> std::result::Result<Option<String>, String> {
        let rows = training_rows(rows);
        let named = self.0.iter();
        let named = named.flat_map(|(train, held)| train.iter().chain(held));
        let named = named.copied().collect::<BTreeSet<_>>();
        let unknown = named.iter().filter(|row| !rows.contains_key(row));
        let unknown = unknown.collect::<Vec<_>>();
        if unknown.is_empty() {
            return Ok(None);
        }
        let first = unknown.iter().take(5).map(|row| row.to_string());
        let first = first.collect::<Vec<_>>().join(", ");
        let more = if unknown.len() > 5 { ", ..." } else { "" };
        let text = format!(
            "the folds of the recipe name {} of {} rows that are not training rows of the dataset: {first}{more}. A row has its number in the dataset, counted from 0, and the dataset has {} training rows",
            unknown.len(),
            named.len(),
            rows.len()
        );
        if unknown.len() * 10 > named.len() {
            return Err(text);
        }
        for part in self.0.iter_mut().flat_map(|(train, held)| [train, held]) {
            part.retain(|row| rows.contains_key(row));
        }
        Ok(Some(format!("{text}. The run leaves them out")))
    }

    /// The folds by sample ID. A row that is not in `trained`, for example without a target,
    /// stays out.
    pub fn named(
        &self,
        rows: &DslDatasetRows<'_>,
        trained: Option<&BTreeSet<&str>>,
    ) -> Result<Vec<FoldAssignment>> {
        let rows = training_rows(rows);
        let named = |numbers: &[i64]| {
            let found = numbers.iter().filter_map(|row| rows.get(row).copied());
            let found = found.filter(|id| trained.is_none_or(|trained| trained.contains(id)));
            found.map(SampleId::new).collect::<Result<Vec<_>>>()
        };
        let folds = self.0.iter().enumerate().map(|(fold, (train, held))| {
            Ok(FoldAssignment {
                fold_id: FoldId::new(format!("fold{fold}"))?,
                train_sample_ids: named(train)?,
                validation_sample_ids: named(held)?,
                metadata: BTreeMap::new(),
            })
        });
        folds.collect()
    }
}

/// The names of the training rows, by their number in the dataset.
fn training_rows<'a>(rows: &DslDatasetRows<'a>) -> BTreeMap<i64, &'a str> {
    let named = (0..).zip(rows.ids.iter().zip(&rows.partitions));
    let named = named.filter(|(_, (_, part))| **part == "train");
    named.map(|(row, (id, _))| (row, *id)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rows() -> DslDatasetRows<'static> {
        let ids = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"];
        let mut partitions = vec!["train"; 12];
        partitions[11] = "test";
        DslDatasetRows {
            ids: ids.into(),
            partitions,
            ..DslDatasetRows::default()
        }
    }

    #[test]
    fn the_folds_of_a_step_name_the_training_rows_by_their_number() {
        let step = json!({"split": {"folds": [{"train": [0, 1, 2], "val": [3]}]}});
        let folds = DslListedFolds::of_step(&step).unwrap().unwrap();
        let trained = BTreeSet::from(["a", "c", "d"]);
        let named = folds.named(&rows(), Some(&trained)).unwrap();
        assert_eq!(named.len(), 1);
        assert_eq!(named[0].fold_id.as_str(), "fold0");
        assert_eq!(json!(named[0].train_sample_ids), json!(["a", "c"]));
        assert_eq!(json!(named[0].validation_sample_ids), json!(["d"]));
        let file = json!({"split": "folds.csv"});
        assert_eq!(DslListedFolds::of_step(&file).unwrap(), None);
        let wrong = json!({"split": {"folds": [{"train": [0]}]}});
        assert!(DslListedFolds::of_step(&wrong).is_err());
    }

    #[test]
    fn bare_listed_folds_are_a_split_only_as_a_step() {
        let bare = json!({"folds":[{"train":[0,1],"val":[2,3]}]});
        let model = json!({"model":{"class":"regressor","params":bare}});
        let recipe = |step| {
            DslTrainingRecipe::from_json(&json!({"schema":"recipe","dsl":[step,model]}).to_string())
                .unwrap()
        };
        let short = recipe(bare.clone());
        assert_eq!(short, recipe(json!({"split":bare})));
        let split = short.host_needs().unwrap().split.unwrap();
        assert_eq!(
            DslListedFolds::of_step(&split).unwrap().unwrap().0,
            vec![(vec![0, 1], vec![2, 3])]
        );
        assert_eq!(serde_json::to_value(short.dsl).unwrap()[1], model);
    }

    #[test]
    fn one_unknown_row_in_ten_stays_out_and_more_are_refused() {
        let mut folds = DslListedFolds(vec![((0..9).collect(), vec![11])]);
        let told = folds.keep_known_rows(&rows()).unwrap().unwrap();
        assert!(
            told.starts_with("the folds of the recipe name 1 of 10 rows"),
            "{told}"
        );
        assert!(folds.0[0].1.is_empty());
        let mut others = DslListedFolds(vec![(vec![0, 1], vec![40])]);
        let refused = others.keep_known_rows(&rows()).unwrap_err();
        assert!(refused.contains(": 40. A row has its number"), "{refused}");
    }
}
