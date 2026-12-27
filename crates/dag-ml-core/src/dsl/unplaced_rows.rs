//! The rows of a dataset that take no part in a run: those that no branch by metadata takes,
//! without a value in its column or of a group without a branch, and those that a splitter
//! cannot place because their target is unknown. The host counts them.

use super::*;
use crate::observability::collect_compat_dsl_warnings;

/// A branch by metadata of a recipe.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct MetadataBranch {
    pub column: String,
    /// The branch of each value that the recipe names. Without names, each value of the
    /// training rows has a branch.
    named: Option<BTreeMap<String, usize>>,
    /// The training rows that a branch needs.
    least: usize,
}

impl MetadataBranch {
    /// Why no branch takes a row with this cell. `trained` counts the training rows of each value.
    pub fn leaves_out(
        &self,
        cell: &serde_json::Value,
        trained: &BTreeMap<String, usize>,
    ) -> Option<String> {
        let column = &self.column;
        let Some(group) = cell.cell_text() else {
            return Some(format!("without a `{column}`"));
        };
        let rows = |value: &String| trained.get(value).copied().unwrap_or_default();
        let (rows, joined) = match &self.named {
            None => (rows(&group), false),
            Some(named) => match named.get(&group) {
                None => {
                    return Some(format!("of the `{column}` `{group}`, which has no branch"));
                }
                Some(branch) => {
                    let values = named.iter().filter(|(_, other)| *other == branch);
                    let counts = values.map(|(value, _)| rows(value)).collect::<Vec<_>>();
                    (counts.iter().sum(), counts.len() > 1)
                }
            },
        };
        let reason = match rows {
            0 if joined => "whose group no training row has".to_string(),
            0 => "which no training row has".to_string(),
            rows if rows < self.least => format!(
                "whose group has {rows} training rows, and `{MIN_SAMPLES}` asks for {}",
                self.least
            ),
            _ => return None,
        };
        Some(format!("of the `{column}` `{group}`, {reason}"))
    }
}

/// The reason of each row that takes no part in a run, by sample ID.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct UnplacedRows {
    /// They train and validate nothing.
    pub training: BTreeMap<String, String>,
    /// They have no prediction, and the test scores leave them out.
    pub test: BTreeMap<String, String>,
}

impl DslDatasetRows<'_> {
    /// The training rows without a value for a target, with the reason. Without folds, a fit
    /// leaves out a row without any target by itself, but a model of several targets needs all
    /// of them.
    fn unmeasured(&self, folds: bool) -> impl Iterator<Item = (String, String)> + '_ {
        let rows = self.ids.iter().zip(&self.targets).enumerate();
        let rows = rows.filter(move |(row, (_, (known, all)))| {
            self.trains(*row) && known < all && (folds || *all > 1)
        });
        rows.map(|(_, (id, (known, _)))| {
            let reason = match known {
                0 => "without a target",
                _ => "without a value for one of the targets",
            };
            (id.to_string(), reason.to_string())
        })
    }
}

/// Whether `key` has a value somewhere in the recipe.
fn has(dsl: &serde_json::Value, key: &str) -> bool {
    match dsl {
        serde_json::Value::Object(fields) => fields.iter().any(|(name, value)| match name == key {
            true => !value.is_null(),
            false => has(value, key),
        }),
        serde_json::Value::Array(items) => items.iter().any(|item| has(item, key)),
        _ => false,
    }
}

impl DslTrainingRecipe {
    /// The rows that this recipe leaves out. `metadata` gives the cells of a column.
    pub fn unplaced_rows<'a>(
        &self,
        rows: &DslDatasetRows<'a>,
        metadata: &dyn Fn(&str) -> Option<&'a [serde_json::Value]>,
    ) -> Result<UnplacedRows> {
        let dsl = serde_json::to_value(&self.dsl)?;
        // A fold validates the rows that a splitter puts in it.
        let folds = has(&dsl, "split") || has(&dsl, "split_invocation");
        let mut found = UnplacedRows::default();
        found.training.extend(rows.unmeasured(folds));
        if !has(&dsl, "by_metadata") {
            return Ok(found);
        }
        // The compiler refuses a recipe that cannot be read, and names the step.
        for branch in self.metadata_branches().into_iter().flatten() {
            let Some(cells) = metadata(&branch.column) else {
                continue;
            };
            let cells = cells.iter().enumerate();
            let trained = cells.clone().filter(|(row, _)| rows.trains(*row));
            let mut counts = BTreeMap::new();
            for value in trained.filter_map(|(_, cell)| cell.cell_text()) {
                *counts.entry(value).or_insert(0) += 1;
            }
            for (id, (row, cell)) in rows.ids.iter().zip(cells) {
                let list = match (rows.trains(row), rows.partitions.get(row)) {
                    (true, _) => &mut found.training,
                    (_, Some(&"test")) => &mut found.test,
                    _ => continue,
                };
                if let Some(reason) = branch.leaves_out(cell, &counts) {
                    list.entry(id.to_string()).or_insert(reason);
                }
            }
        }
        Ok(found)
    }

    /// The branches by metadata of every pipeline of the expansion.
    pub fn metadata_branches(&self) -> Result<BTreeSet<MetadataBranch>> {
        let recipe = &self.clone().with_searched_steps()?;
        let mut found = BTreeSet::new();
        for variant in training_request::expand(recipe)?.variants {
            let bytes = serde_json::to_vec(&variant.value)?;
            let (spec, _) =
                collect_compat_dsl_warnings(|| parse_pipeline_dsl_json_in_written_order(&bytes));
            collect(&spec?.steps, &mut found);
        }
        Ok(found)
    }
}

fn collect(steps: &[PipelineDslStep], found: &mut BTreeSet<MetadataBranch>) {
    for step in steps {
        let step = match step {
            PipelineDslStep::Sequential(step) => {
                collect(&step.steps, found);
                continue;
            }
            PipelineDslStep::Branch(step) => step,
            _ => continue,
        };
        for branch in &step.branches {
            collect(&branch.steps, found);
        }
        if step.mode != PipelineDslBranchMode::ByMetadata {
            continue;
        }
        let least = step.metadata.get(MIN_SAMPLES);
        let least = least.and_then(serde_json::Value::as_u64).unwrap_or(1) as usize;
        if is_auto_separation_branch(step) {
            let column = step.selector.as_ref().and_then(selector_metadata_key);
            found.extend(column.map(|column| MetadataBranch {
                column,
                named: None,
                least,
            }));
            continue;
        }
        let groups = step.branches.iter();
        let groups = groups.filter_map(|branch| metadata_group(step, branch));
        let (columns, named): (Vec<_>, Vec<_>) = groups.unzip();
        let named = named.into_iter().enumerate();
        let named = named.flat_map(|(at, values)| values.into_iter().map(move |value| (value, at)));
        let named = named.collect();
        found.extend(columns.into_iter().next().map(|column| MetadataBranch {
            column,
            named: Some(named),
            least,
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// One target is left to the fit when there are no folds. Several targets need whole rows.
    #[test]
    fn the_rows_without_all_their_targets_are_named() {
        let of = |targets: [(usize, usize); 4], folds| {
            let rows = DslDatasetRows {
                ids: vec!["a", "b", "c", "d"],
                partitions: vec!["train", "train", "train", "test"],
                targets: targets.into(),
                ..DslDatasetRows::default()
            };
            let ids = rows.unmeasured(folds).map(|(id, _)| id);
            ids.collect::<Vec<_>>()
        };
        let one = [(1, 1), (0, 1), (1, 1), (0, 1)];
        let two = [(2, 2), (1, 2), (0, 2), (1, 2)];
        assert_eq!(of(one, true), ["b"]);
        assert!(of(one, false).is_empty());
        assert_eq!(of(two, true), ["b", "c"]);
        assert_eq!(of(two, false), ["b", "c"]);
    }

    #[test]
    fn a_row_without_a_branch_is_left_out_with_its_reason() {
        let of = |branch: serde_json::Value| {
            let recipe = json!({"schema": DSL_TRAINING_RECIPE_SCHEMA, "dsl": {"pipeline": [
                {"branch": branch},
                {"merge": "features"},
                {"model": "lib.Ridge"}
            ]}});
            let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
            let branches = recipe.metadata_branches().unwrap();
            let [branch] = Vec::from_iter(branches).try_into().unwrap();
            assert_eq!(branch.column, "site");
            let trained = BTreeMap::from([("A".to_string(), 5), ("3".to_string(), 2)]);
            let cells = [json!("A"), json!(3), json!(3.0), json!("C"), json!(null)];
            cells.map(|cell| branch.leaves_out(&cell, &trained))
        };
        let reasons = |steps| of(json!({"by_metadata": "site", "steps": steps}));
        let without = Some("without a `site`".to_string());
        let unknown = Some("of the `site` `C`, which no training row has".to_string());
        let every = reasons(json!(["lib.Scaler"]));
        assert_eq!(every, [None, None, None, unknown, without.clone()]);
        let unnamed = |group: &str| Some(format!("of the `site` `{group}`, which has no branch"));
        let named = reasons(json!({"A": ["lib.Scaler"]}));
        assert_eq!(
            named,
            [
                None,
                unnamed("3"),
                unnamed("3"),
                unnamed("C"),
                without.clone()
            ]
        );
        // `C` goes with `A`, whose rows train the branch of both.
        let values = json!({"north": ["A", "C"], "south": 3});
        let grouped = json!({"by_metadata": "site", "values": values, "steps": ["lib.Scaler"], "min_samples": 3});
        let small =
            "of the `site` `3`, whose group has 2 training rows, and `min_samples` asks for 3";
        let small = Some(small.to_string());
        assert_eq!(of(grouped), [None, small.clone(), small, None, without]);
    }
}
