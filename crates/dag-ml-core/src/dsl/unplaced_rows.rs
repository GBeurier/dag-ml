//! The rows that no branch by metadata takes: those without a value in its column, and those
//! of a group without a branch. They take no part in the run, and the host counts them.

use super::*;
use crate::observability::collect_compat_dsl_warnings;

/// A branch by metadata of a recipe.
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct MetadataBranch {
    pub column: String,
    /// The groups that the recipe names. Without names, each group of the training rows has
    /// a branch.
    named: Option<BTreeSet<String>>,
}

impl MetadataBranch {
    /// Why no branch takes a row with this cell. `trained` has the groups of the training rows.
    pub fn leaves_out(
        &self,
        cell: &serde_json::Value,
        trained: &BTreeSet<String>,
    ) -> Option<String> {
        let column = &self.column;
        let Some(group) = cell.cell_text() else {
            return Some(format!("without a `{column}`"));
        };
        let reason = match &self.named {
            Some(named) if !named.contains(&group) => "which has no branch",
            _ if !trained.contains(&group) => "which no training row has",
            _ => return None,
        };
        Some(format!("of the `{column}` `{group}`, {reason}"))
    }
}

impl DslTrainingRecipe {
    /// The branches by metadata of every pipeline of the expansion.
    pub fn metadata_branches(&self) -> Result<BTreeSet<MetadataBranch>> {
        let with_steps = self.with_searched_steps()?;
        let recipe = with_steps.as_ref().unwrap_or(self);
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
        if is_auto_separation_branch(step) {
            let column = step.selector.as_ref().and_then(selector_metadata_key);
            found.extend(column.map(|column| MetadataBranch {
                column,
                named: None,
            }));
            continue;
        }
        let groups = step.branches.iter();
        let groups = groups.filter_map(|branch| metadata_group(step, branch));
        let (columns, named): (Vec<_>, BTreeSet<_>) = groups.unzip();
        found.extend(columns.into_iter().next().map(|column| MetadataBranch {
            column,
            named: Some(named),
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_row_without_a_branch_is_left_out_with_its_reason() {
        let reasons = |steps: serde_json::Value| {
            let recipe = json!({"schema": DSL_TRAINING_RECIPE_SCHEMA, "dsl": {"pipeline": [
                {"branch": {"by_metadata": "site", "steps": steps}},
                {"merge": "features"},
                {"model": "lib.Ridge"}
            ]}});
            let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
            let branches = recipe.metadata_branches().unwrap();
            let [branch] = Vec::from_iter(branches).try_into().unwrap();
            assert_eq!(branch.column, "site");
            let trained = BTreeSet::from(["A".to_string(), "3".to_string()]);
            let cells = [json!("A"), json!(3), json!(3.0), json!("C"), json!(null)];
            cells.map(|cell| branch.leaves_out(&cell, &trained))
        };
        let without = Some("without a `site`".to_string());
        let unknown = Some("of the `site` `C`, which no training row has".to_string());
        let every = reasons(json!(["lib.Scaler"]));
        assert_eq!(every, [None, None, None, unknown, without.clone()]);
        let unnamed = |group: &str| Some(format!("of the `site` `{group}`, which has no branch"));
        let named = reasons(json!({"A": ["lib.Scaler"]}));
        assert_eq!(
            named,
            [None, unnamed("3"), unnamed("3"), unnamed("C"), without]
        );
    }
}
