//! The rows that validate, when the dataset and the recipe can both say it: the splitter of
//! the recipe comes first, then the rows that the dataset keeps for the validation, then the
//! folds that it declares.
use super::*;

const SPLITTER: &str = "the splitter of the recipe";

/// What a dataset declares for the validation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DeclaredValidation {
    /// The number of its folds.
    pub folds: usize,
    /// The number of rows that it keeps for the validation.
    pub rows: usize,
    /// The number of its test rows.
    pub test_rows: usize,
}

/// What a run makes of the rows that a dataset keeps for the validation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ValidationRows {
    /// Training rows that the only fold validates. The final model does not learn from them:
    /// see `refit_scope` of [`TrainingDataFacts`].
    Holdout,
    /// Test rows, because the dataset has none.
    Test,
    /// They take no part in the run.
    Unused,
}

/// How a run reads a [`DeclaredValidation`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ValidationChoice {
    /// Whether the folds of the dataset are the folds of the run.
    pub uses_folds: bool,
    pub rows: ValidationRows,
    /// What the run does not use, for the user.
    pub warnings: Vec<String>,
}

impl DslHostNeeds {
    /// What the run of this recipe makes of the validation that a dataset declares.
    pub fn validation(&self, declared: DeclaredValidation) -> ValidationChoice {
        let DeclaredValidation {
            folds,
            rows,
            test_rows,
        } = declared;
        let mut warnings = Vec::new();
        let kept = match (self.splits, test_rows) {
            (false, _) => ValidationRows::Holdout,
            (true, 0) => ValidationRows::Test,
            (true, _) => ValidationRows::Unused,
        };
        if rows > 0 && kept == ValidationRows::Unused {
            warnings.push(format!("The {rows} rows that the dataset keeps for the validation (partition `val`) are not used: {SPLITTER} decides."));
        }
        if rows > 0 && kept == ValidationRows::Test {
            warnings.push(format!("The {rows} rows that the dataset keeps for the validation (partition `val`) are the test rows of the run: {SPLITTER} makes the validation, and the dataset has no test rows."));
        }
        let winner = match self.splits {
            true => Some(SPLITTER),
            false => (rows > 0).then_some("the partition `val` of the dataset"),
        };
        warnings.extend(winner.and_then(|winner| unused_folds(folds, winner)));
        ValidationChoice {
            uses_folds: winner.is_none(),
            rows: kept,
            warnings,
        }
    }
}

/// The warning for the folds of the data under a splitter.
pub(super) fn folds_under_a_splitter(folds: usize) -> Option<String> {
    unused_folds(folds, SPLITTER)
}

fn unused_folds(folds: usize, winner: &str) -> Option<String> {
    (folds > 0).then(|| format!("The {folds} folds of the dataset are not used: {winner} decides."))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_splitter_comes_before_the_validation_rows_and_these_before_the_folds() {
        use ValidationRows::{Holdout, Test, Unused};
        let folds = |winner| format!("The 3 folds of the dataset are not used: {winner} decides.");
        let (by_split, by_rows) = (
            folds("the splitter of the recipe"),
            folds("the partition `val` of the dataset"),
        );
        let tested = "The 8 rows that the dataset keeps for the validation (partition `val`) are the test rows of the run: the splitter of the recipe makes the validation, and the dataset has no test rows.".to_owned();
        let left = "The 8 rows that the dataset keeps for the validation (partition `val`) are not used: the splitter of the recipe decides.".to_string();
        // The splitter, the folds, the validation rows and the test rows of a case.
        for (splits, folds, rows, test_rows, uses_folds, kept, warnings) in [
            (false, 3, 0, 5, true, Holdout, vec![]),
            (false, 0, 8, 5, false, Holdout, vec![]),
            (false, 3, 8, 0, false, Holdout, vec![by_rows]),
            (true, 0, 0, 0, false, Test, vec![]),
            (true, 0, 8, 0, false, Test, vec![tested]),
            (true, 0, 8, 5, false, Unused, vec![left.clone()]),
            (true, 3, 0, 5, false, Unused, vec![by_split.clone()]),
            (true, 3, 8, 5, false, Unused, vec![left, by_split]),
        ] {
            let needs = DslHostNeeds {
                splits,
                ..DslHostNeeds::default()
            };
            let declared = DeclaredValidation {
                folds,
                rows,
                test_rows,
            };
            let expected = ValidationChoice {
                uses_folds,
                rows: kept,
                warnings,
            };
            assert_eq!(
                needs.validation(declared),
                expected,
                "{splits} {declared:?}"
            );
        }
    }
}
