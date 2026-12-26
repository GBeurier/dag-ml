//! The rules of a recipe that change its dataset before the training. Their order is part of
//! the meaning of the recipe, so every host applies them in this order.
use super::*;

/// One rule of a recipe on its dataset, which a host applies to the result of the rules before.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DslDatasetRule {
    /// The rows and the folds that the dataset declares for the validation. See
    /// [`DslHostNeeds::validation`].
    ValidationRows,
    /// The rows that `test_split` holds out become test rows: no later rule learns from them.
    TestSplit,
    /// The steps that replace `transfer`, chosen with the training rows and the test rows.
    Transfer,
    /// The groups of `group_by`, once the steps of the recipe are complete.
    Groups,
    /// The folds of the file that `split` names, or of the request, which need the groups.
    ListedFolds,
    /// The groups that the splitter does not read, and those that a sample joins.
    SplitterGroups,
    /// The task that the models learn, and the target of this task.
    Task,
    /// One row for each sample. A sample needs its final target.
    Repetitions,
    /// The rows of `excludes`, which are rows after the repetitions.
    Excludes,
    /// The cut of `target` into classes. Its points come from the rows that are left.
    CutTarget,
}

impl DslHostNeeds {
    /// The rules of this recipe on its dataset, in their order. A run checks the features and
    /// compiles its request after them.
    pub fn dataset_rules(&self) -> Vec<DslDatasetRule> {
        use DslDatasetRule::*;
        let rules = [
            (ValidationRows, true),
            (TestSplit, self.test_split.is_some()),
            (Transfer, self.transfer.is_some()),
            (Groups, true),
            (ListedFolds, true),
            (SplitterGroups, true),
            (Task, true),
            (Repetitions, true),
            (Excludes, !self.excludes.is_empty()),
            (CutTarget, self.target.is_some()),
        ];
        let rules = rules.into_iter().filter(|(_, asked)| *asked);
        rules.map(|(rule, _)| rule).collect()
    }
}
