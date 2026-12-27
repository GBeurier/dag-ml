//! The rows on which recipes are compared when their cross-validations do not predict the same
//! ones, and what the user reads about it. The choice of a run and the ranking of several runs
//! follow this one rule.
use std::collections::BTreeSet;

/// Key of the diagnostics of a training outcome with the identities of the training rows that the
/// choice between its pipelines does not read, because one of them does not predict these rows. An
/// outcome whose pipelines predict the same rows does not have it.
pub const UNCOMPARED_ROWS: &str = "uncompared_rows";

/// What [`common_rows`] decides.
#[derive(Clone, Debug, PartialEq)]
pub struct CommonRows<T> {
    /// The rows that every compared recipe predicts.
    pub rows: BTreeSet<T>,
    /// The places of the recipes that leave the comparison.
    pub left_out: BTreeSet<usize>,
}

/// Compare recipes on the rows that all of them predict. When these are fewer than half of the
/// rows of the fullest recipe, the recipes with the fewest rows leave, and the rule starts again;
/// between different rows in equal number, those that come last leave. `None` when the recipes
/// predict the same rows.
pub fn common_rows<T: Clone + Ord>(predicted: &[BTreeSet<T>]) -> Option<CommonRows<T>> {
    let mut compared = Vec::<&BTreeSet<T>>::new();
    for rows in predicted {
        if !compared.contains(&rows) {
            compared.push(rows);
        }
    }
    if compared.len() < 2 {
        return None;
    }
    loop {
        let mut rows = compared[0].clone();
        rows.retain(|row| compared.iter().all(|other| other.contains(row)));
        let fullest = compared.iter().map(|rows| rows.len()).max();
        if compared.len() == 1 || rows.len() * 2 >= fullest.unwrap_or_default() {
            let places = 0..predicted.len();
            let left_out = places.filter(|place| !compared.contains(&&predicted[*place]));
            let left_out = left_out.collect();
            return Some(CommonRows { rows, left_out });
        }
        let places = (0..compared.len()).rev();
        let fewest = places.min_by_key(|place| compared[*place].len());
        compared.remove(fewest.unwrap_or_default());
    }
}

/// Why a recipe that leaves the comparison is not ranked with the other ones, which are `others`.
pub fn not_compared(missing: usize, others: &str) -> String {
    let s = if missing == 1 { "" } else { "s" };
    format!(
        "no prediction for {missing} training row{s} in cross-validation: its score does not \
         compare with those of the ranked {others}"
    )
}

/// What the user must know when the ranking reads the `rows` that all recipes predict.
pub fn compared_on(rows: usize) -> String {
    format!(
        "the ranked recipes do not predict the same training rows in cross-validation, so their \
         order comes from the {rows} rows that all of them predict. Each score still counts every \
         row that its recipe predicts"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(predicted: &[std::ops::Range<i32>]) -> Option<(Vec<i32>, Vec<usize>)> {
        let predicted = predicted.iter().cloned().map(BTreeSet::from_iter);
        let found = common_rows(&predicted.collect::<Vec<_>>())?;
        let list = |rows: BTreeSet<i32>| rows.into_iter().collect();
        Some((list(found.rows), found.left_out.into_iter().collect()))
    }

    #[test]
    fn recipes_are_compared_on_the_rows_that_all_predict() {
        assert_eq!(rule(&[0..4, 0..4]), None);
        assert_eq!(rule(&[0..4, 1..4, 0..3]), Some((vec![1, 2], vec![])));
        // Two of four rows are half of them.
        assert_eq!(rule(&[0..2, 0..4]), Some((vec![0, 1], vec![])));
    }

    #[test]
    fn a_recipe_with_too_few_rows_leaves_and_the_rule_starts_again() {
        // Without the third recipe, the two others share three of their four rows.
        let expected = Some((vec![1, 2, 3], vec![2]));
        assert_eq!(rule(&[0..4, 1..4, 3..4]), expected);
        // Recipes with the same rows leave together.
        assert_eq!(
            rule(&[0..1, 0..9, 0..1]),
            Some(((0..9).collect(), vec![0, 2]))
        );
        // Other rows in equal number: the last recipe leaves.
        assert_eq!(rule(&[0..3, 2..5]), Some((vec![0, 1, 2], vec![1])));
    }
}
