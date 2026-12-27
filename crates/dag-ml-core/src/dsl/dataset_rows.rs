//! The rows of a dataset as the folds read them: which rows a fold may separate, which rows
//! are the test rows, and what the user reads about it. The host gives the rows, and edits its
//! dataset as these functions say.
use super::*;
use crate::fold::{FoldAssignment, FoldSet};
use crate::ids::SampleId;
use crate::relation::{joined_blocks, SampleRelation, SampleRelationSet};

/// What the user reads when a recipe has two splitters and the dataset has test rows.
pub const TEST_SPLIT_UNUSED: &str = "The first of the two splitters is not used: it chooses the test rows, and the dataset has its own. All its training rows go to the second splitter.";

/// The rows of a dataset, in their order. A field without values is one that the dataset does
/// not have.
#[derive(Clone, Debug, Default)]
pub struct DslDatasetRows<'a> {
    pub ids: Vec<&'a str>,
    pub partitions: Vec<&'a str>,
    /// The label of the group of each row.
    pub groups: Vec<String>,
    /// The metadata columns that give the groups. None of them: the dataset has its own groups.
    pub group_columns: &'a [String],
    /// The sample that each row is a scan of. Nobody knows the one of a row without it.
    pub samples: Vec<Option<&'a str>>,
    /// The rows that are copies of a training row.
    pub copies: Vec<bool>,
    /// The number of targets that each row has, and the number of those that it can have.
    pub targets: Vec<(usize, usize)>,
}

/// The rows that become the test rows of a run.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct HeldOutRows {
    pub test: BTreeSet<String>,
    /// The training rows that are in neither part. They take no part in the run.
    pub unused: BTreeSet<String>,
    /// What the user reads.
    pub notices: Vec<String>,
}

impl DslDatasetRows<'_> {
    /// Whether the row teaches a model: a training row that is no copy.
    pub fn trains(&self, row: usize) -> bool {
        let part = self.partitions.get(row);
        part.is_none_or(|part| *part == "train") && !self.is_copy(row)
    }

    fn is_copy(&self, row: usize) -> bool {
        self.copies.get(row).copied().unwrap_or_default()
    }

    pub fn has_test_rows(&self) -> bool {
        self.partitions.contains(&"test")
    }

    fn group_names(&self) -> String {
        match self.group_columns {
            [] => "groups".to_string(),
            columns => columns.join(", "),
        }
    }

    /// The only fold for a dataset that keeps the rows of `validation` for the validation. A copy
    /// trains with its row, and no fold lists it.
    pub fn holdout(&self, validation: &str) -> Result<FoldAssignment> {
        let of = |part| {
            let rows = self.ids.iter().zip(&self.partitions).enumerate();
            let rows = rows.filter(|(row, (_, own))| **own == part && !self.is_copy(*row));
            rows.map(|(_, (id, _))| SampleId::new(*id))
                .collect::<Result<Vec<_>>>()
        };
        Ok(FoldAssignment {
            // The seeds of a fold come from its name.
            fold_id: crate::ids::FoldId::new("fold0")?,
            train_sample_ids: of("train")?,
            validation_sample_ids: of(validation)?,
            metadata: BTreeMap::new(),
        })
    }

    /// The warning when the listed folds separate the groups of the dataset. The user wrote
    /// both, so the run obeys the folds, and the host leaves the groups out. The scans of one
    /// sample are no such groups: folds that separate them are refused.
    pub fn separated_groups(&self, folds: &[FoldAssignment]) -> Option<String> {
        if self.groups.is_empty() {
            return None;
        }
        let group = self.ids.iter().copied().zip(&self.groups);
        let group = group.collect::<BTreeMap<_, _>>();
        let of = |rows: &[SampleId]| {
            let labels = rows.iter().filter_map(|id| group.get(id.as_str()).copied());
            labels.collect::<BTreeSet<_>>()
        };
        let (mut all, mut separated, mut count) = (BTreeSet::new(), BTreeSet::new(), 0);
        for fold in folds {
            let train = of(&fold.train_sample_ids);
            let validation = of(&fold.validation_sample_ids);
            let both = train.intersection(&validation).copied();
            let both = both.collect::<Vec<_>>();
            count += usize::from(!both.is_empty());
            separated.extend(both);
            all.extend(train);
            all.extend(validation);
        }
        (count > 0).then(|| {
            format!(
                "{} of {} groups of '{}' are in both the training and the validation part of a fold ({count} of {} folds). The run obeys the folds that you declare and does not use the groups: for a new group, the validation scores are too good",
                separated.len(),
                all.len(),
                self.group_names(),
                folds.len(),
            )
        })
    }

    /// A sample that was measured in two groups joins them: apart, they would put its scans on
    /// both sides of a fold. The scans of a test row are in no fold and join nothing. Gives, for each row, the row whose group it takes, and the warning.
    pub fn joined_groups(&self) -> Option<(Vec<usize>, String)> {
        if self.groups.is_empty() || self.samples.is_empty() {
            return None;
        }
        let rows = self.groups.iter().zip(&self.samples);
        let labels = rows.enumerate().map(|(row, (group, sample))| {
            let folded = self.partitions.get(row) != Some(&"test");
            let sample = sample.filter(|_| folded);
            let sample = sample.map(|sample| ("sample", sample));
            [Some(("group", group.as_str())), sample]
                .into_iter()
                .flatten()
        });
        let blocks = joined_blocks(labels);
        let mut members = BTreeMap::<usize, BTreeSet<&str>>::new();
        for (block, group) in blocks.iter().zip(&self.groups) {
            members.entry(*block).or_default().insert(group);
        }
        let joined = members.values().map(BTreeSet::len);
        let joined = joined.filter(|groups| *groups > 1).collect::<Vec<_>>();
        if joined.is_empty() {
            return None;
        }
        let every = members.values().map(BTreeSet::len).sum::<usize>();
        let told = format!(
            "{} of {every} groups of '{}' share samples with another one, so they are joined into {}: the scans of one sample stay on one side of each fold. {} groups remain",
            joined.iter().sum::<usize>(),
            self.group_names(),
            joined.len(),
            members.len(),
        );
        Some((blocks, told))
    }

    /// The warning when the splitters of the user read no groups: the host then leaves the groups
    /// of the dataset out of the folds. With `group_by`, every splitter shares out whole groups.
    pub fn unread_groups(&self, splitters: &[&str]) -> Option<String> {
        if self.groups.is_empty() || !self.group_columns.is_empty() {
            return None;
        }
        let groups = self.groups.iter().collect::<BTreeSet<_>>().len();
        Some(format!(
            "The {groups} 'groups' of the dataset are not used for the folds: {} reads no groups, so rows of one \
             group can be in both the training and the validation part of a fold. To keep each group \
             in one part, use a splitter that reads groups, such as GroupKFold, or write `group_by` \
             beside `split`.{}",
            splitters.join(", "),
            self.tested_groups().unwrap_or_default()
        ))
    }

    /// What to add when these groups have rows in the training and in the test part.
    fn tested_groups(&self) -> Option<String> {
        let of = |test: bool| {
            let rows = self.groups.iter().zip(&self.partitions);
            let rows = rows.filter(move |(_, part)| (**part == "test") == test);
            rows.map(|(label, _)| label)
        };
        let taught = of(false).collect::<BTreeSet<_>>();
        let shared = of(true).filter(|label| taught.contains(label));
        let shared = shared.collect::<Vec<_>>();
        let groups = shared.iter().collect::<BTreeSet<_>>().len();
        (groups > 0).then(|| {
            format!(
                " {groups} of these groups have {} of the {} test rows and rows in the training part: \
                 the test score measures new rows of known groups, not new groups.",
                shared.len(),
                of(true).count()
            )
        })
    }

    /// The test rows that the first of two splitters holds out.
    pub fn held_out_by_splitter(
        &self,
        folds: &FoldSet,
    ) -> std::result::Result<HeldOutRows, String> {
        let [fold] = folds.folds.as_slice() else {
            return Err(format!(
                "the first of two splitters chooses the test rows, and this one makes {} folds: write one that splits once, such as `n4m:splitters.kennard_stone`, or keep one of the two",
                folds.folds.len()
            ));
        };
        let known = folds.sample_ids.iter().map(SampleId::as_str).collect();
        self.held_out(fold, &known, "the first splitter")
    }

    /// The test rows that the only fold of a file holds out.
    pub fn held_out_by_file(
        &self,
        fold: &FoldAssignment,
    ) -> std::result::Result<HeldOutRows, String> {
        let known = self.ids.iter().copied().collect();
        self.held_out(fold, &known, "the only fold of the file")
    }

    fn held_out(
        &self,
        fold: &FoldAssignment,
        known: &BTreeSet<&str>,
        who: &str,
    ) -> std::result::Result<HeldOutRows, String> {
        let [train, test] = [&fold.train_sample_ids, &fold.validation_sample_ids]
            .map(|rows| rows.iter().map(SampleId::as_str).collect::<BTreeSet<_>>());
        if train.is_empty() || test.is_empty() || !train.is_disjoint(&test) {
            return Err(format!(
                "{who} gives {} training rows and {} test rows, {} of them in both: it needs rows on each side, and none on both",
                train.len(),
                test.len(),
                train.intersection(&test).count()
            ));
        }
        let rows = self.ids.iter().copied().collect::<BTreeSet<_>>();
        if let Some(id) = test.iter().find(|id| !rows.contains(*id)) {
            return Err(format!(
                "{who} chooses the test row `{id}`, which a step makes from several rows of the dataset: give the test rows in the dataset, and keep one splitter"
            ));
        }
        let parts = self.partitions.iter().copied();
        let parts = parts.chain(std::iter::repeat("train"));
        let given = self.ids.iter().copied().zip(parts);
        let given = given.filter(|(_, part)| *part == "train");
        let unused = given
            .map(|(id, _)| id)
            .filter(|id| known.contains(id) && !train.contains(id) && !test.contains(id));
        let unused = unused.map(String::from).collect::<BTreeSet<_>>();
        let mut notices = vec![format!(
            "{} of the {} training rows are the test rows, which {who} chooses. No model learns from them, and they take no part in a choice",
            test.len(),
            train.len() + test.len() + unused.len()
        )];
        if !unused.is_empty() {
            notices.push(format!(
                "{} training rows are not used: {who} has them in neither part",
                unused.len()
            ));
        }
        Ok(HeldOutRows {
            test: test.into_iter().map(String::from).collect(),
            unused,
            notices,
        })
    }
}

/// The warning when `operators` make folds of their own from rows that belong together.
pub fn inner_folds_warning(
    operators: &BTreeSet<String>,
    relations: &SampleRelationSet,
) -> Option<String> {
    let first = operators.first()?;
    let shared = |of: fn(&SampleRelation) -> Option<&str>| {
        let mut rows = BTreeMap::<&str, BTreeSet<_>>::new();
        for row in &relations.records {
            if let Some(label) = of(row) {
                rows.entry(label).or_default().insert(&row.sample_id);
            }
        }
        let shared = rows.values().map(BTreeSet::len).filter(|rows| *rows > 1);
        shared.fold((0, 0), |(labels, all), rows| (labels + 1, all + rows))
    };
    let samples = shared(|row| row.origin_sample_id.as_ref().map(SampleId::as_str));
    let groups = shared(|row| row.group_id.as_ref().map(crate::ids::GroupId::as_str));
    let (kind, (labels, rows)) = match (samples, groups) {
        ((0, _), (0, _)) => return None,
        ((0, _), groups) => ("groups", groups),
        (samples, _) => ("samples", samples),
    };
    let names = operators.iter().map(|name| format!("`{name}`"));
    let names = names.collect::<Vec<_>>().join(", ");
    let own = if operators.len() == 1 { "its" } else { "their" };
    Some(format!(
        "{names}: the folds of {own} own `cv` are drawn by rows, and {labels} {kind} of the dataset \
         have several rows ({rows} rows). Rows of one of them can be in both parts of such a fold, \
         and the scores inside `{first}` are then too good. The folds of the run keep them \
         together. The inner folds of a stack do so too when it is a `branch` with \
         `{{\"merge\": \"predictions\"}}`",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDS: [&str; 6] = ["a", "b", "c", "d", "e", "f"];

    fn rows(groups: [&str; 6]) -> DslDatasetRows<'static> {
        DslDatasetRows {
            ids: IDS.into(),
            partitions: vec!["train", "train", "train", "train", "train", "test"],
            groups: groups.map(String::from).into(),
            ..DslDatasetRows::default()
        }
    }

    fn fold(name: &str, train: &[&str], validation: &[&str]) -> FoldAssignment {
        let ids = |ids: &[&str]| ids.iter().map(|id| SampleId::new(*id).unwrap()).collect();
        FoldAssignment {
            fold_id: crate::ids::FoldId::new(name).unwrap(),
            train_sample_ids: ids(train),
            validation_sample_ids: ids(validation),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn listed_folds_that_separate_a_group_are_told_with_their_count() {
        let rows = rows(["x", "x", "y", "y", "z", "z"]);
        let whole = [fold("0", &["a", "b"], &["c", "d"])];
        assert_eq!(rows.separated_groups(&whole), None);
        let cut = [
            fold("0", &["a", "c", "d"], &["b", "e"]),
            fold("1", &["e"], &["a", "b"]),
        ];
        let told = rows.separated_groups(&cut).unwrap();
        assert!(
            told.starts_with("1 of 3 groups of 'groups' are in both"),
            "{told}"
        );
        assert!(told.contains("(1 of 2 folds)"), "{told}");
    }

    /// `b` and `c` are scans of one sample, so `x` and `y` are one group, and so are its rows.
    #[test]
    fn a_sample_in_two_groups_joins_them_and_a_row_without_a_sample_joins_nothing() {
        let mut rows = rows(["x", "x", "y", "y", "z", "w"]);
        rows.samples = vec![Some("1"), Some("2"), Some("2"), Some("3"), None, None];
        let (taken, told) = rows.joined_groups().unwrap();
        assert_eq!(taken, [0, 0, 0, 0, 4, 5]);
        assert!(
            told.starts_with("2 of 4 groups of 'groups' share samples"),
            "{told}"
        );
        assert!(told.contains("joined into 1") && told.ends_with("3 groups remain"));
        rows.samples[2] = Some("4");
        assert_eq!(rows.joined_groups(), None);
        // The sample of `b` is a test row too, of the group `w`.
        rows.samples[5] = Some("2");
        assert_eq!(rows.joined_groups(), None);
    }

    #[test]
    fn groups_that_no_splitter_reads_are_told_with_their_test_rows() {
        let mut rows = rows(["x", "x", "y", "y", "z", "z"]);
        let told = rows.unread_groups(&["KFold"]).unwrap();
        assert!(told
            .starts_with("The 3 'groups' of the dataset are not used for the folds: KFold reads"));
        assert!(told.contains("1 of these groups have 1 of the 1 test rows"));
        let column = ["site".to_string()];
        rows.group_columns = &column;
        assert_eq!(rows.unread_groups(&["KFold"]), None);
    }

    #[test]
    fn the_rows_that_a_fold_holds_out_are_test_rows_and_the_others_are_not_used() {
        let rows = rows(["x"; 6]);
        let held = rows.held_out_by_file(&fold("0", &["a", "b"], &["c"]));
        let held = held.unwrap();
        assert_eq!(held.test, BTreeSet::from(["c".to_string()]));
        assert_eq!(
            held.unused,
            BTreeSet::from(["d".to_string(), "e".to_string()])
        );
        assert!(held.notices[0].starts_with("1 of the 5 training rows are the test rows"));
        assert!(held.notices[1].starts_with("2 training rows are not used"));
        let both = rows.held_out_by_file(&fold("0", &["a", "b"], &["b"]));
        assert!(both.unwrap_err().contains("1 of them in both"));
        let made = rows.held_out_by_file(&fold("0", &["a"], &["mean:b"]));
        assert!(made.unwrap_err().contains("the test row `mean:b`"));
    }

    #[test]
    fn a_copy_is_in_no_fold_of_the_rows_that_validate() {
        let mut rows = rows(["x"; 6]);
        rows.partitions = vec!["train", "train", "val", "val", "train", "test"];
        rows.copies = vec![false, true, false, false, false, false];
        let expected = fold("fold0", &["a", "e"], &["c", "d"]);
        assert_eq!(rows.holdout("val").unwrap(), expected);
    }
}
