//! The published list of the words that a recipe can hold.

use super::*;

/// One word of the recipe language, for a reader or an editor.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct RecipeKeyword {
    pub name: &'static str,
    /// Where the word is written: `recipe`, `step`, `component`, `generator`, or
    /// `<name> option` beside or inside the word of that name. `split` is for the words that
    /// are the value of a `split` step, as `{"split": "kfold", "n_splits": 5}`, and `metric` for
    /// the values of the options that name a score.
    pub place: &'static str,
    /// `supported`: a training recipe runs it. `alias`: another spelling, named in the text.
    /// `plan`: the graph compiler reads it, and a training recipe refuses it.
    pub status: &'static str,
    pub text: &'static str,
}

/// Every word of the recipe language, by place, in the order of the documentation.
pub fn recipe_keywords() -> Vec<RecipeKeyword> {
    let row = |line: &'static str| {
        let mut cells = line.splitn(4, '|').map(str::trim);
        let mut cell = || cells.next().unwrap_or_default();
        RecipeKeyword {
            name: cell(),
            place: cell(),
            status: cell(),
            text: cell(),
        }
    };
    let metrics = crate::metrics::score_metric_descriptors().filter_map(|metric| {
        metric.native_selection?;
        let text = match metric.objective? {
            crate::MetricObjective::Minimize => "The lowest value is the best.",
            crate::MetricObjective::Maximize => "The highest value is the best.",
        };
        Some(RecipeKeyword {
            name: metric.canonical_name,
            place: "metric",
            status: "supported",
            text,
        })
    });
    KEYWORDS.trim().lines().map(row).chain(metrics).collect()
}

const KEYWORDS: &str = "
pipeline | recipe | supported | The list of steps, in the order they run.
steps | recipe | alias | Same as `pipeline`.
name | recipe | supported | A label for the reader.
id | recipe | supported | The ID of the graph.
metadata | recipe | supported | Free data, kept with the graph.
root_seed | recipe | supported | The seed of the run.
split_invocation | recipe | supported | The split of the rows, instead of a `split` step.
inner_cv | recipe | supported | The inner folds of the models that learn from predictions.
leakage_policy | recipe | supported | Which rows must stay in one fold.
aggregation_policy | recipe | supported | How the predictions of repetitions become one.
input | recipe | supported | The ports that receive the data.
output | recipe | supported | The ports that give the predictions.
campaign_id | recipe | supported | The ID of the campaign.
campaign_metadata | recipe | supported | Free data, kept with the campaign.
data_bindings | recipe | plan | The data of each input. A training recipe reads them from the data.
generation_strategy | recipe | plan | How the dimensions of a search combine.
generation_dimensions | recipe | plan | The dimensions of a search.
generation_constraints | recipe | plan | The excluded combinations of the dimensions.
max_variants | recipe | plan | The largest number of variants.
preprocessing | step | supported | Transform the features.
processing | step | alias | Same as `preprocessing`.
transform | step | alias | Same as `preprocessing`.
y_processing | step | supported | Transform the target. The predictions come back in its unit.
y_transform | step | alias | Same as `y_processing`.
split | step | supported | Choose the rows of each fold.
tag | step | supported | Mark rows and keep them.
exclude | step | supported | Remove the marked rows from the training.
filter | step | supported | Remove rows with one filter.
sample_filter | step | supported | Remove rows with one filter. With `filters` and `mode` inside, it is `exclude`.
sample_augmentation | step | supported | Add changed copies of the training rows.
feature_augmentation | step | supported | Add transformed views of the features.
augmentation | step | supported | Add copies with an operator that changes rows and features.
concat_transform | step | supported | Join the features of several transforms, in a list, or in `operations` with a `name` beside it.
branch | step | supported | Run several lists of steps, on all rows or on groups of rows.
merge | step | supported | Join the features, predictions or rows of the branches, or the data sources.
merge_sources | step | alias | Same as `merge`.
model | step | supported | Learn to predict the target.
residual | step | supported | Learn what a first model misses.
sources | step | supported | The names of the data sources, which must be those of the data.
rep_to_sources | step | supported | Put the repetitions of a sample side by side, each as a data source.
rep_to_pp | step | supported | Put the repetitions of a sample side by side, each as a view of its source.
auto_transfer_preproc | step | supported | Choose the steps that bring the test rows, of another instrument, close to the training rows. Its value is an object of options, the name of a `preset`, or `true`. The host replaces it by these steps before the training.
chart | step | supported | Draw, with a controller of the host.
chart_2d | step | supported | Draw the spectra that the next step receives in the final fit.
2d_chart | step | alias | Same as `chart_2d`.
chart_3d | step | supported | Draw the spectra in three dimensions, by the target.
3d_chart | step | alias | Same as `chart_3d`.
fold_chart | step | supported | Draw the folds. `fold_` and the name of a metadata column gives its colours to the rows.
chart_fold | step | alias | Same as `fold_chart`.
y_chart | step | supported | Draw the target.
chart_y | step | alias | Same as `y_chart`.
spectral_distribution | step | supported | Draw the range, the quartiles and the mean of the spectra of the training, validation and test rows.
spectra_dist | step | alias | Same as `spectral_distribution`.
spectra_envelope | step | alias | Same as `spectral_distribution`.
augment_chart | step | supported | Draw the copies of the training rows over their originals.
augmentation_chart | step | alias | Same as `augment_chart`.
augment_details_chart | step | supported | Draw the copies of each operator apart.
augmentation_details_chart | step | alias | Same as `augment_details_chart`.
exclusion_chart | step | supported | Draw the rows that `exclude` removes among the others, on two principal components.
chart_exclusion | step | alias | Same as `exclusion_chart`.
step | step | supported | Hold a named step, with `name` beside it.
kind | step | supported | The kind of a step in the canonical form.
data_generation | step | plan | Create rows with a controller of the host.
generation | step | alias | Same as `data_generation`.
tuner | step | plan | Search with a controller of the host. A training recipe uses `finetune_params`.
finetune | step | alias | Same as `tuner`.
class | component | supported | The name of an operator.
function | component | supported | The name of a function that gives an operator.
ref | component | supported | The ID of an operator in the catalogue.
type | component | alias | Same as `class`.
params | component | supported | The parameters of the operator.
name | step option | supported | A label for the step.
id | step option | supported | The ID of the node.
metadata | step option | supported | Free data, kept with the node.
params | step option | supported | The parameters of the operator of the step.
finetune_params | step option | supported | Search the parameters of the model inside each training fold.
train_params | step option | supported | The parameters of the training.
refit_params | step option | supported | Parameters that only the final model has.
inner_cv | step option | supported | The inner folds of a model that learns from predictions.
seed_label | step option | supported | The name of the random stream of the step.
representation | step option | supported | The representation that the step gives.
shape | step option | supported | How the step changes rows and features.
policy | step option | supported | The rows that an augmentation changes.
tuning | step option | plan | A search in the canonical form. A training recipe uses `finetune_params`.
model_input | step option | plan | The named inputs of a model.
variants | step option | plan | Alternatives in the canonical form. A training recipe uses generators.
generators | step option | plan | Parameter lists in the canonical form. A training recipe uses generators.
fit_inputs | step option | supported | The columns that a fit reads beside the features and the target.
force_layout | step option | supported | The array that a network receives for each sample: `2d` or `2d_interleaved` for one row, `3d` for channels x wavelengths, `3d_transpose` for wavelengths x channels. Every other operator receives `2d` already.
na_policy | step option | supported | Of a `preprocessing` or a `model`: `replace` puts `fill_value` in the place of each missing value that the step reads. `ignore` leaves them, as without the option.
fill_value | step option | supported | The number of `na_policy: replace`. Default 0.
_comment | step option | supported | A remark beside a keyword. It changes nothing.
comment | step option | supported | A remark. It changes nothing.
description | step option | supported | A remark. It changes nothing.
group_by | split option | supported | The metadata columns whose groups stay in one part of each fold.
group | split option | alias | Same as `group_by`.
group_features | split option | supported | For a splitter that reads no groups: the spectrum of a group is the `mean` of its rows (default), their `median` or the `first` row.
group_target | split option | supported | The target of a group is the `mean` of its rows (default for numbers), their `mode` (the most frequent value, default for classes) or the `first` one.
split_params | split option | supported | The parameters of the splitter. They can also stand beside `split` or in `params`.
ignore_repetition | split option | supported | It has no effect: the rows of one sample always stay in one part of each fold.
kfold | split | supported | Share out the rows in parts of one size, in their order. Each part validates once.
n_splits | kfold option | supported | The number of parts, 5 by default.
shuffle | kfold option | supported | `true` draws the rows of each part. Without it the first part has the first rows.
n_repeats | kfold option | supported | Draw the parts again so many times.
random_state | kfold option | supported | The seed of the draws. It comes from the run by default, and the run records it.
stratified_kfold | split | supported | As `kfold`, and each part has the shares of the classes.
n_splits | stratified_kfold option | supported | The number of parts, 5 by default.
shuffle | stratified_kfold option | supported | `true` draws the rows of each part.
n_repeats | stratified_kfold option | supported | Draw the parts again so many times.
random_state | stratified_kfold option | supported | The seed of the draws, from the run by default.
group_kfold | split | supported | Share out the groups in parts with about the same number of rows.
n_splits | group_kfold option | supported | The number of parts, 5 by default.
leave_one_out | split | supported | Each row validates alone.
leave_one_group_out | split | supported | Each group validates alone, in the order of the names.
shuffle_split | split | supported | Draw the rows that validate, once or several times.
n_splits | shuffle_split option | supported | The number of draws, 10 by default. With 1, the final model learns from all the rows.
test_size | shuffle_split option | supported | The share of the rows that validate, 0.1 by default.
random_state | shuffle_split option | supported | The seed of the draws, from the run by default.
preprocessing_spec | auto_transfer_preproc option | supported | The steps to compare, as a list or as generators.
depth | auto_transfer_preproc option | supported | The largest number of candidates in a chain. Default 1.
keep | auto_transfer_preproc option | supported | The best candidates that make the longer chains. Default 5.
top_k | auto_transfer_preproc option | supported | The chains given to the recipe, whose folds compare them. Default 3.
merge | auto_transfer_preproc option | supported | Give these chains side by side to one model.
n_components | auto_transfer_preproc option | supported | The principal components of the measures. Default 10.
weights | auto_transfer_preproc option | supported | The part of each measure in the rank: `centroid`, `covariance`, `spread` and `evr`.
action | feature_augmentation option | supported | `add` (default) gives new views of every view, `extend` of the first one; `replace` gives new views of every view and drops the earlier ones. A view that is `null` keeps them.
transformers | sample_augmentation option | supported | The augmenters. An object with `transformer` and `variation_scope` gives one of them its own scope.
count | sample_augmentation option | supported | The copies of each row. Default 1.
selection | sample_augmentation option | supported | `random` draws the augmenter of each copy, `all` takes them in turn.
random_state | sample_augmentation option | supported | The seed of the copies.
variation_scope | sample_augmentation option | supported | The `variation_scope` of the augmenters that do not write it: `sample` draws for each row, `batch` once for all the rows of a copy.
balance | sample_augmentation option | supported | `y` or a metadata column. The small groups get the copies.
target_size | sample_augmentation option | supported | The rows of each group after the copies.
max_factor | sample_augmentation option | supported | The largest growth of a group.
ref_percentage | sample_augmentation option | supported | The rows of each group, as a part of the largest one.
bins | sample_augmentation option | supported | The number of intervals of a numeric target. Default 10.
binning_strategy | sample_augmentation option | supported | `equal_width` or `quantile`.
bin_balancing | sample_augmentation option | supported | `sample` or `value`: how the rows of an interval share its copies.
by_tag | branch option | supported | One list of steps for the marked rows, one for the others.
by_filter | branch option | supported | One list of steps for the rows that a filter keeps, one for the others.
by_metadata | branch option | supported | One list of steps for each group of a column.
values | by_metadata option | supported | The name of each group, and the values of the column that it joins. The rows with another value take no part.
min_samples | by_metadata option | supported | The training rows that a group needs. The rows of a smaller group take no part.
by_source | branch option | supported | One list of steps for each data source.
missing_source_policy | branch option | supported | With `by_source`: what a source gives for the samples that it lacks, as in a merge. A model of a source learns from the samples that have it, and its prediction for the others is 0 beside such a column.
target_policy | branch option | supported | With `by_source`: `complete`, the rule of every model. For targets that lack values, run the recipe once for each target.
sources | merge option | supported | Join the data sources before the next step. `concat` puts their columns side by side, `stack` makes an array of sources x columns for a network or another operator that reads it, `dict` keeps each source under its name for an operator that reads them apart. A list chooses the sources. An object has `strategy`, `sources` and `output_name`.
missing_source_policy | sources option | supported | What a source gives for the samples that it lacks: `error` (default) refuses them, `zero_with_indicator` gives 0 and adds one column for each source, which says the samples that it has.
base | residual option | supported | The first model.
learner | residual option | supported | The model of what the first one misses.
lam | residual option | supported | The weight of the learner. Default 1.
gate | residual option | supported | Whether the learner is used: `auto`, false or a number.
rli_threshold | residual option | supported | The limit of the gate `auto`.
train_params | residual option | supported | The parameters of the training of the learner. They can also stand beside `residual`, or beside the `model` of the learner.
name | residual option | supported | A label for the step.
engine | finetune_params option | supported | The optimizer. Default `n4m`, in every language. `optuna` needs the Python SDK.
sampler | finetune_params option | supported | How the next trial is chosen. Default `tpe`. `grid` tries every value.
pruner | finetune_params option | supported | How a poor trial is stopped early.
seed | finetune_params option | supported | The seed of the search. Default 0.
metric | finetune_params option | supported | The score of a trial. Default: that of the task.
direction | finetune_params option | supported | `minimize` or `maximize`.
n_trials | finetune_params option | supported | The number of trials. Default: every point of a `grid`, or 50.
phases | finetune_params option | supported | Parts of the search, each with `n_trials` and `sampler`.
force_params | finetune_params option | supported | The parameters of the first trial.
approach | finetune_params option | supported | `grouped`: inner folds. `single`: 20 % of the rows, held out once. Each outer fold has its own search with both.
eval_mode | finetune_params option | supported | Join the scores of the inner folds: `mean` or `best`.
model_params | finetune_params option | supported | The searched parameters, each a list or a range. A number or a text is one value.
train_params | finetune_params option | supported | As `model_params`. A number, a text or a dictionary serves the trials only.
storage | finetune_params option | supported | The folder that keeps the finished trials.
study_name | finetune_params option | supported | The name of the trials in `storage`.
resume | finetune_params option | supported | Go on with the trials that `storage` has.
verbose | finetune_params option | supported | Text of the search on the screen. It changes nothing. A network reads that of `train_params`.
_or_ | generator | supported | One of several choices.
_range_ | generator | supported | Numbers with a fixed step, end included: `[from, to, step]`.
_log_range_ | generator | supported | Numbers with a fixed ratio: `[from, to, num]`.
_sample_ | generator | supported | Random numbers or draws from a list.
_grid_ | generator | supported | Every combination of the values of several parameters.
_zip_ | generator | supported | The values of several parameters, taken by position.
_chain_ | generator | supported | Choices in a fixed order. `count` keeps the first ones.
_cartesian_ | generator | supported | One choice at each stage of a list.
pick | generator option | supported | Sets of choices, of one size or `[min, max]`.
arrange | generator option | supported | Ordered sets of choices, of one size or `[min, max]`.
then_pick | generator option | supported | Sets of the results of `pick` or `arrange`.
then_arrange | generator option | supported | Ordered sets of the results of `pick` or `arrange`.
count | generator option | supported | The largest number of results, drawn at random.
_seed_ | generator option | supported | The seed of this generator. It wins over the seed of the run.
_weights_ | generator option | supported | The weight of each choice in the draw of `count`.
_mutex_ | generator option | supported | Choices that never appear together.
_requires_ | generator option | supported | The first choice needs the others of its group.
_exclude_ | generator option | supported | Sets of choices to leave out.
_tags_ | generator option | supported | Words for the reader. They change nothing.
_metadata_ | generator option | supported | Free data for the reader. It changes nothing.
param | generator option | supported | The parameter that a generator beside an operator gives.
_preset_ | generator option | supported | The name of a stored part of a recipe, replaced before the expansion.
";

#[cfg(test)]
mod tests {
    use super::super::compat_augmentation::augmentation_option_names;
    use super::super::split_groups::{GROUP_KEYS, GROUP_VALUE_KEYS, IGNORE_REPETITION};
    use super::*;

    fn names(place: &str) -> BTreeSet<&'static str> {
        let keywords = recipe_keywords().into_iter();
        let found = keywords.filter(|keyword| keyword.place == place);
        found.map(|keyword| keyword.name).collect()
    }

    fn set(names: &[&'static str]) -> BTreeSet<&'static str> {
        names.iter().copied().collect()
    }

    /// The list names exactly the words that the code reads.
    #[test]
    fn the_list_is_the_language_that_the_lowering_reads() {
        assert_eq!(names("recipe"), set(&COMPAT_ROOT_KEYS));
        let reserved = set(&["merge_predictions"]);
        let mut steps = set(&COMPAT_STEP_KEYWORDS);
        steps.retain(|name| !reserved.contains(name));
        // The host reads this one, as Core does with the numbers of Methods.
        steps.insert("auto_transfer_preproc");
        steps.extend(super::super::chart_steps::CHARTS.map(|(word, _)| word));
        assert_eq!(names("step"), steps);
        let mut component = set(&COMPAT_PLAIN_OPERATOR_KEYS);
        component.insert("params");
        assert_eq!(names("component"), component);
        let model_only = ["refit_params"];
        let options = [
            &COMPAT_OPERATOR_STEP_KEYS[..],
            &COMPAT_COMMENT_KEYS,
            &model_only,
        ]
        .concat();
        assert_eq!(names("step option"), set(&options));
        assert_eq!(names("residual option"), set(&RESIDUAL_KEYS));
        let own = [IGNORE_REPETITION, "split_params"];
        let split = [&GROUP_KEYS[..], &GROUP_VALUE_KEYS, &own].concat();
        assert_eq!(names("split option"), set(&split));
        assert_eq!(names("split"), set(&crate::fold_rules::FOLD_RULES));
        let augmentation = augmentation_option_names();
        assert_eq!(names("sample_augmentation option"), set(&augmentation));
        let own = [
            "approach",
            "eval_mode",
            "model_params",
            "train_params",
            "verbose",
        ];
        // The host takes the last three out of the recipe.
        let host = ["storage", "study_name", "resume"];
        let search = [&super::super::finetune::SEARCH_KEYS[..], &own, &host].concat();
        assert_eq!(names("finetune_params option"), set(&search));
        assert_eq!(names("generator"), set(&COMPAT_GENERATOR_KEYWORDS));
        for name in names("branch option") {
            assert!(is_reserved_branch_name(name), "{name}");
        }
        for name in names("generator option") {
            let read = matches!(name, "param" | "_preset_")
                || crate::generation::template::modifier("_or_", name);
            assert!(read, "{name}");
        }
        for name in COMPAT_SELECTION_KEYS {
            assert!(names("generator option").contains(name), "{name}");
        }
    }

    #[test]
    fn each_metric_says_which_value_is_the_best() {
        let best = |name: &str| {
            let mut metrics = recipe_keywords().into_iter();
            let metric = metrics.find(|word| word.place == "metric" && word.name == name);
            metric.unwrap().text
        };
        assert_eq!(best("rmse"), "The lowest value is the best.");
        assert_eq!(best("r2"), "The highest value is the best.");
        // A bias has a sign and no best value.
        let ranking = crate::RegressionMetricKind::ALL.into_iter();
        let ranking = ranking.filter(|metric| metric.objective().is_some());
        assert_eq!(names("metric").len(), ranking.count());
    }

    #[test]
    fn each_word_has_one_row_with_a_status_and_a_text() {
        let keywords = recipe_keywords();
        let mut seen = BTreeSet::new();
        for keyword in &keywords {
            assert!(seen.insert((keyword.place, keyword.name)), "{keyword:?}");
            let known = ["supported", "alias", "plan"].contains(&keyword.status);
            assert!(known && keyword.text.ends_with('.'), "{keyword:?}");
            if keyword.status == "alias" {
                let of = keyword.text.trim_start_matches("Same as `");
                let of = of.trim_end_matches("`.");
                assert!(names(keyword.place).contains(of), "{keyword:?}");
            }
        }
    }
}
