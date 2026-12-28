# Changelog

## [0.13.0] - Unreleased

- A search on a named step sets its value on each source or view that the step reads. Two steps written with one name are still refused.
- Two stacks side by side can have different `inner_cv`. The inner folds say how they were split, as `fold0.inner.fold1of3`
  or, by classes, `fold0.inner.fold1strat`; two other folds without shuffling keep `fold0.inner.fold1`.
- One `tuning` searches a choice between a model and a stack. The named last model of a stack has its parameters in the space
  also when the models of the branches are written without a name.
- `exclude`, `tag`, `concat_transform` or a join of columns can come before branches that end in their own stack. The run stopped
  with "duplicate lineage record id".
- RESULT-CHANGES Two branch steps in a row are crossed whatever their names. With a branch called `metadata`, `mode` or `selector`
  the second step was read in another way, without a message. A search in such a branch works too.
- A model that only an untrained stack reads is left out with it, and a notice says so.
- Results keep the name of a branch as written, such as `snv+derivative`. Two branches whose names give the same id stay apart.
- Generating sample IDs now refuses a mixing table with fewer or more rows than its parents.

- Exporting a fitted predictor and opening its training evidence reuse the verified outcome and package.
- Pooled classification scores include classes found only in validation. A model trained on class 1 that predicts four ones for 0, 1, 1, 1 has specificity 0.
- A source name containing `prediction` no longer makes a stack reuse a source merge.
- Searches read a pair of numbers in a tuple as a range. A list gives individual choices.

- A `split` step can have a `name`, as every other step. It was given to the splitter as a parameter.
- A search skips fixed `passthrough` steps before it resolves the names of the parameters.
- A recipe step containing only `folds` now gives the same split as `{"split": {"folds": [...]}}` in every language.
- Binary specificity keeps the declared negative class across folds. Validation accepts a mix of one and two probability columns and aligns partial class lists in any fold order.
- `array_diagnostics` scores aligned arrays and validation folds with the supplied scalar procedures.
- Ordered templates refuse opaque objects in a mixed choice before sampling.
- A generator in `model_params` now gives an example of how to write the choice in the parameters of the step.
- A chart step can name the host operator that draws it with `renderer`.
- `NativePredictionRow` has `scored_rows`, the fingerprint of the samples and their true values in a view without arrays.
- A merge that chooses sources leaves out the steps before it on the other sources: nothing reads them. A recipe then needs
  only the rows of the chosen sources.
- The notice and the warning about recipes with other predicted rows no longer say "training rows in cross-validation": a
  ranking by the test rows has them too.
- The warning about a splitter that reads no groups says that the folds do not use them: a model can.
- `tuning` searches a stack: each model with a `name` has its parameters, `<name>.<parameter>`, as the steps before it. A
  recipe with several models was refused.
- A recipe can name an operator with `function`, as with `class`, with its `params` and `train_params`.
- The position of a branch in a merge works after a branch by source or by metadata whose `steps` have names. It was refused.

### Trials of another search, and the sources of a model

- **A search refuses the finished trials of a search with other options** before any fit, and says what differs: the options
  of the search, the recipe, the data or the folds. Trials of another `space`, `force_params` or `train_params` were
  taken for its own, so the chosen parameters could be wrong. Only `n_trials` can change. A list with one more value is
  another space.
- **A search goes on with its trials when `train_params` of `finetune_params` repeats what the model has already**, written
  or by default. Another value is still another search.
- `sources_read` gives the sources that the results of a graph read, also those that an operator names in
  `OPERATOR_SOURCES_PARAM`. `a` and `a/z` are two sources. `for_each_named_operator` gives the places of a
  written recipe that name an operator.

### Views before a transfer, and removed targets in a chart

- **`DslTransferStep` has `views` in place of `before`**: the steps of each view that a `feature_augmentation` before the
  transfer makes, so that a host compares the candidates on each view alone.
- `y_chart` accepts `highlight_excluded`.

### Groups of the training rows

- A test sample that is in two groups does not join them: the training rows keep their groups. A test specimen measured
  in two batches made one group of both batches, and a split by group could then be refused.

### Rows and scores of the variants that are not chosen

- `fold_predictions` of a training outcome holds the training and test rows of each fold for every variant, with their
  scores. It held them for the chosen variant only. No selection reads them. The predictions of test rows without a target
  are the `unscored` of each variant.
- `fold_weights` in the diagnostics of a training outcome has the weights of every variant, by its identifier. It had
  those of the chosen variant.

### Memory of a training with many variants

- The outcome of a training, its fingerprint and the facets of a container keep one copy of its text or of its tree in
  memory at a time. They kept up to four. The contents and the fingerprints are the same.
- `NativeResultsView::into_value` gives the JSON value of the results and releases each row on its way.

### Searches of `finetune_params`

- A trial that its operator ends counts as pruned: `OperatorFailure::pruned` says so. Another failure still counts as
  failed.
- `StructureSearch::trial_names` gives the names of the recipe for the parameters of a trial, before the search ends.
- `engine` and `direction` of a search are read in any case and with spaces around them, as `sampler` and `pruner` are,
  and so are the names of the searched parameters with spaces around them. `"engine": "N4M"` was refused.
- The searches of the folds can keep their trials and continue: `ScopeHost::trials` gives the `KeptTrials` of one search.
- `verbose` of `train_params` is a parameter of the operators whose owner writes it at the admission of the step. It was
  dropped everywhere. The owner of the others leaves it out, as before.
- `tuning`: a name such as `model__alpha` reaches the model inside a model also when `_or_` offers several of them. It was
  given to the outer model, which has no `alpha`.
- `NativePredictionRow::pooled_rmse` gives the error of all the known values of a row, over all its targets.
- `["int", 1, 7, 2]` in a search is a range with a step. Its four items were choices, so a trial got the text `int`.
- `["float", 0.1, 1.0, "log"]` is refused, with the form to write. A trial got the text `float`.
- `bins` of a balanced augmentation above 1000 is refused, as one below 2.
- `PortablePredictorPackage::with_output` accepts a model that a mean or a residual model reads. It was refused with
  "the pipeline has no model".
- A model that a merge of predictions does not name is not trained, with a notice, also outside of a branch. It was a
  final model that could win over the stack. Give it a recipe of its own to compare both.
- A search that goes on with another recipe, other data or other folds is refused with a message that says so.
- The scores by sample of a validation fold with one sample have no R2, as those by row. It was 0 or 1.
- `finetune_params`: with the engine `optuna`, a phase can be a `grid`, on whole numbers and ranges with a `step` too, and
  the `auto` of a phase is that of a whole search. `eval_mode` accepts `avg`, and `approach`, `eval_mode` and `direction`
  ignore the case. An empty nested dictionary adds no parameter. An empty list of `phases` is refused.
- The branches of a list can have names: `[{"name": "a", "steps": [...]}, ...]`. A generated branch of one operator with
  `class` or `model` stays one step; its keys were read as the names of branches.

### Choices of a branch

- `{"branch": {"_or_": [...]}}` takes single steps too, as `"SNV"` or `{"class": ...}`: each one is a branch. It was
  refused as an unknown step keyword. A list of steps is one branch, as before.
- A choice of one or two models before another model, or in a branch before it, does not make this other model a second
  candidate, and each model keeps its own fit on all the rows. A choice between numbers of folds is refused with several
  models too: the scores of the first one were kept. A parameter with the text of a node id stays as written.
- `{"_or_": [...]}` in a branch works with single steps for a recipe whose task nobody declares. The task comes from the
  models that are trained: a classifier that no merge reads does not refuse a regression.
- `{"merge": {"sources": "concat"}}` after steps on the sources is the step of the join in the numbers of columns.
- When several branches have choices, each model is a candidate once: branches with three and two choices give five
  candidates. They gave twelve, with the same models several times in the ranking.

### The samples that a model has seen

- `PortablePredictorPackage::influences` gives the fits that made the model and the selections that chose it.
  `training_influence` has the rows that a selection scored for a single candidate too, which chose nothing, and each
  host had to leave them out itself.

### Recipes that are now refused

- `on_missing` of a merge with another word than `error`, `warn` or `skip`. A merge of features read it as `error`.
- A parameter in `train_params` of a step and in `model_params` of its `finetune_params`. The search won, and the value
  of the step had no effect.
- A parameter that `model_params` of a search writes twice, as `{"solver": {"tol": [...]}, "solver__tol": [...]}`. One
  of the two values had no effect.
- `use_all_partitions` of `refit_params` with another value than `true`, which had no effect.

### The choices of a stack

- A stack on another stack gave other predictions from its bundle than the run did (up to 1.0 on targets with a standard
  deviation of 1.7), when `test_aggregation` read the fold models of a stack that chooses or weighs its own models: these
  models were chosen again with the scores of the outer folds. The bundle now keeps the scores of each choice
  (`stack_choices`), and a prediction makes the choice of the fit.
- `{"select": {"per_class": {"top_k": 2}}}` keeps the best models of each class, and `top_k` takes an optional
  `ascending`. They replace `fold_candidates_top_k` and `diverse_fold_candidates`, which ranked each fold of each model:
  one good fold was enough, and one model could take two places. A model now has the mean of its folds.
- `{"select": {"previous": {"exclude_classes": ["Ridge"], "stacks": false}}}` reads every model that the merge can reach,
  after a branch those of the branch, with the models that a stack before it reads already. `{"select": {"names": [...],
  "strict": false}}` leaves out the names that no model has. Both read the models of each generated pipeline.
- A ranking or a weight needs exactly one score of each model in each fold. Without `fold_ids`, a model with fewer folds
  was ranked by those that it had, and a second score of a fold counted too. `stacking_weights_for_reports` returns a
  `Result`: a model without a score in each fold had the weight of its other folds, or zero.
- The metric of the run ranks and weighs what a stack reads: `select`, a choice for each class, and `test_aggregation`.
  They used RMSE or balanced accuracy when the run said R².
- The weights of the folds in `test_aggregation: weighted_mean` are those of `w_avg`. R² below zero gave equal weights.
- `train_params` of a step also win over a parameter that `finetune_params` searches in its trials, in the folds and in
  the final model. The final model kept the last searched value.
- The name of a residual model is that of its sum. The rows of its learner, which are corrections, had it.
- `use_all_partitions: false` in `refit_params` is refused. It was left out without a word.

### The number of columns of each step, before a fit

- `node_columns` follows the number of columns through a graph: a join adds, a branch of rows keeps the columns of its
  parts, a stack counts the predictions. The host answers for each operator with a `ColumnCount`: an exact number, the
  largest number, or unknown. DAG-ML knows no operator, and what nobody declares stays unknown.
- `step_columns` gives one row for each step of a recipe, or one for each group of variants whose numbers differ. Each
  node knows the step that wrote it (`DslNodeSteps`), after `feature_augmentation` and in a branch by rows too.
- `compile_recipe_graph` gives the graph of a recipe from the names of its sources, without a dataset. It says nothing
  of the rows, the groups or the targets. `compile_training_request_with_places` replaces
  `compile_training_request_with_charts`, and `DslTrainingRecipe::step_places` replaces `after_each_step`.
- `refused_everywhere` names the step that no pipeline can pass. A largest number refuses nothing.

### New rows of a stack whose sources have their own rows

- A prediction joins the rows of each unit that the new rows name, as the training does. When they stood in the
  relations of the envelope without a cohort beside them, each row was predicted alone, with wrong values. A row without
  a unit is now refused, and a new row never takes the unit of the training row that has its name.
- A prediction runs only the nodes that the asked outputs read. A model of one source, asked alone, does not need the
  units that the final model of its stack needs.
- `ExecutionPlan::joins_rows_of_units` says whether the prediction of a row reads the other rows of its unit.

### Results of a stack with a single split

- `linked_score_summaries` accepts a stack whose folds do not hold out each row once, as with one split. The folds
  inside the refit counted as folds of the cross-validation, and the summary was refused with "primary metric must
  cover the same folds in every partition".

### One target for each independent unit

- The refusal of an independent unit whose rows have different targets names the way that keeps these rows together:
  `groups`. It advised to leave the units out, and the rows of one unit could then stand on both sides of a fold.

### Unread keys of the generators

- `_range_`, `_log_range_` and `_sample_` refuse a key that they do not read, such as `num` in a range or `nun` in a
  log range, and name the keys that they take. The recipe ran with the default of the number that was meant.
- A key beside `operations` in the long form of `concat_transform` is reported, as in each other step.

### Folds that a recipe names by a word

- `{"split": "kfold"}` needs no splitter of a host. The words are `kfold`, `stratified_kfold`, `group_kfold`,
  `leave_one_out`, `leave_one_group_out` and `shuffle_split`, with the options of scikit-learn: `n_splits`,
  `shuffle`, `n_repeats`, `test_size` and `random_state`. Without `shuffle`, the folds are those of scikit-learn.
  With it, the seed is that of the step or of the run, and the request records it. The rows of a group stay together.
- `group_kfold` and `leave_one_group_out` run when each declared group has one sample, with the folds of scikit-learn.
  They are refused only without a declared group.
- `stratified_kfold` warns when a class has fewer samples than folds, and gives each class with its count.
- `split_reads_classes` says that the host must give the class of each sample, with `set_sample_classes`.

### Stacks, empty branches and messages

- `finetune_params` on the last model of a stack searches its parameters. In each outer fold, the
  trials fit it on out-of-fold predictions made from the training rows of this fold only. The step
  was refused.
- A branch without steps, `{"raw": []}`, gives the features as they are. It was refused without a
  merge after it.
- A mean of classifiers whose fold has no training row of a class is refused before any fit, with
  the names of the fold and of the class. `DslHostNeeds::averages` tells the host to give the
  classes of the rows.
- The warning on pipelines that are not ranked, and the one on failed variants, name a step that
  several branches repeat once, with the names of the branches.
- `recipe_keywords` also lists each metric that a recipe can name, with `metric` as its place, and says whether the
  lowest or the highest value is the best.

### Pipelines scored on different rows

- When the pipelines of a choice do not predict the same training rows, the choice compares them on the
  rows that all of them predict, and a notice gives their number. Each reported score still counts every row of
  its pipeline. When fewer than half of the rows of the fullest pipeline are common, the pipeline with the
  fewest rows leaves the comparison with a warning, and the rule starts again. Before, the pipeline with
  the most rows won over better ones. `common_rows` gives the same rule to a host that ranks several runs, and
  `UNCOMPARED_ROWS` in the diagnostics names the rows that the choice did not read.
- `NativeResultsView::aggregate` of `dag-ml-results` takes rows with missing target values. Each target of a unit
  is the mean, the median or the vote of its known values, and a unit without one has no true value for this
  target. The scores are those of a target with missing values elsewhere: each target on its own cells, then their
  mean. It was refused. `GroupedPredictions::rows` gives the rows kept in each group.

### A base model as the output of a package

`PortablePredictorPackage::with_output` names a model whose predictions another model reads as the output.
The package keeps the recipe, the scores and the fitted states of the run, and `run_output_bindings` keeps its outputs.

### Rules on the rows of a dataset

`DslDatasetRows` gives the decisions of a recipe on the rows of a training in their order: rows without a
target or a group, rows that stay together, folds from a list and the rows of the test. A host edits its data and
calls it. `take_first_steps` takes the first step of a source out of a recipe.

### Stacks over sources that lack samples

`TrainingDataFacts::absent_samples` names the training samples that each joined source lacks. The
models of one source below a stack then get the `prediction_availability` contract of the graph, and
`RuntimeDataProvider::source_presence` gives the samples that a source has when the run predicts new
ones. A stack that also reads a model of other columns is refused.

When an independent unit has several rows, and each row has one source, no row has a prediction of every
source. The final model of such a stack now reads, in each row of a unit, the mean prediction of the unit by
each first model, or its most frequent class. Before, it read 0 for the sources of the other rows of the unit.

### Copies after an augmentation

A plan with a sample filter after an augmenter that appends rows was refused. The filter now removes
the copies of the rows that it removes, and names them in `removed_sample_ids`.

### `merge: all` after branches that hold only a model

Each branch gives its columns to `merge: all`, as in nirs4all 1.10.0: two branches with one model each, on
5 columns, give 5 + 5 + 2 columns. When no branch had a step, the next model read 5 + 2 columns, and 15 + 2
with a step between the merge and the model. These recipes give other numbers. A recipe with a step in one
of its branches does not change, nor one without a branch.

### Steps after `merge: all`

A residual model, or a step before the final model, can follow `merge: all`: it reads the features and
the predictions of the branches. Before, only one model just after the merge could.

### Options and scores

- The branches of a list are named `branch_0`, `branch_1`, as in nirs4all 1.10. They were `choice0`, `choice1`.
- `action: replace` of `feature_augmentation` drops the earlier views. They stayed in the input of the model.
- `group_features` and `group_target` of a split: `GroupValues` in the parameter `group_values_v1`.
- `by_source` reads `target_policy: complete`, the rule of every model.
- A merge names a branch also when a model that reads the branches stands between them.
- A training of two or three samples is accepted. Four were needed.
- The models below a stack of regressors have the metrics of a regression. They also had those of classes.

### A final model for each written model

`execute_ranked_training` refits the best variant of each final model that the recipe writes: one
after the other, in the branches of a branch without a merge, or in each source. The variants of
a choice stay candidates: the best one is refitted, or the `top_k` best pipelines of the recipe.
The other models come as `RankedTraining`, with their rank. The validation rows still choose the
first one. Before, only the best model of the recipe was refitted.

### A group without a training row in a fold

A recipe with one model for each group was refused when a fold had validation rows of a group and
no training row of it. The fold now leaves these rows out: the other rows give the scores, and
the final model of the group learns from its rows. A warning gives the number of rows that no
fold predicts, and `UNPREDICTED_ROWS` in the diagnostics of the outcome repeats it. A
recipe whose folds predict no row at all, or whose group model has `finetune_params`, is refused.

### A model on each source

A branch by source with a model at the end of each list, without a merge or with `merge: auto`,
`true` or `concat` as the last step, gives one candidate for each source, which reads this source
alone. It was refused. One model just after a branch by source without a merge is the model of
each list. A choice in the list of a source gives candidates of this source only: the models of
the other sources are not repeated.

### A choice in each group

A choice inside a branch by metadata was refused, and one inside a branch by source gave the same
operator to every source. Each group now chooses for itself: the choices of the groups are
combined, as those of two steps are, and the best combination is the final model. More than 100
variants come with a notice that gives their number.

### Grouped samples without folds

A recipe without a splitter on samples that share a group, an independent unit or an origin was
refused. Two folds now alternate over these groups, as they do over the samples without groups,
and the final model learns from every training sample.
`KFoldSpec::split_blocks_in_input_order` makes the folds.
With one model for each group of a branch, they alternate inside each of these groups.

### The order of the rules on a dataset

`DslHostNeeds::dataset_rules` lists the rules of a recipe that change its dataset before the
training, in the order that every host applies: validation rows, test rows, transfer, groups,
folds, task, repetitions, `exclude` and the cut of the target.

### Two splitters

`DslHostNeeds::test_split` is the first of two splitters before the models. A host applies it with
`DslTrainingRecipe::without_fold_split`: the rows that it holds out are the test rows, and the
second splitter makes the folds of the others. Such a recipe was refused.
`DslHostNeeds::compares` says whether a recipe has choices or a search.

### `finetune_params` of any model

A model with `finetune_params` can be in a branch, before another model, below a stack or a mean,
or in a branch by metadata, and several models can have a search. A model below a stack is also
fitted inside the training rows of each outer fold: each of these fits has its own search, on its
own training rows. `FoldSearch::fold_id` can then name such an inner fold. The final model of a
stack and a residual model have no search. Before, only one model at the end of a recipe had one.

### Steps between a merge of predictions and the final model

Steps after `merge: predictions` read the predictions as features: a scaler or a projection and
then one or more models, or the base and the learner of a residual model. The merge becomes a
`prediction_join` node with a data output. It has the inner folds of a stack, and the steps after it
run in the outer fold, so they learn from predictions of rows that the branch models did not see.
A controller of this node kind receives `stacking_features` and returns the table. Before, a step
there was refused. `exclude`, an augmentation and a search of the final model stay refused after it.

`{"merge": {"branch": "auto"}}` is read as `{"merge": "auto"}`, as the reference of the SDK says.

### Forms of a branch and parameters of a fit

- The `train_params` of a residual model reach its learner, and those of the final model of a stack
  reach this model. They were stored and not used, without a word.
- `{"branch": {"_or_": [[a, b], [c]]}}` chooses between the steps `a, b` and the step `c` of one
  branch. The training route read `a` and `b` as two branches.
- A branch without steps gives the features that enter the branches. It was refused.
- The steps of a branch by metadata can transform the target before the model of each group.

### A model after any branch without models

A model after an open branch is copied into each branch when no branch has a model of its own. The
steps can transform the target, exclude rows, or join a nested branch or several sources. Before,
only transforms could precede it.

### More means of models

`merge: mean` counts every model of its branches once: a branch can have several models, and can
`exclude` rows that its models do not learn from. A model before the branch is another final
model.
### Metrics

Every metric of nirs4all 1.10 is a metric of DAG-ML: it selects models, ranks the rows of a result
and is in the scores that a reader computes from the stored predictions. The values are those of
scikit-learn, or the definitions of nirs4all 1.10 for `bias`, `sep`, `rpd`, `consistency`, `nrmse`,
`nmse` and `nmae`. A metric without a value is absent. `bias` has no direction, so it selects nothing.

### Forms of a recipe

- A `by_metadata` branch takes `values`, the values of the column that each group joins, and
  `min_samples`, the training rows that a group needs. `MetadataBranch::leaves_out` receives the number
  of training rows of each value.
- A merge of sources takes `stack`, `dict` and a list of sources. `DSL_STACK_METADATA_KEY` names the
  array of a stack on its join. `output_name` is a label. `weights` is refused.
- `split_params` beside `split`, `name` beside `branch`, `train_params` of a residual step beside
  `residual`, inside it or beside the `model` of its learner, and the names of samplers and pruners in any case.
- A dictionary in the `train_params` of a search reaches the model as written, and the record of a trial
  has the training settings.
- A `by_tag` branch reads one of several named filters of the `tag` step before it. A filter without a name has the
  one of its class, as in 1.10 of the Python SDK: `{"by_tag": "SpectralQualityFilter"}`.
- `{"merge": {"concat": true}}` puts the rows of a branch by metadata, by tag or by filter back together, as
  `{"merge": "concat"}`.
- A step that holds only `_comment` or `name` is refused by this name.
- A join of the views of one source before its model had an ID with refused characters.

### Fitted states as bytes

A fitted state stays bytes from the controller that exports it to the one that reads it:
`StateBytes` shares one memory between the outcome, the package and the replay, and computes its
SHA-256 once. `export_artifact_payload` returns it and `hydrate_artifact_payload` receives it. In
JSON a state is base64 instead of a list of numbers, so the execution bundle is version 3, the
initial refit package version 2 and the bundle of a target refit version 4. The signed content of
these contracts leaves the bytes out, because the signed record of each state has its SHA-256
and its size. `without_states` writes a contract without them, for a host that keeps the bytes
beside its JSON, and `from_json_beside` reads it. The roots of the facets of an archive do not
repeat the states, which are its binary members. Bundles of version 2 and their archives are
still read, and keep their fingerprints.

### New rows read by the models of the folds

With `"test_aggregation"` in its merge, a stack reads new rows with the base models of the folds:
`mean`, `weighted_mean` by their validation scores, or `best_fold`. Without the key, it reads them
with the base models fitted on all the training rows, as before. The scores of the
cross-validation do not change. The bundle has the models that the rule reads, and their records
have a `fold_id`, which the list of the state members of an archive repeats. `NodeTask` has
`keep_fold_model` in FIT_CV when the controller must return its fitted state. A fit without folds
refuses the key.
These models keep the parameters that their fold chose, or that `refit_params` replaces in the final
model: `fold_model_params` in the metadata of the bundle has them. The steps and the residual model
that follow the merge read the same predictions.

### Missing values

A cell of the features can be NaN, which is a missing value: numeric views, the rows of a
prediction and their fingerprint accept it. An infinite value and a missing target stay refused.
`na_policy: replace`, beside a `preprocessing` or a `model`, puts `fill_value` (default 0) in the
place of each missing value that the step reads, in its fits and in its predictions. The node has
it as `FILL_MISSING_PARAM`. It had no effect.

### Options of a step

`ignore_repetition`, beside `split`, is an option of the step and no parameter of its splitter. It
has no effect, and a warning says so: the rows of one sample stay in one part of each fold.
Neither it nor `variation_scope` of `sample_augmentation` was accepted. The scope is
`SampleAugmentation::variation_scope`, for each augmenter that does not write it: the host applies
it, because an augmenter can have no parameter of this name. `force_layout: 2d` of a model is in the parameters of its node, for a network
that would get its rows in another shape. `finetune_params` says what to write in the place of
`sample` and `n_jobs`. `class_vocabulary::valid_probability_row` is
public: a host reads the probabilities of a classifier with the rule of the scores.

### Copies in the dataset

`TrainingDataFacts::copied_rows` says that the dataset has copies of some training rows. They are
in no relation and in no fold, and the data provider adds them to each fit of the row that they
copy.

### One class in the training rows

A classifier runs when its training rows have one class. It then predicts this class. It was
refused, as a vocabulary needed two classes. The results read its only probability as the one of
this class, and not as the one of the second class of two.

### Independent units that count once

`TrainingRequest::count_units_once` takes the `independent_unit_id` of the sample relations
and signs an `experimental_unit` descriptor. Each row of a unit then weighs 1/n in every fit,
where n counts the rows of the unit in this fit, and the reports, the selection and the search
read one prediction for each unit: the mean of its rows, or the majority class. A controller
that learns from the rows and has no `supports_sample_weights` is refused by its name, and so
is a unit with two target values. The averages `avg` and `w_avg` over the folds have their
scores by unit too, for the validation, training and test rows. `NativeResultsView` reads
them with `attach_independent_units` and `show_unit_scores`.

### Parameters of the models of a stack and of a search

- `train_params` of the model above a stack, and of the learner of a residual model, now reach
  it in the folds, in the inner folds and in the search. Before, only the final fit had them, so
  the validation scores were those of another model.
- A search with a condition (`when`) can choose other parameters in a fold than for the final
  model. Such a run was refused with `training outcome lineage does not match node plan`.
- Groups whose names are decimal numbers are ordered as numbers, as whole numbers are: `2.5`
  comes before `10.0`. The folds of a splitter by groups are then those of scikit-learn.
- `failure_warning` is public: a host that runs several recipes uses the same sentence.

### The validation that a dataset declares

A recipe with a splitter runs on data that declare folds: the splitter wins, and a warning gives
the number of folds. It was refused. `DslHostNeeds::validation` says what the rows are that a
dataset keeps for the validation: one fixed fold without a splitter, and otherwise test rows, or
unused rows when the dataset has its own test rows. `refit_scope` of `TrainingDataFacts` keeps the
validation rows of the only declared fold out of the final model.

### A predictor that is opened once

`OpenPredictor` checks the plan of a loaded predictor and gives its fitted states to their
controllers once. `predict` then answers for each batch of rows, and `replay` signs the same
answer as a `TrainingReplayOutcome`. Each batch still checks its request, its rows, their
targets and the names of the rows that come back. `close` releases the states.
`execute_loaded_predictor_replay` opens, replays one batch and closes. A controller must keep
a state until it is released, because several batches read it.

### Rows that watch a training

`watching_share` reads `validation_split` and `patience` of a model, and `watching_rows` draws
the training rows that watch its fit: with a seed, by class for a classifier, and with the
rows of one sample, origin or group on the same side.

### Step of a transfer

`DslHostNeeds::transfer` holds the options of `auto_transfer_preproc` and the steps before
it. The host chooses the steps, and `DslTrainingRecipe::with_transfer_steps` writes them in
its place. `DslHostNeeds::splits` says whether a step of the recipe makes the folds, also one
inside a choice or a branch.

### Charts of a recipe

`DslTrainingRecipe::charts` lists the chart steps, such as `chart_2d`, `fold_chart`,
`exclusion_chart` or `fold_<column>`: the chart, the metadata column of its colours, and whether it
shows the rows that `exclude` removed. A chart can stand after any step.
`compile_training_request_with_places` gives, for each pipeline of the request, the nodes whose
output each chart shows and the nodes before it. `without_charts` gives the recipe to train, whose
request is the one without charts.

### Names and rows of a search

`tuning.space`, `tuning.force_params` and `when` take the names that a user writes: `alpha`,
`ridge__alpha` and `ridge.alpha` are one parameter of a pipeline whose model is `ridge`. The
trials, the best parameters and the refusals show the written name. Two names of one
parameter are refused. When the model has a parameter `model`, as a fusion that ends with a
ridge, `model__alpha` is in this one. `DslStepNames` gives the path of a name. `StructureSearch::new` takes
the recipe in place of its `tuning`.

`tuning.score_sample_ids` names the training rows that score the trials. No trial and no
final model learns from them. They take the place of the folds, so a splitter or declared
folds beside them are refused. `DslTrainingRecipe::for_other_rows` removes them from a recipe
that is trained on other data.

`tuning.metric` can be a measure of the prediction intervals: `conformal_mean_width`,
`conformal_median_width`, `conformal_mean_interval_score` (also `conformal_interval_score`),
`conformal_abs_coverage_gap`, `conformal_missed_rate` or `conformal_observed_coverage`. Each trial
predicts the training rows of `calibration_sample_ids`, which no model learns from, takes from them the
radius of the `coverage` (0.9), measures the intervals on `score_sample_ids`, and drops the
calibrator. The calibration rows are then in no score of the results. `HostHpoSearchRequest::intervals`
carries the objective.

The two widths read the calibration rows alone, so they need no `score_sample_ids`: the calibration
rows are then the validation rows of the only fold. With `score_sample_ids`, a warning says that these
rows do not take part in the choice. A warning also says that the coverage gap, the missed rate and the
observed coverage rank the draw of the score rows, since every trial has the asked coverage by
construction. `DslTuningOptions::rows_notice` says which rows chose the parameters.

### Words for the steps of a recipe

`step_words` gives one text for each step of a recipe, `variant_changes` what a variant changes from the
first one (`step 3 (ridge): alpha 10, was 0.1`), and `step_text` the steps before a model of a graph on one
line (`detrend>[snv | msc>detrend]>scale`). They come from nirs4all-core, with the same texts.

### Independent samples

`independent_samples` counts the rows that share no sample, origin, group or unit, directly or through
other rows.

### Weights of the folds

`diagnostics.fold_weights` of a training outcome (`FoldWeights`) gives the part of each fold in the
`w_avg` predictions of the train and test rows. They sum to 1.

### Workers, stop and resume of a training

`execute_ranked_training` takes a `TrainingSupport`. Its `workers` compute the folds of the
candidates in threads, one fold each, or one candidate each when a step reads out-of-fold
predictions. The run then takes their results in its usual order, so the scores, the ranking,
the lineage and the signed outcome are those of one worker. `worker` prepares each thread
for the host. The parallel scheduler of a signed request uses the same workers. The refit and
the trials of a structure search stay on the thread of the run.

`RunCheckpoint` is a file that keeps each finished fold. A training that finds it takes the
finished folds from there and computes the others. Another recipe, seed, dataset, set of
folds or library version is refused, with the difference in the message. A line that a crash
cut is dropped, and a damaged file is refused.

`observe_tasks` calls a `RunListener` after each finished task, with the node, the phase, the
variant, the fold and the number of finished folds, and asks it whether to stop. A stopped
run gives `DagMlError::RunStopped`, code `run_stopped`, and no outcome.

`RuntimeDataProvider` requires `Sync`, `ScopeOptimizer` is a `Fn + Sync`, and
`RuntimeController` has `take_notes` and `record_notes` for what a call says beside its
result. `NativeTrainingScheduler` is gone.

### Word of a transfer search

`recipe_keywords` lists `auto_transfer_preproc` and its options. The host replaces this step by
the steps that it chooses, before DAG-ML reads the recipe.

### Time of a run

A run checks its folds once and not at each step of the plan. With 2,000 rows this was
about a quarter of the time of a run.

### Training average of a base model

The averages `avg` and `w_avg` of a base model of a stack over the training rows read the
models of the folds of the run only. They also held the models of the folds inside each
training part. No choice reads these averages.

### Task of a recipe

`DslTrainingRecipe::task` gives the task that the models of a recipe learn: a regressor
learns the measured values, and a classifier the classes. When no model says it, the metric that
ranks the models does. A task that the dataset declares
wins, and a recipe that contradicts it is refused. In a choice between regressors and
classifiers without a declared task, `nearest_class` says that a regressor predicts the
nearest class. A classification can have several targets, but for a stack of classifiers.

### Steps before a split

The steps before a splitter are in `split_steps_v1` of its parameters, bound to their
operators: the host gives the splitter the spectra after them. `split_after_steps` is now
true only when these steps are no single chain. Choices that give different folds are
refused, because their scores do not compare. A split can stand between a tag and its branch.

### Models between a branch and its merge

`{"branch": [["A"], ["B"]]}, {"model": M}, {"merge": "features"}, {"model": N}` runs `M` in
each branch, as an output of its own, and `N` on the joined features. A choice can hold a
model with `finetune_params` and a model without a search. A merge of classifiers ranks
their models by `roc_auc`, `log_loss` or another metric of the class probabilities. A row
without a target is left out of these two scores.

In `finetune_params`, a parameter `{"dict": [[0, 1], [1, 40]]}` is one value: a dictionary
whose keys are not names, such as class weights.

### Rows of a training outcome

A `TrainingOutcome` in memory has `fold_predictions`: the scored predictions, targets
and class probabilities of each variant and fold, with every partition of the selected
variant. The stored and signed outcome is unchanged and does not hold them.

With an external test cohort, a stack of the training DSL also predicts the test rows
in each fold, each time with the branch models of that fold.

`FoldPredictions` compares its values with `==`: an outcome in memory differs from the
same outcome read from its JSON, which has none.

### What a recipe needs from its host

`DslTrainingRecipe::host_needs` names the parts of a recipe that need something from
outside: the step with the splitter or a file of folds, the first step on the target, a
search, a stack, a residual model. A host that applied a step itself, such as the folds of
a file or a cut of the target into classes, gives it back in `applied_steps` of the data
facts: it has no node, and the signed recipe keeps it. `DslTrainingRecipe::trained_pipeline`
gives the number of the pipeline that a trained graph comes from.

`DslHostNeeds::target_source` is the position of the source that a transfer step fits against, so the host
knows which other source the recipe reads. It takes the place of `reads_target_source`.

It also gives the `exclude` steps before the first model, each a `DslExcludeStep` with its
filters and its mode. A host whose filters read the metadata alone can remove their rows
before the folds, and gives the step back in `applied_steps`.

When a splitter gives rows to no fold, the final model does not learn from them either. The
split has `refit_scope: fold_rows`, and a warning gives their number.

A node that cannot compute a test row lists it in `rows_without_prediction` of its result,
with the reason, and gives any value for it. The run goes on with the same data. At the end
these rows leave the test predictions and scores of the outcome, which lists them in
`test_rows_without_prediction`, with a warning.

The group of a row in a branch by metadata is the same for `1`, `1.0` and `"1"`: a whole number
in a column of floats loses its `.0`, as in the text of IO.

When the test rows have no value for one target, they still have the scores of the other
targets, and the mean is over these. Before, the scorer refused such a report.

**Breaking:** `refit` has no list form and no `ranking`, which was always `rmsecv`, and
`approach: individual` of a search is `single`. `SplitInvocation::refit_sample_ids` and
`ExecutionPlan::refit_sample_ids` give a `Vec`.

### Views

- A training recipe keeps the views of `feature_augmentation` apart: the next steps read
  each view alone, with a state for each, until a model or a merge joins them. `action`
  tells which views an operator reads: `add` every one, `extend` the first one. After
  `replace`, the earlier views reach the model as they are. The three actions gave one
  graph, in which the next step read the joined columns. The joins name their columns in
  `dsl_views` of their metadata, for the nodes that read them.

### Order of the groups

- `group_codes` of a split task sorts groups named by whole numbers as numbers: 2 comes before
  10. They sorted as text, so `GroupKFold` put groups of one size in other folds than
  scikit-learn does with the same numbers. `group_ranks` is this order. Folds of groups with
  other names do not change.

### Repetitions

- A training recipe accepts `rep_to_sources` and `rep_to_pp` as its first step, or just after
  the split. `repetition_step` gives the step to the host, which puts the repetitions of each
  sample side by side and names the step in `repetition_step` of the data facts.
- `NativeResultsView::aggregate` adds one row beside each scored row, with one prediction and
  one target for each sample of repeated rows: `mean`, `median` or `vote`, with or without
  the outliers. The new rows have `aggregation`, with their level, and a fold name that ends
  in `_agg`. Summaries and selections do not read them. `source_fold` gives the fold of the
  row that such a row aggregates.
- A branch by a metadata column that the data does not have names the columns that exist.

### Refusal of a training recipe

`DagMlError::is_unsupported` is true when the recipe is valid and this version does not
run it, and false when the recipe is wrong. `TrainingRecipeRefusal` holds the same answer
in `unsupported`. A recipe with two splitters, and a filter or a merge after an augmentation that
adds rows, are of the first kind. `DEFAULT_ROOT_SEED` is public: the one seed of a run
without a seed.

A training outcome checks each part once. A run of 2,000 rows spent most of its time in
repeated checks of the same scores.

### Recipe generators

`resolve_presets` replaces the `_preset_` names of a template, and
`unmatched_constraint_members` names the members of `_mutex_`, `_requires_` and
`_exclude_` that match no choice. A training request records these in
`dsl_survivors.warnings`. `recipe_keywords` publishes the words of the recipe
language with their place, status and a short text.
`OrderedTemplate::compile_recipe` and `estimate_recipe` are public.
`DslTrainingRecipe::pipeline(index)` gives the recipe of one generated pipeline alone.

A `_chain_` with `count` in a training recipe keeps its first choices under the
seed of the run. That seed made it a random draw. A `_seed_` beside `_chain_` still
does.

### Several sources

The data facts of a training recipe name the sources whose columns stand side by side
in the one matrix of the request: `joined_sources`. A transform then reads each source
alone, and learns from it alone, until a merge of sources, a merge of features or the
model joins them. `{"branch": {"by_source": true, "steps": ...}}` gives one list of steps
for every source, or one list for each source by its name. `merge` with `sources` and
`merge_sources` join the sources before the next step. A node that reads some sources has
their names in the metadata entry `dsl_sources`, one for each data input. With one source
the graph is the one of the same steps without a branch.

`missing_source_policy`, beside `by_source` or in the options of `sources` of a merge, says what
a source gives for the samples that it lacks: `error`, or `zero_with_indicator` for zeros and one
more column for each source. The host does it, and writes `presence_columns` in the data facts;
`fills_missing_sources` of `DslHostNeeds` asks for it.

### Names of samples

**Breaking:** the name of a sample, observation, group, repetition or target is any
text of 1 to 128 characters, not blank, without control characters: `Blé dur 12`,
`Lot 1 é/1`. It is compared byte for byte and never changed, so `Lot 1` and `Lot 1 `
are two names. The IDs of nodes, folds, controllers, variants, runs and artifacts
keep the letters of ASCII, digits, `_`, `-`, `.` and `:`. The JSON schemas say the
same, with the aggregation schemas of versions 1 and 2. Version 0.12 refuses an
archive with a new name; names that were valid keep their bytes and fingerprints.

### Cross-validation and refit

Data edges now carry the separately attested external test cohort through
transforms and feature joins alongside fold training and validation.
Controllers can predict the held-out rows with each fitted fold model
without a refit. Only validation contributes to model selection.

The payload of `execute_cv_refit` (CV then refit in Python) and of
`execute_phase_in_process` has `node_timings`: the time of every controller call,
with its node, phase, variant and fold, for all the variants. The bundle of the CLI
does not have it.

When a variant of a search fails, the message ends with the ID of the variant and its
parameters. The kind of the error is the same.

A search goes on without a variant whose operator fails in a fold of the
cross-validation, for example 35 components with 20 bands. The variant is left out
as a whole: no score, average or prediction. The host says that the operator failed:
`raise dag_ml.OperatorFailure(...) from error` in a Python callback, the code
`operator_failure` in the error frame of a process adapter, the status
`DAG_ML_STATUS_OPERATOR_FAILURE` (3) of `invoke` in the C ABI, an `Error` with
`code: "operator_failure"` in JavaScript. A model with a prediction that is not finite,
even for one row, failed too; JSON hosts write it as `null`. A host tuning search goes
on after such a trial. Every other error stops the run, and so do a failed refit, a
search with one variant and one without a scored variant (first error).
`ScoreSet.failed_variants` lists the variants with their choices and errors, and a
sentence is in the `warnings` of `TrainingOutcome` and of the Python results. The
metadata of a CLI bundle have it too. The seeds and the IDs that depend on the
position of a variant are those of the search as it was written.

`TrainingOutcome.variant_records` and the Python results have one record for each
variant of a comparison: its ID, its choices with the operators and the parameters,
`scored` or `failed`, and the time of its cross-validation. The metadata of a CLI
bundle have the records without the time. The IDs, seeds, scores and fingerprints of a
training outcome are the same as before. The message about a failed variant does not
name the joins of columns any more, and writes a label between quotes.

A training recipe can have `tuning` beside `dsl`: one search over the generated
pipelines and the numeric parameters of their models, with the names of the Python
SDK. `compile_training_request_with` checks it, and `StructureSearch` runs it with an
optimiser of the host: the same folds for each trial, the mean of the fold scores, no
failed or pruned trial in the ranking, the first trial for a tie. The ordinary training
then fits the winner. `variant_records` has one record for each trial, with its `score`
and the new status `pruned`, and `diagnostics.tuning` a signed summary.
`compile_training_request` and `dag-ml-cli compile-training-request` refuse such a
recipe: they have no optimiser. A recipe without `tuning` keeps its request and its
fingerprints.

A model step of a training recipe can have `finetune_params`, with the names of the
Python SDK: one search of its parameters for each outer fold, on inner folds of the
training rows of that fold, and one for the final model. Each outer fold is fitted with
its own winner, so its score did not take part in the choice. `execute_training_with_search`
takes one optimiser for each search from the host; `execute_training` refuses such a
request. `TrainingOutcome.fold_searches` has the winner and the trials of each search,
outside the fingerprint.

A search without `engine` uses `n4m`, the optimiser of Methods. `engine: optuna` leaves the
proposals to a Python host. The recorded recipe names the engine, and the result also the
sampler and the seed. `sampler: grid` tries each point once and needs no optimiser.
`binary` is the sampler `ternary` of Methods. The
options `phases` and `force_params`, choices of any type, the short forms
`["int", 1, 20]` and `["float_log", 0.001, 10]`, `sorted_tuple`, `when` and `when_not`
are those of the Python SDK. `tuning` can change the parameters of any named step, or
the step itself. `finetune_params` takes `train_params`, and `approach: single` for one
fold drawn as `ShuffleSplit` of scikit-learn. `refit_params` in a
model step are the parameters of the final model only.

**Breaking:** `DslOperatorBinding` has a new field `searched`: each parameter of the
operator that a search or `refit_params` changes, with its values.
`StructureSearch::run` takes a function that makes the optimiser, called only when
the search needs one, and an optional `SearchCheckpoint` to continue a search that
stopped. `VariantRecord.params` and `FoldSearch.optimizer` are new.

A training recipe with `branch`, `merge: predictions` and one model is a stack: in
each fold the final model learns from predictions of the training rows by branch
models that did not see them, on two inner folds that keep groups whole. The refit
reads the predictions of the outer folds when they hold out every row once
(`stacking_refit_oof: outer_or_inner_v1`), else those of two inner folds. The columns
follow the written order of the branches. **Breaking:** the request of such a recipe
changes, and before the final model learned from the rows that it was scored on.
A stack after a branch by filter, tag or metadata, and an augmentation before a stack
are refused.
After a splitter, a stack or a residual model whose samples each have their own group
stopped with "grouped samples require a group-aware inner CV policy"; it now runs.

The branch models of a stack can be classifiers: the final model learns from their
class probabilities, never from class numbers. With two classes it reads the
probability of the second one, with more classes all of them, in the order of the
classes. Each branch model has a further prediction port `proba` for them.
`TrainingDataFacts` has the optional field `sample_classes`, the class of each training
sample, and a stack of classifiers needs it. Rows without groups go to the two inner
folds class by class, so other names of the classes give the same folds. A recipe is
refused before any fit when a fold, or one of its inner folds, trains without a class.

A stack can be a branch model of another stack, or be followed by `merge: predictions`
and one model: each fit makes two inner folds of its own training rows, at every level.
Rows that are too few for that are refused before any fit. `merge: mean` over a branch
that is a stack is refused.

The entries of `merge: {"predictions": [...]}` choose models: `branch` with `select` as
`best`, `{"top_k": 2}` or a list of model names, and `aggregate`. An entry without `branch`
names models anywhere before the merge, so a stack needs no branch. A choice by score uses
the inner folds of the training rows. A model of the branch that no entry reads is not
trained, and a notice says so.

`merge: all`, or `include_original: true`, gives the final model the features beside the
predictions: the original features, those of the branches, then one column for each
prediction. The node has `stacking_original_features: true` and reads them at its data port
`x`; the port `x_original` of the other stacks only gives the rows and their targets.

**Breaking:** a merge of features with `include_original` puts the original features first,
as the Python SDK does. They came after those of the branches, which changes a model that
depends on the order of its columns, such as a random forest.

A branch that `merge: {"features": [0, 1]}` does not name does not run, and a notice says so.
It stopped the recipe with "training needs exactly one terminal model".

A second stack may read a base model that its first stack does not read, after a common step
such as a scaler. The run stopped, because that model did not receive the output of the step.

Each model that no later step reads is a final model, with its own scores and rank:
`[PLS, Ridge]` gives two pipelines, and so do two models after one merge or a residual
model after another model. The best one is refitted. A step after the last model changes
nothing: a notice says so, and `y_processing` or `exclude` there is refused.

`merge: mean`, or `average`, ends a training recipe: the output is the mean of the
models of the branches, one each, and nothing is fitted after them. For classifiers it is
the class with the highest mean probability, also written `proba_mean`.
The mean, and the joined models of a branch by metadata, also give class probabilities
beside their classes, for the scores that read them and for new rows. The class of a mean is
the one that names its column, no longer the number of the column: the classes 3 and 7 stay
3 and 7.
`{"predictions": "all", "aggregate": "mean"}` is the same merge. An `aggregate` that a
merge does not read is now refused; it was ignored with a warning. `weighted_mean` over all
branches, and a step after the mean are refused.

`fit_on_all: true`, `keep_in_oof: false` and `cascade_to_augmented: false` are refused with
the reason of each: a step learns from training rows only, a score counts every validation
row, and an excluded row never trains by a copy. The opposite values say what runs anyway
and are accepted.

With one fold, a training whose structure was chosen by a search on that fold no longer
has `holdout.independent_test: true`. The searches of the Python SDK change too.

The CLI and Python executor retain the original fold results used to rank
variants. Each selected variant continues to refit in its own run context,
so stochastic models publish the same predictions that determined selection.
Without validation scores, an operator sweep still fits and refits all its
operators. Native training also keeps the original parameter or operator execution when an
explicit rank is requested. Reconstructed HPO studies still have to match
their recorded validation evidence.

The Rust `RuntimeController::retain_run_resources` hook now receives an
optional variant ID alongside the run ID. Controllers that retain feature
buffers across phases must scope their leases to both identifiers so that
discarded variants can release their buffers while the winners remain live.

The file of `--node-results-output` now also lists the results of the variants
that were not selected.

`cv_scores` and `cv_fold_count` of a model that feeds a stack count the folds of the
cross-validation, no longer the inner folds that serve the stack.

### Copies of training rows

**Breaking:** the step `{"sample_augmentation": ...}` of a recipe reads its options and
refuses the others. The mapping has `transformers` (one augmenter or several), `count`,
`selection` (`random` or `all`), `random_state`, and `balance` with one of `target_size`,
`max_factor` or `ref_percentage`. One augmenter alone is a list of one.
The step is one node with the parameter `sample_augmentation_v1`; a host admits each
augmenter by its path. An option beside a single augmenter was a parameter of the
augmenter; it is refused. The step `{"kind": "sample_augmentation"}` is unchanged.

`SampleAugmentation::runs` says which original gives each copy, with which augmenter and
which seed. The seed depends on the sample, on the number of the copy and on the place of
the augmenter and of the step; the order of the rows and the fold do not change it. The
fit observation of an augmenter names the original of each copy in `origins`; without it,
there is one copy of each original, as before. A recipe can have several steps, and each
one copies the originals only.

`balance: y` or `balance: <metadata column>` counts the training rows of each fit and adds
copies of the small groups. Each original of a group gets the same number of copies, or one
more. Without a size, a group gets as many rows as the largest one has.

`balance: y` also takes a numeric target: `bins`, `binning_strategy` (`equal_width` or
`quantile`) and `bin_balancing` (`sample` or `value`). The host gives the interval of each
row; `BalanceRows` holds it. **Breaking:** `SampleAugmentation::runs` takes a
`BalanceRows` in place of the labels. The base seed of an augmenter can be its
`random_state`, for an operator of a host library.

### Refit of a recipe

**Breaking:** `refit` of a training recipe is a `DslRefit`: `true`, `false`, or
`{"top_k": 3}`, which refits the three best pipelines after one
cross-validation. `execute_ranked_training` gives the outcome of the winner and one for each
other rank, with its own bundle. When fewer pipelines have a score, all of them are
refitted, and a warning gives the two numbers.

### Options beside an operator

A training recipe reads these keys beside an operator. It refused them, or ignored
`train_params`.

- `train_params`: parameters of every fit of the model, over those of the operator.
- `refit_params`: parameters of its final fit only. `"warm_start": true` with
  `"warm_start_fold": "fold1"` starts this fit from the model that the fold learned.
- `fit_inputs`: the same as `fit_inputs` in `params`.
- `force_layout`: `2d` only, the table that every operator receives.
- `group_by`, or `group`, beside `split`: the metadata columns of the groups that a fold
  must not separate. `DslTrainingRecipe::split_groups` gives the names, and the host
  declares the groups in the relations of the data. Before, the splitter received the key
  as a parameter of its own.

`recipe_keywords` lists them, with the options of `sample_augmentation`.

The owner of a splitter now decides if it can come after other steps, with
`DslOperatorBinding::split_after_steps`: a splitter that reads no features gives the same
folds there.

### Final model from the weights of a fold

`"refit_params": {"warm_start": true, "warm_start_fold": "fold1"}` names one fold.
`NodeTask::warm_start_fold` gives it to the FIT_CV task of this fold and to the REFIT task of
the same model, and the controller carries the fitted state from one to the other.
`DslOperatorBinding::warm_start` asks the owner to refuse an operator that cannot continue a fit.
A fold that does not exist, a recipe without folds, a model of a stack that reads out-of-fold
predictions, and `finetune_params` in each fold are refused, with what to write.

### Values for each source

`DslOperatorBinding::source` gives the position of the source that a step reads and the number of
sources, so that its owner can read one value for each source.

### Several tags in one step

`{"tag": [filter, filter]}` and `{"tag": {"name": filter, "other": filter}}` are one step for each
filter. Each one learns from the same rows, because a tag removes none.

### Weighted mean of class probabilities

`aggregate: weighted_mean` over classifiers counts the models equally, because class probabilities
have no validation score, and a warning says it. It was refused.

### Test rows without a score

`FoldPredictions` has a second field, the test predictions of the selected variant that no
target scores. The Python results keep such a `test` row: its `y_true_mask` is false for
every value, and it has no test score.

### Optional ONNX graph admission

Enable the `onnx-linear` feature on `dag-ml-core` to inspect one closed
float32 point regression profile. The graph contains an ONNX ML
`LinearRegressor` optionally preceded by a `Scaler`. The two operators
preserve physical row order. Inspection checks graph structure, tensor
shapes, fitted attributes and the profile's exact encoding. The caller
supplies inference. The default build has no protobuf dependency from
this feature.

### Single precision class probabilities

Rows of a classifier that returns `float32` probabilities sum to one only
within `float32` rounding. They are accepted up to 0.000345, the value above
which `log_loss` of scikit-learn warns, and so are their means over folds and repetitions. Version 0.12.1
refused them from 0.000001, and from 0.00000001 for a source that some samples
lack. One limit applies to every row, because a mean of `float32` rows is no
longer a `float32` value.

### Class probabilities in replays

Replay outcomes V3 carry the class probabilities that a classifier controller
returns, in an optional `classification_probabilities` list. Replays of other
models keep their bytes and fingerprints.

### Prediction and score references

Multi-target binary classification can declare its hard decisions through the
graph's `classification_report`. Balanced accuracy, accuracy and weighted F1
are the means of the target scores.
Each linked result retains its sample and target axes, component scores
and hard decisions. See [binary indicator classification](docs/contracts/README.md#binary-indicator-classification).
A refit that runs apart from cross-validation, and the selection between candidates, use the same score.

A graph can declare a regression with the metadata `prediction_task:
"regression"`. Its score set then holds no accuracy, balanced accuracy or F1.
The other scores keep their values. Without the declaration nothing changes.
See [declared regression](docs/contracts/README.md#declared-regression).

Native results V2 support an optional `dag-ml.score-links.v1` profile.
Each displayed score links to an exact report, including untagged summaries.
Rust callers constructing `NativePredictionRow` literals must set
`score_links`. Use `None` with an unlinked manifest. Existing unlinked
directories retain their original representation.

For partially observed targets, `dag-ml.score-links.v2` stores a flattened
`y_true_mask` alongside the truth array in row-major order. Each false bit
marks a missing observation whose storage value is positive zero. Restore
missingness before display or analysis. Dense rows in the same file carry
an empty mask list. Set `NativePredictionRow::y_true_mask` to `None` on
dense rows. Validation fingerprints include the observation pattern.

An artifact-only REFIT can include `refit_lineage` with the
`dag-ml.refit-lineage.v1` schema. The execution record identifies one
controller, producer, variant and artifact backed by linked validation
observations. Its run ID identifies the original execution context and may
differ from the enclosing storage ID. A REFIT that produced a measured
final or test report uses the ordinary output links instead. Lineage alone
does not attest to the bytes or behavior of an external host archive.

`read_native_results_bytes` reads the three result files from memory, and
refuses a compressed `predictions.parquet` when `compression` is false. The Cargo feature `compression` of `dag-ml-results`, on by default, reads compressed Parquet files; without it the crate builds for browsers.

### Model inputs and folds

In the compatibility DSL, a shared terminal estimator after a duplication
branch of transforms now consumes each branch output. Earlier builds could
leave the preprocessing disconnected and fit the estimator on the original
input. Re-run affected recipes before relying on their scores or fitted
models. Existing archives still describe the graphs that were actually
executed. Explicit feature joins retain their declared semantics.

Nested stacking controllers can opt into `stacking_features: ordered_v1`.
DAG-ML checks sample coverage, partitions and column order and sends
coordinates referencing the original inputs. Rust callers constructing
`NodeTask` literals must provide the new `stacking_features` map. Existing
serialized tasks without the field still decode with an empty map.
For reduced sources the ordered map includes the fitted members, their
ports, target axes and weights. Preserve each fold's map with its fitted
estimator. Selecting the members again from final reports can change the
input to the next estimator. Python exposes the same aligned reductions
and metric weights used by the scheduler.

Other Rust types have new fields: `point_is_class_label` in
`ClassificationProbabilityBlock`; `descriptive_regression` and
`diagnostic_operand` in `ScoreMetricDescriptor`; `classification_probabilities`
in `OofAverageBlock`, `VariantValidationPredictions`, `TrainingReplayOutcome`
and `PortableRefitReplayOutcomeV3`; `independent_units` in
`NativePredictionRow`. `DagMlError` and `ConformalError` have new variants.
Complete your struct literals and `match` expressions.

The CLI and R binding can now plan interleaved folds in input order or
balanced group folds with caller-supplied tie order. Keep the materialized
fold set for replay. The existing sorted split API is unchanged. The R and
MATLAB bindings also expose graph compilation through the existing C ABI.

A fold set labelled with its blocks of related samples is now admitted again
when a block joins several groups, or when only some samples have a group. The
refusal named a sample that has one group "in relations" and another "in fold set".

### Ordered search templates

The [ordered-python-v1 profile](docs/ORDERED_TEMPLATES.md) expands ordered
JSON with seeded draws, weighted choices, exclusions and paged results.
Every occurrence has an independent ordinal, even when values coincide.
Python, the CLI, R, WebAssembly and MATLAB/Octave use the same Rust plan.

The nirs4all-compatible structural lowering no longer loses a search or a
selection. It refuses them with the typed `validation/compat_dsl_refused` error,
code `(0, 7)`, which names the JSON path and the key: for example a sibling
`_or_` with `param` beside `model`, which trained one model with its default
value, or a selection of transforms that a following model would drop. Expand
these recipes with the ordered template first. A second operator in one step, a
generator inside a model and `refit_params` that change the final model are
refused too. A key beside `model`, such as `n_components`, is now a parameter of
the model, as in `nirs4all.run`; it used to be ignored. A key that has no effect
is still accepted, now with a warning in the log. A single step that is an option of an
`_or_`, a branch or a `step` now runs its own `_range_`, like the same step in a
list.

Structural parameter grids now use the generator rules of the ordered template,
so both routes give the same variants. A recipe changes in these cases:

- `_requires_` needs every other member of its group, and `_exclude_` removes
  exactly the listed set.
- Ranges accept floating bounds and `{from, to, step}`. Log ranges accept
  `{from, to, num, base}`. A range no longer loses its last value to the
  rounding of its sums: `[0, 30, 0.1]` has 301 values instead of 300.
- `_grid_` expands generators inside its parameter lists.

Samples joined by a group, an independent unit (`independent_unit_id`) or an
origin (`io.origin_id`) now form one block that folds and nested folds keep
together. Declared groups used to hide a unit or an origin that spanned several
groups. `SampleRelationSet::split_blocks` gives the blocks, and `group_id` keeps
the declared labels. Folds that separate a block are refused. An external test
cohort may share a group with training, but not a unit or an origin.

Merges use exactly the branches and the data that the recipe declares:

- `merge: "all"` after a branch step joins the features and the predictions of
  every branch. It no longer adds the original data. Write
  `predictions_plus_original` for that. Without a branch step, or after branches
  that change no column, a model that follows still reads the predictions and the
  original data once. Such branches hold models, target transforms, tags, filters
  or sample augmentations, or a generator that ends in models. With a transform
  between this merge and the model, the merged features still hold the data of
  each branch and the original data, as before.
- `merge: true` after a branch step joins the features of the branches, as
  `merge: "features"` does. In 0.12.1, a model that follows branches of models read
  their out-of-fold predictions: write `merge: "predictions"` for this stack.
- `top_k` above the number of models of a branch reads all its models, with a
  warning. `compile_training_request` refuses it, as it refuses every key that
  the lowering reports. A selection on a branch that holds an `_or_` of models applies to
  these models. It used to be ignored.
- Feature branches stay connected when a model follows a merge of features and
  predictions. Earlier builds could fit this model on the original data.
- Selections and lists of branches inside `merge` are kept or refused, never
  dropped.
- A branch position in a merge follows the written order of the branches in every
  host. It used to follow the sorted names of named branches.
- Models and charts after an unmerged branch of transforms run in every branch.
- A generator of transforms applies to every step that follows it.
- Consecutive `branch` steps of transforms are nested, and
  `{"branch": {"_or_": [...]}}` has one branch per choice. The models used to
  read the original data, or data of another choice.

A canonical step refuses a generator keyword such as `_or_`: it used to drop the
search and fit one model. Branch options such as `by_metadata`, `by_source` or `parallel`, and names that start
with `_`, cannot be branch names. `by_filter`, `by_tag` and `by_metadata` need `steps`: see the next sections.

### Branches by filter and by tag

`{"branch": {"by_filter": F, "names": [a, b], "steps": {a: [...], b: [...]}}}`
followed by `merge: "features"` or `"concat"` sends the rows that the filter `F`
keeps to one chain of transforms and the rows that it flags to the other, then
joins the rows. `{"tag": {name: F}}` followed by `by_tag: name` and `values` gives
the same graph: a `tag` node with the operator `F`, a branch view with the tag
`kept` or `flagged` on every node of a chain, and a feature join. One list of
`steps` gives the tag and one chain for all rows.

`compile_training_request` accepts these branches. It refuses, with its name, a
filter whose controller needs `y` or emits no artifact, because it could not
choose the branch of new rows. The choices of a generator may repeat a branch view.

### `feature_augmentation` of nirs4all

**Breaking:** `{"feature_augmentation": [A, [B, C]]}` gives the columns that enter the
step, then those of `A` and those of `B` then `C`, as in the Python SDK of nirs4all: a
feature join, with `extend`, `add` or `replace` as `action`. It was one `augmentation`
node with the whole list as its operator. A canonical step
`{"kind": "feature_augmentation", "operator": ...}` keeps this meaning.
`concat_transform` accepts `{"operations": [...]}` and a single operator.

### Choices of `_cartesian_` that are all null

`{"_cartesian_": [{"_or_": [null, A]}, {"_or_": [null, B]}]}` runs: the combination without a
step is the reference of the others. It was refused with "sequential step has no child steps".
### Steps on the target

A list under `y_processing` holds several operations, one node each, in sequence. A
controller of the kind `y_transform` may name the same operators as a transform: the short
form `{"class": ...}`, without the keyword of a step, stays a transform and is no longer
ambiguous. `compile_training_request` refuses a `y_processing` that no model follows.

### Several filters in `exclude`

`{"exclude": [A, B], "mode": "any"}` is one node: its operator is the first filter, and its
parameter `combined_filters_v1` (`CombinedFilters`) holds the mode and the others. Each one
goes to the owner of the operators with its own parameters. The controller fits every filter
on the rows that enter the node and joins their marks with `FilterMode::join`. `mode` beside
one filter is accepted and changes nothing; it was given to the filter as a parameter.

### Branches by metadata

`{"branch": {"by_metadata": "site", "steps": [...]}}` followed by
`merge: "features"` or `"concat"` gives one chain of transforms to each text of the
column `site`, then joins the rows for the next step. The groups are those of the
training rows. A cell can be a text, a number or a truth value.
`DslTrainingRecipe::metadata_branches` tells which rows no branch takes, so the host can
leave them out: those without a value, and those of a group without a branch. `steps` can also be an object with one list for each group; its names
must be exactly these groups. Each node of a chain has a branch view with the
selector `{"metadata": {"site": "<text>"}}`; the host reads it to route the rows.

`compile_training_request` accepts these branches, also before a residual model. It
refuses a column that the training rows do not have, a row without a value, a held-out row of another group, and a choice inside the branch.

With a model at the end of each list and the branch as the last step, or `merge: "concat"`
after it, each group has its own model, a regressor or a classifier. The joined
predictions, each row once, give the scores and the output. `execute_training` refuses, before any fit, folds where a group has no
training row. A search is refused.

Two values that give the same identifier, such as `Site A` and `Site-A`, are now two
branches with a short hash in their names. They used to stop the fan-out. The other
names are unchanged, as are the requests without `by_metadata`.

### Tied trials of a native search

A native search whose best score is reached by several trials now finishes and
selects the earliest of these trials. It used to stop with "native HPO incumbent
score is tied", for example when TPE proposed the same parameters twice. A score
that differs from the evidence of its trial is still refused.

### Declared folds of a training request

`compile_training_request` accepts one declared fold, and folds that validate a row several times or never; one fold ranks the variants on its validation rows. The optional `declared_fold_ids` of the data facts names the folds in the request and the results.

### R2 of validation folds with one row or a constant truth

The R2 of one row is undefined. It used to be 1.0 for an exact prediction and
0.0 otherwise, so a search with leave-one-out folds that reduced the R2 of the
folds gave every candidate 0.0 and kept the first one. DAG-ML now refuses to
search, prune, rank or weight by the `r2` of a validation fold with fewer than
two rows. The message names the fold and its size, and proposes `rmse` or the
pooled out-of-fold score. This also holds for the reports of earlier versions,
for example when a stored stack ranks or weights its models by them.

Runs that only report `r2`, or select by the pooled out-of-fold `r2`, still
complete with the same selection. The reports of such small folds no longer hold
`r2` or its per-target values, and score summaries then hold no `val` mean of
`r2`. When a run selects by `r2`, the `w_avg` ensemble of its train or test
predictions then gives every fold the same weight.

The same rule holds for a fold of several rows whose true values are all equal, for
example when all spectra of one specimen are held out together. Its R2 was also 1.0 or
0.0. The true values are only known when a fold is scored, so a search refuses such a
fold when it scores the first candidate, not before the first trial. With several
targets, one constant target leaves the mean R2 of the fold undefined. Direct scoring
functions keep their values.

### Model weights

`proba_mean` places the columns of a classifier that never saw some class by
class name. The names keep the order of the full class list. It used to assume that the last classes were missing, which gave a
wrong average when another class was missing. Models without class names must
now have every class. `weighted_mean` refuses a model that has no validation
score for the declared metric. It used to leave this model out of the mean, or
to compute a plain mean when no model had a score. Class probabilities have no
such score: their models still count equally.

A stack that selects its best models or folds refuses a metric that some
candidate does not report in every fold. It used to keep the first declared
model without a message, for example with `auc` or `log_loss`. These two metrics
are now computed for classifiers that give their class probabilities, and each
known metric ranks in its own direction.

### Training requests from a DSL recipe

`compile_training_request` and the `compile-training-request` command turn a
`dag-ml.pipeline-dsl.v1` recipe and attested data facts into a signed
`TrainingRequest`. Each generated pipeline is one variant, in generator order,
with repetitions kept. A tied score goes to the first one. A `_grid_` or `_zip_`
beside an operator with `params` keeps the fixed values it does not sweep. Recipes that the
request cannot represent are refused with `validation/training_recipe_refused`,
code `(0, 8)`. See [the training contracts](docs/TRAINING_CONTRACTS.md#from-a-dsl-recipe-to-a-training-request).

`compile_training_request_with` submits each operator to its owner before the
request is signed. The owner can type, complete or refuse the parameters, so `4`
and `4.0` give one request. The request records the recipe in
`campaign.metadata.dsl_training_recipe`. A key that nothing reads is refused, for
example `refit_scope` outside `split_invocation`. In a canonical recipe or step, this
includes a key with a null, false or empty value: `fit_intercept: false` beside
`params` used to leave the default intercept. A recipe with `pipeline`
follows the same rule in `leakage_policy`, `aggregation_policy`, `input`, `output`,
`inner_cv` and the parameters of splits that give their folds.

This route joins the columns of named branches in their written order, as
nirs4all does. A step such as Savitzky-Golay after the merge depends on it. The
direct lowering still sorts the names of the branches, as in 0.12.1.

Operator sweeps in signed training now accept variants that contain an inner
stack, and a split controller may serve several graph inputs that read the same
data view.

The compatibility DSL now keeps `params` written beside `split` and a
`fold_set` written inside it. Both were dropped, so the host used its default
number of folds. Contradictory values are refused.

A stack, or a residual model, that follows a shared step such as SNV or a scaling
trains with a signed request. The prediction cache found no data for its models and
stopped the run after the cross-validation.

`{"residual": {"base", "learner", "lam", "gate", "rli_threshold"}}` as the last step
gives the graph that the Python SDK builds: the learner fits `y` minus the out-of-fold
predictions of the base, and the output is `base + lam * gate * learner`. The training
request adds two inner folds when the recipe declares none, group folds when rows
depend on each other. The bundle keeps the calibrated gate for predictions from the
stored model. The preparation of X or of the target and other final models may come before. A
classification, a search inside the step (`finetune_space`), a residual model inside
another one or a step after it is refused. It needs a stateless `prediction_join`
controller, and `consumes_oof_predictions` on the controller of the learner.

### Standalone regression predictions

The typed standalone prediction record preserves sample labels, target order
and optional host-declared marginal split calibration. The owner derives finite
ranks and checks supplied endpoints using the declared binary64 arithmetic.
Existing package conformal records keep their own decimal convention.

### Aligned conformal arrays

The Rust and Python APIs accept aligned regression arrays for marginal
single-target or simultaneous joint-max calibration, application and
evaluation. Fixed strata retain their own scores in cohort order. An unseen
stratum is an error. Endpoints follow binary64 arithmetic: one beyond its range
is infinite, and so are the widths and scores that need it. `unit_keys` names
the specimen of each row. Its rows, such as repeated scans, then give one score,
the largest, and the rank counts specimens. The
general score quantile accepts signed scores. Absolute residual radii
remain non-negative. `calibrate_scores` calibrates any non-negative row score.
With `class_scores` and `class_sets` it gives prediction sets of classes, whose
score is the total probability of the more probable classes. `covered_rows` and
`covered_units` measure the coverage of whole specimens, and
`minimum_conformal_sample_count` gives the smallest calibration with a finite
radius. See [ADR-20](docs/adr/ADR-20-conformal-calibration-ownership.md).

### Class decisions of the folds

The score of one fold uses the decisions of the classifier. It used to take the
class of the highest probability, which can differ, for example for
`SVC(probability=True)`. The average of repeated folds still takes the class of
the mean probability, but its predicted values are now classes instead of means
of class numbers. A host may also send class decisions without probabilities. The
validation rows `avg` and `w_avg` are then votes, and the result tables accept them
without probabilities. They also accept the rows of the final model without
probabilities. Every other row of a mean-probability output needs them. When a host
sends probabilities for some folds only, all folds of this output vote. This was an error.

### Prediction diagnostics

The score catalogue now identifies the aligned operand and ranking objective
for each supported score and alias. The Python binding exposes the catalogue,
a checked first-maximum decision for class probabilities, descriptive
per-target reductions and a validation report plan. Pooled diagnostics and
means across complete folds remain separate from the selection scores. In the
reduction of grouped predictions, `outlier_threshold` excludes no row when the
classes are declared or their probabilities are given: the distance between two
class numbers has no meaning.

## [0.12.1] - 2026-12-19

Nested mixed joins now accept the existing `all` selector. This keeps the
branch's declared prediction order across CV, refit and replay. Every
producer needs complete inner validation evidence, even with
`on_missing: warn`. Existing `best` and `top_k` selections are unchanged.

The C conformance tests now locate Cargo's dynamic library across build
layouts, including Cargo 1.100. The C ABI and persisted schemas are unchanged.

## [0.12.0] - 2026-12-18

### Correction to resampled classification

When a sample occurs in multiple validation folds, CV with refit now
reports the same hard class vote used for selection. Earlier versions
could report a mean of class identifiers, including classes that no
estimator predicted. Hosts ranking separate runs by those scores could
select a different model. The Rust, CLI and Python paths use this rule for
accuracy and balanced accuracy when probabilities are absent. Rust also
supports F1 for selection. The CLI and Python selection options are unchanged.
The smallest class label wins a tie. Each validated sample counts once.

Re-run affected campaigns explicitly before comparing or selecting models.
Opening saved results leaves historical scores and fitted states intact.
Regression means and probability-based scoring retain their previous
semantics. The numerical correction requires a new minor release. C ABI,
wire formats and the `dag-ml-data` 0.3.1 contract peer remain unchanged.

## [0.11.0] - 2026-12-18

### Training and replay

- The process CLI now honors the signed fitted artifact policy during
  training. A portable request can produce a native portable binding where
  the previous CLI forced a host sidecar. Check the recorded load mode and
  required controller before replay. Existing packages keep their original
  bindings.
- A campaign can bind all external test inputs to one signed cohort
  fingerprint, or explicitly exclude an external test cohort. A mismatch
  fails before dispatch. Older campaigns without this metadata retain
  their prior behavior.
- On POSIX, a host can explicitly assign a separate approved executable
  to each controller for training and loaded replay. See the
  [training contracts](docs/TRAINING_CONTRACTS.md) for executable approval,
  isolated working directories and the limits of process isolation.
- Python type declarations now include the existing request signers.

The change in training output requires a new minor series. C ABI layouts,
symbols and shared data contracts are unchanged. This release retains the
published `dag-ml-data` 0.3.1 peer under [ADR-10](docs/adr/ADR-10-release-train.md).

## [0.10.0] - 2026-12-16

**0.9.0 was not released separately.** Its changes are included in 0.10.0.
The shared data contracts are unchanged, so this release uses the existing
`dag-ml-data` 0.3.1 contract peer under [ADR-10](docs/adr/ADR-10-release-train.md).

### Breaking changes to native execution

Fold HPO winners now carry a nonempty scalar parameter map. Replay checks
the declared dimensions, target paths, types and allowed values for each
completed proposal. Recreate studies whose evidence fails these checks.
Validation and refit keep separate training identities and winners.
See [native fold state](docs/contracts/README.md#native-fold-hpo-state-v1).

[Core 0.8](https://github.com/GBeurier/nirs4all-core) supplies the Methods
controllers, library selection, fitted-state inspection, replay and adapters.
Migrate Python calls to `nirs4all_core.methods`, Rust calls to
`nirs4all::methods` and JS imports to the `nirs4all/methods/` subpaths.
DAG-ML removes the native Cargo features, the C entry point
`dagml_methods_runtime_configure` and the CLI option `--methods-library`.
Use the Core CLI for native workflows. The staged selection entry points in
Python, WASM, C and the CLI accept generic requests only. Submit AOM recipes
to Core for lowering.

| Former spelling | DAG-ML 0.10 contract |
| --- | --- |
| `methods_hpo_resume_state` | `native_hpo_resume_state` |
| `methods_hpo_fold_state` | `native_fold_hpo_state` including the schema filename |
| `methods_abi` | `backend_abi` in studies and checkpoints, with the same ABI values |
| `methods_hpo_resumed_from_package_fingerprint` | `native_hpo_resumed_from_package_fingerprint` |
| `methods_hpo_operation` | `native_hpo_operation` in campaign metadata |
| `native_methods_hpo` | `native_hpo` in variant choices |
| `methods_build` and `methods_sequential_cpu_v1` | `build` and `sequential_cpu_v1` in parallel profiles |
| `methods_optimizer_feature_disabled` | The feature-specific error is gone. The retired-key diagnostic names `optimizer_unavailable`. |
| `n4m_procedure_result` | `procedure_result` on terminal ports |
| Procedure references restricted to `n4m:` | Namespaced `<namespace>:<id>` references admitted by the controller |

Native HPO runs and plans with terminal procedures have new fingerprints.
Readers reject retired fields in requests, outcomes and archives. Earlier
parallel checkpoints fail objective binding on resume. Start a new study.
Generic diagnostics no longer name Methods. Rust constructors for
`RuntimeHpoCampaignTask` must supply `target_controller_id`.

- Parallel host HPO no longer infers a declaration requirement from a typed
  operator alone when there is no topology contract. Manifest concurrency
  limits still apply. The SDK supplies a parallel declaration.
- In generic host HPO, Core controllers reject infeasible classifier and
  tensor PCA proposals at fit entry before fitting or scoring. Fixed plans
  retain preflight checks.
- Core verifies controller identity, version and operator before calling the
  single-holdout bank. WASM hosts supply their own controllers.

### Generic execution

Generic role execution on the general DSL route. Wire formats change, so this
is a minor release: 0.8 readers refuse documents that carry the new fields.

- Breaking: `RuntimeDataProvider` numeric view methods and types renamed to
  generic names (`numeric_view*`, `NumericView*`, `NumericMatrix`).
- Exact operator references match any reference declared by a registered
  controller manifest.
- **Splitter nodes.** A campaign `split_invocation` naming a controller is
  materialized by `materialize_training_split`: the controller returns fold
  indices through the generic `invoke_split` contract, DAG-ML maps them to
  sample identities, builds the FoldSet, refuses group, origin, overlap,
  duplicate and out-of-range leaks, and records a `split_record`. Core’s native
  `controller:n4m.splitter` requires an explicit seed where the method has one,
  and refuses grouped relations for a method without a groups input. The task
  and result wire formats are published as
  `split_controller_task.v1.schema.json` and
  `split_controller_result.v1.schema.json`, with the fixture
  `examples/fixtures/split/split_controller_contract.v1.json`. A materialized
  fold set declares no target-missing samples: a split controller that reads
  targets refuses missing ones (the native splitter does).
- **Holdout and train-only refit.** `split_invocation.refit_scope`
  (`full_train` default, or `holdout_train`) is new in `campaign_spec`.
  `holdout_train` requires exactly one resampled fold, or a split controller
  that materializes one; REFIT, its OOF joins, stacking capacity and influence
  scopes then read only that fold's training rows, in that fold's order.
  Selection scores the single holdout fold. `TrainingOutcome.holdout` reports
  the fold and whether it is an independent test (one variant, no tuner). That
  flag does not consider other consumers of the holdout predictions, such as a
  calibration fitted on them.
- **Fit-scope observations.** `NodeResult.lineage.fit_observation` records a
  sample filter's removed rows or an augmenter's generated rows. An appending
  augmenter must generate exactly one row per fit-view origin.
- **Appending augmentation.** Appending is declared by the augmenter: a
  controller manifest with the new capability `appends_samples` appends one
  generated row per fit-view origin under the policy pair
  `(sample_scope train_only, feature_scope none)`, with identities `aug:` +
  the first 32 hex digits of
  SHA-256(`dagml.generated_sample.v1\0` node `\0` origin [`\0` partner]).
  Only such a controller may report generated rows. Augmenters without the
  capability, including every existing host augmenter, keep their behaviour
  and composition whatever their policy pair.
  Generated rows are fitted only; scoring, validation and prediction rows are
  unchanged. Mixup appends with native parent lineage (partners always in the
  fit scope) and is refused for classifiers and in place. A sample filter, a
  second appending augmenter or a merge with non-augmented rows downstream of
  an appending augmenter is refused at plan time; the rule does not apply to
  in-place augmenters. The shared fixture
  in Core’s Methods test suite proves the same
  fitted population in Rust and JS/WASM.
- **Behaviour change for the native Methods augmenter.** The native
  `controller:n4m.augmenter` declares `appends_samples`, and its policy pair is
  now its mode: `(none, train_only)` perturbs the fit rows in place, and
  `(train_only, none)` appends one copy per origin, matching the nirs4all
  `sample_augmentation` semantics. In 0.8 it ignored the policy and always
  perturbed in place, so a compat `sample_augmentation` step (which writes
  `(train_only, none)`) on a native augmenter now fits the raw rows plus their
  generated copies. Every other pair, including the default, is refused
  before any Methods call.
- **Per-node timings.** `TrainingOutcome.node_timings` lists each controller
  call (node, phase, variant, fold) with DAG-ML's monotonic `elapsed_ns` and
  the optional controller-reported `operator_elapsed_ns`
  (`NodeResult.operator_elapsed_ns`; native Methods controllers time their n4m
  calls). Timings are excluded from outcome equality and fingerprints, and are
  not recorded on `wasm32-unknown-unknown`, which has no monotonic clock.
  They are serialized, so the bytes of a training outcome, of an initial-refit
  outcome and of native phase-result JSON differ between otherwise identical
  runs. Compare runs by `outcome_fingerprint` (and package or result
  fingerprints), never by hashing those bytes.
- **Conditional inputs.** Native Methods controllers read the ABI 2.29
  manifest `required_when` conditions and refuse a missing required target
  before routing.
- **JS controller.** `sourceOrder` is removed: Methods sees the fitting rows in
  scheduler view order.
- **One FoldSet admission.** New `admit_fold_set(fold_set, relations,
  policies)` admits every materialized, supplied or derived FoldSet once: at
  split materialization, data-envelope validation, every FIT_CV campaign
  entry, the native and host HPO entries, phase-scope overrides and inner CV.
  It merges the campaign and split leakage policies strictly (an unsafe
  allowance holds only when every policy grants it), requires a relation
  record for every fold sample when relations are present, checks groups
  against the relations, and separates every origin's descendants even when
  the origin itself is outside the fold. The capi/CLI host-HPO front-door
  checks and the duplicate Methods HPO checks are removed.
  `fold_set_from_split_result` takes the campaign policy.
  `SampleRelationSet::validate_against_fold_set` delegates to it.
- **External-test cohorts** refuse augmented members.
- **Masked targets.** Native role pipelines fit only rows whose targets are
  all observed and report target validity masks; supervised native sample
  filters judge observed rows only and pass masked rows unchanged. Prediction
  and transforms still cover every row.
- **R².** A constant target scores 1 for an exact prediction and 0 otherwise;
  every other metric value is unchanged.
- **Exact native references.** An exact Methods catalog reference never
  resolves to another controller.

## [0.8.3] - 2026-12-10

- Fix a private intra-doc link in the Rust documentation for procedure-only plans.

## [0.8.2] - 2026-12-10

- Include the five new WASM exports in the JavaScript input boundary inventory. The generated binding test exercises 832 input cases, including all 198 string parameters.

## [0.8.1] - 2026-12-10

- Fix the supervised-mixtures cross-reference in the Octave guide so the release documentation builds. This patch includes the DAG-ML 0.8 runtime, contracts and bindings.

## [0.8.0] - 2026-12-10

- Transfer dense input tensors and targets for the R DAG-ML workers and Octave role worker as little-endian binary64 files, with shape and SHA-256 verification. Stream source rows without copying the complete matrix in the launcher. Keep commands, schemas and mixed text metadata in the control configuration.
- Move the scientific Methods runs and reference comparisons to the Methods repository. DAG-ML retains its runtime adapters and synthetic procedure contract fixture.
- Refresh the runtime lockfiles to `serde_json` 1.0.157 and align the optional Methods binding locks with n4m 0.6.0.

- Results-only procedure archives also cover charts whose procedures bind input roles, with the same five content types. The DSL, controller manifests and record already carry the role bindings, the ordered role rows and relations, and the role input identities. Each role input's raw source is a `dataset` reference by its exact owner identity, linked `dataset_of` the record. No role value is stored. A cold re-fit rebuilds the role inputs from those sources, so the reproduction check refuses another value even when the outputs are bit-identical. The archive is re-fit-only, because paired roles are REFIT-only. The R binding gains `dagml_procedure_results_content_types()`, a mirror of `PROCEDURE_RESULTS_CONTENT_TYPES` checked against the JavaScript mirror by `bindings/js/procedure_results.test.mjs`. Additive: no schema, wire, fixture or ABI change.
- The WASM chart host (`dag-ml-wasm/n4m-procedure-chart`) routes the target `y` and the row-paired `labels`/`groups` roles. New options `targets` and `paired` (BigInt64Array values by sample ID) and `manifest(dagMl, inputPorts)` declare the chart's compiled input ports and admit, in `terminal_procedure_roles`, the procedures DAG-ML derives with only those roles; role view rows must equal the procedure rows in order, values are joined by sample ID and passed to Methods `runTyped(X, y, {labels, groups})` unconverted, and `role_sample_ids` is reported. New additive WASM exports `n4m_terminal_procedure_role_refs_json` and `execute_initial_full_refit_with_procedure_references_json` (the role-input map of the PyO3 `procedure_references_json`); `execute_initial_full_refit_json` and X-only manifests are unchanged. `benchmarks/cross_binding/qualification_drivers/wasm_procedure_chart_roles.mjs` in the Methods repository runs request-described role cases through the staged package and a Methods JS/WASM runtime, with exact-reproduction validation. No schema, wire or C ABI change.
- The R procedure profile (`examples/adapters/r_methods_multimodal_adapter.R`) routes the target `y` and the row-paired `labels`/`groups` roles that its manifest admits in `terminal_procedure_roles`, from configured `targets` (binary64) and `paired.<port>` (`int64-le`) sidecars joined by sample ID. Each int64 reaches the Methods R binding's `n4m_run_typed` as its exact signed decimal text, never through a double; role view rows must equal the procedure rows in order, and `role_sample_ids` and the role digests are reported and audited. A manifest that admits another role is refused. X-only charts are unchanged. `benchmarks/cross_binding/qualify_procedure_paired_roles_hosts.py` in the Methods repository gains the `r` host (identities and result fingerprints equal to the Python host, cold re-execution in fresh R processes, the missing-value refusal and the relabeled-partition reproduction refusal on R results) and an X-only chart check per host.
- Route row-paired signed int64 operands to model-free chart procedures. A chart terminal procedure can declare `role_inputs: {"labels": "<port>", "groups": "<port>"}` (the Methods first and second categorical operands, for example the two partitions of `diagnostics.adjusted_rand_index` or the term and strata of `diagnostics.permanova`). Each names a distinct raw Data input port with representation `sample_metadata` (the DSL compiler sets it) that holds one exact signed int64 value per procedure row. The paired input is supplied by requirement key through the existing role-input channel (`procedure_references_json` in PyO3, the new `ExplicitPhaseDataProvider::with_procedure_role_inputs` in Rust) with its own envelope and content identity; its rows must be exactly the REFIT procedure rows, in order, with the training relations, or the capture is refused before dispatch. The host reads the values by sample ID from the `data:<port>` view and reports `role_sample_ids.<role>` equal to `sample_ids` (checked by DAG-ML). The package and record list the paired inputs in `procedure_references` and `input_data_identities`, so an exact reproduction with other values is refused even when the outputs are bit-identical; a PREDICT replay on another cohort is refused before dispatch. `n4m_terminal_procedure_role_refs` now derives procedures whose inputs are only `y`, `target_domain`, `labels` and `groups`, and the reference Python host admits the target/paired-only procedures with exact `int64` operands (a binary64 source value is refused). The Octave procedure profile routes them too, from a closed `paired.<port>` source with an exact `int64-le` sidecar, passed to `n4m.procedure` as `aux` operands. `benchmarks/cross_binding/qualify_procedure_paired_roles_hosts.py` in the Methods repository qualifies the archived statistical diagnostic cases live in both hosts. New key values only: the `role_inputs`, `role_sample_ids` and `terminal_procedure_roles` schema enums add `labels` and `groups`, and the conformance pack pins are refreshed; other bytes and fingerprints are unchanged. Part of the minor 0.8.0.
- Route the supervised target `y` to model-free chart procedures. A chart terminal procedure can declare `role_inputs: {"y": "x"}`: the target role names the procedure's own input port, and the host reads the targets of exactly the procedure rows by sample ID, in their order, and reports them in `role_sample_ids.y` (equal to `sample_ids`, checked by DAG-ML). The target proof is the attested `target_content_fingerprint` of the input envelope in REFIT (captures and packages without it are refused) and an `external_test` predict cohort in PREDICT replay (an `inference` cohort is refused before dispatch). `y` combines with the reference role (`diagnostics.pls_monitoring` binds `y` and `target_domain`). `n4m_terminal_procedure_role_refs` now derives procedures whose only inputs are `y` and/or `target_domain`; a procedure that also accepts another input, even optionally, stays excluded. The reference Python host admits the target-only procedures and `pls_monitoring`. New key value only: the `role_inputs`, `role_sample_ids` and `terminal_procedure_roles` schema enums add `y` and the conformance pack pins are refreshed; X-only and reference-only bytes and fingerprints are unchanged. Part of the minor 0.8.0.
- The Octave procedure profile (`examples/adapters/octave_methods_roles_adapter.m`) routes the named roles a chart procedure declares and its manifest admits in `terminal_procedure_roles`: the target `y` (from a configured `targets` binary64 sidecar, by sample ID in the order of the `data:x` rows, refused for a row without a target) and the reference `target_domain` (from a configured `references` source per port, joined by sample ID on `data:<port>`, refused when it overlaps the procedure rows). It passes them to `n4m.procedure` as Methods `Y` and reference, reports `role_sample_ids` and audits the role digests. `benchmarks/cross_binding/qualify_procedure_roles_hosts.py` in the Methods repository runs the archived Methods target and reference cases of the named-role inventory live in the reference Python host and the Octave profile on one Methods library: an archived-scope REFIT on every row and a disjoint fit/evaluate split (REFIT on one half, `external_test` or `inference` PREDICT replay on the other), each equal to a direct Methods call, results-only bundles, a cold re-execution in a fresh process and role refusals. The archived ABI 2.26 fields are reported as expected measurements only. The Octave profile requires the Methods 1.6 typed procedure result API, which preserves a 1×1 `double_matrix` as a matrix. The qualifier checks exact result fingerprints between Python and Octave. No Rust, schema, wire or ABI change.
- The Octave Methods role adapter runs a retention recipe: an `N4mRolePipeline` operator of Methods sample filters only (no regressor or classifier). It must declare the `calibration_keep_mask` data port and neither a classification nor sample augmentations. In a packaged REFIT it fits the filters on the REFIT rows (missing values reach Methods unchanged when `allow_missing_features` is set), returns no prediction block and publishes the Methods fit keep mask on the fit sample IDs; the lifecycle audit records the ordered retained sample IDs. Its RAW record `dagml.methods.retention.v1` holds the recipe and no state, so replaying it is refused (the mask is a fact of the REFIT fit); FIT_CV, PREDICT and meta-model tasks are refused too. Recipes with an estimator are unchanged. No Rust, schema, wire or ABI change.
- The Octave Methods role adapter and `prepare_octave(row_inputs=...)` also accept `row_inputs.fold_ids = {sample_ids, values}`: the integer calibration fold vector of a fold-aware Methods selector, passed to the existing Methods `fold_ids` fit input (`RolePipeline.fit`, Methods ABI 2.26+). It is fit only: each FIT_CV and REFIT fit receives the values of its own fitting rows, joined by sample ID in DAG row order; no transform, data port or prediction receives it, and a target-free replay worker refuses it. A fitting row without a value, duplicate sample IDs, non-integer values and a `fold_ids` fit-input declaration are refused. The lifecycle audit records `fold_ids_sha256` of each fit. `external_parameter` keeps its transform behaviour. No Rust, schema, wire or ABI change.
- The Octave Methods role adapter and `prepare_octave(row_inputs=...)` accept per-sample transform inputs of one operator: `row_inputs.external_parameter = {sample_ids, values}`, the measured D of EPO (Methods ABI 2.28, `RolePipeline.transformWithInputs`), as a binary64 sidecar keyed by sample ID. A fit receives the values of its fitting rows; the transform data port receives those of its block rows, in REFIT and in a target-free replay. A sample ID without a value is refused. Row inputs are refused with sample augmentation and for meta-models. Predictions use the Methods predict of the fitted pipeline, which takes no D. Without `row_inputs` nothing changes.
- The Octave Methods role adapter accepts recipes with sample filters (a filter keeps no N4ME state: the adapter counts one state per stateful step at REFIT and hydration), and implements the reserved terminal data port `calibration_keep_mask`: in REFIT it returns the Methods `RolePipeline.fitKeepMask` (Methods ABI 2.27) of the fit as one `tabular_numeric` column (1 kept, 0 removed) on the fit sample IDs. It is refused in PREDICT, for meta-models and for augmented fits, where the mask is not a fact of the rows given. Other data ports keep the transformer-chain output.
- Run Methods splitter folds from GNU Octave. `examples/adapters/octave_methods_fold_set.m` calls the public `n4m.procedure` binding and writes its folds as a DAG-ML FoldSet: parameter types and the `y`/`groups` demands come from the live Methods manifest entry, non-finite X or Y values are refused, group labels reach Methods as first-seen integer codes and stay in `sample_groups`, folds keep the native order and a set that does not validate every sample exactly once is `resampled`. The new CLI command `run-process-dsl-fit-cv` and its Octave wrapper `dagml.fitCv` run FIT_CV only on one concrete DSL pipeline over its precomputed FoldSet and return the effective plan, node results, validation prediction blocks and per-fold scores. They never select, refit or average, so a single resampled holdout scores one fixed learner; several variants are refused. Additive: no existing command, output, schema, wire or ABI changes, and the Rust library crates are unchanged.
- Declare the content types of a results-only procedure archive: `dagml.initial_refit_procedure_record` (the record, kind `result`, identity `dagml_tcv1` = `record_fingerprint`), and four `recipe` parts linked `recipe_of` it, each with a `sha256.raw.v1` identity: `dagml.pipeline_dsl`, `dagml.controller_manifests`, `dagml.external_data_plan_envelope` (the V1 REFIT training envelope) and `dagml.training_sample_ids`, all version 1. They are `dag_ml_core::PROCEDURE_RESULTS_CONTENT_TYPES` and the staged JavaScript mirror `dag-ml-wasm/procedure-results`, and are documented in `docs/contracts/initial-full-refit-v1.md`. They give no facet proof (`validate_owner_facet_bytes` returns `None`), so they are readable and admit no operation. Core used these five IDs provisionally; they are kept. The recipe parts are `recipe`, not `attachment`, because the facet relations refuse an `attachment` as the source of `recipe_of`. This is additive: no existing output, schema or ABI changes.
- Add the explicit `regression_report.population_rmse_ratios.per_target.v1` report profile to the single resampled holdout bank (linear and graph) for multi-target regression. It admits exactly one fixed candidate before any fit. Each named target gets the unchanged scalar v1 report, in `variants[i].target_reports`. Target names must be explicit, unique and in the same order on predictions and targets. Each target RMSE equals the native per-output RMSE bit for bit. The selection score is the native `dagml.metric.rmse@1` per-output mean, recomputed bit for bit. No pooled cross-target bias, R² or ratio is defined. The v1 profile still refuses several targets, and its results and bytes are unchanged. The new request enum value, the optional result field and the new `RegressionReportProfile` variant change the wire, the schema and the Rust API, and belong to the pending minor 0.8.0. The `ScoreSet` schemas and their DMD mirror are unchanged.
- **Breaking, requires 0.8.0:** Move the Methods integration to the `n4m` 0.6 series (Methods 1.6, ABI 2.26). `methods-optimizer` is now runtime-neutral and must be enabled through exactly one of `methods-runtime-dynamic` (the existing explicit-path route) or `methods-runtime-linked` (libn4m bound at link time). A linked build never opens, copies or configures a library file: `MethodsRuntime::linked()` attests the single mapped image, `configure` accepts only a path to that same file, and native facet inspection and replay re-verify it. `MethodsRuntime::identity()` reports the linkage, file, SHA-256, ABI, version, revision and build information in both modes. The Python wheel stays dynamic. n4m 0.6.0 is unpublished, so the tracked lockfiles are refreshed only after its crates.io release.
- Pass Octave Methods role-adapter source rows and targets as SHA-256-bound binary64 sidecars. Octave 10.3 `jsondecode` changed some fitted inputs by one ulp. Lifecycle audit records now include the digests of the effective matrices. Inline JSON configs are still accepted.
- Add typed terminal data outputs to the initial full-refit contract. A DSL `model` step can declare `data_output_ports`. An initial full-refit capture requests them, and a replay requests only the data outputs it selects, in REFIT and PREDICT `NodeTask.terminal_data_outputs`. The controller returns opaque data handles. Other runs request nothing, so an unselected port is neither computed nor retained. Artifact-facet replay serves prediction-only selections and refuses a data output selection at admission. The package binds them in `data_outputs`. The REFIT and cold-replay results of PyO3, the CLI, the C ABI and WASM return each output with its producer, phase, representation, ordered sample IDs and handle. Prediction-only packages, outcomes and tasks keep their bytes. The new optional fields are a wire and schema change, so the next release is the minor 0.8.0.
- Add terminal generic Methods procedures to the initial full-refit contract. A DSL `model` step can declare `terminal_procedures` (`n4m:<method_id>`, a declared terminal data port as input, parameters). Each one compiles to a `metric` port with representation `n4m_procedure_result`, and the reserved node metadata `terminal_procedures` keeps the declaration in the graph and plan fingerprints. Only initial full-refit captures and replays request them, in REFIT and PREDICT `NodeTask.terminal_procedures`. The host controller runs the procedure with its Methods binding and returns `NodeResult.procedure_results`: ordered typed outputs (`scalar`, `double_matrix`, `int_vector`, `int64_vector`, `string_vector`) for the input sample IDs. Portable method IDs must match `^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$` and output names `^[A-Za-z_][A-Za-z0-9_.]*$`. `int64_vector` values above 2^53-1 are canonical decimal strings, so JS and R keep them exactly. `ControllerManifest.terminal_procedures` admits procedures; plan validation refuses a non-admitted procedure before dispatch. `n4m_terminal_procedure_refs` derives the X-only generic procedures from a Methods manifest. Each REFIT result gets a lossless `result_fingerprint` (IEEE-754 bits with the sign of zero, raw UTF-8, ordered typed outputs), and the package binds it in `procedure_outputs` before its fingerprint is computed. The REFIT outcome of PyO3, the CLI, the C ABI and WASM adds a separate, fingerprinted, results-only `procedure_record`. It carries the declared recipe (effective plan with controller identities, training rows), the data identities and the result digests, and holds no fitted state. One core validator checks a record alone, against its package, and against the record of a cold re-fit. It is exposed as Python/WASM `validate_initial_full_refit_procedure_record_json`, the additive C symbol `dagml_initial_full_refit_procedure_record_validate_json` and CLI `validate-procedure-record`. The digests prove integrity relative to a trusted package or re-fit; they are not signatures. Replay records the selected results in `replay_outcome.procedure_results`. All new fields are omitted when empty, so existing packages, outcomes, tasks, results and fingerprints keep their bytes. The schemas and conformance packs change, so this is part of the minor 0.8.0.
- Allow model-free terminal procedures on raw input. A DSL `chart` step, which fits nothing, can declare `terminal_procedures` on its raw Data input `x`. A chart procedure observes raw input only: its input must be directly bound by a data binding and fed by no edge. The DSL compiler, plan validation (and so a package's effective plan) and the procedure-only classification refuse a chart fed by another node. A plan in which every node is a chart and at least one procedure is bound is procedure-only. Its initial full-refit package and record publish no prediction output, artifact or payload: the core refuses a chart controller that emits fitted state. Instead of `data_identities`, they bind `input_data_identities`, one replay `ReplayDataIdentity` per data binding. The relation and data content must be attested; the target proof is kept only when the envelope attests one and is never replaced by a sentinel. The two identity lists are exclusive, and every other plan keeps the strict training identity with a target proof. The record validators compare `input_data_identities`. A fit-free package also replays in PREDICT without hydration; this replay is a self-referenced recomputation on the cohort, not a scoring of the cohort against the REFIT input, and it equals the REFIT result bit for bit only when both row orders match. The new optional field is omitted when empty, so existing packages and records keep their bytes. `benchmarks/cross_binding/qualify_raw_procedures_python.py` in the Methods repository qualifies archived raw-input Methods `.n4a` diagnostics live; the shared procedure fixture gains a `procedure_only` section. Wire change: 0.7.x readers refuse a procedure-only package or record (`deny_unknown_fields`), so this ships in the minor 0.8.0; the workspace version stays 0.7.1 until that release.
- Bind explicit reference roles to model-free chart procedures. A chart terminal procedure can declare `role_inputs: {"target_domain": "<port>"}`, naming a second raw Data input of the chart that is directly bound and fed by no edge; `target_domain` (Methods `X_target`) is the only routable role, and other roles, model procedures and a role port equal to the input port are refused at compile time. `ControllerManifest.terminal_procedure_roles` admits each procedure with its roles (`required`/`optional`); planning refuses an unadmitted role or an unbound required role, and `n4m_terminal_procedure_role_refs` derives the candidates from a Methods manifest. The PyO3 REFIT (`execute_phase_in_process(..., procedure_references_json=...)`) takes each reference population by requirement key: its own attested envelope and ordered sample IDs, distinct from the primary input and disjoint from the procedure rows by sample and origin. The chart task receives the reference rows on `data:<port>` and `role_inputs`; the host returns `role_sample_ids`. Results record `role_inputs` and `role_sample_ids` in their `result_fingerprint`; package and record add `procedure_references` and one input identity per binding. PREDICT replay (`replay_initial_full_refit_in_process(..., procedure_references=...)`) re-binds the recorded reference unchanged and scores the cohort against it, never pooled. The reference Python host admits LOF novelty, PCA reference QC and spectral reference QC, and excludes the row-paired `transfer_metrics`. `benchmarks/cross_binding/qualify_reference_procedures_python.py` in the Methods repository qualifies five archived `target_domain` Methods cases live, and the shared procedure fixture gains a `procedure_reference` section. The CLI process REFIT, C ABI, WASM and the R, Octave and WASM hosts do not bind references yet. All new fields are omitted when empty, so X-only bytes and fingerprints are unchanged; the wire and schema change ships in the minor 0.8.0.
- Run model-free terminal Methods procedures in the R and Octave host adapters. A `chart` controller manifest selects a procedure profile in `examples/adapters/octave_methods_roles_adapter.m` and `examples/adapters/r_methods_multimodal_adapter.R`: one SHA-256-bound binary64 source joined by sample ID, `NodeTask.terminal_procedures` answered with typed `NodeResult.procedure_results` in native order, no fit, artifact, prediction or target, and a `controller_version` read from the loaded Methods library. The R profile takes its typed results from the Methods R package (see the next entry). The Octave profile re-reads parameter numbers with the C parser and writes its own doubles, because Octave 10.3 `jsondecode` is not correctly rounded and `jsonencode` loses `-0`, tiny and huge values. `benchmarks/cross_binding/qualify_procedure_hosts_r_octave.py` in the Methods repository reruns the archived Python raw-input bundles in both hosts and requires the same `result_fingerprint` and `input_data_identities`, a cold results-only re-execution, a fit-free PREDICT replay and host refusals. Existing model profiles are unchanged.
- The R procedure profile of `examples/adapters/r_methods_multimodal_adapter.R` now takes its typed results from the Methods R package's own `n4m_run_typed()` (Methods 7381cf8e: native kind, shape and exact int64 text through the existing generic result C API) and its runtime identity from `n4m_version()`, `n4m_abi_version()` and `n4m_git_revision()`. The temporary transport `examples/adapters/r_methods_procedure_typed.c` and the `procedure_library` configuration key are removed; a Methods R package without `n4m_run_typed` is refused at start. JSON parameters reach Methods with their decoded R storage (arrays as doubles) and are not coerced; unknown names are refused before partial matching. `benchmarks/cross_binding/qualify_procedure_hosts_r_octave.py` in the Methods repository drops `--r-procedure-library` and gains an optional `--r-untyped-library` refusal control. Results, fingerprints and `controller_version` are unchanged.
- Run model-free terminal Methods procedures in WASM. The optional staged host `dag-ml-wasm/n4m-procedure-chart` (`N4mWasmProcedureChartController`) is the R/Octave chart profile for the synchronous `js_invoke` callback. It takes a loaded `@nirs4all/methods` module, the SHA-256 of its `n4m.wasm` and one raw `Float64Array` source joined by sample ID. It returns typed native results (from the Methods JS owner reader `NativeProcedure.runTyped()`, with `-0.0`, non-finite tokens and exact int64 text), a passthrough `x_out` handle and no fit, artifact, prediction or target. Its `controller_version` names the loaded WASM module. It refuses the same tasks as the R and Octave hosts and refuses an uncoerced parameter type. A lineage id beyond 128 bytes becomes its digest. Two additive WASM entry points keep owner texts exact, because JavaScript retypes `0.0` as `0`: `build_explicit_phase_plan_json` plans the exact DSL text through the new core `build_explicit_phase_plan` (shared with the PyO3 in-process phase, same plan id, training cohort, checks and messages), and the `execute_initial_full_refit_json` outcome adds `procedure_record_json`, the exact record text. `scripts/test_wasm_n4m_procedure_chart.mjs` checks the host with real Methods WASM on the typed fixture `examples/fixtures/training/explicit_phase_chart_recipe.v1.json`. Existing outputs, fingerprints and exports are unchanged; part of the minor 0.8.0.
- The Octave Methods role adapter can append Methods training sample augmentations. An `N4mRolePipeline` operator can declare closed `sample_augmentations`: `methodId`, exact `params` with an explicit `seed`, `variation_scope` `batch` or `sample` (`seed + i` per row), `count` 1, `selection` `"all"`, and `axis`. With `axis`, the declared `feature_axis` is passed in `nm`. In `FIT_CV` and `REFIT` the controller runs each augmenter through the public `n4m.procedure` binding on the fitting rows only. It appends rows named `<origin>::augmentation:<k>` that inherit their origin's targets, and fits the learner on both. Validation rows, predictions, PREDICT and data outputs never include generated rows. Methods refuses invalid parameters, missing or unused axes, and target-mixing augmenters such as Mixup. The lifecycle audit records each draw (origins, generated IDs, seeds, the exact declaration, the input digest and the generated rows as an exact binary64 sidecar). The following `fit` entry digests the combined matrix and targets. Generated rows stay local to the controller: DAG-ML and DMD do not register them. Operators without the key are unchanged.
- The Octave Methods role adapter can run a supervised two-parent Methods mixture (Mixup, LocalMixup) in `REFIT`. A `sample_augmentations` declaration with the new optional `"targets": "mixed"` key must be the only declaration of its operator, with `variation_scope` `batch`, `count` 1, `selection` `"all"`, no axis and an explicit seed. The controller makes one public `n4m.procedure` call with the training targets and `return_lineage`. Each generated row `<origin>::augmentation:1` keeps its origin as primary parent and the Methods partner row as second parent, including a row drawn as its own partner. It takes the Methods primary weight and mixed target, and the learner fits the training rows then the mixed rows with their mixed targets. The audit adds the partner IDs and indices and exact binary64 sidecars of the mixed targets and primary weights. `FIT_CV` is refused before any draw, because no multi-origin scheduler proves fold-local parents. A declared classification is also refused. Declarations without `targets`, or with `"targets": "inherited"`, are unchanged. No Rust, schema, wire or ABI change.
- Fix two Octave Methods role-adapter gaps found by `dag-ml-cli run-process-dsl-cv-refit-replay`. `describe` now declares `portable_artifact_bridge_v1`, the capability the CLI requires to export the RAW REFIT artifact; the earlier `portable_artifact_payloads_v1` name was not recognized. A PREDICT view with `sample_ids: null`, as sent by the CLI in-session replay, now selects every row of the named source in source order, as the R and Python adapters do. Fitting views must still list their rows.
- The Octave Methods role adapter can run a declared classification: `prepare_octave(..., classification={"class_labels": [...], "prediction_ports": [...]})`. Targets are one column of explicit class ids `0..k-1`, passed unchanged as the Methods `labels` fit input; the fitted or imported `classes()` must be exactly `0..k-1`. The scored `oof` port carries the `predictLabels` class ids, and each declared `probabilities` or `decision_scores` port carries `k` Methods columns named `<target>:<label>` in vocabulary order, with an explicit `producer_port`. The RAW wrapper `dagml.methods.classification.v1` binds the ordered `class_labels`, and hydration refuses another order. The R SDK controller implements the same contract. An initial full-refit replay carries only `oof`, and Archive V2 refuses the classification wrapper. Regressors keep the unchanged path and wrapper; no Rust, schema or ABI change.
- The Octave Methods role adapter exposes the Methods transformer-chain output through this contract, with exact binary64 host export and release. This replaces the earlier `transform_output` audit sidecar.
- The Octave Methods role adapter can declare the spectral axis of one source with `prepare_octave(..., feature_axis=...)`. The axis is an exact binary64 sidecar with an explicit unit and an explicit `fit_input` flag. The typed transform output then carries the axis and unit that Methods states for each fitted or hydrated step, read with `RolePipeline.stepFitResult`. A step that publishes no axis and is not column aligned is refused, as are a fit axis that differs bit for bit and a Methods library from before the coordinate contract. A step that takes the axis input must state its fit axis, and that axis's unit must come from the state (`fit_axis_unit`) or from this controller's own fit. A restored resampler or splice therefore refuses its typed cold output: neither the state nor the wrapper records the calibration unit. Its untyped replay is unchanged. Outputs without the declaration are unchanged.

## 0.7.1 - 2026-12-04

- Preserve the Methods 1.5 peer for ordinary WASM controller imports and use the explicit Ridge grid capability when supplied by the host.
- Validate text at the new WASM selection entry points before parsing recipes or calling a host.
- Include the nested stack guide in the documentation and correct the optional Methods test setup.

## 0.7.0 - 2026-12-04

- Add typed staged candidate selection with fold-set identity, per-category quotas, exact rescoring, and a final refit. The explicit Methods AOM recipes use this coordinator across C, Rust, Python, processes and WASM.
- Add nested stack selection with fit-scoped candidate grids, separate out-of-fold and final refits, and ordered joint-response output. Methods continues to own each estimator and affine export.
- Add executable host examples for the new profiles, including native Methods 1.6 supplied explicitly to the qualification bridge. The existing packaged Methods integration keeps its declared compatibility series.

## 0.6.0 - 2026-12-02

- Extend named input admission for opaque, provider-attested modalities. Keep the existing dense profile and its refusals. Data providers supply views and controllers implement the operators.
- Publish native score ranking descriptors with explicit report-only metrics and aliases, available from the Rust facade and the `score-metrics` CLI command.
- Share variant score labeling across hosts and index experimental-unit and source-availability lookups. Preserve scientific result identity and existing C vtables.
- Ship the passive JavaScript artifact inspector as `dag-ml-wasm/artifact-inspector`. It projects stored DAG content and preserves wide integer tokens for display.
- Qualify shared contracts against DMD 0.3.0 and retain the Methods 1.5 series. Update contributor, binding, workspace and research documentation.
- Include Windows Rscript launch, portable provenance filenames, explicit Windows fit-deadline diagnostics, and the patched Parquet 60.2 results writer from post-0.5.0 main.

## 0.5.0 - 2026-11-19

- Qualify the Methods 1.5 series: Rust consumers use the published `n4m` 0.5
  series, the optional Python `multimodal` extra requires
  `nirs4all-methods>=1.5.0,<1.6`, and packaged WASM host adapters declare the
  optional npm peer `@nirs4all/methods~1.5.0`.
- This is a numerical compatibility change from the previously qualified
  Methods 1.3 series: Methods 1.4 corrected near-constant-column autoscaling
  used by native role pipelines, including StandardScale and Ridge. Advancing
  the tested runtime cohort therefore requires a DAG-ML minor release even
  though its orchestration, public function signatures, schema and ABI symbols
  are unchanged.
  Existing scientific fixtures, declared algorithms and tolerances are retained.
- The native `methods-optimizer` runtime and portable-profile admission now
  require Methods ABI 2.24, matching the `n4m` 0.5 binding. Older ABI 2.22/2.23
  runtimes are explicitly refused; historical model artifact reader minima
  remain independent and unchanged.
- Methods 1.5 separately corrects Preflight PCA diagnostic score entry points;
  DAG-ML's native and multimodal PCA controllers use generic estimator roles
  instead and do not call those diagnostic entry points.
- Qualify shared contracts against DMD 0.2.17. W1/D4 release-byte receipts
  follow the package-version metadata; scientific fixture bytes are unchanged.

## 0.4.5 - Unreleased

- Add an opt-in classification mode to `N4mWasmSourceController`
  (`task: "classification"`, ordered `classLabels`). Heads must be Methods
  classifiers; nodes emit scored class ids on `oof` and vocabulary-ordered
  `predict_proba` rows on the auxiliary `probabilities` port; fits whose
  `classes()` differ from the declared vocabulary, y-supervised source steps and
  label inputs to a classification meta-model are refused. Classification
  payloads add `task` and `class_labels`. Regression mode, its payloads and
  outputs are unchanged (byte-identical outcomes, packages and replays).
- Regression mode now refuses a classifier-only Methods head (it previously
  fitted a classifier on continuous targets); valid regression recipes are
  unaffected. Consumers using `merge.source_ports` need dag-ml >= 0.4.5: older
  versions ignore the field and would merge the primary `oof` port.
- Pipeline DSL `merge` steps accept `source_ports` (as `merge_model` does) to
  consume a non-primary prediction port of a pending source; absent overrides
  keep the primary `oof` edges and the existing graph bytes.
- New native merge mode `fusion_proba_mean_label`: the renormalized mean of the
  branches' probability rows is emitted on the auxiliary `probabilities` port
  and its argmax column (lowest column on ties) as a scored class-id
  `prediction`, scored against the branches' label truth, so mean late fusion
  can be a `class_label` training output. Existing merge modes are unchanged.
  Purely additive: no schema, ABI or wire-format change.

## 0.4.4 - Unreleased

- Error messages no longer use the word "preflight", which users read as the
  separate nirs4all-preflight library. The native Methods HPO refusals now
  read "native Methods HPO availability check failed before data access" and
  "native Methods HPO lacks its validated descriptor"; internal invariant
  messages that a WASM panic could surface say "validated" instead of
  "preflighted". Messages only: identifiers, API names, schema fields, error
  codes and fixture keys are unchanged. No schema, ABI or wire format changes.

## 0.4.3 - Unreleased

- Accept multimodal classifier states written by Methods ABI 2.22 and later
  (nirs4all-methods 1.3.15+), whose nested `standard_scale` state records the
  integer `ddof`. The bounded N4MC validator accepted only
  `{with_mean, with_std}`, so the portable export of every multimodal
  classifier that scales a source failed with "classifier learned state differs
  from its signed recipe". The closed `standard_scaler` and `column_transformer`
  recipes sign population scaling: the validator accepts the two-parameter set
  from writers up to ABI 2.22 and `{with_mean, with_std, ddof=0}` from ABI 2.22
  on, and refuses any other `ddof`, a non-integer `ddof` or a set inconsistent
  with its writer ABI with a message naming the disagreement. Genuine Methods
  1.3.14, 1.3.15 and 1.3.18 states are retained as fixtures. No schema, ABI or
  wire format changes.
- The nirs4all-compat lowerer no longer drops a named branch silently. In
  `{"branch": {name: steps, ...}}` every key is a branch, including `mode`,
  `selector` and `metadata`, which were discarded: a source called `metadata`
  now keeps its branch. Lowering refuses, with the offending path, an
  option-shaped (non-list) value under those three names, a non-array
  `branches`, and a `branches` list mixed with named branches, whose siblings
  were discarded. Step options stay beside `branch`; other recipes lower
  unchanged.
- Align the independent Python classifier-state validator with the Rust one:
  writer-ABI minima instead of an exact ABI 2.17.0 writer, N4MM format 3 and
  the `ddof` rule above. Update binding tests that had drifted from the
  owner: the always-derived `controller:n4m.feature_join` spec and the
  terminal-predict owner-authority test, which now alters the source relation
  key as documented in `TRAINING_CONTRACTS`.
- Declare `n4m` at minor granularity (`0.4`) and the optional
  `nirs4all-methods` Python peer as `>=1.3,<2` (ADR-29); exact qualified
  versions stay in the lockfiles. The training-fixture byte-identity test
  excludes the recorded host-HPO capture. `cargo audit --deny unsound` fails
  on vulnerabilities and unsound advisories only; informational advisories
  such as the chrono `RUSTSEC-2026-0543` notice are reported without blocking.

## 0.4.0 - Unreleased

- Rename CLI ingress fixtures and generated test wrappers to avoid shadowing
  Python's standard-library `operator` module during adapter startup.

- Retire the obsolete local-machine qualification receipt as a publication
  prerequisite across Rust, Python, npm and immutable recovery. Its 0.3.44
  policy, receipt, verifier and logs remain historical evidence. Proportionate
  release qualification reuses accepted scientific work instead of rebuilding
  the old 58-command machine campaign: pooled DAG 921 / Core 108 suites and the
  accepted class, graph, augmentation, combination, E1 and F1 WORK evidence.
  Earlier gates used registry n4m 0.4.1 with the qualified ABI 2.22 library;
  F1 first qualified the selected ABI-22 binding source. Reusable release CI
  retains build, contract, ABI, packaging and smoke checks; it does not run
  `cargo test --workspace` or full Methods science and does not establish
  universal platform or historical performance coverage. Current extracted
  package qualification records its actual pass/skip counts separately.
- Move the Python macOS arm64 release wheel runner from retired `macos-14`
  to `macos-15`; other workflow toolchain/action versions are unchanged.

- Correct the opt-in `regression_report.population_rmse_ratios.v1` diagnostics:
  omit undefined constant-target R² and zero-RMSE ratios, retaining explicit
  reasons in optional owner report fields. RMSE selection, legacy report bytes
  and built-in R² remain unchanged; ScoreSet V1/V2 schemas gain additive fields.

- Breaking: `GroupKFoldSpec::split_with_target_missing` now takes explicit candidate
  `samples` before `sample_groups`; WASM `group_kfold_split_json` likewise takes
  `sample_ids_json` before `sample_groups_json`. Target-missing candidates need no
  group; any real groups supplied for them are ignored. Observed candidates still
  require groups, and group keys outside the candidate universe are refused.
- Replace public physical archive builders/validation with native artifact facets
  and selected native closures; Core owns the V1 byte container. Portable owner
  package schemas, fitted-state formats and recipe versions are unchanged.
- Remove the C exports `dagml_archive_v2_native_portable_payloads_json` and
  `dagml_archive_v3_native_refit_payloads_json`, plus the corresponding physical
  Python/WASM exports. Vtable/layout versions remain unchanged.
- Make the CLI development binding floor explicit at Rust n4m 0.4.1; Methods
  ABI 2.20 and the isolated historical oracle pins are unchanged.
- WASM: render a JavaScript `Error` from a host callback as `name: message`,
  without reading its `stack` (single-file builds put megabyte `data:` WASM
  URLs in stack frames). Other values render as before. New failed-trial
  checkpoints from an Error get a new fingerprint; stored ones are unchanged.

## 0.3.44 - 2026-11-02

- Declare target-missing samples outside the CV universe with `FoldSet.target_missing_sample_ids` (omitted when empty, so existing fold sets keep their bytes and fingerprints). These samples never train in FIT_CV or REFIT, are never validated, scored or used by SELECT, and stay eligible for PREDICT.
- Add `split_with_target_missing` to the native KFold, StratifiedKFold and GroupKFold splitters, plus `FoldSet::exclude_target_missing` for host-supplied fold sets; the WASM splitters take an optional target-missing id list, and `exclude_target_missing_json` is exported.
- Refuse unknown ids, all-missing universes, too few observed samples or groups, and folds left without validation or training samples with the structured `validation/target_missing_exclusion` error (code `0x0000_0006`).
- Enforce the declaration at result admission: a controller result that carries a target-missing sample in a train, train-pool or validation prediction, an aggregated or classification-probability block, an observation prediction, or a regression scoring target is refused (`scored_result`) before anything is stored or scored, whether or not the task had a data view. Observation rows and group/target units are resolved through the coordinator relations (groups follow the active grouping policy: the statistical relation-metadata key, else `group_id`); a scored unit without attested members, or made only of target-missing samples, is refused; group/target-level scoring of test or final predictions is refused while a declaration exists. An external-test (scored) predict cohort may not contain a declared sample on any view path; it is predicted through an inference cohort. Only test and final predictions may carry them.
- Carry the declaration into every nested inner fold set and the partitioned stacking REFIT folds, require Methods fold-HPO study folds to carry the root declaration (listed in `methods_hpo_fold_state.v1.schema.json`), give `NestedSelectionRequest` an optional `target_missing_sample_ids` (outer and inner folds are built over the target-observed samples), refuse plans whose fitting nodes combine a declaration with an all-observations fit view, and refuse unbounded (fold-less) training or validation views while a declaration exists.
- List the optional `partition_mode`, `train_exclusion` and `target_missing_sample_ids` fold set fields in the `campaign_spec`, `execution_plan` and `node_task` schemas. dag-ml-data 0.2.16 mirrors them; the shared `fold_set_target_missing_resampled.json` fixture pins the fingerprint parity in both repositories.

## 0.3.43 - 2026-10-29

- Score and select learned classification target domains natively per fold with a
  comparable macrofold summary, strict candidate-domain checks, and captured
  refit replay; preserve the stable fixed-domain path.
- Admit native Methods N4MM format 3 with ABI 2.20 and the published n4m 0.4.1
  binding; retain historical artifact readers as isolated qualification tools.
- Require the registry-backed dependency closure and exclude generated native
  Python extensions from source commits.


## 0.3.42 - 2026-10-20

- Add `nested_selection` (`execute_nested_selection`): nested grouped selection over a declared, finite candidate list for one single-target regression node. The coordinator first builds every fold set: the outer `GroupKFoldSpec` set, and one `GroupKFold` inner set inside each outer training pool. Only then does it call a controller.
  - It runs the FIT_CV of every candidate on the inner folds through the ordinary scheduler. It selects with `select_candidate` on pooled inner-OOF MSE, RMSE or MAE; ties go to the smallest candidate ID.
  - It refits the selected candidate on the outer training pool through a one-fold resampled FIT_CV, which predicts only that fold's validation rows.
  - The outcome returns the fold sets, per-scope candidate scores and decisions, one OOF row per sample with its target, and the pooled MSE, RMSE and MAE. Every metric that decides the selection or summarizes the OOF comes from a `NestedSelectionMetrics` provider (`execute_nested_selection_with_metrics`). DAG-ML keeps the plans, the comparison and the tie rule; `execute_nested_selection` uses the DAG-ML metric registry (`BuiltinNestedSelectionMetrics`).
  - Version 1 refuses masked (unobserved) references with `require_complete_targets`. Errors keep their taxonomy variant and name the outer fold and candidate.
  - Requested by nirs4all-preflight (`validation_probe.v1`).
- WASM: `execute_nested_selection_json(request, trusted manifests, envelope, controller callback, metrics callback?)` runs the same coordinator with JavaScript controllers in the same worker, for example `N4mWasmRegressionController` over Methods `RolePipeline`. `scripts/test_wasm_nested_selection.mjs` covers it on the Node and web packages with real Methods fits. It checks grouped folds, inner views confined to the outer training pool, each outer prediction equal to a direct fit of the selected recipe (1e-12), invariance of a scope to its outer-validation targets, and refusal before any controller call.
- Native tests use the Methods role controllers. They check that inner views never leave the outer training pool, that targets are carried through, that outer-validation targets cannot change their scope, that infeasible plans are refused before any data request, and that masked references are refused. No contract schema, C ABI or Python surface changes.
- Methods references move to v1.3.7 (`09495e52`, ABI 2.20): the WASM candidate workflow default ref and the local `methods-optimizer` integration helper documentation. The published `n4m` 0.4.0 Rust binding and the `multimodal` extra floor are unchanged.

## 0.3.41

- Reduce repeated built-in metric construction and validation during native scoring by reusing a validated immutable task.
- Preserve published metric fingerprints, public task/result checks, external-provider validation and refusal order.
- Add regression coverage for all seven built-in metric specifications and adversarial task/provider mutations.

## 0.3.40

- Reduce TCV1 canonicalization allocations for ASCII strings, borrowed values and object keys while preserving canonical bytes and validation.
- Stream stable JSON arrays and structures into one output buffer; preserve sorted map keys and serde JSON scalar encoding.
- Restore the output buffer after failed child serialization so custom serializers can recover and continue arrays, structs and enum variants.
- Share direct hexadecimal encoding across campaign, prediction and provenance hashes; preserve all hash bytes.
- Refresh the Python extension and current source-bound training/replay packs for this implementation.

## 0.3.37

- Preserve exact native u64 seed tokens in the Chrome Web Worker HPO smoke transport as in the Node workers.
- Keep pruning, OOF scoring and resume checks strict; retain the reviewed native implementations and external package versions.

## 0.3.36

- Repair the required Methods CLI Python dependency and R/Octave HPO wrapper smoke arguments.
- Preserve exact native u64 seed tokens in Node 20/22 WASM smoke and worker transports, keeping replay and pruning validation strict.
- Include the retained bug audit reports in documentation navigation and render local evidence paths without broken public links.
- Retain the reviewed 0.3.35 native implementations and published external dependencies; publish DAG-ML alone.

## 0.3.35

- Harden native validation, stable archive identities, replay alignment, resource bounds and HPO/lifecycle invariants covered by the DAG bug audit and re-audit regressions.
- Add the fixed native multimodal archive replay profile and preserve raw source contracts across Python, JS/WASM, R and Octave hosts.
- Bind native global and fold HPO resumes to the sealed immediate-parent package fingerprint without embedding recursive parent transport.
- Forward optional cohort authority through C data materialization callbacks while preserving the JSON emitted when it is absent.
- Refresh ABI/source conformance manifests for the reviewed source closure.
- Release DAG-ML alone; retain published external dependency versions and do not propagate the broader ADR-10 release train.

## 0.3.34

- Keep the verified Rust 1.85 runtime minimum and check the retained Core V2 oracle targets separately on Rust 1.88.
- Include the structural HPO/classification/Torch pages in the documentation navigation.
- Repair the named-input workspace fixtures and refresh the committed Python extension; preserve runtime contracts and scientific fixtures.
- Build the explicit Methods runtime from the qualified 1.3.2 source while retaining the published n4m 0.4.0 Rust binding.

## 0.3.33

- Coordinate typed multimodal regression/classification and learned late fusion with native grouped OOF, selection/refit and signed replay identities.
- Add bounded structural HPO, missing-source/partial-target masks, independent-unit influence/scoring and native GroupKFold browser exports.
- Preserve native HPO/phase-control identities across sorted JSON persistence; retain exact archive and resource validation.
- Require the released n4m 0.4.0 runtime binding; retain Core 0.4.0 only as the opaque V2 storage-test baseline.


All notable changes to `dag-ml` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims
to adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Contract/wire-shape changes follow [ADR-02](docs/adr/ADR-02-schema-evolution-sla.md);
deprecations follow [ADR-14](docs/adr/ADR-14-deprecation-policy.md).

## [Unreleased]

### Fixed

- Use the published Core 0.4.3 archive test dependency in the extracted
  `dag-ml-core` package. Core 0.4.0 fails to compile against the currently
  resolved Data materialization request because it omits `predict_cohort`.
  Runtime dependencies and existing release tags remain unchanged.
- Keep extension freshness checks on the standalone PyO3 lockfile and runtime
  manifest tables. A dev-only dependency change rebuilds an identical binary;
  the guard no longer requires artificially changing that binary. Runtime
  dependency/source changes remain guarded, with dirty and committed tests.

## [0.3.32] - 2026-09-30

Release 0.3.31 was blocked before publication by a stale ABI snapshot package
version. This patch aligns that metadata; the C ABI header bytes are unchanged.

## [0.3.31] - 2026-09-30 (unpublished)

### Added

- Scheduler-selected provider views with stable identities and native campaign
  seeds, attested read receipts and fit witnesses, and generated CV/refit views
  for model and fitted-transform nodes through the Python in-process bridge.
- Sequential and candidate-local parallel host HPO with generated-view evidence,
  checkpointed trials and archive replay using the recorded fitted states.
- Durable native N4M host HPO CLI adapter and a Methods JS optimizer bridge for
  packaged ESM WASM; R and Octave host oracles are qualified separately.

### Fixed

- Keep next-patch development wheels distinct from published distributions while
  accepting checked-in candidates and keeping preparation tests release-safe.
- Refresh the committed Python extension and W1/D4 source-bound training packs.

## [0.3.30] - 2026-09-27

### Added

- `FoldSet.train_exclusion`: `relations` (default, unchanged) or `fold_local`,
  the fold-local train exclusion authority for FIT_CV requested by the nirs4all
  re-audit (R01). Under `fold_local` the fold `train_sample_ids` are
  authoritative for FIT_CV: relation-excluded samples listed in a fold train
  are trained on in that fold (the fold-train view carries
  `include_excluded: true`), so a host can fit
  supervised sample filters inside each fold instead of on the whole train set.
  Validation views are unchanged and the relation `excluded` bit still removes
  samples from the REFIT cohort and every non-fold-train fit. Applies to the
  callback scheduler and the callback-free Methods lane alike; nested inner fold
  sets inherit the mode. The field is omitted at its default, so existing fold
  sets serialize byte-identically and keep their fingerprints.

## [0.3.29] - 2026-09-27

### Added

- Native in-process Methods role lane: `run_cv_refit_methods_in_process` is the
  callback-free twin of `run_cv_refit_in_process`. Every node runs through the
  native Methods controllers derived from the configured libn4m's manifest;
  the campaign compilation, envelope views, variant SELECT, FIT_CV/REFIT and
  scoring are unchanged. Hosts supply identity-keyed rows once (against a
  target-bound envelope) and receive the REFIT records with their raw N4ME
  states. No Python operator callback is installed.
- Native n4m classifier nodes: they fit on the integral class ids of their
  single target column, predict class ids (scored by accuracy,
  balanced-accuracy and F1) and attest class probabilities on the report-only
  `train`/`train_pool` CV surfaces when the method defines them.
- `register_methods_native_controllers` / `methods_native_controller_ids`: the
  single callback-free Methods controller set (Methods PLS, Ridge and the n4m
  role estimators) shared by every callback-free entry point.

### Changed

- Require the published `n4m` 0.3.0 binding and a Methods ABI 2.14 runtime
  (Methods v1.2.0) for the `methods-optimizer` feature, so one process links a
  single n4m instance alongside nirs4all-core. ABI 2.13 runtimes are refused
  at configuration; N4ME states written by ABI 2.13 remain loadable.
- n4m model nodes score the host model surfaces: `validation`, `train` and
  `train_pool` in FIT_CV and `final` in REFIT, each with its targets.
- `execute_methods_training`, the portable full refit and Package V2/V3
  replay accept n4m role controllers besides Methods PLS/Ridge; host
  controller fallback stays forbidden.
- The role controllers read method types from the native manifest JSON, so
  ABI 2.14's per-parameter `recorded` flag and optional (`null` default) seeds
  are accepted.
- `int` parameters accept whole-number floats (DAG-ML's numeric generators
  emit binary64 values such as `3.0`); fractional values are still refused.
- Native REFIT artifact ids include the variant
  (`artifact:n4m:<node>:<variant>:refit`), so top-k REFIT states cannot
  collide.

## [0.3.28] - 2026-09-27

### Added

- Derive one controller spec per n4m role from the native Methods manifest
  (Rust, Python and WASM) and add manifest templates for `exclude`, `split` and
  `augmentation` nodes.
- Execute n4m transformer, selector, regressor and sample-filter estimators
  natively through generic role controllers with portable N4ME artifacts and a
  content-bound native estimator descriptor.

### Changed

- Require the published `n4m` 0.2.0 binding and a Methods ABI 2.13 runtime
  (Methods v1.1.0) for the `methods-optimizer` feature; older `libn4m`
  runtimes are refused at configuration. The per-method N4MM PLS/Ridge lane
  and its Archive V2/V3 contracts are unchanged.
- Register the generic role controllers alongside the native PLS/Ridge
  controllers in the Methods runtime registration and callback-free replay.

## [0.3.27] - 2026-09-24

### Added

- Qualify native CV, stacking, residual and multi-output pipeline replay across
  Python, R, Octave, Node and browser WASM hosts.
- Support portable RDS and MAT artifact sidecars and weighted F1 classification
  scoring in the core.

### Fixed

- Preserve ordered merge sources, independent prediction ports, fold-scoped
  stacked learners and attested OOF coverage during training and replay.
- Keep JS refit packages exact across the WASM boundary and publish Methods
  HPO OOF averages only with attested scores.

## [0.3.26] - 2026-09-21

### Added

- Carry explicit CPU-thread and GPU-device resource requests through native
  training, CV, selection, refit, host-HPO, the Python binding and the CLI
  without letting the coordinator inspect host tensors.
- Add a validated data-provider bootstrap contract and Python façade, including
  strict scope, handle and fingerprint checks.
- Extend native metric coverage for classification, masked multi-output
  regression and provider-defined metrics, with identity-safe aggregation.
- Add resumable host-HPO checkpoints, cancellation/failure evidence and strict
  objective/binding validation before callbacks execute.

### Fixed

- Preserve requested resources across nested scheduler contexts and reject
  malformed task results, resume histories and data-provider outputs before
  committing runtime state.

## [0.3.25] - 2026-09-05

### Fixed

- Rebuild the committed Python extension after the final release manifests so
  source imports and wheel builds execute the same nested-CV runtime.

## [0.3.24] - 2026-09-05

### Fixed

- Keep Methods HPO campaign provenance stable across downstream JSON map
  feature unification, retaining published default-build identities and all
  strict resume checks.
- Serialize concurrent native Results V2 writers, refuse replacement atomically,
  publish the manifest last, and roll back this writer's files on I/O errors.
- Make all registry publications depend on the complete same-SHA CI gate;
  refresh source-attestation packs without regenerating scientific fixtures.
- Align the advertised workspace MSRV to Rust 1.85, already required by the
  locked cross-repository test dependencies, and qualify the locked graph.

### Added

- Candidate `dafb8b6` adds an archive-bound, identity-validated
  multi-target conformal presentation projection. It presents already
  calibrated point/interval blocks without recalculating calibration,
  quantiles, or joins in the host.
- Native Methods replay now accepts N4MM format 1 raw PLS and format 2
  `SNV(ddof=0) -> Savitzky-Golay(mode=interp) -> PLS` artifacts. Format 2
  requires the ABI 2.5 typed pipeline descriptor and is refused rather than
  delegated to a Python fallback when its signed semantics do not match.
- Release patch 0.3.23: the native results crate and Python facade can read and
  write validated result files while preserving physical sample identities.
  Native Methods HPO now reports each scheduler-owned validation fold as step
  `0..N-1`, stops a candidate immediately when the native pruner decides, and
  checkpoints/resumes only through the official opaque `N4MOPT` state. The
  progressive route refuses absent, empty, resampled, non-partitioning or
  nested fold topologies before creating a tuner session. The Archive V2
  integration test keeps its explicit registry-only
  `nirs4all_archive_core = "=0.3.22"`
  baseline; it is not a claim of qualification against the release-train Core.
  Native N4MM and N4MOPT references now carry capability-derived Methods ABI
  minima (PLS 2.0+, optimizer checkpoints 2.2+, imported-linear/Ridge 2.3+),
  retain a narrow historical PLS dual-read, and fail closed before native
  materialization when the payload minimum and runtime capability disagree.

- Release patch 0.3.21: Python hosts can execute the strict callback-free
  Methods CV → REFIT → terminal PREDICT facade for raw numeric arrays with
  explicit IDs, one numeric target, no-shuffle KFold PLS and a separate X-only
  cohort. It preflights identities and feature widths before native execution,
  permits only ephemeral internal CV OOF scoring, refuses external OOF use and
  unsupported transforms/generators/HPO/calibration/groups/metadata, and
  returns frozen native V2 result and receipt objects bound to the terminal
  run. This patch introduces no C ABI or JSON-schema delta.

- Release patch 0.3.20: Python hosts can execute a closed CV → REFIT → terminal
  PREDICT replay for a V2 identity-attested external cohort. The core seals the
  bundle receipt, reuses only REFIT artifacts, and refuses selector errors,
  V1/targetless cohorts, OOF-dependent graphs, and observation/aggregation
  output paths before a host callback executes. This is a dag-ml-only patch
  under ADR-10: it introduces no paired dag-ml-data contract or C ABI delta and
  consumes the already synchronized V2 envelope.

- Release patch 0.3.19: native Methods Ridge stacking now retains its nested
  OOF/refit evidence and replays the selected portable model without a stale
  runtime handle.

- Release patch 0.3.18: the serial runtime now executes leakage-safe nested
  stacking OOF campaigns natively, retaining inner and outer fold evidence as
  distinct scheduler-owned resources.

- Release patch 0.3.15: promote callback-free native Methods Package V3 refit replay into the public DAG-ML runtime boundary for Core and Studio hosts.

- Release patch 0.3.14: native global OOF scoring now reconstructs each
  semantic unit across every validation fold before invoking the selected
  reducer and metric. The coordinator therefore makes a single attested
  selection decision over global sample/group/target units rather than
  averaging per-fold scores.

- Release patch 0.3.13: Python hosts can validate and replay target-bound
  native full-refit Package V3 contracts without a host callback. The native
  coordinator retains the exact refit recipe, portable Methods artifact
  closure and conformal presentation evidence; ZIP persistence remains owned
  by `nirs4all-core`.

### Fixed

- Native HPO resume merges the checkpoint's completed-trial prefix into the
  resumed evidence before validation and continuation. This preserves the
  official opaque `N4MOPT` state while preventing a valid completed prefix from
  being rejected or terminalized twice.
- Release patch 0.3.22: strict terminal Archive V2 persistence now emits a
  verified empty prediction-cache payload set when internal CV OOF evidence was
  intentionally discarded and the bundle and graph prove no external OOF
  requirement. It never invents nonempty OOF evidence or persists a terminal
  receipt; this is a dag-ml-only fix with no C ABI or JSON-schema delta.

- Release patch 0.3.17: conformal replay now verifies canonical independently
  rounded decimal endpoints while retaining the frozen report-only radius
  closure for historical evidence that does not carry point predictions.

- Release patch 0.3.16: TCV1 replay fingerprints now preserve their exact
  binary64 values across JSON serialization, including dynamic native Methods
  score values, so saved native packages reload and predict without a
  fingerprint drift.

- Release patch 0.3.9: target-free PREDICT replay retains the validated
  conformal intervals calibrated from the source training evidence.

- Release patch 0.3.8: conformal calibration fingerprints now stabilize their
  strict TCV1 float representation before signing, so native residuals remain
  self-validating after JSON serialization and replay.

- Release patch 0.3.7: the Python binding now exposes native conformal
  calibration attachment. The Rust coordinator derives and validates the full
  replay, cohort and provenance context; hosts supply only identity-keyed truth
  values and relationships.

- Release patch 0.3.6: the published Python Methods runtime now registers the
  native HPO controller alongside the PLS controller when an attested Methods
  HPO campaign requests it, preserving controller-owned scheduling, checkpoint
  and resume semantics.

- Release patch 0.3.5: public Python Methods PLS training and stateless native
  package replay now expose the portable runtime path without a host callback.

- Release patch 0.3.4: native training-loss role references are now attested
  in `TrainingRequest` and lowered into `ExecutionPlan` before FIT_CV/REFIT
  task construction.

- Release patch 0.3.3: Methods HPO now verifies the native runtime overlay
  before consulting host controller or provider state, preserving fail-closed
  behavior when native optimizer support is unavailable. This is a dag-ml-only
  hotfix; the pinned `dag-ml-data` contract is unchanged.

### Added

- ADR-20 and W0 JSON contracts for conformal calibration ownership,
  `ParameterPatch`, `OutputBinding`, `TrainingInfluenceManifest`, complete
  `TrainingOutcome`/`ReplayOutcome` payloads, and the existing execution-bundle
  and portable prediction-cache wire shapes.
- Canonical refit, no-refit, predict, class-probability, explain and conformal
  fixtures with TCV1 fingerprints, exact finite-sample rank/float-token
  goldens, leakage and stale-predictor refusals, and cross-contract semantic
  validation. The refit and no-refit fixtures retain a positive two-branch
  portable OOF cache, validated with an offline Draft 2020-12 registry and
  native-equivalent plan/requirement/cache/payload cross-links. Estimator
  validation now closes transitively over the predictor graph: selected variant
  leaf patches, per-node/per-fold FIT_CV lineage, per-node REFIT lineage,
  fit/selection influence, capability-driven artifacts and conformal predictor
  data/artifact bindings must agree exactly. This initial W0 fixture slice was
  contract-only; the same Unreleased line now also includes the native Rust
  conformal surface below.
- Native Rust split-conformal regression contracts and exact kernels for
  finite-sample ranks, marginal/joint calibration, tagged unbounded intervals,
  interval application and metrics. Public C, Python and WASM conformal
  bindings remain future work.
- Portable W0.6 contracts and positive/negative fixtures for four-role cohort
  manifests, identity-aligned conformal prediction blocks, conformal-specific
  metrics, domain assessments, explicit application decisions and three-mode
  robustness reports. They separate exchangeability assumptions, predictor
  state, calibrator state and coverage guarantees; bind recalibration to full
  calibration artifacts and disjoint identity closures; and require exact
  severity-zero/all-slice baselines, metric coordinates and provenance.
  Structural replacements now resolve against the baseline predictor closure
  and carry distinct plan, graph and selected-variant identities; recalibration
  diagnostics bind the exact scenario, binary64 severity and calibration input.
  The production point-only fixture uses label-free prediction-mean shift and
  explicitly carries no conformal evidence.
- Fixture-only numeric evidence now closes point predictions, interval
  midpoints, truth and conformal metrics one-to-one for marginal, joint and
  small-sample unbounded cases. Independent validators reconstruct empirical
  coverage, gap, mean/median width and Winkler score, and re-fingerprinted truth
  and translated-midpoint attacks fail at the intended numeric invariant. The
  resolved report matrix now contains 18 exact result/block/metric coordinates,
  while an additional valid structural case demonstrates explicit calibrator
  invalidation.
- Versioned conformal/robustness conformance pack with path-traversal refusal,
  sorted unique artifact paths, file-byte SHA-256 values and an omit-self TCV1
  checksum. The pack includes transitive calibration/output/influence
  contracts, exact rank and regression-metric reconstruction goldens, the
  independent Python semantic oracle, a frozen Philox4x32-10 counter oracle,
  and a locked isolated Rust oracle that proves TCV1 and restricted RFC
  8785/JCS remain distinct. CI runs the contract validator, conformal, RNG and
  cross-language Python suites, and the Rust oracle. The portable wire layer
  remains binding-neutral; native Rust conformal kernels now consume its
  semantics, while public C/Python/WASM conformal bindings are still pending.

## [0.2.0] - 2026-06-15

### Added
- `docs/adr/` — eighteen Phase-0 Architecture Decision Records fixing the
  contract for the nirs4all backend integration (compatibility ledger, schema
  evolution SLA, separation-branch semantics, tag/exclude masks, repetition-CV
  invariant, signal-type ownership, aggregation reducers, session persistence,
  docs stack, release train, error taxonomy, observability, process-adapter
  security, deprecation policy, GIL/async, artifact security, cutover/rollback,
  licensing). See `docs/adr/README.md`.
- `docs/adr/ADR-19-multisource-unit-vocabulary.md` (heterogeneous multi-source
  repetitions roadmap, phase D0) freezes the unit vocabulary
  (`physical_sample`, `source_sample`, `observation`, `combo`,
  `EntityUnitLevel`, `PredictionUnitId`, `ReductionPlan`, `RepresentationPlan`,
  `FitInfluencePolicy`), records that combos are relation-backed derived
  observations rather than a public `PredictionLevel`, gates the first-class
  public combo/source level behind a separate explicit public-contract
  decision, and adds the per-feature ADR-02 migration checklist. Vocabulary and
  ledger surfaced in `docs/COORDINATOR_SPEC.md`, `docs/ARCHITECTURE.md` and
  `docs/contracts/README.md`.
- Heterogeneous multi-source repetitions roadmap D1 extends coordinator
  relation records with `EntityUnitLevel`, optional unit/source/rep/combo
  provenance, component observation ids, sample influence weights, quality
  flags, deterministic relation fingerprinting, schema/conformance updates and
  an A=2/B=3/C=2 multisource fixture while keeping public prediction levels
  unchanged.
- Heterogeneous multi-source repetitions roadmap D2 adds optional unit-typed
  graph/DSL port metadata, relation edge contracts, broadcast/missingness edge
  policy fields and graph validation that rejects incompatible unit/alignment
  joins unless an explicit relation-backed adapter contract is declared.
- Heterogeneous multi-source repetitions roadmap D3 adds the optional
  `ReductionPlan` contract for reducer role/axis/unit/method metadata, exposes
  `robust_mean` and `exclude_outliers` reducer vocabulary, validates
  controller task/result plan echoes and supports relation-backed combo
  observation reductions to physical samples without adding public combo
  prediction levels.
- Heterogeneous multi-source repetitions roadmap D4 switches the default
  leakage split vocabulary to explicit `physical_sample`, adds optional OOF
  evaluation/refit/stacking selection contracts, and extends prediction-cache
  metadata with relation/reduction/evaluation lineage markers.
- Heterogeneous multi-source repetitions roadmap D5 adds optional
  `FitInfluencePolicy` contracts to model inputs and node tasks, explicit
  controller capabilities for sample weights/resampling/backend loss weights
  and missing masks, and node-result diagnostics so unsupported strict
  weighting fails while `auto` fallbacks are visible.
- Heterogeneous multi-source repetitions roadmap D6 adds representation and
  combination plan contracts for cartesian, sampled-cartesian, fixed-stack and
  padded/masked-stack data views, plus replay manifests and data-output
  provenance fields so hosts can materialize heterogeneous fusion views while
  the core validates only identities, fingerprints and policy metadata.
- Heterogeneous multi-source repetitions roadmap D7 adds representation
  compatibility reports for train/predict replay, explicit fallback severity
  and affected-count metadata, and bundle/data-output validation that rejects
  silent fixed-width, cartesian-count or late-fusion missingness mismatches.
- Heterogeneous multi-source repetitions roadmap D8 adds the final public
  surface audit and conformance-pack scenarios for A=2/B=3/C=2 multisource
  relations, sample-level late fusion, cartesian combo reduction, missing-source
  fallback, stacking OOF, invalid unit joins and row-vs-sample selection
  mismatch. The audit records that D1-D7 were additive JSON/Rust contract
  changes and did not add new C ABI, Python or WASM entry points.
- Heterogeneous multi-source repetitions roadmap D9 adds golden runtime
  fixtures for per-source aggregate, late fusion, full and sampled cartesian,
  fixed and padded/masked stack and combo-meta-post flows; runtime mock-run
  coverage through FitCv/OOF/Refit/Predict replay; and negative tests for
  relation replay drift, unit-join schema rejection, row-vs-sample selection,
  missing prediction-cache unit ids and missing fit-influence capability.
- Governance: `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  `.github/` issue/PR templates, `CODEOWNERS`, `dependabot.yml`,
  `examples/README.md` audience matrix.
- Canonical `FoldSet` fingerprints exposed in Rust, Python and WASM bindings so
  OOF partitions can participate in replay and lineage checks.
- Shared `FoldSet` fixture and contract validation keep the canonical
  fingerprint byte-identical with `dag-ml-data` for the common JSON shape.
- Shared parity-oracle handoff manifest pins the first nirs4all-lite parity
  cases, fixtures, Python/WASM gates and invariants for the future consumer
  compatibility ledger.
- Python/WASM `contract_manifest_json()` exposes the versioned integration
  surface, supported contract ids, exported helper names and shared fixture
  digests for host/browser compatibility checks.
- ADR-11 structured error descriptors now expose stable `category`, `code`,
  `severity`, remediation hints and context in Rust, Python exception
  attributes, WASM error payloads and C ABI `DagMlError` refusals.
- Web-target WASM integration smoke composes `dag-ml` with sibling
  `dag-ml-data`, validates manifests/fold fingerprints, builds a coordinator
  data-plan envelope, compiles the nirs4all-compatible DSL fixture and builds a
  scheduler-ready execution plan.
- Python package facade now exposes validated contract wrappers
  (`PipelineDslSpec`, `GraphSpec`, `CampaignSpec`, `ControllerManifests`,
  `ExecutionPlan`, `FoldSet`) and typed compile/plan helpers on top of the
  stable JSON functions.
- Installed-wheel Python integration smoke composes `dag_ml` with
  `dag_ml_data` through the typed facades, builds a nirs4all-lite data-plan
  envelope, compiles the nirs4all-compatible DSL fixture and validates the
  resulting execution plan.
- Python wheel metadata smoke now validates built wheel name/version,
  `Requires-Python`, license files, `abi3` tag, native extension, stubs and
  `py.typed` before install smokes run.
- CI now gates Rust documentation with `RUSTDOCFLAGS="-D warnings" cargo doc`
  and runs a workspace package dry-run so publishability regressions fail
  before release.
- Sphinx/MyST documentation site scaffold (`docs/conf.py`, `docs/index.md`,
  `docs/installation.md`, `docs/requirements.txt`) now builds in CI with
  warnings denied, closing the ADR-09 local docs gate before hosted publishing.
- ADR-14 managed-debt lint (`scripts/check_deprecations.py`) now rejects
  unexplained production-path `TODO`/`FIXME` markers and unmanaged
  `#[deprecated]` attributes in CI.
- Public Rust doc coverage now has a ratcheted CI gate
  (`scripts/check_public_docs.py`), making the current docstring debt visible
  without claiming the final 95% target is complete.
- ADR-10 publish-plan check (`scripts/release/check_publish_plan.py`) validates
  workspace internal dependency pinning and runs `cargo publish --dry-run` for
  currently publishable root crates before release.
- CI now gates the declared Rust MSRV with `RUST_MSRV: "1.83.0"` and
  `cargo check --workspace --all-targets`.
- CI now gates Rust dependencies with pinned `cargo-audit` and
  `cargo audit --deny warnings`.
- Web-target WASM packages are packed with `wasm-pack pack` in CI after smoke
  loading, so npm tarball regressions are caught before release.
- WASM npm tarball dry-run metadata smoke validates package name/version,
  integrity, bundled-dependency absence and required published files for both
  local and cross-repo browser packages.
- WASM smokes now validate generated npm metadata (`package.json` name,
  version, JS entry, typings, packaged files and required TypeScript exports)
  against the Rust contract manifest.
- Release metadata validation now checks Cargo workspace inheritance, internal
  path-dependency versions, Python PEP 440 wheel version, `abi3-py311`, MSRV
  pins, MSRV-sensitive dependency pins, CI tool pins, required governance files
  and the Sphinx docs-site / managed-debt / publish-plan gates before release.
- Public C ABI header snapshot validation now locks `dag_ml.h` through a
  checked-in SHA-256 manifest so ABI changes are explicit in review.
- The shared conformance pack now requires the producer-side
  `dagmldata_coordinator_multi_target_arrow_json` symbol from `dag-ml-data`,
  so multi-output target export is an explicit integration capability.

### Fixed
- Workspace path dependencies now carry explicit SemVer requirements, so
  `cargo package --workspace --allow-dirty --no-verify` succeeds for all Rust
  crates instead of failing at publish packaging time.
- `crates/dag-ml-cli/tests/cli_contracts.rs` — formatting brought back under
  `cargo fmt --all --check` (the green gate now passes clean).
- Controller YAML parsing now uses `yaml_serde` instead of the RustSec-flagged
  `serde_yml/libyml` stack.

## [0.1.0-alpha.0] - 2026-05-29

Initial active core scaffold. Executable Rust crates with:

### Added
- **Graph** model + validation (acyclicity, port-kind contracts, parallel-level
  computation).
- **Plan** — `GraphPlan`, `CampaignSpec`, `ExecutionPlan`, `NodePlan`,
  `NodeTask`, `NodeResult`; variant enumeration, split invocation, phase
  schedules.
- **Runtime** — sequential and parallel schedulers (byte-for-byte identical
  outputs) over `(variant, fold)` scopes; `PredictionStore` joining OOF
  predictions by stable `sample_id`.
- **OOF / leakage safety** — `requires_oof` edge enforcement; train predictions
  refused as meta-model training features by default; identity-only fold
  assignments; augmentation-origin and group constraints.
- **Selection** — deterministic variant ranking from persisted OOF metrics.
- **Bundle / replay** — `ExecutionBundle` locking plan/data/artifact/controller
  fingerprints; file-backed artifact manifest and prediction-cache payloads
  with SHA-256 tamper detection.
- **Provenance** — W3C PROV, Workflow Run RO-Crate, and OpenLineage export
  derived from validated lineage.
- **Pipeline DSL compiler** — linear/branching/generation/augmentation; nirs4all
  JSON import.
- **C ABI** (`crates/dag-ml-capi`, `include/dag_ml.h`) — versioned controller,
  artifact-store, and prediction-cache vtables (v1/v2/v3 ownership lifecycle).
- **CLI** (`dag-ml-cli`) — graph/bundle/replay validation and smoke execution.
- 23 JSON Schemas in `docs/contracts/`, shared JSON-identical with
  `dag-ml-data` and validated by `scripts/validate_contracts.py`.

### Not yet implemented
- EXPLAIN phase executor (lineage/provenance export exists; per-node explain
  dispatch is scaffolded).
- Production host controllers beyond the sklearn / prospectr / mdatools
  references.
- Direct Python/YAML DSL frontends (JSON-only parser today).

[Unreleased]: https://github.com/GBeurier/dag-ml/compare/v0.3.30...HEAD
[0.3.30]: https://github.com/GBeurier/dag-ml/compare/v0.3.29...v0.3.30
[0.3.29]: https://github.com/GBeurier/dag-ml/compare/v0.3.28...v0.3.29
[0.3.28]: https://github.com/GBeurier/dag-ml/compare/v0.3.27...v0.3.28
[0.3.27]: https://github.com/GBeurier/dag-ml/compare/v0.3.26...v0.3.27
[0.3.26]: https://github.com/GBeurier/dag-ml/compare/v0.3.25...v0.3.26
[0.3.25]: https://github.com/GBeurier/dag-ml/compare/v0.3.24...v0.3.25
[0.3.24]: https://github.com/GBeurier/dag-ml/compare/v0.3.23...v0.3.24
[0.2.0]: https://github.com/GBeurier/dag-ml/releases/tag/v0.2.0
[0.1.0-alpha.0]: https://github.com/GBeurier/dag-ml/releases/tag/v0.1.0-alpha.0
