# DAG-ML node categories and DSL for a pipeline editor

State observed on 18 September 2026. This is a discussion document for an editor
inspired by VST plugin chains, with the option to unfold a more complex DAG in
the way ComfyUI does.

DAG-ML exposes twenty generic `NodeKind`. Concrete operators (`SNV`, `Ridge`,
`SMOTE`, etc.) are opaque payloads run by external controllers. The DSL gives a
more ergonomic view and compiles its structures to the DAG.

The categories below are a proposal for an editor palette, not an official
hierarchy of the format. The examples illustrate uses: running them depends on
the controllers available in the environment. A type declared in the DAG does not
guarantee a native implementation of each example.

## Domain and technical nodes

| UI category | Subcategory / DAG-ML type | Availability | Example instances | Usual inputs → outputs |
|---|---|---|---|---|
| Data | `transform` | DAG + direct DSL | `SNV`, `StandardScaler`, `PCA` | `data:x` → `data:x_out` |
| Targets | `y_transform` | DAG + direct DSL | `StandardScaler(y)`, class encoding, logarithmic transform | `target:y` → `target:y_out` |
| Annotation | `tag` | DAG + direct DSL | mark a group, add a quality label, tag a source | `data:x` → `data:x_out` |
| Filtering | `exclude` | DAG + DSL under `exclude`, `filter`, `sample_filter` | `YOutlierFilter`, quality filter, exclusion by metadata | `data:x` → `data:x_out`, with a possible change of population/relations |
| Augmentation | `augmentation` | DAG + DSL under `augmentation`, `sample_augmentation` | Gaussian noise, spectral jitter, creation of repetitions | `data:x` → `data:x_out`, with identity/origin and shape possibly modified |
| Runtime generation | `generator` | DAG + DSL under `data_generation` or alias `generation` | `SMOTE`, synthetic generation, feature generation | `data:x` → `data:x_out` |
| Modeling | `model` | DAG + direct DSL | `PLSRegression`, `Ridge`, `RandomForestRegressor` | `data:x` → `prediction:oof` |
| Optimization | `tuner` | DAG + DSL under `tuner` or `finetune` | `OptunaTuner`, hyperparameter search, network fine-tuning | `data:x` → `prediction:oof` |
| Feature fusion | `feature_join` | DAG; produced by `concat_transform` or `merge` | PCA+derivative concatenation, multi-view fusion, source fusion | several `data:*` → `data:x_out` |
| Prediction fusion | `prediction_join` | DAG; produced by `merge` | OOF fusion, prediction selection, stacking predictions as features | several `prediction:*` → `prediction:prediction` or `data:x_out` |
| Mixed fusion | `mixed_join` | DAG; produced by `merge` | predictions + original data, features + OOF, enriched stacking | several `prediction:*` + `data:*` → `data:x_out` |
| Source fusion | `source_join` | DAG; produced by `merge output_as=sources` | NIR + metadata, several instruments, several aligned tables | several `data:*` → `data:x_out` |
| Meta-model | `model` produced by `merge_model` | Direct DSL | `RidgeMetaStacker`, second-level PLS, stacking classifier | several `prediction:*` + possibly `data:x_original` → `prediction:oof` |
| Aggregation | `aggregator` | Raw DAG; no dedicated step in the canonical DSL | mean of repetitions, model vote, aggregation by group | ports defined by the controller; typically `prediction` → `prediction` |
| Adaptation | `adapter` | Raw DAG; no dedicated step in the canonical DSL | dense→sparse, dataframe→tensor, schema adaptation | ports defined by the controller; typically `data` → `data` |
| Restructuring | `restructure` | Raw DAG; no dedicated step in the canonical DSL | reshape, pivot/unpivot, regrouping of axes | ports defined by the controller; typically `data` → `data` |
| Encapsulation | `subgraph` | Raw DAG; no dedicated step in the canonical DSL | reusable chain, complete preprocessing, encoder block | ports defined by the node contract |
| Visualization | `chart` | DAG + direct DSL | spectral preview, PCA projection, distribution diagnostic | in the current DSL: `data:x` → `data:x_out`; rendering depends on the controller |
| Low-level routing | `fork` | Raw DAG; no dedicated step in the canonical DSL | duplication to two models, diagnostic branch, several preprocessing paths | ports defined by the controller; conceptually one input → several outputs |
| Low-level routing | `map` | Raw DAG; no dedicated step in the canonical DSL | application per source, per target, per group | ports and behavior defined by the controller |

The precise conventions of the DSL compiler are in
[compiler.rs](../crates/dag-ml-core/src/dsl/compiler.rs). Node and port types are
defined in [graph.rs](../crates/dag-ml-core/src/graph.rs) and in the
[GraphSpec schema](contracts/graph_spec.schema.json).

## Control nodes and DSL structures

These elements matter for a "VST chain that can open into a DAG" UI, but not all
of them become a runtime node.

| UI category | Construct | Compilation result / status | Examples | Logical flow |
|---|---|---|---|---|
| Validation | `split_invocation` | Element of the campaign plan | `KFold`, `GroupKFold`, external `SPXY`/`KS` | identities + groups + seed, data if needed through a controller → `FoldSet` |
| Legacy validation | `NodeKind::Split` | Declared type; possible compatible control node | imported historical splitter | control only; no feature output |
| Container | `sequential` | No node of its own; its children are compiled into the sequence | preprocessing, transform→model chain, named block | flow of the child steps |
| Branching | `branch` | Several subgraphs that share an input or use selected views | PLS/RF paths, one model per instrument, one path per population | `data:x` → N branches of `data` and/or `prediction` |
| Branching: variants | `duplication`, `separation`, `by_source`, `by_metadata`, `by_tag`, `by_filter` | Branch modes; view plans and metadata depending on the mode | duplication of the same X, separation by source, selection by tag | one common or selected view → N views |
| Concatenation | `concat_transform`, `feature_augmentation` (also keeps the input columns) | N chains of `transform` + one `feature_join` | raw PCA + derivative PCA, SNV + MSC, several spectral windows | duplicated `data:x` → N `data` → `data:x_out` |
| Fusion | `merge` | `feature_join`, `prediction_join`, `mixed_join` or `source_join` depending on the configuration | feature concat, OOF fusion, predictions + original X | N flows produced upstream → one `data` or `prediction` flow |
| Stacking | `merge_model` | One `model` with several OOF inputs | Ridge stacker, PLS stacker, blending model | N `prediction:oof` + optional X → `prediction:oof` |
| Variant generation | `generator` (`or`/`cartesian`) | Expansion of subsequences; distinct from the runtime `NodeKind::Generator` | choose SNV or MSC, preprocessing×model product, pick/arrange | one definition → several candidate sequences |
| Parameter generation | `variants`, `or`, `range`, `log_range`, `grid`, `pick`, `arrange` | Dimensions of the `GenerationSpec` | `n_components=[5,10]`, alpha range, parameter grid | parameters → variants, with no data flow |

A splitter produces a `FoldSet` at campaign level. The contract states that it
must not be treated as a data transform: see
[COORDINATOR_SPEC.md, Splitters](COORDINATOR_SPEC.md#splitters).

The canonical constructs are listed in
[types.rs](../crates/dag-ml-core/src/dsl/types.rs) and the
[DSL schema](contracts/pipeline_dsl.schema.json). The nirs4all compatibility
frontend also accepts compact syntaxes, in particular `_or_`,
`_cartesian_`, `_chain_`, `_grid_`, `_range_`, `_log_range_`, `_zip_` and `_sample_`.

Be careful with the semantics of a sequence: a model produces predictions but
does not replace the current feature flow. Two consecutive models can therefore
consume the same X. Predictions reach a downstream model explicitly, through the
fusion/stacking constructs.

## Available port types

All nodes of the raw DAG declare their ports. The `NodeKind` alone therefore does
not fix their signature. The signatures named in the tables above are those of
the DSL compiler; the others are illustrative uses.

| Port type | Logical content |
|---|---|
| `data` | Features or data view; in practice often a host handle |
| `target` | `y` targets and their representation space |
| `prediction` | Predictions, in particular OOF: out-of-fold predictions, outside the training fold |
| `artifact` | Fitted model, state or artifact reference |
| `metric` | Score or measure |
| `control` | Control information according to the controller contract |

Each port has a cardinality `one`, `many` or `optional`, and fields for
representation, unit level and alignment key. Edges can require fold alignment
and OOF status, require lineage propagation, and set a missing-data policy.

The standard DSL mainly generates `data`, `target` and `prediction` ports. The
`artifact`, `metric` and `control` ports are available in the raw DAG and the
controller contracts.

A DSL `model` receives `data:x` as its graph port. Targets, folds and training
views reach it through the execution context and the data plan, not through an
ordinary `target` edge generated by this compiler. A `y_transform` does declare
`y` and `y_out`, without being wired into the X chain.

The prediction edges produced by `merge` and `merge_model` carry
`requires_oof=true` and `requires_fold_alignment=true`, to secure in particular
the use of predictions as training features.

## Consequences for the editor

A VST-like view can show a compact chain of transforms, augmentations and models,
with `branch`, `concat_transform`, `merge` and `generator` as blocks that can be
unfolded. The technical types `adapter`, `restructure`, `fork`, `map`,
`subgraph` and the advanced ports can appear in an expert mode.

Splits, inner CV, variants, selection and refit belong to the campaign plan. The
editor can show them next to the chain and indicate their scope over the steps
concerned.

Three actions must be visually distinct: running several branches, exploring
several variants, and distributing samples into folds. All of them can look like
a fork on screen, but they have different effects on execution and OOF safety.

## Repository examples

- [Chains, augmentation, concatenation and stacking](../examples/pipeline_dsl_nirs4all_parity.json)
- [Branches and meta-model](../examples/pipeline_dsl_branch_merge.json)
- [Sequence generators](../examples/pipeline_dsl_nirs4all_generator_parity.json)
- [Parameter generators](../examples/pipeline_dsl_compact_generation.json)
- [Runtime data generation](../examples/pipeline_dsl_runtime_generation_executable.json)
- [Tuner](../examples/pipeline_dsl_tuner_executable.json)
